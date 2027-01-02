// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4k_w567.h - single-source CUDA / HIP / emulation GPU kernels for Wave 5, Wave 6 & Wave 7 core blocks:
//   Wave 5:
//   - Core norm + RoPE + unary epilogue block: RMSNorm, Gemma RMSNorm (1 + w), LayerNorm;
//     Full / Partial / YaRN / M-RoPE; 1 or 4 HC streams (ops.norm_rope_ext)
//   - MSA block-sparse attention + deterministic top-k block selector (ops.msa_ext)
//     and 4-head indexer query reduction & block scorer (q4g_msa_index_4head)
//   - Batched Hadamard-rotated FP4 KV ring/spill pack & unpack (q4g_kv_hadamard_fp4_{pack,unpack})
//   - Clean-room EXL3 (registry layout + 16x16 Hadamard-tile mode) & MXFP8 GPU decode + GEMV
//   Wave 6:
//   - Compressed FP4/FP8 MLA KV batched quantize/dequantize & fused compressed-KV latent attention
//     with optional DSA candidate list and attention sinks
//   - DSA multi-head candidate indexer GPU kernel (optional k_norm, ReLU head-weighted scoring, top-k)
//   - Clean-room wave32-friendly MXFP4 GPU decode & GEMV (2-D & 3-D expert layouts)
//   - Batched multi-sequence speculative verify & scoring kernel (--parallel verify window)
//   - kv_only prefill tail-slice dispatch helper (exact last-token skip on post-KV-source layers)
//   Wave 7:
//   - Unified KDA + MLA / compressed MLA+DSA layer-mix GPU step dispatcher (with optional 4-stream HC)
//   - Clean-room DFlash2 drafter GPU kernels: block-local dynamic group-conv (conv_proj) and
//     selector_hidden projection + trilinear shortlist scoring & top-k expansion
//   - GGUF-in-place row decode & GEMV dispatch across all 25 Q4_WTYPES with direct byte-offset row tables
//
// Portable across NVIDIA CUDA, AMD ROCm HIP (wave32 & wave64), and CPU emulation (warp 16/32/64).

#pragma once

#include "q4_gpu.h"
#include "q4a_dflash2.h"
#include "q4k_decode.h"
#include "q4k_w12.h"
#include "q4k_w34.h"
#include "../include/maya/core_blocks.h"
#include "../q4_gguf.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

// ----------------------------------------------------------------------------------------------------------------
// Portable math helpers (no implicit float -> double promotion; identical across CUDA, HIP, SYCL, EMU)

Q4_DEV float q4w567_cosf(float x) {
#if defined(Q4_GPU_METAL)
    return metal::precise::cos(x);
#elif defined(Q4_GPU_SYCL)
    return sycl::cos(x);
#else
    return cosf(x);
#endif
}

Q4_DEV float q4w567_sinf(float x) {
#if defined(Q4_GPU_METAL)
    return metal::precise::sin(x);
#elif defined(Q4_GPU_SYCL)
    return sycl::sin(x);
#else
    return sinf(x);
#endif
}

Q4_DEV float q4w567_powf(float a, float b) {
#if defined(Q4_GPU_METAL)
    return metal::precise::pow(a, b);
#elif defined(Q4_GPU_SYCL)
    return sycl::pow(a, b);
#else
    return powf(a, b);
#endif
}

Q4_DEV bool q4w567_is_nonfinite(float x) {
    return (q4_as_u32(x) & 0x7f800000u) == 0x7f800000u;
}

Q4_DEV const uint8_t * q4w567_matrix_base(const q4_wdesc & w, int32_t expert) {
    return (w.experts != nullptr) ? w.experts[expert] : w.data;
}

// ================================================================================================================
// WAVE 5 KERNELS
// ================================================================================================================

// ----------------------------------------------------------------------------------------------------------------
// 1. Core Norm + RoPE + Unary Epilogue (ops.norm_rope_ext)

constexpr int q4k_norm_rope_nt = 256;

Q4_HD size_t q4a_norm_rope_lds(int32_t nt) {
    return q4a_lds_step(0u, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
}

Q4_DEV float q4w567_rope_freq(uint32_t rope_kind, uint32_t i, uint32_t dim, float theta, float freq_scale,
                              float yarn_ext, float yarn_beta_fast, float yarn_beta_slow) {
    const float base = q4w567_powf(theta, -2.0f * (float) i / (float) dim);
    if (rope_kind != MAYA_ROPE_YARN) {
        return base * freq_scale;
    }
    const float scaled = base / freq_scale;
    const float period = 6.283185307179586f / base;
    float       ramp   = 0.0f;
    if (yarn_beta_slow != yarn_beta_fast) {
        ramp = q4w_clamp((period - yarn_beta_fast) / (yarn_beta_slow - yarn_beta_fast), 0.0f, 1.0f);
    }
    const float ext = q4w_clamp(yarn_ext, 0.0f, 1.0f);
    return scaled * (1.0f - ramp * ext) + base * (ramp * ext);
}

template <int NT>
Q4_DEV void q4k_norm_rope_ext(const q4_item & it, unsigned char * lds, const maya_norm_rope_desc d) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_norm_rope_ext: NT multiple of 64");
    const uint32_t streams = (d.hc_streams == 4u) ? 4u : 1u;
    const uint32_t total_r = d.rows * streams;
    const uint32_t tid     = (uint32_t) it.tid();
    const uint32_t cols    = d.cols;
    float * const  red     = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    for (uint32_t rs = (uint32_t) it.bx(); rs < total_r; rs += (uint32_t) it.nbx()) {
        const uint32_t      r   = rs / streams;
        const size_t        off = (size_t) rs * cols;
        const float * const x   = d.x + off;
        float * const       out = d.out + off;

        // Pass 1: compute row mean (LayerNorm) and sum-of-squares without clobbering x (safe when out == x).
        float mean = 0.0f;
        if (d.norm_kind == MAYA_NORM_LAYER) {
            float s = 0.0f;
            for (uint32_t i = tid; i < cols; i += (uint32_t) NT) {
                s = s + x[i];
            }
            mean = q4_block_sum16<NT>(it, s, red) / (float) cols;
            q4_sync(it);
        }

        float sq = 0.0f;
        if (d.norm_kind == MAYA_NORM_LAYER) {
            for (uint32_t i = tid; i < cols; i += (uint32_t) NT) {
                const float dv = x[i] - mean;
                sq             = sq + dv * dv;
            }
        } else {
            for (uint32_t i = tid; i < cols; i += (uint32_t) NT) {
                const float xv = x[i];
                sq             = sq + xv * xv;
            }
        }
        const float inv = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq, red) / (float) cols + d.eps);
        q4_sync(it);

        // Pass 2: write normalized row into out.
        const bool gemma = (d.norm_kind == MAYA_NORM_GEMMA_RMS);
        for (uint32_t i = tid; i < cols; i += (uint32_t) NT) {
            float v = (d.norm_kind == MAYA_NORM_LAYER) ? ((x[i] - mean) * inv) : (x[i] * inv);
            if (d.weight != nullptr) {
                v = v * (gemma ? (1.0f + d.weight[i]) : d.weight[i]);
            }
            if (d.bias != nullptr) {
                v = v + d.bias[i];
            }
            out[i] = v;
        }
        q4_sync(it);

        // Pass 3: optional RoPE in-place on disjoint pairs in out.
        if (d.rope_kind != MAYA_ROPE_NONE) {
            const int32_t * const pos4 = d.positions + (size_t) r * 4u;
            if (d.rope_kind == MAYA_ROPE_MROPE) {
                uint32_t sec_off = 0u;
                for (uint32_t sec = 0u; sec < 4u; ++sec) {
                    const uint32_t dim = d.sections[sec];
                    if (dim == 0u) {
                        continue;
                    }
                    const uint32_t half = dim >> 1;
                    const float    pos  = (float) pos4[sec];
                    for (uint32_t i = tid; i < half; i += (uint32_t) NT) {
                        const float f  = q4w567_rope_freq(d.rope_kind, i, dim, d.rope_theta, d.rope_freq_scale,
                                                          d.yarn_ext_factor, d.yarn_beta_fast, d.yarn_beta_slow);
                        const float th = pos * f;
                        const float c  = q4w567_cosf(th);
                        const float s  = q4w567_sinf(th);
                        const float va = out[sec_off + i];
                        const float vb = out[sec_off + half + i];
                        out[sec_off + i]        = va * c - vb * s;
                        out[sec_off + half + i] = va * s + vb * c;
                    }
                    sec_off += dim;
                }
            } else {
                const uint32_t rotated = (d.rope_kind == MAYA_ROPE_FULL) ? cols : d.partial_rotary_dim;
                const uint32_t half    = rotated >> 1;
                const float    pos     = (float) pos4[0];
                for (uint32_t i = tid; i < half; i += (uint32_t) NT) {
                    const float f  = q4w567_rope_freq(d.rope_kind, i, rotated, d.rope_theta, d.rope_freq_scale,
                                                      d.yarn_ext_factor, d.yarn_beta_fast, d.yarn_beta_slow);
                    const float th = pos * f;
                    const float c  = q4w567_cosf(th);
                    const float s  = q4w567_sinf(th);
                    const float va = out[i];
                    const float vb = out[half + i];
                    out[i]        = va * c - vb * s;
                    out[half + i] = va * s + vb * c;
                }
            }
            q4_sync(it);
        }

        // Pass 4: optional unary epilogue in-place on out.
        if (d.epilogue != MAYA_EPI_NONE) {
            for (uint32_t i = tid; i < cols; i += (uint32_t) NT) {
                const float av = out[i];
                float       rv = av;
                switch (d.epilogue) {
                    case MAYA_EPI_SILU: rv = q4x_silu(av); break;
                    case MAYA_EPI_SILU_CLAMP: rv = q4w_clamp(q4x_silu(av), d.clamp_lo, d.clamp_hi); break;
                    case MAYA_EPI_GELU: rv = q4w_gelu_tanh(av); break;
                    case MAYA_EPI_SCALE: rv = av * d.scale; break;
                    default: break;
                }
                out[i] = rv;
            }
            q4_sync(it);
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 2. MSA Block-Sparse Attention + 4-Head Top-k Indexer (ops.msa_ext + q4g_msa_index_4head)

constexpr int q4k_msa_nt = 128;

Q4_HD size_t q4a_msa_lds(int32_t nt, uint32_t head_dim, uint32_t top_k) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) head_dim * sizeof(float));       // q_buf
    b        = q4a_lds_step(b, (size_t) head_dim * sizeof(float));       // acc
    b        = q4a_lds_step(b, (size_t) top_k * sizeof(float));          // top_scores
    b        = q4a_lds_step(b, (size_t) top_k * sizeof(uint32_t));       // top_ids
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    return b;
}

template <int NT>
Q4_DEV void q4k_msa_ext(const q4_item & it, unsigned char * lds, const maya_msa_desc d) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_msa_ext: NT multiple of 64");
    const uint32_t h   = (uint32_t) it.bx();
    const uint32_t t   = (uint32_t) it.by();
    const uint32_t tid = (uint32_t) it.tid();
    const uint32_t T   = d.tokens;
    const uint32_t H   = d.n_head;
    const uint32_t D   = d.head_dim;
    const uint32_t BS  = d.block_size;
    const uint32_t K   = d.top_k;
    const uint32_t ID  = d.indexer_dim;
    if (h >= H || t >= T) {
        return;
    }

    float * const    q_buf      = q4_lds_take<float>(lds, (size_t) D);
    float * const    acc        = q4_lds_take<float>(lds, (size_t) D);
    float * const    top_scores = q4_lds_take<float>(lds, (size_t) K);
    uint32_t * const top_ids    = q4_lds_take<uint32_t>(lds, (size_t) K);
    float * const    red        = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    for (uint32_t k = tid; k < K; k += (uint32_t) NT) {
        top_scores[k] = q4_neg_inf();
        top_ids[k]    = 0xffffffffu;
    }
    const float * const q_src = d.q + ((size_t) t * H + h) * D;
    for (uint32_t i = tid; i < D; i += (uint32_t) NT) {
        q_buf[i] = q_src[i];
        acc[i]   = 0.0f;
    }
    q4_sync(it);

    // Stage 1: score every valid block and maintain exact top-K (descending score, ascending block_id).
    const uint32_t      n_blocks  = (T + BS - 1u) / BS;
    const float         idx_scale = 1.0f / q4_sqrtf((float) ID);
    const float * const qi        = d.q_idx + (size_t) t * ID;
    const uint32_t      n_g16     = (uint32_t) (NT / 16);
    const uint32_t      g16       = (uint32_t) q4_group16(it);
    const uint32_t      l16       = (uint32_t) q4_lane16(it);

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint32_t first     = b * BS;
        const uint32_t last      = (first + BS < T) ? (first + BS) : T;
        const uint32_t valid_end = d.causal ? ((last < t + 1u) ? last : (t + 1u)) : last;
        if (valid_end <= first) {
            continue;
        }
        float local_best = q4_neg_inf();
        for (uint32_t base = first; base < valid_end; base += n_g16) {
            const uint32_t j    = base + g16;
            const bool     live = j < valid_end;
            float          dot  = 0.0f;
            if (live) {
                const float * const kj = d.k_idx + (size_t) j * ID;
                for (uint32_t i = l16; i < ID; i += 16u) {
                    dot = dot + qi[i] * kj[i];
                }
            }
            const float s = q4_sum16(it, dot) * idx_scale;
            if (live && l16 == 0u && s > local_best) {
                local_best = s;
            }
        }
        const float blk_best = q4_block_max<NT>(it, local_best, red);
        if (tid == 0u) {
            // Insert (blk_best, b) into sorted descending top-K; strictly > preserves lower block_id on tie.
            uint32_t pos = K;
            for (uint32_t p = 0u; p < K; ++p) {
                if (top_ids[p] == 0xffffffffu || blk_best > top_scores[p]) {
                    pos = p;
                    break;
                }
            }
            if (pos < K) {
                for (uint32_t p = K - 1u; p > pos; --p) {
                    top_scores[p] = top_scores[p - 1u];
                    top_ids[p]    = top_ids[p - 1u];
                }
                top_scores[pos] = blk_best;
                top_ids[pos]    = b;
            }
        }
        q4_sync(it);
    }

    if (h == 0u && d.write_selected != 0u) {
        for (uint32_t k = tid; k < K; k += (uint32_t) NT) {
            d.selected[(size_t) t * K + k] = (int32_t) top_ids[k];
        }
    }

    // Sort chosen block IDs ascending so key traversal order matches maya_core_ref_msa.
    if (tid == 0u) {
        for (uint32_t i = 1u; i < K; ++i) {
            const uint32_t key = top_ids[i];
            uint32_t       j   = i;
            while (j > 0u && top_ids[j - 1u] > key) {
                top_ids[j] = top_ids[j - 1u];
                --j;
            }
            top_ids[j] = key;
        }
    }
    q4_sync(it);

    // Stage 2: online FP32 softmax attention over the union of keys in the chosen blocks.
    const float scale   = (d.scale > 0.0f) ? d.scale : (1.0f / q4_sqrtf((float) D));
    float       m_state = q4_neg_inf();
    float       l_state = 0.0f;

    for (uint32_t bk = 0u; bk < K; ++bk) {
        const uint32_t chosen = top_ids[bk];
        if (chosen == 0xffffffffu) {
            continue;
        }
        const uint32_t first     = chosen * BS;
        const uint32_t last      = (first + BS < T) ? (first + BS) : T;
        const uint32_t valid_end = d.causal ? ((last < t + 1u) ? last : (t + 1u)) : last;
        for (uint32_t j = first; j < valid_end; ++j) {
            const float * const k_src = d.k + ((size_t) j * H + h) * D;
            float               part  = 0.0f;
            for (uint32_t i = tid; i < D; i += (uint32_t) NT) {
                part = part + q_buf[i] * k_src[i];
            }
            const float score = q4_block_sum16<NT>(it, part, red) * scale;
            q4_sync(it);

            const float m_new = (score > m_state) ? score : m_state;
            const float alpha = (l_state > 0.0f) ? q4x_expf(m_state - m_new) : 0.0f;
            const float p_j   = q4x_expf(score - m_new);
            l_state           = l_state * alpha + p_j;
            m_state           = m_new;

            const float * const v_src = d.v + ((size_t) j * H + h) * D;
            for (uint32_t i = tid; i < D; i += (uint32_t) NT) {
                acc[i] = acc[i] * alpha + p_j * v_src[i];
            }
            q4_sync(it);
        }
    }

    float * const out_dst = d.out + ((size_t) t * H + h) * D;
    const float   inv_l   = (l_state > 0.0f) ? (1.0f / l_state) : 0.0f;
    for (uint32_t i = tid; i < D; i += (uint32_t) NT) {
        out_dst[i] = acc[i] * inv_l;
    }
}

// 4-head MSA indexer query reduction & block top-k selector (standalone helper for W5 4-head indexer).
struct q4a_msa_index_4head {
    uint32_t      tokens        = 0;
    uint32_t      kv_tokens     = 0;
    uint32_t      n_idx_heads   = 4;
    uint32_t      indexer_dim   = 0;
    uint32_t      block_size    = 0;
    uint32_t      top_k         = 0;
    uint32_t      causal        = 1;
    uint32_t      pos_offset    = 0;  // absolute position of query token 0
    const float * q_multi       = nullptr;  // [tokens, n_idx_heads, indexer_dim]
    const float * k_idx         = nullptr;  // [kv_tokens, indexer_dim]
    float *       q_reduced     = nullptr;  // optional [tokens, indexer_dim]
    int32_t *     selected      = nullptr;  // [tokens, top_k]
    float *       selected_sc   = nullptr;  // optional [tokens, top_k]
};

constexpr int q4k_msa_idx4_nt = 128;

Q4_HD size_t q4a_msa_idx4_lds(int32_t nt, uint32_t indexer_dim, uint32_t top_k) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) indexer_dim * sizeof(float));
    b        = q4a_lds_step(b, (size_t) top_k * sizeof(float));
    b        = q4a_lds_step(b, (size_t) top_k * sizeof(uint32_t));
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    return b;
}

template <int NT>
Q4_DEV void q4k_msa_index_4head(const q4_item & it, unsigned char * lds, const q4a_msa_index_4head a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_msa_index_4head: NT multiple of 64");
    const uint32_t t   = (uint32_t) it.bx();
    const uint32_t tid = (uint32_t) it.tid();
    if (t >= a.tokens) {
        return;
    }
    const uint32_t IH = a.n_idx_heads;
    const uint32_t ID = a.indexer_dim;
    const uint32_t BS = a.block_size;
    const uint32_t K  = a.top_k;
    const uint32_t KT = a.kv_tokens;

    float * const    q_red      = q4_lds_take<float>(lds, (size_t) ID);
    float * const    top_scores = q4_lds_take<float>(lds, (size_t) K);
    uint32_t * const top_ids    = q4_lds_take<uint32_t>(lds, (size_t) K);
    float * const    red        = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    // Average IH indexer query heads into q_red[ID].
    const float inv_ih = 1.0f / (float) IH;
    for (uint32_t d = tid; d < ID; d += (uint32_t) NT) {
        float acc = 0.0f;
        for (uint32_t ih = 0u; ih < IH; ++ih) {
            acc = acc + a.q_multi[((size_t) t * IH + ih) * ID + d];
        }
        const float v = acc * inv_ih;
        q_red[d]      = v;
        if (a.q_reduced != nullptr) {
            a.q_reduced[(size_t) t * ID + d] = v;
        }
    }
    for (uint32_t k = tid; k < K; k += (uint32_t) NT) {
        top_scores[k] = q4_neg_inf();
        top_ids[k]    = 0xffffffffu;
    }
    q4_sync(it);

    const uint32_t n_blocks  = (KT + BS - 1u) / BS;
    const float    idx_scale = 1.0f / q4_sqrtf((float) ID);
    const uint32_t abs_p     = a.pos_offset + t;
    const uint32_t n_g16     = (uint32_t) (NT / 16);
    const uint32_t g16       = (uint32_t) q4_group16(it);
    const uint32_t l16       = (uint32_t) q4_lane16(it);

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint32_t first     = b * BS;
        const uint32_t last      = (first + BS < KT) ? (first + BS) : KT;
        const uint32_t valid_end = a.causal ? ((last < abs_p + 1u) ? last : (abs_p + 1u)) : last;
        if (valid_end <= first) {
            continue;
        }
        float local_best = q4_neg_inf();
        for (uint32_t base = first; base < valid_end; base += n_g16) {
            const uint32_t j    = base + g16;
            const bool     live = j < valid_end;
            float          dot  = 0.0f;
            if (live) {
                const float * const kj = a.k_idx + (size_t) j * ID;
                for (uint32_t i = l16; i < ID; i += 16u) {
                    dot = dot + q_red[i] * kj[i];
                }
            }
            const float s = q4_sum16(it, dot) * idx_scale;
            if (live && l16 == 0u && s > local_best) {
                local_best = s;
            }
        }
        const float blk_best = q4_block_max<NT>(it, local_best, red);
        if (tid == 0u) {
            uint32_t pos = K;
            for (uint32_t p = 0u; p < K; ++p) {
                if (top_ids[p] == 0xffffffffu || blk_best > top_scores[p]) {
                    pos = p;
                    break;
                }
            }
            if (pos < K) {
                for (uint32_t p = K - 1u; p > pos; --p) {
                    top_scores[p] = top_scores[p - 1u];
                    top_ids[p]    = top_ids[p - 1u];
                }
                top_scores[pos] = blk_best;
                top_ids[pos]    = b;
            }
        }
        q4_sync(it);
    }

    for (uint32_t k = tid; k < K; k += (uint32_t) NT) {
        a.selected[(size_t) t * K + k] = (int32_t) top_ids[k];
        if (a.selected_sc != nullptr) {
            a.selected_sc[(size_t) t * K + k] = top_scores[k];
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 3. Batched Hadamard-Rotated FP4 KV Ring / Spill Pack & Unpack (W5)

struct q4a_kv_hadamard_fp4 {
    uint32_t        n_tokens    = 0;
    uint32_t        values      = 0;   // power-of-two in [16, 4096]
    uint32_t        ring_cells  = 0;
    uint32_t        seed        = 0;
    const uint64_t * positions  = nullptr;  // [n_tokens]
    const float *   k_in        = nullptr;  // pack: [n_tokens, values]
    const float *   v_in        = nullptr;  // pack: [n_tokens, values]
    float *         k_out       = nullptr;  // unpack: [n_tokens, values]
    float *         v_out       = nullptr;  // unpack: [n_tokens, values]
    uint8_t *       ring_k      = nullptr;  // [ring_cells, row_bytes]
    uint8_t *       ring_v      = nullptr;  // [ring_cells, row_bytes]
    uint8_t *       spill_k     = nullptr;  // optional [n_tokens, row_bytes]
    uint8_t *       spill_v     = nullptr;  // optional [n_tokens, row_bytes]
    const uint8_t * evict_mask  = nullptr;  // optional [n_tokens] (pack: spill old slot; unpack: read spill)
};

constexpr int q4k_kv_had_nt = 256;

Q4_HD size_t q4a_kv_had_lds(uint32_t values) {
    return q4a_lds_step(0u, (size_t) values * sizeof(float));
}

template <int NT>
Q4_DEV void q4k_kv_hadamard_fp4_pack(const q4_item & it, unsigned char * lds, const q4a_kv_hadamard_fp4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_kv_hadamard_fp4_pack: NT multiple of 64");
    const uint32_t ti = (uint32_t) it.bx();
    const uint32_t kv = (uint32_t) it.by();  // 0 = K, 1 = V
    if (ti >= a.n_tokens || kv >= 2u) {
        return;
    }
    const uint32_t  tid      = (uint32_t) it.tid();
    const uint32_t  n        = a.values;
    const size_t    rbytes   = (size_t) (n >> 4) * 9u;
    const uint64_t  slot     = a.positions[ti] % (uint64_t) a.ring_cells;
    uint8_t * const ring_dst = (kv == 0u ? a.ring_k : a.ring_v) + slot * rbytes;
    uint8_t * const sp_dst   = (kv == 0u ? a.spill_k : a.spill_v);

    if (a.evict_mask != nullptr && a.evict_mask[ti] != 0u && sp_dst != nullptr) {
        uint8_t * const sp_row = sp_dst + (size_t) ti * rbytes;
        for (size_t b = tid; b < rbytes; b += (size_t) NT) {
            sp_row[b] = ring_dst[b];
        }
        q4_sync(it);
    }

    float * const       buf = q4_lds_take<float>(lds, (size_t) n);
    const float * const src = (kv == 0u ? a.k_in : a.v_in) + (size_t) ti * n;
    for (uint32_t i = tid; i < n; i += (uint32_t) NT) {
        buf[i] = src[i] * q4w34_sign_of(i, a.seed);
    }
    q4_sync(it);
    q4w34_fwht_lds<NT>(it, buf, n);

    const uint32_t nblk = n >> 4;
    for (uint32_t b = tid; b < nblk; b += (uint32_t) NT) {
        q4w34_encode_nvfp4_block(buf + (size_t) b * 16u, ring_dst + (size_t) b * 9u);
    }
}

template <int NT>
Q4_DEV void q4k_kv_hadamard_fp4_unpack(const q4_item & it, unsigned char * lds, const q4a_kv_hadamard_fp4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_kv_hadamard_fp4_unpack: NT multiple of 64");
    const uint32_t ti = (uint32_t) it.bx();
    const uint32_t kv = (uint32_t) it.by();  // 0 = K, 1 = V
    if (ti >= a.n_tokens || kv >= 2u) {
        return;
    }
    const uint32_t tid      = (uint32_t) it.tid();
    const uint32_t n        = a.values;
    const size_t   rbytes   = (size_t) (n >> 4) * 9u;
    const bool     use_sp   = (a.evict_mask != nullptr && a.evict_mask[ti] != 0u);
    const uint8_t * src_row = nullptr;
    if (use_sp) {
        src_row = (kv == 0u ? a.spill_k : a.spill_v) + (size_t) ti * rbytes;
    } else {
        const uint64_t slot = a.positions[ti] % (uint64_t) a.ring_cells;
        src_row             = (kv == 0u ? a.ring_k : a.ring_v) + slot * rbytes;
    }

    float * const buf = q4_lds_take<float>(lds, (size_t) n);
    for (uint32_t i = tid; i < n; i += (uint32_t) NT) {
        const uint8_t * const b   = src_row + (size_t) (i >> 4) * 9u;
        const uint32_t        sub = i & 15u;
        const uint8_t         by  = b[1u + (sub >> 1)];
        const uint8_t         nib = (sub & 1u) ? (uint8_t) (by >> 4) : (uint8_t) (by & 0x0fu);
        buf[i]                    = q4w_fp4_to_f32(nib) * q4w_e4m3_to_f32(b[0]);
    }
    q4_sync(it);
    q4w34_fwht_lds<NT>(it, buf, n);

    float * const dst = (kv == 0u ? a.k_out : a.v_out) + (size_t) ti * n;
    for (uint32_t i = tid; i < n; i += (uint32_t) NT) {
        dst[i] = buf[i] * q4w34_sign_of(i, a.seed);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 4. Clean-Room EXL3 & MXFP8 GPU Decode + GEMV Kernels (W5)

enum : uint32_t {
    q4_exl3_mode_registry      = 0u,  // maya::quantreg::exl3: 256 vals / 130B (FP16 scale + signed 4-bit * 0.25)
    q4_exl3_mode_tile_hadamard = 1u,  // clean-room 16x16 Hadamard-rotated tile EXL3 (2D 16-pt FWHT + sign flip)
};

struct q4a_exl3_op {
    const uint8_t * w         = nullptr;  // [n_out, (n_in/256) * 130]
    const float *   x         = nullptr;  // GEMV only: [T, ldx]
    float *         y         = nullptr;  // decode: [n_out, ldy]; GEMV: [T, ldy]
    uint32_t        n_in      = 0;        // multiple of 256
    uint32_t        n_out     = 0;
    uint32_t        T         = 1;        // GEMV batch rows
    uint32_t        ldx       = 0;
    uint32_t        ldy       = 0;
    uint32_t        mode      = q4_exl3_mode_registry;
    uint32_t        had_seed  = 0;        // sign-flip seed for tile_hadamard mode
    float           scale     = 1.0f;
};

constexpr int q4k_exl3_nt = 256;

// Clean-room 2D 16x16 inverse Walsh-Hadamard transform on a 256-value tile in LDS (16x16 = 256 threads).
template <int NT>
Q4_DEV void q4w567_exl3_tile_hadamard_2d(const q4_item & it, float * tile, uint32_t seed) {
    static_assert(NT == 256, "q4w567_exl3_tile_hadamard_2d: NT must be 256");
    const uint32_t tid = (uint32_t) it.tid();
    const uint32_t r   = tid >> 4;
    const uint32_t c   = tid & 15u;
    // Row 16-point FWHT
    for (uint32_t len = 1u; len < 16u; len <<= 1) {
        const uint32_t partner = c ^ len;
        const float    a       = tile[(r << 4) | c];
        const float    b       = tile[(r << 4) | partner];
        q4_sync(it);
        tile[(r << 4) | c] = ((c & len) == 0u) ? (a + b) : (b - a);
        q4_sync(it);
    }
    // Column 16-point FWHT
    for (uint32_t len = 1u; len < 16u; len <<= 1) {
        const uint32_t partner = r ^ len;
        const float    a       = tile[(r << 4) | c];
        const float    b       = tile[(partner << 4) | c];
        q4_sync(it);
        tile[(r << 4) | c] = ((r & len) == 0u) ? (a + b) : (b - a);
        q4_sync(it);
    }
    // 2D orthonormal factor 1 / sqrt(256) = 1 / 16 and tile sign flip.
    tile[tid] = tile[tid] * 0.0625f * q4w34_sign_of(tid, seed);
    q4_sync(it);
}

Q4_HD size_t q4a_exl3_lds(uint32_t mode, bool is_gemv) {
    size_t b = 0;
    if (mode == q4_exl3_mode_tile_hadamard) {
        b = q4a_lds_step(b, 256u * sizeof(float));
    }
    if (is_gemv) {
        b = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(q4k_exl3_nt) * sizeof(float));
    }
    return b;
}

template <int NT>
Q4_DEV void q4k_exl3_decode(const q4_item & it, unsigned char * lds, const q4a_exl3_op a) {
    static_assert(NT == 256, "q4k_exl3_decode: NT must be 256");
    const uint32_t blk_i = (uint32_t) it.bx();
    const uint32_t tid   = (uint32_t) it.tid();
    const uint32_t nblk  = a.n_in >> 8;
    if (blk_i >= nblk) {
        return;
    }
    const size_t  rbytes = (size_t) nblk * 130u;
    float * const tile   = (a.mode == q4_exl3_mode_tile_hadamard) ? q4_lds_take<float>(lds, 256u) : nullptr;
    for (uint32_t row = (uint32_t) it.by(); row < a.n_out; row += (uint32_t) it.nby()) {
        const uint8_t * const src  = a.w + (size_t) row * rbytes + (size_t) blk_i * 130u;
        const float           sc   = q4w_half_to_f32(q4w_ld16(src)) * a.scale;
        const uint8_t         by   = src[2u + (tid >> 1)];
        const uint8_t         nib  = (tid & 1u) ? (uint8_t) (by >> 4) : (uint8_t) (by & 0x0fu);
        const int32_t         code = (int32_t) nib - 8;
        const float           raw  = ((float) code * 0.25f) * sc;
        float * const         dst  = a.y + (size_t) row * a.ldy + (size_t) blk_i * 256u;

        if (tile != nullptr) {
            tile[tid] = raw;
            q4_sync(it);
            q4w567_exl3_tile_hadamard_2d<NT>(it, tile, a.had_seed ^ (row * 131u + blk_i));
            dst[tid] = tile[tid];
            q4_sync(it);
        } else {
            dst[tid] = raw;
        }
    }
}

template <int NT>
Q4_DEV void q4k_exl3_gemv(const q4_item & it, unsigned char * lds, const q4a_exl3_op a) {
    static_assert(NT == 256, "q4k_exl3_gemv: NT must be 256");
    const uint32_t row = (uint32_t) it.bx();
    const uint32_t t   = (uint32_t) it.by();
    const uint32_t tid = (uint32_t) it.tid();
    if (row >= a.n_out || t >= a.T) {
        return;
    }
    float * const tile = (a.mode == q4_exl3_mode_tile_hadamard) ? q4_lds_take<float>(lds, 256u) : nullptr;
    float * const red  = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    const uint32_t        nblk   = a.n_in >> 8;
    const size_t          rbytes = (size_t) nblk * 130u;
    const uint8_t * const wrow   = a.w + (size_t) row * rbytes;
    const float * const   xr     = a.x + (size_t) t * a.ldx;

    float acc = 0.0f;
    for (uint32_t bi = 0u; bi < nblk; ++bi) {
        const uint8_t * const src  = wrow + (size_t) bi * 130u;
        const float           sc   = q4w_half_to_f32(q4w_ld16(src)) * a.scale;
        const uint8_t         by   = src[2u + (tid >> 1)];
        const uint8_t         nib  = (tid & 1u) ? (uint8_t) (by >> 4) : (uint8_t) (by & 0x0fu);
        const int32_t         code = (int32_t) nib - 8;
        float                 wv   = ((float) code * 0.25f) * sc;
        if (tile != nullptr) {
            tile[tid] = wv;
            q4_sync(it);
            q4w567_exl3_tile_hadamard_2d<NT>(it, tile, a.had_seed ^ (row * 131u + bi));
            wv = tile[tid];
        }
        acc = acc + wv * xr[(size_t) bi * 256u + tid];
    }
    const float sum = q4_block_sum16<NT>(it, acc, red);
    if (tid == 0u) {
        a.y[(size_t) t * a.ldy + row] = sum;
    }
}

// Clean-room OCP MXFP8 (33 bytes / 32 values: 1B UE8M0 + 32B E4M3FN) GPU decode & GEMV.
struct q4a_mxfp8_op {
    const uint8_t * w     = nullptr;  // [n_out, (n_in/32) * 33]
    const float *   x     = nullptr;  // GEMV only: [T, ldx]
    float *         y     = nullptr;  // decode: [n_out, ldy]; GEMV: [T, ldy]
    uint32_t        n_in  = 0;        // multiple of 32
    uint32_t        n_out = 0;
    uint32_t        T     = 1;
    uint32_t        ldx   = 0;
    uint32_t        ldy   = 0;
    float           scale = 1.0f;
};

constexpr int q4k_mxfp8_nt = 256;

template <int NT>
Q4_DEV void q4k_mxfp8_decode(const q4_item & it, unsigned char * lds, const q4a_mxfp8_op a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_mxfp8_decode: NT multiple of 64");
    (void) lds;
    const uint32_t col = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    if (col >= a.n_in) {
        return;
    }
    const size_t rbytes = (size_t) (a.n_in >> 5) * 33u;
    for (uint32_t row = (uint32_t) it.by(); row < a.n_out; row += (uint32_t) it.nby()) {
        const uint8_t * const blk = a.w + (size_t) row * rbytes + (size_t) (col >> 5) * 33u;
        const float           sc  = q4w_ue8m0_to_f32(blk[0]) * a.scale;
        a.y[(size_t) row * a.ldy + col] = q4w_e4m3_to_f32(blk[1u + (col & 31u)]) * sc;
    }
}

template <int NT>
Q4_DEV void q4k_mxfp8_gemv(const q4_item & it, unsigned char * lds, const q4a_mxfp8_op a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_mxfp8_gemv: NT multiple of 64");
    (void) lds;
    constexpr uint32_t rows_bg = (uint32_t) (NT / 16);
    const uint32_t     g16     = (uint32_t) q4_group16(it);
    const uint32_t     l16     = (uint32_t) q4_lane16(it);
    const uint32_t     row     = (uint32_t) it.bx() * rows_bg + g16;
    const uint32_t     t       = (uint32_t) it.by();
    if (t >= a.T) {
        return;
    }
    const bool            live   = (row < a.n_out);
    const uint32_t        nblk   = a.n_in >> 5;
    const size_t          rbytes = (size_t) nblk * 33u;
    const uint8_t * const wrow   = live ? (a.w + (size_t) row * rbytes) : nullptr;
    const float * const   xr     = a.x + (size_t) t * a.ldx;

    float acc = 0.0f;
    if (live) {
        for (uint32_t bi = 0u; bi < nblk; ++bi) {
            const uint8_t * const blk = wrow + (size_t) bi * 33u;
            const float           sc  = q4w_ue8m0_to_f32(blk[0]) * a.scale;
            const uint32_t        i0  = l16 * 2u;
            const float           w0  = q4w_e4m3_to_f32(blk[1u + i0]) * sc;
            const float           w1  = q4w_e4m3_to_f32(blk[1u + i0 + 1u]) * sc;
            acc                       = acc + w0 * xr[(size_t) bi * 32u + i0];
            acc                       = acc + w1 * xr[(size_t) bi * 32u + i0 + 1u];
        }
    }
    const float sum = q4_sum16(it, acc);
    if (live && l16 == 0u) {
        a.y[(size_t) t * a.ldy + row] = sum;
    }
}

// ================================================================================================================
// WAVE 6 KERNELS
// ================================================================================================================

// ----------------------------------------------------------------------------------------------------------------
// 5. Compressed FP4 / FP8 MLA KV Quantize, Dequantize & Fused Latent Attention (+ Optional DSA Candidates)

struct q4a_mla_kv_codec {
    uint32_t        n_tokens  = 0;
    uint32_t        rank      = 0;  // kv_lora_rank (multiple of 16 for FP4, 32 for FP8)
    uint32_t        format    = MAYA_KV_MLA_FP4;  // MAYA_KV_MLA_FP4 or MAYA_KV_MLA_FP8
    uint32_t        cap       = 0;  // ring/cache capacity (0 = linear n_tokens)
    const uint64_t * positions = nullptr;  // optional [n_tokens] when cap > 0
    const float *   src       = nullptr;  // quantize input [n_tokens, rank]
    float *         dst       = nullptr;  // dequantize output [n_tokens, rank]
    uint8_t *       encoded   = nullptr;  // quantize output [cap_or_n, row_bytes]
    const uint8_t * encoded_r = nullptr;  // dequantize input [cap_or_n, row_bytes]
};

constexpr int q4k_mla_kv_nt = 256;

template <int NT>
Q4_DEV void q4k_mla_kv_quant(const q4_item & it, unsigned char * lds, const q4a_mla_kv_codec a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_mla_kv_quant: NT multiple of 64");
    (void) lds;
    const uint32_t ti = (uint32_t) it.by();
    if (ti >= a.n_tokens) {
        return;
    }
    const uint32_t        bi     = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    const uint64_t        slot   = (a.cap > 0u && a.positions != nullptr) ? (a.positions[ti] % (uint64_t) a.cap) : (uint64_t) ti;
    const size_t          rbytes = q4w34_kv_row_bytes(a.format, a.rank);
    const float * const   sr     = a.src + (size_t) ti * a.rank;
    uint8_t * const       dr     = a.encoded + slot * rbytes;

    if (a.format == MAYA_KV_MLA_FP4) {
        if (bi < (a.rank >> 4)) {
            q4w34_encode_nvfp4_block(sr + (size_t) bi * 16u, dr + (size_t) bi * 9u);
        }
    } else if (a.format == MAYA_KV_MLA_FP8) {
        if (bi < (a.rank >> 5)) {
            q4w34_encode_mxfp8_block(sr + (size_t) bi * 32u, dr + (size_t) bi * 33u);
        }
    }
}

template <int NT>
Q4_DEV void q4k_mla_kv_dequant(const q4_item & it, unsigned char * lds, const q4a_mla_kv_codec a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_mla_kv_dequant: NT multiple of 64");
    (void) lds;
    const uint32_t ti = (uint32_t) it.by();
    const uint32_t i  = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    if (ti >= a.n_tokens || i >= a.rank) {
        return;
    }
    const uint64_t        slot   = (a.cap > 0u && a.positions != nullptr) ? (a.positions[ti] % (uint64_t) a.cap) : (uint64_t) ti;
    const size_t          rbytes = q4w34_kv_row_bytes(a.format, a.rank);
    const uint8_t * const sr     = a.encoded_r + slot * rbytes;
    float * const         dr     = a.dst + (size_t) ti * a.rank;

    if (a.format == MAYA_KV_MLA_FP4) {
        const uint8_t * const b   = sr + (size_t) (i >> 4) * 9u;
        const uint32_t        sub = i & 15u;
        const uint8_t         by  = b[1u + (sub >> 1)];
        const uint8_t         nib = (sub & 1u) ? (uint8_t) (by >> 4) : (uint8_t) (by & 0x0fu);
        dr[i]                     = q4w_fp4_to_f32(nib) * q4w_e4m3_to_f32(b[0]);
    } else if (a.format == MAYA_KV_MLA_FP8) {
        const uint8_t * const b = sr + (size_t) (i >> 5) * 33u;
        dr[i]                   = q4w_e4m3_to_f32(b[1u + (i & 31u)]) * q4w_ue8m0_to_f32(b[0]);
    }
}

// Fused compressed FP4/FP8 MLA latent attention with optional DSA candidate list & sinks.
struct q4a_mla_compressed_attn {
    uint32_t        tokens        = 0;
    uint32_t        kv_tokens     = 0;
    uint32_t        n_head        = 0;
    uint32_t        qk_nope_dim   = 0;
    uint32_t        qk_rope_dim   = 0;
    uint32_t        v_head_dim    = 0;
    uint32_t        kv_lora_rank  = 0;
    uint32_t        kv_format     = MAYA_KV_MLA_FP4;  // MAYA_KV_MLA_FP4 or MAYA_KV_MLA_FP8
    uint32_t        causal        = 1;
    uint32_t        pos_offset    = 0;  // absolute position of query 0
    uint32_t        n_sinks       = 0;
    uint32_t        cand_top_k    = 0;  // 0 = dense causal/full; >0 = attend only over cand_idx[t, 0..cand_top_k)
    uint32_t        l2_clip       = 0;
    float           l2_clip_value = 0.0f;
    float           scale         = 0.0f;
    const float *   q_nope        = nullptr;  // [tokens, n_head, qk_nope_dim]
    const float *   q_rope        = nullptr;  // [tokens, n_head, qk_rope_dim]
    const uint8_t * kv_latent_enc = nullptr;  // [kv_tokens, row_bytes(kv_format, kv_lora_rank)]
    const float *   k_rope        = nullptr;  // [kv_tokens, qk_rope_dim]
    const float *   w_uk          = nullptr;  // optional [n_head, qk_nope_dim, kv_lora_rank]
    const float *   w_uv          = nullptr;  // optional [n_head, v_head_dim, kv_lora_rank]
    const float *   sinks         = nullptr;  // optional [n_head, n_sinks]
    const int32_t * cand_idx      = nullptr;  // optional [tokens, cand_top_k]
    float *         out           = nullptr;  // [tokens, n_head, v_head_dim]
};

constexpr int q4k_mla_comp_nt = 256;

Q4_HD size_t q4a_mla_comp_lds(int32_t nt, const q4a_mla_compressed_attn & a) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) a.kv_lora_rank * sizeof(float));  // s_qabs
    b        = q4a_lds_step(b, (size_t) a.qk_rope_dim * sizeof(float));   // s_qr
    b        = q4a_lds_step(b, (size_t) a.kv_lora_rank * sizeof(float));  // s_olat
    b        = q4a_lds_step(b, (size_t) a.kv_lora_rank * sizeof(float));  // s_kdec (1 decoded latent row)
    b        = q4a_lds_step(b, (size_t) a.qk_nope_dim * sizeof(float));   // s_qn_tmp
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    return b;
}

Q4_DEV float q4w567_decode_mla_elem(uint32_t fmt, const uint8_t * row, uint32_t r) {
    if (fmt == MAYA_KV_MLA_FP4) {
        const uint8_t * const b   = row + (size_t) (r >> 4) * 9u;
        const uint32_t        sub = r & 15u;
        const uint8_t         by  = b[1u + (sub >> 1)];
        const uint8_t         nib = (sub & 1u) ? (uint8_t) (by >> 4) : (uint8_t) (by & 0x0fu);
        return q4w_fp4_to_f32(nib) * q4w_e4m3_to_f32(b[0]);
    }
    const uint8_t * const b = row + (size_t) (r >> 5) * 33u;
    return q4w_e4m3_to_f32(b[1u + (r & 31u)]) * q4w_ue8m0_to_f32(b[0]);
}

template <int NT>
Q4_DEV void q4k_mla_compressed_attn(const q4_item & it, unsigned char * lds, const q4a_mla_compressed_attn a) {
    static_assert(NT == 256, "q4k_mla_compressed_attn: NT must be 256");
    const uint32_t h   = (uint32_t) it.bx();
    const uint32_t t   = (uint32_t) it.by();
    const uint32_t tid = (uint32_t) it.tid();
    if (h >= a.n_head || t >= a.tokens) {
        return;
    }
    const uint32_t DN     = a.qk_nope_dim;
    const uint32_t DR     = a.qk_rope_dim;
    const uint32_t DV     = a.v_head_dim;
    const uint32_t R      = a.kv_lora_rank;
    const size_t   rbytes = q4w34_kv_row_bytes(a.kv_format, R);
    const float    scale  = (a.scale > 0.0f) ? a.scale : (1.0f / q4_sqrtf((float) (DN + DR)));

    float * const s_qabs = q4_lds_take<float>(lds, (size_t) R);
    float * const s_qr   = q4_lds_take<float>(lds, (size_t) DR);
    float * const s_olat = q4_lds_take<float>(lds, (size_t) R);
    float * const s_kdec = q4_lds_take<float>(lds, (size_t) R);
    float * const s_qn   = q4_lds_take<float>(lds, (size_t) DN);
    float * const red    = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    const float * const qn_src = a.q_nope + ((size_t) t * a.n_head + h) * DN;
    const float * const qr_src = a.q_rope + ((size_t) t * a.n_head + h) * DR;

    float q_sq = 0.0f;
    for (uint32_t i = tid; i < DN; i += (uint32_t) NT) {
        const float v = qn_src[i];
        s_qn[i]       = v;
        q_sq          = q_sq + v * v;
    }
    for (uint32_t i = tid; i < DR; i += (uint32_t) NT) {
        const float v = qr_src[i];
        s_qr[i]       = v;
        q_sq          = q_sq + v * v;
    }
    q4_sync(it);

    if (a.l2_clip != 0u && a.l2_clip_value > 0.0f) {
        const float q_norm = q4_sqrtf(q4_block_sum16<NT>(it, q_sq, red));
        if (q_norm > a.l2_clip_value) {
            const float s = a.l2_clip_value / q_norm;
            for (uint32_t i = tid; i < DN; i += (uint32_t) NT) {
                s_qn[i] *= s;
            }
            for (uint32_t i = tid; i < DR; i += (uint32_t) NT) {
                s_qr[i] *= s;
            }
        }
        q4_sync(it);
    }

    // Absorb W_uk into s_qabs[R]: s_qabs[r] = sum_{i=0..DN-1} s_qn[i] * W_uk[h, i, r]
    if (a.w_uk != nullptr) {
        const float * const wuk = a.w_uk + (size_t) h * DN * R;
        for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
            float acc = 0.0f;
            for (uint32_t i = 0u; i < DN; ++i) {
                acc = acc + s_qn[i] * wuk[(size_t) i * R + r];
            }
            s_qabs[r] = acc;
        }
    } else {
        for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
            s_qabs[r] = s_qn[r];
        }
    }
    for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
        s_olat[r] = 0.0f;
    }
    q4_sync(it);

    const uint32_t abs_p = a.pos_offset + t;
    const uint32_t limit = a.causal ? ((abs_p + 1u < a.kv_tokens) ? (abs_p + 1u) : a.kv_tokens) : a.kv_tokens;
    const uint32_t n_it  = (a.cand_idx != nullptr && a.cand_top_k > 0u) ? a.cand_top_k : limit;

    float m_cur = q4_neg_inf();
    float l_cur = 0.0f;

    for (uint32_t step = 0u; step < n_it; ++step) {
        int32_t j_signed = (int32_t) step;
        if (a.cand_idx != nullptr && a.cand_top_k > 0u) {
            j_signed = a.cand_idx[(size_t) t * a.cand_top_k + step];
        }
        if (j_signed < 0 || (uint32_t) j_signed >= limit) {
            continue;
        }
        const uint32_t        j   = (uint32_t) j_signed;
        const uint8_t * const enc = a.kv_latent_enc + (size_t) j * rbytes;
        const float * const   kr  = a.k_rope + (size_t) j * DR;

        float dot = 0.0f;
        for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
            const float kv = q4w567_decode_mla_elem(a.kv_format, enc, r);
            s_kdec[r]      = kv;
            dot            = dot + s_qabs[r] * kv;
        }
        for (uint32_t i = tid; i < DR; i += (uint32_t) NT) {
            dot = dot + s_qr[i] * kr[i];
        }
        const float score = q4_block_sum16<NT>(it, dot, red) * scale;
        q4_sync(it);

        const float m_new = (score > m_cur) ? score : m_cur;
        const float alpha = (l_cur > 0.0f) ? q4x_expf(m_cur - m_new) : 0.0f;
        const float p_j   = q4x_expf(score - m_new);
        l_cur             = l_cur * alpha + p_j;
        m_cur             = m_new;

        for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
            s_olat[r] = s_olat[r] * alpha + p_j * s_kdec[r];
        }
        q4_sync(it);
    }

    // Optional attention sinks absorb softmax mass without contributing to V.
    if (a.n_sinks > 0u && a.sinks != nullptr) {
        const float * const sh = a.sinks + (size_t) h * a.n_sinks;
        for (uint32_t si = 0u; si < a.n_sinks; ++si) {
            const float sv    = sh[si];
            const float m_new = (sv > m_cur) ? sv : m_cur;
            const float alpha = (l_cur > 0.0f) ? q4x_expf(m_cur - m_new) : 0.0f;
            const float ps    = q4x_expf(sv - m_new);
            l_cur             = l_cur * alpha + ps;
            m_cur             = m_new;
            for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
                s_olat[r] = s_olat[r] * alpha;
            }
            q4_sync(it);
        }
    }

    const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
        s_olat[r] = s_olat[r] * inv_l;
    }
    q4_sync(it);

    float * const dst = a.out + ((size_t) t * a.n_head + h) * DV;
    if (a.w_uv != nullptr) {
        const float * const wuv = a.w_uv + (size_t) h * DV * R;
        for (uint32_t i = tid; i < DV; i += (uint32_t) NT) {
            float acc = 0.0f;
            for (uint32_t r = 0u; r < R; ++r) {
                acc = acc + wuv[(size_t) i * R + r] * s_olat[r];
            }
            dst[i] = acc;
        }
    } else {
        for (uint32_t i = tid; i < DV; i += (uint32_t) NT) {
            dst[i] = s_olat[i];
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 6. DSA Indexer GPU Kernel (W6 & W7)

struct q4a_dsa_indexer {
    uint32_t      tokens       = 0;
    uint32_t      kv_tokens    = 0;
    uint32_t      n_idx_heads  = 0;
    uint32_t      indexer_dim  = 0;
    uint32_t      top_k        = 0;
    uint32_t      causal       = 1;
    uint32_t      pos_offset   = 0;
    float         scale        = 0.0f;  // <= 0 uses 1 / sqrt(indexer_dim)
    float         eps          = 1e-6f;
    const float * q_idx        = nullptr;  // [tokens, n_idx_heads, indexer_dim]
    const float * k_idx        = nullptr;  // [kv_tokens, indexer_dim]
    const float * k_norm_w     = nullptr;  // optional [indexer_dim] (RMSNorm weight on k_idx)
    const float * k_norm_b     = nullptr;  // optional [indexer_dim] (additive bias on k_idx)
    const float * head_weights = nullptr;  // optional [tokens, n_idx_heads] (1.0 when null)
    int32_t *     selected_idx = nullptr;  // [tokens, top_k]
    float *       selected_sc  = nullptr;  // optional [tokens, top_k]
};

constexpr int q4k_dsa_nt = 128;

Q4_HD size_t q4a_dsa_lds(int32_t nt, uint32_t indexer_dim, uint32_t top_k) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) indexer_dim * sizeof(float));       // k_normed
    b        = q4a_lds_step(b, (size_t) top_k * sizeof(float));             // top_scores
    b        = q4a_lds_step(b, (size_t) top_k * sizeof(uint32_t));          // top_ids
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    return b;
}

template <int NT>
Q4_DEV void q4k_dsa_indexer(const q4_item & it, unsigned char * lds, const q4a_dsa_indexer a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_dsa_indexer: NT multiple of 64");
    const uint32_t t   = (uint32_t) it.bx();
    const uint32_t tid = (uint32_t) it.tid();
    if (t >= a.tokens) {
        return;
    }
    const uint32_t IH    = a.n_idx_heads;
    const uint32_t ID    = a.indexer_dim;
    const uint32_t K     = a.top_k;
    const float    scale = (a.scale > 0.0f) ? a.scale : (1.0f / q4_sqrtf((float) ID));
    const uint32_t abs_p = a.pos_offset + t;
    const uint32_t limit = a.causal ? ((abs_p + 1u < a.kv_tokens) ? (abs_p + 1u) : a.kv_tokens) : a.kv_tokens;

    float * const    k_buf      = q4_lds_take<float>(lds, (size_t) ID);
    float * const    top_scores = q4_lds_take<float>(lds, (size_t) K);
    uint32_t * const top_ids    = q4_lds_take<uint32_t>(lds, (size_t) K);
    float * const    red        = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    for (uint32_t k = tid; k < K; k += (uint32_t) NT) {
        top_scores[k] = q4_neg_inf();
        top_ids[k]    = 0xffffffffu;
    }
    q4_sync(it);

    for (uint32_t j = 0u; j < limit; ++j) {
        const float * const kj = a.k_idx + (size_t) j * ID;
        if (a.k_norm_w != nullptr || a.k_norm_b != nullptr) {
            float sq = 0.0f;
            for (uint32_t d = tid; d < ID; d += (uint32_t) NT) {
                const float v = kj[d];
                sq            = sq + v * v;
            }
            const float inv = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq, red) / (float) ID + a.eps);
            q4_sync(it);
            for (uint32_t d = tid; d < ID; d += (uint32_t) NT) {
                float v = kj[d] * inv;
                if (a.k_norm_w != nullptr) {
                    v = v * a.k_norm_w[d];
                }
                if (a.k_norm_b != nullptr) {
                    v = v + a.k_norm_b[d];
                }
                k_buf[d] = v;
            }
        } else {
            for (uint32_t d = tid; d < ID; d += (uint32_t) NT) {
                k_buf[d] = kj[d];
            }
        }
        q4_sync(it);

        // Multi-head ReLU-weighted score aggregation across IH indexer heads.
        float total_score = 0.0f;
        for (uint32_t ih = 0u; ih < IH; ++ih) {
            const float * const qh  = a.q_idx + ((size_t) t * IH + ih) * ID;
            float               dot = 0.0f;
            for (uint32_t d = tid; d < ID; d += (uint32_t) NT) {
                dot = dot + qh[d] * k_buf[d];
            }
            const float s_h = q4_block_sum16<NT>(it, dot, red) * scale;
            q4_sync(it);
            const float relu_s = (s_h > 0.0f) ? s_h : 0.0f;
            const float hw     = (a.head_weights != nullptr) ? a.head_weights[(size_t) t * IH + ih] : 1.0f;
            total_score        = total_score + hw * relu_s;
        }

        if (tid == 0u) {
            uint32_t pos = K;
            for (uint32_t p = 0u; p < K; ++p) {
                if (top_ids[p] == 0xffffffffu || total_score > top_scores[p]) {
                    pos = p;
                    break;
                }
            }
            if (pos < K) {
                for (uint32_t p = K - 1u; p > pos; --p) {
                    top_scores[p] = top_scores[p - 1u];
                    top_ids[p]    = top_ids[p - 1u];
                }
                top_scores[pos] = total_score;
                top_ids[pos]    = j;
            }
        }
        q4_sync(it);
    }

    for (uint32_t k = tid; k < K; k += (uint32_t) NT) {
        a.selected_idx[(size_t) t * K + k] = (int32_t) top_ids[k];
        if (a.selected_sc != nullptr) {
            a.selected_sc[(size_t) t * K + k] = top_scores[k];
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 7. MXFP4 Wave32-Friendly GPU Decode & GEMV Kernel (W6)

struct q4a_mxfp4_op {
    q4_wdesc      w{};
    const float * x         = nullptr;  // GEMV: [T, ldx]
    float *       y         = nullptr;  // decode: [n_experts * n_rows, ldy]; GEMV: [T, ldy]
    int32_t       row0      = 0;
    int32_t       n_rows    = 0;
    int32_t       expert0   = 0;
    int32_t       n_experts = 1;
    int32_t       T         = 1;
    int64_t       ldx       = 0;
    int64_t       ldy       = 0;
};

constexpr int q4k_mxfp4_nt = 256;

template <int NT>
Q4_DEV void q4k_mxfp4_decode(const q4_item & it, unsigned char * lds, const q4a_mxfp4_op a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_mxfp4_decode: NT multiple of 64");
    (void) lds;
    const int32_t r   = (int32_t) it.bx();
    const int32_t ex  = (int32_t) it.by();
    const int32_t tid = it.tid();
    if (r >= a.n_rows || ex >= a.n_experts) {
        return;
    }
    const uint8_t * const base = q4w567_matrix_base(a.w, a.expert0 + ex);
    if (base == nullptr) {
        return;
    }
    const uint8_t * const wrow = base + (int64_t) (a.row0 + r) * a.w.row_bytes;
    float * const         dst  = a.y + (int64_t) (ex * a.n_rows + r) * a.ldy;
    const int32_t         nblk = a.w.n_in / 32;

    for (int32_t bi = tid; bi < nblk; bi += NT) {
        float v[32];
        q4d<q4::T_MXFP4>::template run<32>(wrow + (size_t) bi * 17u, 0, v);
        Q4_UNROLL
        for (int32_t j = 0; j < 32; ++j) {
            dst[(size_t) bi * 32u + (size_t) j] = v[j];
        }
    }
}

template <int NT>
Q4_DEV void q4k_mxfp4_gemv(const q4_item & it, unsigned char * lds, const q4a_mxfp4_op a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_mxfp4_gemv: NT multiple of 64");
    (void) lds;
    constexpr int32_t rows_bg = NT / 16;
    const int32_t     g16     = q4_group16(it);
    const int32_t     l16     = q4_lane16(it);
    const int32_t     row     = it.bx() * rows_bg + g16;
    const int32_t     t       = it.by();
    if (t >= a.T) {
        return;
    }
    const bool            live = (row < a.w.n_out);
    const uint8_t * const base = live ? q4w567_matrix_base(a.w, a.expert0) : nullptr;
    const uint8_t * const wrow = (base != nullptr) ? (base + (int64_t) row * a.w.row_bytes) : nullptr;
    const float * const   xr   = a.x + (int64_t) t * a.ldx;
    const int32_t         nblk = a.w.n_in / 32;

    float acc = 0.0f;
    if (wrow != nullptr) {
        for (int32_t bi = 0; bi < nblk; ++bi) {
            float v[2];
            q4d<q4::T_MXFP4>::template run<2>(wrow + (size_t) bi * 17u, l16 * 2, v);
            const size_t xi = (size_t) bi * 32u + (size_t) (l16 * 2);
            acc             = acc + v[0] * xr[xi];
            acc             = acc + v[1] * xr[xi + 1u];
        }
    }
    const float sum = q4_sum16(it, acc);
    if (live && l16 == 0) {
        a.y[(int64_t) t * a.ldy + row] = sum;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 8. Batched --parallel Speculative Verify & Scoring Kernel (W6)

struct q4a_batch_verify {
    uint32_t        n_seq          = 0;
    uint32_t        max_drafts     = 0;        // max drafts per sequence (rows per seq = max_drafts + 1)
    uint32_t        vocab          = 0;
    const uint32_t * n_drafts_seq  = nullptr;  // [n_seq] (each <= max_drafts)
    const float *   logits         = nullptr;  // [n_seq, max_drafts + 1, vocab]
    const uint32_t * draft_tokens  = nullptr;  // [n_seq, max_drafts]
    int32_t *       argmax_out     = nullptr;  // [n_seq, max_drafts + 1] (-1 on non-finite row)
    float *         draft_logprobs = nullptr;  // optional [n_seq, max_drafts]
    uint32_t *      accepted_out   = nullptr;  // [n_seq]
    uint32_t *      emitted_cnt    = nullptr;  // [n_seq]
    uint32_t *      emitted_tokens = nullptr;  // [n_seq, max_drafts + 1]
    float *         seq_lp_sum     = nullptr;  // optional [n_seq]
};

constexpr int q4k_bver_nt = 256;

Q4_HD size_t q4a_bver_argmax_lds(int32_t nt) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(int32_t));
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    return b;
}

template <int NT>
Q4_DEV void q4k_batch_verify_argmax(const q4_item & it, unsigned char * lds, const q4a_batch_verify a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_batch_verify_argmax: NT multiple of 64");
    const uint32_t row = (uint32_t) it.bx();
    const uint32_t seq = (uint32_t) it.by();
    const uint32_t tid = (uint32_t) it.tid();
    const uint32_t stride = a.max_drafts + 1u;
    if (seq >= a.n_seq || row >= stride) {
        return;
    }
    const uint32_t n_d = a.n_drafts_seq[seq];
    if (row > n_d) {
        if (tid == 0u) {
            a.argmax_out[(size_t) seq * stride + row] = -1;
        }
        return;
    }

    float * const   redf = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    int32_t * const redi = q4_lds_take<int32_t>(lds, Q4_RED_FLOATS(NT));
    float * const   redb = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    const float * const lg = a.logits + ((size_t) seq * stride + row) * a.vocab;
    float               bv = q4_neg_inf();
    int32_t             bi = -1;
    float               nf = 0.0f;

    for (uint32_t v = tid; v < a.vocab; v += (uint32_t) NT) {
        const float x = lg[v];
        if (q4w567_is_nonfinite(x)) {
            nf = 1.0f;
        } else if (bi < 0 || x > bv) {
            bv = x;
            bi = (int32_t) v;
        }
    }
    const float bad = q4_block_max<NT>(it, nf, redb);
    q4_sync(it);

    q4m_pick best;
    best.v = bv;
    best.i = bi;
    best   = q4m_pick_block<NT>(it, best, redf, redi);
    q4_sync(it);

    if (tid == 0u) {
        a.argmax_out[(size_t) seq * stride + row] = (bad > 0.0f) ? -1 : best.i;
    }

    if (a.draft_logprobs != nullptr && row < n_d) {
        const uint32_t dtok = a.draft_tokens[(size_t) seq * a.max_drafts + row];
        float          esum = 0.0f;
        if (bad == 0.0f) {
            for (uint32_t v = tid; v < a.vocab; v += (uint32_t) NT) {
                esum = esum + q4x_expf(lg[v] - best.v);
            }
        }
        const float z = q4_block_sum16<NT>(it, esum, redf);
        if (tid == 0u) {
            float lp = q4_neg_inf();
            if (bad == 0.0f && dtok < a.vocab && z > 0.0f) {
                lp = (lg[dtok] - best.v) - q4_logf(z);
            }
            a.draft_logprobs[(size_t) seq * a.max_drafts + row] = lp;
        }
    }
}

template <int NT>
Q4_DEV void q4k_batch_verify_reduce(const q4_item & it, unsigned char * lds, const q4a_batch_verify a) {
    (void) lds;
    const uint32_t seq = (uint32_t) it.bx();
    if (seq >= a.n_seq || it.tid() != 0) {
        return;
    }
    const uint32_t          stride   = a.max_drafts + 1u;
    const uint32_t          n_d      = a.n_drafts_seq[seq];
    const int32_t * const   am       = a.argmax_out + (size_t) seq * stride;
    const uint32_t * const  dt       = a.draft_tokens + (size_t) seq * a.max_drafts;
    uint32_t * const        em       = a.emitted_tokens + (size_t) seq * stride;
    const float * const     lps      = (a.draft_logprobs != nullptr) ? (a.draft_logprobs + (size_t) seq * a.max_drafts) : nullptr;
    uint32_t                accepted = 0u;
    uint32_t                out_n    = 0u;
    bool                    mismatch = false;
    float                   lp_sum   = 0.0f;

    for (uint32_t i = 0u; i < n_d; ++i) {
        const int32_t m = am[i];
        if (m < 0 || dt[i] >= a.vocab) {
            mismatch = true;
            break;
        }
        if (m == (int32_t) dt[i]) {
            em[out_n++] = dt[i];
            ++accepted;
            if (lps != nullptr) {
                lp_sum = lp_sum + lps[i];
            }
        } else {
            em[out_n++] = (uint32_t) m;
            mismatch    = true;
            break;
        }
    }
    if (!mismatch && am[n_d] >= 0) {
        em[out_n++] = (uint32_t) am[n_d];
    }
    a.accepted_out[seq] = accepted;
    a.emitted_cnt[seq]  = out_n;
    if (a.seq_lp_sum != nullptr) {
        a.seq_lp_sum[seq] = lp_sum;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 9. kv_only Prefill-Skip Tail Slice Kernel (W6 C 3.6)

struct q4a_kv_only_slice {
    uint32_t      tokens     = 0;
    uint32_t      n_embd     = 0;
    uint32_t      skip_active = 0;  // non-zero: copy only row tokens-1 to dst[0..n_embd); 0: copy all tokens
    const float * src        = nullptr;  // [tokens, n_embd]
    float *       dst        = nullptr;  // [active_rows, n_embd]
};

constexpr int q4k_kv_slice_nt = 256;

template <int NT>
Q4_DEV void q4k_kv_only_tail_slice(const q4_item & it, unsigned char * lds, const q4a_kv_only_slice a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_kv_only_tail_slice: NT multiple of 64");
    (void) lds;
    const uint32_t c       = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    const uint32_t r       = (uint32_t) it.by();
    const bool     skip    = (a.skip_active != 0u && a.tokens > 1u);
    const uint32_t active  = skip ? 1u : a.tokens;
    const uint32_t t_begin = skip ? (a.tokens - 1u) : 0u;
    if (c >= a.n_embd || r >= active) {
        return;
    }
    a.dst[(size_t) r * a.n_embd + c] = a.src[(size_t) (t_begin + r) * a.n_embd + c];
}

// ================================================================================================================
// WAVE 7 KERNELS
// ================================================================================================================

// ----------------------------------------------------------------------------------------------------------------
// 10. KDA + MLA / Compressed MLA+DSA Layer-Mix GPU Dispatch Descriptor (W7)

enum : uint32_t {
    q4_layer_mix_kda                = 0u,
    q4_layer_mix_mla                = 1u,
    q4_layer_mix_mla_compressed_dsa = 2u,
};

struct q4a_layer_mix_step {
    uint32_t                 kind            = q4_layer_mix_kda;
    uint32_t                 has_hc_mix      = 0;
    uint32_t                 has_pre_norm    = 0;
    uint32_t                 has_dsa         = 0;
    uint32_t                 has_hc_combine  = 0;
    maya_hc_stream_desc      hc_mix{};
    maya_norm_rope_desc      pre_norm{};
    maya_kda_desc            kda{};
    maya_mla_desc            mla{};
    q4a_dsa_indexer          dsa{};
    q4a_mla_compressed_attn  mla_comp{};
    maya_hc_stream_desc      hc_combine{};
};

// ----------------------------------------------------------------------------------------------------------------
// 11. Clean-Room DFlash2 Drafter GPU Kernels (conv_proj, sliding-window BF16 KV attention, selector) (W7/H37)
// Argument structs q4a_dflash2_conv, q4a_dflash2_selector, and q4a_dflash2_attn live in q4a_dflash2.h.

constexpr int q4k_df2_conv_nt = 256;

template <int NT>
Q4_DEV void q4k_dflash2_conv(const q4_item & it, unsigned char * lds, const q4a_dflash2_conv a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_dflash2_conv: NT multiple of 64");
    (void) lds;
    const uint32_t i = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    if (i >= a.width) {
        return;
    }
    const uint32_t n_groups = a.width / a.group_size;
    const uint32_t g        = i / a.group_size;
    const uint32_t K        = a.conv_kernel;
    const float *  b_side   = a.base + (size_t) (a.side * K) * a.width;

    // Traverse backwards per channel so out == in is 100% race-free with zero LDS!
    for (int32_t t = (int32_t) a.block_size - 1; t >= 0; --t) {
        const float * const c_side = a.coeff + ((size_t) t * 2u + a.side) * (size_t) K * n_groups;
        float               acc    = 0.0f;
        for (uint32_t lag = 0u; lag < K; ++lag) {
            if ((uint32_t) t >= lag) {
                const float w = b_side[(size_t) lag * a.width + i] + c_side[(size_t) lag * n_groups + g];
                acc           = acc + w * a.in[(size_t) ((uint32_t) t - lag) * a.width + i];
            }
        }
        a.out[(size_t) t * a.width + i] = acc;
    }
}

constexpr int q4k_df2_sel_nt = 256;

template <int NT>
Q4_DEV void q4k_dflash2_selector_proj(const q4_item & it, unsigned char * lds, const q4a_dflash2_selector a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_dflash2_selector_proj: NT multiple of 64");
    (void) lds;
    constexpr uint32_t rows_bg = (uint32_t) (NT / 16);
    const uint32_t     g16     = (uint32_t) q4_group16(it);
    const uint32_t     l16     = (uint32_t) q4_lane16(it);
    const uint32_t     r       = (uint32_t) it.bx() * rows_bg + g16;
    const uint32_t     lv      = (uint32_t) it.by();
    if (lv >= a.n_levels) {
        return;
    }
    const bool live = (r < a.rank);
    float      acc  = 0.0f;
    if (live) {
        const float * const hrow = a.hidden + (size_t) lv * a.width;
        const float * const wrow = a.w_sel_hid + (size_t) r * a.width;
        for (uint32_t i = l16; i < a.width; i += 16u) {
            acc = acc + wrow[i] * hrow[i];
        }
    }
    const float sum = q4_sum16(it, acc);
    if (live && l16 == 0u) {
        a.proj_out[(size_t) lv * a.rank + r] = sum;
    }
}

Q4_HD size_t q4a_df2_sel_score_lds(uint32_t top_k) {
    return q4a_lds_step(0u, (size_t) top_k * sizeof(float));
}

template <int NT>
Q4_DEV void q4k_dflash2_selector_score(const q4_item & it, unsigned char * lds, const q4a_dflash2_selector a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_dflash2_selector_score: NT multiple of 64");
    const uint32_t lv = (uint32_t) it.bx();
    if (lv >= a.n_levels) {
        return;
    }
    const uint32_t tid     = (uint32_t) it.tid();
    const uint32_t g16     = (uint32_t) q4_group16(it);
    const uint32_t l16     = (uint32_t) q4_lane16(it);
    const uint32_t n_g16   = (uint32_t) (NT / 16);
    float * const  s_score = q4_lds_take<float>(lds, (size_t) a.top_k);

    const float * const h_proj = a.proj_out + (size_t) lv * a.rank;
    const float * const pred   = a.pred_vecs + (size_t) lv * a.rank;

    for (uint32_t base = 0u; base < a.top_k; base += n_g16) {
        const uint32_t k     = base + g16;
        const bool     live  = k < a.top_k;
        float          delta = 0.0f;
        if (live) {
            const float * const succ = a.succ_vecs + ((size_t) lv * a.top_k + k) * a.rank;
            for (uint32_t r = l16; r < a.rank; r += 16u) {
                delta = delta + (pred[r] * succ[r]) * h_proj[r];
            }
        }
        const float dsum = q4_sum16(it, delta);
        if (live && l16 == 0u) {
            const float sc                          = a.unary[(size_t) lv * a.top_k + k] + dsum;
            s_score[k]                              = sc;
            a.scores_out[(size_t) lv * a.top_k + k] = sc;
        }
    }
    q4_sync(it);

    // Thread 0 checks non-finite guard and selects top-(tree_width + 1) children (descending score, ascending shortlist idx).
    if (tid == 0u) {
        int32_t bad = 0;
        for (uint32_t k = 0u; k < a.top_k; ++k) {
            if (q4w567_is_nonfinite(s_score[k])) {
                bad = 1;
            }
        }
        if (a.nonfinite != nullptr) {
            a.nonfinite[lv] = bad;
        }
        const uint32_t pick_n = a.tree_width + 1u;
        int32_t * const dst   = a.children + (size_t) lv * pick_n;
        if (bad != 0) {
            for (uint32_t p = 0u; p < pick_n; ++p) {
                dst[p] = -1;
            }
        } else {
            uint32_t used_mask = 0u;
            for (uint32_t p = 0u; p < pick_n; ++p) {
                float    best_v = q4_neg_inf();
                uint32_t best_k = 0xffffffffu;
                for (uint32_t k = 0u; k < a.top_k; ++k) {
                    if (k < 32u && ((used_mask >> k) & 1u) != 0u) {
                        continue;
                    }
                    // For top_k > 32, fall back to linear exclusion against previously chosen indices.
                    bool already = false;
                    if (k >= 32u) {
                        const int32_t cid = a.cand_ids[(size_t) lv * a.top_k + k];
                        for (uint32_t q = 0u; q < p; ++q) {
                            if (dst[q] == cid) {
                                already = true;
                                break;
                            }
                        }
                    }
                    if (already) {
                        continue;
                    }
                    if (best_k == 0xffffffffu || s_score[k] > best_v) {
                        best_v = s_score[k];
                        best_k = k;
                    }
                }
                if (best_k != 0xffffffffu) {
                    if (best_k < 32u) {
                        used_mask |= (1u << best_k);
                    }
                    dst[p] = a.cand_ids[(size_t) lv * a.top_k + best_k];
                } else {
                    dst[p] = -1;
                }
            }
        }
    }
}

constexpr int q4k_df2_kv_nt   = 256;
constexpr int q4k_df2_attn_nt = 128;

Q4_HD size_t q4a_df2_attn_lds(int32_t nt, uint32_t dim) {
    size_t b = q4a_lds_step(0u, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    if (dim > (uint32_t) nt) {
        b = q4a_lds_step(b, (size_t) dim * sizeof(float));
        b = q4a_lds_step(b, (size_t) dim * sizeof(float));
    }
    return b;
}

template <int NT>
Q4_DEV void q4k_dflash2_kv_store(const q4_item & it, unsigned char * lds, const q4a_dflash2_attn a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_dflash2_kv_store: NT multiple of 64");
    (void) lds;
    const uint32_t t = (uint32_t) it.by();
    if (t >= a.n_tokens) {
        return;
    }
    const uint32_t stride = a.kv_heads * a.dim;
    const uint32_t i      = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    if (i >= stride) {
        return;
    }
    const int32_t  base = a.meta != nullptr ? a.meta[1] : a.base_pos;
    const uint32_t slot = (uint32_t) (base + (int32_t) t) % a.capacity;
    const size_t   src  = (size_t) t * stride + i;
    const size_t   dst  = (size_t) slot * stride + i;
    a.cache_k[dst]      = q4_f32_to_bf16(a.k[src]);
    a.cache_v[dst]      = q4_f32_to_bf16(a.v[src]);
}

template <int NT>
Q4_DEV void q4k_dflash2_attn(const q4_item & it, unsigned char * lds, const q4a_dflash2_attn a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_dflash2_attn: NT multiple of 64");
    const uint32_t tid = (uint32_t) it.tid();
    const uint32_t t   = (uint32_t) it.by();
    const uint32_t D   = a.dim;
    if (D == 128u && NT == 128) {
        // 4 waves of 32 threads handle 4 heads in parallel: 4 dims/lane, 32-bit BF16 pair loads,
        // warp-uniform q4_shfl_xor reduction (zero workgroup barriers, zero LDS).
        const uint32_t w32  = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t h    = (uint32_t) it.bx() * 4u + w32;
        if (h >= a.heads || t >= a.n_tokens) {
            return;
        }
        const uint32_t stride = a.kv_heads * 128u;
        const uint32_t kv_h   = h / (a.heads / a.kv_heads);
        const uint32_t kv_off = kv_h * 128u;
        const int32_t  start  = a.meta != nullptr ? a.meta[0] : a.start_pos;
        const int32_t  base   = a.meta != nullptr ? a.meta[1] : a.base_pos;
        const int32_t  pos    = base + (int32_t) t;
        const int32_t  last   = (a.op == 2u) ? (base + (int32_t) a.n_tokens - 1) : pos;
        const int32_t  win_lo = pos + 1 - (int32_t) a.window;
        const int32_t  first  = start > win_lo ? start : win_lo;
        const float    scale  = 1.0f / q4_sqrtf(128.0f);
        const size_t   q_off  = ((size_t) t * a.heads + h) * 128u;
        const float    q0     = a.q[q_off + lane * 2u + 0u];
        const float    q1     = a.q[q_off + lane * 2u + 1u];
        const float    q2     = a.q[q_off + 64u + lane * 2u + 0u];
        const float    q3     = a.q[q_off + 64u + lane * 2u + 1u];
        float          a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float          m  = q4_neg_inf();
        float          l  = 0.0f;
        for (int32_t p = first; p <= last; ++p) {
            const uint32_t   slot    = (uint32_t) p % a.capacity;
            const size_t     base_kv = (size_t) slot * stride + kv_off;
            const uint32_t * kp      = reinterpret_cast<const uint32_t *>(a.cache_k + base_kv);
            const uint32_t * vp      = reinterpret_cast<const uint32_t *>(a.cache_v + base_kv);
            const uint32_t   kp0     = kp[lane];
            const uint32_t   kp1     = kp[lane + 32u];
            float            dp      = q0 * q4_bf16_to_f32((uint16_t) (kp0 & 0xffffu))
                                     + q1 * q4_bf16_to_f32((uint16_t) (kp0 >> 16))
                                     + q2 * q4_bf16_to_f32((uint16_t) (kp1 & 0xffffu))
                                     + q3 * q4_bf16_to_f32((uint16_t) (kp1 >> 16));
            dp += q4_shfl_xor(it, dp, 16);
            dp += q4_shfl_xor(it, dp, 8);
            dp += q4_shfl_xor(it, dp, 4);
            dp += q4_shfl_xor(it, dp, 2);
            dp += q4_shfl_xor(it, dp, 1);
            const float    dot = dp * scale;
            const uint32_t vp0 = vp[lane];
            const uint32_t vp1 = vp[lane + 32u];
            const bool     gt  = dot > m;
            const float    ev  = q4x_expf(gt ? (m - dot) : (dot - m));
            const float    ex  = gt ? ((l > 0.0f) ? ev : 0.0f) : 1.0f;
            const float    w   = gt ? 1.0f : ev;
            a0                 = a0 * ex + w * q4_bf16_to_f32((uint16_t) (vp0 & 0xffffu));
            a1                 = a1 * ex + w * q4_bf16_to_f32((uint16_t) (vp0 >> 16));
            a2                 = a2 * ex + w * q4_bf16_to_f32((uint16_t) (vp1 & 0xffffu));
            a3                 = a3 * ex + w * q4_bf16_to_f32((uint16_t) (vp1 >> 16));
            l                  = l * ex + w;
            m                  = gt ? dot : m;
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        a.out[q_off + lane * 2u + 0u]       = a0 * inv_l;
        a.out[q_off + lane * 2u + 1u]       = a1 * inv_l;
        a.out[q_off + 64u + lane * 2u + 0u] = a2 * inv_l;
        a.out[q_off + 64u + lane * 2u + 1u] = a3 * inv_l;
        return;
    }

    const uint32_t h = (uint32_t) it.bx();
    if (h >= a.heads || t >= a.n_tokens) {
        return;
    }
    const uint32_t stride  = a.kv_heads * D;
    const uint32_t kv_h    = h / (a.heads / a.kv_heads);
    const uint32_t kv_off  = kv_h * D;
    const int32_t  start   = a.meta != nullptr ? a.meta[0] : a.start_pos;
    const int32_t  base    = a.meta != nullptr ? a.meta[1] : a.base_pos;
    const int32_t  pos     = base + (int32_t) t;
    const int32_t  last    = (a.op == 2u) ? (base + (int32_t) a.n_tokens - 1) : pos;
    const int32_t  win_lo  = pos + 1 - (int32_t) a.window;
    const int32_t  first   = start > win_lo ? start : win_lo;
    const float    scale   = 1.0f / q4_sqrtf((float) D);
    float * const  red     = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const size_t   q_off   = ((size_t) t * a.heads + h) * D;

    if (D <= (uint32_t) NT) {
        const float qv  = (tid < D) ? a.q[q_off + tid] : 0.0f;
        float       acc = 0.0f;
        float       m   = q4_neg_inf();
        float       l   = 0.0f;
        for (int32_t p = first; p <= last; ++p) {
            const uint32_t slot    = (uint32_t) p % a.capacity;
            const size_t   base_kv = (size_t) slot * stride + kv_off;
            const float    kv      = (tid < D) ? q4_bf16_to_f32(a.cache_k[base_kv + tid]) : 0.0f;
            const float    dot     = q4_block_sum16<NT>(it, qv * kv, red) * scale;
            const float    vv      = (tid < D) ? q4_bf16_to_f32(a.cache_v[base_kv + tid]) : 0.0f;
            const bool     gt      = dot > m;
            const float    ev      = q4x_expf(gt ? (m - dot) : (dot - m));
            const float    ex      = gt ? ((l > 0.0f) ? ev : 0.0f) : 1.0f;
            const float    w       = gt ? 1.0f : ev;
            acc                    = acc * ex + w * vv;
            l                      = l * ex + w;
            m                      = gt ? dot : m;
        }
        if (tid < D) {
            a.out[q_off + tid] = (l > 0.0f) ? (acc / l) : 0.0f;
        }
        return;
    }

    float * const q_buf = q4_lds_take<float>(lds, (size_t) D);
    float * const acc   = q4_lds_take<float>(lds, (size_t) D);
    for (uint32_t i = tid; i < D; i += (uint32_t) NT) {
        q_buf[i] = a.q[q_off + i];
        acc[i]   = 0.0f;
    }
    q4_sync(it);

    float m = q4_neg_inf();
    float l = 0.0f;
    for (int32_t p = first; p <= last; ++p) {
        const uint32_t slot    = (uint32_t) p % a.capacity;
        const size_t   base_kv = (size_t) slot * stride + kv_off;
        float          dot_p   = 0.0f;
        for (uint32_t i = tid; i < D; i += (uint32_t) NT) {
            dot_p = dot_p + q_buf[i] * q4_bf16_to_f32(a.cache_k[base_kv + i]);
        }
        const float dot = q4_block_sum16<NT>(it, dot_p, red) * scale;
        const bool  gt  = dot > m;
        const float ev  = q4x_expf(gt ? (m - dot) : (dot - m));
        const float ex  = gt ? ((l > 0.0f) ? ev : 0.0f) : 1.0f;
        const float w   = gt ? 1.0f : ev;
        for (uint32_t i = tid; i < D; i += (uint32_t) NT) {
            acc[i] = acc[i] * ex + w * q4_bf16_to_f32(a.cache_v[base_kv + i]);
        }
        l = l * ex + w;
        m = gt ? dot : m;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint32_t i = tid; i < D; i += (uint32_t) NT) {
        a.out[q_off + i] = acc[i] * inv_l;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 12. GGUF-in-Place Row Decode & GEMV Dispatch across all 25 Q4_WTYPES (W7 744B pack-free path)

struct q4a_gguf_inplace {
    uint32_t        type       = 0;        // any of the 25 Q4_WTYPES
    uint32_t        n_in       = 0;
    uint32_t        n_rows     = 0;        // number of rows to decode / output rows for GEMV
    uint32_t        T          = 1;        // GEMV batch rows
    int64_t         ldx        = 0;
    int64_t         ldy        = 0;
    const uint8_t * base       = nullptr;  // unmodified GGUF tensor buffer (may sit on device or mapped host)
    const uint64_t * row_offs  = nullptr;  // optional [n_rows] explicit byte offsets into base (NULL = contiguous)
    uint64_t        row_bytes  = 0;        // stride used when row_offs == nullptr
    const float *   x          = nullptr;  // GEMV input [T, ldx]
    float *         y          = nullptr;  // decode [n_rows, ldy] or GEMV [T, ldy]
};

constexpr int q4k_gguf_ip_nt = 256;

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_gguf_inplace_decode(const q4_item & it, unsigned char * lds, const q4a_gguf_inplace a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_gguf_inplace_decode: NT multiple of 64");
    (void) lds;
    const uint32_t row = (uint32_t) it.bx();
    const uint32_t tid = (uint32_t) it.tid();
    if (row >= a.n_rows) {
        return;
    }
    const uint64_t        off  = (a.row_offs != nullptr) ? a.row_offs[row] : ((uint64_t) row * a.row_bytes);
    const uint8_t * const wrow = a.base + off;
    float * const         dst  = a.y + (int64_t) row * a.ldy;
    constexpr int         QK   = q4d<TYPE>::QK;
    constexpr int         BB   = q4d<TYPE>::BYTES;
    const uint32_t        nblk = a.n_in / (uint32_t) QK;

    if constexpr (QK == 1) {
        for (uint32_t i = tid; i < a.n_in; i += (uint32_t) NT) {
            float v[1];
            q4d<TYPE>::template run<1>(wrow + (size_t) i * (size_t) BB, 0, v);
            dst[i] = v[0];
        }
    } else {
        for (uint32_t bi = tid; bi < nblk; bi += (uint32_t) NT) {
            const uint8_t * const blk = wrow + (size_t) bi * (size_t) BB;
            const uint32_t        b0  = bi * (uint32_t) QK;
            for (int k = 0; k < QK; k += 16) {
                float v[16];
                q4d<TYPE>::template run<16>(blk, k, v);
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    dst[b0 + (uint32_t) (k + j)] = v[j];
                }
            }
        }
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_gguf_inplace_gemv(const q4_item & it, unsigned char * lds, const q4a_gguf_inplace a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_gguf_inplace_gemv: NT multiple of 64");
    (void) lds;
    constexpr uint32_t rows_bg = (uint32_t) (NT / 16);
    const uint32_t     g16     = (uint32_t) q4_group16(it);
    const uint32_t     l16     = (uint32_t) q4_lane16(it);
    const uint32_t     row     = (uint32_t) it.bx() * rows_bg + g16;
    const uint32_t     t       = (uint32_t) it.by();
    if (t >= a.T) {
        return;
    }
    const bool            live = (row < a.n_rows);
    const uint64_t        off  = live ? ((a.row_offs != nullptr) ? a.row_offs[row] : ((uint64_t) row * a.row_bytes)) : 0u;
    const uint8_t * const wrow = live ? (a.base + off) : nullptr;
    const float * const   xr   = a.x + (int64_t) t * a.ldx;

    float acc = 0.0f;
    if (live) {
        constexpr int  QK   = q4d<TYPE>::QK;
        constexpr int  BB   = q4d<TYPE>::BYTES;
        const uint32_t nblk = a.n_in / (uint32_t) QK;
        if constexpr (QK == 1) {
            for (uint32_t i = l16; i < a.n_in; i += 16u) {
                float v[1];
                q4d<TYPE>::template run<1>(wrow + (size_t) i * (size_t) BB, 0, v);
                acc = acc + v[0] * xr[i];
            }
        } else {
            constexpr int STEP = (QK >= 32) ? 2 : 1;
            for (uint32_t bi = 0u; bi < nblk; ++bi) {
                const uint8_t * const blk = wrow + (size_t) bi * (size_t) BB;
                const uint32_t        b0  = bi * (uint32_t) QK;
                if constexpr (TYPE == q4::T_IQ4_XS) {
                    // the loop below, not fully unrolled: ptxas 12.4 does not finish on that body for sm_61 at -O2, -O3
                    Q4_UNROLL_N(4)
                    for (int base = 0; base < QK; base += 16 * STEP) {
                        float v[STEP];
                        q4d<TYPE>::template run<STEP>(blk, base + (int) l16 * STEP, v);
                        Q4_UNROLL
                        for (int j = 0; j < STEP; ++j) {
                            acc = acc + v[j] * xr[b0 + (uint32_t) (base + (int) l16 * STEP + j)];
                        }
                    }
                } else {
                    for (int base = 0; base < QK; base += 16 * STEP) {
                        float v[STEP];
                        q4d<TYPE>::template run<STEP>(blk, base + (int) l16 * STEP, v);
                        Q4_UNROLL
                        for (int j = 0; j < STEP; ++j) {
                            acc = acc + v[j] * xr[b0 + (uint32_t) (base + (int) l16 * STEP + j)];
                        }
                    }
                }
            }
        }
    }
    const float sum = q4_sum16(it, acc);
    if (live && l16 == 0u) {
        a.y[(int64_t) t * a.ldy + row] = sum;
    }
}

// ================================================================================================================
// Host-side validators & launcher declarations (gpu/q4g_w567.cu)

#if !defined(__METAL_VERSION__)

inline void q4a_check_norm_rope_ext(const maya_norm_rope_desc & d) {
    if (!q4a_w12_size_ok(d.struct_size, sizeof(d))) {
        throw q4::error("norm_rope_ext: invalid struct_size");
    }
    if (d.norm_kind < MAYA_NORM_RMS || d.norm_kind > MAYA_NORM_LAYER) {
        throw q4::error("norm_rope_ext: unknown norm_kind");
    }
    if (d.rope_kind > MAYA_ROPE_MROPE || d.epilogue > MAYA_EPI_SCALE) {
        throw q4::error("norm_rope_ext: unknown rope_kind or epilogue");
    }
    if (d.rows == 0u || d.cols == 0u || d.x == nullptr || d.out == nullptr) {
        throw q4::error("norm_rope_ext: zero dimension or null x/out");
    }
    if (!(d.eps > 0.0f) || !std::isfinite(d.eps)) {
        throw q4::error("norm_rope_ext: invalid eps");
    }
    if (d.hc_streams != 0u && d.hc_streams != 1u && d.hc_streams != 4u) {
        throw q4::error("norm_rope_ext: hc_streams must be 0, 1, or 4");
    }
    if (d.rope_kind != MAYA_ROPE_NONE) {
        if (d.positions == nullptr) {
            throw q4::error("norm_rope_ext: rope requires positions");
        }
        if (!(d.rope_theta > 0.0f) || !std::isfinite(d.rope_theta) || !(d.rope_freq_scale > 0.0f) ||
            !std::isfinite(d.rope_freq_scale)) {
            throw q4::error("norm_rope_ext: invalid rope_theta or rope_freq_scale");
        }
        if (d.rope_kind == MAYA_ROPE_MROPE) {
            uint64_t tot = 0u;
            for (uint32_t s = 0u; s < 4u; ++s) {
                if ((d.sections[s] & 1u) != 0u) {
                    throw q4::error("norm_rope_ext: mrope section must be even");
                }
                tot += (uint64_t) d.sections[s];
            }
            if (tot == 0u || tot > (uint64_t) d.cols) {
                throw q4::error("norm_rope_ext: invalid mrope section sum");
            }
        } else {
            const uint32_t rot = (d.rope_kind == MAYA_ROPE_FULL) ? d.cols : d.partial_rotary_dim;
            if (rot == 0u || (rot & 1u) != 0u || rot > d.cols) {
                throw q4::error("norm_rope_ext: invalid rotated dimension");
            }
        }
    }
    if (d.epilogue == MAYA_EPI_SWIGLU || d.epilogue == MAYA_EPI_SWIGLU_CLAMP || d.epilogue == MAYA_EPI_SWIGLU_OAI) {
        throw q4::error("norm_rope_ext: binary epilogue requires second input");
    }
    if (d.epilogue == MAYA_EPI_SILU_CLAMP && !(d.clamp_lo <= d.clamp_hi)) {
        throw q4::error("norm_rope_ext: invalid silu_clamp bounds");
    }
    if (d.epilogue == MAYA_EPI_SCALE && !std::isfinite(d.scale)) {
        throw q4::error("norm_rope_ext: non-finite epilogue scale");
    }
}

inline void q4a_check_msa_ext(const maya_msa_desc & d) {
    if (!q4a_w12_size_ok(d.struct_size, sizeof(d))) {
        throw q4::error("msa_ext: invalid struct_size");
    }
    if (d.tokens == 0u || d.n_head == 0u || d.head_dim == 0u || d.block_size == 0u || d.top_k == 0u ||
        d.indexer_dim == 0u) {
        throw q4::error("msa_ext: zero dimension or block/top_k");
    }
    if (d.q == nullptr || d.k == nullptr || d.v == nullptr || d.q_idx == nullptr || d.k_idx == nullptr ||
        d.out == nullptr) {
        throw q4::error("msa_ext: null tensor pointer");
    }
    if (d.write_selected != 0u && d.selected == nullptr) {
        throw q4::error("msa_ext: write_selected requires selected buffer");
    }
    if (d.scale > 0.0f && !std::isfinite(d.scale)) {
        throw q4::error("msa_ext: non-finite scale");
    }
    if (q4a_msa_lds(q4k_msa_nt, d.head_dim, d.top_k) > (size_t) Q4_LDS_MAX) {
        throw q4::error("msa_ext: head_dim/top_k exceeds LDS limit");
    }
}

inline void q4a_check_msa_index_4head(const q4a_msa_index_4head & a) {
    if (a.tokens == 0u || a.kv_tokens == 0u || a.n_idx_heads == 0u || a.indexer_dim == 0u || a.block_size == 0u ||
        a.top_k == 0u) {
        throw q4::error("msa_index_4head: zero dimension");
    }
    if (a.q_multi == nullptr || a.k_idx == nullptr || a.selected == nullptr) {
        throw q4::error("msa_index_4head: null pointer");
    }
    if (q4a_msa_idx4_lds(q4k_msa_idx4_nt, a.indexer_dim, a.top_k) > (size_t) Q4_LDS_MAX) {
        throw q4::error("msa_index_4head: exceeds LDS limit");
    }
}

inline void q4a_check_kv_hadamard_fp4(const q4a_kv_hadamard_fp4 & a, bool is_pack) {
    if (a.n_tokens == 0u) {
        return;
    }
    if (a.values < 16u || a.values > 4096u || !q4w34_is_pow2(a.values) || a.ring_cells == 0u) {
        throw q4::error("kv_hadamard_fp4: invalid values or ring_cells");
    }
    if (a.positions == nullptr || a.ring_k == nullptr || a.ring_v == nullptr) {
        throw q4::error("kv_hadamard_fp4: missing positions or ring buffers");
    }
    if (is_pack && (a.k_in == nullptr || a.v_in == nullptr)) {
        throw q4::error("kv_hadamard_fp4: pack requires k_in and v_in");
    }
    if (!is_pack && (a.k_out == nullptr || a.v_out == nullptr)) {
        throw q4::error("kv_hadamard_fp4: unpack requires k_out and v_out");
    }
}

inline void q4a_check_exl3_op(const q4a_exl3_op & a, bool is_gemv) {
    if (a.n_in == 0u || (a.n_in % 256u) != 0u || a.n_out == 0u) {
        throw q4::error("exl3_op: n_in must be positive multiple of 256 and n_out > 0");
    }
    if (a.mode != q4_exl3_mode_registry && a.mode != q4_exl3_mode_tile_hadamard) {
        throw q4::error("exl3_op: unknown mode");
    }
    if (!std::isfinite(a.scale)) {
        throw q4::error("exl3_op: non-finite scale");
    }
    if (a.w == nullptr || a.y == nullptr) {
        throw q4::error("exl3_op: null w or y");
    }
    if (is_gemv) {
        if (a.T == 0u || a.x == nullptr || a.ldx < a.n_in || a.ldy < a.n_out) {
            throw q4::error("exl3_op: invalid GEMV args");
        }
    } else if (a.ldy < a.n_in) {
        throw q4::error("exl3_op: decode ldy < n_in");
    }
}

inline void q4a_check_mxfp8_op(const q4a_mxfp8_op & a, bool is_gemv) {
    if (a.n_in == 0u || (a.n_in % 32u) != 0u || a.n_out == 0u) {
        throw q4::error("mxfp8_op: n_in must be positive multiple of 32 and n_out > 0");
    }
    if (!std::isfinite(a.scale) || a.w == nullptr || a.y == nullptr) {
        throw q4::error("mxfp8_op: invalid scale or null buffer");
    }
    if (is_gemv) {
        if (a.T == 0u || a.x == nullptr || a.ldx < a.n_in || a.ldy < a.n_out) {
            throw q4::error("mxfp8_op: invalid GEMV args");
        }
    } else if (a.ldy < a.n_in) {
        throw q4::error("mxfp8_op: decode ldy < n_in");
    }
}

inline void q4a_check_mla_kv_codec(const q4a_mla_kv_codec & a, bool is_quant) {
    if (a.n_tokens == 0u) {
        return;
    }
    if (a.format != MAYA_KV_MLA_FP4 && a.format != MAYA_KV_MLA_FP8) {
        throw q4::error("mla_kv_codec: format must be MAYA_KV_MLA_FP4 or MAYA_KV_MLA_FP8");
    }
    if (q4w34_kv_row_bytes(a.format, a.rank) == 0u) {
        throw q4::error("mla_kv_codec: invalid rank for format");
    }
    if (is_quant && (a.src == nullptr || a.encoded == nullptr)) {
        throw q4::error("mla_kv_codec: quantize requires src and encoded");
    }
    if (!is_quant && (a.dst == nullptr || a.encoded_r == nullptr)) {
        throw q4::error("mla_kv_codec: dequantize requires dst and encoded_r");
    }
}

inline void q4a_check_mla_compressed_attn(const q4a_mla_compressed_attn & a) {
    if (a.tokens == 0u || a.kv_tokens == 0u || a.n_head == 0u || a.qk_nope_dim == 0u || a.qk_rope_dim == 0u ||
        a.v_head_dim == 0u || a.kv_lora_rank == 0u) {
        throw q4::error("mla_compressed_attn: zero dimension");
    }
    if (a.kv_format != MAYA_KV_MLA_FP4 && a.kv_format != MAYA_KV_MLA_FP8) {
        throw q4::error("mla_compressed_attn: kv_format must be MAYA_KV_MLA_FP4 or MAYA_KV_MLA_FP8");
    }
    if (q4w34_kv_row_bytes(a.kv_format, a.kv_lora_rank) == 0u) {
        throw q4::error("mla_compressed_attn: invalid kv_lora_rank for kv_format");
    }
    if (a.q_nope == nullptr || a.q_rope == nullptr || a.kv_latent_enc == nullptr || a.k_rope == nullptr ||
        a.out == nullptr) {
        throw q4::error("mla_compressed_attn: missing buffer");
    }
    if (a.w_uk == nullptr && a.qk_nope_dim != a.kv_lora_rank) {
        throw q4::error("mla_compressed_attn: missing w_uk requires qk_nope_dim == kv_lora_rank");
    }
    if (a.w_uv == nullptr && a.v_head_dim != a.kv_lora_rank) {
        throw q4::error("mla_compressed_attn: missing w_uv requires v_head_dim == kv_lora_rank");
    }
    if (a.n_sinks > 0u && a.sinks == nullptr) {
        throw q4::error("mla_compressed_attn: n_sinks > 0 requires sinks");
    }
    if (a.cand_top_k > 0u && a.cand_idx == nullptr) {
        throw q4::error("mla_compressed_attn: cand_top_k > 0 requires cand_idx");
    }
    if (q4a_mla_comp_lds(q4k_mla_comp_nt, a) > (size_t) Q4_LDS_MAX) {
        throw q4::error("mla_compressed_attn: dimensions exceed LDS limit");
    }
}

inline void q4a_check_dsa_indexer(const q4a_dsa_indexer & a) {
    if (a.tokens == 0u || a.kv_tokens == 0u || a.n_idx_heads == 0u || a.indexer_dim == 0u || a.top_k == 0u) {
        throw q4::error("dsa_indexer: zero dimension");
    }
    if (a.q_idx == nullptr || a.k_idx == nullptr || a.selected_idx == nullptr) {
        throw q4::error("dsa_indexer: missing buffer");
    }
    if (!(a.eps > 0.0f) || !std::isfinite(a.eps) || (a.scale > 0.0f && !std::isfinite(a.scale))) {
        throw q4::error("dsa_indexer: invalid eps or scale");
    }
    if (q4a_dsa_lds(q4k_dsa_nt, a.indexer_dim, a.top_k) > (size_t) Q4_LDS_MAX) {
        throw q4::error("dsa_indexer: dimensions exceed LDS limit");
    }
}

inline void q4a_check_mxfp4_op(const q4a_mxfp4_op & a, bool is_gemv) {
    if (a.w.type != q4::T_MXFP4 || a.w.n_in <= 0 || (a.w.n_in % 32) != 0 || a.w.n_out <= 0) {
        throw q4::error("mxfp4_op: invalid MXFP4 weight descriptor");
    }
    if (a.w.row_bytes < (uint64_t) (a.w.n_in / 32) * 17u) {
        throw q4::error("mxfp4_op: row_bytes too small");
    }
    if ((a.w.data == nullptr && a.w.experts == nullptr) || a.y == nullptr) {
        throw q4::error("mxfp4_op: null weight or output buffer");
    }
    if (is_gemv) {
        if (a.T <= 0 || a.x == nullptr || a.ldx < a.w.n_in || a.ldy < a.w.n_out) {
            throw q4::error("mxfp4_op: invalid GEMV args");
        }
    } else if (a.n_rows < 0 || a.n_experts < 0 || a.row0 < 0 || a.row0 + a.n_rows > a.w.n_out || a.ldy < a.w.n_in) {
        throw q4::error("mxfp4_op: invalid decode slice");
    }
}

inline void q4a_check_batch_verify(const q4a_batch_verify & a) {
    if (a.n_seq == 0u || a.max_drafts == 0u || a.max_drafts > 32u || a.vocab == 0u) {
        throw q4::error("batch_verify: invalid n_seq, max_drafts or vocab");
    }
    if (a.n_drafts_seq == nullptr || a.logits == nullptr || a.draft_tokens == nullptr || a.argmax_out == nullptr ||
        a.accepted_out == nullptr || a.emitted_cnt == nullptr || a.emitted_tokens == nullptr) {
        throw q4::error("batch_verify: null buffer");
    }
}

inline void q4a_check_kv_only_slice(const q4a_kv_only_slice & a) {
    if (a.tokens == 0u || a.n_embd == 0u || a.src == nullptr || a.dst == nullptr) {
        throw q4::error("kv_only_slice: invalid args");
    }
}

inline void q4a_check_dflash2_conv(const q4a_dflash2_conv & a) {
    if (a.block_size == 0u || a.width == 0u || a.group_size == 0u || (a.width % a.group_size) != 0u ||
        a.conv_kernel == 0u || a.side > 1u) {
        throw q4::error("dflash2_conv: invalid geometry or side");
    }
    if (a.in == nullptr || a.base == nullptr || a.coeff == nullptr || a.out == nullptr) {
        throw q4::error("dflash2_conv: null buffer");
    }
}

inline void q4a_check_dflash2_selector(const q4a_dflash2_selector & a) {
    if (a.n_levels == 0u || a.width == 0u || a.rank == 0u || a.top_k == 0u || a.tree_width >= a.top_k ||
        a.tree_width > 4u) {
        throw q4::error("dflash2_selector: invalid geometry");
    }
    if (a.hidden == nullptr || a.w_sel_hid == nullptr || a.proj_out == nullptr || a.cand_ids == nullptr ||
        a.unary == nullptr || a.pred_vecs == nullptr || a.succ_vecs == nullptr || a.scores_out == nullptr ||
        a.children == nullptr) {
        throw q4::error("dflash2_selector: null buffer");
    }
    if (q4a_df2_sel_score_lds(a.top_k) > (size_t) Q4_LDS_MAX) {
        throw q4::error("dflash2_selector: top_k exceeds LDS limit");
    }
}

inline void q4a_check_dflash2_attn(const q4a_dflash2_attn & a) {
    if (a.op > 2u || a.n_tokens == 0u || a.kv_heads == 0u || a.dim == 0u || a.capacity == 0u ||
        a.n_tokens > a.capacity) {
        throw q4::error("dflash2_attn: invalid geometry");
    }
    if (a.k == nullptr || a.v == nullptr || a.cache_k == nullptr || a.cache_v == nullptr) {
        throw q4::error("dflash2_attn: null KV buffer");
    }
    if (a.op == 1u || a.op == 2u) {
        if (a.heads == 0u || (a.heads % a.kv_heads) != 0u || a.window == 0u || a.q == nullptr || a.out == nullptr) {
            throw q4::error("dflash2_attn: invalid attention args");
        }
        if (q4a_df2_attn_lds(q4k_df2_attn_nt, a.dim) > (size_t) Q4_LDS_MAX) {
            throw q4::error("dflash2_attn: head_dim exceeds LDS limit");
        }
    }
}

inline void q4a_check_gguf_inplace(const q4a_gguf_inplace & a, bool is_gemv) {
    int qk = 0, bb = 0;
    if (!q4d_block_of(a.type, qk, bb)) {
        throw q4::error("gguf_inplace: unsupported GGUF quant type " + std::to_string(a.type));
    }
    if (a.n_in == 0u || (a.n_in % (uint32_t) qk) != 0u || a.n_rows == 0u) {
        throw q4::error("gguf_inplace: invalid n_in or n_rows");
    }
    const uint64_t min_rb = (uint64_t) (a.n_in / (uint32_t) qk) * (uint64_t) bb;
    if (a.row_offs == nullptr && a.row_bytes < min_rb) {
        throw q4::error("gguf_inplace: row_bytes smaller than encoded row size");
    }
    if (a.base == nullptr || a.y == nullptr) {
        throw q4::error("gguf_inplace: null base or output");
    }
    if (is_gemv) {
        if (a.T == 0u || a.x == nullptr || a.ldx < (int64_t) a.n_in || a.ldy < (int64_t) a.n_rows) {
            throw q4::error("gguf_inplace: invalid GEMV args");
        }
    } else if (a.ldy < (int64_t) a.n_in) {
        throw q4::error("gguf_inplace: decode ldy < n_in");
    }
}

#if !defined(Q4_GPU_SYCL)
void q4g_norm_rope_ext(q4g_stream_t s, const maya_norm_rope_desc & d);
void q4g_msa_ext(q4g_stream_t s, const maya_msa_desc & d);
void q4g_msa_index_4head(q4g_stream_t s, const q4a_msa_index_4head & a);
void q4g_kv_hadamard_fp4_pack(q4g_stream_t s, const q4a_kv_hadamard_fp4 & a);
void q4g_kv_hadamard_fp4_unpack(q4g_stream_t s, const q4a_kv_hadamard_fp4 & a);
void q4g_exl3_decode(q4g_stream_t s, const q4a_exl3_op & a);
void q4g_exl3_gemv(q4g_stream_t s, const q4a_exl3_op & a);
void q4g_mxfp8_decode(q4g_stream_t s, const q4a_mxfp8_op & a);
void q4g_mxfp8_gemv(q4g_stream_t s, const q4a_mxfp8_op & a);
void q4g_mla_kv_quant(q4g_stream_t s, const q4a_mla_kv_codec & a);
void q4g_mla_kv_dequant(q4g_stream_t s, const q4a_mla_kv_codec & a);
void q4g_mla_compressed_attn(q4g_stream_t s, const q4a_mla_compressed_attn & a);
void q4g_dsa_indexer(q4g_stream_t s, const q4a_dsa_indexer & a);
void q4g_mxfp4_decode(q4g_stream_t s, const q4a_mxfp4_op & a);
void q4g_mxfp4_gemv(q4g_stream_t s, const q4a_mxfp4_op & a);
void q4g_batch_verify_score(q4g_stream_t s, const q4a_batch_verify & a);
void q4g_kv_only_tail_slice(q4g_stream_t s, const q4a_kv_only_slice & a);
void q4g_layer_mix_step(q4g_stream_t s, const q4a_layer_mix_step & a);
void q4g_dflash2_conv(q4g_stream_t s, const q4a_dflash2_conv & a);
void q4g_dflash2_selector(q4g_stream_t s, const q4a_dflash2_selector & a);
void q4g_dflash2_attn(q4g_stream_t s, const q4a_dflash2_attn & a);
void q4g_gguf_inplace_decode(q4g_stream_t s, const q4a_gguf_inplace & a);
void q4g_gguf_inplace_gemv(q4g_stream_t s, const q4a_gguf_inplace & a);
void q4g_w567_check();
#endif
#endif  // !__METAL_VERSION__
