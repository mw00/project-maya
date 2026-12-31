// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4k_box_index.h - Unified Cache Phase 2.5 (H12) backend-neutral GPU kernels:
//   1. Parallel BoxIndex upper-bound scorer (exact match to CPU BoxIndex::score_block,
//      mathematically guaranteed UB >= max_{t in b} dot(q, k[t])).
//   2. Two-stage parallel per-query-head top-K block selector + cross-head union +
//      [-r..+r] neighbor expansion + pinned prefix sinks & local window compaction.
//   3. DeepSeek-V4.1-Flash MLA compressed latent (c_KV + k_pe) cold-page packer &
//      unfolder supporting FP16 and FP8-E4M3(c_KV)+FP16(k_pe) up to 1M tokens.
//
// Written strictly against q4_gpu.h for CUDA, HIP, SYCL, Metal, and Q4_GPU_EMU.
#pragma once

#include "q4_gpu.h"
#include "q4k_w34.h"

#include <cstdint>

// ================================================================================================
// 1. Parallel GPU BoxIndex Exact Upper-Bound Scorer
// ================================================================================================

constexpr int q4k_box_score_nt = 256;

struct q4a_box_score {
    const float *    q          = nullptr;  // [n_q_heads, head_dim] FP32
    const int8_t *   lo_q       = nullptr;  // [n_blocks, n_kv_heads, head_dim]
    const int8_t *   hi_q       = nullptr;  // [n_blocks, n_kv_heads, head_dim]
    const uint16_t * scale_f16  = nullptr;  // [n_blocks, n_kv_heads]
    float *          out_scores = nullptr;  // [n_q_heads, n_blocks]
    uint32_t         n_blocks   = 0;
    uint32_t         n_q_heads  = 0;
    uint32_t         n_kv_heads = 0;
    uint32_t         head_dim   = 0;
};

Q4_HD size_t q4a_box_score_lds(uint32_t head_dim) {
    return ((size_t) head_dim * sizeof(float) + 15u) & ~(size_t) 15u;
}

template <int NT>
Q4_DEV void q4k_box_score_blocks(const q4_item & it, unsigned char * lds, const q4a_box_score a) {
    static_assert(NT == 256, "q4k_box_score_blocks: NT must be 256");
    float * q_s = q4_lds_take<float>(lds, (size_t) a.head_dim);

    const uint32_t qh  = (uint32_t) it.by();
    const uint32_t tid = (uint32_t) it.tid();
    if (qh >= a.n_q_heads) return;

    const float * q_row = a.q + (size_t) qh * (size_t) a.head_dim;
    for (uint32_t d = tid; d < a.head_dim; d += (uint32_t) NT) {
        q_s[d] = q_row[d];
    }
    q4_sync(it);

    const uint32_t blk = (uint32_t) it.bx() * (uint32_t) NT + tid;
    if (blk >= a.n_blocks) return;

    const uint32_t gqa  = a.n_q_heads / a.n_kv_heads;
    const uint32_t kvh  = qh / gqa;
    const size_t   slot = (size_t) blk * (size_t) a.n_kv_heads + (size_t) kvh;
    const float    sc   = q4_f16_to_f32(a.scale_f16[slot]);
    const int8_t * lo   = a.lo_q + slot * (size_t) a.head_dim;
    const int8_t * hi   = a.hi_q + slot * (size_t) a.head_dim;

    float acc = 0.0f;
    if ((a.head_dim & 3u) == 0u) {
        const uint32_t n4 = a.head_dim >> 2;
        for (uint32_t u = 0; u < n4; ++u) {
            const uint32_t d = u << 2;
            const float q0 = q_s[d], q1 = q_s[d + 1u], q2 = q_s[d + 2u], q3 = q_s[d + 3u];
            acc = acc + (q0 >= 0.0f ? q0 * (float) hi[d]      : q0 * (float) lo[d]);
            acc = acc + (q1 >= 0.0f ? q1 * (float) hi[d + 1u] : q1 * (float) lo[d + 1u]);
            acc = acc + (q2 >= 0.0f ? q2 * (float) hi[d + 2u] : q2 * (float) lo[d + 2u]);
            acc = acc + (q3 >= 0.0f ? q3 * (float) hi[d + 3u] : q3 * (float) lo[d + 3u]);
        }
    } else {
        for (uint32_t d = 0; d < a.head_dim; ++d) {
            const float qv = q_s[d];
            acc = acc + (qv >= 0.0f ? qv * (float) hi[d] : qv * (float) lo[d]);
        }
    }
    a.out_scores[(size_t) qh * (size_t) a.n_blocks + (size_t) blk] = acc * sc;
}

// ================================================================================================
// 2. Two-Stage Parallel Per-Head Top-K + Cross-Head Union + Neighbor Expansion
// ================================================================================================

constexpr int q4k_box_topk_nt       = 256;
constexpr int q4k_box_topk_chunks   = 64;   // 64 parallel chunks per query head (handles up to 1M+ tokens fast)
constexpr int q4k_box_topk_max_k    = 64;   // max top-K per query head in fast GPU path

struct q4a_box_topk_part {
    const float * scores     = nullptr;  // [n_q_heads, n_blocks]
    float *       part_vals  = nullptr;  // [n_q_heads, chunks, top_k]
    uint32_t *    part_ids   = nullptr;  // [n_q_heads, chunks, top_k]
    uint32_t      n_blocks   = 0;
    uint32_t      n_q_heads  = 0;
    uint32_t      top_k      = 32u;
    uint32_t      n_chunks   = q4k_box_topk_chunks;
};

struct q4a_box_topk_merge {
    const float *    part_vals     = nullptr;  // [n_q_heads, chunks, top_k]
    const uint32_t * part_ids      = nullptr;  // [n_q_heads, chunks, top_k]
    uint32_t *       sel_bits      = nullptr;  // [(n_blocks+31)/32] union bitmask (pre-zeroed)
    uint32_t         n_blocks      = 0;
    uint32_t         n_q_heads     = 0;
    uint32_t         top_k         = 32u;
    uint32_t         n_chunks      = q4k_box_topk_chunks;
};

struct q4a_box_expand {
    const uint32_t * sel_bits       = nullptr;  // [(n_blocks+31)/32] pre-expansion bitmask
    uint32_t *       exp_bits       = nullptr;  // [(n_blocks+31)/32] post-expansion bitmask
    uint32_t         n_blocks       = 0;
    uint32_t         neighbor_rad   = 1u;
    uint32_t         sink_blocks    = 2u;
    uint32_t         local_blocks   = 4u;
};

Q4_HD size_t q4a_box_topk_part_lds() {
    // sv[256] + si[256] floats/u32
    return ((size_t) q4k_box_topk_nt * 2u * 4u + 15u) & ~(size_t) 15u;
}

template <int NT>
Q4_DEV void q4k_box_topk_part(const q4_item & it, unsigned char * lds, const q4a_box_topk_part a) {
    static_assert(NT == 256, "q4k_box_topk_part: NT must be 256");
    float *    sv = q4_lds_take<float>(lds, (size_t) NT);
    uint32_t * si = q4_lds_take<uint32_t>(lds, (size_t) NT);

    const uint32_t qh    = (uint32_t) it.by();
    const uint32_t chunk = (uint32_t) it.bx();
    const uint32_t tid   = (uint32_t) it.tid();
    if (qh >= a.n_q_heads || chunk >= a.n_chunks) return;

    const uint32_t per_chunk = (a.n_blocks + a.n_chunks - 1u) / a.n_chunks;
    const uint32_t b_beg     = chunk * per_chunk;
    const uint32_t b_end     = (b_beg + per_chunk < a.n_blocks) ? (b_beg + per_chunk) : a.n_blocks;
    const float *  row       = a.scores + (size_t) qh * (size_t) a.n_blocks;
    const size_t   out_off   = ((size_t) qh * (size_t) a.n_chunks + (size_t) chunk) * (size_t) a.top_k;

    // Iterative exact top-K extraction across the chunk (K <= 64):
    // Track picked IDs in registers via a small exclusion list of already-selected indices in this chunk.
    uint32_t picked[q4k_box_topk_max_k];
    const uint32_t k_lim = a.top_k <= (uint32_t) q4k_box_topk_max_k ? a.top_k : (uint32_t) q4k_box_topk_max_k;
    for (uint32_t r = 0; r < k_lim; ++r) {
        float    best_v = -3.402823466e+38f;
        uint32_t best_i = 0xffffffffu;
        for (uint32_t b = b_beg + tid; b < b_end; b += (uint32_t) NT) {
            bool skip = false;
            for (uint32_t p = 0; p < r; ++p) {
                if (picked[p] == b) { skip = true; break; }
            }
            if (skip) continue;
            const float v = row[b];
            if (best_i == 0xffffffffu || v > best_v || (v == best_v && b < best_i)) {
                best_v = v;
                best_i = b;
            }
        }
        sv[tid] = best_v;
        si[tid] = best_i;
        q4_sync(it);

        for (int off = NT / 2; off > 0; off >>= 1) {
            if ((int) tid < off) {
                const float    ob = sv[tid + (uint32_t) off];
                const uint32_t oi = si[tid + (uint32_t) off];
                if (oi != 0xffffffffu &&
                    (si[tid] == 0xffffffffu || ob > sv[tid] || (ob == sv[tid] && oi < si[tid]))) {
                    sv[tid] = ob;
                    si[tid] = oi;
                }
            }
            q4_sync(it);
        }

        const uint32_t win_i = si[0];
        const float    win_v = sv[0];
        picked[r] = win_i;
        if (tid == 0u) {
            a.part_vals[out_off + r] = win_v;
            a.part_ids[out_off + r]  = win_i;
        }
        q4_sync(it);
    }
}

template <int NT>
Q4_DEV void q4k_box_topk_merge(const q4_item & it, unsigned char * lds, const q4a_box_topk_merge a) {
    static_assert(NT == 256, "q4k_box_topk_merge: NT must be 256");
    float *    sv = q4_lds_take<float>(lds, (size_t) NT);
    uint32_t * si = q4_lds_take<uint32_t>(lds, (size_t) NT);

    const uint32_t qh  = (uint32_t) it.bx();
    const uint32_t tid = (uint32_t) it.tid();
    if (qh >= a.n_q_heads) return;

    const uint32_t total_cands = a.n_chunks * a.top_k;
    const size_t   base        = (size_t) qh * (size_t) total_cands;
    const uint32_t k_lim       = a.top_k <= (uint32_t) q4k_box_topk_max_k ? a.top_k : (uint32_t) q4k_box_topk_max_k;
    uint32_t       picked[q4k_box_topk_max_k];

    for (uint32_t r = 0; r < k_lim; ++r) {
        float    best_v = -3.402823466e+38f;
        uint32_t best_i = 0xffffffffu;
        for (uint32_t idx = tid; idx < total_cands; idx += (uint32_t) NT) {
            const uint32_t bid = a.part_ids[base + idx];
            if (bid == 0xffffffffu) continue;
            bool skip = false;
            for (uint32_t p = 0; p < r; ++p) {
                if (picked[p] == bid) { skip = true; break; }
            }
            if (skip) continue;
            const float v = a.part_vals[base + idx];
            if (best_i == 0xffffffffu || v > best_v || (v == best_v && bid < best_i)) {
                best_v = v;
                best_i = bid;
            }
        }
        sv[tid] = best_v;
        si[tid] = best_i;
        q4_sync(it);

        for (int off = NT / 2; off > 0; off >>= 1) {
            if ((int) tid < off) {
                const float    ob = sv[tid + (uint32_t) off];
                const uint32_t oi = si[tid + (uint32_t) off];
                if (oi != 0xffffffffu &&
                    (si[tid] == 0xffffffffu || ob > sv[tid] || (ob == sv[tid] && oi < si[tid]))) {
                    sv[tid] = ob;
                    si[tid] = oi;
                }
            }
            q4_sync(it);
        }

        const uint32_t win_i = si[0];
        picked[r] = win_i;
        if (tid == 0u && win_i < a.n_blocks) {
            // Integer atomic OR into shared union bitmask (allowed by q4_gpu.h rules: integer atomics only)
            const uint32_t word = win_i >> 5;
            const uint32_t bit  = 1u << (win_i & 31u);
#if defined(Q4_GPU_SYCL)
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(a.sel_bits[word]).fetch_or(bit);
#elif defined(Q4_GPU_METAL)
            metal::atomic_fetch_or_explicit(reinterpret_cast<device metal::atomic_uint *>(&a.sel_bits[word]),
                                            bit, metal::memory_order_relaxed);
#elif defined(Q4_GPU_EMU)
            a.sel_bits[word] |= bit;
#else
            atomicOr(&a.sel_bits[word], bit);
#endif
        }
        q4_sync(it);
    }
}

template <int NT>
Q4_DEV void q4k_box_expand_mask(const q4_item & it, unsigned char * /*lds*/, const q4a_box_expand a) {
    static_assert(NT == 256, "q4k_box_expand_mask: NT must be 256");
    const uint32_t n_words = (a.n_blocks + 31u) >> 5;
    const uint32_t w       = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    if (w >= n_words) return;

    uint32_t mask = 0u;
    const uint32_t b0 = w << 5;
    const uint32_t local_start = (a.n_blocks > a.local_blocks) ? (a.n_blocks - a.local_blocks) : 0u;

    for (uint32_t bit = 0; bit < 32u; ++bit) {
        const uint32_t b = b0 + bit;
        if (b >= a.n_blocks) break;
        bool on = (b < a.sink_blocks) || (b >= local_start);
        if (!on) {
            const uint32_t lo = (b > a.neighbor_rad) ? (b - a.neighbor_rad) : 0u;
            const uint32_t hi = (b + a.neighbor_rad < a.n_blocks) ? (b + a.neighbor_rad) : (a.n_blocks - 1u);
            for (uint32_t nb = lo; nb <= hi; ++nb) {
                if (((a.sel_bits[nb >> 5] >> (nb & 31u)) & 1u) != 0u) {
                    on = true;
                    break;
                }
            }
        }
        if (on) mask |= (1u << bit);
    }
    a.exp_bits[w] = mask;
}

// ================================================================================================
// 3. DS4 MLA Compressed Latent (c_KV + k_pe) Cold-Page Pack / Unfold (Up to 1M Tokens)
// ================================================================================================

constexpr int q4k_mla_cold_nt = 256;

// Format 0: FP16 c_KV [rank] + FP16 k_pe [rope_dim]
// Format 1: FP8 E4M3 c_KV [rank] with per-32 UE8M0 scales [rank/32] + FP16 k_pe [rope_dim]
// Format 2: MLA_FP4 NVFP4 c_KV [(rank/16)*9] (per-16 E4M3 scale + E2M1 nibbles) + FP16 k_pe [rope_dim]
struct q4a_mla_cold_page {
    const float *   src_ckv  = nullptr;  // [n_tokens, rank]
    const float *   src_kpe  = nullptr;  // [n_tokens, rope_dim]
    uint8_t *       dst_page = nullptr;  // [n_tokens, token_bytes]
    const uint8_t * src_page = nullptr;  // [n_tokens, token_bytes]
    float *         dst_ckv  = nullptr;  // [n_tokens, rank]
    float *         dst_kpe  = nullptr;  // [n_tokens, rope_dim]
    uint32_t        n_tokens = 0;
    uint32_t        rank     = 512u;     // kv_lora_rank (multiple of 32 for FP8, 16 for MLA_FP4)
    uint32_t        rope_dim = 64u;      // qk_rope_head_dim
    uint32_t        format   = 0u;       // 0 = FP16, 1 = FP8_E4M3 + FP16, 2 = MLA_FP4 + FP16
};

Q4_HD size_t q4k_mla_cold_token_bytes(uint32_t rank, uint32_t rope_dim, uint32_t format) {
    if (format == 0u) {
        return (size_t) (rank + rope_dim) * 2u;
    }
    if (format == 2u) {
        // NVFP4 c_KV ((rank/16)*9 bytes) + FP16 k_pe (rope_dim * 2 bytes)
        return (size_t) (rank / 16u) * 9u + (size_t) rope_dim * 2u;
    }
    // FP8 E4M3 c_KV (rank bytes) + UE8M0 scales (rank/32 bytes) + FP16 k_pe (rope_dim * 2 bytes)
    return (size_t) rank + (size_t) (rank / 32u) + (size_t) rope_dim * 2u;
}

template <int NT>
Q4_DEV void q4k_mla_cold_pack(const q4_item & it, unsigned char * /*lds*/, const q4a_mla_cold_page a) {
    static_assert(NT == 256, "q4k_mla_cold_pack: NT must be 256");
    const uint32_t tok = (uint32_t) it.bx();
    const uint32_t tid = (uint32_t) it.tid();
    if (tok >= a.n_tokens) return;

    const size_t tbytes = q4k_mla_cold_token_bytes(a.rank, a.rope_dim, a.format);
    const float * ckv = a.src_ckv + (size_t) tok * (size_t) a.rank;
    const float * kpe = a.src_kpe + (size_t) tok * (size_t) a.rope_dim;
    uint8_t *     out = a.dst_page + (size_t) tok * tbytes;

    if (a.format == 0u) {
        for (uint32_t i = tid; i < a.rank; i += (uint32_t) NT) {
            const uint16_t h = q4w34_f32_to_f16(ckv[i]);
            q4w34_st16(out + (size_t) i * 2u, h);
        }
        uint8_t * kpe_out = out + (size_t) a.rank * 2u;
        for (uint32_t i = tid; i < a.rope_dim; i += (uint32_t) NT) {
            const uint16_t h = q4w34_f32_to_f16(kpe[i]);
            q4w34_st16(kpe_out + (size_t) i * 2u, h);
        }
    } else if (a.format == 2u) {
        const uint32_t nb = a.rank / 16u;
        for (uint32_t bi = tid; bi < nb; bi += (uint32_t) NT) {
            q4w34_encode_nvfp4_block(ckv + (size_t) bi * 16u, out + (size_t) bi * 9u);
        }
        uint8_t * kpe_out = out + (size_t) nb * 9u;
        for (uint32_t i = tid; i < a.rope_dim; i += (uint32_t) NT) {
            const uint16_t h = q4w34_f32_to_f16(kpe[i]);
            q4w34_st16(kpe_out + (size_t) i * 2u, h);
        }
    } else {
        const uint32_t nb = a.rank / 32u;
        uint8_t * scales  = out + (size_t) a.rank;
        uint8_t * kpe_out = scales + (size_t) nb;
        for (uint32_t bi = tid; bi < nb; bi += (uint32_t) NT) {
            const float * blk = ckv + (size_t) bi * 32u;
            float amax = 0.0f;
            Q4_UNROLL
            for (int k = 0; k < 32; ++k) {
                const float av = q4_fabsf(blk[k]);
                if (av > amax) amax = av;
            }
            // Power-of-two UE8M0 scale covering amax / 448.0f
            uint8_t e8 = 127u;
            float   sc = 1.0f;
            if (amax > 0.0f) {
                const float raw_s = amax / 448.0f;
                const uint32_t u  = q4_as_u32(raw_s);
                int exp = (int) ((u >> 23) & 0xffu);
                if ((u & 0x7fffffu) != 0u) ++exp;  // round up to next power of 2
                if (exp < 1) exp = 1;
                if (exp > 254) exp = 254;
                e8 = (uint8_t) exp;
                sc = q4_as_f32((uint32_t) e8 << 23);
            } else {
                e8 = 1u;
                sc = q4_as_f32((uint32_t) e8 << 23);
            }
            scales[bi] = e8;
            const float inv = 1.0f / sc;
            uint8_t * dst_b = out + (size_t) bi * 32u;
            Q4_UNROLL
            for (int k = 0; k < 32; ++k) {
                dst_b[k] = q4w34_f32_to_e4m3(blk[k] * inv);
            }
        }
        for (uint32_t i = tid; i < a.rope_dim; i += (uint32_t) NT) {
            const uint16_t h = q4w34_f32_to_f16(kpe[i]);
            q4w34_st16(kpe_out + (size_t) i * 2u, h);
        }
    }
}

template <int NT>
Q4_DEV void q4k_mla_cold_unfold(const q4_item & it, unsigned char * /*lds*/, const q4a_mla_cold_page a) {
    static_assert(NT == 256, "q4k_mla_cold_unfold: NT must be 256");
    const uint32_t tok = (uint32_t) it.bx();
    const uint32_t tid = (uint32_t) it.tid();
    if (tok >= a.n_tokens) return;

    const size_t tbytes = q4k_mla_cold_token_bytes(a.rank, a.rope_dim, a.format);
    const uint8_t * in  = a.src_page + (size_t) tok * tbytes;
    float *         ckv = a.dst_ckv + (size_t) tok * (size_t) a.rank;
    float *         kpe = a.dst_kpe + (size_t) tok * (size_t) a.rope_dim;

    if (a.format == 0u) {
        for (uint32_t i = tid; i < a.rank; i += (uint32_t) NT) {
            const uint16_t h = (uint16_t) in[(size_t) i * 2u] | ((uint16_t) in[(size_t) i * 2u + 1u] << 8);
            ckv[i] = q4_f16_to_f32(h);
        }
        const uint8_t * kpe_in = in + (size_t) a.rank * 2u;
        for (uint32_t i = tid; i < a.rope_dim; i += (uint32_t) NT) {
            const uint16_t h = (uint16_t) kpe_in[(size_t) i * 2u] | ((uint16_t) kpe_in[(size_t) i * 2u + 1u] << 8);
            kpe[i] = q4_f16_to_f32(h);
        }
    } else if (a.format == 2u) {
        const uint32_t nb = a.rank / 16u;
        for (uint32_t i = tid; i < a.rank; i += (uint32_t) NT) {
            const uint8_t * b   = in + (size_t) (i >> 4) * 9u;
            const uint32_t  sub = i & 15u;
            const uint8_t   by  = b[1u + (sub >> 1)];
            const uint8_t   nib = (sub & 1u) ? (uint8_t) (by >> 4) : (uint8_t) (by & 0x0fu);
            ckv[i]              = q4w_fp4_to_f32(nib) * q4w_e4m3_to_f32(b[0]);
        }
        const uint8_t * kpe_in = in + (size_t) nb * 9u;
        for (uint32_t i = tid; i < a.rope_dim; i += (uint32_t) NT) {
            const uint16_t h = (uint16_t) kpe_in[(size_t) i * 2u] | ((uint16_t) kpe_in[(size_t) i * 2u + 1u] << 8);
            kpe[i] = q4_f16_to_f32(h);
        }
    } else {
        const uint32_t  nb     = a.rank / 32u;
        const uint8_t * scales = in + (size_t) a.rank;
        const uint8_t * kpe_in = scales + (size_t) nb;
        for (uint32_t i = tid; i < a.rank; i += (uint32_t) NT) {
            const uint32_t bi = i >> 5;
            const float    sc = q4_as_f32((uint32_t) scales[bi] << 23);
            ckv[i] = q4w_e4m3_to_f32(in[i]) * sc;
        }
        for (uint32_t i = tid; i < a.rope_dim; i += (uint32_t) NT) {
            const uint16_t h = (uint16_t) kpe_in[(size_t) i * 2u] | ((uint16_t) kpe_in[(size_t) i * 2u + 1u] << 8);
            kpe[i] = q4_f16_to_f32(h);
        }
    }
}
