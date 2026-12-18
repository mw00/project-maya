// src/metal/q4_metal.cpp - Q4Metal: the forward graph, following llama.cpp's Qwen4 graph op for op
// (ref/llama.cpp-qwen4/src/models/qwen4exp.cpp at c1ba741d; the function each part follows is named beside it).
//
// One slice of T tokens is one graph: the embedding rows, the layers (every routed expert resident, so the routers
// are not cut points), the head.  Two things differ from the reference graph in form, not in value:
//   QSA attention   the reference scores every cached cell and masks the ones QSA drops; here each token gathers
//                   the cells it keeps (its top pools' members and the incomplete tail, at most top_k + ratio - 1)
//                   and attends over those, so a token costs the same at any context length.  Padding entries read
//                   a zero "null" cell under a -inf mask.
//   PLE rows        the n-gram hash and the row gather run on the host from the mapped table; the graph receives
//                   the rows as an input.
// A slice of embedding rows (a picture) takes the rows in place of the token embedding and its rows' own M-RoPE
// positions; everything after the embedding is the same graph (mtmd's batch of embeddings in llama.cpp).
#include "q4_metal_impl.hpp"

#include "ggml-alloc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace maya::metal {

namespace {

constexpr int kGraphNodes = 32768;
constexpr int kFloatGroup = 16;     // tokens per mul_mat_id of float experts (mm_id)
constexpr int kChunkTensors = 64;   // an attention layer's tensors per attn_chunk gather
constexpr int kGroupTensors = 16;   // a MoE layer's tensors per float-expert group
constexpr int64_t kMmMinK = 64;     // ggml-metal takes mul_mm only from this inner length: the gathered cells are
                                    // padded to it, so every token takes the same kernel whatever the slice is

struct Upload {
    ggml_tensor* t;
    std::vector<uint8_t> data;
};

// One graph under construction (the helpers are the GLM engine's Builder's, glm_metal.cpp).
struct Builder {
    Q4Metal::Impl& m;
    const Q4Geometry& g;
    ggml_context* ctx;
    ggml_cgraph* gf;
    int T;          // tokens in the slice
    int64_t p0;     // cell of the slice's first token (the caches, the pools and the causal order go by cell)
    std::vector<Upload> uploads;
    ggml_tensor* pos = nullptr;   // I32 [4*T]: the IMRoPE components (t, h, w, e) of each token
    std::vector<ggml_tensor*> routes;   // keep_routes: each layer's router choice, I32 [n_expert_used, T]
    std::vector<ggml_tensor*> picks;    // keep_qsa_picks: each QSA layer's pool picks, I32 [n_top, tc] per chunk
    int qsa_top = 0;                    // keep_qsa_picks: the slice's n_top

    ggml_tensor* input(ggml_type type, int64_t ne0, int64_t ne1, const void* data, size_t bytes, int64_t ne2 = 1,
                       int64_t ne3 = 1) {
        ggml_tensor* t = ggml_new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3);
        ggml_set_input(t);
        uploads.push_back({t, std::vector<uint8_t>((const uint8_t*) data, (const uint8_t*) data + bytes)});
        return t;
    }
    void expand(ggml_tensor* t) { ggml_build_forward_expand(gf, t); }

    // y = w x.  ggml-metal's mul_mm (taken from 9 columns up) rounds its tiles to half, so a float weight runs as one
    // f32 matvec per column instead, the columns on a broadcast axis; a quantized weight keeps mul_mm, as in llama.cpp
    static bool is_float(const ggml_tensor* w) {
        return w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16;
    }
    ggml_tensor* mm(ggml_tensor* w, ggml_tensor* x) {
        if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);
        if (!is_float(w) || x->ne[1] == 1) return ggml_mul_mat(ctx, w, x);
        GGML_ASSERT(x->ne[2] == 1 && x->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1);
        const int64_t n = x->ne[1];
        ggml_tensor* y = ggml_mul_mat(ctx, w, ggml_reshape_4d(ctx, x, x->ne[0], 1, n, 1));   // [N, 1, n]
        return ggml_reshape_2d(ctx, y, y->ne[0], n);
    }
    // mul_mat_id likewise: below 32 tokens ggml-metal runs the f32 matvec; float experts go 16 tokens at a time
    ggml_tensor* mm_id(ggml_tensor* as, ggml_tensor* x, ggml_tensor* ids) {
        const int64_t n = ids->ne[1];
        if (!is_float(as) || n < 32) return ggml_mul_mat_id(ctx, as, x, ids);
        ggml_tensor* out = nullptr;
        for (int64_t c = 0; c < n; c += kFloatGroup) {
            const int64_t k = std::min<int64_t>(kFloatGroup, n - c);
            ggml_tensor* xs = ggml_view_3d(ctx, x, x->ne[0], x->ne[1], k, x->nb[1], x->nb[2], (size_t) c * x->nb[2]);
            ggml_tensor* is = ggml_view_2d(ctx, ids, ids->ne[0], k, ids->nb[1], (size_t) c * ids->nb[1]);
            ggml_tensor* y = ggml_mul_mat_id(ctx, as, xs, is);
            out = out ? ggml_concat(ctx, out, y, 2) : y;
        }
        return out;
    }

    // every norm of the model: RMSNorm with the file's epsilon; the stored weights already hold 1 + w where the
    // checkpoint's were zero-centred
    ggml_tensor* rms(ggml_tensor* x, ggml_tensor* weight) {
        x = ggml_rms_norm(ctx, x, g.rms_eps);
        return weight ? ggml_mul(ctx, x, weight) : x;
    }

    // IMRoPE on [dims, heads, n] at the positions p (I32 [4*n])
    ggml_tensor* rope(ggml_tensor* x, ggml_tensor* p) {
        int sections[GGML_MROPE_SECTIONS] = {g.rope_sections[0], g.rope_sections[1], g.rope_sections[2],
                                             g.rope_sections[3]};
        return ggml_rope_multi(ctx, x, p, nullptr, g.n_rot, sections, GGML_ROPE_TYPE_IMROPE,
                               (int) std::min<int64_t>(g.ctx_train, INT32_MAX), g.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f,
                               1.0f);
    }
    // the slice's positions: pos4 holds (t, y, x, z) per input (a text token's are (p, p, p, 0)); ggml_rope_multi
    // reads them section-major, and a "zyxt" model's sections read an embedding row's as (z, y, x, t)
    ggml_tensor* pos_input(const int32_t* pos4, int64_t n, bool rows) {
        std::vector<int32_t> p((size_t) (4 * n));
        const bool swap = rows && g.rope_zyxt;
        for (int64_t i = 0; i < n; ++i) {
            const int32_t* q = pos4 + 4 * i;
            p[(size_t) i] = swap ? q[3] : q[0];
            p[(size_t) (n + i)] = q[1];
            p[(size_t) (2 * n + i)] = q[2];
            p[(size_t) (3 * n + i)] = swap ? q[0] : q[3];
        }
        return input(GGML_TYPE_I32, 4 * n, 1, p.data(), p.size() * sizeof(int32_t));
    }
    // pools first .. first+n-1, each rotated to its first member's cell as (t, y, x, t) (for text (p, p, p, p))
    ggml_tensor* pool_pos_input(int64_t first, int64_t n, int64_t kp) {
        std::vector<int32_t> p((size_t) (4 * n));
        for (int64_t i = 0; i < n; ++i) {
            const int32_t* c = m.cell_tyx.data() + 3 * (first + i) * kp;
            p[(size_t) i] = p[(size_t) (3 * n + i)] = c[0];
            p[(size_t) (n + i)] = c[1];
            p[(size_t) (2 * n + i)] = c[2];
        }
        return input(GGML_TYPE_I32, 4 * n, 1, p.data(), p.size() * sizeof(int32_t));
    }

    // ---- hyper-connections (build_hc_mix, build_hc_combine)

    // the mixer named by a tensor prefix ("blk.3.hc_attn", "output_hc"): R [n_embd, hc, n] -> the block input
    // [n_embd, n], and the scatter logits [hc, n] when the mixer has an inject weight
    ggml_tensor* hc_mix(ggml_tensor* R, const std::string& pre, ggml_tensor** inject) {
        const int64_t n = R->ne[2], E = g.n_embd, S = E * g.hc;
        const float c = 1.0f / (float) g.hc;
        ggml_tensor* xn3 = ggml_mul(ctx, ggml_rms_norm(ctx, R, g.rms_eps),
                                    ggml_reshape_2d(ctx, m.w(pre + "_norm.weight"), E, g.hc));
        ggml_tensor* xn = ggml_reshape_2d(ctx, xn3, S, n);
        ggml_tensor *lo, *inj = nullptr;
        if (ggml_tensor* di = m.w(pre + "_down_inject.weight")) {   // one product: the down rows, then the inject rows
            const int64_t n_lo = di->ne[1] - g.hc;
            ggml_tensor* li = ggml_scale(ctx, mm(di, xn), c);
            lo = ggml_view_2d(ctx, li, n_lo, n, li->nb[1], 0);
            inj = ggml_view_2d(ctx, li, g.hc, n, li->nb[1], ggml_row_size(li->type, n_lo));
        } else {
            lo = ggml_scale(ctx, mm(m.w(pre + "_down.weight"), xn), c);
            if (ggml_tensor* wi = m.w(pre + "_inject.weight")) inj = ggml_scale(ctx, mm(wi, xn), c);
        }
        ggml_tensor* gate = mm(m.w(pre + "_up.weight"), ggml_silu(ctx, lo));   // [S, n]
        if (inject) *inject = inj;
        // sigmoid gate and the mean over the streams in one op
        return ggml_dsv4_hc_pre_gated(ctx, xn3, ggml_reshape_3d(ctx, gate, E, g.hc, n), c);
    }

    // every stream adds the block output scaled by its own weight 2*sigmoid(inject)
    ggml_tensor* hc_post(ggml_tensor* x, ggml_tensor* R, ggml_tensor* inject) {
        ggml_tensor* wgt = ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f);
        return ggml_dsv4_hc_post(ctx, x, R, wgt, nullptr);
    }

    // ---- Gated DeltaNet layer (build_layer_attn_linear, build_qkvz, build_norm_gated, build_delta_net)

    ggml_tensor* l2(ggml_tensor* x) {   // build_gdn_l2_norm: x / sqrt(|x|^2 + eps)
        const float n = (float) x->ne[0];
        return ggml_scale(ctx, ggml_rms_norm(ctx, x, g.rms_eps / n), 1.0f / std::sqrt(n));
    }

    ggml_tensor* gdn(int il, ggml_tensor* x) {
        const Q4LayerState& s = m.ls[(size_t) il];
        const int64_t d = g.d_state, hk = g.n_k_heads, hv = g.n_v_heads;
        const int64_t conv_dim = d * (2 * hk + hv), vdim = d * hv, dc = g.d_conv - 1;
        const size_t es = sizeof(float);

        // qkv (the conv's input) and z (the output gate): one product when the file has the merged weight
        ggml_tensor *qkv, *z;
        if (ggml_tensor* wm = m.wl(il, "attn_qkv_gate.weight")) {
            ggml_tensor* qkvz = mm(wm, x);   // [conv_dim + vdim, T]
            qkv = ggml_view_2d(ctx, qkvz, conv_dim, T, qkvz->nb[1], 0);
            z = ggml_view_3d(ctx, qkvz, d, hv, T, d * es, qkvz->nb[1], (size_t) conv_dim * es);
        } else {
            qkv = mm(m.wl(il, "attn_qkv.weight"), x);
            z = ggml_reshape_3d(ctx, mm(m.wl(il, "attn_gate.weight"), x), d, hv, T);
        }
        ggml_tensor *beta, *alpha;
        if (ggml_tensor* wm = m.wl(il, "ssm_beta_alpha.weight")) {
            ggml_tensor* ba = mm(wm, x);   // [2*hv, T]: the beta rows, then the alpha rows
            beta = ggml_view_2d(ctx, ba, hv, T, ba->nb[1], 0);
            alpha = ggml_view_2d(ctx, ba, hv, T, ba->nb[1], (size_t) hv * es);
        } else {
            beta = mm(m.wl(il, "ssm_beta.weight"), x);
            alpha = mm(m.wl(il, "ssm_alpha.weight"), x);
        }
        beta = ggml_reshape_4d(ctx, ggml_sigmoid(ctx, beta), 1, hv, T, 1);
        // the decay: softplus(alpha + dt) * A, A = -exp(A_log) from the file
        ggml_tensor* gate = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, m.wl(il, "ssm_dt.bias"))),
                                     m.wl(il, "ssm_a"));
        gate = ggml_reshape_4d(ctx, gate, 1, hv, T, 1);

        // the short convolution over [history | this slice], channels = the merged q/k/v
        ggml_tensor* cx = ggml_concat(ctx, s.conv, ggml_transpose(ctx, ggml_view_3d(ctx, qkv, conv_dim, T, 1,
                                                                                    qkv->nb[1], qkv->nb[1] * T, 0)), 0);
        // the newest d_conv-1 inputs are the next slice's history
        expand(ggml_cpy(ctx, ggml_view_3d(ctx, cx, dc, conv_dim, 1, cx->nb[1], cx->nb[2], (size_t) T * cx->nb[0]),
                        s.conv));
        ggml_tensor* y = ggml_silu(ctx, ggml_ssm_conv(ctx, cx, ggml_reshape_2d(ctx, m.wl(il, "ssm_conv1d.weight"),
                                                                              g.d_conv, conv_dim)));   // [conv_dim, T, 1]
        const size_t col = (size_t) conv_dim * es;
        ggml_tensor* q = ggml_view_4d(ctx, y, d, hk, T, 1, d * es, col, col * T, 0);
        ggml_tensor* k = ggml_view_4d(ctx, y, d, hk, T, 1, d * es, col, col * T, (size_t) (d * hk) * es);
        ggml_tensor* v = ggml_view_4d(ctx, y, d, hv, T, 1, d * es, col, col * T, (size_t) (2 * d * hk) * es);
        v = ggml_cont(ctx, v);

        // the delta rule; value head j reads key and query head j mod hk (tiled)
        ggml_tensor* state = ggml_reshape_4d(ctx, s.ssm, d, d, hv, 1);
        ggml_tensor* out = ggml_gated_delta_net(ctx, l2(q), l2(k), v, gate, beta, state, 1);
        ggml_tensor* o = ggml_view_4d(ctx, out, d, hv, T, 1, d * es, (size_t) (d * hv) * es, (size_t) (d * hv * T) * es, 0);
        const int64_t S = d * d * hv;
        // the state copy follows the GDN directly: ggml-metal fuses the two (the kernel writes the state there and
        // skips its own output's state tail), so nothing else may read that tail
        expand(ggml_cpy(ctx, ggml_view_1d(ctx, out, S, (size_t) (d * hv * T) * es), ggml_view_1d(ctx, s.ssm, S, 0)));
        o = ggml_cont(ctx, o);

        // the gated norm: RMSNorm of each value head times sigmoid(z)
        ggml_tensor* normed = rms(ggml_reshape_3d(ctx, o, d, hv, T), m.wl(il, "ssm_norm.weight"));
        ggml_tensor* gated = ggml_cont_2d(ctx, ggml_mul(ctx, normed, ggml_sigmoid(ctx, z)), vdim, T);
        return mm(m.wl(il, "ssm_out.weight"), gated);
    }

    // ---- full attention behind the QSA indexer (build_layer_attn, build_qsa_sel, build_attn_qsa)

    ggml_tensor* attn(int il, ggml_tensor* x) {
        const Q4LayerState& s = m.ls[(size_t) il];
        const int64_t D = g.head_dim, H = g.n_head, Hkv = g.n_head_kv, G = H / Hkv, nc = D * Hkv;
        const int64_t kd = g.idx_dim, ih = g.idx_heads, kp = g.idx_kpool;
        const float kq_scale = 1.0f / std::sqrt((float) D);
        const size_t es = sizeof(float);

        // the q projection holds [query | gate] interleaved per head
        ggml_tensor* qf = mm(m.wl(il, "attn_q.weight"), x);   // [2*D*H, T]
        ggml_tensor* q = ggml_view_3d(ctx, qf, D, H, T, 2 * D * es, qf->nb[1], 0);
        q = rope(rms(q, m.wl(il, "attn_q_norm.weight")), pos);
        ggml_tensor* gate = ggml_cont_2d(ctx, ggml_view_3d(ctx, qf, D, H, T, 2 * D * es, qf->nb[1], D * es), D * H, T);
        ggml_tensor* k = ggml_reshape_3d(ctx, mm(m.wl(il, "attn_k.weight"), x), D, Hkv, T);
        k = rope(rms(k, m.wl(il, "attn_k_norm.weight")), pos);
        ggml_tensor* v = mm(m.wl(il, "attn_v.weight"), x);   // [D*Hkv, T], no norm
        expand(ggml_cpy(ctx, ggml_reshape_2d(ctx, k, nc, T),
                        ggml_view_2d(ctx, s.kc, nc, T, s.kc->nb[1], (size_t) p0 * s.kc->nb[1])));
        expand(ggml_cpy(ctx, v, ggml_view_2d(ctx, s.vc, nc, T, s.vc->nb[1], (size_t) p0 * s.vc->nb[1])));

        // the indexer cache: the raw key of every cell (no norm, no rope), and one pooled key per completed pool: the
        // mean of its members' raw keys, normed, rotated to its first member
        ggml_tensor* kraw = mm(m.wl(il, "indexer.k_proj.weight"), x);   // [kd, T]
        const size_t cell = s.ik->nb[1];
        expand(ggml_cpy(ctx, kraw, ggml_view_2d(ctx, s.ik, kd, T, cell, (size_t) p0 * cell)));
        const int64_t pa = p0 / kp, pb = (p0 + T) / kp;   // pools [pa, pb) are completed by this slice
        if (pb > pa) {
            const int64_t nn = pb - pa;
            ggml_tensor* pooled = nullptr;
            for (int64_t i = 0; i < kp; ++i) {
                ggml_tensor* sl = ggml_view_2d(ctx, s.ik, kd, nn, cell * (size_t) kp, (size_t) (pa * kp + i) * cell);
                pooled = pooled ? ggml_add(ctx, pooled, sl) : ggml_cont(ctx, sl);
            }
            pooled = rms(ggml_scale(ctx, pooled, 1.0f / (float) kp), m.wl(il, "indexer.k_norm.weight"));
            pooled = rope(ggml_reshape_3d(ctx, pooled, kd, 1, nn), pool_pos_input(pa, nn, kp));
            expand(ggml_cpy(ctx, ggml_reshape_2d(ctx, pooled, kd, nn),
                            ggml_view_2d(ctx, s.pooled, kd, nn, s.pooled->nb[1], (size_t) pa * s.pooled->nb[1])));
        }

        ggml_tensor* iq = ggml_reshape_3d(ctx, mm(m.wl(il, "indexer.q_proj.weight"), x), kd, ih, T);
        iq = rope(rms(iq, m.wl(il, "indexer.q_norm.weight")), pos);

        const int64_t n_pool = (p0 + T) / kp;
        const int64_t n_top = std::min<int64_t>(n_pool, g.idx_top_k / kp);
        const int64_t n_tail = kp - 1;
        // + the null cell, and null padding up to kMmMinK
        const int64_t n_sel = std::max<int64_t>(kp * n_top + n_tail + 1, kMmMinK);
        const int64_t n_fill = n_sel - kp * n_top;   // the host-known cells: tail, null, padding
        ggml_tensor* pooled_all = n_pool > 0 ? ggml_view_2d(ctx, s.pooled, kd, n_pool, s.pooled->nb[1], 0) : nullptr;

        // the chunks' outputs, merged as they come like a binary counter (the GLM engine's dsa(): a running concat
        // copies everything again, holding every chunk to the end fragments the graph allocator)
        std::vector<std::pair<ggml_tensor*, int>> outs;
        auto push = [&](ggml_tensor* o) {
            outs.push_back({o, 0});
            while (outs.size() >= 2 && outs[outs.size() - 1].second == outs[outs.size() - 2].second) {
                auto [b, lb] = outs.back();
                outs.pop_back();
                outs.back() = {ggml_concat(ctx, outs.back().first, b, 3), lb + 1};
            }
        };
        const int chunk = std::max(1, m.o.attn_chunk);
        for (int c0 = 0; c0 < T; c0 += chunk) {
            const int tc = std::min(chunk, T - c0);
            // host-known parts of the selection: the tail cells, the null cells, the live/dead mask.  A token at
            // position p sees the pools whose last member is <= p; the top-k puts the visible ones first
            std::vector<int32_t> tail((size_t) n_fill * tc);
            std::vector<float> mask((size_t) n_sel * tc, -INFINITY);
            std::vector<float> pmask;   // only when some token of the chunk cannot see every pool yet
            if (n_pool > 0 && (p0 + c0 + 1) / kp < n_pool) pmask.assign((size_t) n_pool * tc, 0.0f);
            const int64_t null_cell = m.n_ctx;
            for (int t = 0; t < tc; ++t) {
                const int64_t p = p0 + c0 + t;
                const int64_t nv = (p + 1) / kp;
                const int64_t live_pools = std::min(nv, n_top);
                float* mk = mask.data() + (size_t) n_sel * t;
                for (int64_t i = 0; i < live_pools * kp; ++i) mk[i] = 0.0f;
                const int64_t tail_n = (p + 1) - nv * kp;   // the cells after the last complete pool, the token's own included
                int32_t* tl = tail.data() + (size_t) n_fill * t;
                for (int64_t i = 0; i < n_fill; ++i) {
                    tl[i] = (int32_t) (i < tail_n ? nv * kp + i : null_cell);
                    if (i < tail_n) mk[kp * n_top + i] = 0.0f;
                }
                if (!pmask.empty())
                    for (int64_t q2 = nv; q2 < n_pool; ++q2) pmask[(size_t) n_pool * t + (size_t) q2] = -INFINITY;
            }
            ggml_tensor* tail_t = input(GGML_TYPE_I32, n_fill, tc, tail.data(), tail.size() * sizeof(int32_t));
            ggml_tensor* mask_t = input(GGML_TYPE_F32, n_sel, 1, mask.data(), mask.size() * sizeof(float), 1, tc);

            ggml_tensor* idx = tail_t;
            if (n_top > 0) {
                // a pool's score: the rectified dot products of the indexer heads with its pooled key, summed,
                // scaled by 1/sqrt(idx_dim)
                ggml_tensor* iqc = ggml_view_3d(ctx, iq, kd, ih, tc, iq->nb[1], iq->nb[2], (size_t) c0 * iq->nb[2]);
                ggml_tensor* kq = ggml_relu(ctx, ggml_mul_mat(ctx, pooled_all, iqc));   // [n_pool, ih, tc]
                ggml_tensor* sc = ggml_view_2d(ctx, kq, n_pool, tc, kq->nb[2], 0);
                for (int64_t h = 1; h < ih; ++h)
                    sc = ggml_add(ctx, sc, ggml_view_2d(ctx, kq, n_pool, tc, kq->nb[2], (size_t) h * kq->nb[1]));
                sc = ggml_scale(ctx, sc, 1.0f / std::sqrt((float) kd));
                if (!pmask.empty())
                    sc = ggml_add(ctx, sc, input(GGML_TYPE_F32, n_pool, tc, pmask.data(), pmask.size() * sizeof(float)));
                ggml_tensor* top = ggml_cont(ctx, ggml_argsort_top_k(ctx, sc, (int) n_top));   // [n_top, tc], best first
                if (m.o.keep_qsa_picks) {   // the debug read-back (Q4Stats::last_qsa_picks)
                    ggml_set_output(top);
                    picks.push_back(top);
                    qsa_top = (int) n_top;
                }
                ggml_tensor* sel = ggml_get_rows(ctx, m.pool_tab, ggml_reshape_1d(ctx, top, n_top * tc));
                idx = ggml_concat(ctx, ggml_reshape_2d(ctx, sel, kp * n_top, tc), tail_t, 0);
            }
            // the kept cells' K and V rows, one matrix per KV head and token; the query heads of a KV head are the
            // columns
            ggml_tensor* flat = ggml_reshape_1d(ctx, idx, n_sel * tc);
            ggml_tensor* kg = ggml_reshape_4d(ctx, ggml_get_rows(ctx, s.kc, flat), D, Hkv, n_sel, tc);
            ggml_tensor* vg = ggml_reshape_4d(ctx, ggml_get_rows(ctx, s.vc, flat), D, Hkv, n_sel, tc);
            kg = ggml_cont(ctx, ggml_permute(ctx, kg, 0, 2, 1, 3));   // [D, n_sel, Hkv, tc]
            ggml_tensor* vt = ggml_cont(ctx, ggml_permute(ctx, vg, 1, 2, 0, 3));   // [n_sel, D, Hkv, tc]
            ggml_tensor* qc = ggml_view_3d(ctx, q, D, H, tc, q->nb[1], q->nb[2], (size_t) c0 * q->nb[2]);
            qc = ggml_reshape_4d(ctx, ggml_cont(ctx, qc), D, G, Hkv, tc);
            ggml_tensor* kqv = ggml_mul_mat(ctx, kg, qc);   // [n_sel, G, Hkv, tc]
            ggml_prec_set_acc(kqv, GGML_PREC_F32);
            kqv = ggml_reshape_4d(ctx, kqv, n_sel, 1, H, tc);   // the mask broadcasts over the heads
            kqv = ggml_soft_max_ext(ctx, kqv, mask_t, kq_scale, 0.0f);
            ggml_tensor* o = ggml_mul_mat(ctx, vt, ggml_reshape_4d(ctx, kqv, n_sel, G, Hkv, tc));   // [D, G, Hkv, tc]
            push(ggml_reshape_4d(ctx, o, D, H, 1, tc));
        }
        while (outs.size() >= 2) {   // the unequal rest, newest first
            ggml_tensor* b = outs.back().first;
            outs.pop_back();
            outs.back().first = ggml_concat(ctx, outs.back().first, b, 3);
        }
        ggml_tensor* o = ggml_reshape_2d(ctx, ggml_cont(ctx, outs[0].first), D * H, T);
        o = ggml_mul(ctx, o, ggml_sigmoid(ctx, gate));
        return mm(m.wl(il, "attn_output.weight"), o);
    }

    // ---- MoE feed-forward beside the shared expert (build_layer_ffn, build_moe_ffn)

    ggml_tensor* ffn(int il, ggml_tensor* x) {
        const int64_t E = g.n_embd, ne = g.n_expert, nu = g.n_expert_used;
        // the router: softmax over the experts, the top ones kept, their weights renormalised
        ggml_tensor* probs = ggml_soft_max(ctx, mm(m.wl(il, "ffn_gate_inp.weight"), x));   // [ne, T]
        ggml_tensor* top = ggml_cont(ctx, ggml_argsort_top_k(ctx, probs, (int) nu));       // [nu, T]
        if (m.o.keep_routes) {
            ggml_set_output(top);
            routes.push_back(top);
        }
        ggml_tensor* wts = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, ne, T), top);   // [1, nu, T]
        ggml_tensor* w2 = ggml_reshape_2d(ctx, wts, nu, T);
        ggml_tensor* sum = ggml_clamp(ctx, ggml_sum_rows(ctx, w2), 6.103515625e-5f, INFINITY);
        wts = ggml_reshape_3d(ctx, ggml_div(ctx, w2, sum), 1, nu, T);

        ggml_tensor* x3 = ggml_reshape_3d(ctx, x, E, 1, T);
        ggml_tensor *gate, *up;
        if (ggml_tensor* gu = m.wl(il, "ffn_gate_up_exps.weight")) {   // one product: the gate rows, then the up rows
            ggml_tensor* y = mm_id(gu, x3, top);   // [2*F, nu, T]
            const int64_t F = y->ne[0] / 2;
            gate = ggml_cont(ctx, ggml_view_3d(ctx, y, F, nu, T, y->nb[1], y->nb[2], 0));
            up = ggml_cont(ctx, ggml_view_3d(ctx, y, F, nu, T, y->nb[1], y->nb[2], (size_t) F * y->nb[0]));
        } else {
            up = mm_id(m.wl(il, "ffn_up_exps.weight"), x3, top);
            gate = mm_id(m.wl(il, "ffn_gate_exps.weight"), x3, top);
        }
        ggml_tensor* down = mm_id(m.wl(il, "ffn_down_exps.weight"), ggml_swiglu_split(ctx, gate, up), top);
        down = ggml_mul(ctx, down, wts);   // [E, nu, T]
        ggml_tensor* out = ggml_view_2d(ctx, down, E, T, down->nb[2], 0);
        for (int64_t i = 1; i < nu; ++i)
            out = ggml_add(ctx, out, ggml_view_2d(ctx, down, E, T, down->nb[2], (size_t) i * down->nb[1]));

        // the shared expert with its own sigmoid gate (one value per token)
        ggml_tensor* sh = ggml_swiglu_split(ctx, mm(m.wl(il, "ffn_gate_shexp.weight"), x),
                                            mm(m.wl(il, "ffn_up_shexp.weight"), x));
        sh = mm(m.wl(il, "ffn_down_shexp.weight"), sh);
        ggml_tensor* sg = ggml_sigmoid(ctx, mm(ggml_reshape_2d(ctx, m.wl(il, "ffn_gate_inp_shexp.weight"), E, 1), x));
        return ggml_add(ctx, out, ggml_mul(ctx, sh, sg));
    }

    // ---- PLE (build_ple): the n-gram rows mixed into the residual streams through a gated value and a causal
    // depthwise convolution dilated by the n-gram size
    ggml_tensor* ple(int il, ggml_tensor* R, ggml_tensor* emb) {
        const Q4LayerState& s = m.ls[(size_t) il];
        const int64_t E = g.n_embd, hc = g.hc, S = E * hc;
        const int64_t kern = g.ple_conv_kernel, dil = g.ple_ngram, hist = (kern - 1) * dil;
        auto grouped = [&](ggml_tensor* t, const char* wname) {   // RMSNorm per stream, a [n_embd, hc] weight
            return ggml_mul(ctx, ggml_rms_norm(ctx, t, g.rms_eps), ggml_reshape_2d(ctx, m.wl(il, wname), E, hc));
        };
        ggml_tensor* key = grouped(ggml_reshape_3d(ctx, mm(m.wl(il, "ple_key.weight"), emb), E, hc, T),
                                   "ple_norm_key.weight");
        ggml_tensor* value = mm(m.wl(il, "ple_value.weight"), emb);   // [E, T]
        ggml_tensor* query = grouped(R, "ple_norm_query.weight");
        // per-stream dot product, then a signed square root before the sigmoid
        ggml_tensor* sc = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, key, query)), 1.0f / std::sqrt((float) E));
        ggml_tensor* mag = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, sc), 1e-6f, INFINITY));
        ggml_tensor* gate = ggml_sigmoid(ctx, ggml_mul(ctx, ggml_sgn(ctx, sc), mag));   // [1, hc, T]
        ggml_tensor* gated = ggml_mul(ctx, ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, value, E, 1, T), E, hc, T, 1), gate);
        ggml_tensor* normed = ggml_reshape_3d(ctx, grouped(gated, "ple_norm_conv.weight"), S, T, 1);

        // out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation], the history of earlier slices prepended
        ggml_tensor* padded = ggml_concat(ctx, s.ple, ggml_transpose(ctx, normed), 0);   // [hist + T, S, 1]
        expand(ggml_cpy(ctx, ggml_view_3d(ctx, padded, hist, S, 1, padded->nb[1], padded->nb[2],
                                          (size_t) T * padded->nb[0]), s.ple));
        ggml_tensor* kshape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kern, 1);
        ggml_tensor* im = ggml_im2col(ctx, kshape, ggml_reshape_3d(ctx, padded, hist + T, 1, S), 1, 0, 0, 0, (int) dil,
                                      0, false, GGML_TYPE_F32);   // [kern, T, S]
        ggml_tensor* wc = ggml_reshape_3d(ctx, m.wl(il, "ple_conv1d.weight"), kern, 1, S);
        ggml_tensor* y = ggml_mul_mat(ctx, wc, ggml_reshape_4d(ctx, im, kern, T, S, 1));   // [1, T, S]
        y = ggml_cont(ctx, ggml_permute(ctx, y, 2, 1, 0, 3));                              // [S, T, 1]
        ggml_tensor* conv = ggml_reshape_3d(ctx, ggml_silu(ctx, ggml_reshape_2d(ctx, y, S, T)), E, hc, T);
        return ggml_add(ctx, R, ggml_add(ctx, gated, conv));
    }

    // the head over the last row, or every row: the final mixer is the output norm
    ggml_tensor* head(ggml_tensor* R, bool all_rows) {
        const int64_t rows = all_rows ? T : 1;
        ggml_tensor* last = ggml_view_3d(ctx, R, g.n_embd, g.hc, rows, R->nb[1], R->nb[2],
                                         (size_t) (T - rows) * R->nb[2]);
        ggml_tensor* h = hc_mix(last, "output_hc", nullptr);
        ggml_tensor* out = m.w("output.weight") ? m.w("output.weight") : m.w("token_embd.weight");
        ggml_tensor* logits = mm(out, h);
        ggml_set_output(logits);
        expand(logits);
        return logits;
    }
};

}  // namespace

// the layers' fixed part plus what grows with T: the per-chunk gathers and the float-expert groups
size_t Q4Metal::Impl::graph_size(int T) const {
    const size_t n_attn = (size_t) std::count(g.recurrent.begin(), g.recurrent.end(), 0);
    const size_t chunk = (size_t) std::max(1, o.attn_chunk);
    return kGraphNodes + n_attn * (((size_t) T + chunk - 1) / chunk) * kChunkTensors +
           g.recurrent.size() * (((size_t) T + kFloatGroup - 1) / kFloatGroup) * kGroupTensors;
}

bool Q4Metal::Impl::run_slice(const int32_t* tok, const float* embd, const int32_t* pos4, int T, bool all_rows,
                              std::vector<float>& logits, std::string& err) {
    const auto th = std::chrono::steady_clock::now();
    std::vector<float> ple_emb;
    if (g.ple_layer >= 0 && !ple_rows_of(tok, embd != nullptr, T, ple_emb, err)) return false;
    // the slice's cells' positions first: a pool this slice completes is rotated to its first member's
    cell_tyx.resize((size_t) (3 * pos));
    for (int i = 0; i < T; ++i) cell_tyx.insert(cell_tyx.end(), pos4 + 4 * i, pos4 + 4 * i + 3);
    const size_t nodes = graph_size(T);
    const size_t mem = ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false);
    if (arena.size() < mem) arena.resize(mem);
    ggml_init_params ip{mem, arena.data(), true};
    ggml_context* ctx = ggml_init(ip);
    Builder b{*this, g, ctx, ggml_new_graph_custom(ctx, nodes, false), T, pos, {}, nullptr};
    b.pos = b.pos_input(pos4, T, embd != nullptr);
    ggml_tensor* e;   // [n_embd, T] F32
    if (embd) {
        e = b.input(GGML_TYPE_F32, g.n_embd, T, embd, (size_t) T * (size_t) g.n_embd * sizeof(float));
    } else {
        ggml_tensor* ids = b.input(GGML_TYPE_I32, T, 1, tok, (size_t) T * sizeof(int32_t));
        e = ggml_get_rows(ctx, w("token_embd.weight"), ids);
    }
    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor* R = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, e, g.n_embd, 1, T), g.n_embd, g.hc, T, 1);
    for (int il = 0; il < g.n_layer; ++il) {
        const std::string blk = "blk." + std::to_string(il);
        if (il == g.ple_layer) {
            ggml_tensor* emb = b.input(GGML_TYPE_F32, g.n_embd, T, ple_emb.data(), ple_emb.size() * sizeof(float));
            R = b.ple(il, R, emb);
        }
        ggml_tensor* inj = nullptr;
        ggml_tensor* x = b.hc_mix(R, blk + ".hc_attn", &inj);
        x = g.recurrent[(size_t) il] ? b.gdn(il, x) : b.attn(il, x);
        R = b.hc_post(x, R, inj);
        x = b.hc_mix(R, blk + ".hc_ffn", &inj);
        R = b.hc_post(b.ffn(il, x), R, inj);
    }
    ggml_tensor* out = b.head(R, all_rows);

    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, b.gf)) {
        ggml_free(ctx);
        err = "cannot allocate the compute graph";
        return false;
    }
    st.last_nodes = ggml_graph_n_nodes(b.gf);
    st.last_cpu_nodes = 0;
    cpu_ops.clear();
    if (gpu) {   // which nodes did not land on the GPU (views and reshapes run nowhere)
        for (int i = 0; i < ggml_graph_n_nodes(b.gf); ++i) {
            ggml_tensor* t = ggml_graph_node(b.gf, i);
            if (t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
                t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)
                continue;
            if (ggml_backend_sched_get_tensor_backend(sched, t) == gpu) continue;
            ++st.last_cpu_nodes;
            char key[160];
            std::snprintf(key, sizeof key, "%s %s<-%s [%lld %lld %lld %lld]", ggml_op_desc(t), ggml_type_name(t->type),
                          t->src[0] ? ggml_type_name(t->src[0]->type) : "-", (long long) t->ne[0], (long long) t->ne[1],
                          (long long) t->ne[2], (long long) t->ne[3]);
            ++cpu_ops[key];
        }
    }
    for (const Upload& u : b.uploads) ggml_backend_tensor_set(u.t, u.data.data(), 0, u.data.size());
    const auto t0 = std::chrono::steady_clock::now();
    st.host_seconds += std::chrono::duration<double>(t0 - th).count();
    ++st.graphs;
    if (ggml_backend_sched_graph_compute(sched, b.gf) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        err = "the compute graph failed";
        return false;
    }
    logits.resize((size_t) g.n_vocab * (all_rows ? T : 1));
    ggml_backend_tensor_get(out, logits.data(), 0, logits.size() * sizeof(float));
    st.last_routes.clear();
    for (ggml_tensor* r : b.routes) {
        const size_t at = st.last_routes.size(), n = (size_t) ggml_nelements(r);
        st.last_routes.resize(at + n);
        ggml_backend_tensor_get(r, st.last_routes.data() + at, 0, n * sizeof(int32_t));
    }
    if (o.keep_qsa_picks) read_qsa_picks(b.picks, b.qsa_top, tok, embd != nullptr, T);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    st.gpu_seconds += dt;
    if (std::getenv("MAYA_METAL_PROFILE"))
        // (sched: the graph buffer the scheduler holds on the compute backend; it grows to the largest graph seen)
        std::fprintf(stderr, "slice T=%d nodes %d (cpu %d) tensors %zu/%zu %.1f ms sched %.1f MiB\n", T, st.last_nodes,
                     st.last_cpu_nodes, ggml_used_mem(ctx) / ggml_tensor_overhead(), nodes, dt * 1e3,
                     (double) ggml_backend_sched_get_buffer_size(sched, gpu ? gpu : cpu) / 1048576.0);
    ggml_free(ctx);
    return true;
}

// The pools a pick counts as the picture's: the ones with an embedding row among their members.  A token at cell p
// sees the pools q < (p + 1) / kpool; while it sees fewer than n_top, its other picks are pools it cannot see (masked
// out of its attention) and are recorded as -1.  The log line, one a token (tab-separated, the header names the
// columns): its cell, "text" or "row", its token id (-1 for a row), the pools it sees, of those the ones holding a
// row, the picks it attends (min(pools, n_top)), then per QSA layer the picks that hold a row.
void Q4Metal::Impl::read_qsa_picks(const std::vector<ggml_tensor*>& picks, int n_top, const int32_t* tok, bool rows,
                                   int T) {
    const int64_t kp = g.idx_kpool;
    std::vector<int> qsa_layers;
    for (int il = 0; il < g.n_layer; ++il)
        if (!g.recurrent[(size_t) il]) qsa_layers.push_back(il);
    const size_t A = qsa_layers.size();
    st.last_qsa_top = n_top;
    st.last_qsa_picks.assign(A * (size_t) T * (size_t) n_top, -1);
    size_t at = 0;
    for (ggml_tensor* t : picks) {
        const size_t n = (size_t) ggml_nelements(t);
        ggml_backend_tensor_get(t, st.last_qsa_picks.data() + at, 0, n * sizeof(int32_t));
        at += n;
    }
    // a pool holds a row when one of its members is a row: the cells before the slice, then the slice's own
    const int64_t end = pos + T, n_pools = end / kp;
    std::vector<int32_t> row_before((size_t) n_pools + 1, 0);   // row_before[q]: pools < q holding a row
    std::vector<uint8_t> row_pool((size_t) n_pools, 0);
    for (int64_t q = 0; q < n_pools; ++q) {
        for (int64_t c = q * kp; c < (q + 1) * kp; ++c)
            if (c < pos ? is_row[(size_t) c] != 0 : rows) row_pool[(size_t) q] = 1;
        row_before[(size_t) q + 1] = row_before[(size_t) q] + row_pool[(size_t) q];
    }
    st.last_qsa_row_pools.assign((size_t) T, 0);
    st.last_qsa_row_picks.assign((size_t) T * A, 0);
    for (int t = 0; t < T; ++t) {
        const int64_t nv = (pos + t + 1) / kp;
        st.last_qsa_row_pools[(size_t) t] = row_before[(size_t) nv];
        for (size_t a = 0; a < A && at > 0; ++a) {
            int32_t* pk = st.last_qsa_picks.data() + (a * (size_t) T + (size_t) t) * (size_t) n_top;
            for (int j = 0; j < n_top; ++j) {
                if (pk[j] < 0 || pk[j] >= nv) {
                    pk[j] = -1;
                    continue;
                }
                st.last_qsa_row_picks[(size_t) t * A + a] += row_pool[(size_t) pk[j]];
            }
        }
    }
    if (o.qsa_log.empty()) return;
    if (!qsa_file) {
        qsa_file = std::fopen(o.qsa_log.c_str(), "a");
        if (!qsa_file) return;
        std::fprintf(qsa_file, "# kpool %lld top_k %d\ncell\tkind\ttoken\tpools\trow_pools\tpicks", (long long) kp,
                     g.idx_top_k);
        for (const int il : qsa_layers) std::fprintf(qsa_file, "\tL%d", il);
        std::fputc('\n', qsa_file);
    }
    for (int t = 0; t < T; ++t) {
        const int64_t nv = (pos + t + 1) / kp;
        std::fprintf(qsa_file, "%lld\t%s\t%d\t%lld\t%d\t%lld", (long long) (pos + t), rows ? "row" : "text",
                     rows ? -1 : tok[t], (long long) nv, st.last_qsa_row_pools[(size_t) t],
                     (long long) std::min<int64_t>(nv, n_top));
        for (size_t a = 0; a < A; ++a) std::fprintf(qsa_file, "\t%d", st.last_qsa_row_picks[(size_t) t * A + a]);
        std::fputc('\n', qsa_file);
    }
    std::fflush(qsa_file);
}

// ---------------------------------------------------------------- public API

Q4Metal::Q4Metal() : p_(new Impl) {}
Q4Metal::~Q4Metal() = default;

void Q4Metal::set_options(const Q4Options& o) {
    p_->o = o;
    if (!o.qsa_log.empty()) p_->o.keep_qsa_picks = true;
}

bool Q4Metal::load(const std::string& path, int64_t max_ctx, std::string& err) {
    Impl& m = *p_;
    if (max_ctx < 1 || m.o.n_ubatch < 1 || m.o.attn_chunk < 1) {
        err = "the context, the slice and the attention chunk need at least one token";
        return false;
    }
    m.n_ctx = max_ctx;
    if (!m.open_files(path, err) || !m.read_geometry(err) || !m.init_backends(err) || !m.load_weights(err) ||
        !m.map_table(err) || !m.init_state(err))
        return false;
    reset();
    return true;
}

void Q4Metal::reset() {
    Impl& m = *p_;
    if (m.pos > 0) m.zero_recurrent();   // the caches are positional; the recurrent states are not
    m.pos = 0;
    m.next_t = 0;
    m.toks.clear();
    m.is_row.clear();
    m.cell_tyx.clear();
}

namespace {

bool run(Q4Metal::Impl& m, const std::vector<int32_t>& tokens, bool all_rows, std::vector<float>& logits,
         std::string& err) {
    if (tokens.empty()) {
        err = "empty forward";
        return false;
    }
    if (m.pos + (int64_t) tokens.size() > m.n_ctx) {
        err = "context full (" + std::to_string(m.n_ctx) + " tokens)";
        return false;
    }
    for (int32_t t : tokens)
        if (t < 0 || t >= m.g.n_vocab) {
            err = "token id " + std::to_string(t) + " is outside the vocabulary";
            return false;
        }
    if (m.next_t + (int64_t) tokens.size() > INT32_MAX) {
        err = "the rotary positions do not fit 32 bits";
        return false;
    }
    std::vector<float> rows;
    std::vector<int32_t> pos4;
    if (all_rows) logits.clear();
    for (size_t at = 0; at < tokens.size(); at += (size_t) m.o.n_ubatch) {
        const int n = (int) std::min(tokens.size() - at, (size_t) m.o.n_ubatch);
        pos4.resize((size_t) (4 * n));
        for (int i = 0; i < n; ++i) {   // a text position expands to (p, p, p, 0) (llama_batch_allocr)
            const int32_t p = (int32_t) (m.next_t + i);
            pos4[(size_t) (4 * i)] = pos4[(size_t) (4 * i + 1)] = pos4[(size_t) (4 * i + 2)] = p;
            pos4[(size_t) (4 * i + 3)] = 0;
        }
        if (!m.run_slice(tokens.data() + at, nullptr, pos4.data(), n, all_rows, all_rows ? rows : logits, err))
            return false;
        if (all_rows) logits.insert(logits.end(), rows.begin(), rows.end());
        m.toks.insert(m.toks.end(), tokens.begin() + (long) at, tokens.begin() + (long) at + n);
        m.is_row.insert(m.is_row.end(), (size_t) n, 0);
        m.pos += n;
        m.next_t += n;
        m.st.tokens += (uint64_t) n;
    }
    return true;
}

bool run_rows(Q4Metal::Impl& m, const float* embd, int64_t n_rows, const int32_t* pos4, const int32_t* ids,
              int64_t next_t, bool all_rows, std::vector<float>& logits, std::string& err) {
    if (n_rows <= 0 || !embd || !pos4) {
        err = "empty forward of embedding rows";
        return false;
    }
    if (m.pos + n_rows > m.n_ctx) {
        err = "context full (" + std::to_string(m.n_ctx) + " tokens)";
        return false;
    }
    int32_t prev = m.pos > 0 ? m.cell_tyx[(size_t) (3 * (m.pos - 1))] : -1;
    for (int64_t i = 0; i < n_rows; ++i) {
        const int32_t t = pos4[4 * i];
        if (t < 0 || t < prev) {
            err = "embedding row position " + std::to_string(t) + " comes before the last position " +
                  std::to_string(prev);
            return false;
        }
        prev = t;
        if (ids && (ids[i] < 0 || ids[i] >= m.g.n_vocab)) {
            err = "token id " + std::to_string(ids[i]) + " is outside the vocabulary";
            return false;
        }
    }
    if (next_t <= prev || next_t > INT32_MAX) {
        err = "the text after the rows would continue at " + std::to_string(next_t) + ", not after " +
              std::to_string(prev);
        return false;
    }
    const int32_t stand_in = m.g.image_pad >= 0 ? m.g.image_pad : 0;
    std::vector<float> rows;
    if (all_rows) logits.clear();
    for (int64_t at = 0; at < n_rows; at += m.o.n_ubatch) {
        const int n = (int) std::min<int64_t>(n_rows - at, m.o.n_ubatch);
        if (!m.run_slice(nullptr, embd + at * m.g.n_embd, pos4 + 4 * at, n, all_rows, all_rows ? rows : logits, err))
            return false;
        if (all_rows) logits.insert(logits.end(), rows.begin(), rows.end());
        for (int i = 0; i < n; ++i) m.toks.push_back(ids ? ids[at + i] : stand_in);
        m.is_row.insert(m.is_row.end(), (size_t) n, 1);
        m.pos += n;
        m.st.tokens += (uint64_t) n;
    }
    m.next_t = next_t;
    return true;
}

}  // namespace

bool Q4Metal::forward(const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& err) {
    return run(*p_, tokens, false, logits, err);
}

bool Q4Metal::forward_all(const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& err) {
    return run(*p_, tokens, true, logits, err);
}

bool Q4Metal::forward_rows(const float* rows, int64_t n, const int32_t* pos4, const int32_t* ids, int64_t next_t,
                           std::vector<float>& logits, std::string& err, bool all_rows) {
    return run_rows(*p_, rows, n, pos4, ids, next_t, all_rows, logits, err);
}

int64_t Q4Metal::position() const { return p_->pos; }
int64_t Q4Metal::next_position() const { return p_->next_t; }
const std::vector<int32_t>& Q4Metal::tokens() const { return p_->toks; }

size_t Q4Metal::snapshot_bytes() const {
    size_t n = 0;
    for (const Q4LayerState& s : p_->ls)
        for (ggml_tensor* t : {s.conv, s.ssm, s.ple})
            if (t) n += ggml_nbytes(t);
    return n;
}

void Q4Metal::snapshot_save(Q4Snapshot& snap) const {
    snap.pos = p_->pos;
    snap.next_t = p_->next_t;
    snap.data.resize(snapshot_bytes());
    size_t at = 0;
    for (const Q4LayerState& s : p_->ls)
        for (ggml_tensor* t : {s.conv, s.ssm, s.ple})
            if (t) {
                ggml_backend_tensor_get(t, snap.data.data() + at, 0, ggml_nbytes(t));
                at += ggml_nbytes(t);
            }
}

bool Q4Metal::snapshot_restore(const Q4Snapshot& snap) {
    Impl& m = *p_;
    if (snap.pos < 0 || snap.pos > (int64_t) m.toks.size() || snap.data.size() != snapshot_bytes()) return false;
    size_t at = 0;
    for (Q4LayerState& s : m.ls)
        for (ggml_tensor* t : {s.conv, s.ssm, s.ple})
            if (t) {
                ggml_backend_tensor_set(t, snap.data.data() + at, 0, ggml_nbytes(t));
                at += ggml_nbytes(t);
            }
    m.pos = snap.pos;
    m.next_t = snap.next_t >= 0 ? snap.next_t : snap.pos;
    m.toks.resize((size_t) snap.pos);
    m.is_row.resize((size_t) snap.pos);
    m.cell_tyx.resize((size_t) (3 * snap.pos));
    return true;
}
int64_t Q4Metal::max_context() const { return p_->n_ctx; }
int Q4Metal::ubatch() const { return p_->o.n_ubatch; }
bool Q4Metal::kv_f16() const { return p_->o.kv_f16; }
const Q4Geometry& Q4Metal::geometry() const { return p_->g; }
const Q4Stats& Q4Metal::stats() const { return p_->st; }

std::string Q4Metal::cpu_fallbacks() const {
    std::string out;
    for (const auto& [k, n] : p_->cpu_ops) out += k + " x" + std::to_string(n) + "\n";
    return out;
}

std::string Q4Metal::describe() const {
    const Impl& m = *p_;
    const int n_attn = (int) std::count(m.g.recurrent.begin(), m.g.recurrent.end(), 0);
    char buf[640];
    std::snprintf(buf, sizeof buf,
                  "Qwen4 (qwen4exp), %d layers (%d Gated DeltaNet, %d QSA attention), %d streams, %d experts top-%d, "
                  "PLE %s; weights %.2f GB resident, n-gram table %.2f GB mapped (%s), state %.2f GB (%lld ctx, %s KV) "
                  "on %s; a decode token reads %.2f GB of weights and adds %.1f KB of state",
                  m.g.n_layer, m.g.n_layer - n_attn, n_attn, m.g.hc, m.g.n_expert, m.g.n_expert_used,
                  m.g.ple_layer >= 0 ? ("layer " + std::to_string(m.g.ple_layer)).c_str() : "none",
                  m.st.weight_bytes / 1e9, m.st.table_bytes / 1e9,
                  m.g.ple_layer >= 0 ? ggml_type_name(m.ple_type) : "-", m.st.state_bytes / 1e9, (long long) m.n_ctx,
                  m.o.kv_f16 ? "F16" : "F32", m.gpu ? ggml_backend_name(m.gpu) : "CPU", m.st.token_weight_bytes / 1e9,
                  m.st.token_state_bytes / 1e3);
    return buf;
}

}  // namespace maya::metal
