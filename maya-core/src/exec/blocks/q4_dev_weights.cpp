// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4_dev_weights.cpp - the weight plan and upload of the GPU backend (q4_dev_weights.h; docs/maya-core/GPU_DESIGN.md
// 3.3, 6.1, 6.2). The views follow the reference's layer setup (q4_ref.cpp, ref_engine::impl's constructor).

#include "q4_dev_weights.h"

#include "q4_dev.h"
#include "q4_fitq.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#if defined(__linux__)
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <unistd.h>
#    if defined(O_DIRECT)
#        define Q4W_DIRECT_IO 1
#    endif
#endif

namespace {

using q4::error;
using q4::gguf_tensor;

constexpr uint64_t k_align = 256;  // every device allocation and every vector in the vector pool

uint64_t round_up(uint64_t n, uint64_t a) {
    return (n + a - 1) / a * a;
}

std::string gb(uint64_t n) {
    char b[32];
    if (n >= (1ull << 30)) {
        std::snprintf(b, sizeof(b), "%.2f GiB", (float) ((float) n / (float) (1ull << 30)));
    } else if (n >= (1ull << 20)) {
        std::snprintf(b, sizeof(b), "%.1f MiB", (float) ((float) n / (float) (1ull << 20)));
    } else {
        std::snprintf(b, sizeof(b), "%llu B", (unsigned long long) n);
    }
    return b;
}

bool device_type(uint32_t type) {
    switch (type) {
#define Q4_CASE(T) case q4::T_##T:
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        case q4::T_FITQ:
            return true;
        default:
            return false;
    }
}

// builds the plan's tensors and host views
struct builder {
    const q4::model &                         m;
    q4w_plan &                                p;
    std::unordered_map<const gguf_tensor *, size_t> index;  // tensor -> plan.tensors

    // the reference's check (view2d, load_vec): the host can decode the type
    static void check_host(const gguf_tensor * t) {
        if (!q4::quant_can_dequantize(t->type)) {
            throw error("tensor " + t->name + ": type " + q4::type_name(t->type) +
                        " cannot be decoded by the CPU reference");
        }
    }

    q4w_tensor & add(const gguf_tensor * t, q4w_kind kind, int layer) {
        auto it = index.find(t);
        if (it != index.end()) {
            q4w_tensor & e = p.tensors[it->second];
            if (e.kind != kind) {
                throw error("tensor " + t->name + " is read both as a matrix and as a vector");
            }
            return e;
        }
        index.emplace(t, p.tensors.size());
        q4w_tensor e;
        e.t     = t;
        e.kind  = kind;
        e.layer = layer;
        p.tensors.push_back(e);
        return p.tensors.back();
    }

    // view2d of the whole tensor (slice 0); a 3-D expert tensor keeps its experts as a 3-D descriptor
    q4_wdesc mat(const gguf_tensor * t, int layer, bool experts = false) {
        q4_wdesc w;
        if (t == nullptr) {
            return w;
        }
        if (t->type == q4::T_FITQ) {
            if (t->fq == nullptr) {
                throw error("tensor " + t->name + ": T_FITQ tensor is missing fitq_tensor_desc");
            }
            if (t->ne[0] > INT32_MAX || t->ne[1] > INT32_MAX || t->ne[3] != 1 || (!experts && t->ne[2] != 1)) {
                throw error("tensor " + t->name + ": shape " + t->shape_str() + " is not a matrix the kernels take");
            }
            const int64_t expected_slices = experts ? t->ne[2] : 1;
            if (t->fq->n_slices() != expected_slices || expected_slices <= 0) {
                throw error("tensor " + t->name + ": FITQ slice count mismatch");
            }
            w.type      = q4::T_FITQ;
            w.n_in      = (int32_t) t->ne[0];
            w.n_out     = (int32_t) t->ne[1];
            w.row_bytes = 0;
            w.data      = t->fq->slice(0).span_base;
            q4w_tensor & e = add(t, q4w_kind::raw, layer);
            if (e.host_fitq == nullptr) {
                std::vector<q4_fitq_slice_desc> hdescs((size_t) expected_slices);
                std::unordered_set<const void *> seen_aux;
                uint64_t                         aux_bytes = 0;
                uint64_t                         max_sb    = 0;
                const uint32_t *                 first_in  = t->fq->slice(0).in_signs;
                const int32_t                    first_ri  = t->fq->slice(0).rot_in;
                const int32_t                    first_ro  = t->fq->slice(0).rot_out;
                bool                             all_same_in = experts && t->fq->shared_in_signs;
                for (int64_t s = 0; s < expected_slices; ++s) {
                    const q4::fitq_matrix_desc & md = t->fq->slice(s);
                    if (md.rot_in != first_ri || md.rot_out != first_ro) {
                        throw error("tensor " + t->name + ": FITQ expert slices have mismatched rotation sizes");
                    }
                    if (md.in_signs != first_in || md.rot_in != first_ri || md.in_perm != nullptr) {
                        all_same_in = false;
                    }
                    q4_fitq_slice_desc & d = hdescs[(size_t) s];
                    d.in_signs             = md.in_signs;
                    d.rows_map             = md.rows_map;
                    d.in_perm              = md.in_perm;
                    d.off_streams          = md.off_streams;
                    d.off_s_row            = md.off_s_row;
                    d.off_out_signs        = md.off_out_signs;
                    d.unit                 = md.unit;
                    d.centre256            = md.centre256;
                    d.rot_in               = md.rot_in;
                    d.rot_out              = md.rot_out;
                    d.raw_n_out            = (int32_t) md.raw_n_out;
                    d.row_block            = md.row_block;
                    d.code                 = md.code;
                    if (md.span_bytes > max_sb) {
                        max_sb = md.span_bytes;
                    }
                    if (md.in_signs != nullptr && seen_aux.insert(md.in_signs).second) {
                        aux_bytes += round_up(((uint64_t) md.n_in + 31ull) / 32ull * 4ull, k_align);
                    }
                    if (md.rows_map != nullptr && md.row_block > 0 && seen_aux.insert(md.rows_map).second) {
                        aux_bytes += round_up((uint64_t) (md.n_out / md.row_block) * 4ull, k_align);
                    }
                    if (md.in_perm != nullptr && seen_aux.insert(md.in_perm).second) {
                        aux_bytes += round_up((uint64_t) md.n_in * 4ull, k_align);
                    }
                }
                if (all_same_in) {
                    for (q4_fitq_slice_desc & d : hdescs) {
                        d.shared_in = 1;
                    }
                }
                p.host_fitq.push_back(std::move(hdescs));
                e.host_fitq       = p.host_fitq.back().data();
                e.bytes           = t->nbytes;
                e.fitq_meta_bytes = round_up((uint64_t) expected_slices * sizeof(q4_fitq_slice_desc), k_align) + aux_bytes;
                if (experts) {
                    e.experts      = true;
                    e.expert_bytes = max_sb;
                }
            }
            uint8_t code_mask = 0u;
            int64_t code_cnt[8] = {};
            for (int64_t s = 0; s < expected_slices; ++s) {
                const int8_t c = e.host_fitq[(size_t) s].code;
                if (c >= -1 && c <= 6) {
                    code_mask |= (uint8_t) (1u << (c + 1));
                    code_cnt[c + 1] += 1;
                }
            }
            int8_t  dom_code = -2;
            int64_t dom_cnt  = 0;
            for (int c = -1; c <= 6; ++c) {
                if (code_cnt[c + 1] > dom_cnt) {
                    dom_cnt  = code_cnt[c + 1];
                    dom_code = (int8_t) c;
                }
            }
            w.fitq           = e.host_fitq;
            w.fitq_rot_in    = e.host_fitq[0].rot_in;
            w.fitq_rot_out   = e.host_fitq[0].rot_out;
            w.fitq_shared_in = e.host_fitq[0].shared_in;
            w.fitq_code_mask = code_mask;
            w.fitq_dom_code  = dom_code;
            return w;
        }
        check_host(t);
        if (t->ne[0] > INT32_MAX || t->ne[1] > INT32_MAX || t->ne[3] != 1 || (!experts && t->ne[2] != 1)) {
            throw error("tensor " + t->name + ": shape " + t->shape_str() + " is not a matrix the kernels take");
        }
        w.type      = t->type;
        w.n_in      = (int32_t) t->ne[0];
        w.n_out     = (int32_t) t->ne[1];
        w.row_bytes = q4::row_bytes(t->type, t->ne[0]);
        w.data      = t->data;
        q4w_tensor & e = add(t, q4w_kind::raw, layer);
        e.bytes        = t->nbytes;
        if (experts) {
            w.expert_stride = (uint64_t) w.n_out * w.row_bytes;
            e.experts       = true;
            e.expert_bytes  = w.expert_stride;
        }
        return w;
    }

    // a matrix that stays on the host (the PLE table): its view, not uploaded
    q4_wdesc host_mat(const gguf_tensor * t) {
        q4_wdesc w;
        if (t == nullptr) {
            return w;
        }
        if (t->type == q4::T_FITQ_TABLE) {
            if (t->ne[0] > INT32_MAX || t->ne[1] > INT32_MAX || t->ne[2] != 1 || t->ne[3] != 1) {
                throw error("tensor " + t->name + ": shape " + t->shape_str() + " is not a matrix");
            }
            w.type      = t->type;
            w.n_in      = (int32_t) t->ne[0];
            w.n_out     = (int32_t) t->ne[1];
            w.row_bytes = 0;
            w.data      = t->data;
            q4w_tensor & e = add(t, q4w_kind::host, -1);
            e.bytes        = t->nbytes;
            return w;
        }
        check_host(t);
        if (t->ne[0] > INT32_MAX || t->ne[1] > INT32_MAX || t->ne[2] != 1 || t->ne[3] != 1) {
            throw error("tensor " + t->name + ": shape " + t->shape_str() + " is not a matrix");
        }
        w.type      = t->type;
        w.n_in      = (int32_t) t->ne[0];
        w.n_out     = (int32_t) t->ne[1];
        w.row_bytes = q4::row_bytes(t->type, t->ne[0]);
        w.data      = t->data;
        q4w_tensor & e = add(t, q4w_kind::host, -1);
        e.bytes        = t->nbytes;
        return w;
    }

    // load_vec: every value of the tensor as FP32, rows one after the other
    q4w_vec vec(const gguf_tensor * t, int layer) {
        q4w_vec v;
        if (t == nullptr) {
            return v;
        }
        check_host(t);
        q4w_tensor & e = add(t, q4w_kind::vec, layer);
        if (e.host_vec == nullptr) {
            const int64_t      n0 = t->ne[0];
            const int64_t      nr = t->nrows();
            const uint64_t     rb = q4::row_bytes(t->type, n0);
            std::vector<float> f((size_t) (n0 * nr));
            for (int64_t r = 0; r < nr; ++r) {
                q4::dequantize_row(t->type, t->data + (uint64_t) r * rb, f.data() + r * n0, n0);
            }
            p.host_vecs.push_back(std::move(f));
            e.host_vec = p.host_vecs.back().data();
            e.bytes    = 4 * (uint64_t) (n0 * nr);
        }
        v.data = e.host_vec;
        v.n    = (int64_t) (e.bytes / 4);
        return v;
    }
};

// bytes the device needs for a tensor's allocation, alignment included
uint64_t alloc_bytes(const q4w_tensor & e) {
    return round_up(e.bytes, k_align);
}

}  // namespace

bool q4w_tensor::is_fitq() const {
    return t != nullptr && t->type == q4::T_FITQ && t->fq != nullptr;
}

uint64_t q4w_tensor::expert_size(size_t x) const {
    if (is_fitq()) {
        return t->fq->slice((int64_t) x).span_bytes;
    }
    return expert_bytes;
}

const uint8_t * q4w_tensor::expert_host_src(size_t x) const {
    if (is_fitq()) {
        return t->fq->slice((int64_t) x).span_base;
    }
    return t->data + (uint64_t) x * expert_bytes;
}

uint64_t q4w_tensor::max_expert_bytes() const {
    return expert_bytes;
}

const char * q4w_tier_name(q4w_tier t) {
    switch (t) {
        case q4w_tier::vram:
            return "vram";
        case q4w_tier::ram:
            return "ram";
        case q4w_tier::file:
            return "file";
    }
    return "?";
}

bool q4w_same_matrix(const q4::gguf_tensor * a, const q4::gguf_tensor * b) {
    if (!a || !b) {
        return false;
    }
    if (a == b) {
        return true;
    }
    if (a->n_dims != b->n_dims || std::memcmp(a->ne, b->ne, sizeof(a->ne)) != 0) {
        return false;
    }
    if (a->type == q4::T_FITQ || b->type == q4::T_FITQ) {
        if (a->type != b->type || !a->fq || !b->fq || a->fq->n_slices() != b->fq->n_slices()) {
            return false;
        }
        for (int64_t s = 0; s < a->fq->n_slices(); ++s) {
            const q4::fitq_matrix_desc & da = a->fq->slice(s);
            const q4::fitq_matrix_desc & db = b->fq->slice(s);
            if (da.code != db.code || da.rot_in != db.rot_in || da.rot_out != db.rot_out || da.unit != db.unit ||
                da.span_bytes != db.span_bytes || da.span_base != db.span_base) {
                return false;
            }
        }
        return true;
    }
    if (a->type == b->type && a->nbytes == b->nbytes && a->data && b->data && a->nbytes <= (64ull << 20)) {
        return std::memcmp(a->data, b->data, (size_t) a->nbytes) == 0;
    }
    if (a->n_dims != 2 || !a->data || !b->data) {
        return false;
    }
    const int64_t n_in  = a->ne[0];
    const int64_t n_out = a->ne[1];
    if (n_in <= 0 || n_out <= 0 || !q4::quant_can_dequantize(a->type) || !q4::quant_can_dequantize(b->type)) {
        return false;
    }
    const size_t rb_a = q4::row_bytes(a->type, n_in);
    const size_t rb_b = q4::row_bytes(b->type, n_in);
    if (rb_a == 0 || rb_b == 0) {
        return false;
    }
    std::vector<float> ra((size_t) n_in), rb((size_t) n_in);
    const int64_t      samples = std::min<int64_t>(n_out, 32);
    for (int64_t s = 0; s < samples; ++s) {
        const int64_t row = (samples == 1) ? 0 : (s * (n_out - 1)) / (samples - 1);
        q4::dequantize_row(a->type, a->data + (size_t) row * rb_a, ra.data(), n_in);
        q4::dequantize_row(b->type, b->data + (size_t) row * rb_b, rb.data(), n_in);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int64_t j = 0; j < n_in; ++j) {
            dot += (double) ra[(size_t) j] * (double) rb[(size_t) j];
            na += (double) ra[(size_t) j] * (double) ra[(size_t) j];
            nb += (double) rb[(size_t) j] * (double) rb[(size_t) j];
        }
        if (na == 0.0 && nb == 0.0) {
            continue;
        }
        if (na == 0.0 || nb == 0.0) {
            return false;
        }
        const double cos_sim    = dot / std::sqrt(na * nb);
        const double norm_ratio = std::sqrt(na / nb);
        if (cos_sim < 0.99 || norm_ratio < 0.95 || norm_ratio > 1.05) {
            return false;
        }
    }
    return true;
}

q4w_plan q4w_make_plan(const q4::model & m, const q4w_options & opt) {
    const q4::hparams &       hp = m.hp();
    const q4::model_tensors & w  = m.w();

    q4w_plan p;
    p.m       = &m;
    p.n_dev   = !opt.budget.empty()       ? (int) opt.budget.size()
                : !opt.layer_counts.empty() ? (int) opt.layer_counts.size()
                : !opt.split.empty()        ? (int) opt.split.size()
                                            : 1;
    p.n_layer      = hp.n_layer;
    p.pin_mtp_vram = opt.pin_mtp_vram;
    p.drop_mmap    = opt.drop_mmap;
    if (!opt.split.empty() && (int) opt.split.size() != p.n_dev) {
        throw error("q4w_make_plan: " + std::to_string(opt.split.size()) + " split proportions for " +
                    std::to_string(p.n_dev) + " devices");
    }
    if (!opt.layer_counts.empty() && (int) opt.layer_counts.size() != p.n_dev) {
        throw error("q4w_make_plan: " + std::to_string(opt.layer_counts.size()) + " layer counts for " +
                    std::to_string(p.n_dev) + " devices");
    }
    if (!opt.max_alloc.empty() && (int) opt.max_alloc.size() != p.n_dev) {
        throw error("q4w_make_plan: max_alloc has " + std::to_string(opt.max_alloc.size()) + " entries for " +
                    std::to_string(p.n_dev) + " devices");
    }
    if (opt.mtp && !m.has_mtp()) {
        throw error("q4w_make_plan: MTP was requested, but " + m.mtp_note());
    }
    p.n_planned = opt.mtp ? hp.n_layer_all : hp.n_layer;

    builder b{m, p, {}};

    // ---- the layers (q4_ref.cpp, the layer loop of ref_engine::impl's constructor)
    p.host.layers.resize(p.n_planned);
    for (uint32_t il = 0; il < p.n_planned; ++il) {
        const q4::layer_tensors & t = w.layers[il];
        q4w_layer &               L = p.host.layers[il];
        const int                 l = (int) il;
        L.recr = hp.is_recr[il] != 0;
        L.ple  = hp.is_ple[il] != 0;
        L.qsa  = !L.recr && hp.is_qsa(il) && t.idx_q_proj != nullptr;
        L.mtp  = il >= hp.n_layer;

        L.hc_attn_norm = b.vec(t.hc_attn_norm, l);
        L.hc_attn_up   = b.mat(t.hc_attn_up, l);
        L.hc_attn_di   = b.mat(t.hc_attn_down_inject, l);
        L.hc_attn_down = b.mat(t.hc_attn_down, l);
        L.hc_attn_inj  = b.mat(t.hc_attn_inject, l);
        L.hc_ffn_norm  = b.vec(t.hc_ffn_norm, l);
        L.hc_ffn_up    = b.mat(t.hc_ffn_up, l);
        L.hc_ffn_di    = b.mat(t.hc_ffn_down_inject, l);
        L.hc_ffn_down  = b.mat(t.hc_ffn_down, l);
        L.hc_ffn_inj   = b.mat(t.hc_ffn_inject, l);
        L.hc_attn_n_lo = L.hc_attn_di.data ? L.hc_attn_di.n_out - (int32_t) hp.hc_mult : L.hc_attn_down.n_out;
        L.hc_ffn_n_lo  = L.hc_ffn_di.data ? L.hc_ffn_di.n_out - (int32_t) hp.hc_mult : L.hc_ffn_down.n_out;

        if (L.recr) {
            if (L.mtp) {
                throw error("q4w_make_plan: the MTP block must be a full-attention block");
            }
            L.qkvz      = b.mat(t.wqkv_gate, l);
            L.qkv       = b.mat(t.wqkv_lin, l);
            L.z         = b.mat(t.wgate_lin, l);
            L.ba        = b.mat(t.ssm_beta_alpha, l);
            L.beta      = b.mat(t.ssm_beta, l);
            L.alpha     = b.mat(t.ssm_alpha, l);
            L.ssm_out   = b.mat(t.ssm_out, l);
            L.conv1d    = b.vec(t.ssm_conv1d, l);
            L.dt        = b.vec(t.ssm_dt, l);
            L.a         = b.vec(t.ssm_a, l);
            L.ssm_norm  = b.vec(t.ssm_norm, l);
            L.qkvz_n_lo = (int32_t) hp.gdn_conv_dim();
            L.ba_n_lo   = (int32_t) hp.ssm_dt_rank;
        } else {
            if (t.wq == nullptr) {
                // the specification's graph reads attn_q / attn_k / attn_v only (a fused attn_qkv is never read)
                throw error("q4w_make_plan: layer " + std::to_string(il) +
                            " stores a fused attn_qkv, which the qwen4exp graph does not read");
            }
            L.wq     = b.mat(t.wq, l);
            L.wk     = b.mat(t.wk, l);
            L.wv     = b.mat(t.wv, l);
            L.wo     = b.mat(t.wo, l);
            L.q_norm = b.vec(t.attn_q_norm, l);
            L.k_norm = b.vec(t.attn_k_norm, l);
            if (L.qsa) {
                L.idx_q      = b.mat(t.idx_q_proj, l);
                L.idx_k      = b.mat(t.idx_k_proj, l);
                L.idx_q_norm = b.vec(t.idx_q_norm, l);
                L.idx_k_norm = b.vec(t.idx_k_norm, l);
            }
        }

        if (L.ple) {
            L.ple_key        = b.mat(t.ple_key, l);
            L.ple_value      = b.mat(t.ple_value, l);
            L.ple_norm_key   = b.vec(t.ple_norm_key, l);
            L.ple_norm_query = b.vec(t.ple_norm_query, l);
            L.ple_norm_conv  = b.vec(t.ple_norm_conv, l);
            L.ple_conv1d     = b.vec(t.ple_conv1d, l);
        }

        L.gate_inp = b.mat(t.ffn_gate_inp, l);
        L.n_ff     = (int32_t) hp.n_ff_exp[il];
        L.n_expert = (int32_t) hp.n_expert;
        if (t.ffn_gate_up_exps) {
            L.gate_up_exps = b.mat(t.ffn_gate_up_exps, l, true);
        } else {
            L.gate_exps = b.mat(t.ffn_gate_exps, l, true);
            L.up_exps   = b.mat(t.ffn_up_exps, l, true);
        }
        L.down_exps = b.mat(t.ffn_down_exps, l, true);
        L.expert_tier.assign((size_t) L.n_expert, q4w_tier::vram);
        L.shexp_gate_inp = b.mat(t.ffn_gate_inp_shexp, l);
        L.gate_sh        = b.mat(t.ffn_gate_shexp, l);
        L.up_sh          = b.mat(t.ffn_up_shexp, l);
        L.down_sh        = b.mat(t.ffn_down_shexp, l);

        if (L.mtp) {
            L.eh_proj        = b.mat(t.nextn_eh_proj, l);
            L.eh_proj_embd   = b.mat(t.nextn_eh_proj_embd, l);
            L.eh_proj_hidden = b.mat(t.nextn_eh_proj_hidden, l);
            L.enorm          = b.vec(t.nextn_enorm, l);
            L.hnorm          = b.vec(t.nextn_hnorm, l);
            L.head_norm      = b.vec(t.nextn_hc_head_norm, l);
            L.head_down      = b.mat(t.nextn_hc_head_down, l);
            L.head_up        = b.mat(t.nextn_hc_head_up, l);
        }
    }

    // ---- the globals (q4_ref.cpp:454-463)
    p.host.tok_embd  = b.mat(w.tok_embd, -1);
    p.host.output    = b.mat(w.output, -1);
    if (opt.mtp) {
        const q4::gguf_tensor * mo = w.mtp_output;
        if (!mo || q4w_same_matrix(mo, w.output)) {
            mo = w.output;
        }
        p.host.mtp_output = b.mat(mo, -1);
    }
    p.host.head_norm = b.vec(w.hc_head_norm, -1);
    p.host.head_down = b.mat(w.hc_head_down, -1);
    p.host.head_up   = b.mat(w.hc_head_up, -1);
    if (hp.has_ple()) {
        p.ple_tab       = b.host_mat(w.ple_tok_embd);
        p.has_ple_scale = w.ple_tok_embd_scale != nullptr;
        p.ple_scale     = w.ple_scale;
    }

    // ---- load-time dense INT8 (MAYA_Q4_GPU_DENSE8=auto|off|on; auto = on for FITQ, off for GGUF / --repeatable):
    // mark eligible raw 2-D BF16 tensors and
    // update their device byte budget before placement so VRAM budgeting reflects the halved footprint.
    if (opt.dense8) {
        for (q4w_tensor & e : p.tensors) {
            if (e.kind == q4w_kind::raw && !e.experts && !e.is_fitq() && e.t != nullptr && e.t->type == q4::T_BF16 &&
                e.t->n_dims >= 2 && e.t->ne[0] > 0 && (e.t->ne[0] % 128) == 0 && e.t != w.tok_embd &&
                e.t != w.output && e.t != w.mtp_output && e.t != w.mtp_tok_embd) {
                e.dense8 = true;
                e.bytes  = (uint64_t) e.t->nrows() * q4_i8g128_row_bytes(e.t->ne[0]);
            }
        }
    }
    if (opt.mtp_q4 && opt.mtp) {
        const bool head_only = (opt.backend == "cuda");
        for (q4w_tensor & e : p.tensors) {
            const bool match_mtp = head_only ? (e.t == w.mtp_output)
                                             : (e.t == w.mtp_output || e.layer == (int) hp.n_layer);
            if (e.kind == q4w_kind::raw && !e.experts && !e.is_fitq() && e.t != nullptr && e.t->type == q4::T_Q8_0 &&
                e.t->n_dims >= 2 && e.t->ne[0] > 0 && (e.t->ne[0] % 32) == 0 && match_mtp &&
                e.t != w.output && e.t != w.tok_embd && e.t != w.mtp_tok_embd) {
                e.mtp_q4 = true;
                e.bytes  = (uint64_t) e.t->nrows() * ((uint64_t) (e.t->ne[0] / 32) * 18ull);
            }
        }
    }
    if (opt.bp4_head && w.output != nullptr && w.output->fq != nullptr && !w.output_tied) {
        const q4::fitq_matrix_desc & md = w.output->fq->slice(0);
        // CUDA reads each half-row in aligned 16-byte vectors.
        const bool aligned = opt.backend != "cuda" || ((md.n_in & 31) == 0 && (md.off_streams & 15) == 0);
        if (aligned && md.code < 0 && md.rot_out <= 1 && md.rows_map == nullptr && md.in_perm == nullptr &&
            md.n_in > 0 && (md.n_in & 15) == 0 && md.n_out > 0 &&
            md.off_streams <= md.span_bytes && (uint64_t) md.n_out <= (md.span_bytes - md.off_streams) / md.n_in) {
            int span_uses = 0;
            for (const q4w_tensor & o : p.tensors) {
                if (o.kind == q4w_kind::raw && !o.experts && o.is_fitq() && o.t != nullptr &&
                    o.t->fq->slice(0).span_base == md.span_base) {
                    ++span_uses;
                }
            }
            if (span_uses == 1) {
                for (q4w_tensor & e : p.tensors) {
                    if (e.kind == q4w_kind::raw && !e.experts && e.t == w.output) {
                        e.bp4_head = true;
                        break;
                    }
                }
            }
        }
    }
    if (opt.fitq_repack) {
        auto slice_repack_ok = [](const q4::fitq_matrix_desc & md) -> bool {
            if (md.raw_n_out <= 0 || (md.raw_n_out & 127) != 0 || (md.n_out & 127) != 0 ||
                md.n_in <= 0 || (md.n_in & 63) != 0) {
                return false;
            }
            if ((md.off_streams & 15) != 0 || (md.row_block & 127) != 0 ||
                md.rot_out < 1 || md.rot_out > 128 || (md.rot_out & (md.rot_out - 1)) != 0) {
                return false;
            }
            if (md.code < -1 || md.code > 6 || md.span_base == nullptr) {
                return false;
            }
            const uint64_t w_words = md.code < 0 ? 64 : q4::fitq_code_spec(md.code)->W;
            const uint64_t stream_b = (uint64_t) (md.raw_n_out / 16) * (uint64_t) (md.n_in / 16) * (w_words * 4ull);
            return md.off_streams <= md.span_bytes && stream_b <= md.span_bytes - md.off_streams;
        };
        for (q4w_tensor & e : p.tensors) {
            if (e.kind != q4w_kind::raw || !e.is_fitq() || e.bp4_head || e.t == nullptr || e.t->fq == nullptr) {
                continue;
            }
            if (!e.experts && (e.t == w.output || e.t == w.mtp_output)) {
                continue;  // output head stays in file or bp4 layout
            }
            const int64_t ns = e.t->fq->n_slices();
            bool          ok = ns > 0;
            for (int64_t s = 0; s < ns && ok; ++s) {
                if (!slice_repack_ok(e.t->fq->slice(s))) {
                    ok = false;
                }
            }
            if (ok) {
                e.fitq_repack = true;
            }
        }
        // If two 2-D tensors share one span_base, both must agree on fitq_repack (disable if any sharer cannot).
        for (q4w_tensor & e : p.tensors) {
            if (e.kind != q4w_kind::raw || e.experts || !e.is_fitq() || !e.fitq_repack) {
                continue;
            }
            const uint8_t * sb = e.t->fq->slice(0).span_base;
            for (const q4w_tensor & o : p.tensors) {
                if (o.kind == q4w_kind::raw && !o.experts && o.is_fitq() &&
                    o.t->fq->slice(0).span_base == sb && !o.fitq_repack) {
                    e.fitq_repack = false;
                    break;
                }
            }
        }
    }

    // ---- the types the device decoders read
    for (const q4w_tensor & e : p.tensors) {
        if (e.kind == q4w_kind::raw && !device_type(e.t->type)) {
            if (e.t == w.tok_embd && !w.output_tied && opt.embd != 1) {
                continue;  // the token embedding can stay on the host, where q4::dequantize_row reads it
            }
            throw error("tensor " + e.t->name + ": type " + q4::type_name(e.t->type) + " is not supported by the " +
                        opt.backend + " backend");
        }
    }

    // ---- placement: layer ranges (6.1), then the routed experts' tiers (6.2)
    const int n_dev = p.n_dev;
    p.head_dev      = n_dev - 1;
    p.max_alloc     = opt.max_alloc;
    p.layer_dev.assign(p.n_planned, 0);
    // per layer: the bytes of everything but the routed experts; the bytes of all its routed experts; per-(layer,
    // expert) exact bytes and device slot bytes (supports both uniform GGUF experts and variable-span FITQ experts)
    const uint64_t        n_all_ex = (uint64_t) p.n_planned * hp.n_expert;
    std::vector<uint64_t> fixed(p.n_planned, 0), routed(p.n_planned, 0);
    std::vector<uint64_t> ex_exact((size_t) n_all_ex, 0), ex_slot((size_t) n_all_ex, 0);
    uint64_t head_bytes = 0;
    for (const q4w_tensor & e : p.tensors) {
        if (e.kind == q4w_kind::host || e.t == w.tok_embd) {
            continue;
        }
        const uint64_t n = alloc_bytes(e) + e.fitq_meta_bytes;
        if (e.layer < 0) {
            head_bytes += n;
        } else if (e.experts) {
            if (e.t->ne[2] != (int64_t) hp.n_expert) {
                throw error("tensor " + e.t->name + ": " + std::to_string(e.t->ne[2]) + " experts, the model has " +
                            std::to_string(hp.n_expert));
            }
            const size_t base_x = (size_t) e.layer * hp.n_expert;
            for (uint32_t x = 0; x < hp.n_expert; ++x) {
                const uint64_t sb = e.expert_size(x);
                routed[(size_t) e.layer] += sb;
                ex_exact[base_x + x] += sb;
                ex_slot[base_x + x] += round_up(sb, k_align);
            }
            fixed[(size_t) e.layer] +=
                round_up(8 * (uint64_t) e.t->ne[2], k_align) + k_align + e.fitq_meta_bytes;  // table, alignment, meta
            if (e.is_fitq()) {
                fixed[(size_t) e.layer] += round_up(8 * (uint64_t) e.t->ne[2], k_align);  // the lane's table
            }
        } else {
            fixed[(size_t) e.layer] += n;
        }
    }
    const q4w_tensor * embd = nullptr;
    for (const q4w_tensor & e : p.tensors) {
        if (e.t == w.tok_embd) {
            embd = &e;
        }
    }
    const uint64_t embd_bytes = embd != nullptr && !w.output_tied ? alloc_bytes(*embd) : 0;
    uint64_t       mtp_bytes  = 0;
    for (uint32_t il = p.n_layer; il < p.n_planned; ++il) {
        mtp_bytes += fixed[il] + routed[il];
    }
    if (!opt.layer_counts.empty()) {
        uint64_t sum = 0;
        for (int d = 0; d < n_dev; ++d) {
            if (opt.layer_counts[(size_t) d] < 0) {
                throw error("q4w_make_plan: layer count for device " + std::to_string(d) + " is negative");
            }
            sum += (uint64_t) opt.layer_counts[(size_t) d];
        }
        if (sum != p.n_layer) {
            throw error("q4w_make_plan: layer counts sum to " + std::to_string(sum) + ", the model has " +
                        std::to_string(p.n_layer) + " layers");
        }
        uint32_t il = 0;
        for (int d = 0; d < n_dev; ++d) {
            for (int c = 0; c < opt.layer_counts[(size_t) d]; ++c) {
                p.layer_dev[il++] = d;
            }
        }
    } else if (n_dev > 1) {
        std::vector<double> share((size_t) n_dev, 0.0);
        for (int d = 0; d < n_dev; ++d) {
            if (!opt.split.empty()) {
                share[(size_t) d] = opt.split[(size_t) d] > 0.0f ? (double) opt.split[(size_t) d] : 0.0;
            } else if (opt.budget.empty()) {
                share[(size_t) d] = 1.0;
            } else {
                uint64_t shared = d == p.head_dev ? head_bytes + mtp_bytes : 0;
                if (d == 0 && opt.embd != 0) {
                    shared += embd_bytes;
                }
                share[(size_t) d] = opt.budget[(size_t) d] > shared ? (double) (opt.budget[(size_t) d] - shared) : 0.0;
            }
        }
        double total_share = 0.0;
        for (double s : share) {
            total_share += s;
        }
        if (total_share <= 0.0) {
            throw error("q4w_make_plan: no device has room for a layer");
        }
        double total = 0.0;
        for (uint32_t il = 0; il < p.n_layer; ++il) {
            total += (double) (fixed[il] + routed[il]);
        }
        // layer il goes to the device whose share of the cumulated bytes holds the layer's middle
        double cum = 0.0;
        int    d   = 0;
        double end = total * share[0] / total_share;
        for (uint32_t il = 0; il < p.n_layer; ++il) {
            const double mid = cum + 0.5 * (double) (fixed[il] + routed[il]);
            while (d < n_dev - 1 && mid > end) {
                ++d;
                end += total * share[(size_t) d] / total_share;
            }
            p.layer_dev[il] = d;
            cum += (double) (fixed[il] + routed[il]);
        }
    }
    for (uint32_t il = p.n_layer; il < p.n_planned; ++il) {
        p.layer_dev[il] = p.head_dev;  // the MTP block sits with the head
    }
    for (uint32_t il = 0; il < p.n_planned; ++il) {
        p.host.layers[il].dev = p.layer_dev[il];
    }

    // the non-expert weights of each device, and what is left of its budget for the routed experts
    std::vector<uint64_t> need((size_t) n_dev, 0), room((size_t) n_dev, UINT64_MAX);
    need[(size_t) p.head_dev] += head_bytes;
    for (uint32_t il = 0; il < p.n_planned; ++il) {
        need[(size_t) p.layer_dev[il]] += fixed[il];
    }
    if (w.output_tied && embd != nullptr) {
        need[(size_t) p.head_dev] += alloc_bytes(*embd);  // one tensor: the head's matrix and the embedding
    }
    for (int d = 0; d < n_dev; ++d) {
        if (opt.budget.empty()) {
            continue;
        }
        if (need[(size_t) d] > opt.budget[(size_t) d]) {
            throw error("q4w_make_plan: device " + std::to_string(d) + " needs " + gb(need[(size_t) d]) +
                        " for the weights of its layers besides the routed experts, and has " +
                        gb(opt.budget[(size_t) d]) + " for weights");
        }
        room[(size_t) d] = opt.budget[(size_t) d] - need[(size_t) d];
    }

    // the token embedding: on the first device when it fits beside every routed expert of that device (or when
    // asked), else on the host (3.3); tied to the output it is the head's matrix
    if (embd != nullptr) {
        if (w.output_tied) {
            p.embd_dev = p.head_dev;
        } else {
            uint64_t routed0 = 0;
            for (uint32_t il = 0; il < p.n_planned; ++il) {
                if (p.layer_dev[il] == 0) {
                    routed0 += routed[il];
                }
            }
            const bool fits     = room[0] == UINT64_MAX || room[0] >= embd_bytes + routed0;
            const bool can_dev  = device_type(embd->t->type);
            if (opt.embd == 1 || (opt.embd == -1 && fits && can_dev)) {
                if (room[0] != UINT64_MAX && room[0] < embd_bytes) {
                    throw error("q4w_make_plan: the token embedding (" + gb(embd_bytes) +
                                ") does not fit on device 0");
                }
                p.embd_dev = 0;
                if (room[0] != UINT64_MAX) {
                    room[0] -= embd_bytes;
                }
            } else {
                p.embd_dev = -1;
            }
        }
    }

    // routed experts in hot order (opt.hot), else by index (6.2): expert 0 of every layer of the device, then expert 1.
    // When pin_mtp_vram is enabled (Pascal default / MAYA_Q4_GPU_MTP_VRAM=1), place MTP layer experts in VRAM first.
    std::vector<uint32_t> order;
    {
        const uint64_t       n_all = (uint64_t) p.n_planned * hp.n_expert;
        std::vector<uint8_t> seen((size_t) n_all, 0);
        if (opt.pin_mtp_vram && p.n_planned > p.n_layer) {
            for (uint32_t il = p.n_layer; il < p.n_planned; ++il) {
                for (uint32_t e = 0; e < hp.n_expert; ++e) {
                    const uint32_t x = il * hp.n_expert + e;
                    seen[x]          = 1;
                    order.push_back(x);
                }
            }
        }
        for (uint32_t x : opt.hot) {
            if (x < n_all && !seen[x]) {
                seen[x] = 1;
                order.push_back(x);
            }
        }
        for (uint32_t e = 0; e < hp.n_expert; ++e) {
            for (uint32_t il = 0; il < p.n_planned; ++il) {
                if (!seen[(size_t) il * hp.n_expert + e]) {
                    order.push_back(il * hp.n_expert + e);
                }
            }
        }
    }
    // Pass 1: fill each device's VRAM room in hot order; Pass 2: fill the global RAM tier in hot order, rest to file.
    for (uint32_t il = 0; il < p.n_planned; ++il) {
        p.host.layers[il].expert_tier.assign((size_t) p.host.layers[il].n_expert, q4w_tier::file);
    }
    for (uint32_t x : order) {
        const uint32_t il = x / hp.n_expert, e = x % hp.n_expert;
        const int      d  = p.layer_dev[il];
        const uint64_t sb = ex_slot[x];
        if (room[(size_t) d] == UINT64_MAX || sb <= room[(size_t) d]) {
            p.host.layers[il].expert_tier[e] = q4w_tier::vram;
            if (room[(size_t) d] != UINT64_MAX) {
                room[(size_t) d] -= sb;
            }
        }
    }
    uint64_t ram_left = opt.ram_experts;
    for (uint32_t x : order) {
        const uint32_t il = x / hp.n_expert, e = x % hp.n_expert;
        q4w_tier &     tr = p.host.layers[il].expert_tier[e];
        if (tr == q4w_tier::vram) {
            continue;
        }
        const uint64_t eb = ex_exact[x];
        if (eb <= ram_left) {
            tr = q4w_tier::ram;
            ram_left -= eb;
            p.ram_bytes += eb;
        } else {
            tr = q4w_tier::file;
            p.file_bytes += eb;
        }
    }

    // ---- each tensor's device and device bytes
    p.dev_bytes.assign((size_t) n_dev, 0);
    // (opt.expert_tables_partial) the devices that hold a layer with an expert outside VRAM
    std::vector<uint8_t> dev_partial((size_t) n_dev, 0);
    if (opt.expert_tables_partial) {
        for (uint32_t il = 0; il < p.n_planned; ++il) {
            for (q4w_tier tr : p.host.layers[il].expert_tier) {
                if (tr != q4w_tier::vram) {
                    dev_partial[(size_t) p.layer_dev[il]] = 1;
                    break;
                }
            }
        }
    }
    for (q4w_tensor & e : p.tensors) {
        if (e.kind == q4w_kind::host) {
            e.dev = -1;
            p.host_bytes += e.bytes;
            continue;
        }
        if (e.t == w.tok_embd) {
            e.dev = p.embd_dev;
            if (e.dev < 0) {
                e.kind = q4w_kind::host;
                p.host_bytes += e.bytes;
                continue;
            }
        } else {
            e.dev = e.layer < 0 ? p.head_dev : p.layer_dev[(size_t) e.layer];
        }
        const uint64_t max_alloc =
            opt.max_alloc.empty() || opt.max_alloc[(size_t) e.dev] == 0 ? UINT64_MAX : opt.max_alloc[(size_t) e.dev];
        if (e.experts) {
            const q4w_layer & L          = p.host.layers[(size_t) e.layer];
            uint64_t          resident   = 0;
            uint64_t          res_exact  = 0;
            uint64_t          res_slots  = 0;
            for (size_t x = 0; x < L.expert_tier.size(); ++x) {
                if (L.expert_tier[x] == q4w_tier::vram) {
                    const uint64_t sb = e.expert_size(x);
                    ++resident;
                    res_exact += sb;
                    res_slots += round_up(sb, k_align);
                }
            }
            if (e.max_expert_bytes() > max_alloc) {
                throw error("tensor " + e.t->name + ": one expert (" + gb(e.max_expert_bytes()) +
                            ") is larger than the device's largest allocation (" + gb(max_alloc) + ")");
            }
            e.bytes = res_exact;
            e.slots = e.is_fitq() || opt.expert_tables || resident != L.expert_tier.size() || e.bytes > max_alloc ||
                      dev_partial[(size_t) e.dev] != 0;
            if (e.slots) {
                // per-expert slots and a table of their pointers (plus FITQ metadata if applicable)
                p.dev_bytes[(size_t) e.dev] +=
                    res_slots + round_up(8 * (uint64_t) L.expert_tier.size(), k_align) + e.fitq_meta_bytes;
                if (e.is_fitq()) {
                    p.dev_bytes[(size_t) e.dev] += round_up(8 * (uint64_t) L.expert_tier.size(), k_align);
                }
                continue;
            }
        } else if (e.kind == q4w_kind::raw && e.bytes > max_alloc) {
            throw error("tensor " + e.t->name + " (" + gb(e.bytes) + ") is larger than the device's largest allocation (" +
                        gb(max_alloc) + ")");
        }
        p.dev_bytes[(size_t) e.dev] += alloc_bytes(e) + e.fitq_meta_bytes;
    }
    return p;
}

std::vector<std::string> q4w_plan::describe() const {
    std::vector<std::string> out;
    for (int d = 0; d < n_dev; ++d) {
        int lo = -1, hi = -1;
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (layer_dev[il] == d) {
                lo = lo < 0 ? (int) il : lo;
                hi = (int) il;
            }
        }
        std::string s = "weights on device " + std::to_string(d) + ": " + gb(dev_bytes[(size_t) d]);
        s += lo < 0 ? std::string(", no layers") : ", layers " + std::to_string(lo) + "-" + std::to_string(hi);
        if (embd_dev == d) {
            s += ", token embedding";
        }
        if (head_dev == d) {
            s += ", head";
            if (n_planned > n_layer) {
                s += " and MTP block";
            }
        }
        out.push_back(s);
    }
    uint32_t n_vram = 0, n_ram = 0, n_file = 0;
    for (const q4w_layer & L : host.layers) {
        for (q4w_tier t : L.expert_tier) {
            n_vram += t == q4w_tier::vram ? 1 : 0;
            n_ram += t == q4w_tier::ram ? 1 : 0;
            n_file += t == q4w_tier::file ? 1 : 0;
        }
    }
    out.push_back("routed experts: " + std::to_string(n_vram) + " in VRAM, " + std::to_string(n_ram) + " in RAM (" +
                  gb(ram_bytes) + "), " + std::to_string(n_file) + " in the file (" + gb(file_bytes) + ")");
    if (host_bytes > 0) {
        std::string what;
        if (ple_tab.data != nullptr || ple_tab.type == q4::T_FITQ_TABLE) {
            what = "the PLE table";
        }
        if (embd_dev < 0 && host.tok_embd.data != nullptr) {
            what += what.empty() ? "the token embedding" : " and the token embedding";
        }
        out.push_back("on the host: " + gb(host_bytes) + " (" + what + ")");
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// upload

namespace {

void wait_event(q4_dev_ops & ops, int ev) {
    while (!ops.event_done(ev)) {
        std::this_thread::yield();
    }
}

// Bulk reads from a FITQ container with O_DIRECT. Walking the mapped file's page faults through NFS/FS-Cache costs
// ~100 us of kernel CPU per 4 KiB page (a few MiB/s per core, worse in parallel); an O_DIRECT pread of the same span
// streams at wire speed with almost no CPU. Directories/systems without O_DIRECT keep the mapping fallback.
struct direct_buf {
    uint8_t * p   = nullptr;
    size_t    cap = 0;
    direct_buf()  = default;
    ~direct_buf() { std::free(p); }
    direct_buf(const direct_buf &)             = delete;
    direct_buf & operator=(const direct_buf &) = delete;
    bool         ensure(size_t n) {
        if (n <= cap) {
            return true;
        }
        std::free(p);
        p   = nullptr;
        cap = 0;
#if defined(Q4W_DIRECT_IO)
        void * q = nullptr;
        if (posix_memalign(&q, 4096, n) != 0) {
            return false;
        }
        p   = static_cast<uint8_t *>(q);
        cap = n;
        return true;
#else
        (void) n;
        return false;
#endif
    }
};

bool direct_io_enabled() {
    const char * e = std::getenv("MAYA_Q4_O_DIRECT");
    if (e == nullptr || *e == '\0') {
        return true;
    }
    return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0 ||
             std::strcmp(e, "no") == 0);
}

struct direct_pool {
    std::unordered_map<const std::string *, int> fds;
    ~direct_pool() {
#if defined(Q4W_DIRECT_IO)
        for (auto & kv : fds) {
            if (kv.second >= 0) {
                ::close(kv.second);
            }
        }
#endif
    }
    void add(const std::string * path) {
        if (!direct_io_enabled() || path == nullptr || fds.count(path) != 0) {
            return;
        }
        int fd = -1;
#if defined(Q4W_DIRECT_IO)
        fd = ::open(path->c_str(), O_RDONLY | O_DIRECT);
#endif
        fds.emplace(path, fd);
    }
    int get(const std::string * path) const {
        if (path == nullptr) {
            return -1;
        }
        auto it = fds.find(path);
        return it == fds.end() ? -1 : it->second;
    }
};

// Reads [foff, foff + n) from fd into a 4 KiB aligned buffer (pread O_DIRECT wants aligned offsets, lengths and
// destination), pointing `out` at the first wanted byte. The buffer may be up to n + 8 KiB.
bool read_span_direct(int fd, uint64_t foff, uint64_t n, direct_buf & buf, const uint8_t *& out) {
#if defined(Q4W_DIRECT_IO)
    if (fd < 0) {
        return false;
    }
    if (n == 0) {
        out = nullptr;
        return true;
    }
    if (n > (uint64_t) ((size_t) -1) - 16384u) {
        return false;
    }
    const size_t need = (size_t) n;
    if (!buf.ensure(need + 16384u)) {
        return false;
    }
    const size_t   a       = 4096;
    const uint64_t astart  = foff & ~((uint64_t) a - 1);
    const size_t   prefix  = (size_t) (foff - astart);
    const size_t   want    = prefix + need;
    const size_t   alen    = (want + a - 1) / a * a;
    if (alen > buf.cap) {
        return false;
    }
    size_t have = 0;
    while (have < alen) {
        const ssize_t r = ::pread(fd, buf.p + have, alen - have, (off_t) (astart + have));
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            break;
        }
        have += (size_t) r;
        if (have % a != 0) {
            break;  // a short non-aligned read cannot be continued with O_DIRECT
        }
    }
    if (have < want) {
        return false;
    }
    out = buf.p + prefix;
    return true;
#else
    (void) fd;
    (void) foff;
    (void) n;
    (void) buf;
    (void) out;
    return false;
#endif
}

// copies host bytes to a device through two pinned staging chunks on the device's copy queue
struct stager {
    q4_dev_ops & ops;
    int          dev;
    uint64_t     chunk;
    void *       buf[2] = {nullptr, nullptr};
    int          ev[2]  = {-1, -1};
    int          next   = 0;
    direct_buf   file_buf;

    stager(q4_dev_ops & o, int d, uint64_t c) : ops(o), dev(d), chunk(c) {}

    stager(const stager &)             = delete;
    stager & operator=(const stager &) = delete;

    ~stager() {
        for (int k = 0; k < 2; ++k) {
            if (ev[k] >= 0) {
                try {
                    wait_event(ops, ev[k]);
                } catch (...) {
                }
                ops.event_free(ev[k]);
            }
            if (buf[k] != nullptr) {
                ops.release(dev, buf[k], q4_mem::host_pinned);
            }
        }
    }

    void put(void * dst, const void * src, uint64_t n) {
        const q4_launch l{dev, q4_queue_copy};
        for (uint64_t off = 0; off < n;) {
            const uint64_t len = std::min(chunk, n - off);
            const int      k   = next;
            next ^= 1;
            if (ev[k] >= 0) {
                wait_event(ops, ev[k]);
                ops.event_free(ev[k]);
                ev[k] = -1;
            }
            if (buf[k] == nullptr) {
                buf[k] = ops.alloc(dev, (size_t) chunk, q4_mem::host_pinned);
            }
            std::memcpy(buf[k], static_cast<const uint8_t *>(src) + off, (size_t) len);
            ops.copy(l, static_cast<uint8_t *>(dst) + off, buf[k], (size_t) len);
            ev[k] = ops.event_record(l);
            off += len;
        }
    }

    // Like put(), reading each chunk from `fd` at [file_off, file_off + n) with O_DIRECT; a chunk that cannot be read
    // directly is copied from the mapped `fallback` bytes instead.
    void put_file(void * dst, int fd, uint64_t file_off, const void * fallback, uint64_t n) {
        if (fd < 0) {
            put(dst, fallback, n);
            return;
        }
        const q4_launch l{dev, q4_queue_copy};
        for (uint64_t off = 0; off < n;) {
            const uint64_t len = std::min(chunk, n - off);
            const int      k   = next;
            next ^= 1;
            if (ev[k] >= 0) {
                wait_event(ops, ev[k]);
                ops.event_free(ev[k]);
                ev[k] = -1;
            }
            if (buf[k] == nullptr) {
                buf[k] = ops.alloc(dev, (size_t) chunk, q4_mem::host_pinned);
            }
            const uint8_t * src = nullptr;
            if (read_span_direct(fd, file_off + off, len, file_buf, src)) {
                std::memcpy(buf[k], src, (size_t) len);
            } else {
                std::memcpy(buf[k], static_cast<const uint8_t *>(fallback) + off, (size_t) len);
            }
            ops.copy(l, static_cast<uint8_t *>(dst) + off, buf[k], (size_t) len);
            ev[k] = ops.event_record(l);
            off += len;
        }
    }

    void finish() {
        for (int k = 0; k < 2; ++k) {
            if (ev[k] >= 0) {
                wait_event(ops, ev[k]);
                ops.event_free(ev[k]);
                ev[k] = -1;
            }
        }
    }
};

}  // namespace

void q4w_upload(q4_dev_ops & ops, q4w_plan & p, uint64_t chunk_bytes) {
    if (p.uploaded) {
        throw error("q4w_upload: the plan is uploaded already");
    }
    if (chunk_bytes == 0) {
        throw error("q4w_upload: the staging chunk must be above zero bytes");
    }
    if (ops.n_devices() < p.n_dev) {
        throw error("q4w_upload: the plan has " + std::to_string(p.n_dev) + " devices, the backend " +
                    std::to_string(ops.n_devices()));
    }
    auto take = [&](int dev, uint64_t n) {
        void * ptr = ops.alloc(dev, (size_t) (n == 0 ? 1 : n), q4_mem::device);
        p.allocs.emplace_back(dev, ptr);
        return static_cast<uint8_t *>(ptr);
    };
    std::unordered_map<const float *, const float *> vec_dev;
    std::unique_ptr<q4::thread_pool> repack_pool;
    direct_pool                       directs;
    for (const q4w_tensor & e : p.tensors) {
        if (e.t == nullptr) {
            continue;
        }
        directs.add(e.t->file_path);
        if (e.t->type == q4::T_FITQ && e.t->fq != nullptr) {
            for (int64_t s = 0; s < e.t->fq->n_slices(); ++s) {
                directs.add(e.t->fq->slice(s).file_path);
            }
        }
    }
    const auto span_fd = [&](const q4::fitq_matrix_desc & md) -> int {
        return (md.file_path != nullptr && md.span_off != 0) ? directs.get(md.file_path) : -1;
    };
    const auto tensor_fd = [&](const q4w_tensor & e) -> int {
        return (e.t != nullptr && e.t->file_path != nullptr && e.t->file_off != 0) ? directs.get(e.t->file_path) : -1;
    };
    for (int d = 0; d < p.n_dev; ++d) {
        stager st(ops, d, chunk_bytes);
        // the vectors: one pool per device
        uint64_t pool = 0;
        for (const q4w_tensor & e : p.tensors) {
            if (e.kind == q4w_kind::vec && e.dev == d) {
                pool += round_up(e.bytes, k_align);
            }
        }
        if (pool > 0) {
            std::vector<uint8_t> img((size_t) pool, 0);
            uint8_t *            base = take(d, pool);
            uint64_t             off  = 0;
            for (q4w_tensor & e : p.tensors) {
                if (e.kind == q4w_kind::vec && e.dev == d) {
                    std::memcpy(img.data() + off, e.host_vec, (size_t) e.bytes);
                    e.dptr = base + off;
                    vec_dev.emplace(e.host_vec, reinterpret_cast<const float *>(e.dptr));
                    off += round_up(e.bytes, k_align);
                }
            }
            st.put(base, img.data(), pool);  // put copies img into the staging chunks before it returns
        }
        // Disable fitq_repack on 3-D expert tensors if any expert in the plan lives outside VRAM (preserves swap / CPU lane).
        if (d == 0) {
            bool any_non_vram_expert = false;
            for (const q4w_layer & L : p.host.layers) {
                for (q4w_tier t : L.expert_tier) {
                    if (t != q4w_tier::vram) {
                        any_non_vram_expert = true;
                        break;
                    }
                }
                if (any_non_vram_expert) {
                    break;
                }
            }
            if (any_non_vram_expert) {
                for (q4w_tensor & e : p.tensors) {
                    if (e.experts && e.fitq_repack) {
                        e.fitq_repack = false;
                    }
                }
            }
        }
        // FITQ metadata pool on device d: deduplicated in_signs / rows_map / in_perm plus slice descriptor arrays
        {
            std::unordered_map<const void *, uint64_t> aux_off;
            std::vector<uint8_t>                       meta_img;
            auto add_aux = [&](const void * hptr, uint64_t nbytes) -> uint64_t {
                if (hptr == nullptr || nbytes == 0) {
                    return UINT64_MAX;
                }
                auto it = aux_off.find(hptr);
                if (it != aux_off.end()) {
                    return it->second;
                }
                const uint64_t off = round_up(meta_img.size(), k_align);
                meta_img.resize((size_t) (off + nbytes), 0);
                std::memcpy(meta_img.data() + off, hptr, (size_t) nbytes);
                aux_off.emplace(hptr, off);
                return off;
            };
            std::vector<std::pair<q4w_tensor *, uint64_t>> desc_locs;
            for (q4w_tensor & e : p.tensors) {
                if (e.kind != q4w_kind::raw || e.dev != d || !e.is_fitq()) {
                    continue;
                }
                const int64_t ns = e.t->fq->n_slices();
                for (int64_t s = 0; s < ns; ++s) {
                    const q4::fitq_matrix_desc & md = e.t->fq->slice(s);
                    if (md.in_signs != nullptr) {
                        add_aux(md.in_signs, ((uint64_t) md.n_in + 31ull) / 32ull * 4ull);
                    }
                    if (md.rows_map != nullptr && md.row_block > 0) {
                        add_aux(md.rows_map, (uint64_t) (md.n_out / md.row_block) * 4ull);
                    }
                    if (md.in_perm != nullptr) {
                        add_aux(md.in_perm, (uint64_t) md.n_in * 4ull);
                    }
                }
                const uint64_t doff = round_up(meta_img.size(), k_align);
                const uint64_t dsz  = (uint64_t) ns * sizeof(q4_fitq_slice_desc);
                meta_img.resize((size_t) (doff + dsz), 0);
                desc_locs.emplace_back(&e, doff);
            }
            if (!meta_img.empty()) {
                const uint64_t msz   = round_up(meta_img.size(), k_align);
                meta_img.resize((size_t) msz, 0);
                uint8_t *      mbase = take(d, msz);
                for (const auto & loc : desc_locs) {
                    q4w_tensor &  e  = *loc.first;
                    const int64_t ns = e.t->fq->n_slices();
                    std::vector<q4_fitq_slice_desc> dd((size_t) ns);
                    for (int64_t s = 0; s < ns; ++s) {
                        dd[(size_t) s] = e.host_fitq[(size_t) s];
                        if (e.fitq_repack) {
                            dd[(size_t) s].repacked = 1u;
                        }
                        const q4::fitq_matrix_desc & md = e.t->fq->slice(s);
                        if (md.in_signs != nullptr) {
                            dd[(size_t) s].in_signs =
                                reinterpret_cast<const uint32_t *>(mbase + aux_off.at(md.in_signs));
                        }
                        if (md.rows_map != nullptr && md.row_block > 0) {
                            dd[(size_t) s].rows_map =
                                reinterpret_cast<const int32_t *>(mbase + aux_off.at(md.rows_map));
                        }
                        if (md.in_perm != nullptr) {
                            dd[(size_t) s].in_perm =
                                reinterpret_cast<const int32_t *>(mbase + aux_off.at(md.in_perm));
                        }
                    }
                    std::memcpy(meta_img.data() + loc.second, dd.data(), dd.size() * sizeof(q4_fitq_slice_desc));
                    e.dfitq = reinterpret_cast<q4_fitq_slice_desc *>(mbase + loc.second);
                }
                st.put(mbase, meta_img.data(), msz);
            }
        }
        // the matrices: the file's bytes, unchanged (2-D T_FITQ spans deduplicated per device for split views)
        std::unordered_map<const uint8_t *, uint8_t *> fitq_span_dev;
        // Every matrix, every resident expert and every expert pointer table of the device is packed into slabs, each
        // item at its own 256-byte-aligned address inside one. One allocation an item is what the plan counted only
        // if the device gave out exactly the bytes asked for: a device allocator rounds every allocation up to its
        // own granule (2 MiB on CUDA), and over hundreds of dense matrices and tables, or tens of thousands of
        // experts just above a granule (a Q8_0 expert matrix of 1.0625 MiB took 2 MiB), the card held hundreds of MiB
        // to gigabytes more than p.dev_bytes. Packed, it holds what the plan counted, whatever the granule.
        // A slab is at most the device's largest allocation (the plan's, the capability record's); a device that
        // names none gets slabs of a sixteenth of its memory, so that one still finds room on a card other programs
        // have fragmented and sixteen granules are the most the rounding can add; with no figure at all, one slab.
        struct slab_item {
            uint8_t ** out_u8 = nullptr;
            void **    out_v  = nullptr;
            uint64_t   need   = 0;
        };
        std::vector<slab_item> items;
        {
            std::unordered_map<const uint8_t *, int> span_seen;
            for (q4w_tensor & e : p.tensors) {
                if (e.kind != q4w_kind::raw || e.dev != d) {
                    continue;
                }
                if (!e.experts) {
                    if (e.is_fitq()) {
                        const q4::fitq_matrix_desc & md = e.t->fq->slice(0);
                        if (span_seen.emplace(md.span_base, 1).second) {
                            items.push_back({&e.dptr, nullptr, round_up(md.span_bytes == 0 ? 1 : md.span_bytes, k_align)});
                        }
                        continue;
                    }
                    items.push_back({&e.dptr, nullptr, round_up(e.bytes == 0 ? 1 : e.bytes, k_align)});
                    continue;
                }
                if (!e.slots) {  // every expert resident, one item
                    items.push_back({&e.dptr, nullptr, round_up(e.bytes == 0 ? 1 : e.bytes, k_align)});
                    continue;
                }
                const q4w_layer & L        = p.host.layers[(size_t) e.layer];
                const size_t      n_expert = L.expert_tier.size();
                e.expert_ptrs.assign(n_expert, nullptr);
                for (size_t x = 0; x < n_expert; ++x) {
                    if (L.expert_tier[x] == q4w_tier::vram) {
                        const uint64_t sb = e.expert_size(x);
                        items.push_back({&e.expert_ptrs[x], nullptr, round_up(sb == 0 ? 1 : sb, k_align)});
                    }
                }
                const uint64_t tab = round_up(8 * (uint64_t) n_expert == 0 ? 1 : 8 * (uint64_t) n_expert, k_align);
                items.push_back({nullptr, &e.dtable, tab});
                if (e.is_fitq()) {
                    items.push_back({nullptr, &e.lane_dtable, tab});
                }
            }
            const q4_dev_info di       = ops.info(d);
            uint64_t          slab_cap = (!p.max_alloc.empty() && (size_t) d < p.max_alloc.size()) ? p.max_alloc[(size_t) d] : 0;
            if (di.max_alloc > 0) {
                slab_cap = slab_cap > 0 ? std::min<uint64_t>(slab_cap, di.max_alloc) : di.max_alloc;
            }
            if (slab_cap == 0) {
                slab_cap = di.mem_total > 0 ? di.mem_total / 16 : UINT64_MAX;
            }
            for (size_t i = 0; i < items.size();) {
                uint64_t slab_bytes = 0;
                size_t   j          = i;
                while (j < items.size()) {
                    if (j > i && (items[j].need > slab_cap || slab_bytes > slab_cap - items[j].need)) {
                        break;
                    }
                    slab_bytes += items[j].need;
                    ++j;
                }
                uint8_t * slab = take(d, slab_bytes);
                uint64_t  off  = 0;
                for (size_t k = i; k < j; ++k) {
                    if (items[k].out_u8 != nullptr) {
                        *items[k].out_u8 = slab + off;
                    }
                    if (items[k].out_v != nullptr) {
                        *items[k].out_v = slab + off;
                    }
                    off += items[k].need;
                }
                i = j;
            }
        }
        auto repack_fitq_slice = [](const q4::fitq_matrix_desc & md, const uint8_t * span_src,
                                    std::vector<uint8_t> & out) {
            out.resize((size_t) md.span_bytes);
            if (md.off_streams > 0) {
                std::memcpy(out.data(), span_src, (size_t) md.off_streams);
            }
            const int32_t  n_slabs = md.raw_n_out / 128;
            const int32_t  K       = md.n_in;
            const int32_t  kt64    = K / 64;
            const int32_t  kt16    = K / 16;
            const int32_t  w_words = md.code < 0 ? 64 : q4::fitq_code_spec(md.code)->W;
            const int32_t  wch      = w_words / 4;
            const uint64_t stream_b = (uint64_t) n_slabs * (uint64_t) kt64 * (uint64_t) wch * 32ull * 16ull;
            const uint64_t send     = md.off_streams + stream_b;
            if (send < md.span_bytes) {
                std::memcpy(out.data() + send, span_src + send, (size_t) (md.span_bytes - send));
            }
            const uint8_t * src = span_src + md.off_streams;
            uint8_t *       dst = out.data() + md.off_streams;
            if (md.code < 0) {
                for (int32_t sb = 0; sb < n_slabs; ++sb) {
                    for (int32_t bj = 0; bj < kt64; ++bj) {
                        uint8_t * wtp = dst + ((uint64_t) sb * (uint64_t) kt64 + (uint64_t) bj) * 16ull * 512ull;
                        for (int32_t c = 0; c < 16; ++c) {
                            uint8_t * cp = wtp + (uint64_t) c * 512ull;
                            for (int32_t lane = 0; lane < 32; ++lane) {
                                const int32_t i = 8 * sb + (lane >> 2);
                                const int32_t j = 4 * bj + (lane & 3);
                                std::memcpy(cp + (uint64_t) lane * 16ull,
                                            src + (uint64_t) (16 * i + c) * (uint64_t) K + (uint64_t) (16 * j), 16);
                            }
                        }
                    }
                }
            } else {
                const uint64_t tile_b = (uint64_t) w_words * 4ull;
                for (int32_t sb = 0; sb < n_slabs; ++sb) {
                    for (int32_t bj = 0; bj < kt64; ++bj) {
                        uint8_t * wtp = dst + ((uint64_t) sb * (uint64_t) kt64 + (uint64_t) bj) * (uint64_t) wch * 512ull;
                        for (int32_t c = 0; c < wch; ++c) {
                            uint8_t * cp = wtp + (uint64_t) c * 512ull;
                            for (int32_t lane = 0; lane < 32; ++lane) {
                                const int32_t i = 8 * sb + (lane >> 2);
                                const int32_t j = 4 * bj + (lane & 3);
                                std::memcpy(cp + (uint64_t) lane * 16ull,
                                            src + ((uint64_t) i * (uint64_t) kt16 + (uint64_t) j) * tile_b +
                                                (uint64_t) c * 16ull,
                                            16);
                            }
                        }
                    }
                }
            }
        };
        std::vector<uint8_t> repack_tmp;
        direct_buf           repack_src;
        for (q4w_tensor & e : p.tensors) {
            if (e.kind != q4w_kind::raw || e.dev != d) {
                continue;
            }
            if (!e.experts) {
                if (e.is_fitq()) {
                    const q4::fitq_matrix_desc & md = e.t->fq->slice(0);
                    auto                         it = fitq_span_dev.find(md.span_base);
                    if (it != fitq_span_dev.end()) {
                        e.dptr = it->second;
                    } else if (e.fitq_repack) {
                        const int      rfd = span_fd(md);
                        const uint8_t * src = md.span_base;
                        if (rfd >= 0) {
                            const uint8_t * p = nullptr;
                            if (read_span_direct(rfd, md.span_off, md.span_bytes, repack_src, p)) {
                                src = p;
                            }
                        }
                        repack_fitq_slice(md, src, repack_tmp);
                        st.put(e.dptr, repack_tmp.data(), repack_tmp.size());
                        fitq_span_dev.emplace(md.span_base, e.dptr);
                    } else if (e.bp4_head) {
                        const uint64_t N          = (uint64_t) md.n_out;
                        const uint64_t K          = (uint64_t) md.n_in;
                        const uint64_t row_half   = K / 2;
                        const uint64_t half_bytes = N * row_half;
                        const uint64_t stream_end = md.off_streams + N * K;
                        const int      hfd        = span_fd(md);
                        direct_buf     bp4_src;
                        const uint8_t * span_root = md.span_base;
                        if (hfd >= 0) {
                            const uint8_t * p = nullptr;
                            if (read_span_direct(hfd, md.span_off, md.span_bytes, bp4_src, p)) {
                                span_root = p;
                            }
                        }
                        if (md.off_streams > 0) {
                            if (hfd >= 0) {
                                st.put_file(e.dptr, hfd, md.span_off, md.span_base, md.off_streams);
                            } else {
                                st.put(e.dptr, span_root, md.off_streams);
                            }
                        }
                        if (stream_end < md.span_bytes) {
                            if (hfd >= 0) {
                                st.put_file(e.dptr + stream_end, hfd, md.span_off + stream_end,
                                            md.span_base + stream_end, md.span_bytes - stream_end);
                            } else {
                                st.put(e.dptr + stream_end, span_root + stream_end, md.span_bytes - stream_end);
                            }
                        }
                        const uint8_t * const src_base  = span_root + md.off_streams;
                        const uint64_t        k8_n      = K / 8;
                        const uint64_t        chunk_r   = 4096;
                        const unsigned        hw        = std::max(1u, std::thread::hardware_concurrency());
                        const int             nt        = (int) std::min<unsigned>(hw, 16u);
                        std::vector<uint8_t>  hi_buf((size_t) (std::min(N, chunk_r) * row_half));
                        std::vector<uint8_t>  lo_buf((size_t) (std::min(N, chunk_r) * row_half));
                        double                max_sq    = 0.0;
                        for (uint64_t r0 = 0; r0 < N; r0 += chunk_r) {
                            const uint64_t      rn = std::min(chunk_r, N - r0);
                            std::vector<double> t_max((size_t) nt, 0.0);
                            auto pack_range = [&](int ti, uint64_t a, uint64_t b) {
                                double local_max = 0.0;
                                for (uint64_t rr = a; rr < b; ++rr) {
                                    const uint8_t * srow = src_base + (r0 + rr) * K;
                                    uint32_t *      hdst = reinterpret_cast<uint32_t *>(hi_buf.data() + rr * row_half);
                                    uint32_t *      ldst = reinterpret_cast<uint32_t *>(lo_buf.data() + rr * row_half);
                                    double          sq   = 0.0;
                                    for (uint64_t g = 0; g < k8_n; ++g) {
                                        const uint8_t * p8 = srow + g * 8;
                                        uint32_t        hw32 = 0, lw32 = 0;
                                        for (int j = 0; j < 4; ++j) {
                                            const uint32_t q0 = p8[j];
                                            const uint32_t q4 = p8[j + 4];
                                            const uint32_t l0 = q0 & 15u;
                                            const uint32_t l4 = q4 & 15u;
                                            hw32 |= (((q0 >> 4) | ((q4 >> 4) << 4)) << (8 * j));
                                            lw32 |= ((l0 | (l4 << 4)) << (8 * j));
                                            const double d0 = (double) l0 - 7.5;
                                            const double d4 = (double) l4 - 7.5;
                                            sq += d0 * d0 + d4 * d4;
                                        }
                                        hdst[g] = hw32;
                                        ldst[g] = lw32;
                                    }
                                    if (sq > local_max) {
                                        local_max = sq;
                                    }
                                }
                                t_max[(size_t) ti] = local_max;
                            };
                            if (nt <= 1 || rn < 256) {
                                pack_range(0, 0, rn);
                            } else {
                                std::vector<std::thread> pool;
                                pool.reserve((size_t) nt);
                                for (int ti = 0; ti < nt; ++ti) {
                                    const uint64_t a = (rn * (uint64_t) ti) / (uint64_t) nt;
                                    const uint64_t b = (rn * (uint64_t) (ti + 1)) / (uint64_t) nt;
                                    pool.emplace_back(pack_range, ti, a, b);
                                }
                                for (auto & th : pool) {
                                    th.join();
                                }
                            }
                            for (double v : t_max) {
                                if (v > max_sq) {
                                    max_sq = v;
                                }
                            }
                            st.put(e.dptr + md.off_streams + r0 * row_half, hi_buf.data(), rn * row_half);
                            st.put(e.dptr + md.off_streams + half_bytes + r0 * row_half, lo_buf.data(), rn * row_half);
                        }
                        p.bp4_head_dptr      = e.dptr;
                        p.bp4_head_n_out     = md.n_out;
                        p.bp4_head_max_lo_n2 = (float) std::sqrt(max_sq) + 0.5f;
                        fitq_span_dev.emplace(md.span_base, e.dptr);
                    } else {
                        const int gfd = span_fd(md);
                        if (gfd >= 0) {
                            st.put_file(e.dptr, gfd, md.span_off, md.span_base, md.span_bytes);
                        } else {
                            st.put(e.dptr, md.span_base, md.span_bytes);
                        }
                        fitq_span_dev.emplace(md.span_base, e.dptr);
                    }
                    continue;
                }
                if (e.dense8) {
                    const int64_t  nrows = e.t->nrows();
                    const int64_t  n_in  = e.t->ne[0];
                    const int64_t  ng    = n_in / 128;
                    const uint64_t rb    = q4_i8g128_row_bytes(n_in);
                    std::vector<uint8_t> qbuf((size_t) ((uint64_t) nrows * rb), 0u);
                    direct_buf     srcbuf;
                    const uint8_t * raw_src = e.t->data;
                    const int       tfd     = tensor_fd(e);
                    const uint64_t  src_n   = (uint64_t) nrows * (uint64_t) n_in * 2ull;
                    if (tfd >= 0) {
                        const uint8_t * p = nullptr;
                        if (read_span_direct(tfd, e.t->file_off, src_n, srcbuf, p)) {
                            raw_src = p;
                        }
                    }
                    const uint16_t * src = reinterpret_cast<const uint16_t *>(raw_src);
                    auto quant_range = [&](int64_t r0, int64_t r1) {
                        for (int64_t r = r0; r < r1; ++r) {
                            const uint16_t * srow = src + r * n_in;
                            uint8_t *        drow = qbuf.data() + (uint64_t) r * rb;
                            int8_t *         qptr = reinterpret_cast<int8_t *>(drow);
                            float *          sptr = reinterpret_cast<float *>(drow + n_in);
                            for (int64_t g = 0; g < ng; ++g) {
                                float vals[128];
                                float mx = 0.0f;
                                for (int i = 0; i < 128; ++i) {
                                    uint32_t u = (uint32_t) srow[g * 128 + i] << 16;
                                    float    v = 0.0f;
                                    std::memcpy(&v, &u, 4);
                                    if (!std::isfinite(v)) {
                                        v = 0.0f;
                                    }
                                    vals[i] = v;
                                    const float av = std::fabs(v);
                                    if (av > mx) {
                                        mx = av;
                                    }
                                }
                                if (mx == 0.0f) {
                                    sptr[g] = 0.0f;
                                    std::memset(qptr + g * 128, 0, 128);
                                } else {
                                    const float scale = mx / 127.0f;
                                    const float inv   = 127.0f / mx;
                                    sptr[g]           = scale;
                                    for (int i = 0; i < 128; ++i) {
                                        float q = std::nearbyintf(vals[i] * inv);
                                        if (q > 127.0f) {
                                            q = 127.0f;
                                        } else if (q < -127.0f) {
                                            q = -127.0f;
                                        }
                                        qptr[g * 128 + i] = (int8_t) (int) q;
                                    }
                                }
                            }
                        }
                    };
                    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
                    const int      nt = (nrows >= 256 && hw > 1u) ? (int) std::min<unsigned>(hw, 16u) : 1;
                    if (nt == 1) {
                        quant_range(0, nrows);
                    } else {
                        std::vector<std::thread> pool;
                        pool.reserve((size_t) nt);
                        for (int ti = 0; ti < nt; ++ti) {
                            const int64_t r0 = (nrows * ti) / nt;
                            const int64_t r1 = (nrows * (ti + 1)) / nt;
                            pool.emplace_back(quant_range, r0, r1);
                        }
                        for (auto & th : pool) {
                            th.join();
                        }
                    }
                    st.put(e.dptr, qbuf.data(), e.bytes);
                    continue;
                }
                if (e.mtp_q4) {
                    const int64_t  nrows = e.t->nrows();
                    const int64_t  n_in  = e.t->ne[0];
                    const uint64_t srb   = (uint64_t) (n_in / 32) * 34ull;
                    const uint64_t drb   = (uint64_t) (n_in / 32) * 18ull;
                    const int64_t  chunk = 4096;
                    const unsigned hw    = std::max(1u, std::thread::hardware_concurrency());
                    const int      nt    = (int) std::min<unsigned>(hw, 16u);
                    std::vector<uint8_t> qbuf((size_t) ((uint64_t) std::min(nrows, chunk) * drb), 0u);
                    direct_buf           srcbuf;
                    const uint8_t *      raw_src = e.t->data;
                    const int            tfd     = tensor_fd(e);
                    if (tfd >= 0) {
                        const uint8_t * p = nullptr;
                        if (read_span_direct(tfd, e.t->file_off, (uint64_t) nrows * srb, srcbuf, p)) {
                            raw_src = p;
                        }
                    }
                    const uint8_t * src = raw_src;
                    for (int64_t r0 = 0; r0 < nrows; r0 += chunk) {
                        const int64_t rn = std::min(chunk, nrows - r0);
                        auto quant_chunk = [&](int64_t a, int64_t b) {
                            std::vector<float> frow((size_t) n_in);
                            for (int64_t rr = a; rr < b; ++rr) {
                                q4::dequantize_row(q4::T_Q8_0, src + (uint64_t) (r0 + rr) * srb, frow.data(), n_in);
                                q4::quantize_row(q4::T_Q4_0, frow.data(), qbuf.data() + (uint64_t) rr * drb, n_in);
                            }
                        };
                        if (nt <= 1 || rn < 256) {
                            quant_chunk(0, rn);
                        } else {
                            std::vector<std::thread> pool;
                            pool.reserve((size_t) nt);
                            for (int ti = 0; ti < nt; ++ti) {
                                const int64_t a = (rn * ti) / nt;
                                const int64_t b = (rn * (ti + 1)) / nt;
                                pool.emplace_back(quant_chunk, a, b);
                            }
                            for (auto & th : pool) {
                                th.join();
                            }
                        }
                        st.put(e.dptr + (uint64_t) r0 * drb, qbuf.data(), (uint64_t) rn * drb);
                    }
                    continue;
                }
                const int tfd = tensor_fd(e);
                if (tfd >= 0 && e.t->nbytes == e.bytes) {
                    st.put_file(e.dptr, tfd, e.t->file_off, e.t->data, e.bytes);
                } else {
                    st.put(e.dptr, e.t->data, e.bytes);
                }
                continue;
            }
            const q4w_layer & L        = p.host.layers[(size_t) e.layer];
            const size_t      n_expert = L.expert_tier.size();
            if (!e.slots) {  // every expert resident, one item
                st.put(e.dptr, e.t->data, e.bytes);
                continue;
            }
            if (e.is_fitq() && e.fitq_repack) {
                // Parallel host repack of all VRAM experts of this layer in chunks, then stream to GPU.
                if (!repack_pool) {
                    repack_pool = std::make_unique<q4::thread_pool>(std::min(q4::physical_core_count(), 16),
                                                                   q4::numa::mode::off);
                }
                std::vector<size_t> vram_ids;
                vram_ids.reserve(n_expert);
                for (size_t x = 0; x < n_expert; ++x) {
                    if (L.expert_tier[x] == q4w_tier::vram) {
                        vram_ids.push_back(x);
                    }
                }
                const size_t batch = std::min<size_t>(vram_ids.size(), 64u);
                std::vector<std::vector<uint8_t>> rbufs(batch);
                for (size_t i0 = 0; i0 < vram_ids.size(); i0 += batch) {
                    const size_t bn = std::min(batch, vram_ids.size() - i0);
                    repack_pool->parallel_for((int64_t) bn, [&](int64_t a, int64_t b) {
                        direct_buf srcbuf;
                        for (size_t k = (size_t) a; k < (size_t) b; ++k) {
                            const q4::fitq_matrix_desc & md =
                                e.t->fq->slice((int64_t) vram_ids[i0 + k]);
                            const uint8_t * src = md.span_base;
                            const int       fd  = span_fd(md);
                            if (fd >= 0) {
                                const uint8_t * p = nullptr;
                                if (read_span_direct(fd, md.span_off, md.span_bytes, srcbuf, p)) {
                                    src = p;
                                }
                            }
                            repack_fitq_slice(md, src, rbufs[k]);
                        }
                    });
                    for (size_t k = 0; k < bn; ++k) {
                        const size_t x = vram_ids[i0 + k];
                        st.put(e.expert_ptrs[x], rbufs[k].data(), rbufs[k].size());
                    }
                }
            } else {
                for (size_t x = 0; x < n_expert; ++x) {
                    if (L.expert_tier[x] == q4w_tier::vram) {
                        if (e.is_fitq()) {
                            const q4::fitq_matrix_desc & md = e.t->fq->slice((int64_t) x);
                            const int                     fd = span_fd(md);
                            if (fd >= 0) {
                                st.put_file(e.expert_ptrs[x], fd, md.span_off, md.span_base, md.span_bytes);
                            } else {
                                st.put(e.expert_ptrs[x], md.span_base, md.span_bytes);
                            }
                        } else {
                            st.put(e.expert_ptrs[x], e.expert_host_src(x), e.expert_size(x));
                        }
                    }
                }
            }
            std::vector<uint64_t> table(n_expert, 0);
            for (size_t x = 0; x < n_expert; ++x) {
                table[x] = (uint64_t) (uintptr_t) e.expert_ptrs[x];
            }
            st.put(e.dtable, table.data(), 8 * (uint64_t) n_expert);
            if (e.is_fitq()) {  // the same entries until the tiers are built (q4_expert_tiers writes both)
                st.put(e.lane_dtable, table.data(), 8 * (uint64_t) n_expert);
            }
        }
        st.finish();
#if defined(__linux__)
        // Drop clean file-backed mmap pages of tensors already uploaded to VRAM (Pascal default / MAYA_Q4_GPU_DROP_MMAP=1)
        // so constrained-RAM hosts do not hold a duplicate 5-6 GiB copy in page cache.
        if (p.drop_mmap) {
            auto drop_vram_src = [](const uint8_t * src, uint64_t n) {
                if (src == nullptr || n < 8192) {
                    return;
                }
                const uintptr_t p0 = ((uintptr_t) src + 4095u) & ~(uintptr_t) 4095u;
                const uintptr_t p1 = ((uintptr_t) src + (uintptr_t) n) & ~(uintptr_t) 4095u;
                if (p1 > p0) {
                    (void) ::madvise(reinterpret_cast<void *>(p0), (size_t) (p1 - p0), MADV_DONTNEED);
#    ifdef MADV_PAGEOUT
                    (void) ::madvise(reinterpret_cast<void *>(p0), (size_t) (p1 - p0), MADV_PAGEOUT);
#    endif
                }
            };
            for (const q4w_tensor & e : p.tensors) {
                if (e.dev < 0 || e.t == nullptr) {
                    continue;
                }
                if (!e.experts) {
                    drop_vram_src(e.t->data, e.t->nbytes);
                } else if (!e.slots) {
                    drop_vram_src(e.t->data, e.bytes);
                } else if (e.layer >= 0 && (size_t) e.layer < p.host.layers.size()) {
                    const q4w_layer & L = p.host.layers[(size_t) e.layer];
                    for (size_t x = 0; x < L.expert_tier.size(); ++x) {
                        if (L.expert_tier[x] == q4w_tier::vram) {
                            drop_vram_src(e.expert_host_src(x), e.expert_size(x));
                        }
                    }
                }
            }
        }
#endif
    }

    // the device views
    std::unordered_map<const uint8_t *, const q4w_tensor *>            raw;
    std::unordered_map<const q4_fitq_slice_desc *, const q4w_tensor *> raw_fitq;
    for (const q4w_tensor & e : p.tensors) {
        if (e.kind != q4w_kind::vec) {
            if (e.host_fitq != nullptr) {
                raw_fitq.emplace(e.host_fitq, &e);
            } else {
                raw.emplace(e.t->data, &e);
            }
        }
    }
    auto mat = [&](const q4_wdesc & h) {
        q4_wdesc v = h;
        if (h.data == nullptr && h.fitq == nullptr) {
            return v;
        }
        const q4w_tensor * e = h.fitq != nullptr ? raw_fitq.at(h.fitq) : raw.at(h.data);
        v.data               = nullptr;
        v.experts            = nullptr;
        v.fitq               = e->dfitq;
        if (e->dptr != nullptr) {
            v.data = e->dptr;
            if (e->dense8) {
                v.type      = q4::T_I8G128;
                v.row_bytes = q4_i8g128_row_bytes(v.n_in);
            } else if (e->mtp_q4) {
                v.type      = q4::T_Q4_0;
                v.row_bytes = (uint64_t) (v.n_in / 32) * 18ull;
            }
        } else if (e->dtable != nullptr) {
            v.experts = static_cast<const uint8_t * const *>(e->dtable);
        }
        if (e->fitq_repack) {
            v.fitq_repacked = 1u;
        }
        return v;
    };
    auto vec = [&](const q4w_vec & h) {
        q4w_vec v = h;
        if (h.data != nullptr) {
            v.data = vec_dev.at(h.data);
        }
        return v;
    };
    p.dev = q4w_views{};
    for (const q4w_layer & h : p.host.layers) {
        q4w_layer L = h;
        for (q4_wdesc q4w_layer::*f :
             {&q4w_layer::hc_attn_up, &q4w_layer::hc_attn_di, &q4w_layer::hc_attn_down, &q4w_layer::hc_attn_inj,
              &q4w_layer::hc_ffn_up, &q4w_layer::hc_ffn_di, &q4w_layer::hc_ffn_down, &q4w_layer::hc_ffn_inj,
              &q4w_layer::wq, &q4w_layer::wk, &q4w_layer::wv, &q4w_layer::wo, &q4w_layer::idx_q, &q4w_layer::idx_k,
              &q4w_layer::qkvz, &q4w_layer::qkv, &q4w_layer::z, &q4w_layer::ba, &q4w_layer::beta, &q4w_layer::alpha,
              &q4w_layer::ssm_out, &q4w_layer::ple_key, &q4w_layer::ple_value, &q4w_layer::gate_inp,
              &q4w_layer::gate_up_exps, &q4w_layer::gate_exps, &q4w_layer::up_exps, &q4w_layer::down_exps,
              &q4w_layer::shexp_gate_inp, &q4w_layer::gate_sh, &q4w_layer::up_sh, &q4w_layer::down_sh,
              &q4w_layer::eh_proj, &q4w_layer::eh_proj_embd, &q4w_layer::eh_proj_hidden, &q4w_layer::head_down,
              &q4w_layer::head_up}) {
            L.*f = mat(h.*f);
        }
        for (q4w_vec q4w_layer::*f :
             {&q4w_layer::hc_attn_norm, &q4w_layer::hc_ffn_norm, &q4w_layer::q_norm, &q4w_layer::k_norm,
              &q4w_layer::idx_q_norm, &q4w_layer::idx_k_norm, &q4w_layer::conv1d, &q4w_layer::dt, &q4w_layer::a,
              &q4w_layer::ssm_norm, &q4w_layer::ple_norm_key, &q4w_layer::ple_norm_query, &q4w_layer::ple_norm_conv,
              &q4w_layer::ple_conv1d, &q4w_layer::enorm, &q4w_layer::hnorm, &q4w_layer::head_norm}) {
            L.*f = vec(h.*f);
        }
        p.dev.layers.push_back(L);
    }
    p.dev.tok_embd   = mat(p.host.tok_embd);
    p.dev.output     = mat(p.host.output);
    p.dev.mtp_output = mat(p.host.mtp_output);
    p.dev.head_down  = mat(p.host.head_down);
    p.dev.head_up    = mat(p.host.head_up);
    p.dev.head_norm  = vec(p.host.head_norm);
    p.uploaded      = true;
}

void q4w_release(q4_dev_ops & ops, q4w_plan & p) {
    for (auto it = p.allocs.rbegin(); it != p.allocs.rend(); ++it) {
        ops.release(it->first, it->second, q4_mem::device);
    }
    p.allocs.clear();
    for (q4w_tensor & e : p.tensors) {
        e.dptr   = nullptr;
        e.dtable = nullptr;
        e.lane_dtable = nullptr;
        e.dfitq  = nullptr;
        e.expert_ptrs.clear();
    }
    p.dev               = q4w_views{};
    p.bp4_head_dptr     = nullptr;
    p.bp4_head_n_out    = 0;
    p.bp4_head_max_lo_n2 = 0.0f;
    p.uploaded          = false;
}
