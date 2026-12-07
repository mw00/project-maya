// Project Maya - qwen4moe
//
// q4_dev_weights.cpp - the weight plan and upload of the GPU backend (q4_dev_weights.h; docs/qwen4moe/GPU_DESIGN.md
// 3.3, 6.1, 6.2). The views follow the reference's layer setup (q4_ref.cpp, ref_engine::impl's constructor).

#include "q4_dev_weights.h"

#include "q4_dev.h"
#include "q4_exl3.h"
#include "q4_fitq.h"
#include "q4_quant.h"

#include <algorithm>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_map>
#include <unordered_set>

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
    if (q4::is_fitq_type(type)) {
        return true;  // gpu/q4k_fitq.h
    }
    if (q4::is_exl3_type(type)) {
        return true;  // gpu/q4k_exl3.h
    }
    switch (type) {
#define Q4_CASE(T) case q4::T_##T:
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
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
    std::unordered_map<const uint16_t *, bool>      sides;  // EXL3 suh / svh already planned

    // the reference's check (view2d, load_vec): the host can decode the type
    static void check_host(const gguf_tensor * t) {
        if (q4::is_exl3_type(t->type) || q4::is_exl3_ring_type(t->type)) {
            return;  // q4_exl3.h decodes them on the host
        }
        if (q4::is_fitq_type(t->type) || q4::is_fitq_table_type(t->type)) {
            return;  // q4_fitq.h decodes them on the host
        }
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
        check_host(t);
        if (t->ne[0] > INT32_MAX || t->ne[1] > INT32_MAX || t->ne[3] != 1 || (!experts && t->ne[2] != 1)) {
            throw error("tensor " + t->name + ": shape " + t->shape_str() + " is not a matrix the kernels take");
        }
        if (q4::is_fitq_type(t->type)) {  // a FITQ matrix: its records in place, its descriptor (gpu/q4k_fitq.h)
            if (t->fq == nullptr || t->fq->mats.empty() || (!experts && t->fq->mats.size() != 1)) {
                throw error("tensor " + t->name + ": a FITQ matrix without its records");
            }
            w.type      = t->type;
            w.n_in      = (int32_t) t->ne[0];
            w.n_out     = (int32_t) t->ne[1];
            w.row_bytes = 0;
            w.data      = t->data;
            q4w_tensor & e = add(t, q4w_kind::raw, layer);
            e.bytes        = t->nbytes;
            e.fq           = t->fq;
            if (e.fq_host == nullptr) {
                e.fq_host = fitq_desc(*t->fq);
            }
            w.fq = e.fq_host;
            if (experts) {
                e.experts = true;
                for (const q4::fitq_mat & r : t->fq->mats) {
                    e.expert_bytes = std::max<uint64_t>(e.expert_bytes, r.span_bytes);
                }
            }
            return w;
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
        if (q4::is_exl3_type(t->type)) {  // its sign-scale vectors: small device tensors of their own, always resident
            if (t->x3 == nullptr || t->x3->suh == nullptr || t->x3->svh == nullptr) {
                throw error("tensor " + t->name + ": an EXL3 matrix without its suh / svh");
            }
            w.cb  = t->x3->cb;
            w.suh = side(t, t->x3->suh, t->ne[0], layer);
            w.svh = side(t, t->x3->svh, t->ne[1], layer);
        }
        return w;
    }

    // an EXL3 vector of n FP16 values a slice (expert), for every slice of t, as a raw F16 tensor of the plan
    const uint16_t * side(const gguf_tensor * t, const uint16_t * data, int64_t n, int layer) {
        if (!sides.emplace(data, true).second) {
            return data;
        }
        q4::gguf_tensor s;
        s.name   = t->name + (data == t->x3->suh ? ".suh" : ".svh");
        s.n_dims = 2;
        s.ne[0]  = n;
        s.ne[1]  = t->ne[2];
        s.type   = q4::T_F16;
        s.data   = reinterpret_cast<const uint8_t *>(data);
        s.nbytes = (uint64_t) n * (uint64_t) t->ne[2] * 2;
        p.side_tensors.push_back(s);
        q4w_tensor & e = add(&p.side_tensors.back(), q4w_kind::raw, layer);
        e.bytes        = s.nbytes;
        e.x3_side      = true;
        return data;
    }

    // the kernels' descriptor of a FITQ tensor over host memory: its slices, sign vectors (one shared, or one a
    // slice), row map and input permutation
    const q4_fitq_desc * fitq_desc(const q4::fitq_side & fs) {
        std::vector<q4_fitq_slice> sl;
        for (const q4::fitq_mat & r : fs.mats) {
            q4_fitq_slice s;
            s.code          = r.code;
            s.unit          = r.unit;
            s.N             = (int32_t) r.N;
            s.K             = (int32_t) r.K;
            s.rot_in        = r.rot_in;
            s.rot_out       = r.rot_out;
            s.off_s_row     = (uint32_t) (reinterpret_cast<const uint8_t *>(r.s_row) - r.span);
            s.off_out_signs = r.out_signs ? (uint32_t) (reinterpret_cast<const uint8_t *>(r.out_signs) - r.span) : 0;
            s.off_payload   = (uint32_t) ((r.code >= 0 ? reinterpret_cast<const uint8_t *>(r.streams) : r.u8) - r.span);
            s.span_bytes    = r.span_bytes;
            sl.push_back(s);
        }
        p.fq_slices.push_back(std::move(sl));
        q4_fitq_desc d;
        d.slices   = p.fq_slices.back().data();
        d.n_slices = (int32_t) p.fq_slices.back().size();
        if (d.n_slices > 0) {
            int32_t uc = d.slices[0].code;
            uint8_t cm = 0u;
            for (int32_t i = 0; i < d.n_slices; ++i) {
                const int32_t c = d.slices[i].code;
                if (c != uc) {
                    uc = -2;
                }
                if (c >= -1 && c <= 6) {
                    cm |= (uint8_t) (1u << (c + 1));
                }
            }
            d.uniform_code = uc;
            d.code_mask    = cm;
        }
        if (fs.mats[0].in_signs != nullptr) {
            bool shared = true;
            for (const q4::fitq_mat & r : fs.mats) {
                shared = shared && r.in_signs == fs.mats[0].in_signs;
            }
            const size_t          words = (size_t) ((fs.mats[0].K + 31) / 32);
            std::vector<uint32_t> v;
            for (size_t s = 0; s < (shared ? 1 : fs.mats.size()); ++s) {
                v.insert(v.end(), fs.mats[s].in_signs, fs.mats[s].in_signs + words);
            }
            p.fq_signs.push_back(std::move(v));
            d.in_signs = p.fq_signs.back().data();
            d.n_signs  = shared ? 1 : (int32_t) fs.mats.size();
        }
        if (!fs.rows_map.empty()) {
            p.fq_ints.push_back(fs.rows_map);
            d.rows_map = p.fq_ints.back().data();
        }
        if (!fs.in_perm.empty()) {
            p.fq_ints.push_back(fs.in_perm);
            d.in_perm = p.fq_ints.back().data();
        }
        p.fq_descs.push_back(d);
        return &p.fq_descs.back();
    }

    // a matrix that stays on the host (the PLE table): its view, not uploaded
    q4_wdesc host_mat(const gguf_tensor * t) {
        q4_wdesc w;
        if (t == nullptr) {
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

q4w_gdn_heads q4w_gdn_split(const q4::hparams & hp, int d, int n) {
    q4w_gdn_heads r;
    const int32_t Hk = (int32_t) hp.ssm_n_group, Hv = (int32_t) hp.ssm_dt_rank, S = (int32_t) hp.ssm_d_state;
    const int32_t k0 = d * Hk / n, k1 = (d + 1) * Hk / n;
    for (int32_t h = 0; h < Hv; ++h) {
        if (h % Hk >= k0 && h % Hk < k1) {
            r.vheads.push_back(h);
        }
    }
    for (int32_t kh = k0; kh < k1; ++kh) {  // q
        for (int32_t i = 0; i < S; ++i) {
            r.channels.push_back(kh * S + i);
        }
    }
    for (int32_t kh = k0; kh < k1; ++kh) {  // k
        for (int32_t i = 0; i < S; ++i) {
            r.channels.push_back(Hk * S + kh * S + i);
        }
    }
    for (int32_t h : r.vheads) {  // v
        for (int32_t i = 0; i < S; ++i) {
            r.channels.push_back(2 * Hk * S + h * S + i);
        }
    }
    return r;
}

bool q4w_heads_split(const q4::hparams & hp, int n) {
    if (n < 2) {
        return false;
    }
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (hp.is_recr[il]) {
            if (hp.ssm_n_group % (uint32_t) n != 0 || hp.ssm_dt_rank % hp.ssm_n_group != 0) {
                return false;
            }
        } else if (hp.n_head[il] % (uint32_t) n != 0 || hp.n_head_kv[il] % (uint32_t) n != 0) {
            return false;
        }
    }
    return true;
}

bool q4w_heads_ok(const q4::model & m, int n, std::string * why) {
    const q4::hparams & hp = m.hp();
    auto no = [&](const std::string & w) {
        if (why != nullptr) {
            *why = w;
        }
        return false;
    };
    if (!q4w_heads_split(hp, n)) {
        return no("the heads do not divide over " + std::to_string(n) + " GPUs");
    }
    // a matrix cut into groups of `rows` rows (a head's, or a run of them) on each device
    auto cut = [&](const q4::gguf_tensor * t, int64_t rows) {
        if (t == nullptr) {
            return true;
        }
        if (q4::is_exl3_ring_type(t->type) ||
            (q4::is_exl3_type(t->type) && (rows % 128 != 0 || t->ne[1] % 128 != 0))) {
            return no("tensor " + t->name + " is EXL3 and a GPU's rows of it are not whole blocks of 128");
        }
        if (t->fq != nullptr && (t->fq->out_block != 128 || rows % 128 != 0)) {
            return no("tensor " + t->name + " is FITQ and a GPU's rows of it are not whole blocks of 128");
        }
        return true;
    };
    const int64_t hd = hp.head_dim, S = hp.ssm_d_state;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        const q4::layer_tensors & L = m.w().layers[il];
        if (!hp.is_recr[il]) {
            if (L.wqkv != nullptr || L.bq != nullptr || L.bk != nullptr || L.bv != nullptr || L.bqkv != nullptr) {
                return no("layer " + std::to_string(il) + " has a merged q/k/v or biases");
            }
            const int64_t nhl = hp.n_head[il] / (uint32_t) n, nkl = hp.n_head_kv[il] / (uint32_t) n;
            if (L.wq == nullptr || !cut(L.wq, nhl * 2 * hd) || !cut(L.wk, nkl * hd) || !cut(L.wv, nkl * hd)) {
                return false;
            }
            continue;
        }
        if (!cut(L.wqkv_gate, S) || !cut(L.wqkv_lin, S) || !cut(L.wgate_lin, S) || !cut(L.ssm_beta_alpha, 1) ||
            !cut(L.ssm_beta, 1) || !cut(L.ssm_alpha, 1) || L.ssm_conv1d == nullptr) {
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
    p.n_layer_dev = opt.budget.empty() ? 1 : (int) opt.budget.size();
    p.n_dev       = p.n_layer_dev + (int) opt.ep_budget.size();
    p.n_layer     = hp.n_layer;
    if (!opt.split.empty() && (int) opt.split.size() != p.n_layer_dev) {
        throw error("q4w_make_plan: " + std::to_string(opt.split.size()) + " split proportions for " +
                    std::to_string(p.n_layer_dev) + " devices");
    }
    if (!opt.max_alloc.empty() && (int) opt.max_alloc.size() != p.n_dev) {
        throw error("q4w_make_plan: max_alloc has " + std::to_string(opt.max_alloc.size()) + " entries for " +
                    std::to_string(p.n_dev) + " devices");
    }
    if (opt.mtp && !m.has_mtp()) {
        throw error("q4w_make_plan: MTP was requested, but " + m.mtp_note());
    }
    p.n_planned = opt.mtp ? hp.n_layer_all : hp.n_layer;

    builder b{m, p, {}, {}};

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
        L.expert_dev.assign((size_t) L.n_expert, -1);
        L.shexp_gate_inp = b.mat(t.ffn_gate_inp_shexp, l);
        L.gate_sh        = b.mat(t.ffn_gate_shexp, l);
        L.up_sh          = b.mat(t.ffn_up_shexp, l);
        L.down_sh        = b.mat(t.ffn_down_shexp, l);

        if (L.mtp) {
            L.eh_proj   = b.mat(t.nextn_eh_proj, l);
            L.eh_proj_e = b.mat(t.nextn_eh_proj_embd, l);
            L.eh_proj_h = b.mat(t.nextn_eh_proj_hidden, l);
            L.enorm     = b.vec(t.nextn_enorm, l);
            L.hnorm     = b.vec(t.nextn_hnorm, l);
            L.head_norm = b.vec(t.nextn_hc_head_norm, l);
            L.head_down = b.mat(t.nextn_hc_head_down, l);
            L.head_up   = b.mat(t.nextn_hc_head_up, l);
        }
    }

    // ---- the globals (q4_ref.cpp:454-463)
    p.host.tok_embd  = b.mat(w.tok_embd, -1);
    p.host.output    = b.mat(w.output, -1);
    if (opt.mtp && w.mtp_output != nullptr) {
        p.host.mtp_output = (w.mtp_output == w.output) ? p.host.output : b.mat(w.mtp_output, (int) hp.n_layer);
    }
    p.host.head_norm = b.vec(w.hc_head_norm, -1);
    p.host.head_down = b.mat(w.hc_head_down, -1);
    p.host.head_up   = b.mat(w.hc_head_up, -1);
    if (hp.has_ple()) {
        p.ple_tab       = b.host_mat(w.ple_tok_embd);
        p.has_ple_scale = w.ple_tok_embd_scale != nullptr;
        p.ple_scale     = w.ple_scale;
    }

    // ---- the types the device decoders read (EXL3: the CUDA and HIP kernels, gpu/q4k_exl3.h; not SYCL's yet)
    for (const q4w_tensor & e : p.tensors) {
        if (e.kind == q4w_kind::raw && q4::is_exl3_type(e.t->type) && opt.backend == "sycl") {
            throw error("tensor " + e.t->name + ": EXL3 models run on the CUDA, HIP and CPU backends, not yet on the " +
                        opt.backend + " backend (Intel GPUs)");
        }
        if (e.kind == q4w_kind::raw && !device_type(e.t->type)) {
            if (e.t == w.tok_embd && !w.output_tied && opt.embd != 1) {
                continue;  // the token embedding can stay on the host, where q4::dequantize_row reads it
            }
            throw error("tensor " + e.t->name + ": type " + q4::type_name(e.t->type) + " is not supported by the " +
                        opt.backend + " backend");
        }
    }

    // ---- tensor parallel by heads: the trunk's attention and gated DeltaNet projections, each device its heads'
    // rows (q4w_upload makes the parts; the step, the device's own heads: q4_dev_forward.cpp)
    if (opt.tp > 1 && opt.tp_heads && opt.tp <= p.n_dev && p.n_layer_dev == 1 && q4w_heads_ok(m, opt.tp)) {
        p.head_tp = opt.tp;
        std::unordered_map<const uint8_t *, q4w_tensor *> by_data;
        for (q4w_tensor & e : p.tensors) {
            if (e.kind == q4w_kind::raw && !e.experts) {
                by_data[e.t->data] = &e;
            }
        }
        for (uint32_t il = 0; il < p.n_layer; ++il) {
            const q4w_layer & L = p.host.layers[il];
            for (q4_wdesc q4w_layer::*f : {&q4w_layer::wq, &q4w_layer::wk, &q4w_layer::wv, &q4w_layer::qkvz,
                                           &q4w_layer::qkv, &q4w_layer::z, &q4w_layer::ba, &q4w_layer::beta,
                                           &q4w_layer::alpha}) {
                const auto it = (L.*f).data != nullptr ? by_data.find((L.*f).data) : by_data.end();
                if (it != by_data.end()) {
                    it->second->head_split = true;
                }
            }
        }
    }

    // ---- tensor parallel: the large dense matrices' rows over devices 0 .. tp - 1, whole blocks of 128 rows
    if (opt.tp > 1 && opt.tp_rows > 0) {
        if (opt.tp > p.n_dev || p.n_layer_dev != 1) {
            throw error("q4w_make_plan: tensor parallel over " + std::to_string(opt.tp) + " devices needs that many, the "
                        "layers on the first");
        }
        std::unordered_map<const uint8_t *, q4w_tensor *> by_data;
        for (q4w_tensor & e : p.tensors) {
            if (e.kind == q4w_kind::raw && !e.experts && e.t != w.tok_embd) {
                by_data[e.t->data] = &e;
            }
        }
        auto mark = [&](const q4_wdesc & v) {
            const auto it = v.data != nullptr ? by_data.find(v.data) : by_data.end();
            if (it == by_data.end() || !it->second->tp_parts.empty() || v.n_out % 128 != 0 || v.n_out < 128 * opt.tp ||
                q4::is_exl3_type(v.type) || it->second->head_split) {  // (an EXL3 matrix's sign-scale vectors live
                                                                        //  with its whole tensor; heads: their own)
                return;
            }
            const int32_t nb = v.n_out / 128;
            for (int q = 0; q < opt.tp; ++q) {
                q4_tp_part pt;
                pt.dev  = q;
                pt.row0 = nb * q / opt.tp * 128;
                pt.rows = (nb * (q + 1) / opt.tp - nb * q / opt.tp) * 128;
                it->second->tp_parts.push_back(pt);
            }
        };
        for (const q4w_layer & L : p.host.layers) {
            if (opt.tp_rows < 2) {  // (the output head only)
                break;
            }
            for (q4_wdesc q4w_layer::*f : {&q4w_layer::wq, &q4w_layer::wo, &q4w_layer::qkvz, &q4w_layer::qkv,
                                           &q4w_layer::z, &q4w_layer::ssm_out, &q4w_layer::gate_sh, &q4w_layer::up_sh,
                                           &q4w_layer::down_sh}) {
                mark(L.*f);
            }
        }
        mark(p.host.output);
        if (p.host.mtp_output.data != nullptr && p.host.mtp_output.data != p.host.output.data) {
            mark(p.host.mtp_output);
        }
    }
    // a split tensor's bytes on part q's device (its share of the rows, and room for the packing)
    auto part_bytes = [](const q4w_tensor & e, uint64_t n, size_t q) {
        return n / (uint64_t) e.t->ne[1] * (uint64_t) e.tp_parts[q].rows + (64u << 10);
    };
    std::vector<uint64_t> tp_need((size_t) p.n_dev, 0);

    // ---- fast-mode BF16 -> T_I8G128 quantization for large non-expert dense matrices (never when repeatable)
    if (opt.fast_i8_dense &&
        ((p.n_dev == 1 && opt.tp == 1) || (p.n_dev == 2 && opt.tp == 2 && p.head_tp == 2 && opt.tp_rows < 2))) {
        for (q4w_tensor & e : p.tensors) {
            if (e.kind != q4w_kind::raw || e.experts || e.t == w.tok_embd || e.t == w.output ||
                e.t == w.mtp_output || !e.tp_parts.empty() || e.head_split || e.ep_sh != 0 || e.ep_sym) {
                continue;
            }
            if (e.t->type == q4::T_BF16 && e.t->n_dims == 2 && (e.t->ne[0] % 128) == 0 && e.t->ne[1] >= 1) {
                e.i8_dense = true;
                e.bytes    = (uint64_t) e.t->ne[1] * q4::i8g128_row_bytes(e.t->ne[0]);
            } else if (e.t->type == q4::T_F32 && e.t->n_dims == 2 && (e.t->ne[0] % 128) == 0 && e.t->ne[1] >= 16) {
                e.bf16_dense = true;
                e.bytes      = (uint64_t) e.t->ne[1] * (uint64_t) e.t->ne[0] * 2u;
            }
        }
    }

    // ---- placement: layer ranges (6.1), then the routed experts' tiers (6.2)
    const int n_dev  = p.n_dev;
    const int n_ldev = p.n_layer_dev;  // the layers' devices (the rest hold routed experts only)
    const bool ep    = n_dev > n_ldev;
    p.head_dev       = n_ldev - 1;
    p.layer_dev.assign(p.n_planned, 0);
    // per layer: the bytes of everything but the routed experts; the bytes of all its routed experts; per expert:
    // its exact bytes and device-slot bytes (each expert tensor's actual record rounded up to allocation alignment)
    const uint64_t        n_all_ex = (uint64_t) p.n_planned * hp.n_expert;
    std::vector<uint64_t> fixed(p.n_planned, 0), routed(p.n_planned, 0), ex_exact((size_t) n_all_ex, 0),
        ex_slot((size_t) n_all_ex, 0);
    uint64_t head_bytes = 0;
    for (const q4w_tensor & e : p.tensors) {
        if (e.kind == q4w_kind::host || e.t == w.tok_embd) {
            continue;
        }
        uint64_t n = alloc_bytes(e);
        for (size_t q = 1; q < e.tp_parts.size(); ++q) {  // tensor parallel: the other parts on their devices
            tp_need[(size_t) e.tp_parts[q].dev] += part_bytes(e, n, q);
        }
        if (!e.tp_parts.empty()) {
            n = part_bytes(e, n, 0);
        }
        if (e.head_split) {  // tensor parallel by heads: a share of the rows on each device
            n = n / (uint64_t) p.head_tp + (64u << 10);
            for (int q = 1; q < p.head_tp; ++q) {
                tp_need[(size_t) q] += n;
            }
        }
        if (e.layer < 0) {
            head_bytes += n;
        } else if (e.experts) {
            if (e.t->ne[2] != (int64_t) hp.n_expert) {
                throw error("tensor " + e.t->name + ": " + std::to_string(e.t->ne[2]) + " experts, the model has " +
                            std::to_string(hp.n_expert));
            }
            routed[(size_t) e.layer] += e.t->nbytes;
            const size_t base_x = (size_t) e.layer * hp.n_expert;
            for (uint32_t x = 0; x < hp.n_expert; ++x) {
                const uint64_t xb = e.expert_size(x);
                ex_exact[base_x + x] += xb;
                ex_slot[base_x + x] += round_up(xb, k_align);
            }
            fixed[(size_t) e.layer] += round_up(8 * (uint64_t) e.t->ne[2], k_align) + k_align;  // table, alignment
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
    if (n_ldev > 1 && !opt.layer_cuts.empty()) {
        if ((int) opt.layer_cuts.size() + 1 != n_ldev) {
            throw error("q4w_make_plan: layer_cuts has " + std::to_string(opt.layer_cuts.size()) +
                        " entries, expected " + std::to_string(n_ldev - 1) + " for " + std::to_string(n_ldev) +
                        " devices");
        }
        int prev = 0;
        for (int c : opt.layer_cuts) {
            if (c <= prev || c >= (int) p.n_layer) {
                throw error("q4w_make_plan: --layer-split cutpoints must be strictly increasing in 1 .. " +
                            std::to_string(p.n_layer - 1));
            }
            prev = c;
        }
        int d = 0;
        for (uint32_t il = 0; il < p.n_layer; ++il) {
            while (d < (int) opt.layer_cuts.size() && (int) il >= opt.layer_cuts[(size_t) d]) {
                ++d;
            }
            p.layer_dev[il] = d;
        }
    } else if (n_ldev > 1) {
        std::vector<double> share((size_t) n_ldev, 0.0);
        for (int d = 0; d < n_ldev; ++d) {
            if (!opt.split.empty()) {
                share[(size_t) d] = opt.split[(size_t) d] > 0.0f ? (double) opt.split[(size_t) d] : 0.0;
            } else {
                uint64_t shared = d == p.head_dev ? head_bytes : 0;
                if (d == 0) {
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
            while (d < n_ldev - 1 && mid > end) {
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
    for (const q4w_tensor & e : p.tensors) {  // expert parallel: the EXL3 sign-scale vectors' copies (q4w_upload)
        for (int d = n_ldev; d < n_dev && e.x3_side; ++d) {
            tp_need[(size_t) d] += round_up(e.bytes, k_align);
        }
    }
    for (int d = n_ldev; d < n_dev; ++d) {  // expert parallel: routed experts only (and tensor parallel's parts)
        if (tp_need[(size_t) d] > opt.ep_budget[(size_t) (d - n_ldev)]) {
            throw error("q4w_make_plan: device " + std::to_string(d) + " has " +
                        gb(opt.ep_budget[(size_t) (d - n_ldev)]) + " for weights; its tensor-parallel rows need " +
                        gb(tp_need[(size_t) d]));
        }
        room[(size_t) d] = opt.ep_budget[(size_t) (d - n_ldev)] - tp_need[(size_t) d];
    }
    for (int d = 0; d < n_ldev; ++d) {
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
    // When MTP is active, prioritize MTP layer experts first so speculative draft steps never stall on PCIe RAM reads.
    std::vector<uint32_t> order;
    {
        const uint64_t       n_all = (uint64_t) p.n_planned * hp.n_expert;
        std::vector<uint8_t> seen((size_t) n_all, 0);
        if (opt.mtp && p.n_planned > hp.n_layer) {
            for (uint32_t x : opt.hot) {
                if (x < n_all && x / hp.n_expert >= hp.n_layer && !seen[x]) {
                    seen[x] = 1;
                    order.push_back(x);
                }
            }
            for (uint32_t il = hp.n_layer; il < p.n_planned; ++il) {
                for (uint32_t e = 0; e < hp.n_expert; ++e) {
                    const uint32_t x = il * hp.n_expert + e;
                    if (!seen[x]) {
                        seen[x] = 1;
                        order.push_back(x);
                    }
                }
            }
        }
        for (uint32_t x : opt.hot) {
            if (x < n_all && !seen[x]) {
                seen[x] = 1;
                order.push_back(x);
            }
        }
        bool mixed_bit = false;
        for (uint32_t il = 0; il < p.n_planned && !mixed_bit && hp.n_expert > 1; ++il) {
            const uint64_t sz0 = ex_slot[(size_t) il * hp.n_expert];
            for (uint32_t e = 1; e < hp.n_expert; ++e) {
                if (ex_slot[(size_t) il * hp.n_expert + e] != sz0) {
                    mixed_bit = true;
                    break;
                }
            }
        }
        if (mixed_bit) {
            // Mixed-bit quantizations (FITQ): sort experts descending by slot size *within each layer* and interleave
            // across layers by rank. Every layer gets a balanced share of VRAM slots (never starving low-bit layers),
            // while larger experts in each layer enter VRAM first so RAM experts fit any VRAM slot during adapt().
            std::vector<std::vector<uint32_t>> per_layer(p.n_planned);
            size_t                             max_len = 0;
            for (uint32_t il = 0; il < p.n_planned; ++il) {
                auto & v = per_layer[il];
                v.reserve(hp.n_expert);
                for (uint32_t e = 0; e < hp.n_expert; ++e) {
                    const uint32_t x = il * hp.n_expert + e;
                    if (!seen[x]) {
                        v.push_back(x);
                    }
                }
                std::stable_sort(v.begin(), v.end(),
                                 [&ex_slot](uint32_t a, uint32_t b) { return ex_slot[a] > ex_slot[b]; });
                max_len = std::max(max_len, v.size());
            }
            for (size_t r = 0; r < max_len; ++r) {
                for (uint32_t il = 0; il < p.n_planned; ++il) {
                    if (r < per_layer[il].size()) {
                        order.push_back(per_layer[il][r]);
                    }
                }
            }
        } else {
            for (uint32_t e = 0; e < hp.n_expert; ++e) {
                for (uint32_t il = 0; il < p.n_planned; ++il) {
                    if (!seen[(size_t) il * hp.n_expert + e]) {
                        order.push_back(il * hp.n_expert + e);
                    }
                }
            }
        }
    }
    uint64_t ram_left = opt.ram_experts;
    if (ep) {
        // expert parallel: each expert in hot order to the device with fewest of its layer's experts that has room
        // (the layer's own device or an expert device)
        std::vector<int32_t> cnt((size_t) p.n_planned * (size_t) n_dev, 0);
        for (uint32_t x : order) {
            const uint32_t il = x / hp.n_expert, e = x % hp.n_expert;
            const uint64_t eb = ex_exact[x], es = ex_slot[x];
            q4w_tier &     tr = p.host.layers[il].expert_tier[e];
            int            best = -1;
            for (int d = 0; d < n_dev; ++d) {
                if ((d < n_ldev && d != p.layer_dev[il]) ||
                    (room[(size_t) d] != UINT64_MAX && es > room[(size_t) d])) {
                    continue;
                }
                if (best < 0 || cnt[(size_t) il * n_dev + d] < cnt[(size_t) il * n_dev + best]) {
                    best = d;
                }
            }
            if (best >= 0) {
                tr                                  = q4w_tier::vram;
                p.host.layers[il].expert_dev[e]     = (int8_t) best;
                ++cnt[(size_t) il * n_dev + best];
                if (room[(size_t) best] != UINT64_MAX) {
                    room[(size_t) best] -= es;
                }
            } else if (eb <= ram_left) {
                tr = q4w_tier::ram;
                ram_left -= eb;
                p.ram_bytes += eb;
            } else {
                tr = q4w_tier::file;
                p.file_bytes += eb;
            }
        }
    }
    for (int d = 0; d < n_ldev && !ep; ++d) {
        for (uint32_t x : order) {
            {
                const uint32_t il = x / hp.n_expert, e = x % hp.n_expert;
                if (p.layer_dev[il] != d) {
                    continue;
                }
                const uint64_t eb = ex_exact[x];
                const uint64_t es = ex_slot[x];
                q4w_tier &     tr = p.host.layers[il].expert_tier[e];
                if (room[(size_t) d] == UINT64_MAX || es <= room[(size_t) d]) {
                    tr                              = q4w_tier::vram;
                    p.host.layers[il].expert_dev[e] = (int8_t) d;
                    if (room[(size_t) d] != UINT64_MAX) {
                        room[(size_t) d] -= es;
                    }
                } else if (eb <= ram_left) {
                    tr = q4w_tier::ram;
                    ram_left -= eb;
                    p.ram_bytes += eb;
                } else {
                    tr = q4w_tier::file;
                    p.file_bytes += eb;
                }
            }
        }
    }

    // ---- each tensor's device and device bytes
    p.dev_bytes.assign((size_t) n_dev, 0);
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
            const q4w_layer & L         = p.host.layers[(size_t) e.layer];
            uint64_t          resident  = 0;
            uint64_t          res_exact = 0;
            uint64_t          res_slots = 0;
            for (size_t x = 0; x < L.expert_tier.size(); ++x) {
                if (L.expert_tier[x] == q4w_tier::vram) {
                    ++resident;
                    const uint64_t xb = e.expert_size(x);
                    res_exact += xb;
                    res_slots += round_up(xb, k_align);
                }
            }
            if (ep) {  // per-expert slots on each expert's device, a table on each device that holds some
                std::vector<uint64_t> on((size_t) n_dev, 0);
                std::vector<uint64_t> on_slots((size_t) n_dev, 0);
                for (size_t x = 0; x < L.expert_dev.size(); ++x) {
                    if (L.expert_tier[x] == q4w_tier::vram && L.expert_dev[x] >= 0) {
                        const size_t dv = (size_t) L.expert_dev[x];
                        ++on[dv];
                        on_slots[dv] += round_up(e.expert_size(x), k_align);
                    }
                }
                e.bytes = res_exact;
                e.slots = true;
                for (int d = 0; d < n_dev; ++d) {
                    if (on[(size_t) d] > 0 || d == e.dev) {
                        p.dev_bytes[(size_t) d] +=
                            on_slots[(size_t) d] + round_up(8 * (uint64_t) L.expert_tier.size(), k_align);
                    }
                }
                continue;
            }
            if (e.expert_bytes > max_alloc) {
                throw error("tensor " + e.t->name + ": one expert (" + gb(e.expert_bytes) +
                            ") is larger than the device's largest allocation (" + gb(max_alloc) + ")");
            }
            e.bytes = res_exact;
            e.slots = opt.expert_tables || resident != L.expert_tier.size() || e.bytes > max_alloc || e.fq != nullptr;
            if (e.slots) {
                // per-expert slots and a table of their pointers
                p.dev_bytes[(size_t) e.dev] += res_slots + round_up(8 * (uint64_t) L.expert_tier.size(), k_align);
                continue;
            }
        } else if (e.kind == q4w_kind::raw && e.bytes > max_alloc) {
            throw error("tensor " + e.t->name + " (" + gb(e.bytes) + ") is larger than the device's largest allocation (" +
                        gb(max_alloc) + ")");
        }
        if (!e.tp_parts.empty()) {
            const uint64_t n = alloc_bytes(e);
            for (size_t q = 0; q < e.tp_parts.size(); ++q) {
                p.dev_bytes[(size_t) e.tp_parts[q].dev] += part_bytes(e, n, q);
            }
            continue;
        }
        if (e.head_split) {
            for (int q = 0; q < p.head_tp; ++q) {
                p.dev_bytes[(size_t) q] += alloc_bytes(e) / (uint64_t) p.head_tp + (64u << 10);
            }
            continue;
        }
        p.dev_bytes[(size_t) e.dev] += alloc_bytes(e);
    }
    // 2-GPU EP/TP2 load balance: split dense BF16/F32 shared-expert weights 50/50 by hidden width (nsh/2 on dev 0,
    // nsh/2 on dev 1) when both GPUs have >= 256 MiB spare VRAM after all routed experts and head-split weights.
    if (ep && n_dev == 2 && n_ldev == 1) {
        std::unordered_map<const uint8_t *, q4w_tensor *> by_data;
        for (q4w_tensor & e : p.tensors) {
            if (e.kind == q4w_kind::raw && !e.experts && e.fq == nullptr && e.tp_parts.empty() && !e.head_split &&
                (e.t->type == q4::T_BF16 || e.t->type == q4::T_F32)) {
                by_data[e.t->data] = &e;
            }
        }
        std::vector<std::pair<q4w_tensor *, uint8_t>> sh_list;
        uint64_t sh_dev0 = 0, sh_dev1 = 0;
        for (const q4w_layer & L : p.host.layers) {
            if (L.gate_sh.data == nullptr || L.up_sh.data == nullptr || L.down_sh.data == nullptr) {
                continue;
            }
            const int64_t nsh = L.up_sh.n_out;
            if (nsh < 64 || (nsh & 63) != 0 || L.gate_sh.n_out != nsh || L.down_sh.n_in != nsh) {
                continue;
            }
            const auto ig = by_data.find(L.gate_sh.data);
            const auto iu = by_data.find(L.up_sh.data);
            const auto id = by_data.find(L.down_sh.data);
            if (ig == by_data.end() || iu == by_data.end() || id == by_data.end()) {
                continue;
            }
            if (id->second->i8_dense && (nsh % 256) != 0) {
                continue;
            }
            const uint64_t d_hb = id->second->i8_dense
                                      ? (uint64_t) id->second->t->ne[1] * q4::i8g128_row_bytes(nsh / 2)
                                      : id->second->bytes / 2;
            sh_list.push_back({ig->second, 1});
            sh_list.push_back({iu->second, 1});
            sh_list.push_back({id->second, 2});
            sh_dev1 += round_up(ig->second->bytes / 2, k_align) + round_up(iu->second->bytes / 2, k_align) +
                       round_up(d_hb, k_align);
            sh_dev0 += round_up(d_hb, k_align);
        }
        if (!sh_list.empty() && (room[0] == UINT64_MAX || sh_dev0 + (256ull << 20) <= room[0]) &&
            (room[1] == UINT64_MAX || sh_dev1 + (256ull << 20) <= room[1])) {
            for (const auto & pr : sh_list) {
                pr.first->ep_sh = pr.second;
                const uint64_t raw_hb = (pr.second == 2 && pr.first->i8_dense)
                                            ? (uint64_t) pr.first->t->ne[1] * q4::i8g128_row_bytes(pr.first->t->ne[0] / 2)
                                            : pr.first->bytes / 2;
                const uint64_t hb = round_up(raw_hb, k_align);
                p.dev_bytes[1] += hb;
                if (pr.second == 2) {
                    p.dev_bytes[0] += hb;
                }
            }
            if (room[0] != UINT64_MAX) {
                room[0] -= sh_dev0;
            }
            if (room[1] != UINT64_MAX) {
                room[1] -= sh_dev1;
            }
        }
    }
    // Symmetric full-duplex 2-GPU TP2: mirror trunk HC, wo/ssm_out, router, PLE, and output-head mixer weights
    // onto device 1 when head_tp == 2, wo/ssm_out are not row-split, and device 1 has >= 256 MiB spare VRAM.
    if (ep && n_dev == 2 && n_ldev == 1 && p.head_tp == 2 && opt.tp_rows < 2) {
        std::unordered_map<const uint8_t *, q4w_tensor *> by_raw;
        std::unordered_map<const float *, q4w_tensor *>   by_vec;
        for (q4w_tensor & e : p.tensors) {
            if (e.kind == q4w_kind::raw && !e.experts) {
                by_raw[e.t->data] = &e;
            } else if (e.kind == q4w_kind::vec && e.host_vec != nullptr) {
                by_vec[e.host_vec] = &e;
            }
        }
        std::vector<q4w_tensor *>          sym_list;
        std::unordered_set<q4w_tensor *>   seen;
        uint64_t                           sym_bytes = 0;
        bool                               sym_ok    = true;
        auto add_mat = [&](const q4_wdesc & v) {
            if (v.data == nullptr) {
                return;
            }
            const auto it = by_raw.find(v.data);
            if (it == by_raw.end() || !it->second->tp_parts.empty() || it->second->head_split ||
                q4::is_exl3_type(it->second->t->type)) {
                sym_ok = false;
                return;
            }
            if (seen.insert(it->second).second) {
                sym_list.push_back(it->second);
                sym_bytes += alloc_bytes(*it->second);
            }
        };
        auto add_vec = [&](const q4w_vec & v) {
            if (v.data == nullptr) {
                return;
            }
            const auto it = by_vec.find(v.data);
            if (it == by_vec.end()) {
                sym_ok = false;
                return;
            }
            if (seen.insert(it->second).second) {
                sym_list.push_back(it->second);
                sym_bytes += round_up(it->second->bytes, k_align);
            }
        };
        for (uint32_t il = 0; il < p.n_layer && sym_ok; ++il) {
            const q4w_layer & L = p.host.layers[il];
            for (q4_wdesc q4w_layer::*f :
                 {&q4w_layer::hc_attn_up, &q4w_layer::hc_attn_di, &q4w_layer::hc_attn_down, &q4w_layer::hc_attn_inj,
                  &q4w_layer::hc_ffn_up, &q4w_layer::hc_ffn_di, &q4w_layer::hc_ffn_down, &q4w_layer::hc_ffn_inj,
                  &q4w_layer::wo, &q4w_layer::ssm_out, &q4w_layer::ple_key, &q4w_layer::ple_value,
                  &q4w_layer::gate_inp, &q4w_layer::shexp_gate_inp}) {
                add_mat(L.*f);
            }
            for (q4w_vec q4w_layer::*f :
                 {&q4w_layer::hc_attn_norm, &q4w_layer::hc_ffn_norm, &q4w_layer::ple_norm_key,
                  &q4w_layer::ple_norm_query, &q4w_layer::ple_norm_conv, &q4w_layer::ple_conv1d}) {
                add_vec(L.*f);
            }
        }
        add_mat(p.host.head_down);
        add_mat(p.host.head_up);
        add_vec(p.host.head_norm);
        if (sym_ok && !sym_list.empty() && (room[1] == UINT64_MAX || sym_bytes + (256ull << 20) <= room[1])) {
            for (q4w_tensor * e : sym_list) {
                e->ep_sym = true;
                p.dev_bytes[1] += e->kind == q4w_kind::vec ? round_up(e->bytes, k_align) : alloc_bytes(*e);
            }
            if (room[1] != UINT64_MAX) {
                room[1] -= sym_bytes;
            }
            p.sym_tp2 = true;
        }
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
        if (ple_tab.data != nullptr) {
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

// copies host bytes to a device through two pinned staging chunks on the device's copy queue
struct stager {
    q4_dev_ops & ops;
    int          dev;
    uint64_t     chunk;
    void *       buf[2] = {nullptr, nullptr};
    int          ev[2]  = {-1, -1};
    int          next   = 0;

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

// Tensor parallel: part pt of a split FITQ matrix as a record of its own - its view blocks' stored rows packed in view
// order: s_row, the output signs (rot_out > 1), the payload (whole stored blocks: 8 bands of tiles, or 128 plain8 rows).
// Fills the part's slice (offsets into the bytes returned).
static std::vector<uint8_t> fitq_blocks_part(const q4w_tensor & e, const std::vector<int32_t> & vblocks,
                                             q4_fitq_slice & sl);

static std::vector<uint8_t> tp_fitq_part(const q4w_tensor & e, const q4_tp_part & pt, q4_fitq_slice & sl) {
    if (pt.row0 % 128 != 0 || pt.rows % 128 != 0) {
        throw error("tensor " + e.t->name + ": a FITQ part needs whole blocks of 128 rows");
    }
    std::vector<int32_t> vb;
    for (int32_t i = 0; i < pt.rows / 128; ++i) {
        vb.push_back(pt.row0 / 128 + i);
    }
    return fitq_blocks_part(e, vb, sl);
}

// a FITQ matrix's view blocks (of 128 rows) vblocks, in that order, as a record of its own: s_row, the output signs
// (rot_out > 1), the payload of whole stored blocks; fills the part's slice
static std::vector<uint8_t> fitq_blocks_part(const q4w_tensor & e, const std::vector<int32_t> & vblocks,
                                             q4_fitq_slice & sl) {
    const q4::fitq_side & fs = *e.fq;
    const q4::fitq_mat &  m  = fs.mats.at(0);
    const int64_t         K  = m.K;
    if (fs.out_block != 128) {
        throw error("tensor " + e.t->name + ": a FITQ part needs whole blocks of 128 rows");
    }
    q4_tp_part pt;
    pt.rows = (int32_t) vblocks.size() * 128;
    const uint64_t blk_pay = m.code >= 0 ? 4ull * 8ull * (uint64_t) (K / 16) * (uint64_t) q4::fitq_codes()[m.code].W
                                         : 128ull * (uint64_t) K;
    const auto     a16     = [](uint64_t v) { return (v + 15) / 16 * 16; };
    const uint64_t o_out   = a16(2ull * (uint64_t) pt.rows);
    const uint64_t o_pay   = o_out + a16(m.rot_out > 1 ? 4ull * (uint64_t) (pt.rows / 32) : 0);
    std::vector<uint8_t> b((size_t) (o_pay + blk_pay * (uint64_t) (pt.rows / 128)), 0);
    const uint8_t *      pay = m.code >= 0 ? reinterpret_cast<const uint8_t *>(m.streams) : m.u8;
    for (int32_t i = 0; i < pt.rows / 128; ++i) {
        const int32_t vb = vblocks[(size_t) i];
        const int32_t sb = fs.rows_map.empty() ? vb : fs.rows_map.at((size_t) vb);
        std::memcpy(b.data() + 256ull * (uint64_t) i, m.s_row + 128 * (int64_t) sb, 256);
        if (m.rot_out > 1) {
            std::memcpy(b.data() + o_out + 16ull * (uint64_t) i, m.out_signs + 4 * (int64_t) sb, 16);
        }
        std::memcpy(b.data() + o_pay + blk_pay * (uint64_t) i, pay + blk_pay * (uint64_t) sb, (size_t) blk_pay);
    }
    sl.code          = m.code;
    sl.unit          = m.unit;
    sl.N             = pt.rows;
    sl.K             = (int32_t) K;
    sl.rot_in        = m.rot_in;
    sl.rot_out       = m.rot_out;
    sl.off_s_row     = 0;
    sl.off_out_signs = m.rot_out > 1 ? (uint32_t) o_out : 0;
    sl.off_payload   = (uint32_t) o_pay;
    sl.span_bytes    = b.size();
    return b;
}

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
    std::unordered_map<const float *, const float *> vec_dev_sym;
    // tensor parallel by heads: device d's view of every trunk layer's heads (q4w_plan::heads_dev) - the rows of its
    // heads gathered (a GGUF matrix: row by row; a FITQ one: whole 128-row blocks, a record of its own), the vectors'
    // parts and the shared norms copied there
    std::unordered_map<const uint8_t *, const q4w_tensor *> by_data;
    for (const q4w_tensor & e : p.tensors) {
        if (e.kind == q4w_kind::raw) {
            by_data[e.t->data] = &e;
        }
    }
    p.heads_dev.assign(p.head_tp > 1 ? (size_t) p.head_tp : 0, std::vector<q4w_layer>(p.n_planned));
    auto head_parts = [&](int d, stager & st) {
        const q4::hparams & hp = p.m->hp();
        const int           n  = p.head_tp;
        // every part goes into one allocation of the device (a cudaMalloc each would round each up): the bytes are
        // kept here with what takes their address, then placed at the end
        struct pend {
            std::vector<uint8_t>           b;
            std::function<void(uint8_t *)> set;
        };
        std::vector<pend> pends;
        auto later = [&](std::vector<uint8_t> b, std::function<void(uint8_t *)> set) {
            pends.push_back(pend{std::move(b), std::move(set)});
        };
        // the rows `rows` of the host matrix h, as device d's matrix `out`
        auto rows_part = [&](q4_wdesc & out, const q4_wdesc & h, const std::vector<int32_t> & rows) {
            out = h;
            if (h.data == nullptr) {
                return;
            }
            const q4w_tensor & e = *by_data.at(h.data);
            out.experts = nullptr;
            out.tp      = nullptr;
            out.n_out   = (int32_t) rows.size();
            out.ks_rows = h.n_out;  // (the K-split of the whole matrix: q4a_mm.h)
            if (q4::is_exl3_type(h.type)) {  // EXL3: the rows' 16 x 16 tiles of every input tile, their svh, all suh
                const int      K  = q4::exl3_bits(h.type);
                const uint64_t tb = q4::exl3_tile_bytes(K);
                const int64_t  kt = h.n_in / 16, nt = h.n_out / 16;
                std::vector<int64_t> tn;  // the output tiles, in the part's order
                for (size_t i = 0; i < rows.size(); i += 128) {
                    if (rows[i] % 128 != 0 || i + 128 > rows.size() || rows[i + 127] != rows[i] + 127) {
                        throw error("tensor " + e.t->name + ": a head's rows are not whole blocks of 128 (EXL3)");
                    }
                    for (int64_t j = 0; j < 8; ++j) {
                        tn.push_back(rows[i] / 16 + j);
                    }
                }
                std::vector<uint8_t> b((size_t) ((uint64_t) kt * tn.size() * tb));
                for (int64_t ki = 0; ki < kt; ++ki) {
                    for (size_t j = 0; j < tn.size(); ++j) {
                        std::memcpy(b.data() + ((uint64_t) ki * tn.size() + j) * tb,
                                    h.data + ((uint64_t) ki * (uint64_t) nt + (uint64_t) tn[j]) * tb, (size_t) tb);
                    }
                }
                later(std::move(b), [&out](uint8_t * q) { out.data = q; });
                std::vector<uint16_t> sv(rows.size());
                for (size_t i = 0; i < rows.size(); ++i) {
                    sv[i] = h.svh[rows[i]];
                }
                const uint8_t * svb = reinterpret_cast<const uint8_t *>(sv.data());
                later(std::vector<uint8_t>(svb, svb + 2 * sv.size()),
                      [&out](uint8_t * q) { out.svh = reinterpret_cast<const uint16_t *>(q); });
                const uint8_t * sub = reinterpret_cast<const uint8_t *>(h.suh);
                later(std::vector<uint8_t>(sub, sub + 2 * (uint64_t) h.n_in),
                      [&out](uint8_t * q) { out.suh = reinterpret_cast<const uint16_t *>(q); });
                return;
            }
            if (e.fq == nullptr) {  // a GGUF matrix: its rows as stored, gathered
                const uint64_t       rb = h.row_bytes;
                std::vector<uint8_t> b((size_t) (rb * rows.size()));
                for (size_t i = 0; i < rows.size(); ++i) {
                    std::memcpy(b.data() + i * rb, h.data + rb * (uint64_t) rows[i], (size_t) rb);
                }
                later(std::move(b), [&out](uint8_t * q) { out.data = q; });
                return;
            }
            std::vector<int32_t> vb;  // a FITQ matrix: whole view blocks of 128 rows
            for (size_t i = 0; i < rows.size(); i += 128) {
                if (rows[i] % 128 != 0 || i + 128 > rows.size() || rows[i + 127] != rows[i] + 127) {
                    throw error("tensor " + e.t->name + ": a head's rows are not whole blocks of 128 (FITQ)");
                }
                vb.push_back(rows[i] / 128);
            }
            p.fq_slices.emplace_back(1);
            p.fq_descs.emplace_back();
            q4_fitq_desc & v = p.fq_descs.back();
            v.slices         = p.fq_slices.back().data();
            v.n_slices       = 1;
            v.n_signs        = 1;
            out.fq           = &v;
            later(fitq_blocks_part(e, vb, p.fq_slices.back()[0]), [&out](uint8_t * q) { out.data = q; });
            if (e.fq_host->in_signs != nullptr) {
                const uint8_t * g = reinterpret_cast<const uint8_t *>(e.fq_host->in_signs);
                later(std::vector<uint8_t>(g, g + 4 * (uint64_t) ((e.t->ne[0] + 31) / 32)),
                      [&v](uint8_t * q) { v.in_signs = reinterpret_cast<const uint32_t *>(q); });
            }
            if (e.fq_host->in_perm != nullptr) {
                const uint8_t * g = reinterpret_cast<const uint8_t *>(e.fq_host->in_perm);
                later(std::vector<uint8_t>(g, g + 4 * (uint64_t) e.fq->in_perm.size()),
                      [&v](uint8_t * q) { v.in_perm = reinterpret_cast<const int32_t *>(q); });
            }
        };
        // a vector's values at the given indices (rows of `width` floats each), or the whole of it, as device d's `out`
        auto vec_part = [&](q4w_vec & out, const q4w_vec & h, const std::vector<int32_t> * rows, int64_t width) {
            out = q4w_vec{};
            if (h.data == nullptr) {
                return;
            }
            std::vector<float> f;
            if (rows == nullptr) {
                f.assign(h.data, h.data + h.n);
            } else {
                for (int32_t r : *rows) {
                    f.insert(f.end(), h.data + (int64_t) r * width, h.data + (int64_t) (r + 1) * width);
                }
            }
            out.n                = (int64_t) f.size();
            const uint8_t * fb   = reinterpret_cast<const uint8_t *>(f.data());
            later(std::vector<uint8_t>(fb, fb + 4 * f.size()),
                  [&out](uint8_t * q) { out.data = reinterpret_cast<const float *>(q); });
        };
        auto range = [](int32_t a, int32_t c) {
            std::vector<int32_t> r;
            for (int32_t i = a; i < c; ++i) {
                r.push_back(i);
            }
            return r;
        };
        for (uint32_t il = 0; il < p.n_layer; ++il) {
            const q4w_layer & H = p.host.layers[il];
            q4w_layer &       L = p.heads_dev[(size_t) d][il];
            L.dev  = d;
            L.recr = H.recr;
            L.qsa  = H.qsa;
            if (!H.recr) {
                const int32_t hd  = (int32_t) hp.head_dim;
                const int32_t nhl = (int32_t) hp.n_head[il] / n, nkl = (int32_t) hp.n_head_kv[il] / n;
                rows_part(L.wq, H.wq, range(d * nhl * 2 * hd, (d + 1) * nhl * 2 * hd));  // (q and gate, a head)
                rows_part(L.wk, H.wk, range(d * nkl * hd, (d + 1) * nkl * hd));
                rows_part(L.wv, H.wv, range(d * nkl * hd, (d + 1) * nkl * hd));
                vec_part(L.q_norm, H.q_norm, nullptr, 0);
                vec_part(L.k_norm, H.k_norm, nullptr, 0);
                continue;
            }
            const int32_t        S  = (int32_t) hp.ssm_d_state, Hv = (int32_t) hp.ssm_dt_rank;
            const int32_t        cd = (int32_t) hp.gdn_conv_dim();
            const q4w_gdn_heads  g  = q4w_gdn_split(hp, d, n);
            std::vector<int32_t> zr, bar, ar;
            for (int32_t h : g.vheads) {
                for (int32_t i = 0; i < S; ++i) {
                    zr.push_back(h * S + i);
                }
                bar.push_back(h);
                ar.push_back(Hv + h);
            }
            if (H.qkvz.data != nullptr) {  // merged: the heads' qkv channels, then their z rows
                std::vector<int32_t> r = g.channels;
                for (int32_t x : zr) {
                    r.push_back(cd + x);
                }
                rows_part(L.qkvz, H.qkvz, r);
            } else {
                rows_part(L.qkv, H.qkv, g.channels);
                rows_part(L.z, H.z, zr);
            }
            if (H.ba.data != nullptr) {
                std::vector<int32_t> r = bar;
                r.insert(r.end(), ar.begin(), ar.end());
                rows_part(L.ba, H.ba, r);
            } else {
                rows_part(L.beta, H.beta, bar);
                rows_part(L.alpha, H.alpha, bar);
            }
            vec_part(L.conv1d, H.conv1d, &g.channels, H.conv1d.n / cd);
            vec_part(L.dt, H.dt, &g.vheads, 1);
            vec_part(L.a, H.a, &g.vheads, 1);
            vec_part(L.ssm_norm, H.ssm_norm, nullptr, 0);
        }
        uint64_t total = 0;
        for (const pend & e : pends) {
            total += (e.b.size() + 255) / 256 * 256;
        }
        uint8_t * base = take(d, total);
        for (const pend & e : pends) {
            st.put(base, e.b.data(), e.b.size());
            e.set(base);
            base += (e.b.size() + 255) / 256 * 256;
        }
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
        // symmetric TP2: mirrored small FP32 vectors on device 1 in one pool
        if (d == 1 && p.sym_tp2) {
            uint64_t pool = 0;
            for (const q4w_tensor & e : p.tensors) {
                if (e.kind == q4w_kind::vec && e.ep_sym) {
                    pool += round_up(e.bytes, k_align);
                }
            }
            if (pool > 0) {
                uint8_t *            base = take(1, pool);
                std::vector<uint8_t> img((size_t) pool, 0);
                uint64_t             off  = 0;
                for (q4w_tensor & e : p.tensors) {
                    if (e.kind == q4w_kind::vec && e.ep_sym) {
                        std::memcpy(img.data() + off, e.host_vec, (size_t) e.bytes);
                        e.ep_copy.resize((size_t) p.n_dev, nullptr);
                        e.ep_copy[1] = base + off;
                        vec_dev_sym.emplace(e.host_vec, reinterpret_cast<const float *>(e.ep_copy[1]));
                        off += round_up(e.bytes, k_align);
                    }
                }
                st.put(base, img.data(), pool);
            }
        }
        // the routed experts with VRAM slots and their address tables: one pool per device. An allocation each
        // (tens of thousands of experts of a few hundred KiB) loses a share of every one to the allocator's
        // granularity - on a 24 GB card about 4.7 GB, enough to fail a plan that fits. The pool holds this device's
        // own tensors' slots and tables, and (expert parallel) the slots and tables of the experts it holds of others
        uint64_t slot_pool = 0;
        for (const q4w_tensor & e : p.tensors) {
            if (e.kind != q4w_kind::raw || !e.experts || e.layer < 0) {
                continue;
            }
            const q4w_layer & L    = p.host.layers[(size_t) e.layer];
            bool              here = false;
            for (size_t x = 0; x < L.expert_tier.size(); ++x) {
                if (L.expert_tier[x] == q4w_tier::vram && L.expert_dev[x] == d && (e.slots || e.dev != d)) {
                    slot_pool += round_up(e.expert_size(x), k_align);
                    here = true;
                }
            }
            if ((e.dev == d && e.slots) || (here && e.dev != d)) {
                slot_pool += round_up(8 * (uint64_t) L.expert_tier.size(), k_align);
            }
        }
        uint8_t * slot_base = slot_pool > 0 ? take(d, slot_pool) : nullptr;
        uint64_t  slot_off  = 0;
        auto      carve     = [&](uint64_t n) {
            uint8_t * q = slot_base + slot_off;
            slot_off += round_up(n, k_align);
            if (slot_off > slot_pool) {
                throw error("q4w_upload: the expert slot pool is short (" + std::to_string(slot_off) + " of " +
                            std::to_string(slot_pool) + " bytes)");
            }
            return q;
        };
        // tensor parallel: the parts this device holds (a GGUF part: its rows as stored; a FITQ part: a record of its own)
        for (q4w_tensor & e : p.tensors) {
            for (q4_tp_part & pt : e.tp_parts) {
                if (pt.dev != d) {
                    continue;
                }
                if (e.fq == nullptr) {
                    const uint64_t rb = q4::row_bytes(e.t->type, e.t->ne[0]);
                    uint8_t *      q  = take(d, rb * (uint64_t) pt.rows);
                    st.put(q, e.t->data + rb * (uint64_t) pt.row0, rb * (uint64_t) pt.rows);
                    pt.w.data = q;
                    continue;
                }
                p.fq_slices.emplace_back(1);
                std::vector<uint8_t> b = tp_fitq_part(e, pt, p.fq_slices.back()[0]);
                uint8_t *            q = take(d, b.size());
                st.put(q, b.data(), b.size());  // (put copies b into its staging before it returns)
                q4_fitq_desc v;
                v.slices   = p.fq_slices.back().data();
                v.n_slices = 1;
                v.n_signs  = 1;
                const q4_fitq_desc & h = *e.fq_host;
                if (h.in_signs != nullptr) {
                    const uint64_t n = 4 * (uint64_t) ((e.t->ne[0] + 31) / 32);
                    uint8_t *      s = take(d, n);
                    st.put(s, h.in_signs, n);
                    v.in_signs = reinterpret_cast<const uint32_t *>(s);
                }
                if (h.in_perm != nullptr) {
                    const uint64_t n = 4 * (uint64_t) e.fq->in_perm.size();
                    uint8_t *      s = take(d, n);
                    st.put(s, h.in_perm, n);
                    v.in_perm = reinterpret_cast<const int32_t *>(s);
                }
                p.fq_descs.push_back(v);
                pt.w.data = q;
                pt.w.fq   = &p.fq_descs.back();
            }
        }
        struct i8_job {
            q4w_tensor * e;
            uint8_t      kind;  // 0: full dev==d, 1: d==0 ep_sh==2 lo, 2: d==1 ep_sh==1 hi, 3: d==1 ep_sh==2 hi, 4: d==1 ep_sym
            uint64_t     off;
            uint64_t     bytes;
        };
        uint64_t             i8_pool = 0;
        std::vector<i8_job>  i8_jobs;
        for (q4w_tensor & e : p.tensors) {
            if (e.kind != q4w_kind::raw || e.experts || !e.tp_parts.empty() || e.head_split ||
                !(e.i8_dense || e.bf16_dense)) {
                continue;
            }
            if (e.dev == d) {
                i8_jobs.push_back(i8_job{&e, 0, i8_pool, e.bytes});
                i8_pool += round_up(e.bytes, k_align);
            }
            if (d == 0 && e.ep_sh == 2) {
                const uint64_t hb = e.i8_dense ? (uint64_t) e.t->ne[1] * q4::i8g128_row_bytes(e.t->ne[0] / 2) : e.bytes / 2;
                i8_jobs.push_back(i8_job{&e, 1, i8_pool, hb});
                i8_pool += round_up(hb, k_align);
            } else if (d == 1 && e.ep_sh == 1) {
                const uint64_t hb = e.bytes / 2;
                i8_jobs.push_back(i8_job{&e, 2, i8_pool, hb});
                i8_pool += round_up(hb, k_align);
            } else if (d == 1 && e.ep_sh == 2) {
                const uint64_t hb = e.i8_dense ? (uint64_t) e.t->ne[1] * q4::i8g128_row_bytes(e.t->ne[0] / 2) : e.bytes / 2;
                i8_jobs.push_back(i8_job{&e, 3, i8_pool, hb});
                i8_pool += round_up(hb, k_align);
            } else if (d == 1 && e.ep_sym) {
                i8_jobs.push_back(i8_job{&e, 4, i8_pool, e.bytes});
                i8_pool += round_up(e.bytes, k_align);
            }
        }
        if (i8_pool > 0) {
            std::vector<uint8_t> i8_img((size_t) i8_pool, 0u);
            uint8_t *            i8_base = take(d, i8_pool);
            for (const i8_job & jb : i8_jobs) {
                uint8_t * dst = i8_base + jb.off;
                if (jb.kind == 0) {
                    jb.e->dptr = dst;
                } else if (jb.kind == 1) {
                    jb.e->sh_lo_dptr = dst;
                } else {
                    jb.e->ep_copy.resize((size_t) p.n_dev, nullptr);
                    jb.e->ep_copy[1] = dst;
                }
            }
            const unsigned n_thr = std::min<unsigned>(
                (unsigned) i8_jobs.size(),
                std::max<unsigned>(1u, std::min<unsigned>(12u, std::thread::hardware_concurrency())));
            auto worker = [&](unsigned tid) {
                for (size_t idx = tid; idx < i8_jobs.size(); idx += n_thr) {
                    const i8_job &     jb       = i8_jobs[idx];
                    const q4w_tensor & e        = *jb.e;
                    const int64_t      n_in     = e.t->ne[0];
                    const int64_t      n_out    = e.t->ne[1];
                    const int64_t      row0     = (jb.kind == 2) ? (n_out / 2) : 0;
                    const int64_t      rows     = (jb.kind == 2) ? (n_out / 2) : n_out;
                    const int64_t      col0     = (jb.kind == 3) ? (n_in / 2) : 0;
                    const int64_t      cols     = (jb.kind == 1 || jb.kind == 3) ? (n_in / 2) : n_in;
                    uint8_t *          dbase    = i8_img.data() + jb.off;
                    if (e.bf16_dense) {
                        const uint32_t * src = reinterpret_cast<const uint32_t *>(e.t->data);
                        uint16_t *       dst = reinterpret_cast<uint16_t *>(dbase);
                        for (int64_t r = 0; r < rows; ++r) {
                            const uint32_t * srow = src + (row0 + r) * n_in + col0;
                            uint16_t *       drow = dst + r * cols;
                            for (int64_t c = 0; c < cols; ++c) {
                                const uint32_t u = srow[c];
                                const uint32_t k = u + 0x7FFFu + ((u >> 16) & 1u);
                                drow[c]          = (uint16_t) (k >> 16);
                            }
                        }
                        continue;
                    }
                    const int64_t    ng  = cols / 128;
                    const uint64_t   rb  = q4::i8g128_row_bytes(cols);
                    const uint16_t * src = reinterpret_cast<const uint16_t *>(e.t->data);
                    for (int64_t r = 0; r < rows; ++r) {
                        const uint16_t * srow = src + (row0 + r) * n_in + col0;
                        uint8_t *        drow = dbase + (uint64_t) r * rb;
                        int8_t *         qw   = reinterpret_cast<int8_t *>(drow);
                        float *          sw   = reinterpret_cast<float *>(drow + cols);
                        for (int64_t g = 0; g < ng; ++g) {
                            const uint16_t * sg = srow + g * 128;
                            float            fv[128];
                            float            amax = 0.0f;
                            for (int j = 0; j < 128; ++j) {
                                const uint32_t u = (uint32_t) sg[j] << 16;
                                float          v = 0.0f;
                                std::memcpy(&v, &u, sizeof(v));
                                fv[j]          = v;
                                const float av = v < 0.0f ? -v : v;
                                if (av > amax) {
                                    amax = av;
                                }
                            }
                            const float sc  = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                            sw[g]           = sc;
                            int8_t * qg     = qw + g * 128;
                            for (int j = 0; j < 128; ++j) {
                                const float x = fv[j] * inv;
                                int         q = (int) (x >= 0.0f ? (x + 0.5f) : (x - 0.5f));
                                if (q > 127) q = 127;
                                if (q < -127) q = -127;
                                qg[j] = (int8_t) q;
                            }
                        }
                    }
                }
            };
            std::vector<std::thread> ths;
            for (unsigned t = 1; t < n_thr; ++t) {
                ths.emplace_back(worker, t);
            }
            worker(0);
            for (std::thread & th : ths) {
                th.join();
            }
            st.put(i8_base, i8_img.data(), i8_pool);
        }
        // the matrices: the file's bytes, unchanged (or packed T_I8G128 in fast mode)
        for (q4w_tensor & e : p.tensors) {
            if (e.kind != q4w_kind::raw || e.dev != d || !e.tp_parts.empty() || e.head_split) {
                continue;
            }
            if (!e.experts) {
                if (e.i8_dense || e.bf16_dense) {
                    continue;  // already quantized/packed and uploaded in i8_pool above
                }
                e.dptr = take(d, e.bytes);
                st.put(e.dptr, e.t->data, e.bytes);
                continue;
            }
            const q4w_layer & L        = p.host.layers[(size_t) e.layer];
            const size_t      n_expert = L.expert_tier.size();
            if (!e.slots) {  // every expert resident, in one allocation
                e.dptr = take(d, e.bytes);
                st.put(e.dptr, e.t->data, e.bytes);
                continue;
            }
            e.expert_ptrs.assign(n_expert, nullptr);
            for (size_t x = 0; x < n_expert; ++x) {
                if (L.expert_tier[x] == q4w_tier::vram && L.expert_dev[x] == d) {
                    e.expert_ptrs[x] = carve(e.expert_size(x));
                    st.put(e.expert_ptrs[x], e.expert_src(x), e.expert_size(x));
                }
            }
            std::vector<uint64_t> table(n_expert, 0);
            for (size_t x = 0; x < n_expert; ++x) {
                table[x] = (uint64_t) (uintptr_t) e.expert_ptrs[x];
            }
            e.dtable = carve(8 * (uint64_t) n_expert);
            st.put(e.dtable, table.data(), 8 * (uint64_t) n_expert);
        }
        // expert parallel: EXL3 sign-scale vectors and 50/50 split shared-expert halves
        for (q4w_tensor & e : p.tensors) {
            if (e.kind != q4w_kind::raw) {
                continue;
            }
            if ((e.i8_dense || e.bf16_dense) && (e.ep_sh != 0 || e.ep_sym)) {
                continue;  // already quantized/packed and uploaded in i8_pool above
            }
            if (d == 0 && e.ep_sh == 2) {
                const uint64_t rows   = (uint64_t) e.t->ne[1];
                const uint64_t rb     = q4::row_bytes(e.t->type, e.t->ne[0]);
                const uint64_t hb     = rb / 2;
                std::vector<uint8_t> buf((size_t) (rows * hb));
                for (uint64_t r = 0; r < rows; ++r) {
                    std::memcpy(buf.data() + r * hb, e.t->data + r * rb, (size_t) hb);
                }
                e.sh_lo_dptr = take(0, rows * hb);
                st.put(e.sh_lo_dptr, buf.data(), rows * hb);
                continue;
            }
            if (d >= p.n_layer_dev && e.x3_side) {
                e.ep_copy.resize((size_t) p.n_dev, nullptr);
                e.ep_copy[(size_t) d] = take(d, e.bytes);
                st.put(e.ep_copy[(size_t) d], e.t->data, e.bytes);
            } else if (d == 1 && e.ep_sh == 1) {
                const uint64_t hbytes = e.bytes / 2;
                e.ep_copy.resize((size_t) p.n_dev, nullptr);
                e.ep_copy[1] = take(1, hbytes);
                st.put(e.ep_copy[1], e.t->data + hbytes, hbytes);
            } else if (d == 1 && e.ep_sh == 2) {
                const uint64_t rows   = (uint64_t) e.t->ne[1];
                const uint64_t rb     = q4::row_bytes(e.t->type, e.t->ne[0]);
                const uint64_t hb     = rb / 2;
                std::vector<uint8_t> buf((size_t) (rows * hb));
                for (uint64_t r = 0; r < rows; ++r) {
                    std::memcpy(buf.data() + r * hb, e.t->data + r * rb + hb, (size_t) hb);
                }
                e.ep_copy.resize((size_t) p.n_dev, nullptr);
                e.ep_copy[1] = take(1, rows * hb);
                st.put(e.ep_copy[1], buf.data(), rows * hb);
            } else if (d == 1 && e.ep_sym) {
                e.ep_copy.resize((size_t) p.n_dev, nullptr);
                e.ep_copy[1] = take(1, e.bytes);
                st.put(e.ep_copy[1], e.t->data, e.bytes);
            }
        }
        // expert parallel: the slots and the table of the routed experts this device holds, of every layer
        for (q4w_tensor & e : p.tensors) {
            if (d < p.n_layer_dev || e.kind != q4w_kind::raw || !e.experts || e.layer < 0) {
                continue;
            }
            const q4w_layer & L        = p.host.layers[(size_t) e.layer];
            const size_t      n_expert = L.expert_tier.size();
            std::vector<uint64_t> table(n_expert, 0);
            bool                  any = false;
            for (size_t x = 0; x < n_expert; ++x) {
                if (L.expert_tier[x] != q4w_tier::vram || L.expert_dev[x] != d) {
                    continue;
                }
                if (e.ep_ptrs.size() != n_expert) {
                    e.ep_ptrs.assign(n_expert, nullptr);
                }
                e.ep_ptrs[x] = carve(e.expert_size(x));
                st.put(e.ep_ptrs[x], e.expert_src(x), e.expert_size(x));
                table[x] = (uint64_t) (uintptr_t) e.ep_ptrs[x];
                any      = true;
            }
            if (any) {
                e.ep_dtable.resize((size_t) p.n_dev, nullptr);
                e.ep_dtable[(size_t) d] = carve(8 * (uint64_t) n_expert);
                st.put(e.ep_dtable[(size_t) d], table.data(), 8 * (uint64_t) n_expert);
            }
        }
        // FITQ descriptors on this device: their sign vectors, row maps and input permutations resident here (an
        // expert-parallel device: those of the expert tensors it holds experts of)
        for (q4w_tensor & e : p.tensors) {
            const bool here = e.dev == d || ((size_t) d < e.ep_dtable.size() && e.ep_dtable[(size_t) d] != nullptr) ||
                              (d == 1 && e.ep_sym);
            if (e.kind != q4w_kind::raw || !here || e.fq_host == nullptr || !e.tp_parts.empty() || e.head_split) {
                continue;
            }
            q4_fitq_desc v = *e.fq_host;
            auto up = [&](const void * src, uint64_t n) {
                uint8_t * q = take(d, n);
                st.put(q, src, n);
                return q;
            };
            if (v.in_signs != nullptr) {
                const uint64_t words = (uint64_t) ((v.slices[0].K + 31) / 32);
                v.in_signs = reinterpret_cast<const uint32_t *>(up(v.in_signs, 4 * words * (uint64_t) v.n_signs));
            }
            if (v.rows_map != nullptr) {
                v.rows_map = reinterpret_cast<const int32_t *>(up(v.rows_map, 4 * (uint64_t) e.fq->rows_map.size()));
            }
            if (v.in_perm != nullptr) {
                v.in_perm = reinterpret_cast<const int32_t *>(up(v.in_perm, 4 * (uint64_t) e.fq->in_perm.size()));
            }
            if (v.n_slices > 1) {  // a routed-expert tensor: each slice's code and unit for the grouped product
                std::vector<int32_t> codes;
                std::vector<float>   units;
                for (int32_t i = 0; i < v.n_slices; ++i) {
                    codes.push_back(v.slices[i].code);
                    units.push_back(v.slices[i].unit);
                }
                v.codes = reinterpret_cast<const int32_t *>(up(codes.data(), 4 * codes.size()));
                v.units = reinterpret_cast<const float *>(up(units.data(), 4 * units.size()));
            }
            p.fq_descs.push_back(v);
            e.fq_dev.resize((size_t) p.n_dev, nullptr);
            e.fq_dev[(size_t) d] = &p.fq_descs.back();
        }
        if (p.head_tp > 1 && d < p.head_tp) {  // (tensor parallel by heads only: else no device holds parts)
            head_parts(d, st);
        }
        st.finish();
    }

    // the device views
    std::unordered_map<const uint8_t *, const q4w_tensor *> raw;
    for (const q4w_tensor & e : p.tensors) {
        if (e.kind != q4w_kind::vec) {
            raw.emplace(e.t->data, &e);
        }
    }
    auto mat = [&](const q4_wdesc & h) {
        q4_wdesc v = h;
        if (h.data == nullptr) {
            return v;
        }
        const q4w_tensor * e = raw.at(h.data);
        if (!e->tp_parts.empty()) {  // tensor parallel: part 0's bytes, the whole shape, and the split
            if (e->tp_split == nullptr) {
                std::vector<q4_tp_part> parts = e->tp_parts;
                for (q4_tp_part & pt : parts) {
                    q4_wdesc w2 = h;
                    w2.data     = pt.w.data;
                    w2.n_out    = pt.rows;
                    w2.ks_rows  = h.n_out;  // (the K-split of the whole matrix: q4a_mm.h)
                    w2.fq       = pt.w.fq;
                    w2.tp       = nullptr;
                    pt.w        = w2;
                }
                p.tp_part_store.push_back(std::move(parts));
                q4_tp_split sp;
                sp.n_parts = (int32_t) p.tp_part_store.back().size();
                sp.parts   = p.tp_part_store.back().data();
                p.tp_splits.push_back(sp);
                const_cast<q4w_tensor *>(e)->tp_split = &p.tp_splits.back();
            }
            v.data    = e->tp_split->parts[0].w.data;
            v.fq      = e->tp_split->parts[0].w.fq;
            v.experts = nullptr;
            v.tp      = e->tp_split;
            return v;
        }
        v.data               = nullptr;
        v.experts            = nullptr;
        if (e->dptr != nullptr) {
            v.data = e->dptr;
        } else if (e->dtable != nullptr) {
            v.experts = static_cast<const uint8_t * const *>(e->dtable);
        }
        if (e->i8_dense) {
            v.type      = q4::T_I8G128;
            v.row_bytes = q4::i8g128_row_bytes(v.n_in);
        } else if (e->bf16_dense) {
            v.type      = q4::T_BF16;
            v.row_bytes = (uint64_t) v.n_in * 2u;
        }
        if (e->fq_host != nullptr) {
            v.fq = e->dev >= 0 && (size_t) e->dev < e->fq_dev.size() ? e->fq_dev[(size_t) e->dev] : nullptr;
        }
        if (h.suh != nullptr) {  // EXL3: the sign-scale vectors' device copies
            v.suh = reinterpret_cast<const uint16_t *>(raw.at(reinterpret_cast<const uint8_t *>(h.suh))->dptr);
            v.svh = reinterpret_cast<const uint16_t *>(raw.at(reinterpret_cast<const uint8_t *>(h.svh))->dptr);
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
              &q4w_layer::eh_proj, &q4w_layer::eh_proj_e, &q4w_layer::eh_proj_h, &q4w_layer::head_down,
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
        if (h.down_sh.data != nullptr) {
            const auto it = raw.find(h.down_sh.data);
            if (it != raw.end() && it->second->ep_sh == 2 && it->second->sh_lo_dptr != nullptr) {
                L.down_sh_lo         = h.down_sh;
                L.down_sh_lo.data    = it->second->sh_lo_dptr;
                L.down_sh_lo.n_in    = h.down_sh.n_in / 2;
                L.down_sh_lo.experts = nullptr;
                L.down_sh_lo.fq      = nullptr;
                L.down_sh_lo.tp      = nullptr;
                if (it->second->i8_dense) {
                    L.down_sh_lo.type      = q4::T_I8G128;
                    L.down_sh_lo.row_bytes = q4::i8g128_row_bytes(L.down_sh_lo.n_in);
                } else if (it->second->bf16_dense) {
                    L.down_sh_lo.type      = q4::T_BF16;
                    L.down_sh_lo.row_bytes = (uint64_t) L.down_sh_lo.n_in * 2u;
                } else {
                    L.down_sh_lo.row_bytes = h.down_sh.row_bytes / 2;
                }
            }
        }
        p.dev.layers.push_back(L);
    }
    // expert parallel: each further device's views of the routed experts it holds
    p.dev_ep.assign((size_t) p.n_dev, q4w_views{});
    for (int d = p.n_layer_dev; d < p.n_dev; ++d) {
        auto epmat = [&](const q4_wdesc & h) {
            q4_wdesc v = h;
            if (h.data == nullptr) {
                return v;
            }
            const q4w_tensor * e = raw.at(h.data);
            v.data               = nullptr;
            v.experts            = (size_t) d < e->ep_dtable.size()
                                       ? static_cast<const uint8_t * const *>(e->ep_dtable[(size_t) d])
                                       : nullptr;
            v.fq = e->fq_host != nullptr && (size_t) d < e->fq_dev.size() ? e->fq_dev[(size_t) d] : nullptr;
            if (h.suh != nullptr) {  // EXL3: the sign-scale vectors' copies on this device
                v.suh = reinterpret_cast<const uint16_t *>(
                    raw.at(reinterpret_cast<const uint8_t *>(h.suh))->ep_copy.at((size_t) d));
                v.svh = reinterpret_cast<const uint16_t *>(
                    raw.at(reinterpret_cast<const uint8_t *>(h.svh))->ep_copy.at((size_t) d));
            }
            return v;
        };
        auto epcopy = [&](const q4_wdesc & h) {
            q4_wdesc v{};
            if (h.data == nullptr) {
                return v;
            }
            const auto it = raw.find(h.data);
            if (it == raw.end() || it->second->ep_sh == 0 || (size_t) d >= it->second->ep_copy.size() ||
                it->second->ep_copy[(size_t) d] == nullptr) {
                return v;
            }
            v         = h;
            v.data    = it->second->ep_copy[(size_t) d];
            v.experts = nullptr;
            v.fq      = nullptr;
            v.tp      = nullptr;
            if (it->second->ep_sh == 1) {
                v.n_out = h.n_out / 2;
            } else if (it->second->ep_sh == 2) {
                v.n_in = h.n_in / 2;
            }
            if (it->second->i8_dense) {
                v.type      = q4::T_I8G128;
                v.row_bytes = q4::i8g128_row_bytes(v.n_in);
            } else if (it->second->bf16_dense) {
                v.type      = q4::T_BF16;
                v.row_bytes = (uint64_t) v.n_in * 2u;
            } else if (it->second->ep_sh == 2) {
                v.row_bytes = h.row_bytes / 2;
            }
            return v;
        };
        for (const q4w_layer & h : p.host.layers) {
            q4w_layer L;
            L.dev          = d;
            L.recr         = h.recr;
            L.mtp          = h.mtp;
            L.n_ff         = h.n_ff;
            L.n_expert     = h.n_expert;
            L.expert_tier  = h.expert_tier;
            L.expert_dev   = h.expert_dev;
            L.gate_up_exps = epmat(h.gate_up_exps);
            L.gate_exps    = epmat(h.gate_exps);
            L.up_exps      = epmat(h.up_exps);
            L.down_exps    = epmat(h.down_exps);
            L.gate_sh      = epcopy(h.gate_sh);
            L.up_sh        = epcopy(h.up_sh);
            L.down_sh      = epcopy(h.down_sh);
            p.dev_ep[(size_t) d].layers.push_back(L);
        }
    }
    p.dev.tok_embd   = mat(p.host.tok_embd);
    p.dev.output     = mat(p.host.output);
    p.dev.mtp_output = (p.host.mtp_output.data == p.host.output.data) ? p.dev.output : mat(p.host.mtp_output);
    p.dev.head_down  = mat(p.host.head_down);
    p.dev.head_up   = mat(p.host.head_up);
    p.dev.head_norm = vec(p.host.head_norm);
    // symmetric TP2 views on device 1 (trunk HC, wo/ssm_out, PLE, router, head mixer)
    p.dev_sym = q4w_views{};
    if (p.sym_tp2 && p.n_dev >= 2) {
        auto smat = [&](const q4_wdesc & h) {
            q4_wdesc v{};
            if (h.data == nullptr) {
                return v;
            }
            const auto it = raw.find(h.data);
            if (it == raw.end() || !it->second->ep_sym || it->second->ep_copy.size() <= 1 ||
                it->second->ep_copy[1] == nullptr) {
                return v;
            }
            v         = h;
            v.data    = it->second->ep_copy[1];
            v.experts = nullptr;
            v.tp      = nullptr;
            if (it->second->i8_dense) {
                v.type      = q4::T_I8G128;
                v.row_bytes = q4::i8g128_row_bytes(v.n_in);
            } else if (it->second->bf16_dense) {
                v.type      = q4::T_BF16;
                v.row_bytes = (uint64_t) v.n_in * 2u;
            }
            v.fq      = it->second->fq_host != nullptr && it->second->fq_dev.size() > 1 ? it->second->fq_dev[1] : nullptr;
            return v;
        };
        auto svec = [&](const q4w_vec & h) {
            q4w_vec v = h;
            if (h.data != nullptr) {
                const auto it = vec_dev_sym.find(h.data);
                v.data        = it != vec_dev_sym.end() ? it->second : nullptr;
            }
            return v;
        };
        for (uint32_t il = 0; il < p.n_layer; ++il) {
            const q4w_layer & h = p.host.layers[il];
            q4w_layer         L;
            L.dev          = 1;
            L.recr         = h.recr;
            L.qsa          = h.qsa;
            L.ple          = h.ple;
            L.hc_attn_n_lo = h.hc_attn_n_lo;
            L.hc_ffn_n_lo  = h.hc_ffn_n_lo;
            L.n_ff         = h.n_ff;
            L.n_expert     = h.n_expert;
            for (q4_wdesc q4w_layer::*f :
                 {&q4w_layer::hc_attn_up, &q4w_layer::hc_attn_di, &q4w_layer::hc_attn_down, &q4w_layer::hc_attn_inj,
                  &q4w_layer::hc_ffn_up, &q4w_layer::hc_ffn_di, &q4w_layer::hc_ffn_down, &q4w_layer::hc_ffn_inj,
                  &q4w_layer::wo, &q4w_layer::ssm_out, &q4w_layer::ple_key, &q4w_layer::ple_value,
                  &q4w_layer::gate_inp, &q4w_layer::shexp_gate_inp}) {
                L.*f = smat(h.*f);
            }
            for (q4w_vec q4w_layer::*f :
                 {&q4w_layer::hc_attn_norm, &q4w_layer::hc_ffn_norm, &q4w_layer::ple_norm_key,
                  &q4w_layer::ple_norm_query, &q4w_layer::ple_norm_conv, &q4w_layer::ple_conv1d}) {
                L.*f = svec(h.*f);
            }
            p.dev_sym.layers.push_back(L);
        }
        p.dev_sym.head_down = smat(p.host.head_down);
        p.dev_sym.head_up   = smat(p.host.head_up);
        p.dev_sym.head_norm = svec(p.host.head_norm);
    }
    p.uploaded      = true;
}

void q4w_fitq_repack(q4_dev_ops & ops, q4w_plan & p,
                     const std::function<uint8_t *(const void * dtable, size_t x)> & ram_expert_ptr) {
    if (!p.uploaded) {
        return;
    }
    auto slice_ok = [](const q4_fitq_slice & sl) -> bool {
        return sl.N > 0 && (sl.N % 128) == 0 && sl.K > 0 && (sl.K % 64) == 0 && sl.K <= 8192 && sl.rot_out >= 1 &&
               sl.rot_out <= 128 && (128 % sl.rot_out) == 0;
    };
    for (int d = 0; d < p.n_dev; ++d) {
        if (!ops.fitq_repack_supported(d)) {
            continue;
        }
        std::vector<q4_fitq_repack_job>    jobs;
        std::vector<const q4_fitq_desc *>  descs;
        std::unordered_set<const void *>   seen_pay;
        auto add_job = [&](uint8_t * span, const q4_fitq_slice & sl) {
            if (span == nullptr || !slice_ok(sl)) {
                return;
            }
            uint8_t * pay = span + sl.off_payload;
            if (!seen_pay.insert(pay).second) {
                return;
            }
            q4_fitq_repack_job j;
            j.payload = pay;
            j.N       = sl.N;
            j.K       = sl.K;
            j.code    = sl.code;
            jobs.push_back(j);
        };
        for (q4w_tensor & e : p.tensors) {
            if (e.kind != q4w_kind::raw || e.fq == nullptr) {
                continue;
            }
            if (!e.tp_parts.empty()) {
                for (const q4_tp_part & pt : e.tp_parts) {
                    if (pt.dev != d || pt.w.data == nullptr || pt.w.fq == nullptr || pt.w.fq->repacked ||
                        pt.w.fq->n_slices != 1) {
                        continue;
                    }
                    const q4_fitq_slice & sl = pt.w.fq->slices[0];
                    if (slice_ok(sl)) {
                        add_job(const_cast<uint8_t *>(pt.w.data), sl);
                        descs.push_back(pt.w.fq);
                    }
                }
                continue;
            }
            if (e.head_split) {
                continue;
            }
            if ((size_t) d >= e.fq_dev.size() || e.fq_dev[(size_t) d] == nullptr) {
                continue;
            }
            const q4_fitq_desc * fd = e.fq_dev[(size_t) d];
            if (fd->repacked || fd->n_slices <= 0) {
                continue;
            }
            if (!e.experts) {
                uint8_t * ptr = e.dev == d ? e.dptr : ((d == 1 && e.ep_sym && e.ep_copy.size() > 1) ? e.ep_copy[1] : nullptr);
                if (ptr != nullptr && fd->n_slices == 1 && slice_ok(fd->slices[0])) {
                    add_job(ptr, fd->slices[0]);
                    descs.push_back(fd);
                }
                continue;
            }
            if (e.layer < 0 || (size_t) e.layer >= p.host.layers.size()) {
                continue;
            }
            const q4w_layer & L = p.host.layers[(size_t) e.layer];
            bool all_ok = !L.expert_tier.empty();
            for (size_t x = 0; x < L.expert_tier.size() && all_ok; ++x) {
                const q4w_tier t = L.expert_tier[x];
                if (t == q4w_tier::vram) {
                    continue;
                }
                if (t == q4w_tier::ram) {
                    if (!ram_expert_ptr || (d == e.dev && (e.dtable == nullptr || ram_expert_ptr(e.dtable, x) == nullptr))) {
                        all_ok = false;
                    }
                    continue;
                }
                all_ok = false;  // drive-tier (file) experts are loaded raw into the ring at runtime
            }
            if (!all_ok) {
                continue;
            }
            for (int32_t x = 0; x < fd->n_slices; ++x) {
                if (!slice_ok(fd->slices[x])) {
                    all_ok = false;
                    break;
                }
            }
            if (!all_ok) {
                continue;
            }
            for (size_t x = 0; x < L.expert_tier.size() && (int32_t) x < fd->n_slices; ++x) {
                uint8_t * ptr = nullptr;
                if (L.expert_tier[x] == q4w_tier::vram) {
                    if (L.expert_dev[x] != d) {
                        continue;
                    }
                    if (d == e.dev) {
                        ptr = x < e.expert_ptrs.size() ? e.expert_ptrs[x] : nullptr;
                    } else {
                        ptr = x < e.ep_ptrs.size() ? e.ep_ptrs[x] : nullptr;
                    }
                } else if (L.expert_tier[x] == q4w_tier::ram) {
                    if (d != e.dev || !ram_expert_ptr || e.dtable == nullptr) {
                        continue;
                    }
                    ptr = ram_expert_ptr(e.dtable, x);
                }
                if (ptr != nullptr) {
                    add_job(ptr, fd->slices[x]);
                }
            }
            descs.push_back(fd);
        }
        if (d < p.head_tp && (size_t) d < p.heads_dev.size()) {
            for (q4w_layer & HL : p.heads_dev[(size_t) d]) {
                for (q4_wdesc * wp : {&HL.wq, &HL.wk, &HL.wv, &HL.qkvz, &HL.qkv, &HL.z, &HL.ba, &HL.beta, &HL.alpha}) {
                    if (wp->data == nullptr || wp->fq == nullptr || wp->fq->repacked || wp->fq->n_slices != 1) {
                        continue;
                    }
                    const q4_fitq_slice & sl = wp->fq->slices[0];
                    if (slice_ok(sl)) {
                        add_job(const_cast<uint8_t *>(wp->data), sl);
                        descs.push_back(wp->fq);
                    }
                }
            }
        }
        if (!jobs.empty()) {
            ops.fitq_repack_batch(d, jobs.data(), jobs.size());
            for (const q4_fitq_desc * fd : descs) {
                const_cast<q4_fitq_desc *>(fd)->repacked = true;
            }
        }
    }
}

const uint8_t * q4w_tensor::expert_src(size_t x) const {
    return fq != nullptr ? fq->mats.at(x).span : t->data + (uint64_t) x * expert_bytes;
}

uint64_t q4w_tensor::expert_size(size_t x) const { return fq != nullptr ? fq->mats.at(x).span_bytes : expert_bytes; }

bool q4w_tensor::expert_file_loc(size_t x, uint32_t & part, uint64_t & file_off, uint64_t & bytes) const {
    if (t == nullptr) {
        return false;
    }
    if (fq != nullptr) {
        const q4::fitq_mat & m = fq->mats.at(x);
        if (m.span_offset == UINT64_MAX) {
            return false;
        }
        part     = t->part;
        file_off = m.span_offset;
        bytes    = m.span_bytes;
        return true;
    }
    if (t->file_offset == UINT64_MAX) {
        return false;
    }
    part     = t->part;
    file_off = t->file_offset + (uint64_t) x * expert_bytes;
    bytes    = expert_bytes;
    return true;
}

void q4w_release(q4_dev_ops & ops, q4w_plan & p) {
    for (auto it = p.allocs.rbegin(); it != p.allocs.rend(); ++it) {
        ops.release(it->first, it->second, q4_mem::device);
    }
    p.allocs.clear();
    for (q4w_tensor & e : p.tensors) {
        e.dptr   = nullptr;
        e.dtable = nullptr;
        e.expert_ptrs.clear();
        e.ep_ptrs.clear();
        e.ep_dtable.clear();
        e.ep_copy.clear();
        e.sh_lo_dptr = nullptr;
        e.tp_split = nullptr;
        for (q4_tp_part & pt : e.tp_parts) {
            pt.w = q4_wdesc{};
        }
        e.fq_dev.clear();
    }
    p.dev      = q4w_views{};
    p.dev_ep.clear();
    p.dev_sym  = q4w_views{};
    p.uploaded = false;
}
