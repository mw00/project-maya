// Project Maya - qwen4moe
//
// q4_dev_weights.cpp - the weight plan and upload of the GPU backend (q4_dev_weights.h; docs/qwen4moe/GPU_DESIGN.md
// 3.3, 6.1, 6.2). The views follow the reference's layer setup (q4_ref.cpp, ref_engine::impl's constructor).

#include "q4_dev_weights.h"

#include "q4_dev.h"
#include "q4_exl3.h"
#include "q4_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <unordered_map>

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
        return data;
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

uint64_t hc_i8_packed_bytes(int64_t n_out, int64_t n_in) {
    const uint64_t q_bytes  = ((uint64_t) n_out * (uint64_t) n_in + 15ull) & ~15ull;
    const uint64_t sc_bytes = (uint64_t) n_out * (uint64_t) (n_in / 64) * sizeof(uint16_t);
    return q_bytes + sc_bytes;
}

void pack_hc_f16_to_i8_g64(const uint16_t * src, int64_t n_out, int64_t n_in, std::vector<uint8_t> & dst) {
    const uint64_t q_bytes = ((uint64_t) n_out * (uint64_t) n_in + 15ull) & ~15ull;
    const int64_t  ng      = n_in / 64;
    dst.assign((size_t) (q_bytes + (uint64_t) n_out * (uint64_t) ng * sizeof(uint16_t)), 0);
    int8_t *   qi = reinterpret_cast<int8_t *>(dst.data());
    uint16_t * sc = reinterpret_cast<uint16_t *>(dst.data() + q_bytes);
    auto       run_rows = [&](int64_t r0, int64_t r1) {
        float vals[64];
        for (int64_t r = r0; r < r1; ++r) {
            const uint16_t * sr = src + r * n_in;
            int8_t *         qr = qi + r * n_in;
            uint16_t *       cr = sc + r * ng;
            for (int64_t g = 0; g < ng; ++g) {
                float amax = 0.0f;
                for (int j = 0; j < 64; ++j) {
                    const float v = q4::fp16_to_fp32(sr[g * 64 + j]);
                    vals[j]       = v;
                    const float a = std::fabs(v);
                    if (a > amax) {
                        amax = a;
                    }
                }
                const float scale = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
                const float inv   = amax > 0.0f ? 127.0f / amax : 0.0f;
                cr[g]             = q4::fp32_to_fp16(scale);
                for (int j = 0; j < 64; ++j) {
                    int q = (int) std::lrintf(vals[j] * inv);
                    if (q < -127) {
                        q = -127;
                    } else if (q > 127) {
                        q = 127;
                    }
                    qr[g * 64 + j] = (int8_t) q;
                }
            }
        }
    };
    const int n_th = n_out >= 256 ? (int) std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency())) : 1;
    if (n_th <= 1) {
        run_rows(0, n_out);
        return;
    }
    std::vector<std::thread> th;
    th.reserve((size_t) n_th);
    for (int t = 0; t < n_th; ++t) {
        const int64_t r0 = (n_out * t) / n_th;
        const int64_t r1 = (n_out * (t + 1)) / n_th;
        th.emplace_back(run_rows, r0, r1);
    }
    for (std::thread & t : th) {
        t.join();
    }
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

q4w_plan q4w_make_plan(const q4::model & m, const q4w_options & opt) {
    const q4::hparams &       hp = m.hp();
    const q4::model_tensors & w  = m.w();

    q4w_plan p;
    p.m       = &m;
    p.n_dev   = opt.budget.empty() ? 1 : (int) opt.budget.size();
    p.n_layer = hp.n_layer;
    if (!opt.split.empty() && (int) opt.split.size() != p.n_dev) {
        throw error("q4w_make_plan: " + std::to_string(opt.split.size()) + " split proportions for " +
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

    // ---- optional fast-mode group-64 INT8 packing of fusable F16 HC matrices (halves HC VRAM & bandwidth)
    if (opt.pack_hc_i8 && hp.hc_mult == 4 && hp.n_embd > 0 && (hp.n_embd & 63) == 0) {
        const int64_t D = (int64_t) hp.hc_mult * (int64_t) hp.n_embd;
        std::unordered_map<const uint8_t *, size_t> raw_idx;
        for (size_t i = 0; i < p.tensors.size(); ++i) {
            if (p.tensors[i].kind == q4w_kind::raw && !p.tensors[i].experts && p.tensors[i].t != nullptr) {
                raw_idx.emplace(p.tensors[i].t->data, i);
            }
        }
        auto mark_mat = [&](const q4_wdesc & w) {
            if (w.data == nullptr) {
                return;
            }
            auto it = raw_idx.find(w.data);
            if (it != raw_idx.end()) {
                q4w_tensor & e = p.tensors[it->second];
                if (!e.hc_i8) {
                    e.hc_i8 = true;
                    e.bytes = hc_i8_packed_bytes(w.n_out, w.n_in);
                }
            }
        };
        auto consider_site = [&](const q4_wdesc & down, const q4_wdesc & up, const q4_wdesc & inj,
                                 const q4_wdesc & di, int32_t di_lo) {
            if (up.data == nullptr || up.type != q4::T_F16 || up.n_out != D || up.experts != nullptr ||
                up.expert_stride != 0) {
                return;
            }
            const int64_t lr = di.data != nullptr ? (int64_t) di_lo : (int64_t) down.n_out;
            if (lr <= 0 || (lr & 63) != 0 || up.n_in != lr || (lr + 5) * 4 > D) {
                return;
            }
            if (di.data != nullptr) {
                if (di.type != q4::T_F16 || di.n_in != D || di.experts != nullptr || di.expert_stride != 0 ||
                    (di.n_out != lr && di.n_out != lr + (int32_t) hp.hc_mult)) {
                    return;
                }
                mark_mat(di);
                mark_mat(up);
                return;
            }
            if (down.data == nullptr || down.type != q4::T_F16 || down.n_in != D || down.experts != nullptr ||
                down.expert_stride != 0) {
                return;
            }
            if (inj.data != nullptr &&
                (inj.type != q4::T_F16 || inj.n_in != D || inj.n_out != (int32_t) hp.hc_mult ||
                 inj.experts != nullptr || inj.expert_stride != 0)) {
                return;
            }
            mark_mat(down);
            mark_mat(up);
            if (inj.data != nullptr) {
                mark_mat(inj);
            }
        };
        for (const q4w_layer & L : p.host.layers) {
            consider_site(L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di, L.hc_attn_n_lo);
            consider_site(L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, L.hc_ffn_n_lo);
            if (L.mtp) {
                consider_site(L.head_down, L.head_up, q4_wdesc{}, q4_wdesc{}, 0);
            }
        }
        consider_site(p.host.head_down, p.host.head_up, q4_wdesc{}, q4_wdesc{}, 0);
    }

    // ---- placement: layer ranges (6.1), then the routed experts' tiers (6.2)
    const int n_dev = p.n_dev;
    p.head_dev      = n_dev - 1;
    p.layer_dev.assign(p.n_planned, 0);
    // per layer: the bytes of everything but the routed experts; the bytes of all its routed experts; one expert's
    // bytes exactly and as device slots (each expert tensor's slot rounded up to the allocation alignment)
    std::vector<uint64_t> fixed(p.n_planned, 0), routed(p.n_planned, 0), eb_exact(p.n_planned, 0),
        eb_slot(p.n_planned, 0);
    uint64_t head_bytes = 0;
    for (const q4w_tensor & e : p.tensors) {
        if (e.kind == q4w_kind::host || e.t == w.tok_embd) {
            continue;
        }
        const uint64_t n = alloc_bytes(e);
        if (e.layer < 0) {
            head_bytes += n;
        } else if (e.experts) {
            if (e.t->ne[2] != (int64_t) hp.n_expert) {
                throw error("tensor " + e.t->name + ": " + std::to_string(e.t->ne[2]) + " experts, the model has " +
                            std::to_string(hp.n_expert));
            }
            routed[(size_t) e.layer] += e.t->nbytes;
            eb_exact[(size_t) e.layer] += e.expert_bytes;
            eb_slot[(size_t) e.layer] += round_up(e.expert_bytes, k_align);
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
    if (n_dev > 1) {
        std::vector<double> share((size_t) n_dev, 0.0);
        for (int d = 0; d < n_dev; ++d) {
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

    // routed experts in hot order (opt.hot), else by index (6.2): expert 0 of every layer of the device, then expert 1
    std::vector<uint32_t> order;
    {
        const uint64_t       n_all = (uint64_t) p.n_planned * hp.n_expert;
        std::vector<uint8_t> seen((size_t) n_all, 0);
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
    uint64_t ram_left = opt.ram_experts;
    for (int d = 0; d < n_dev; ++d) {
        for (uint32_t x : order) {
            {
                const uint32_t il = x / hp.n_expert, e = x % hp.n_expert;
                if (p.layer_dev[il] != d) {
                    continue;
                }
                const uint64_t eb = eb_exact[il];
                q4w_tier &     tr = p.host.layers[il].expert_tier[e];
                if (room[(size_t) d] == UINT64_MAX || eb_slot[il] <= room[(size_t) d]) {
                    tr = q4w_tier::vram;
                    if (room[(size_t) d] != UINT64_MAX) {
                        room[(size_t) d] -= eb_slot[il];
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
            const q4w_layer & L        = p.host.layers[(size_t) e.layer];
            uint64_t          resident = 0;
            for (q4w_tier tr : L.expert_tier) {
                resident += tr == q4w_tier::vram ? 1 : 0;
            }
            if (e.expert_bytes > max_alloc) {
                throw error("tensor " + e.t->name + ": one expert (" + gb(e.expert_bytes) +
                            ") is larger than the device's largest allocation (" + gb(max_alloc) + ")");
            }
            e.bytes = resident * e.expert_bytes;
            e.slots = opt.expert_tables || resident != L.expert_tier.size() || e.bytes > max_alloc;
            if (e.slots) {
                // per-expert slots and a table of their pointers
                p.dev_bytes[(size_t) e.dev] += resident * round_up(e.expert_bytes, k_align) +
                                               round_up(8 * (uint64_t) L.expert_tier.size(), k_align);
                continue;
            }
        } else if (e.kind == q4w_kind::raw && e.bytes > max_alloc) {
            throw error("tensor " + e.t->name + " (" + gb(e.bytes) + ") is larger than the device's largest allocation (" +
                        gb(max_alloc) + ")");
        }
        p.dev_bytes[(size_t) e.dev] += alloc_bytes(e);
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
        // the routed experts with VRAM slots and their address tables: one pool per device. An allocation each
        // (tens of thousands of experts of a few hundred KiB) loses a share of every one to the allocator's
        // granularity - on a 24 GB card about 4.7 GB, enough to fail a plan that fits.
        uint64_t slot_pool = 0;
        for (const q4w_tensor & e : p.tensors) {
            if (e.kind == q4w_kind::raw && e.dev == d && e.experts && e.slots) {
                const q4w_layer & L = p.host.layers[(size_t) e.layer];
                for (q4w_tier t : L.expert_tier) {
                    if (t == q4w_tier::vram) {
                        slot_pool += round_up(e.expert_bytes, k_align);
                    }
                }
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
        // the matrices: the file's bytes, unchanged
        for (q4w_tensor & e : p.tensors) {
            if (e.kind != q4w_kind::raw || e.dev != d) {
                continue;
            }
            if (!e.experts) {
                e.dptr = take(d, e.bytes);
                if (e.hc_i8) {
                    std::vector<uint8_t> packed;
                    pack_hc_f16_to_i8_g64(reinterpret_cast<const uint16_t *>(e.t->data), e.t->ne[1], e.t->ne[0], packed);
                    st.put(e.dptr, packed.data(), packed.size());
                } else {
                    st.put(e.dptr, e.t->data, e.bytes);
                }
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
                if (L.expert_tier[x] == q4w_tier::vram) {
                    e.expert_ptrs[x] = carve(e.expert_bytes);
                    st.put(e.expert_ptrs[x], e.t->data + (uint64_t) x * e.expert_bytes, e.expert_bytes);
                }
            }
            std::vector<uint64_t> table(n_expert, 0);
            for (size_t x = 0; x < n_expert; ++x) {
                table[x] = (uint64_t) (uintptr_t) e.expert_ptrs[x];
            }
            e.dtable = carve(8 * (uint64_t) n_expert);
            st.put(e.dtable, table.data(), 8 * (uint64_t) n_expert);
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
        v.data               = nullptr;
        v.experts            = nullptr;
        if (e->dptr != nullptr) {
            v.data = e->dptr;
        } else if (e->dtable != nullptr) {
            v.experts = static_cast<const uint8_t * const *>(e->dtable);
        }
        v.hc_i8 = e->hc_i8 ? 1u : 0u;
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
        p.dev.layers.push_back(L);
    }
    p.dev.tok_embd  = mat(p.host.tok_embd);
    p.dev.output    = mat(p.host.output);
    p.dev.head_down = mat(p.host.head_down);
    p.dev.head_up   = mat(p.host.head_up);
    p.dev.head_norm = vec(p.host.head_norm);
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
        e.expert_ptrs.clear();
    }
    p.dev      = q4w_views{};
    p.uploaded = false;
}
