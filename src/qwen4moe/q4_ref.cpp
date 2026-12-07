// Project Maya - qwen4moe
//
// FP32 CPU reference forward pass of the Qwen4 MoE model (see q4_ref.h for the model, the API and the numerics).
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT. The comments name the operation of the specification
// that each step reproduces; the code is written for this engine.

#include "q4_ref.h"
#include "q4_exl3.h"

#include "q4_ablate_capture.h"
#include "q4_quant.h"
#include "q4_rope_math.h"
#include "q4_steer.h"
#include "q4_threads.h"
#include "cpu/q4_cpu.h"  // [cpu lane]
#include "cpu/q4_cpu_prof.h"  // [cpu lane] the per-family clock, off unless MAYA_Q4_CPU_PROF is set

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace q4 {

namespace {

using vecf = std::vector<float>;

constexpr float   k_ninf     = -std::numeric_limits<float>::infinity();
constexpr float   k_pi       = 3.14159265358979323846f;
constexpr int32_t k_tok_null = -1;

// ---------------------------------------------------------------------------------------------------------------
// elementary operations, computed as the ggml CPU operators compute them

inline float op_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float op_silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float op_softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }
inline float op_sgn(float x) { return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f); }

// FP32 dot product with eight partial sums (the shape of a SIMD dot product; the order is fixed)
float dot(const float * a, const float * b, int64_t n) {
    float   acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t i      = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

// round one row of n values through the K/V cache type, as llama.cpp's cpy_k / cpy_v / set_rows store them
void round_kv_row(uint32_t type, float * row, int64_t n, std::vector<uint8_t> & scratch) {
    if (type == T_F32) {
        return;
    }
    scratch.resize((size_t) row_bytes(type, n));
    quantize_row(type, row, scratch.data(), n);
    dequantize_row(type, scratch.data(), row, n);
}

// ggml_rms_norm: the mean square in double, then x * (1/sqrt(mean + eps))
void rms_norm_row(const float * x, float * y, int64_t n, float eps) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sum += (double) (x[i] * x[i]);
    }
    const float mean  = (float) (sum / (double) n);
    const float scale = 1.0f / std::sqrt(mean + eps);
    for (int64_t i = 0; i < n; ++i) {
        y[i] = x[i] * scale;
    }
}

// ggml_soft_max_ext with a 0 / -inf mask given as a keep list: x*scale, max, exp, sum in double, times 1/sum
void softmax_inplace(float * x, int64_t n, float scale) {
    float mx = k_ninf;
    for (int64_t i = 0; i < n; ++i) {
        x[i] *= scale;
        mx = std::max(mx, x[i]);
    }
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float e = std::exp(x[i] - mx);
        x[i] = e;
        sum += (double) e;
    }
    const float inv = (float) (1.0 / sum);
    for (int64_t i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// weights

// A 2-D view of a weight: n_out rows of n_in values (ggml ne0 = n_in, ne1 = n_out), one expert slice of a 3-D one.
struct wmat {
    const uint8_t * data  = nullptr;
    uint32_t        type  = T_F32;
    int64_t         n_in  = 0;
    int64_t         n_out = 0;
    uint64_t        rb    = 0;
    // an EXL3 matrix (q4_exl3.h): its tensor and slice, multiplied by exl3_matmul (its rows cannot be decoded alone);
    // an n-gram ring table (T_EXL3_RING) keeps its tensor too, for exl3_ring_row
    const gguf_tensor * x3t   = nullptr;
    int64_t             slice = 0;

    explicit operator bool() const { return data != nullptr; }
    const uint8_t * row(int64_t o) const { return data + (uint64_t) o * rb; }
};

wmat view2d(const gguf_tensor * t, int64_t slice = 0) {
    wmat w;
    if (t == nullptr) {
        return w;
    }
    if (is_exl3_type(t->type) || is_exl3_ring_type(t->type)) {
        w.type  = t->type;
        w.n_in  = t->ne[0];
        w.n_out = t->ne[1];
        w.rb    = row_bytes(t->type, t->ne[0]);
        w.data  = t->data;
        w.x3t   = t;
        w.slice = slice;
        return w;
    }
    if (!quant_can_dequantize(t->type)) {
        throw error("tensor " + t->name + ": type " + type_name(t->type) + " cannot be decoded by the CPU reference");
    }
    w.type  = t->type;
    w.n_in  = t->ne[0];
    w.n_out = t->ne[1];
    w.rb    = row_bytes(t->type, t->ne[0]);
    w.data  = t->data + (uint64_t) slice * (uint64_t) w.n_out * w.rb;
    return w;
}

// every value of a (small) tensor as FP32
vecf load_vec(const gguf_tensor * t) {
    vecf v;
    if (t == nullptr) {
        return v;
    }
    if (!quant_can_dequantize(t->type)) {
        throw error("tensor " + t->name + ": type " + type_name(t->type) + " cannot be decoded by the CPU reference");
    }
    const int64_t  n0 = t->ne[0];
    const int64_t  nr = t->nrows();
    const uint64_t rb = row_bytes(t->type, n0);
    v.resize((size_t) (n0 * nr));
    for (int64_t r = 0; r < nr; ++r) {
        dequantize_row(t->type, t->data + (uint64_t) r * rb, v.data() + r * n0, n0);
    }
    return v;
}

// ref_options.act_round: the activation format of a weight type's dot product (ggml-cpu's vec_dot_type)
enum class act_fmt { f32, bf16, q8_0, q8_1, q8_k };

act_fmt act_fmt_of(uint32_t type) {
    switch (type) {
        case T_BF16:
            return act_fmt::bf16;
        case T_Q4_0: case T_Q5_0: case T_Q8_0: case T_IQ4_NL: case T_MXFP4: case T_NVFP4:
            return act_fmt::q8_0;
        case T_Q4_1: case T_Q5_1:
            return act_fmt::q8_1;
        case T_Q2_K: case T_Q3_K: case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_IQ1_S: case T_IQ1_M:
        case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S: case T_IQ3_XXS: case T_IQ3_S: case T_IQ4_XS:
            return act_fmt::q8_k;
        default:
            return act_fmt::f32;  // F32, F16 and F8_E4M3 dot F32 activations
    }
}

// one row of activations as the dot product sees it after the rounding of its format: Q8_0 / Q8_1 blocks of 32
// with scale amax/127 (FP16) and 127/amax for the rounding, half to even (the x86 quantizers); Q8_K blocks of 256
// with scale 1/(-127/v) for the value v of largest magnitude (FP32); BF16 round to nearest even. For Q8_1, `s_fix`
// (one per block) gets the block's sum term as ggml stores it, FP16(amax/127 * sum q), minus the sum of the rounded
// values, which the dot product of a Q4_1 / Q5_1 weight adds times the block's minimum m.
void round_act(act_fmt f, const float * x, float * y, int64_t n, float * s_fix = nullptr) {
    if (f == act_fmt::bf16) {
        for (int64_t i = 0; i < n; ++i) {
            y[i] = bf16_to_fp32(fp32_to_bf16(x[i]));
        }
        return;
    }
    const int64_t qb = f == act_fmt::q8_k ? 256 : 32;
    for (int64_t b0 = 0; b0 < n; b0 += qb) {
        const int64_t b1   = std::min(n, b0 + qb);
        float         amax = 0.0f, vmax = 0.0f;
        for (int64_t i = b0; i < b1; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) {
                amax = a;
                vmax = x[i];
            }
        }
        float d = 0.0f, id = 0.0f;
        if (f == act_fmt::q8_k) {
            id = amax != 0.0f ? -127.0f / vmax : 0.0f;
            d  = amax != 0.0f ? 1.0f / id : 0.0f;
        } else {
            d  = fp16_to_fp32(fp32_to_fp16(amax / 127.0f));
            id = amax != 0.0f ? 127.0f / amax : 0.0f;
        }
        float sum_q = 0.0f;  // exact: at most 32 x 127
        for (int64_t i = b0; i < b1; ++i) {
            const float q = std::min(127.0f, std::nearbyint(x[i] * id));
            y[i]          = d * q;
            sum_q += q;
        }
        if (s_fix != nullptr) {
            s_fix[b0 / qb] = fp16_to_fp32(fp32_to_fp16(amax / 127.0f * sum_q)) - d * sum_q;
        }
    }
}

// the minimum m of block b of a Q4_1 / Q5_1 row (FP16 after the scale d)
float block_min(const uint8_t * row, int64_t b, uint64_t block_bytes) {
    const uint8_t * p = row + (uint64_t) b * block_bytes + 2;
    return fp16_to_fp32((uint16_t) (p[0] | (p[1] << 8)));
}

struct layer_w {
    bool recr = false;
    bool qsa  = false;
    bool ple  = false;

    // hyper-connections
    vecf hc_attn_norm, hc_ffn_norm;
    wmat hc_attn_up, hc_attn_di, hc_attn_down, hc_attn_inj;
    wmat hc_ffn_up, hc_ffn_di, hc_ffn_down, hc_ffn_inj;

    // full attention
    wmat wq, wk, wv, wo;
    vecf q_norm, k_norm;
    wmat idx_q, idx_k;
    vecf idx_q_norm, idx_k_norm;

    // gated DeltaNet
    wmat qkvz, qkv, z, ba, beta, alpha, ssm_out;
    vecf conv1d, dt, a, ssm_norm;

    // PLE
    wmat ple_key, ple_value;
    vecf     ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
    uint32_t ple_conv1d_type = T_F32;  // its type in the file (a mul_mat in the specification: act_round applies)

    // FFN
    wmat              gate_inp;
    std::vector<wmat> gate_up_e, gate_e, up_e, down_e;
    wmat              shexp_gate_inp, gate_sh, up_sh, down_sh;

    // MTP block
    wmat eh_proj;
    wmat eh_proj_e, eh_proj_h;  // eh_proj in two halves whose outputs add (an EXL3 model's: q4_model.h)
    vecf enorm, hnorm, head_norm;
    wmat head_down, head_up;
};

// ---------------------------------------------------------------------------------------------------------------
// per-sequence state

struct cell {
    int32_t tok = k_tok_null;  // the token, or the PLE stand-in of an embedding row
    int32_t pos = 0;           // t
    int32_t y   = 0;           // M-RoPE y, x of the cell (llama_kv_cell_ext)
    int32_t x   = 0;
};

struct attn_cache {
    int64_t nkv = 0;      // n_head_kv * head_dim of the layer
    bool    qsa = false;  // the layer keeps indexer keys
    vecf    k;            // [n_cells][nkv], normed and rotated
    vecf    v;            // [n_cells][nkv]
    vecf    kraw;         // [n_cells][idx_dim]: the indexer's raw keys (QSA)
    vecf    kpool;        // [n_pools][idx_dim]: the pooled, normed, rotated block keys (QSA)
};

// the cells of one memory (the trunk or the MTP block) and the caches of its attention layers
struct block_mem {
    std::vector<cell>       cells;
    std::vector<attn_cache> attn;

    int32_t pos_max() const { return cells.empty() ? -1 : cells.back().pos; }
};

struct gdn_state {
    vecf conv;  // [conv_dim][d_conv - 1]
    vecf ssm;   // [v_heads][d_state][d_state], transposed as ggml keeps it: M[j*S + i] = S[i][j]
};

struct seq_state {
    block_mem              trunk;
    std::vector<gdn_state> gdn;
    vecf                   ple_conv;  // [hc_dim][ple_hist]
    vecf                   last_h;    // [hc_dim]
    block_mem              mtp;
};

// one micro-batch of one sequence
struct ubatch {
    int64_t                             T      = 0;
    const int32_t *                     tokens = nullptr;
    const float *                       embd   = nullptr;
    std::vector<std::array<int32_t, 4>> pin;    // positions in input order: t, y, x, z
    std::vector<std::array<int32_t, 4>> prope;  // positions per rotary section
    std::vector<int32_t>                tok;    // the token of each cell
    std::vector<int64_t>                out_rows;
};

uint32_t kpool_pad(uint32_t n_pool) {
    const uint32_t p = ((n_pool + 1 + 63) / 64) * 64;
    return std::max<uint32_t>(64u, p);
}

// ---- serialisation helpers

struct writer {
    std::vector<uint8_t> & out;
    void bytes(const void * p, size_t n) {
        const uint8_t * b = (const uint8_t *) p;
        out.insert(out.end(), b, b + n);
    }
    void u32(uint32_t v) { bytes(&v, 4); }
    void u64(uint64_t v) { bytes(&v, 8); }
    void vec(const vecf & v) {
        u64(v.size());
        bytes(v.data(), v.size() * sizeof(float));
    }
};

struct reader {
    const uint8_t * p;
    size_t          n;
    size_t          off = 0;
    void bytes(void * dst, size_t k) {
        if (k > n - off) {
            throw error("sequence state: truncated data");
        }
        if (k != 0) {  // an empty vector's data() may be null: memcpy(nullptr, ..., 0) is undefined
            std::memcpy(dst, p + off, k);
        }
        off += k;
    }
    uint32_t u32() {
        uint32_t v;
        bytes(&v, 4);
        return v;
    }
    uint64_t u64() {
        uint64_t v;
        bytes(&v, 8);
        return v;
    }
    void vec(vecf & v, uint64_t expect) {
        const uint64_t k = u64();
        if (k != expect) {
            throw error("sequence state: a buffer has an unexpected size");
        }
        if (k > (n - off) / sizeof(float)) {  // before the allocation: a cut or damaged record must not ask for it
            throw error("sequence state: truncated data");
        }
        v.resize((size_t) k);
        bytes(v.data(), (size_t) k * sizeof(float));
    }
};

}  // namespace

// ===============================================================================================================

struct ref_engine::impl {
    const model &     m;
    const hparams &   hp;
    ref_options       opt;
    thread_pool       tp;
    const cpu::lane * lane = nullptr;  // [cpu lane] the kernel lane of the products, or nullptr: plain FP32

    // geometry
    int64_t n_embd = 0, hc = 0, hc_dim = 0, n_vocab = 0, n_layer = 0, lr = 0;
    float   eps    = 0.0f;
    int64_t hd     = 0;  // head size
    int64_t kpool  = 0, idx_dim = 0, idx_heads = 0, top_k = 0;
    int64_t S = 0, Hk = 0, Hv = 0, kd = 0, vd = 0, cd = 0, d_conv = 0;
    int64_t ple_heads = 0, ple_hd = 0, ple_ngram = 0, ple_per_gram = 0, ple_kern = 0, ple_hist = 0;
    int32_t ple_eos = 0, ple_embd_tok = k_tok_null;
    bool    sec_zyxt = false;
    bool    mtp_ok   = false;

    // rope
    int64_t n_dims = 0;
    int32_t sec[4] = {0, 0, 0, 0};
    int32_t sect_dims = 0;
    float   freq_scale = 1.0f, ext_factor = 0.0f, attn_factor = 1.0f, theta_scale = 1.0f;
    float   corr_dims[2] = {0.0f, 0.0f};

    // weights
    wmat                 tok_embd, output, head_down, head_up, ple_tab;
    wmat                 mtp_tok_embd, mtp_output;  // the MTP file's own (graph_mtp uses its model's), else the trunk's
    vecf                 head_norm;
    float                ple_scale     = 1.0f;
    bool                 has_ple_scale = false;
    std::vector<layer_w> lw;
    std::vector<int32_t> attn_slot, gdn_slot;  // per trunk layer: index into the caches, or -1
    std::vector<int32_t> slot_layer;           // per attention slot: its trunk layer
    int32_t              n_attn_slots = 0, n_gdn_slots = 0;

    // sequences
    std::vector<std::unique_ptr<seq_state>> seqs;

    // dumps
    ref_dump_fn  dump_fn;
    ref_layer_fn layer_fn;  // set_layer_tap
    int32_t      cur_seq = -1;

    // residual steering (set_steer): [0] the control vector, [1] the refusal direction; empty until set
    steer_table steer[2];

    // forced QSA selection (set_qsa_select)
    ref_qsa_fn qsa_fn;
    // forced expert selection (set_moe_select)
    ref_moe_fn moe_fn;

    impl(const model & mdl, const ref_options & o);

    // ---- helpers
    seq_state &       get(int32_t seq);
    const seq_state & get(int32_t seq) const;
    void              init_state(seq_state & s) const;

    bool dumping() const { return (bool) dump_fn; }
    void dump(const char * name, int il, const float * data, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1,
              int64_t ne3 = 1) const;
    void dump_i(const char * name, int il, const int32_t * data, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) const;

    void matmul(const wmat & w, const float * x, int64_t xs, int64_t T, float * y, int64_t ys);

    void rope_cache(const int32_t p[4], float * cache) const;
    void rope_apply(const float * cache, float * x) const;

    // ---- blocks
    // mixed_name/mixed_il: the name of the mixed output (llama.cpp renames the head mixer's output "result_norm")
    void hc_mix(const float * res, int64_t T, const vecf & w_norm, const wmat & w_down, const wmat & w_up,
                const wmat & w_inj, const wmat & w_di, int il, const char * mixed_name, int mixed_il, float * mixed,
                float * inject);
    void hc_combine(float * res, const float * blk, const float * inject, int64_t T, int il, const char * name) const;
    void ple_layer(int il, seq_state & st, const float * emb, float * res, int64_t T);
    void gdn_layer(int il, gdn_state & g, const float * cur, int64_t T, float * out);
    void attn_layer(int il, block_mem & mem, attn_cache & c, int64_t n0, const ubatch & ub, const float * cur,
                    float * out);
    void ffn_layer(int il, const ubatch & ub, const float * cur, int64_t T, float * out);

    void ple_rows(const block_mem & mem, const ubatch & ub, std::vector<int32_t> & idx) const;
    void head(const float * res_rows, int64_t n_out, const vecf & w_norm, const wmat & w_down, const wmat & w_up,
              const wmat & w_out, int il, float * logits);

    void trunk_ubatch(seq_state & st, const ubatch & ub, float * logits, vecf * h_rows, bool cvec, bool ablate);
    void mtp_ubatch(seq_state & st, const ubatch & ub, const float * h_in, float * logits, float * h_out);

    void truncate_mem(block_mem & mem, int64_t n_keep) const;
    uint64_t fixed_read(const void * data, size_t n_bytes, seq_state * st) const;
};

ref_engine::impl::impl(const model & mdl, const ref_options & o)
    : m(mdl), hp(mdl.hp()), opt(o), tp(o.n_threads) {
    const model_tensors & w = m.w();

    n_embd  = hp.n_embd;
    hc      = hp.hc_mult;
    hc_dim  = hp.hc_dim();
    n_vocab = hp.n_vocab;
    n_layer = hp.n_layer;
    lr      = hp.hc_low_rank;
    eps     = hp.f_norm_rms_eps;
    hd      = hp.head_dim;
    kpool   = hp.kpool;
    idx_dim = hp.indexer_head_size;
    idx_heads = hp.indexer_n_head;
    top_k   = hp.indexer_top_k;
    S       = hp.ssm_d_state;
    Hk      = hp.ssm_n_group;
    Hv      = hp.ssm_dt_rank;
    kd      = hp.gdn_key_dim();
    vd      = hp.gdn_value_dim();
    cd      = hp.gdn_conv_dim();
    d_conv  = hp.ssm_d_conv;

    if (opt.n_ubatch == 0) {
        throw error("ref_engine: n_ubatch must be greater than zero");
    }
    if (opt.kv_type != T_F32 && opt.kv_type != T_F16 && opt.kv_type != T_Q8_0) {
        throw error(std::string("ref_engine: unsupported KV type ") + type_name(opt.kv_type) + ": F32, F16 or Q8_0");
    }
    if (opt.kv_type == T_Q8_0 && (hd % 32 != 0 || (idx_dim > 0 && idx_dim % 32 != 0))) {
        throw error("ref_engine: a Q8_0 KV cache needs head and indexer sizes that are multiples of 32");
    }
    lane = cpu::lane_for_reference(opt.cpu_lane);  // [cpu lane]
    if (hc_dim <= 0 || n_embd <= 0) {
        throw error("ref_engine: empty model");
    }

    if (hp.has_ple()) {
        ple_heads    = hp.ple_n_heads;
        ple_hd       = hp.ple_head_dim;
        ple_ngram    = hp.ple_ngram_size;
        ple_per_gram = hp.ple_heads_per_ngram;
        ple_kern     = hp.ple_conv_kernel;
        ple_hist     = hp.ple_hist();
        ple_eos      = (int32_t) hp.ple_eos_token_id;
        // an embedding row hashes as the image token, or EOS when the file names none (qwen4exp load_arch_hparams)
        ple_embd_tok = hp.ple_image_token_id != 0 ? (int32_t) hp.ple_image_token_id : (int32_t) hp.ple_eos_token_id;
    }

    // rotary sections: input slot per section (llm_graph_input_pos::set_input)
    {
        std::string order = "tyxz";
        m.file().get(hp.arch + ".rope.section_order", order);
        if (order == "zyxt") {
            sec_zyxt = true;
        } else if (order != "tyxz") {
            throw error("ref_engine: unknown rope section order \"" + order + "\"");
        }
    }

    // rope parameters as llama_context resolves them (cparams) and llama_model::get_rope_params passes them
    {
        n_dims = hp.n_rot;
        for (int i = 0; i < 4; ++i) {
            sec[i] = hp.rope_sections[i];
        }
        sect_dims = sec[0] + sec[1] + sec[2] + sec[3];
        if (n_dims <= 0 || n_dims % 2 != 0 || sect_dims <= 0) {
            throw error("ref_engine: the rotary geometry is not usable");
        }
        const float freq_base = hp.rope_freq_base;
        freq_scale = hp.rope_scale_type == rope_scaling::none ? 1.0f : hp.rope_freq_scale;
        ext_factor = hp.yarn_ext_factor >= 0.0f ? hp.yarn_ext_factor
                                                : (hp.rope_scale_type == rope_scaling::yarn ? 1.0f : 0.0f);
        // llama_model::get_yarn_attn_factor (qwen4exp never loads a yarn log multiplier), then the llama_context
        // correction that cancels the mscale ggml applies again when ext_factor != 0
        float af = hp.yarn_attn_factor;
        if (ext_factor != 0.0f) {
            const float factor = 1.0f / freq_scale;
            af = factor <= 1.0f ? 1.0f : (0.1f * q4r_log(factor) + 1.0f);
            af *= 1.0f / (1.0f + 0.1f * q4r_log(factor));
        }
        attn_factor = af * hp.rope_attn_factor;
        theta_scale = q4r_pow(freq_base, -2.0f / (float) n_dims);
        // ggml_rope_yarn_corr_dims with truncation (ggml_rope_multi leaves the no-truncate flag clear)
        const int   n_ctx_orig = (int) (hp.n_ctx_orig_yarn != 0 ? hp.n_ctx_orig_yarn : hp.n_ctx_train);
        const float ln_base    = q4r_log(freq_base);
        auto        corr_dim   = [&](float n_rot) {
            return (float) n_dims * q4r_log((float) n_ctx_orig / (n_rot * 2 * k_pi)) / (2 * ln_base);
        };
        const float start = std::floor(corr_dim(hp.yarn_beta_fast));
        const float end   = std::ceil(corr_dim(hp.yarn_beta_slow));
        corr_dims[0] = std::max(0.0f, start);
        corr_dims[1] = std::min((float) (n_dims - 1), end);
    }

    // weights
    tok_embd  = view2d(w.tok_embd);
    output    = view2d(w.output);
    // graph_mtp gathers from and projects with model.tok_embd and model.output: those of the MTP file when it is a
    // file of its own (the draft model), the trunk's when the block is in the model's file
    mtp_tok_embd = w.mtp_tok_embd ? view2d(w.mtp_tok_embd) : tok_embd;
    mtp_output   = w.mtp_output ? view2d(w.mtp_output) : output;
    head_norm = load_vec(w.hc_head_norm);
    head_down = view2d(w.hc_head_down);
    head_up   = view2d(w.hc_head_up);
    if (hp.has_ple()) {
        ple_tab       = view2d(w.ple_tok_embd);
        has_ple_scale = w.ple_tok_embd_scale != nullptr;
        ple_scale     = w.ple_scale;
    }

    mtp_ok = opt.mtp && m.has_mtp();
    if (opt.mtp && !m.has_mtp()) {
        throw error("ref_engine: MTP was requested, but " + m.mtp_note());
    }

    const uint32_t L_all = mtp_ok ? hp.n_layer_all : hp.n_layer;
    lw.resize(L_all);
    attn_slot.assign(hp.n_layer_all, -1);
    gdn_slot.assign(hp.n_layer_all, -1);
    for (uint32_t il = 0; il < L_all; ++il) {
        const layer_tensors & t = w.layers[il];
        layer_w &             L = lw[il];
        L.recr = hp.is_recr[il] != 0;
        L.ple  = hp.is_ple[il] != 0;
        L.qsa  = !L.recr && hp.is_qsa(il) && t.idx_q_proj != nullptr;

        L.hc_attn_norm = load_vec(t.hc_attn_norm);
        L.hc_attn_up   = view2d(t.hc_attn_up);
        L.hc_attn_di   = view2d(t.hc_attn_down_inject);
        L.hc_attn_down = view2d(t.hc_attn_down);
        L.hc_attn_inj  = view2d(t.hc_attn_inject);
        L.hc_ffn_norm  = load_vec(t.hc_ffn_norm);
        L.hc_ffn_up    = view2d(t.hc_ffn_up);
        L.hc_ffn_di    = view2d(t.hc_ffn_down_inject);
        L.hc_ffn_down  = view2d(t.hc_ffn_down);
        L.hc_ffn_inj   = view2d(t.hc_ffn_inject);

        if (L.recr) {
            if (il >= hp.n_layer) {
                throw error("ref_engine: the MTP block must be a full-attention block");
            }
            L.qkvz     = view2d(t.wqkv_gate);
            L.qkv      = view2d(t.wqkv_lin);
            L.z        = view2d(t.wgate_lin);
            L.ba       = view2d(t.ssm_beta_alpha);
            L.beta     = view2d(t.ssm_beta);
            L.alpha    = view2d(t.ssm_alpha);
            L.ssm_out  = view2d(t.ssm_out);
            L.conv1d   = load_vec(t.ssm_conv1d);
            L.dt       = load_vec(t.ssm_dt);
            L.a        = load_vec(t.ssm_a);
            L.ssm_norm = load_vec(t.ssm_norm);
            gdn_slot[il] = n_gdn_slots++;
        } else {
            if (t.wq == nullptr) {
                // the specification's graph reads attn_q/attn_k/attn_v only (a fused attn_qkv is never read)
                throw error("ref_engine: layer " + std::to_string(il) +
                            " stores a fused attn_qkv, which the qwen4exp graph does not read");
            }
            L.wq     = view2d(t.wq);
            L.wk     = view2d(t.wk);
            L.wv     = view2d(t.wv);
            L.wo     = view2d(t.wo);
            L.q_norm = load_vec(t.attn_q_norm);
            L.k_norm = load_vec(t.attn_k_norm);
            if (L.qsa) {
                L.idx_q      = view2d(t.idx_q_proj);
                L.idx_k      = view2d(t.idx_k_proj);
                L.idx_q_norm = load_vec(t.idx_q_norm);
                L.idx_k_norm = load_vec(t.idx_k_norm);
                if (idx_dim < n_dims) {
                    throw error("ref_engine: the indexer key is shorter than the rotary width");
                }
            }
            if (il < hp.n_layer) {
                attn_slot[il] = n_attn_slots++;
                slot_layer.push_back((int32_t) il);
            }
            if (hp.n_head[il] == 0 || hp.n_head_kv[il] == 0 || hp.n_head[il] % hp.n_head_kv[il] != 0) {
                throw error("ref_engine: layer " + std::to_string(il) + " has an unusable head count");
            }
        }

        if (L.ple) {
            L.ple_key        = view2d(t.ple_key);
            L.ple_value      = view2d(t.ple_value);
            L.ple_norm_key   = load_vec(t.ple_norm_key);
            L.ple_norm_query = load_vec(t.ple_norm_query);
            L.ple_norm_conv  = load_vec(t.ple_norm_conv);
            L.ple_conv1d     = load_vec(t.ple_conv1d);
            L.ple_conv1d_type = t.ple_conv1d != nullptr ? t.ple_conv1d->type : (uint32_t) T_F32;
        }

        L.gate_inp = view2d(t.ffn_gate_inp);
        for (uint32_t e = 0; e < hp.n_expert; ++e) {
            if (t.ffn_gate_up_exps) {
                L.gate_up_e.push_back(view2d(t.ffn_gate_up_exps, e));
            } else {
                L.gate_e.push_back(view2d(t.ffn_gate_exps, e));
                L.up_e.push_back(view2d(t.ffn_up_exps, e));
            }
            L.down_e.push_back(view2d(t.ffn_down_exps, e));
        }
        L.shexp_gate_inp = view2d(t.ffn_gate_inp_shexp);
        L.gate_sh        = view2d(t.ffn_gate_shexp);
        L.up_sh          = view2d(t.ffn_up_shexp);
        L.down_sh        = view2d(t.ffn_down_shexp);

        if (il >= hp.n_layer) {
            L.eh_proj   = view2d(t.nextn_eh_proj);
            L.eh_proj_e = view2d(t.nextn_eh_proj_embd);
            L.eh_proj_h = view2d(t.nextn_eh_proj_hidden);
            L.enorm     = load_vec(t.nextn_enorm);
            L.hnorm     = load_vec(t.nextn_hnorm);
            L.head_norm = load_vec(t.nextn_hc_head_norm);
            L.head_down = view2d(t.nextn_hc_head_down);
            L.head_up   = view2d(t.nextn_hc_head_up);
            if (hp.n_nextn != 1) {
                throw error("ref_engine: the qwen4exp MTP head has a single block");
            }
        }
    }
    if (hp.n_expert_groups > 1 && hp.n_expert / hp.n_expert_groups < 2) {
        throw error("ref_engine: expert groups need at least two experts each");
    }
}

seq_state & ref_engine::impl::get(int32_t seq) {
    if (seq < 0 || (size_t) seq >= seqs.size() || !seqs[seq]) {
        throw error("ref_engine: no sequence " + std::to_string(seq));
    }
    return *seqs[seq];
}

const seq_state & ref_engine::impl::get(int32_t seq) const {
    if (seq < 0 || (size_t) seq >= seqs.size() || !seqs[seq]) {
        throw error("ref_engine: no sequence " + std::to_string(seq));
    }
    return *seqs[seq];
}

void ref_engine::impl::init_state(seq_state & s) const {
    auto blank = [&](int64_t il) {
        attn_cache c;
        c.nkv = hd * (int64_t) hp.n_head_kv[(size_t) il];
        c.qsa = lw[(size_t) il].qsa;
        return c;
    };
    s.trunk.cells.clear();
    s.trunk.attn.clear();
    for (int32_t sl = 0; sl < n_attn_slots; ++sl) {
        s.trunk.attn.push_back(blank(slot_layer[(size_t) sl]));
    }
    s.gdn.assign(n_gdn_slots, gdn_state{});
    for (auto & g : s.gdn) {
        g.conv.assign((size_t) (cd * (d_conv - 1)), 0.0f);
        g.ssm.assign((size_t) (Hv * S * S), 0.0f);
    }
    s.ple_conv.assign((size_t) (hc_dim * ple_hist), 0.0f);
    s.last_h.assign((size_t) hc_dim, 0.0f);
    s.mtp.cells.clear();
    s.mtp.attn.clear();
    if (mtp_ok) {
        s.mtp.attn.push_back(blank(n_layer));
    }
}

void ref_engine::impl::dump(const char * name, int il, const float * data, int64_t ne0, int64_t ne1, int64_t ne2,
                            int64_t ne3) const {
    if (!dump_fn) {
        return;
    }
    char buf[160];
    if (il >= 0) {
        std::snprintf(buf, sizeof(buf), "%s-%d", name, il);
    } else {
        std::snprintf(buf, sizeof(buf), "%s", name);
    }
    ref_tensor t;
    t.name  = buf;
    t.data  = data;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    t.ne[3] = ne3;
    t.seq   = cur_seq;
    dump_fn(t);
}

void ref_engine::impl::dump_i(const char * name, int il, const int32_t * data, int64_t ne0, int64_t ne1,
                              int64_t ne2) const {
    if (!dump_fn) {
        return;
    }
    vecf f((size_t) (ne0 * ne1 * ne2));
    for (size_t i = 0; i < f.size(); ++i) {
        f[i] = (float) data[i];
    }
    dump(name, il, f.data(), ne0, ne1, ne2);
}

// y[t*ys + o] = row o of w . x[t*xs ...]: split over output rows; each output is one dot product in a fixed order
void ref_engine::impl::matmul(const wmat & w, const float * x, int64_t xs, int64_t T, float * y, int64_t ys) {
    if (T <= 0 || w.n_out <= 0) {
        return;
    }
    if (w.x3t != nullptr) {  // EXL3 (q4_exl3.h): the output tiles spread over the pool
        // the kernel lane's vector level for the products (none: the scalar path, as the plain FP32 one)
        exl3_matmul_parts(*w.x3t, w.slice, x, xs, T, y, ys,
                          [this](int64_t n, const std::function<void(int64_t, int64_t)> & fn) { tp.parallel_for(n, fn); },
                          lane != nullptr ? (int) lane->level : 0);
        return;
    }
    if (lane != nullptr) {  // [cpu lane]
        cpu::matmul(*lane, &tp, cpu::wmat_view{w.data, w.type, w.n_in, w.n_out, (size_t) w.rb}, x, xs, T, y, ys);
        return;
    }
    const int64_t n_in      = w.n_in;
    const int64_t min_chunk = std::max<int64_t>(1, 65536 / std::max<int64_t>(1, n_in * T));
    const act_fmt af        = opt.act_round ? act_fmt_of(w.type) : act_fmt::f32;
    const bool    has_min   = af == act_fmt::q8_1;  // Q4_1 / Q5_1: blocks of 32 with a minimum
    const int64_t n_blk     = (n_in + 31) / 32;
    vecf          xr, s_fix;
    if (af != act_fmt::f32) {
        xr.resize((size_t) (T * n_in));
        s_fix.resize(has_min ? (size_t) (T * n_blk) : 0);
        for (int64_t t = 0; t < T; ++t) {
            round_act(af, x + t * xs, xr.data() + t * n_in, n_in, has_min ? s_fix.data() + t * n_blk : nullptr);
        }
        x  = xr.data();
        xs = n_in;
    }
    const uint64_t blk_bytes = has_min ? w.rb / (uint64_t) n_blk : 0;
    tp.parallel_for(w.n_out, [&](int64_t o0, int64_t o1) {
        constexpr int64_t RB = 16;  // rows decoded together
        constexpr int64_t TB = 32;  // tokens per tile
        vecf              buf;
        const float *     rows[RB];
        for (int64_t ob = o0; ob < o1; ob += RB) {
            const int64_t oe = std::min(o1, ob + RB);
            if (w.type == T_F32) {
                for (int64_t o = ob; o < oe; ++o) {
                    rows[o - ob] = (const float *) w.row(o);
                }
            } else {
                buf.resize((size_t) ((oe - ob) * n_in));
                for (int64_t o = ob; o < oe; ++o) {
                    dequantize_row(w.type, w.row(o), buf.data() + (o - ob) * n_in, n_in);
                    rows[o - ob] = buf.data() + (o - ob) * n_in;
                }
            }
            for (int64_t t0 = 0; t0 < T; t0 += TB) {
                const int64_t t1 = std::min(T, t0 + TB);
                for (int64_t o = ob; o < oe; ++o) {
                    const float * r = rows[o - ob];
                    for (int64_t t = t0; t < t1; ++t) {
                        y[t * ys + o] = dot(r, x + t * xs, n_in);
                    }
                    if (has_min) {  // the Q8_1 sum term, as ggml's Q4_1 / Q5_1 dot product uses it
                        for (int64_t t = t0; t < t1; ++t) {
                            float fix = 0.0f;
                            for (int64_t b = 0; b < n_blk; ++b) {
                                fix += block_min(w.row(o), b, blk_bytes) * s_fix[(size_t) (t * n_blk + b)];
                            }
                            y[t * ys + o] += fix;
                        }
                    }
                }
            }
        }
    }, min_chunk);
}

// ggml_mrope_cache_init (interleaved M-RoPE) with rope_yarn: cos/sin of every rotated pair
void ref_engine::impl::rope_cache(const int32_t p[4], float * cache) const {
    float th_t = (float) p[0];
    float th_h = (float) p[1];
    float th_w = (float) p[2];
    float th_e = (float) p[3];
    for (int64_t i0 = 0; i0 < n_dims; i0 += 2) {
        const int sector = (int) ((i0 / 2) % sect_dims);
        float     theta;
        if (sector % 3 == 1 && sector < 3 * sec[1]) {
            theta = th_h;
        } else if (sector % 3 == 2 && sector < 3 * sec[2]) {
            theta = th_w;
        } else if (sector % 3 == 0 && sector < 3 * sec[0]) {
            theta = th_t;
        } else {
            theta = th_e;
        }
        // rope_yarn
        const float theta_extrap = theta;
        const float theta_interp = freq_scale * theta_extrap;
        float       th           = theta_interp;
        float       mscale       = attn_factor;
        if (ext_factor != 0.0f) {
            const int   ii   = (int) i0;
            const float y    = ((float) (ii / 2) - corr_dims[0]) / std::max(0.001f, corr_dims[1] - corr_dims[0]);
            const float ramp = 1 - std::min(1.0f, std::max(0.0f, y));
            const float mix  = ramp * ext_factor;
            th = theta_interp * (1 - mix) + theta_extrap * mix;
            mscale *= 1.0f + 0.1f * q4r_log(1.0f / freq_scale);
        }
        cache[i0 + 0] = q4r_cos(th) * mscale;
        cache[i0 + 1] = q4r_sin(th) * mscale;

        th_t *= theta_scale;
        th_w *= theta_scale;
        th_h *= theta_scale;
        th_e *= theta_scale;
    }
}

// rotate_pairs for (I)M-RoPE: pairs (i, i + n_dims/2); the dimensions past n_dims are left as they are
void ref_engine::impl::rope_apply(const float * cache, float * x) const {
    const int64_t half = n_dims / 2;
    for (int64_t ic = 0; ic < half; ++ic) {
        const float c  = cache[2 * ic + 0];
        const float s  = cache[2 * ic + 1];
        const float x0 = x[ic];
        const float x1 = x[ic + half];
        x[ic]        = x0 * c - x1 * s;
        x[ic + half] = x0 * s + x1 * c;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// hyper-connections (build_hc_mix, build_hc_combine)

void ref_engine::impl::hc_mix(const float * res, int64_t T, const vecf & w_norm, const wmat & w_down, const wmat & w_up,
                              const wmat & w_inj, const wmat & w_di, int il, const char * mixed_name, int mixed_il,
                              float * mixed, float * inject) {
    const float inv_hc = 1.0f / (float) hc;

    // grouped RMSNorm: over each stream, then the [n_embd, hc] gamma
    vecf xn((size_t) (T * hc_dim));
    tp.parallel_for(T * hc, [&](int64_t b, int64_t e) {
        for (int64_t r = b; r < e; ++r) {
            const int64_t s = r % hc;
            float *       y = xn.data() + r * n_embd;
            rms_norm_row(res + r * n_embd, y, n_embd, eps);
            const float * g = w_norm.data() + s * n_embd;
            for (int64_t i = 0; i < n_embd; ++i) {
                y[i] = y[i] * g[i];
            }
        }
    }, 16);
    dump("hc_norm", il, xn.data(), hc_dim, T);

    vecf lo;
    int64_t n_lo = 0;
    if (w_di) {
        // one product for both: the down rows, then the inject rows, all scaled by 1/hc
        const int64_t n_rows = w_di.n_out;
        n_lo = n_rows - hc;
        vecf li((size_t) (T * n_rows));
        matmul(w_di, xn.data(), hc_dim, T, li.data(), n_rows);
        for (auto & v : li) {
            v = v * inv_hc;
        }
        lo.resize((size_t) (T * n_lo));
        for (int64_t t = 0; t < T; ++t) {
            std::copy(li.begin() + t * n_rows, li.begin() + t * n_rows + n_lo, lo.begin() + t * n_lo);
            if (inject) {
                std::copy(li.begin() + t * n_rows + n_lo, li.begin() + (t + 1) * n_rows, inject + t * hc);
            }
        }
        if (inject) {
            dump("hc_inject", il, inject, hc, T);
        }
    } else {
        n_lo = w_down.n_out;
        lo.resize((size_t) (T * n_lo));
        matmul(w_down, xn.data(), hc_dim, T, lo.data(), n_lo);
        for (auto & v : lo) {
            v = v * inv_hc;
        }
    }
    for (auto & v : lo) {
        v = op_silu(v);
    }

    vecf gate((size_t) (T * hc_dim));
    matmul(w_up, lo.data(), n_lo, T, gate.data(), hc_dim);
    dump("hc_gate", il, gate.data(), hc_dim, T);

    // sigmoid-gated mean over the streams (ggml_dsv4_hc_pre_gated: the sum over streams, then the 1/hc scale). One
    // output element per iteration, summed over the streams in the same order as before: the values do not depend on
    // how the rows are cut, and the loop is the hot part of the prompt step on the CPU (hc_dim x hc exponentials per
    // token, 2 x n_layer calls per pass); at one token it is small enough that the pool's handoff costs what it saves.
    // [cpu lane] this loop and the GDN's SwiGLU below moved onto the pool outside the dispatch hook; section 15 of
    // docs/qwen4moe/CPU_LANE.md says so.
    tp.parallel_for(T * n_embd, [&](int64_t b, int64_t e) {
        for (int64_t q = b; q < e; ++q) {
            const int64_t t   = q / n_embd;
            const int64_t i   = q % n_embd;
            float         sum = 0.0f;
            for (int64_t s = 0; s < hc; ++s) {
                const int64_t k = t * hc_dim + s * n_embd + i;
                sum += xn[k] * op_sigmoid(gate[k]);
            }
            mixed[t * n_embd + i] = inv_hc * sum;
        }
    }, 64);
    dump(mixed_name, mixed_il, mixed, n_embd, T);

    if (!w_di && w_inj && inject) {
        matmul(w_inj, xn.data(), hc_dim, T, inject, hc);
        for (int64_t k = 0; k < T * hc; ++k) {
            inject[k] = inject[k] * inv_hc;
        }
        dump("hc_inject", il, inject, hc, T);
    }
}

void ref_engine::impl::hc_combine(float * res, const float * blk, const float * inject, int64_t T, int il,
                                  const char * name) const {
    // every stream adds the block output scaled by 2*sigmoid(inject): a zero injection is a plain residual add
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t s = 0; s < hc; ++s) {
            float w = op_sigmoid(inject[t * hc + s]);
            w       = w * 2.0f;
            float *       r = res + t * hc_dim + s * n_embd;
            const float * b = blk + t * n_embd;
            for (int64_t i = 0; i < n_embd; ++i) {
                r[i] = b[i] * w + r[i];
            }
        }
    }
    dump(name, il, res, n_embd, hc, T);
}

// ---------------------------------------------------------------------------------------------------------------
// PLE n-gram hash embedding (llm_graph_input_qwen4exp_ple::set_input, llama_kv_cache::get_prev_tokens, build_ple)

void ref_engine::impl::ple_rows(const block_mem & mem, const ubatch & ub, std::vector<int32_t> & idx) const {
    const int64_t T        = ub.T;
    const bool    by_order = ub.embd != nullptr;  // an embedding micro-batch resolves predecessors by its order
    const auto &  cells    = mem.cells;           // already holds this micro-batch

    // the token of the cell at the largest position <= p (the latest such cell), or none
    auto tok_le = [&](int32_t p) -> int32_t {
        auto it = std::upper_bound(cells.begin(), cells.end(), p, [](int32_t v, const cell & c) { return v < c.pos; });
        if (it == cells.begin()) {
            return k_tok_null;
        }
        return (it - 1)->tok;
    };

    idx.assign((size_t) (T * ple_heads), 0);
    std::vector<int64_t> ctx((size_t) ple_ngram);
    for (int64_t i = 0; i < T; ++i) {
        ctx[0]   = ub.tok[i];
        bool cut = false;
        for (int64_t s = 1; s < ple_ngram; ++s) {
            int32_t t = k_tok_null;
            if (!cut) {
                int64_t p;
                if (by_order) {
                    const int64_t k = i - s;
                    p = k >= 0 ? ub.pin[k][0] : ub.pin[0][0] + k;
                } else {
                    p = (int64_t) ub.pin[i][0] - s;
                }
                if (p >= 0) {
                    t = tok_le((int32_t) p);
                }
            }
            // an EOS or a missing predecessor ends the window: it and everything before read as EOS
            cut    = cut || t < 0 || t == ple_eos;
            ctx[s] = cut ? ple_eos : t;
        }
        for (int64_t n = 2; n <= ple_ngram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hp.ple_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hp.ple_multipliers[j];
            }
            const int64_t base = (n - 2) * ple_per_gram;
            for (int64_t g = 0; g < ple_per_gram; ++g) {
                const int64_t h = base + g;
                idx[i * ple_heads + h] =
                    (int32_t) (mixed % (uint64_t) hp.ple_head_vocab_sizes[h] + (uint64_t) hp.ple_head_offsets[h]);
            }
        }
    }
}

void ref_engine::impl::ple_layer(int il, seq_state & st, const float * emb, float * res, int64_t T) {
    const layer_w & L = lw[il];

    vecf key((size_t) (T * hc_dim)), value((size_t) (T * n_embd));
    matmul(L.ple_key, emb, n_embd, T, key.data(), hc_dim);
    matmul(L.ple_value, emb, n_embd, T, value.data(), n_embd);

    // grouped RMSNorm over each stream with a [n_embd, hc] weight
    auto grouped_norm = [&](const float * x, const vecf & w, float * y) {
        for (int64_t r = 0; r < T * hc; ++r) {
            rms_norm_row(x + r * n_embd, y + r * n_embd, n_embd, eps);
            const float * g = w.data() + (r % hc) * n_embd;
            for (int64_t i = 0; i < n_embd; ++i) {
                y[r * n_embd + i] = y[r * n_embd + i] * g[i];
            }
        }
    };
    vecf keyn((size_t) (T * hc_dim)), query((size_t) (T * hc_dim));
    grouped_norm(key.data(), L.ple_norm_key, keyn.data());
    grouped_norm(res, L.ple_norm_query, query.data());

    // per-stream dot product (ggml_sum_rows in double), 1/sqrt(n_embd), signed square root, sigmoid
    vecf gate((size_t) (T * hc));
    const float inv_sqrt_e = 1.0f / std::sqrt((float) n_embd);
    for (int64_t r = 0; r < T * hc; ++r) {
        double sum = 0.0;
        for (int64_t i = 0; i < n_embd; ++i) {
            sum += (double) (keyn[r * n_embd + i] * query[r * n_embd + i]);
        }
        float       s   = (float) sum;
        s               = s * inv_sqrt_e;
        const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
        gate[r]         = op_sigmoid(op_sgn(s) * mag);
    }
    dump("ple_gate", il, gate.data(), 1, hc, T);

    vecf gated((size_t) (T * hc_dim));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t s = 0; s < hc; ++s) {
            for (int64_t i = 0; i < n_embd; ++i) {
                gated[t * hc_dim + s * n_embd + i] = value[t * n_embd + i] * gate[t * hc + s];
            }
        }
    }
    dump("ple_gated_value", il, gated.data(), n_embd, hc, T);

    vecf normalized((size_t) (T * hc_dim));
    grouped_norm(gated.data(), L.ple_norm_conv, normalized.data());

    // depthwise causal convolution dilated by the n-gram size over [history | this micro-batch]
    dump("conv_state_at", il, st.ple_conv.data(), ple_hist, hc_dim, 1);
    vecf          conv((size_t) (T * hc_dim));
    const int64_t dil = ple_ngram;
    // the specification's im2col + mul_mat: with act_round, each window of ple_kern inputs is rounded as a row
    const act_fmt caf = opt.act_round ? act_fmt_of(L.ple_conv1d_type) : act_fmt::f32;
    tp.parallel_for(hc_dim, [&](int64_t c0, int64_t c1) {
        vecf padded((size_t) (ple_hist + T)), win((size_t) ple_kern);
        for (int64_t c = c0; c < c1; ++c) {
            float * hist = st.ple_conv.data() + c * ple_hist;
            for (int64_t j = 0; j < ple_hist; ++j) {
                padded[j] = hist[j];
            }
            for (int64_t t = 0; t < T; ++t) {
                padded[ple_hist + t] = normalized[t * hc_dim + c];
            }
            const float * w = L.ple_conv1d.data() + c * ple_kern;
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t k = 0; k < ple_kern; ++k) {
                    win[(size_t) k] = padded[t + k * dil];
                }
                if (caf != act_fmt::f32) {
                    round_act(caf, win.data(), win.data(), ple_kern);
                }
                float sum = 0.0f;
                for (int64_t k = 0; k < ple_kern; ++k) {
                    sum += w[k] * win[(size_t) k];
                }
                conv[t * hc_dim + c] = op_silu(sum);
            }
            for (int64_t j = 0; j < ple_hist; ++j) {
                hist[j] = padded[T + j];
            }
        }
    }, 8);
    dump("ple_conv_out", il, conv.data(), n_embd, hc, T);

    for (int64_t k = 0; k < T * hc_dim; ++k) {
        res[k] = res[k] + (gated[k] + conv[k]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// gated DeltaNet (build_layer_attn_linear, ggml_ssm_conv, ggml_gated_delta_net)

void ref_engine::impl::gdn_layer(int il, gdn_state & g, const float * cur, int64_t T, float * out) {
    const layer_w & L = lw[il];

    vecf qkv((size_t) (T * cd)), z((size_t) (T * vd));
    if (L.qkvz) {
        vecf qz((size_t) (T * (cd + vd)));
        matmul(L.qkvz, cur, n_embd, T, qz.data(), cd + vd);
        dump("linear_attn_qkvz", il, qz.data(), cd + vd, T);
        for (int64_t t = 0; t < T; ++t) {
            std::copy(qz.begin() + t * (cd + vd), qz.begin() + t * (cd + vd) + cd, qkv.begin() + t * cd);
            std::copy(qz.begin() + t * (cd + vd) + cd, qz.begin() + (t + 1) * (cd + vd), z.begin() + t * vd);
        }
        dump("linear_attn_qkv_mixed", il, qkv.data(), cd, T, 1);
        dump("z", il, z.data(), vd, T);
    } else {
        matmul(L.qkv, cur, n_embd, T, qkv.data(), cd);
        dump("linear_attn_qkv_mixed", il, qkv.data(), cd, T, 1);
        matmul(L.z, cur, n_embd, T, z.data(), vd);
        dump("z", il, z.data(), vd, T);
    }

    vecf beta((size_t) (T * Hv)), alpha((size_t) (T * Hv));
    if (L.ba) {
        vecf ba((size_t) (T * 2 * Hv));
        matmul(L.ba, cur, n_embd, T, ba.data(), 2 * Hv);
        dump("beta_alpha", il, ba.data(), 2 * Hv, T);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t h = 0; h < Hv; ++h) {
                beta[t * Hv + h]  = ba[t * 2 * Hv + h];
                alpha[t * Hv + h] = ba[t * 2 * Hv + Hv + h];
            }
        }
    } else {
        matmul(L.beta, cur, n_embd, T, beta.data(), Hv);
        matmul(L.alpha, cur, n_embd, T, alpha.data(), Hv);
    }
    dump("beta", il, beta.data(), 1, Hv, T, 1);
    dump("alpha", il, alpha.data(), Hv, T, 1);

    for (auto & b : beta) {
        b = op_sigmoid(b);
    }
    dump("beta_sigmoid", il, beta.data(), 1, Hv, T, 1);

    vecf gk((size_t) (T * Hv));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < Hv; ++h) {
            gk[t * Hv + h] = op_softplus(alpha[t * Hv + h] + L.dt[h]);
        }
    }
    dump("a_softplus", il, gk.data(), Hv, T, 1);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < Hv; ++h) {
            gk[t * Hv + h] = gk[t * Hv + h] * L.a[h];
        }
    }
    dump("gate", il, gk.data(), Hv, T, 1);

    // causal depthwise convolution over [state | this micro-batch]; the state keeps the last d_conv - 1 inputs
    const int64_t K1 = d_conv - 1;
    dump("conv_state_at", il, g.conv.data(), K1, cd, 1);
    dump("state_predelta", il, g.ssm.data(), S, S, Hv, 1);
    vecf conv((size_t) (T * cd));
    tp.parallel_for(cd, [&](int64_t c0, int64_t c1) {
        vecf win((size_t) (K1 + T));
        for (int64_t c = c0; c < c1; ++c) {
            float * st = g.conv.data() + c * K1;
            for (int64_t j = 0; j < K1; ++j) {
                win[j] = st[j];
            }
            for (int64_t t = 0; t < T; ++t) {
                win[K1 + t] = qkv[t * cd + c];
            }
            const float * w = L.conv1d.data() + c * d_conv;
            for (int64_t t = 0; t < T; ++t) {
                float sum = 0.0f;
                for (int64_t i = 0; i < d_conv; ++i) {
                    sum += win[t + i] * w[i];
                }
                conv[t * cd + c] = sum;
            }
            for (int64_t j = 0; j < K1; ++j) {
                st[j] = win[T + j];
            }
        }
    }, 16);
    dump("conv_output_raw", il, conv.data(), cd, T, 1);
    tp.parallel_for(T * cd, [&](int64_t b, int64_t e) {  // [cpu lane] the GDN's SwiGLU on the pool
        for (int64_t i = b; i < e; ++i) {
            conv[(size_t) i] = op_silu(conv[(size_t) i]);
        }
    }, 1024);
    dump("conv_output_silu", il, conv.data(), cd, T, 1);

    vecf q((size_t) (T * kd)), k((size_t) (T * kd)), v((size_t) (T * vd));
    for (int64_t t = 0; t < T; ++t) {
        std::copy(conv.begin() + t * cd, conv.begin() + t * cd + kd, q.begin() + t * kd);
        std::copy(conv.begin() + t * cd + kd, conv.begin() + t * cd + 2 * kd, k.begin() + t * kd);
        std::copy(conv.begin() + t * cd + 2 * kd, conv.begin() + (t + 1) * cd, v.begin() + t * vd);
    }
    dump("q_conv", il, q.data(), S, Hk, T, 1);
    dump("k_conv", il, k.data(), S, Hk, T, 1);
    dump("v_conv", il, v.data(), S, Hv, T, 1);

    // L2 norm per head: rms_norm with eps/n, times 1/sqrt(n) (build_gdn_l2_norm)
    {
        const float n_f   = (float) S;
        const float eps_n = eps / n_f;
        const float isq   = 1.0f / std::sqrt(n_f);
        for (int64_t r = 0; r < T * Hk; ++r) {
            rms_norm_row(q.data() + r * S, q.data() + r * S, S, eps_n);
            rms_norm_row(k.data() + r * S, k.data() + r * S, S, eps_n);
            for (int64_t i = 0; i < S; ++i) {
                q[r * S + i] = q[r * S + i] * isq;
                k[r * S + i] = k[r * S + i] * isq;
            }
        }
    }
    dump("q_conv_predelta", il, q.data(), S, Hk, T, 1);
    dump("k_conv_predelta", il, k.data(), S, Hk, T, 1);
    dump("v_conv_predelta", il, v.data(), S, Hv, T, 1);

    // the delta rule, token by token, per value head; key head = value head % key heads
    vecf        o((size_t) (T * vd));
    const float scale = 1.0f / std::sqrt((float) S);
    tp.parallel_for(Hv, [&](int64_t h0, int64_t h1) {
        vecf delta((size_t) S);
        for (int64_t h = h0; h < h1; ++h) {
            float *       M  = g.ssm.data() + h * S * S;
            const int64_t kh = h % Hk;
            for (int64_t t = 0; t < T; ++t) {
                const float * qt = q.data() + t * kd + kh * S;
                const float * kt = k.data() + t * kd + kh * S;
                const float * vt = v.data() + t * vd + h * S;
                const float   b  = beta[t * Hv + h];
                const float   eg = std::exp(gk[t * Hv + h]);
                for (int64_t i = 0; i < S * S; ++i) {
                    M[i] *= eg;
                }
                for (int64_t j = 0; j < S; ++j) {
                    const float sum = dot(M + j * S, kt, S);
                    delta[j] = (vt[j] - sum) * b;
                }
                for (int64_t j = 0; j < S; ++j) {
                    float *     row = M + j * S;
                    const float dj  = delta[j];
                    for (int64_t i = 0; i < S; ++i) {
                        row[i] += kt[i] * dj;
                    }
                }
                float * ot = o.data() + t * vd + h * S;
                for (int64_t j = 0; j < S; ++j) {
                    ot[j] = dot(M + j * S, qt, S) * scale;
                }
            }
        }
    });
    dump("attn_output", il, o.data(), S, Hv, T, 1);
    dump("new_state", il, g.ssm.data(), S, S, Hv, 1);

    // gated RMSNorm per head with a sigmoid output gate (build_norm_gated)
    vecf nrm((size_t) (T * vd));
    for (int64_t r = 0; r < T * Hv; ++r) {
        rms_norm_row(o.data() + r * S, nrm.data() + r * S, S, eps);
    }
    dump("norm", il, nrm.data(), S, Hv, T, 1);
    vecf fo((size_t) (T * vd));
    for (int64_t r = 0; r < T * Hv; ++r) {
        for (int64_t i = 0; i < S; ++i) {
            const float nw = nrm[r * S + i] * L.ssm_norm[i];
            fo[r * S + i]  = nw * op_sigmoid(z[r * S + i]);
        }
    }
    dump("final_output", il, fo.data(), vd, T);

    matmul(L.ssm_out, fo.data(), vd, T, out, n_embd);
    dump("linear_attn_out", il, out, n_embd, T);
}

// ---------------------------------------------------------------------------------------------------------------
// full attention: QSA (build_qsa_sel, llama_memory_hybrid_idx k-pools) or dense causal (build_layer_attn)

void ref_engine::impl::attn_layer(int il, block_mem & mem, attn_cache & c, int64_t n0, const ubatch & ub,
                                  const float * cur, float * out) {
    const layer_w & L       = lw[il];
    const int64_t   T       = ub.T;
    const int64_t   n_head  = hp.n_head[il];
    const int64_t   n_kv_h  = hp.n_head_kv[il];
    const int64_t   nq      = hd * n_head;
    const int64_t   nkv     = hd * n_kv_h;
    const int64_t   n_cells = n0 + T;
    const auto &    cells   = mem.cells;

    // the cells each query attends to, ascending
    std::vector<std::vector<int32_t>> keep((size_t) T);

    vecf cache_buf((size_t) n_dims);

    if (L.qsa) {
        // raw indexer keys of this micro-batch, cached per cell
        vecf kraw((size_t) (T * idx_dim));
        matmul(L.idx_k, cur, n_embd, T, kraw.data(), idx_dim);
        dump("indexer_k_raw", il, kraw.data(), idx_dim, T);
        c.kraw.resize((size_t) (n_cells * idx_dim));
        if (opt.kv_type != T_F32) {
            std::vector<uint8_t> rbuf;
            for (int64_t t = 0; t < T; ++t) {
                round_kv_row(opt.kv_type, kraw.data() + t * idx_dim, idx_dim, rbuf);
            }
        }
        std::copy(kraw.begin(), kraw.end(), c.kraw.begin() + n0 * idx_dim);

        // blocks of kpool consecutive cells in sequence order; the ones completed in this micro-batch are pooled
        const int64_t n_pools = n_cells / kpool;
        const int64_t n_old   = (int64_t) (c.kpool.size() / (size_t) idx_dim);
        const int64_t n_new   = std::max<int64_t>(0, n_pools - n_old);
        c.kpool.resize((size_t) (n_pools * idx_dim));
        if (n_new > 0) {
            vecf          pn((size_t) (n_new * idx_dim)), nrm((size_t) (n_new * idx_dim));
            const float   inv_kp = 1.0f / (float) kpool;
            for (int64_t b = 0; b < n_new; ++b) {
                const int64_t j0  = (n_old + b) * kpool;
                float *       acc = pn.data() + b * idx_dim;
                for (int64_t i = 0; i < idx_dim; ++i) {
                    acc[i] = c.kraw[j0 * idx_dim + i];
                }
                for (int64_t mbr = 1; mbr < kpool; ++mbr) {
                    for (int64_t i = 0; i < idx_dim; ++i) {
                        acc[i] = acc[i] + c.kraw[(j0 + mbr) * idx_dim + i];
                    }
                }
                for (int64_t i = 0; i < idx_dim; ++i) {
                    acc[i] = acc[i] * inv_kp;
                }
                rms_norm_row(acc, nrm.data() + b * idx_dim, idx_dim, eps);
            }
            dump("norm", il, nrm.data(), idx_dim, n_new);
            for (int64_t b = 0; b < n_new; ++b) {
                float * y = pn.data() + b * idx_dim;
                for (int64_t i = 0; i < idx_dim; ++i) {
                    y[i] = nrm[b * idx_dim + i] * L.idx_k_norm[i];
                }
                // rotated to the first member's position: [t, y, x, t] of its cell
                const cell &  c0   = cells[(size_t) ((n_old + b) * kpool)];
                const int32_t p[4] = {c0.pos, c0.y, c0.x, c0.pos};
                rope_cache(p, cache_buf.data());
                rope_apply(cache_buf.data(), y);
            }
            dump("indexer_pool_k_new", il, pn.data(), idx_dim, n_new);
            if (opt.kv_type != T_F32) {
                std::vector<uint8_t> rbuf;
                for (int64_t b = 0; b < n_new; ++b) {
                    round_kv_row(opt.kv_type, pn.data() + b * idx_dim, idx_dim, rbuf);
                }
            }
            std::copy(pn.begin(), pn.end(), c.kpool.begin() + n_old * idx_dim);
        }
        dump("indexer_k", il, c.kpool.data(), idx_dim, 1, n_pools);

        // indexer queries: per-head RMSNorm, rotated to the token's position
        vecf qi((size_t) (T * idx_heads * idx_dim));
        matmul(L.idx_q, cur, n_embd, T, qi.data(), idx_heads * idx_dim);
        vecf qn(qi.size());
        for (int64_t r = 0; r < T * idx_heads; ++r) {
            rms_norm_row(qi.data() + r * idx_dim, qn.data() + r * idx_dim, idx_dim, eps);
        }
        dump("norm", il, qn.data(), idx_dim, idx_heads, T);
        for (int64_t t = 0; t < T; ++t) {
            rope_cache(ub.prope[t].data(), cache_buf.data());
            for (int64_t h = 0; h < idx_heads; ++h) {
                float * y = qn.data() + (t * idx_heads + h) * idx_dim;
                for (int64_t i = 0; i < idx_dim; ++i) {
                    y[i] = y[i] * L.idx_q_norm[i];
                }
                rope_apply(cache_buf.data(), y);
            }
        }
        dump("indexer_q", il, qn.data(), idx_dim, idx_heads, T);

        // scores of the pools a token sees (its own complete blocks up to its rank), -inf elsewhere, laid out as
        // llama.cpp lays out one sequence: [pools | padding] of width kpool_pad(n_pools)
        const int64_t n_pool = kpool_pad((uint32_t) n_pools);
        const int64_t n_top  = std::min<int64_t>(n_pool, top_k / kpool);
        const float   wgt    = 1.0f / std::sqrt((float) idx_dim);
        vecf                 score((size_t) (T * n_pool), k_ninf);
        std::vector<int32_t> topk((size_t) (T * n_top));
        tp.parallel_for(T, [&](int64_t t0, int64_t t1) {
            std::vector<int32_t> ord((size_t) n_pool);
            for (int64_t t = t0; t < t1; ++t) {
                const int64_t rank = n0 + t;
                const int64_t nv   = std::min<int64_t>(n_pools, (rank + 1) / kpool);
                float *       row  = score.data() + t * n_pool;
                for (int64_t pl = 0; pl < nv; ++pl) {
                    const float * kp = c.kpool.data() + pl * idx_dim;
                    float         s  = 0.0f;
                    for (int64_t h = 0; h < idx_heads; ++h) {
                        const float qk = dot(qn.data() + (t * idx_heads + h) * idx_dim, kp, idx_dim);
                        s += std::max(qk, 0.0f) * wgt;
                    }
                    row[pl] = s + 0.0f;
                }
                // ggml_top_k: std::partial_sort of the indices, then the first two swapped
                std::iota(ord.begin(), ord.end(), 0);
                std::partial_sort(ord.begin(), ord.begin() + n_top, ord.end(),
                                  [row](int32_t a, int32_t b) { return row[a] > row[b]; });
                int32_t * tk = topk.data() + t * n_top;
                std::copy(ord.begin(), ord.begin() + n_top, tk);
                if (n_top > 1) {
                    std::swap(tk[0], tk[1]);
                }
                // the cells of the picked pools that are visible, then the incomplete tail
                std::vector<int32_t> & kl = keep[(size_t) t];
                for (int64_t j = 0; j < n_top; ++j) {
                    const int32_t pl = tk[j];
                    if (pl < 0 || pl >= n_pools || !(row[pl] > k_ninf)) {
                        continue;
                    }
                    for (int64_t mbr = 0; mbr < kpool; ++mbr) {
                        kl.push_back((int32_t) (pl * kpool + mbr));
                    }
                }
                const int64_t n_tail = (rank + 1) % kpool;
                for (int64_t k = 0; k < n_tail; ++k) {
                    kl.push_back((int32_t) (rank - k));
                }
                std::sort(kl.begin(), kl.end());
                kl.erase(std::unique(kl.begin(), kl.end()), kl.end());
            }
        });
        // forced selection: the caller may replace a token's picks (set_qsa_select)
        if (qsa_fn) {
            std::vector<int32_t> pools;
            for (int64_t t = 0; t < T; ++t) {
                ref_qsa_step s;
                s.il        = il;
                s.seq       = cur_seq;
                s.rank      = n0 + t;
                s.pos       = ub.pin[(size_t) t][0];
                s.n_visible = std::min<int64_t>(n_pools, (s.rank + 1) / kpool);
                s.n_top     = n_top;
                s.score     = score.data() + t * n_pool;
                s.picked    = topk.data() + t * n_top;
                pools.clear();
                if (!qsa_fn(s, pools)) {
                    continue;
                }
                std::vector<int32_t> & kl = keep[(size_t) t];
                kl.clear();
                for (int32_t pl : pools) {
                    if (pl < 0 || pl >= s.n_visible) {
                        throw error("forced QSA selection: pool " + std::to_string(pl) + " is not visible to rank " +
                                    std::to_string(s.rank) + " in layer " + std::to_string(il));
                    }
                    for (int64_t mbr = 0; mbr < kpool; ++mbr) {
                        kl.push_back((int32_t) (pl * kpool + mbr));
                    }
                }
                const int64_t n_tail = (s.rank + 1) % kpool;
                for (int64_t k = 0; k < n_tail; ++k) {
                    kl.push_back((int32_t) (s.rank - k));
                }
                std::sort(kl.begin(), kl.end());
                kl.erase(std::unique(kl.begin(), kl.end()), kl.end());
            }
        }
        dump("indexer_score", il, score.data(), n_pool, T);
        dump_i("indexer_top_k", il, topk.data(), n_top, T);
        if (dumping()) {
            vecf sel((size_t) (T * n_cells), k_ninf);
            for (int64_t t = 0; t < T; ++t) {
                for (int32_t cc : keep[(size_t) t]) {
                    sel[t * n_cells + cc] = 0.0f;
                }
            }
            dump("indexer_sel", il, sel.data(), n_cells, T);
        }
    } else {
        // dense causal mask over the cells of the sequence (llama_kv_cache::set_input_kq_mask with M-RoPE)
        for (int64_t t = 0; t < T; ++t) {
            const int32_t p1 = ub.pin[t][0], p1_y = ub.pin[t][1], p1_x = ub.pin[t][2];
            auto &        kl = keep[(size_t) t];
            for (int64_t j = 0; j < n_cells; ++j) {
                const cell & cj = cells[(size_t) j];
                if (cj.pos > p1) {
                    continue;
                }
                if (cj.pos == p1 && ((cj.y > p1_y) || (cj.y == p1_y && cj.x > p1_x))) {
                    continue;
                }
                kl.push_back((int32_t) j);
            }
        }
    }

    // Q (with its output gate), K, V
    vecf qfull((size_t) (T * 2 * nq));
    matmul(L.wq, cur, n_embd, T, qfull.data(), 2 * nq);
    dump("Qcur_full", il, qfull.data(), 2 * nq, T);
    vecf q((size_t) (T * nq)), gate((size_t) (T * nq));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < n_head; ++h) {
            const float * src = qfull.data() + t * 2 * nq + h * 2 * hd;
            std::copy(src, src + hd, q.begin() + t * nq + h * hd);
            std::copy(src + hd, src + 2 * hd, gate.begin() + t * nq + h * hd);
        }
    }
    dump("Qcur_reshaped", il, q.data(), hd, n_head, T);
    vecf tmp((size_t) (T * nq));
    for (int64_t r = 0; r < T * n_head; ++r) {
        rms_norm_row(q.data() + r * hd, tmp.data() + r * hd, hd, eps);
    }
    dump("norm", il, tmp.data(), hd, n_head, T);
    for (int64_t r = 0; r < T * n_head; ++r) {
        for (int64_t i = 0; i < hd; ++i) {
            q[r * hd + i] = tmp[r * hd + i] * L.q_norm[i];
        }
    }
    dump("Qcur_normed", il, q.data(), hd, n_head, T);

    vecf k((size_t) (T * nkv)), v((size_t) (T * nkv));
    matmul(L.wk, cur, n_embd, T, k.data(), nkv);
    dump("Kcur", il, k.data(), nkv, T);
    matmul(L.wv, cur, n_embd, T, v.data(), nkv);
    dump("Vcur", il, v.data(), nkv, T);
    tmp.resize((size_t) (T * nkv));
    for (int64_t r = 0; r < T * n_kv_h; ++r) {
        rms_norm_row(k.data() + r * hd, tmp.data() + r * hd, hd, eps);
    }
    dump("norm", il, tmp.data(), hd, n_kv_h, T);
    for (int64_t r = 0; r < T * n_kv_h; ++r) {
        for (int64_t i = 0; i < hd; ++i) {
            k[r * hd + i] = tmp[r * hd + i] * L.k_norm[i];
        }
    }
    dump("Kcur_normed", il, k.data(), hd, n_kv_h, T);
    dump("gate_reshaped", il, gate.data(), nq, T);

    for (int64_t t = 0; t < T; ++t) {
        rope_cache(ub.prope[t].data(), cache_buf.data());
        for (int64_t h = 0; h < n_head; ++h) {
            rope_apply(cache_buf.data(), q.data() + t * nq + h * hd);
        }
        for (int64_t h = 0; h < n_kv_h; ++h) {
            rope_apply(cache_buf.data(), k.data() + t * nkv + h * hd);
        }
    }
    dump("Qcur", il, q.data(), hd, n_head, T);
    dump("Kcur", il, k.data(), hd, n_kv_h, T);
    dump("Vcur", il, v.data(), hd, n_kv_h, T);

    // store K, V for this micro-batch's cells, rounded through the cache type when it is not F32
    if (opt.kv_type != T_F32) {
        std::vector<uint8_t> rbuf;
        for (int64_t t = 0; t < T; ++t) {
            round_kv_row(opt.kv_type, k.data() + t * nkv, nkv, rbuf);
            round_kv_row(opt.kv_type, v.data() + t * nkv, nkv, rbuf);
        }
    }
    c.k.resize((size_t) (n_cells * nkv));
    c.v.resize((size_t) (n_cells * nkv));
    std::copy(k.begin(), k.end(), c.k.begin() + n0 * nkv);
    std::copy(v.begin(), v.end(), c.v.begin() + n0 * nkv);

    // softmax(q.k * scale) over the kept cells, then the weighted sum of V
    // qwen4exp never loads attention.scale, so the scale is always 1/sqrt(head size)
    const float   kq_scale = 1.0f / std::sqrt((float) hd);
    const int64_t grp      = n_head / n_kv_h;
    vecf          att((size_t) (T * nq));
    vecf          probs_dump;
    if (dumping()) {
        probs_dump.assign((size_t) (n_head * T * n_cells), 0.0f);
    }
    tp.parallel_for(T * n_head, [&](int64_t b, int64_t e) {
        vecf sc, acc((size_t) hd);
        for (int64_t idx = b; idx < e; ++idx) {
            const int64_t t   = idx / n_head;
            const int64_t h   = idx % n_head;
            const int64_t kvh = h / grp;
            const auto &  kl  = keep[(size_t) t];
            const float * qh  = q.data() + t * nq + h * hd;
            sc.resize(kl.size());
            for (size_t j = 0; j < kl.size(); ++j) {
                sc[j] = dot(qh, c.k.data() + (int64_t) kl[j] * nkv + kvh * hd, hd);
            }
            softmax_inplace(sc.data(), (int64_t) sc.size(), kq_scale);
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (size_t j = 0; j < kl.size(); ++j) {
                const float * vr = c.v.data() + (int64_t) kl[j] * nkv + kvh * hd;
                const float   pj = sc[j];
                for (int64_t d = 0; d < hd; ++d) {
                    acc[d] += pj * vr[d];
                }
            }
            std::copy(acc.begin(), acc.end(), att.begin() + t * nq + h * hd);
            if (!probs_dump.empty()) {
                for (size_t j = 0; j < kl.size(); ++j) {
                    probs_dump[(h * T + t) * n_cells + kl[j]] = sc[j];
                }
            }
        }
    });
    if (dumping()) {
        dump("kq_soft_max", il, probs_dump.data(), n_cells, T, n_head);
        vecf kqv((size_t) (T * nq));
        for (int64_t h = 0; h < n_head; ++h) {
            for (int64_t t = 0; t < T; ++t) {
                std::copy(att.begin() + t * nq + h * hd, att.begin() + t * nq + (h + 1) * hd,
                          kqv.begin() + (h * T + t) * hd);
            }
        }
        dump("kqv", il, kqv.data(), hd, T, n_head);
    }
    dump("attn_pregate", il, att.data(), nq, T);

    for (auto & gv : gate) {
        gv = op_sigmoid(gv);
    }
    dump("gate_sigmoid", il, gate.data(), nq, T);
    for (int64_t i = 0; i < T * nq; ++i) {
        att[i] = att[i] * gate[i];
    }
    dump("attn_gated", il, att.data(), nq, T);

    matmul(L.wo, att.data(), nq, T, out, n_embd);
    dump("attn_output", il, out, n_embd, T);
}

// ---------------------------------------------------------------------------------------------------------------
// MoE FFN with a gated shared expert (build_layer_ffn, build_moe_ffn, build_ffn)

void ref_engine::impl::ffn_layer(int il, const ubatch & ub, const float * cur, int64_t T, float * out) {
    const layer_w & L    = lw[il];
    const int64_t   ne   = hp.n_expert;
    const int64_t   k0   = hp.n_expert_used[0];  // the graph selects n_expert_used() of layer 0 everywhere
    const int64_t   k_il = std::min<int64_t>(k0, hp.n_expert_used[il]);
    const int64_t   nff  = hp.n_ff_exp[il];

    vecf logits((size_t) (T * ne));
    matmul(L.gate_inp, cur, n_embd, T, logits.data(), ne);
    dump("ffn_moe_logits", il, logits.data(), ne, T);
    vecf probs = logits;
    for (int64_t t = 0; t < T; ++t) {
        softmax_inplace(probs.data() + t * ne, ne, 1.0f);
    }
    dump("ffn_moe_probs", il, probs.data(), ne, T);

    vecf selp = probs;
    if (hp.n_expert_groups > 1) {
        // keep the n_group_used groups with the largest sum of their two best probabilities
        const int64_t        ng    = hp.n_expert_groups;
        const int64_t        per   = ne / ng;
        const int64_t        nused = hp.n_group_used;
        std::vector<int32_t> gtop((size_t) (T * nused));
        std::vector<int32_t> ord((size_t) std::max(per, ng));
        vecf                 gsc((size_t) ng);
        for (int64_t t = 0; t < T; ++t) {
            const float * pr = selp.data() + t * ne;
            for (int64_t gi = 0; gi < ng; ++gi) {
                const float * gp = pr + gi * per;
                std::iota(ord.begin(), ord.begin() + per, 0);
                std::sort(ord.begin(), ord.begin() + per, [gp](int32_t a, int32_t b) { return gp[a] > gp[b]; });
                double sum = 0.0;
                sum += (double) gp[ord[0]];
                sum += (double) gp[ord[1]];
                gsc[gi] = (float) sum;
            }
            std::iota(ord.begin(), ord.begin() + ng, 0);
            std::sort(ord.begin(), ord.begin() + ng, [&](int32_t a, int32_t b) { return gsc[a] > gsc[b]; });
            std::vector<uint8_t> keep_g((size_t) ng, 0);
            for (int64_t j = 0; j < nused; ++j) {
                gtop[t * nused + j] = ord[j];
                keep_g[ord[j]]      = 1;
            }
            float * row = selp.data() + t * ne;
            for (int64_t gi = 0; gi < ng; ++gi) {
                if (!keep_g[gi]) {
                    for (int64_t i = 0; i < per; ++i) {
                        row[gi * per + i] = k_ninf;
                    }
                }
            }
        }
        dump_i("ffn_moe_group_topk", il, gtop.data(), nused, T);
        dump("ffn_moe_probs_masked", il, selp.data(), ne, T);
    }

    // top-k experts (ggml_argsort, descending: std::sort of the indices)
    std::vector<int32_t> order((size_t) (T * ne));
    for (int64_t t = 0; t < T; ++t) {
        int32_t *     o  = order.data() + t * ne;
        const float * pr = selp.data() + t * ne;
        std::iota(o, o + ne, 0);
        std::sort(o, o + ne, [pr](int32_t a, int32_t b) { return pr[a] > pr[b]; });
    }
    dump_i("ffn_moe_argsort", il, order.data(), ne, T);
    std::vector<int32_t> sel((size_t) (T * k0));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t j = 0; j < k0; ++j) {
            sel[t * k0 + j] = order[t * ne + j];
        }
    }
    // forced selection: the caller may replace a token's experts (set_moe_select)
    if (moe_fn) {
        std::vector<int32_t> ex;
        std::vector<uint8_t> seen((size_t) ne);
        for (int64_t t = 0; t < T; ++t) {
            ref_moe_step s;
            s.il       = il;
            s.seq      = cur_seq;
            s.pos      = ub.pin[(size_t) t][0];
            s.n_expert = ne;
            s.n_used   = k0;
            s.probs    = selp.data() + t * ne;
            s.picked   = sel.data() + t * k0;
            ex.clear();
            if (!moe_fn(s, ex)) {
                continue;
            }
            std::fill(seen.begin(), seen.end(), 0);
            bool ok = (int64_t) ex.size() == k0;
            for (int32_t e : ex) {
                ok = ok && e >= 0 && e < ne && !seen[(size_t) e];
                if (ok) {
                    seen[(size_t) e] = 1;
                }
            }
            if (!ok) {
                throw error("forced expert selection: layer " + std::to_string(il) + " position " +
                            std::to_string(s.pos) + " needs " + std::to_string(k0) + " distinct experts below " +
                            std::to_string(ne));
            }
            std::copy(ex.begin(), ex.end(), sel.begin() + t * k0);
        }
    }
    dump_i("ffn_moe_topk", il, sel.data(), k0, T);

    vecf wts((size_t) (T * k0));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t j = 0; j < k0; ++j) {
            wts[t * k0 + j] = probs[t * ne + sel[t * k0 + j]];
        }
    }
    dump("ffn_moe_weights", il, wts.data(), 1, k0, T);
    {
        // renormalised by the sum (ggml_sum_rows in double), clamped to the smallest normal F16
        vecf wsum((size_t) T), wclamp((size_t) T);
        for (int64_t t = 0; t < T; ++t) {
            double sum = 0.0;
            for (int64_t j = 0; j < k0; ++j) {
                sum += (double) wts[t * k0 + j];
            }
            wsum[t]   = (float) sum;
            wclamp[t] = std::max(wsum[t], 6.103515625e-5f);
        }
        dump("ffn_moe_weights_sum", il, wsum.data(), 1, T);
        dump("ffn_moe_weights_sum_clamped", il, wclamp.data(), 1, T);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t j = 0; j < k0; ++j) {
                wts[t * k0 + j] = wts[t * k0 + j] / wclamp[t];
            }
        }
        dump("ffn_moe_weights_norm", il, wts.data(), k0, T);
    }

    // [cpu lane] the experts and the shared expert through the kernel lane: the float operations below around the
    // lane's products (the dumps need the path below; a shared expert without its gate is scaled by sigmoid(0) there)
    const bool exl3_ffn = L.down_e.empty() ? false : L.down_e[0].x3t != nullptr;
    if (lane != nullptr && !dumping() && !exl3_ffn && (!L.down_sh || (L.up_sh && L.gate_sh && L.shexp_gate_inp))) {
        auto view = [](const wmat & w) { return cpu::wmat_view{w.data, w.type, w.n_in, w.n_out, (size_t) w.rb}; };
        std::vector<cpu::wmat_view> v[4];  // gate_up, gate, up, down
        const std::vector<wmat> *   src[4] = {&L.gate_up_e, &L.gate_e, &L.up_e, &L.down_e};
        for (int i = 0; i < 4; ++i) {
            for (const wmat & w : *src[i]) {
                v[i].push_back(view(w));
            }
        }
        cpu::moe_weights mw;
        mw.n_embd   = n_embd;
        mw.n_ff     = nff;
        mw.n_expert = ne;
        mw.gate_up  = v[0].empty() ? nullptr : v[0].data();
        mw.gate     = v[0].empty() ? v[1].data() : nullptr;
        mw.up       = v[0].empty() ? v[2].data() : nullptr;
        mw.down     = v[3].data();
        if (L.down_sh) {
            mw.n_ff_sh     = L.up_sh.n_out;
            mw.sh_gate     = view(L.gate_sh);
            mw.sh_up       = view(L.up_sh);
            mw.sh_down     = view(L.down_sh);
            mw.sh_gate_inp = view(L.shexp_gate_inp);
        }
        cpu::moe_ffn(*lane, &tp, mw, cur, n_embd, T, sel.data(), wts.data(), (int) k0, (int) k_il, out, n_embd);
        return;
    }

    // the selected experts, grouped by expert so that each weight matrix is read once per micro-batch
    const bool merged = !L.gate_up_e.empty();
    vecf       gu, gte((size_t) (T * k0 * nff)), upe((size_t) (T * k0 * nff));
    if (merged) {
        gu.resize((size_t) (T * k0 * 2 * nff));
    }
    vecf act((size_t) (T * k0 * nff)), down((size_t) (T * k0 * n_embd));
    // EXL3 experts (q4_exl3.h): every selected expert's gate and up products, and the shared expert's, as one batch
    // on the pool, then every down product as another - two parallel jobs a layer instead of one a matrix
    const bool exl3_e  = !merged && exl3_ffn && !dumping();  // (the dumps read every product: the per-expert path)
    const bool exl3_sh = exl3_e && L.down_sh && L.up_sh.x3t && L.gate_sh.x3t && L.down_sh.x3t;
    const int64_t nsh0 = exl3_sh ? L.up_sh.n_out : 0;
    vecf sh_up((size_t) (T * nsh0)), sh_gt((size_t) (T * nsh0)), sh_dn((size_t) (exl3_sh ? T * n_embd : 0));
    if (exl3_e) {
        const int simd = lane != nullptr ? (int) lane->level : 0;
        auto      par  = [this](int64_t n, const std::function<void(int64_t, int64_t)> & fn) { tp.parallel_for(n, fn); };
        std::vector<std::vector<int64_t>> users((size_t) ne);  // slot = t*k0 + j
        for (int64_t s = 0; s < T * k0; ++s) {
            users[(size_t) sel[s]].push_back(s);
        }
        std::vector<int64_t> off((size_t) ne, -1);  // each used expert's first row in the packed buffers
        int64_t              nrows = 0;
        for (int64_t e = 0; e < ne; ++e) {
            if (!users[(size_t) e].empty()) {
                off[(size_t) e] = nrows;
                nrows += (int64_t) users[(size_t) e].size();
            }
        }
        vecf xp((size_t) (nrows * n_embd)), gp((size_t) (nrows * nff)), upk((size_t) (nrows * nff)),
            dp((size_t) (nrows * n_embd));
        std::vector<exl3_job> jobs;
        for (int64_t e = 0; e < ne; ++e) {
            const auto & us = users[(size_t) e];
            if (us.empty()) {
                continue;
            }
            const int64_t o = off[(size_t) e], m = (int64_t) us.size();
            for (int64_t r = 0; r < m; ++r) {
                const int64_t t = us[(size_t) r] / k0;
                std::copy(cur + t * n_embd, cur + (t + 1) * n_embd, xp.begin() + (o + r) * n_embd);
            }
            const wmat & wg = L.gate_e[(size_t) e];
            const wmat & wu = L.up_e[(size_t) e];
            jobs.push_back({wg.x3t, wg.slice, xp.data() + o * n_embd, n_embd, m, gp.data() + o * nff, nff});
            jobs.push_back({wu.x3t, wu.slice, xp.data() + o * n_embd, n_embd, m, upk.data() + o * nff, nff});
        }
        if (exl3_sh) {
            jobs.push_back({L.gate_sh.x3t, 0, cur, n_embd, T, sh_gt.data(), nsh0});
            jobs.push_back({L.up_sh.x3t, 0, cur, n_embd, T, sh_up.data(), nsh0});
        }
        exl3_matmul_batch(jobs, par, simd);
        for (int64_t i = 0; i < nrows * nff; ++i) {  // swiglu: silu(gate) * up
            gp[(size_t) i] = op_silu(gp[(size_t) i]) * upk[(size_t) i];
        }
        jobs.clear();
        for (int64_t e = 0; e < ne; ++e) {
            if (off[(size_t) e] < 0) {
                continue;
            }
            const int64_t o = off[(size_t) e], m = (int64_t) users[(size_t) e].size();
            const wmat &  wd = L.down_e[(size_t) e];
            jobs.push_back({wd.x3t, wd.slice, gp.data() + o * nff, nff, m, dp.data() + o * n_embd, n_embd});
        }
        vecf sh_act;
        if (exl3_sh) {
            sh_act.resize(sh_gt.size());
            for (size_t i = 0; i < sh_gt.size(); ++i) {
                sh_act[i] = op_silu(sh_gt[i]) * sh_up[i];
            }
            jobs.push_back({L.down_sh.x3t, 0, sh_act.data(), nsh0, T, sh_dn.data(), n_embd});
        }
        exl3_matmul_batch(jobs, par, simd);
        if (exl3_sh) {
            sh_gt.swap(sh_act);  // (sh_gt now holds the swiglu, as the shared expert's code below keeps it)
        }
        // back into the slots' order (the arrays the dumps and the sums below read)
        for (int64_t e = 0; e < ne; ++e) {
            const auto & us = users[(size_t) e];
            for (size_t r = 0; r < us.size(); ++r) {
                const int64_t s = us[r], row = off[(size_t) e] + (int64_t) r;
                std::copy(gp.begin() + row * nff, gp.begin() + (row + 1) * nff, act.begin() + s * nff);
                std::copy(upk.begin() + row * nff, upk.begin() + (row + 1) * nff, upe.begin() + s * nff);
                std::copy(dp.begin() + row * n_embd, dp.begin() + (row + 1) * n_embd, down.begin() + s * n_embd);
            }
        }
        // (gte keeps zeros: only the dumps read the gate products, and a run that dumps takes the per-expert path)
    } else {
        std::vector<std::vector<int64_t>> users((size_t) ne);  // slot = t*k0 + j
        for (int64_t s = 0; s < T * k0; ++s) {
            users[(size_t) sel[s]].push_back(s);
        }
        vecf x, y, y2;
        for (int64_t e = 0; e < ne; ++e) {
            const auto & us = users[(size_t) e];
            if (us.empty()) {
                continue;
            }
            const int64_t mrows = (int64_t) us.size();
            x.resize((size_t) (mrows * n_embd));
            for (int64_t r = 0; r < mrows; ++r) {
                const int64_t t = us[r] / k0;
                std::copy(cur + t * n_embd, cur + (t + 1) * n_embd, x.begin() + r * n_embd);
            }
            if (merged) {
                y.resize((size_t) (mrows * 2 * nff));
                matmul(L.gate_up_e[(size_t) e], x.data(), n_embd, mrows, y.data(), 2 * nff);
                for (int64_t r = 0; r < mrows; ++r) {
                    const int64_t s = us[r];
                    std::copy(y.begin() + r * 2 * nff, y.begin() + (r + 1) * 2 * nff, gu.begin() + s * 2 * nff);
                    std::copy(y.begin() + r * 2 * nff, y.begin() + r * 2 * nff + nff, gte.begin() + s * nff);
                    std::copy(y.begin() + r * 2 * nff + nff, y.begin() + (r + 1) * 2 * nff, upe.begin() + s * nff);
                }
            } else {
                y.resize((size_t) (mrows * nff));
                y2.resize((size_t) (mrows * nff));
                matmul(L.up_e[(size_t) e], x.data(), n_embd, mrows, y.data(), nff);
                matmul(L.gate_e[(size_t) e], x.data(), n_embd, mrows, y2.data(), nff);
                for (int64_t r = 0; r < mrows; ++r) {
                    const int64_t s = us[r];
                    std::copy(y.begin() + r * nff, y.begin() + (r + 1) * nff, upe.begin() + s * nff);
                    std::copy(y2.begin() + r * nff, y2.begin() + (r + 1) * nff, gte.begin() + s * nff);
                }
            }
            // swiglu: silu(gate) * up
            y.resize((size_t) (mrows * nff));
            for (int64_t r = 0; r < mrows; ++r) {
                const int64_t s = us[r];
                for (int64_t i = 0; i < nff; ++i) {
                    const float a = op_silu(gte[s * nff + i]) * upe[s * nff + i];
                    act[s * nff + i] = a;
                    y[r * nff + i]   = a;
                }
            }
            y2.resize((size_t) (mrows * n_embd));
            matmul(L.down_e[(size_t) e], y.data(), nff, mrows, y2.data(), n_embd);
            for (int64_t r = 0; r < mrows; ++r) {
                std::copy(y2.begin() + r * n_embd, y2.begin() + (r + 1) * n_embd, down.begin() + us[r] * n_embd);
            }
        }
    }
    if (merged) {
        dump("ffn_moe_gate_up", il, gu.data(), 2 * nff, k0, T);
        dump("ffn_moe_gate", il, gte.data(), nff, k0, T);
        dump("ffn_moe_up", il, upe.data(), nff, k0, T);
    } else {
        dump("ffn_moe_up", il, upe.data(), nff, k0, T);
        dump("ffn_moe_gate", il, gte.data(), nff, k0, T);
    }
    dump("ffn_moe_swiglu", il, act.data(), nff, k0, T);
    dump("ffn_moe_down", il, down.data(), n_embd, k0, T);
    for (int64_t s = 0; s < T * k0; ++s) {
        const float wv = wts[s];
        for (int64_t i = 0; i < n_embd; ++i) {
            down[s * n_embd + i] = down[s * n_embd + i] * wv;
        }
    }
    dump("ffn_moe_weighted", il, down.data(), n_embd, k0, T);

    vecf moe((size_t) (T * n_embd));
    for (int64_t t = 0; t < T; ++t) {
        float * o = moe.data() + t * n_embd;
        std::copy(down.begin() + (t * k0) * n_embd, down.begin() + (t * k0 + 1) * n_embd, o);
        for (int64_t j = 1; j < k_il; ++j) {
            const float * d = down.data() + (t * k0 + j) * n_embd;
            for (int64_t i = 0; i < n_embd; ++i) {
                o[i] = o[i] + d[i];
            }
        }
    }
    dump("ffn_moe_out", il, moe.data(), n_embd, T);

    // shared expert, scaled by a sigmoid gate of its own (an EXL3 one was computed with the routed experts above)
    const int64_t nsh = L.up_sh.n_out;
    vecf          up((size_t) (T * nsh)), gt((size_t) (T * nsh));
    vecf          sh((size_t) (T * n_embd));
    if (exl3_sh) {
        up.swap(sh_up);
        gt.swap(sh_gt);
        sh.swap(sh_dn);
    } else {
        matmul(L.up_sh, cur, n_embd, T, up.data(), nsh);
        dump("ffn_up", il, up.data(), nsh, T);
        matmul(L.gate_sh, cur, n_embd, T, gt.data(), nsh);
        dump("ffn_gate", il, gt.data(), nsh, T);
        for (int64_t i = 0; i < T * nsh; ++i) {
            gt[i] = op_silu(gt[i]) * up[i];
        }
        dump("ffn_swiglu", il, gt.data(), nsh, T);
        matmul(L.down_sh, gt.data(), nsh, T, sh.data(), n_embd);
    }
    dump("ffn_shexp", il, sh.data(), n_embd, T);
    vecf sg((size_t) T);
    matmul(L.shexp_gate_inp, cur, n_embd, T, sg.data(), 1);
    dump("shared_expert_gate", il, sg.data(), 1, T);
    for (auto & s : sg) {
        s = op_sigmoid(s);
    }
    dump("shared_expert_gate_sigmoid", il, sg.data(), 1, T);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t i = 0; i < n_embd; ++i) {
            sh[t * n_embd + i] = sh[t * n_embd + i] * sg[t];
        }
    }
    dump("ffn_shexp_gated", il, sh.data(), n_embd, T);

    for (int64_t i = 0; i < T * n_embd; ++i) {
        out[i] = moe[i] + sh[i];
    }
    dump("ffn_out", il, out, n_embd, T);
}

// ---------------------------------------------------------------------------------------------------------------
// output head: the final stream mixer is the output norm, then the output projection

void ref_engine::impl::head(const float * res_rows, int64_t n_out, const vecf & w_norm, const wmat & w_down,
                            const wmat & w_up, const wmat & w_out, int il, float * logits) {
    vecf mixed((size_t) (n_out * n_embd));
    hc_mix(res_rows, n_out, w_norm, w_down, w_up, wmat{}, wmat{}, il, "result_norm", -1, mixed.data(), nullptr);
    matmul(w_out, mixed.data(), n_embd, n_out, logits, n_vocab);
    dump("result_output", -1, logits, n_vocab, n_out);
}

// ---------------------------------------------------------------------------------------------------------------
// one micro-batch of the trunk (llama_model_qwen4exp::graph)

void ref_engine::impl::trunk_ubatch(seq_state & st, const ubatch & ub, float * logits, vecf * h_rows,
                                    bool cvec, bool ablate) {
    const int64_t T  = ub.T;
    const int64_t n0 = (int64_t) st.trunk.cells.size();
    const bool    do_cvec = cvec && steer[0].n_embd == (int32_t) n_embd;
    // MAYA_ABLATE_CAPTURE (q4_ablate_capture.h): an ablating call under capture reads the plain model out instead of
    // projecting (the fitting probe is never applied), two records a layer: the writes, or the streams' mean (res)
    const bool    have_ablate = ablate && steer[1].n_embd == (int32_t) n_embd;
    const bool    capturing   = have_ablate && ablate_capture_on();
    const bool    cap_res     = capturing && ablate_capture_res();
    const bool    do_ablate   = have_ablate && !capturing;
    vecf          cap_row(capturing ? (size_t) n_embd : 0);
    // the mean of the hc streams of the last row of res (q4fb_tap's order: the streams summed in order, then * 1/hc)
    auto cap_mean = [&](const float * r) {
        const float * last = r + (T - 1) * hc_dim;
        const float   inv  = 1.0f / (float) hc;
        for (int64_t i = 0; i < n_embd; ++i) {
            float acc = last[i];
            for (int64_t k = 1; k < hc; ++k) {
                acc = acc + last[k * n_embd + i];
            }
            cap_row[(size_t) i] = acc * inv;
        }
        ablate_capture_record(T, cap_row.data(), n_embd);
    };
    const double  t_pass = cpu::prof::on() ? cpu::prof::now() : 0.0;  // [cpu lane] the pass's wall clock

    // the cells of this micro-batch exist before the graph runs (apply_ubatch)
    for (int64_t t = 0; t < T; ++t) {
        cell c;
        c.tok = ub.tok[t];
        c.pos = ub.pin[t][0];
        c.y   = ub.pin[t][1];
        c.x   = ub.pin[t][2];
        st.trunk.cells.push_back(c);
    }

    vecf ple_emb;
    if (hp.has_ple()) {
        std::vector<int32_t> rows;
        ple_rows(st.trunk, ub, rows);
        ple_emb.resize((size_t) (T * n_embd));
        vecf buf((size_t) ple_hd);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t h = 0; h < ple_heads; ++h) {
                const int32_t r = rows[t * ple_heads + h];
                if (r < 0 || r >= ple_tab.n_out) {
                    throw error("ref_engine: PLE row out of range");
                }
                if (ple_tab.x3t != nullptr) {  // an EXL3 n-gram ring table (q4_exl3.h)
                    exl3_ring_row(*ple_tab.x3t, (uint64_t) r, buf.data());
                } else {
                    dequantize_row(ple_tab.type, ple_tab.row(r), buf.data(), ple_hd);
                }
                float * dst = ple_emb.data() + t * n_embd + h * ple_hd;
                for (int64_t i = 0; i < ple_hd; ++i) {
                    dst[i] = has_ple_scale ? buf[i] * ple_scale : buf[i];
                }
            }
        }
        dump("ple_embd", -1, ple_emb.data(), n_embd, T);
    }

    vecf inp((size_t) (T * n_embd));
    if (ub.tokens) {
        for (int64_t t = 0; t < T; ++t) {
            dequantize_row(tok_embd.type, tok_embd.row(ub.tokens[t]), inp.data() + t * n_embd, n_embd);
        }
    } else {
        std::copy(ub.embd, ub.embd + T * n_embd, inp.begin());
    }
    dump("model.input_embed", -1, inp.data(), n_embd, T);

    // hc identical copies of the embedding
    vecf res((size_t) (T * hc_dim));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t s = 0; s < hc; ++s) {
            std::copy(inp.begin() + t * n_embd, inp.begin() + (t + 1) * n_embd, res.begin() + t * hc_dim + s * n_embd);
        }
    }
    dump("hc_init", -1, res.data(), n_embd, hc, T);

    vecf cur((size_t) (T * n_embd)), blk((size_t) (T * n_embd)), inject((size_t) (T * hc));
    for (int64_t il = 0; il < n_layer; ++il) {
        // [cpu lane] the `cpu::prof::scope` lines in this loop are the per-family clock of cpu/q4_cpu_prof.h: they are
        // compiled out at run time unless MAYA_Q4_CPU_PROF is set (CPU_LANE.md section 15), and they do not change a
        // value: each one only reads the clock around a call that was already here.
        const layer_w & L = lw[il];
        if (layer_fn) {
            layer_fn(cur_seq, (int32_t) il, res.data(), T);
        }
        if (L.ple) {
            cpu::prof::scope pf(cpu::prof::f_ple);
            ple_layer((int) il, st, ple_emb.data(), res.data(), T);
        }
        if (cap_res) {
            cap_mean(res.data());  // the residual the attention mixer reads
        }
        {
            cpu::prof::scope pf(cpu::prof::f_hc_mix);
            hc_mix(res.data(), T, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di, (int) il,
                   "hc_mixed", (int) il, cur.data(), inject.data());
        }
        if (L.recr) {
            cpu::prof::scope pf(cpu::prof::f_gdn);
            gdn_layer((int) il, st.gdn[(size_t) gdn_slot[il]], cur.data(), T, blk.data());
        } else {
            cpu::prof::scope pf(cpu::prof::f_attn);
            attn_layer((int) il, st.trunk, st.trunk.attn[(size_t) attn_slot[il]], n0, ub, cur.data(), blk.data());
        }
        if (capturing && !cap_res) {
            ablate_capture_record(T, blk.data() + (T - 1) * n_embd, n_embd);  // the attention / GDN write
        } else if (do_ablate) {
            steer_rows(steer[1], il, blk.data(), T, n_embd);  // the attention's write, before hc_post
        }
        {
            cpu::prof::scope pf(cpu::prof::f_hc_combine);
            hc_combine(res.data(), blk.data(), inject.data(), T, (int) il, "hc_combine");
        }
        if (cap_res) {
            cap_mean(res.data());  // the residual the FFN mixer reads
        }
        {
            cpu::prof::scope pf(cpu::prof::f_hc_mix);
            hc_mix(res.data(), T, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, (int) il,
                   "hc_mixed", (int) il, cur.data(), inject.data());
        }
        {
            cpu::prof::scope pf(cpu::prof::f_moe);
            ffn_layer((int) il, ub, cur.data(), T, blk.data());
        }
        if (capturing && !cap_res) {
            ablate_capture_record(T, blk.data() + (T - 1) * n_embd, n_embd);  // the MoE write
        } else if (do_ablate) {
            steer_rows(steer[1], il, blk.data(), T, n_embd);  // the FFN's write
        }
        {
            cpu::prof::scope pf(cpu::prof::f_hc_combine);
            hc_combine(res.data(), blk.data(), inject.data(), T, (int) il, "l_last");
        }
        if (do_cvec) {
            steer_rows(steer[0], il, res.data(), T, hc_dim);  // after the FFN write, on every stream
        }
    }

    // the MTP head reads this hc-wide residual (h_nextn)
    dump("h_nextn", -1, res.data(), hc_dim, T);
    std::copy(res.end() - hc_dim, res.end(), st.last_h.begin());
    if (h_rows) {
        *h_rows = res;
    }

    if (!ub.out_rows.empty()) {
        const int64_t n_out = (int64_t) ub.out_rows.size();
        vecf          rows((size_t) (n_out * hc_dim));
        for (int64_t r = 0; r < n_out; ++r) {
            const int64_t t = ub.out_rows[(size_t) r];
            std::copy(res.begin() + t * hc_dim, res.begin() + (t + 1) * hc_dim, rows.begin() + r * hc_dim);
        }
        {
            cpu::prof::scope pf(cpu::prof::f_head);
            head(rows.data(), n_out, head_norm, head_down, head_up, output, -1, logits);
        }
    }
    cpu::prof::report(T == 1 ? "decode" : "prompt", T, cpu::prof::on() ? cpu::prof::now() - t_pass : 0.0);
}

// ---------------------------------------------------------------------------------------------------------------
// one micro-batch of the MTP block (llama_model_qwen4exp::graph_mtp): token i pairs with the hidden state h_in[i]

void ref_engine::impl::mtp_ubatch(seq_state & st, const ubatch & ub, const float * h_in, float * logits,
                                  float * h_out) {
    const int64_t   T  = ub.T;
    const int       il = (int) n_layer;
    const layer_w & L  = lw[(size_t) il];
    block_mem &     mem = st.mtp;
    const int64_t   n0 = (int64_t) mem.cells.size();

    for (int64_t t = 0; t < T; ++t) {
        cell c;
        c.tok = ub.tok[t];
        c.pos = ub.pin[t][0];
        c.y   = ub.pin[t][1];
        c.x   = ub.pin[t][2];
        mem.cells.push_back(c);
    }

    vecf e((size_t) (T * n_embd));
    if (ub.tokens) {
        for (int64_t t = 0; t < T; ++t) {
            dequantize_row(mtp_tok_embd.type, mtp_tok_embd.row(ub.tokens[t]), e.data() + t * n_embd, n_embd);
        }
    } else {
        std::copy(ub.embd, ub.embd + T * n_embd, e.begin());
    }
    dump("mtp_tok_embd", il, e.data(), n_embd, T);

    // hnorm over each stream of h, enorm over the embedding (repeated over the streams)
    vecf hn((size_t) (T * hc_dim));
    for (int64_t r = 0; r < T * hc; ++r) {
        rms_norm_row(h_in + r * n_embd, hn.data() + r * n_embd, n_embd, eps);
    }
    dump("norm", il, hn.data(), n_embd, hc, T);
    for (int64_t r = 0; r < T * hc; ++r) {
        const float * g = L.hnorm.data() + (r % hc) * n_embd;
        for (int64_t i = 0; i < n_embd; ++i) {
            hn[r * n_embd + i] = hn[r * n_embd + i] * g[i];
        }
    }
    dump("mtp_hnorm", il, hn.data(), n_embd, hc, T);
    vecf en((size_t) (T * n_embd));
    for (int64_t t = 0; t < T; ++t) {
        rms_norm_row(e.data() + t * n_embd, en.data() + t * n_embd, n_embd, eps);
    }
    dump("norm", il, en.data(), n_embd, T);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t i = 0; i < n_embd; ++i) {
            en[t * n_embd + i] = en[t * n_embd + i] * L.enorm[i];
        }
    }
    vecf cat((size_t) (T * hc * 2 * n_embd));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t s = 0; s < hc; ++s) {
            float * dst = cat.data() + (t * hc + s) * 2 * n_embd;
            std::copy(en.begin() + t * n_embd, en.begin() + (t + 1) * n_embd, dst);
            std::copy(hn.begin() + (t * hc + s) * n_embd, hn.begin() + (t * hc + s + 1) * n_embd, dst + n_embd);
        }
    }
    if (dumping()) {
        vecf rep((size_t) (T * hc_dim));
        for (int64_t r = 0; r < T * hc; ++r) {
            std::copy(en.begin() + (r / hc) * n_embd, en.begin() + (r / hc + 1) * n_embd, rep.begin() + r * n_embd);
        }
        dump("mtp_enorm", il, rep.data(), n_embd, hc, T);
    }

    // eh_proj([enorm(e); hnorm(h_s)]) for every stream s
    vecf res((size_t) (T * hc_dim));
    if (L.eh_proj) {
        matmul(L.eh_proj, cat.data(), 2 * n_embd, T * hc, res.data(), n_embd);
    } else {
        // eh_proj_embd(enorm(e)) once a token, eh_proj_hidden(hnorm(h_s)) a stream, added
        vecf pe((size_t) (T * n_embd));
        matmul(L.eh_proj_e, en.data(), n_embd, T, pe.data(), n_embd);
        matmul(L.eh_proj_h, hn.data(), n_embd, T * hc, res.data(), n_embd);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t s = 0; s < hc; ++s) {
                float * r = res.data() + (t * hc + s) * n_embd;
                for (int64_t i = 0; i < n_embd; ++i) {
                    r[i] += pe[(size_t) (t * n_embd + i)];
                }
            }
        }
    }
    dump("mtp_eh_proj", il, res.data(), n_embd, hc, T);

    vecf cur((size_t) (T * n_embd)), blk((size_t) (T * n_embd)), inject((size_t) (T * hc));
    hc_mix(res.data(), T, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di, il, "hc_mixed",
           il, cur.data(), inject.data());
    attn_layer(il, mem, mem.attn[0], n0, ub, cur.data(), blk.data());
    hc_combine(res.data(), blk.data(), inject.data(), T, il, "hc_combine");
    hc_mix(res.data(), T, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, il, "hc_mixed",
           il, cur.data(), inject.data());
    ffn_layer(il, ub, cur.data(), T, blk.data());
    hc_combine(res.data(), blk.data(), inject.data(), T, il, "hc_combine");

    if (!ub.out_rows.empty()) {
        const int64_t n_out = (int64_t) ub.out_rows.size();
        vecf          rows((size_t) (n_out * hc_dim));
        for (int64_t r = 0; r < n_out; ++r) {
            const int64_t t = ub.out_rows[(size_t) r];
            std::copy(res.begin() + t * hc_dim, res.begin() + (t + 1) * hc_dim, rows.begin() + r * hc_dim);
        }
        // the next draft step reads this residual as its h (only the output rows: embeddings_nextn_masked)
        dump("h_nextn", il, rows.data(), hc_dim, n_out);
        if (h_out) {
            std::copy(rows.begin(), rows.end(), h_out);
        }
        head(rows.data(), n_out, L.head_norm, L.head_down, L.head_up, mtp_output, il, logits);
    }
}


// ---------------------------------------------------------------------------------------------------------------
// cache maintenance

// keeps the first n_keep cells: their K/V and raw indexer keys, and the pooled keys of the blocks still complete
// (a block cut short is pooled again from its raw keys once it fills up)
void ref_engine::impl::truncate_mem(block_mem & mem, int64_t n_keep) const {
    n_keep = std::max<int64_t>(0, n_keep);
    if (n_keep >= (int64_t) mem.cells.size()) {
        return;
    }
    mem.cells.resize((size_t) n_keep);
    for (attn_cache & c : mem.attn) {
        c.k.resize((size_t) (n_keep * c.nkv));
        c.v.resize((size_t) (n_keep * c.nkv));
        if (c.qsa) {
            c.kraw.resize((size_t) (n_keep * idx_dim));
            c.kpool.resize((size_t) ((n_keep / kpool) * idx_dim));
        }
    }
}

namespace {

// index of the first cell at a position >= pos (the cells of a memory are in position order)
int64_t first_cell_at(const block_mem & mem, int32_t pos) {
    auto it = std::lower_bound(mem.cells.begin(), mem.cells.end(), pos,
                               [](const cell & c, int32_t p) { return c.pos < p; });
    return (int64_t) (it - mem.cells.begin());
}

constexpr uint32_t k_state_magic   = 0x53523451u;  // "Q4RS"
constexpr uint32_t k_state_version = 1;

}  // namespace

// ===============================================================================================================
// public interface

ref_engine::ref_engine(const model & m, const ref_options & opt) : p_(new impl(m, opt)) {}

ref_engine::~ref_engine() = default;

const model & ref_engine::mdl() const { return p_->m; }
const hparams & ref_engine::hp() const { return p_->hp; }
uint32_t ref_engine::n_vocab() const { return (uint32_t) p_->n_vocab; }
uint32_t ref_engine::n_embd() const { return (uint32_t) p_->n_embd; }
uint32_t ref_engine::hc_dim() const { return (uint32_t) p_->hc_dim; }
bool ref_engine::mtp_enabled() const { return p_->mtp_ok; }
int ref_engine::n_threads() const { return p_->tp.size(); }

int32_t ref_engine::seq_new() {
    impl & P = *p_;
    size_t id = 0;
    while (id < P.seqs.size() && P.seqs[id]) {
        ++id;
    }
    if (id == P.seqs.size()) {
        P.seqs.emplace_back();
    }
    auto st = std::unique_ptr<seq_state>(new seq_state());
    P.init_state(*st);
    P.seqs[id] = std::move(st);
    return (int32_t) id;
}

void ref_engine::seq_free(int32_t seq) {
    p_->get(seq);
    p_->seqs[(size_t) seq].reset();
}

void ref_engine::seq_clear(int32_t seq) {
    p_->init_state(p_->get(seq));
}

void ref_engine::seq_copy(int32_t src, int32_t dst) {
    const seq_state & s = p_->get(src);
    seq_state &       d = p_->get(dst);
    if (&s != &d) {
        d = s;
    }
}

bool ref_engine::seq_exists(int32_t seq) const {
    return seq >= 0 && (size_t) seq < p_->seqs.size() && p_->seqs[(size_t) seq] != nullptr;
}

int64_t ref_engine::seq_n_tokens(int32_t seq) const {
    return (int64_t) p_->get(seq).trunk.cells.size();
}

int32_t ref_engine::seq_pos_max(int32_t seq) const {
    return p_->get(seq).trunk.pos_max();
}

std::vector<uint8_t> ref_engine::seq_save(int32_t seq) const {
    const impl &      P  = *p_;
    const seq_state & st = P.get(seq);

    std::vector<uint8_t> out;
    writer               w{out};
    w.u32(k_state_magic);
    w.u32(k_state_version);
    // geometry the state is tied to
    w.u64((uint64_t) P.n_embd);
    w.u64((uint64_t) P.hc);
    w.u64((uint64_t) P.n_layer);
    w.u64((uint64_t) P.n_attn_slots);
    w.u64((uint64_t) P.n_gdn_slots);
    w.u64((uint64_t) P.idx_dim);
    w.u64((uint64_t) P.kpool);
    w.u64((uint64_t) P.cd);
    w.u64((uint64_t) P.d_conv);
    w.u64((uint64_t) P.Hv);
    w.u64((uint64_t) P.S);
    w.u64((uint64_t) P.ple_hist);
    w.u32(P.mtp_ok ? 1u : 0u);

    auto put_mem = [&](const block_mem & mem) {
        w.u64((uint64_t) mem.cells.size());
        for (const cell & c : mem.cells) {
            w.u32((uint32_t) c.tok);
            w.u32((uint32_t) c.pos);
            w.u32((uint32_t) c.y);
            w.u32((uint32_t) c.x);
        }
        w.u32((uint32_t) mem.attn.size());
        for (const attn_cache & c : mem.attn) {
            w.u64((uint64_t) c.nkv);
            w.vec(c.k);
            w.vec(c.v);
            w.vec(c.kraw);
            w.vec(c.kpool);
        }
    };
    put_mem(st.trunk);
    w.u32((uint32_t) st.gdn.size());
    for (const gdn_state & g : st.gdn) {
        w.vec(g.conv);
        w.vec(g.ssm);
    }
    w.vec(st.ple_conv);
    w.vec(st.last_h);
    put_mem(st.mtp);
    return out;
}

void ref_engine::seq_load(int32_t seq, const void * data, size_t n_bytes) {
    impl & P = *p_;
    P.get(seq);
    if (data == nullptr && n_bytes > 0) {
        throw error("sequence state: no data");
    }

    reader r{(const uint8_t *) data, n_bytes};
    if (r.u32() != k_state_magic) {
        throw error("sequence state: not a state of this engine");
    }
    if (r.u32() != k_state_version) {
        throw error("sequence state: unsupported version");
    }
    const uint64_t geo[] = {(uint64_t) P.n_embd, (uint64_t) P.hc,  (uint64_t) P.n_layer, (uint64_t) P.n_attn_slots,
                            (uint64_t) P.n_gdn_slots, (uint64_t) P.idx_dim, (uint64_t) P.kpool, (uint64_t) P.cd,
                            (uint64_t) P.d_conv, (uint64_t) P.Hv, (uint64_t) P.S, (uint64_t) P.ple_hist};
    for (uint64_t g : geo) {
        if (r.u64() != g) {
            throw error("sequence state: saved for a model of another geometry");
        }
    }
    if (r.u32() != (P.mtp_ok ? 1u : 0u)) {
        throw error("sequence state: saved with MTP " + std::string(P.mtp_ok ? "off" : "on") +
                    ", the engine runs with MTP " + std::string(P.mtp_ok ? "on" : "off"));
    }

    seq_state st;
    P.init_state(st);

    auto get_mem = [&](block_mem & mem) {
        const uint64_t n = r.u64();
        if (n > (r.n - r.off) / 16) {
            throw error("sequence state: truncated data");
        }
        mem.cells.resize((size_t) n);
        int32_t prev = std::numeric_limits<int32_t>::min();
        for (cell & c : mem.cells) {
            c.tok = (int32_t) r.u32();
            c.pos = (int32_t) r.u32();
            c.y   = (int32_t) r.u32();
            c.x   = (int32_t) r.u32();
            if (c.pos < 0 || c.pos < prev) {
                throw error("sequence state: cell positions out of order");
            }
            prev = c.pos;
        }
        if (r.u32() != (uint32_t) mem.attn.size()) {
            throw error("sequence state: a memory has an unexpected number of layers");
        }
        for (attn_cache & c : mem.attn) {
            if (r.u64() != (uint64_t) c.nkv) {
                throw error("sequence state: a layer has an unexpected width");
            }
            r.vec(c.k, n * (uint64_t) c.nkv);
            r.vec(c.v, n * (uint64_t) c.nkv);
            r.vec(c.kraw, c.qsa ? n * (uint64_t) P.idx_dim : 0);
            r.vec(c.kpool, c.qsa ? (n / (uint64_t) P.kpool) * (uint64_t) P.idx_dim : 0);
        }
    };
    get_mem(st.trunk);
    if (r.u32() != (uint32_t) st.gdn.size()) {
        throw error("sequence state: unexpected number of linear-attention layers");
    }
    for (gdn_state & g : st.gdn) {
        r.vec(g.conv, (uint64_t) (P.cd * (P.d_conv - 1)));
        r.vec(g.ssm, (uint64_t) (P.Hv * P.S * P.S));
    }
    r.vec(st.ple_conv, (uint64_t) (P.hc_dim * P.ple_hist));
    r.vec(st.last_h, (uint64_t) P.hc_dim);
    get_mem(st.mtp);
    if (r.off != r.n) {
        throw error("sequence state: trailing bytes");
    }
    *P.seqs[(size_t) seq] = std::move(st);
}

// --- the uncuttable part alone (a restore point) ---------------------------------------------------------------
// Layout, little-endian: u32 magic "Q4RF", u32 version, the twelve u64 of the geometry and the u32 MTP flag as in the
// whole state above, u64 n (the inputs it was saved at), u32 linear layers, per layer {u64 count, floats conv; u64
// count, floats S}, {u64 count, floats} the PLE convolution window, {u64 count, floats} the last hidden state.

namespace {
constexpr uint32_t k_fixed_magic   = 0x46523451u;  // "Q4RF"
constexpr uint32_t k_fixed_version = 1;
}  // namespace

std::vector<uint8_t> ref_engine::seq_save_fixed(int32_t seq) const {
    const impl &      P  = *p_;
    const seq_state & st = P.get(seq);

    std::vector<uint8_t> out;
    size_t               n_f = st.ple_conv.size() + st.last_h.size();
    for (const gdn_state & g : st.gdn) {
        n_f += g.conv.size() + g.ssm.size();
    }
    out.reserve(128 + 16 * st.gdn.size() + n_f * sizeof(float));
    writer w{out};
    w.u32(k_fixed_magic);
    w.u32(k_fixed_version);
    for (uint64_t g : {(uint64_t) P.n_embd, (uint64_t) P.hc, (uint64_t) P.n_layer, (uint64_t) P.n_attn_slots,
                       (uint64_t) P.n_gdn_slots, (uint64_t) P.idx_dim, (uint64_t) P.kpool, (uint64_t) P.cd,
                       (uint64_t) P.d_conv, (uint64_t) P.Hv, (uint64_t) P.S, (uint64_t) P.ple_hist}) {
        w.u64(g);
    }
    w.u32(P.mtp_ok ? 1u : 0u);
    w.u64((uint64_t) st.trunk.cells.size());
    w.u32((uint32_t) st.gdn.size());
    for (const gdn_state & g : st.gdn) {
        w.vec(g.conv);
        w.vec(g.ssm);
    }
    w.vec(st.ple_conv);
    w.vec(st.last_h);
    return out;
}

namespace {

// reads the header of a "Q4RF" record up to n; the reader is left at the layer count
template <class Impl> uint64_t fixed_header(const Impl & P, reader & r) {
    if (r.u32() != k_fixed_magic) {
        throw error("restore point: not a restore point of this engine");
    }
    if (r.u32() != k_fixed_version) {
        throw error("restore point: unsupported version");
    }
    const uint64_t geo[] = {(uint64_t) P.n_embd, (uint64_t) P.hc,  (uint64_t) P.n_layer, (uint64_t) P.n_attn_slots,
                            (uint64_t) P.n_gdn_slots, (uint64_t) P.idx_dim, (uint64_t) P.kpool, (uint64_t) P.cd,
                            (uint64_t) P.d_conv, (uint64_t) P.Hv, (uint64_t) P.S, (uint64_t) P.ple_hist};
    for (uint64_t g : geo) {
        if (r.u64() != g) {
            throw error("restore point: saved for a model of another geometry");
        }
    }
    if (r.u32() != (P.mtp_ok ? 1u : 0u)) {
        throw error("restore point: saved with the MTP block " + std::string(P.mtp_ok ? "off" : "on"));
    }
    return r.u64();
}

}  // namespace

int64_t ref_engine::fixed_n_tokens(const void * data, size_t n_bytes) const {
    return (int64_t) p_->fixed_read(data, n_bytes, nullptr);
}

// Reads and checks a "Q4RF" record whole; with st, moves its part into st (after the last check).
uint64_t ref_engine::impl::fixed_read(const void * data, size_t n_bytes, seq_state * st) const {
    if (data == nullptr) {
        throw error("restore point: no data");
    }
    reader         r{(const uint8_t *) data, n_bytes};
    const uint64_t n = fixed_header(*this, r);
    if (n > (uint64_t) std::numeric_limits<int32_t>::max()) {
        throw error("restore point: an impossible length");
    }
    if (st != nullptr && n > (uint64_t) st->trunk.cells.size()) {
        throw error("restore point: saved at " + std::to_string(n) + " inputs, the sequence holds " +
                    std::to_string(st->trunk.cells.size()));
    }
    std::vector<gdn_state> gdn((size_t) n_gdn_slots);
    vecf                   ple, last;
    if (r.u32() != (uint32_t) n_gdn_slots) {
        throw error("restore point: unexpected number of linear-attention layers");
    }
    for (gdn_state & g : gdn) {
        r.vec(g.conv, (uint64_t) (cd * (d_conv - 1)));
        r.vec(g.ssm, (uint64_t) (Hv * S * S));
    }
    r.vec(ple, (uint64_t) (hc_dim * ple_hist));
    r.vec(last, (uint64_t) hc_dim);
    if (r.off != r.n) {
        throw error("restore point: trailing bytes");
    }
    if (st != nullptr) {
        st->gdn.swap(gdn);
        st->ple_conv.swap(ple);
        st->last_h.swap(last);
    }
    return n;
}

void ref_engine::seq_cut_load(int32_t seq, const void * data, size_t n_bytes) {
    impl &         P  = *p_;
    seq_state &    st = P.get(seq);
    const uint64_t n  = P.fixed_read(data, n_bytes, &st);
    P.truncate_mem(st.trunk, (int64_t) n);
    if (P.mtp_ok) {
        P.truncate_mem(st.mtp, (int64_t) n);  // one cell per target input
    }
}

void ref_engine::forward(const std::vector<ref_span> & spans, ref_output * out, bool cvec, bool ablate) {
    impl & P = *p_;

    // input checks, before any state changes: positions are followed across the spans of a sequence
    {
        std::vector<std::pair<int32_t, int32_t>> last;  // (seq, t of its last row) in this call
        for (size_t si = 0; si < spans.size(); ++si) {
            const ref_span & sp  = spans[si];
            const std::string where = "ref_engine::forward: span " + std::to_string(si) + ": ";
            if (!seq_exists(sp.seq)) {
                throw error(where + "no sequence " + std::to_string(sp.seq));
            }
            if (sp.n < 0) {
                throw error(where + "negative length");
            }
            if (sp.n == 0) {
                continue;
            }
            if ((sp.tokens == nullptr) == (sp.embd == nullptr)) {
                throw error(where + "give either tokens or embedding rows");
            }
            if (sp.embd != nullptr && sp.pos == nullptr) {
                throw error(where + "embedding rows need explicit positions");
            }
            auto it = std::find_if(last.begin(), last.end(),
                                   [&](const std::pair<int32_t, int32_t> & e) { return e.first == sp.seq; });
            if (it == last.end()) {
                last.emplace_back(sp.seq, P.get(sp.seq).trunk.pos_max());
                it = last.end() - 1;
            }
            int32_t prev = it->second;
            for (int64_t i = 0; i < sp.n; ++i) {
                int32_t t;
                if (sp.tokens) {
                    const int32_t tok = sp.tokens[i];
                    if (tok < 0 || (int64_t) tok >= P.tok_embd.n_out) {
                        throw error(where + "token " + std::to_string(tok) + " is out of the vocabulary");
                    }
                    if (sp.pos) {
                        t = sp.pos[i];
                    } else {
                        if (prev == std::numeric_limits<int32_t>::max()) {
                            throw error(where + "position overflow");
                        }
                        t = prev + 1;
                    }
                    if (t < 0 || t <= prev) {
                        throw error(where + "token position " + std::to_string(t) +
                                    " does not come after the last position " + std::to_string(prev));
                    }
                } else {
                    t = sp.pos[4 * i];
                    if (t < 0 || t < prev) {
                        throw error(where + "embedding row position " + std::to_string(t) +
                                    " comes before the last position " + std::to_string(prev));
                    }
                }
                prev = t;
            }
            it->second = prev;
        }
    }

    if (out) {
        out->logits.assign(spans.size(), {});
    }

    struct cur_seq_guard {
        impl & P;
        ~cur_seq_guard() { P.cur_seq = -1; }
    } guard{P};

    for (size_t si = 0; si < spans.size(); ++si) {
        const ref_span & sp = spans[si];
        if (sp.n == 0) {
            continue;
        }
        seq_state & st = P.get(sp.seq);
        P.cur_seq      = sp.seq;
        int32_t prev   = st.trunk.pos_max();
        if (P.mtp_ok) {
            // the MTP block holds one cell per target token; cells a manual mtp_step left after them go first
            P.truncate_mem(st.mtp, (int64_t) st.trunk.cells.size());
        }

        for (int64_t b0 = 0; b0 < sp.n; b0 += (int64_t) P.opt.n_ubatch) {
            const int64_t T    = std::min<int64_t>((int64_t) P.opt.n_ubatch, sp.n - b0);
            const bool    last = b0 + T == sp.n;

            ubatch ub;
            ub.T      = T;
            ub.tokens = sp.tokens ? sp.tokens + b0 : nullptr;
            ub.embd   = sp.embd ? sp.embd + b0 * P.n_embd : nullptr;
            ub.pin.resize((size_t) T);
            ub.prope.resize((size_t) T);
            ub.tok.resize((size_t) T);
            for (int64_t t = 0; t < T; ++t) {
                std::array<int32_t, 4> p;
                if (ub.tokens) {
                    const int32_t pt = sp.pos ? sp.pos[b0 + t] : prev + 1;
                    // a text position expands to [p, p, p, 0] (llama_batch_allocr)
                    p           = {pt, pt, pt, 0};
                    ub.prope[t] = p;
                    ub.tok[t]   = ub.tokens[t];
                } else {
                    const int32_t * q = sp.pos + 4 * (b0 + t);
                    p                 = {q[0], q[1], q[2], q[3]};
                    // rotary sections read [z, y, x, t] for embedding rows of a "zyxt" model
                    ub.prope[t] = P.sec_zyxt ? std::array<int32_t, 4>{q[3], q[1], q[2], q[0]} : p;
                    ub.tok[t]   = P.ple_embd_tok;
                }
                ub.pin[t] = p;
                prev      = p[0];
            }
            if (sp.logits == ref_logits::all) {
                for (int64_t t = 0; t < T; ++t) {
                    ub.out_rows.push_back(t);
                }
            } else if (sp.logits == ref_logits::last && last) {
                ub.out_rows.push_back(T - 1);
            }

            vecf logits(ub.out_rows.size() * (size_t) P.n_vocab);
            vecf h_rows;
            vecf pending;
            if (P.mtp_ok) {
                pending = st.last_h;
            }
            P.trunk_ubatch(st, ub, logits.data(), P.mtp_ok ? &h_rows : nullptr, cvec, ablate);
            if (out && !logits.empty()) {
                auto & dst = out->logits[si];
                dst.insert(dst.end(), logits.begin(), logits.end());
            }

            if (P.mtp_ok) {
                // draft-mtp process(): token i of the batch pairs with the target's hidden state of token i-1,
                // the first one with the state left by the previous batch; no logits
                vecf h_in((size_t) (T * P.hc_dim));
                std::copy(pending.begin(), pending.end(), h_in.begin());
                std::copy(h_rows.begin(), h_rows.begin() + (T - 1) * P.hc_dim, h_in.begin() + P.hc_dim);
                ubatch mub   = ub;
                mub.out_rows = {};
                P.mtp_ubatch(st, mub, h_in.data(), nullptr, nullptr);
            }
        }
    }
}

void ref_engine::set_steer(const steer_table & t) {
    impl & P = *p_;
    if (t.n_embd != (int32_t) P.n_embd) {
        throw error("steering: a direction of " + std::to_string(t.n_embd) + " values; the model's hidden size is " +
                    std::to_string((long long) P.n_embd));
    }
    if ((int64_t) t.scale.size() != P.n_layer) {
        throw error("steering: the table holds " + std::to_string(t.scale.size()) + " layers; the model has " +
                    std::to_string((long long) P.n_layer));
    }
    if (t.dir.size() < t.scale.size() * (size_t) t.n_embd) {
        throw error("steering: the table's directions are shorter than its layers and hidden size");
    }
    P.steer[(int) t.kind] = t;
}

void ref_engine::clear_steer(steer_kind kind) { p_->steer[(int) kind] = steer_table(); }

bool ref_engine::has_steer(steer_kind kind) const { return p_->steer[(int) kind].n_embd > 0; }

std::vector<float> ref_engine::forward_tokens(int32_t seq, const std::vector<int32_t> & tokens, ref_logits logits,
                                             bool cvec, bool ablate) {
    ref_span sp;
    sp.seq    = seq;
    sp.n      = (int64_t) tokens.size();
    sp.tokens = tokens.data();
    sp.logits = logits;
    ref_output out;
    forward({sp}, &out, cvec, ablate);
    return std::move(out.logits[0]);
}

std::vector<float> ref_engine::last_hidden(int32_t seq) const {
    return p_->get(seq).last_h;
}

void ref_engine::mtp_step(int32_t seq, int32_t token, int32_t pos, const float * h, float * logits, float * h_out) {
    impl & P = *p_;
    if (!P.mtp_ok) {
        throw error("ref_engine: MTP is not enabled (ref_options.mtp)");
    }
    seq_state & st = P.get(seq);
    if (token < 0 || (int64_t) token >= P.tok_embd.n_out) {
        throw error("ref_engine::mtp_step: token " + std::to_string(token) + " is out of the vocabulary");
    }
    if (pos < 0 || pos <= st.mtp.pos_max()) {
        throw error("ref_engine::mtp_step: position " + std::to_string(pos) + " does not come after the MTP cache");
    }
    if (h == nullptr) {
        throw error("ref_engine::mtp_step: no hidden state");
    }

    ubatch ub;
    ub.T        = 1;
    ub.tokens   = &token;
    ub.pin      = {std::array<int32_t, 4>{pos, pos, pos, 0}};
    ub.prope    = ub.pin;
    ub.tok      = {token};
    ub.out_rows = {0};

    vecf lg(logits ? 0 : (size_t) P.n_vocab), ho(h_out ? 0 : (size_t) P.hc_dim);
    struct cur_seq_guard {
        impl & P;
        ~cur_seq_guard() { P.cur_seq = -1; }
    } guard{P};
    P.cur_seq = seq;
    P.mtp_ubatch(st, ub, h, logits ? logits : lg.data(), h_out ? h_out : ho.data());
}

void ref_engine::mtp_rollback(int32_t seq, int32_t pos) {
    impl & P = *p_;
    if (!P.mtp_ok) {
        throw error("ref_engine: MTP is not enabled (ref_options.mtp)");
    }
    seq_state & st = P.get(seq);
    P.truncate_mem(st.mtp, first_cell_at(st.mtp, pos));
}

ref_draft ref_engine::mtp_draft(int32_t seq, int32_t id_last, int n_max, float p_min, bool keep_logits) {
    impl & P = *p_;
    if (!P.mtp_ok) {
        throw error("ref_engine: MTP is not enabled (ref_options.mtp)");
    }
    seq_state &   st   = P.get(seq);
    const int32_t pos0 = st.trunk.pos_max() + 1;

    // the MTP cache holds what the target holds; whatever an earlier draft left after it goes first
    P.truncate_mem(st.mtp, first_cell_at(st.mtp, pos0));
    const int64_t n_keep = (int64_t) st.mtp.cells.size();

    ref_draft d;
    vecf      h = st.last_h, h_next((size_t) P.hc_dim), lg((size_t) P.n_vocab);
    int32_t   tok = id_last;
    std::vector<int32_t> ord((size_t) P.n_vocab);
    try {
        for (int i = 0; i < n_max; ++i) {
            mtp_step(seq, tok, pos0 + i, h.data(), lg.data(), h_next.data());

            // the draft sampler: top 10 by logit (ties to the lower id), softmax over them in float
            const int64_t k = std::min<int64_t>(10, P.n_vocab);
            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), [&](int32_t a, int32_t b) {
                return lg[(size_t) a] > lg[(size_t) b] || (lg[(size_t) a] == lg[(size_t) b] && a < b);
            });
            const float mx  = lg[(size_t) ord[0]];
            float       sum = 0.0f;
            for (int64_t j = 0; j < k; ++j) {
                sum += std::exp(lg[(size_t) ord[(size_t) j]] - mx);
            }
            const float p_top = 1.0f / sum;
            if (p_top < p_min) {
                break;
            }
            d.tokens.push_back(ord[0]);
            d.p_top.push_back(p_top);
            if (keep_logits) {
                d.logits.push_back(lg);
            }
            tok = ord[0];
            h.swap(h_next);
        }
    } catch (...) {
        P.truncate_mem(st.mtp, n_keep);
        throw;
    }
    P.truncate_mem(st.mtp, n_keep);
    return d;
}

void ref_engine::set_dump(ref_dump_fn fn) {
    p_->dump_fn = std::move(fn);
}

void ref_engine::set_layer_tap(ref_layer_fn fn) {
    p_->layer_fn = std::move(fn);
}

void ref_engine::set_qsa_select(ref_qsa_fn fn) {
    p_->qsa_fn = std::move(fn);
}

void ref_engine::set_moe_select(ref_moe_fn fn) {
    p_->moe_fn = std::move(fn);
}

}  // namespace q4
