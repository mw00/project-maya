// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// Clean-room DFlash2 speculative drafter for plug-in modules (e.g., GLM-5.3-Flash).
// Supports dynamic GGUF geometry (causal=false non-causal block attention for GLM-5.3-Flash
// as well as causal=true, optional grouped convolutions, and optional candidate selector),
// consumes committed target hidden-state taps via module_backend::dflash_read, and projects
// logits through the target backend's own embedding & LM head.

#include "src/draft/module_dflash2.h"

#include "cpu/q4_cpu.h"
#include "gpu/q4a_dflash2.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_norm.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_threads.h"
#include "src/exec/module_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::draft {
namespace {

void rms_norm_row(const float *x, const float *w, uint32_t n, float eps, float *y) {
    double sq = 0.0;
    for (uint32_t i = 0; i < n; ++i) sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(n)) + eps);
    for (uint32_t i = 0; i < n; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

void rope_neox_inplace(float *vec, uint32_t dim, int64_t pos, float theta) {
    const uint32_t half = dim / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        const double inv_freq = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(i) / static_cast<double>(dim));
        const double ang      = static_cast<double>(pos) * inv_freq;
        const float  c        = static_cast<float>(std::cos(ang));
        const float  s        = static_cast<float>(std::sin(ang));
        const float  x0       = vec[i];
        const float  x1       = vec[i + half];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

void decode_tensor_f32(const q4::gguf_tensor *t, std::vector<float> &out) {
    if (!t) throw q4::error("ModuleDFlash2: null tensor");
    int64_t total = 1;
    for (uint32_t d = 0; d < t->n_dims; ++d) total *= t->ne[d];
    out.resize(static_cast<size_t>(total));
    if (t->type == q4::T_F32) {
        std::memcpy(out.data(), t->data, static_cast<size_t>(total) * sizeof(float));
        return;
    }
    const int64_t cols = t->ne[0];
    const int64_t rows = total / cols;
    const size_t  rb   = q4::row_bytes(t->type, cols);
    for (int64_t r = 0; r < rows; ++r) {
        q4::dequantize_row(t->type, t->data + static_cast<size_t>(r) * rb, out.data() + static_cast<size_t>(r) * cols,
                           cols);
    }
}

void decode_row_f32(const q4::gguf_tensor *t, int64_t row, float *dst) {
    const int64_t cols = t->ne[0];
    const size_t  rb   = q4::row_bytes(t->type, cols);
    const uint8_t *src = t->data + static_cast<size_t>(row) * rb;
    if (t->type == q4::T_F32) {
        std::memcpy(dst, src, static_cast<size_t>(cols) * sizeof(float));
    } else {
        q4::dequantize_row(t->type, src, dst, cols);
    }
}

float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

}  // namespace

struct ModuleDFlash2Drafter::Impl {
    struct DevBuf {
        void  *ptr   = nullptr;
        size_t bytes = 0;
    };

    struct Layer {
        std::vector<float> attn_norm, ffn_norm;
        std::vector<float> q_norm, k_norm;
        std::vector<float> attn_conv_base, ffn_conv_base;
        const q4::gguf_tensor *attn_conv_proj = nullptr;
        const q4::gguf_tensor *ffn_conv_proj  = nullptr;
        const q4::gguf_tensor *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
        const q4::gguf_tensor *wgate = nullptr, *wup = nullptr, *wdown = nullptr;

        // GPU-resident copies (non-null when gpu_active == true).
        float    *d_attn_norm      = nullptr;
        float    *d_ffn_norm       = nullptr;
        float    *d_q_norm         = nullptr;
        float    *d_k_norm         = nullptr;
        float    *d_attn_conv_base = nullptr;
        float    *d_ffn_conv_base  = nullptr;
        q4_wdesc  d_attn_conv_proj{};
        q4_wdesc  d_ffn_conv_proj{};
        q4_wdesc  d_wq{}, d_wk{}, d_wv{}, d_wo{};
        q4_wdesc  d_wgate{}, d_wup{}, d_wdown{};
        uint16_t *d_kv_k           = nullptr;  // [kv_cap, n_kv * head_dim] BF16 ring
        uint16_t *d_kv_v           = nullptr;  // [kv_cap, n_kv * head_dim] BF16 ring
    };

    struct KvRing {
        std::vector<float> k;  // [cap, n_kv * head_dim]
        std::vector<float> v;  // [cap, n_kv * head_dim]
    };

    struct SeqKvState {
        std::vector<KvRing> kv;
        int64_t kv_start = 0;
        int64_t kv_end   = 0;
    };

    std::unique_ptr<q4::gguf_model_file> file;
    q4::backend *target = nullptr;
    const q4::cpu::lane &cpu_lane;
    std::unique_ptr<q4::thread_pool> pool;
    ModuleDFlash2Info info{};
    float rope_theta     = 10000.0f;
    float rms_eps        = 1e-6f;
    uint32_t conv_k      = 0;
    uint32_t conv_grp    = 0;
    uint32_t sel_rank    = 0;
    uint32_t sel_top_k   = 0;

    const q4::gguf_tensor *fc = nullptr;
    const q4::gguf_tensor *sel_hidden = nullptr;
    const q4::gguf_tensor *sel_pred   = nullptr;
    const q4::gguf_tensor *sel_succ   = nullptr;
    std::vector<float> enc_norm, out_norm;
    std::vector<Layer> layers;
    std::unordered_map<int32_t, SeqKvState> seq_kv;
    std::vector<float> tap_scratch;

    // GPU-resident execution state (active when target is a GPU module_backend).
    bool gpu_active = false;
    int32_t gpu_kv_seq = -1;
    maya::exec::module_dflash_gpu_ctx gctx{};
    uint32_t kv_cap = 0;
    std::vector<void *> gpu_static_ptrs;
    std::vector<float>  mask_embd;
    std::vector<float>  h_embd_buf;
    std::vector<float>  h_rope_buf;

    q4_wdesc d_fc{};
    q4_wdesc d_sel_hidden{};
    float   *d_enc_norm   = nullptr;
    float   *d_out_norm   = nullptr;
    float   *d_h          = nullptr;
    float   *d_x_norm     = nullptr;
    float   *d_conv_coeff = nullptr;
    float   *d_q          = nullptr;
    float   *d_k          = nullptr;
    float   *d_v          = nullptr;
    float   *d_attn_out   = nullptr;
    float   *d_proj_out   = nullptr;
    float   *d_gate       = nullptr;
    float   *d_up         = nullptr;
    float   *d_ffn_act    = nullptr;
    float   *d_h_pred     = nullptr;
    float   *d_gate_h     = nullptr;

    DevBuf d_taps{};
    DevBuf d_ctx_proj{};
    DevBuf d_ctx_k{};
    DevBuf d_ctx_v{};
    DevBuf d_rope{};

    ~Impl() { release_gpu(); }

    void release_gpu() noexcept {
        if (!gctx.ops) return;
        try {
            gctx.ops->sync(gctx.launch);
        } catch (...) {
        }
        auto free_buf = [&](DevBuf &b) noexcept {
            if (b.ptr) {
                try {
                    gctx.ops->release(gctx.dev, b.ptr, q4_mem::device);
                } catch (...) {
                }
                b.ptr   = nullptr;
                b.bytes = 0;
            }
        };
        free_buf(d_taps);
        free_buf(d_ctx_proj);
        free_buf(d_ctx_k);
        free_buf(d_ctx_v);
        free_buf(d_rope);
        for (void *p : gpu_static_ptrs) {
            if (p) {
                try {
                    gctx.ops->release(gctx.dev, p, q4_mem::device);
                } catch (...) {
                }
            }
        }
        gpu_static_ptrs.clear();
        gpu_active        = false;
        info.gpu_resident = false;
        gctx.ops          = nullptr;
    }

    void *gpu_alloc_static(size_t bytes) {
        if (bytes == 0u) return nullptr;
        void *p = gctx.ops->alloc(gctx.dev, bytes, q4_mem::device);
        gpu_static_ptrs.push_back(p);
        return p;
    }

    float *gpu_ensure_f32(DevBuf &buf, size_t n_floats) {
        const size_t need = n_floats * sizeof(float);
        if (need == 0u) return nullptr;
        if (buf.bytes < need) {
            if (buf.ptr) {
                gctx.ops->sync(gctx.launch);
                gctx.ops->release(gctx.dev, buf.ptr, q4_mem::device);
                buf.ptr   = nullptr;
                buf.bytes = 0;
            }
            buf.ptr   = gctx.ops->alloc(gctx.dev, need, q4_mem::device);
            buf.bytes = need;
        }
        return static_cast<float *>(buf.ptr);
    }

    float *gpu_upload_f32(const std::vector<float> &v) {
        if (v.empty()) return nullptr;
        const size_t bytes = v.size() * sizeof(float);
        float *p           = static_cast<float *>(gpu_alloc_static(bytes));
        gctx.ops->copy(gctx.launch, p, v.data(), bytes);
        return p;
    }

    q4_wdesc gpu_upload_mat(const q4::gguf_tensor *t) {
        if (!t || t->n_dims != 2) throw q4::error("ModuleDFlash2: expected 2D weight tensor for GPU upload");
        const int64_t n_in  = t->ne[0];
        const int64_t n_out = t->ne[1];
        const size_t  rb    = q4::row_bytes(t->type, n_in);
        const size_t  bytes = rb * static_cast<size_t>(n_out);
        uint8_t      *p     = static_cast<uint8_t *>(gpu_alloc_static(bytes));
        gctx.ops->copy(gctx.launch, p, t->data, bytes);
        q4_wdesc w{};
        w.type          = t->type;
        w.n_in          = static_cast<int32_t>(n_in);
        w.n_out         = static_cast<int32_t>(n_out);
        w.row_bytes     = rb;
        w.data          = p;
        w.scale         = 1.0f;
        w.expert_stride = 0;
        return w;
    }

    void gpu_mm(const q4_wdesc &w, const float *x, float *y, uint32_t n_rows) {
        q4a_mm a{};
        a.w     = w;
        a.x     = x;
        a.ldx   = w.n_in;
        a.y     = y;
        a.ldy   = w.n_out;
        a.T     = static_cast<int32_t>(n_rows);
        a.alpha = 1.0f;
        a.epi   = q4_epi_none;
        gctx.ops->mm(gctx.launch, a);
    }

    void gpu_norm(const float *x, float *y, uint32_t rows, uint32_t n, const float *w,
                  const float *rope = nullptr, uint32_t rope_rows_per = 1u) {
        q4a_norm a{};
        a.x             = x;
        a.ldx           = static_cast<int32_t>(n);
        a.y             = y;
        a.ldy           = static_cast<int32_t>(n);
        a.rows          = static_cast<int32_t>(rows);
        a.n             = static_cast<int32_t>(n);
        a.eps           = rms_eps;
        a.w             = w;
        a.w_groups      = 1;
        a.post          = 1.0f;
        a.rope          = rope;
        a.rope_ld       = rope ? static_cast<int32_t>(n) : 0;
        a.rope_rows_per = static_cast<int32_t>(rope_rows_per);
        a.n_rot         = rope ? static_cast<int32_t>(n) : 0;
        gctx.ops->norm(gctx.launch, a);
    }

    void gpu_rope(const float *x, float *y, uint32_t rows, uint32_t n, const float *rope, uint32_t rope_rows_per) {
        q4a_rope a{};
        a.x             = x;
        a.ldx           = static_cast<int32_t>(n);
        a.y             = y;
        a.ldy           = static_cast<int32_t>(n);
        a.rows          = static_cast<int32_t>(rows);
        a.n             = static_cast<int32_t>(n);
        a.rope          = rope;
        a.rope_ld       = static_cast<int32_t>(n);
        a.rope_rows_per = static_cast<int32_t>(rope_rows_per);
        a.n_rot         = static_cast<int32_t>(n);
        gctx.ops->rope(gctx.launch, a);
    }

    void gpu_elem(int32_t op, const float *a_ptr, const float *b_ptr, float *y_ptr, uint32_t rows, uint32_t n) {
        q4a_elem e{};
        e.op    = op;
        e.a     = a_ptr;
        e.lda   = static_cast<int32_t>(n);
        e.b     = b_ptr;
        e.ldb   = static_cast<int32_t>(n);
        e.y     = y_ptr;
        e.ldy   = static_cast<int32_t>(n);
        e.rows  = static_cast<int32_t>(rows);
        e.n     = static_cast<int32_t>(n);
        e.alpha = 1.0f;
        gctx.ops->elem(gctx.launch, e);
    }

    float *upload_rope_table(int64_t pos0, uint32_t count) {
        const uint32_t D    = info.head_dim;
        const uint32_t half = D / 2u;
        h_rope_buf.resize(static_cast<size_t>(count) * D);
        for (uint32_t t = 0; t < count; ++t) {
            const int64_t pos = pos0 + static_cast<int64_t>(t);
            float *row        = h_rope_buf.data() + static_cast<size_t>(t) * D;
            for (uint32_t i = 0; i < half; ++i) {
                const double inv_freq =
                    std::pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(i) / static_cast<double>(D));
                const double ang = static_cast<double>(pos) * inv_freq;
                row[2u * i]      = static_cast<float>(std::cos(ang));
                row[2u * i + 1u] = static_cast<float>(std::sin(ang));
            }
        }
        float *d_ptr = gpu_ensure_f32(d_rope, h_rope_buf.size());
        gctx.ops->copy(gctx.launch, d_ptr, h_rope_buf.data(), h_rope_buf.size() * sizeof(float));
        return d_ptr;
    }

    void init_gpu() {
        const char *force_cpu = std::getenv("MAYA_DFLASH2_CPU");
        if (force_cpu != nullptr && force_cpu[0] == '1') return;
        if (!maya::exec::module_get_dflash_gpu_ctx(*target, gctx) || gctx.ops == nullptr) return;
        if ((info.head_dim & 1u) != 0u) {
            gctx.ops = nullptr;
            return;
        }
        try {
            const uint32_t B      = info.block_size;
            const uint32_t E      = info.n_embd;
            const uint32_t q_dim  = info.n_head * info.head_dim;
            const uint32_t kv_dim = info.n_kv * info.head_dim;
            const uint32_t conv_G = (conv_k > 0u && conv_grp > 0u) ? (E / conv_grp) : 0u;
            kv_cap                = info.window + B;

            d_fc = gpu_upload_mat(fc);
            if (!enc_norm.empty()) d_enc_norm = gpu_upload_f32(enc_norm);
            if (!out_norm.empty()) d_out_norm = gpu_upload_f32(out_norm);
            if (sel_hidden && sel_pred && sel_succ && sel_rank > 0u) {
                d_sel_hidden = gpu_upload_mat(sel_hidden);
            }

            const size_t kv_ring_bytes = static_cast<size_t>(kv_cap) * kv_dim * sizeof(uint16_t);
            for (uint32_t il = 0; il < info.n_layer; ++il) {
                Layer &L      = layers[il];
                L.d_attn_norm = gpu_upload_f32(L.attn_norm);
                L.d_ffn_norm  = gpu_upload_f32(L.ffn_norm);
                if (!L.q_norm.empty()) L.d_q_norm = gpu_upload_f32(L.q_norm);
                if (!L.k_norm.empty()) L.d_k_norm = gpu_upload_f32(L.k_norm);
                if (!L.attn_conv_base.empty()) L.d_attn_conv_base = gpu_upload_f32(L.attn_conv_base);
                if (!L.ffn_conv_base.empty()) L.d_ffn_conv_base = gpu_upload_f32(L.ffn_conv_base);
                if (L.attn_conv_proj != nullptr) L.d_attn_conv_proj = gpu_upload_mat(L.attn_conv_proj);
                if (L.ffn_conv_proj != nullptr) L.d_ffn_conv_proj = gpu_upload_mat(L.ffn_conv_proj);
                L.d_wq    = gpu_upload_mat(L.wq);
                L.d_wk    = gpu_upload_mat(L.wk);
                L.d_wv    = gpu_upload_mat(L.wv);
                L.d_wo    = gpu_upload_mat(L.wo);
                L.d_wgate = gpu_upload_mat(L.wgate);
                L.d_wup   = gpu_upload_mat(L.wup);
                L.d_wdown = gpu_upload_mat(L.wdown);
                L.d_kv_k  = static_cast<uint16_t *>(gpu_alloc_static(kv_ring_bytes));
                L.d_kv_v  = static_cast<uint16_t *>(gpu_alloc_static(kv_ring_bytes));
            }

            d_h        = static_cast<float *>(gpu_alloc_static(static_cast<size_t>(B) * E * sizeof(float)));
            d_x_norm   = static_cast<float *>(gpu_alloc_static(static_cast<size_t>(B) * E * sizeof(float)));
            d_q        = static_cast<float *>(gpu_alloc_static(static_cast<size_t>(B) * q_dim * sizeof(float)));
            d_k        = static_cast<float *>(gpu_alloc_static(static_cast<size_t>(B) * kv_dim * sizeof(float)));
            d_v        = static_cast<float *>(gpu_alloc_static(static_cast<size_t>(B) * kv_dim * sizeof(float)));
            d_attn_out = static_cast<float *>(gpu_alloc_static(static_cast<size_t>(B) * q_dim * sizeof(float)));
            d_proj_out = static_cast<float *>(gpu_alloc_static(static_cast<size_t>(B) * E * sizeof(float)));
            d_gate     = static_cast<float *>(gpu_alloc_static(static_cast<size_t>(B) * info.n_ff * sizeof(float)));
            d_up       = static_cast<float *>(gpu_alloc_static(static_cast<size_t>(B) * info.n_ff * sizeof(float)));
            d_ffn_act  = static_cast<float *>(gpu_alloc_static(static_cast<size_t>(B) * info.n_ff * sizeof(float)));
            d_h_pred   = static_cast<float *>(gpu_alloc_static(static_cast<size_t>(B - 1u) * E * sizeof(float)));
            if (conv_G > 0u) {
                d_conv_coeff = static_cast<float *>(
                    gpu_alloc_static(static_cast<size_t>(B) * 2u * conv_k * conv_G * sizeof(float)));
            }
            if (sel_hidden && sel_pred && sel_succ && sel_rank > 0u) {
                d_gate_h =
                    static_cast<float *>(gpu_alloc_static(static_cast<size_t>(B - 1u) * sel_rank * sizeof(float)));
            }

            mask_embd.resize(E);
            maya::exec::module_decode_tok_embd(*target, static_cast<uint32_t>(info.mask_token_id), mask_embd.data());
            h_embd_buf.resize(static_cast<size_t>(B) * E);
            for (uint32_t i = 1u; i < B; ++i) {
                std::memcpy(h_embd_buf.data() + static_cast<size_t>(i) * E, mask_embd.data(),
                            static_cast<size_t>(E) * sizeof(float));
            }
            gctx.ops->sync(gctx.launch);
            gpu_active        = true;
            info.gpu_resident = true;
        } catch (...) {
            release_gpu();
            throw;
        }
    }

    void matmul_rows(const q4::gguf_tensor *w, const float *x, uint32_t n_rows, float *y) const {
        if (!w || w->n_dims != 2) throw q4::error("ModuleDFlash2: expected 2D weight tensor");
        const int64_t n_in  = w->ne[0];
        const int64_t n_out = w->ne[1];
        q4::cpu::wmat_view view{};
        view.data  = w->data;
        view.type  = w->type;
        view.n_in  = n_in;
        view.n_out = n_out;
        view.rb    = q4::row_bytes(w->type, n_in);
        q4::cpu::matmul(cpu_lane, pool.get(), view, x, n_in, static_cast<int64_t>(n_rows), y, n_out);
    }

    Impl(const std::string &draft_path, q4::backend &target_be, int threads)
        : Impl(q4::gguf_model_file::open(draft_path), target_be, threads) {}

    Impl(std::unique_ptr<q4::gguf_model_file> opened_file, q4::backend &target_be, int threads)
        : file(std::move(opened_file)),
          target(&target_be),
          cpu_lane(q4::cpu::default_lane()),
          pool(std::make_unique<q4::thread_pool>(threads > 0 ? threads : 0)) {
        if (!file) throw q4::error("ModuleDFlash2: null opened draft file");
        std::string arch;
        if (!file->get("general.architecture", arch) || arch != "dflash") {
            throw q4::error("ModuleDFlash2: expected general.architecture == 'dflash', got '" + arch + "'");
        }
        auto need_u32 = [&](const char *k) -> uint32_t {
            uint32_t v = 0;
            if (!file->get(std::string("dflash.") + k, v) || v == 0u) {
                throw q4::error(std::string("ModuleDFlash2: missing or invalid dflash.") + k);
            }
            return v;
        };
        auto opt_u32 = [&](const char *k, uint32_t fb) -> uint32_t {
            uint32_t v = 0;
            return file->get(std::string("dflash.") + k, v) ? v : fb;
        };
        auto opt_f32 = [&](const char *k, float fb) -> float {
            float v = 0.0f;
            return file->get(std::string("dflash.") + k, v) ? v : fb;
        };

        info.n_layer    = need_u32("block_count");
        info.n_embd     = need_u32("embedding_length");
        info.n_ff       = need_u32("feed_forward_length");
        info.n_head     = need_u32("attention.head_count");
        info.n_kv       = opt_u32("attention.head_count_kv", info.n_head);
        info.head_dim   = opt_u32("attention.key_length", info.n_embd / info.n_head);
        info.block_size = opt_u32("block_size", 5u);
        info.window     = opt_u32("attention.sliding_window", 2048u);
        if (info.window == 0u) info.window = 2048u;
        rope_theta      = opt_f32("rope.freq_base", 10000.0f);
        rms_eps         = opt_f32("attention.layer_norm_rms_epsilon", 1e-6f);
        conv_k          = opt_u32("conv_kernel_size", 0u);
        conv_grp        = opt_u32("conv_group_size", 0u);
        sel_rank        = opt_u32("selector_rank", 0u);
        sel_top_k       = opt_u32("selector_top_k", 16u);

        bool causal_b = false;
        if (file->get("dflash.attention.causal", causal_b)) {
            info.causal = causal_b;
        } else {
            uint32_t cu = 0;
            info.causal = file->get("dflash.attention.causal", cu) && cu != 0u;
        }
        int32_t mtok = 0;
        if (file->get("tokenizer.ggml.mask_token_id", mtok)) {
            info.mask_token_id = mtok;
        } else {
            uint32_t mu = 0;
            info.mask_token_id = file->get("tokenizer.ggml.mask_token_id", mu) ? static_cast<int32_t>(mu) : 0;
        }
        if (!file->get_arr("dflash.target_layers", info.target_layers) || info.target_layers.empty()) {
            throw q4::error("ModuleDFlash2: missing dflash.target_layers");
        }

        const q4::backend_info bi = target->info();
        info.vocab_size = static_cast<uint32_t>(bi.n_vocab);
        if (static_cast<int64_t>(info.n_embd) != bi.n_embd) {
            throw q4::error("ModuleDFlash2: hidden size " + std::to_string(info.n_embd) +
                            " does not match target " + std::to_string(bi.n_embd));
        }
        if (info.n_head % info.n_kv != 0u || info.block_size < 2u || info.block_size > 16u ||
            info.mask_token_id < 0 || static_cast<uint32_t>(info.mask_token_id) >= info.vocab_size) {
            throw q4::error("ModuleDFlash2: invalid head/block/mask geometry");
        }

        auto req_t = [&](const std::string &name) -> const q4::gguf_tensor * {
            const q4::gguf_tensor *t = file->tensor(name);
            if (!t) throw q4::error("ModuleDFlash2: missing tensor " + name);
            return t;
        };

        fc = req_t("fc.weight");
        const int64_t want_fc_in = static_cast<int64_t>(info.n_embd) * static_cast<int64_t>(info.target_layers.size());
        if (fc->n_dims != 2 || fc->ne[0] != want_fc_in || fc->ne[1] != static_cast<int64_t>(info.n_embd)) {
            throw q4::error("ModuleDFlash2: unexpected fc.weight shape " + fc->shape_str());
        }
        if (const q4::gguf_tensor *t = file->tensor("enc.output_norm.weight")) decode_tensor_f32(t, enc_norm);
        if (const q4::gguf_tensor *t = file->tensor("output_norm.weight")) decode_tensor_f32(t, out_norm);
        sel_hidden = file->tensor("selector_hidden.weight");
        sel_pred   = file->tensor("selector_predecessor.weight");
        sel_succ   = file->tensor("selector_successor.weight");
        if (sel_hidden && sel_pred && sel_succ) {
            if (sel_rank == 0u) sel_rank = static_cast<uint32_t>(sel_hidden->ne[1]);
            if (sel_top_k == 0u) sel_top_k = 16u;
            if (sel_hidden->n_dims != 2 || sel_hidden->ne[0] != static_cast<int64_t>(info.n_embd) ||
                sel_hidden->ne[1] != static_cast<int64_t>(sel_rank) ||
                sel_pred->n_dims != 2 || sel_pred->ne[0] != static_cast<int64_t>(sel_rank) ||
                sel_pred->ne[1] != static_cast<int64_t>(info.vocab_size) ||
                sel_succ->n_dims != 2 || sel_succ->ne[0] != static_cast<int64_t>(sel_rank) ||
                sel_succ->ne[1] != static_cast<int64_t>(info.vocab_size)) {
                sel_hidden = sel_pred = sel_succ = nullptr;
            }
        } else {
            sel_hidden = sel_pred = sel_succ = nullptr;
        }

        layers.resize(info.n_layer);
        for (uint32_t il = 0; il < info.n_layer; ++il) {
            Layer &L = layers[il];
            const std::string p = "blk." + std::to_string(il) + ".";
            decode_tensor_f32(req_t(p + "attn_norm.weight"), L.attn_norm);
            decode_tensor_f32(req_t(p + "ffn_norm.weight"), L.ffn_norm);
            if (const q4::gguf_tensor *t = file->tensor(p + "attn_q_norm.weight")) decode_tensor_f32(t, L.q_norm);
            if (const q4::gguf_tensor *t = file->tensor(p + "attn_k_norm.weight")) decode_tensor_f32(t, L.k_norm);
            if (const q4::gguf_tensor *t = file->tensor(p + "attn_conv_base")) decode_tensor_f32(t, L.attn_conv_base);
            if (const q4::gguf_tensor *t = file->tensor(p + "ffn_conv_base")) decode_tensor_f32(t, L.ffn_conv_base);
            L.attn_conv_proj = file->tensor(p + "attn_conv_proj.weight");
            L.ffn_conv_proj  = file->tensor(p + "ffn_conv_proj.weight");
            L.wq             = req_t(p + "attn_q.weight");
            L.wk             = req_t(p + "attn_k.weight");
            L.wv             = req_t(p + "attn_v.weight");
            L.wo             = req_t(p + "attn_output.weight");
            L.wgate          = req_t(p + "ffn_gate.weight");
            L.wup            = req_t(p + "ffn_up.weight");
            L.wdown          = req_t(p + "ffn_down.weight");
        }

        if (!maya::exec::configure_module_dflash_taps(*target, info.target_layers)) {
            throw q4::error("ModuleDFlash2: target backend declined dflash tap configuration");
        }
        init_gpu();
    }

    SeqKvState &kv_state_for(int32_t seq) {
        SeqKvState &st = seq_kv[seq];
        if (st.kv.size() != info.n_layer) {
            st.kv.resize(info.n_layer);
            st.kv_start = 0;
            st.kv_end   = 0;
        }
        return st;
    }

    void reset_seq_kv(SeqKvState &st, int64_t base = 0) {
        st.kv_start = base;
        st.kv_end   = base;
        if (st.kv.size() != info.n_layer) st.kv.resize(info.n_layer);
        for (auto &r : st.kv) {
            r.k.clear();
            r.v.clear();
        }
    }

    void reset_all_kv(int64_t base = 0) {
        gpu_kv_seq = -1;
        for (auto &entry : seq_kv) {
            reset_seq_kv(entry.second, base);
        }
    }

    void append_context(SeqKvState &st, const float *taps, uint32_t count) {
        if (count == 0u) return;
        const uint32_t E = info.n_embd;
        const uint32_t kv_dim = info.n_kv * info.head_dim;
        std::vector<float> proj(static_cast<size_t>(count) * E);
        matmul_rows(fc, taps, count, proj.data());
        if (!enc_norm.empty()) {
            for (uint32_t t = 0; t < count; ++t) {
                float *row = proj.data() + static_cast<size_t>(t) * E;
                rms_norm_row(row, enc_norm.data(), E, rms_eps, row);
            }
        }
        std::vector<float> k_tmp(static_cast<size_t>(count) * kv_dim);
        std::vector<float> v_tmp(static_cast<size_t>(count) * kv_dim);
        for (uint32_t il = 0; il < info.n_layer; ++il) {
            const Layer &L = layers[il];
            matmul_rows(L.wk, proj.data(), count, k_tmp.data());
            matmul_rows(L.wv, proj.data(), count, v_tmp.data());
            for (uint32_t t = 0; t < count; ++t) {
                const int64_t pos = st.kv_end + static_cast<int64_t>(t);
                for (uint32_t h = 0; h < info.n_kv; ++h) {
                    float *kh = k_tmp.data() + (static_cast<size_t>(t) * info.n_kv + h) * info.head_dim;
                    if (!L.k_norm.empty()) rms_norm_row(kh, L.k_norm.data(), info.head_dim, rms_eps, kh);
                    rope_neox_inplace(kh, info.head_dim, pos, rope_theta);
                }
            }
            st.kv[il].k.insert(st.kv[il].k.end(), k_tmp.begin(), k_tmp.end());
            st.kv[il].v.insert(st.kv[il].v.end(), v_tmp.begin(), v_tmp.end());
        }
        st.kv_end += static_cast<int64_t>(count);
        const int64_t keep = static_cast<int64_t>(info.window);
        if (st.kv_end - st.kv_start > keep) {
            const int64_t drop = (st.kv_end - st.kv_start) - keep;
            const size_t  drop_elems = static_cast<size_t>(drop) * kv_dim;
            for (uint32_t il = 0; il < info.n_layer; ++il) {
                st.kv[il].k.erase(st.kv[il].k.begin(), st.kv[il].k.begin() + static_cast<ptrdiff_t>(drop_elems));
                st.kv[il].v.erase(st.kv[il].v.begin(), st.kv[il].v.begin() + static_cast<ptrdiff_t>(drop_elems));
            }
            st.kv_start += drop;
        }
    }

    // DFlash2 grouped block convolution:
    //   base layout:  [side (2), tap (conv_k), channel (E)]
    //   coeff layout: [token (B), side (2), tap (conv_k), group (E / conv_grp)]
    //   out[t][e] = sum_{tap=0..min(t, conv_k-1)} (base[side][tap][e] + coeff[t][side][tap][e/grp]) * x[t - tap][e]
    void apply_conv(std::vector<float> &x, uint32_t B, const std::vector<float> &base,
                    const std::vector<float> &coeff, uint32_t side) const {
        if (conv_k == 0u || conv_grp == 0u || base.empty() || coeff.empty()) return;
        const uint32_t E = info.n_embd;
        const uint32_t G = E / conv_grp;
        if (G == 0u || base.size() < static_cast<size_t>(2u) * conv_k * E) return;
        const size_t ldc = static_cast<size_t>(2u) * conv_k * G;
        if (coeff.size() < static_cast<size_t>(B) * ldc) return;
        const float *bs = base.data() + static_cast<size_t>(side) * conv_k * E;
        for (int t = static_cast<int>(B) - 1; t >= 0; --t) {
            const float *ct = coeff.data() + static_cast<size_t>(t) * ldc + static_cast<size_t>(side) * conv_k * G;
            for (uint32_t ch = 0; ch < E; ++ch) {
                const uint32_t g = ch / conv_grp;
                float acc = 0.0f;
                for (uint32_t tap = 0; tap < conv_k && static_cast<int>(tap) <= t; ++tap) {
                    const float w = bs[static_cast<size_t>(tap) * E + ch] + ct[static_cast<size_t>(tap) * G + g];
                    acc += w * x[static_cast<size_t>(t - static_cast<int>(tap)) * E + ch];
                }
                x[static_cast<size_t>(t) * E + ch] = acc;
            }
        }
    }

    void append_context_gpu(SeqKvState &st, const float *taps, uint32_t count) {
        if (count == 0u) return;
        const uint32_t E      = info.n_embd;
        const uint32_t kv_dim = info.n_kv * info.head_dim;
        const size_t   tap_w  = info.target_layers.size() * static_cast<size_t>(E);
        if (count > info.window) {
            const uint32_t skip = count - info.window;
            taps += static_cast<size_t>(skip) * tap_w;
            st.kv_end += static_cast<int64_t>(skip);
            st.kv_start = st.kv_end;
            count    = info.window;
        }
        // Chunk context ingestion to <=128 tokens so d_taps + d_ctx_* never spike >13 MiB
        // on tight multi-GPU DeviceMemoryLedger budgets (e.g. 3x 32 GiB GLM53-TP + DFlash2).
        constexpr uint32_t kMaxCtxChunk = 128u;
        uint32_t off = 0u;
        while (off < count) {
            const uint32_t chunk = std::min<uint32_t>(kMaxCtxChunk, count - off);
            const float *taps_c  = taps + static_cast<size_t>(off) * tap_w;
            float *d_t  = gpu_ensure_f32(d_taps, static_cast<size_t>(chunk) * tap_w);
            float *d_p  = gpu_ensure_f32(d_ctx_proj, static_cast<size_t>(chunk) * E);
            float *d_ck = gpu_ensure_f32(d_ctx_k, static_cast<size_t>(chunk) * kv_dim);
            float *d_cv = gpu_ensure_f32(d_ctx_v, static_cast<size_t>(chunk) * kv_dim);
            gctx.ops->copy(gctx.launch, d_t, taps_c, static_cast<size_t>(chunk) * tap_w * sizeof(float));
            gpu_mm(d_fc, d_t, d_p, chunk);
            if (d_enc_norm != nullptr) {
                gpu_norm(d_p, d_p, chunk, E, d_enc_norm);
            }
            float *d_rp = upload_rope_table(st.kv_end, chunk);
            for (uint32_t il = 0; il < info.n_layer; ++il) {
                const Layer &L = layers[il];
                gpu_mm(L.d_wk, d_p, d_ck, chunk);
                gpu_mm(L.d_wv, d_p, d_cv, chunk);
                if (L.d_k_norm != nullptr) {
                    gpu_norm(d_ck, d_ck, chunk * info.n_kv, info.head_dim, L.d_k_norm, d_rp, info.n_kv);
                } else {
                    gpu_rope(d_ck, d_ck, chunk * info.n_kv, info.head_dim, d_rp, info.n_kv);
                }
                q4a_dflash2_attn ka{};
                ka.op        = 0u;
                ka.n_tokens  = chunk;
                ka.heads     = info.n_head;
                ka.kv_heads  = info.n_kv;
                ka.dim       = info.head_dim;
                ka.window    = info.window;
                ka.capacity  = kv_cap;
                ka.start_pos = static_cast<int32_t>(st.kv_start);
                ka.base_pos  = static_cast<int32_t>(st.kv_end);
                ka.k         = d_ck;
                ka.v         = d_cv;
                ka.cache_k   = L.d_kv_k;
                ka.cache_v   = L.d_kv_v;
                if (!gctx.ops->dflash2_attn(gctx.launch, ka)) {
                    throw q4::error("ModuleDFlash2: GPU dflash2_attn store unsupported");
                }
            }
            st.kv_end += static_cast<int64_t>(chunk);
            const int64_t keep = static_cast<int64_t>(info.window);
            if (st.kv_end - st.kv_start > keep) {
                st.kv_start = st.kv_end - keep;
            }
            off += chunk;
            if (off < count) {
                // Ensure h_rope_buf and scratch copies complete before reusing host/device staging.
                gctx.ops->sync(gctx.launch);
            }
        }
    }

    static float resolve_p_min(float p_min) {
        if (const char *ev = std::getenv("MAYA_GLM_DFLASH_MIN"); ev && *ev) {
            const float v = std::strtof(ev, nullptr);
            if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) return v;
        }
        return p_min;
    }

    void run_propose_gpu(int32_t seq, int32_t last_token, int32_t n_max, int32_t n_free, float p_min,
                         std::vector<int32_t> &out_tokens, std::vector<float> *cum_out) {
        out_tokens.clear();
        const int64_t seq_len = target->seq_len(seq);
        if (seq_len <= 0 || n_max <= 0) return;

        SeqKvState &st = kv_state_for(seq);
        if (gpu_kv_seq != seq || st.kv_end > seq_len || seq_len - st.kv_end > static_cast<int64_t>(info.window)) {
            gpu_kv_seq = seq;
            reset_seq_kv(st, std::max<int64_t>(0, seq_len - static_cast<int64_t>(info.window)));
        }
        if (st.kv_end < seq_len) {
            if (!target->dflash_read(seq, st.kv_end, tap_scratch)) {
                const int64_t fallback = std::max<int64_t>(0, seq_len - static_cast<int64_t>(info.window));
                reset_seq_kv(st, fallback);
                if (!target->dflash_read(seq, st.kv_end, tap_scratch)) {
                    reset_seq_kv(st, seq_len);
                    return;
                }
            }
            const uint32_t n_new = static_cast<uint32_t>(seq_len - st.kv_end);
            const size_t expected = static_cast<size_t>(n_new) * info.target_layers.size() * info.n_embd;
            if (tap_scratch.size() != expected) {
                reset_seq_kv(st, seq_len);
                return;
            }
            append_context_gpu(st, tap_scratch.data(), n_new);
        }

        const uint32_t B      = info.block_size;
        const uint32_t E      = info.n_embd;
        const uint32_t conv_G = (conv_k > 0u && conv_grp > 0u) ? (E / conv_grp) : 0u;

        maya::exec::module_decode_tok_embd(*target, static_cast<uint32_t>(last_token), h_embd_buf.data());
        gctx.ops->copy(gctx.launch, d_h, h_embd_buf.data(), static_cast<size_t>(B) * E * sizeof(float));
        float *d_rp = upload_rope_table(st.kv_end, B);

        for (uint32_t il = 0; il < info.n_layer; ++il) {
            const Layer &L = layers[il];
            gpu_norm(d_h, d_x_norm, B, E, L.d_attn_norm);
            const bool do_attn_conv = (conv_G > 0u && L.d_attn_conv_base != nullptr && L.attn_conv_proj != nullptr);
            if (do_attn_conv) {
                gpu_mm(L.d_attn_conv_proj, d_x_norm, d_conv_coeff, B);
                q4a_dflash2_conv ca{};
                ca.block_size  = B;
                ca.width       = E;
                ca.group_size  = conv_grp;
                ca.conv_kernel = conv_k;
                ca.side        = 0u;
                ca.in          = d_x_norm;
                ca.base        = L.d_attn_conv_base;
                ca.coeff       = d_conv_coeff;
                ca.out         = d_x_norm;
                if (!gctx.ops->dflash2_conv(gctx.launch, ca)) {
                    throw q4::error("ModuleDFlash2: GPU dflash2_conv unsupported");
                }
            }
            gpu_mm(L.d_wq, d_x_norm, d_q, B);
            gpu_mm(L.d_wk, d_x_norm, d_k, B);
            gpu_mm(L.d_wv, d_x_norm, d_v, B);

            if (L.d_q_norm != nullptr) {
                gpu_norm(d_q, d_q, B * info.n_head, info.head_dim, L.d_q_norm, d_rp, info.n_head);
            } else {
                gpu_rope(d_q, d_q, B * info.n_head, info.head_dim, d_rp, info.n_head);
            }
            if (L.d_k_norm != nullptr) {
                gpu_norm(d_k, d_k, B * info.n_kv, info.head_dim, L.d_k_norm, d_rp, info.n_kv);
            } else {
                gpu_rope(d_k, d_k, B * info.n_kv, info.head_dim, d_rp, info.n_kv);
            }

            {
                q4a_dflash2_attn aa{};
                aa.op        = info.causal ? 1u : 2u;
                aa.n_tokens  = B;
                aa.heads     = info.n_head;
                aa.kv_heads  = info.n_kv;
                aa.dim       = info.head_dim;
                aa.window    = info.window;
                aa.capacity  = kv_cap;
                aa.start_pos = static_cast<int32_t>(st.kv_start);
                aa.base_pos  = static_cast<int32_t>(st.kv_end);
                aa.q         = d_q;
                aa.k         = d_k;
                aa.v         = d_v;
                aa.cache_k   = L.d_kv_k;
                aa.cache_v   = L.d_kv_v;
                aa.out       = d_attn_out;
                if (!gctx.ops->dflash2_attn(gctx.launch, aa)) {
                    throw q4::error("ModuleDFlash2: GPU dflash2_attn unsupported");
                }
            }

            gpu_mm(L.d_wo, d_attn_out, d_proj_out, B);
            if (do_attn_conv) {
                q4a_dflash2_conv ca{};
                ca.block_size  = B;
                ca.width       = E;
                ca.group_size  = conv_grp;
                ca.conv_kernel = conv_k;
                ca.side        = 1u;
                ca.in          = d_proj_out;
                ca.base        = L.d_attn_conv_base;
                ca.coeff       = d_conv_coeff;
                ca.out         = d_proj_out;
                if (!gctx.ops->dflash2_conv(gctx.launch, ca)) {
                    throw q4::error("ModuleDFlash2: GPU dflash2_conv unsupported");
                }
            }
            gpu_elem(q4_elem_add, d_h, d_proj_out, d_h, B, E);

            gpu_norm(d_h, d_x_norm, B, E, L.d_ffn_norm);
            const bool do_ffn_conv = (conv_G > 0u && L.d_ffn_conv_base != nullptr && L.ffn_conv_proj != nullptr);
            if (do_ffn_conv) {
                gpu_mm(L.d_ffn_conv_proj, d_x_norm, d_conv_coeff, B);
                q4a_dflash2_conv ca{};
                ca.block_size  = B;
                ca.width       = E;
                ca.group_size  = conv_grp;
                ca.conv_kernel = conv_k;
                ca.side        = 0u;
                ca.in          = d_x_norm;
                ca.base        = L.d_ffn_conv_base;
                ca.coeff       = d_conv_coeff;
                ca.out         = d_x_norm;
                if (!gctx.ops->dflash2_conv(gctx.launch, ca)) {
                    throw q4::error("ModuleDFlash2: GPU dflash2_conv unsupported");
                }
            }
            gpu_mm(L.d_wgate, d_x_norm, d_gate, B);
            gpu_mm(L.d_wup, d_x_norm, d_up, B);
            gpu_elem(q4_elem_swiglu, d_gate, d_up, d_ffn_act, B, info.n_ff);
            gpu_mm(L.d_wdown, d_ffn_act, d_proj_out, B);
            if (do_ffn_conv) {
                q4a_dflash2_conv ca{};
                ca.block_size  = B;
                ca.width       = E;
                ca.group_size  = conv_grp;
                ca.conv_kernel = conv_k;
                ca.side        = 1u;
                ca.in          = d_proj_out;
                ca.base        = L.d_ffn_conv_base;
                ca.coeff       = d_conv_coeff;
                ca.out         = d_proj_out;
                if (!gctx.ops->dflash2_conv(gctx.launch, ca)) {
                    throw q4::error("ModuleDFlash2: GPU dflash2_conv unsupported");
                }
            }
            gpu_elem(q4_elem_add, d_h, d_proj_out, d_h, B, E);
        }

        const uint32_t want     = std::min<uint32_t>(B - 1u, static_cast<uint32_t>(n_max));
        const float   *d_pred_p = d_h + static_cast<size_t>(E);
        if (d_out_norm != nullptr) {
            gpu_norm(d_pred_p, d_h_pred, want, E, d_out_norm);
            d_pred_p = d_h_pred;
        }

        const uint32_t V = info.vocab_size;
        const float eff_p_min = resolve_p_min(p_min);
        if (sel_hidden && sel_pred && sel_succ && sel_rank > 0u) {
            std::vector<float> gate_h(static_cast<size_t>(want) * sel_rank);
            gpu_mm(d_sel_hidden, d_pred_p, d_gate_h, want);
            gctx.ops->copy(gctx.launch, gate_h.data(), d_gate_h, gate_h.size() * sizeof(float));

            const uint32_t tk = std::min<uint32_t>(sel_top_k, V);
            std::vector<int32_t> top_ids;
            std::vector<float>   top_vals;
            const bool used_gpu_top =
                maya::exec::module_project_lm_head_top_dev(*target, d_pred_p, want, tk, top_ids, top_vals);

            std::vector<float> logits;
            std::vector<int32_t> ids;
            if (!used_gpu_top) {
                logits.resize(static_cast<size_t>(want) * V);
                maya::exec::module_project_lm_head_dev(*target, d_pred_p, want, logits.data(), nullptr);
                ids.resize(V);
            }

            std::vector<float> pred_v(sel_rank), succ_v(sel_rank), scores(tk);
            int32_t prev = last_token;
            float   cum  = 1.0f;
            for (uint32_t i = 0; i < want; ++i) {
                if (prev < 0 || static_cast<uint32_t>(prev) >= V) break;
                const int32_t *cand_ids = nullptr;
                const float   *cand_vals = nullptr;
                std::vector<float> fallback_vals;
                if (used_gpu_top) {
                    cand_ids  = top_ids.data() + static_cast<size_t>(i) * tk;
                    cand_vals = top_vals.data() + static_cast<size_t>(i) * tk;
                    if (cand_ids[0] < 0 || static_cast<uint32_t>(cand_ids[0]) >= V || !std::isfinite(cand_vals[0])) break;
                } else {
                    const float *row = logits.data() + static_cast<size_t>(i) * V;
                    std::iota(ids.begin(), ids.end(), 0);
                    std::partial_sort(ids.begin(), ids.begin() + static_cast<ptrdiff_t>(tk), ids.end(),
                                      [&](int32_t a, int32_t b) {
                                          return row[a] == row[b] ? a < b : row[a] > row[b];
                                      });
                    if (!std::isfinite(row[ids[0]])) break;
                    fallback_vals.resize(tk);
                    for (uint32_t c = 0; c < tk; ++c) fallback_vals[c] = row[ids[c]];
                    cand_ids  = ids.data();
                    cand_vals = fallback_vals.data();
                }

                decode_row_f32(sel_pred, prev, pred_v.data());
                const float *gh = gate_h.data() + static_cast<size_t>(i) * sel_rank;
                int32_t best    = cand_ids[0];
                float   best_sc = -std::numeric_limits<float>::infinity();
                uint32_t n_valid = 0u;
                for (uint32_t c = 0; c < tk; ++c) {
                    const int32_t cid = cand_ids[c];
                    if (cid < 0 || static_cast<uint32_t>(cid) >= V || !std::isfinite(cand_vals[c])) break;
                    decode_row_f32(sel_succ, cid, succ_v.data());
                    float delta = 0.0f;
                    for (uint32_t r = 0; r < sel_rank; ++r) delta += pred_v[r] * succ_v[r] * gh[r];
                    const float sc = cand_vals[c] + delta;
                    scores[n_valid++] = sc;
                    if (sc > best_sc) {
                        best_sc = sc;
                        best    = cid;
                    }
                }
                if (n_valid == 0u || !std::isfinite(best_sc)) break;
                float sum_e = 0.0f;
                for (uint32_t c = 0; c < n_valid; ++c) {
                    sum_e += std::exp(scores[c] - best_sc);
                }
                const float prob = (sum_e > 0.0f && std::isfinite(sum_e)) ? (1.0f / sum_e) : 0.0f;
                if (static_cast<int32_t>(i) >= n_free && eff_p_min > 0.0f && prob < eff_p_min) break;
                cum *= prob;
                out_tokens.push_back(best);
                if (cum_out) cum_out->push_back(cum);
                prev = best;
            }
        } else {
            std::vector<int32_t> argmax_ids(want, -1);
            maya::exec::module_project_lm_head_dev(*target, d_pred_p, want, nullptr, argmax_ids.data());
            for (uint32_t i = 0; i < want; ++i) {
                if (argmax_ids[i] < 0 || static_cast<uint32_t>(argmax_ids[i]) >= V) break;
                out_tokens.push_back(argmax_ids[i]);
            }
        }
    }

    void run_propose(int32_t seq, int32_t last_token, int32_t n_max, int32_t n_free, float p_min,
                     std::vector<int32_t> &out_tokens, std::vector<float> *cum_out) {
        if (gpu_active) {
            run_propose_gpu(seq, last_token, n_max, n_free, p_min, out_tokens, cum_out);
            return;
        }
        out_tokens.clear();
        const int64_t seq_len = target->seq_len(seq);
        if (seq_len <= 0 || n_max <= 0) return;

        SeqKvState &st = kv_state_for(seq);
        if (st.kv_end > seq_len || seq_len - st.kv_end > static_cast<int64_t>(info.window)) {
            reset_seq_kv(st, std::max<int64_t>(0, seq_len - static_cast<int64_t>(info.window)));
        }
        if (st.kv_end < seq_len) {
            if (!target->dflash_read(seq, st.kv_end, tap_scratch)) {
                const int64_t fallback = std::max<int64_t>(0, seq_len - static_cast<int64_t>(info.window));
                reset_seq_kv(st, fallback);
                if (!target->dflash_read(seq, st.kv_end, tap_scratch)) {
                    reset_seq_kv(st, seq_len);
                    return;
                }
            }
            const uint32_t n_new = static_cast<uint32_t>(seq_len - st.kv_end);
            const size_t expected = static_cast<size_t>(n_new) * info.target_layers.size() * info.n_embd;
            if (tap_scratch.size() != expected) {
                reset_seq_kv(st, seq_len);
                return;
            }
            append_context(st, tap_scratch.data(), n_new);
        }

        const uint32_t B      = info.block_size;
        const uint32_t E      = info.n_embd;
        const uint32_t q_dim  = info.n_head * info.head_dim;
        const uint32_t kv_dim = info.n_kv * info.head_dim;
        const uint32_t gqa    = info.n_head / info.n_kv;
        const float    scale  = 1.0f / std::sqrt(static_cast<float>(info.head_dim));
        const uint32_t conv_G = (conv_k > 0u && conv_grp > 0u) ? (E / conv_grp) : 0u;

        std::vector<float> h(static_cast<size_t>(B) * E, 0.0f);
        maya::exec::module_decode_tok_embd(*target, static_cast<uint32_t>(last_token), h.data());
        for (uint32_t i = 1u; i < B; ++i) {
            maya::exec::module_decode_tok_embd(*target, static_cast<uint32_t>(info.mask_token_id),
                                               h.data() + static_cast<size_t>(i) * E);
        }

        std::vector<float> x_norm(static_cast<size_t>(B) * E);
        std::vector<float> conv_coeff;
        std::vector<float> q_b(static_cast<size_t>(B) * q_dim);
        std::vector<float> k_b(static_cast<size_t>(B) * kv_dim);
        std::vector<float> v_b(static_cast<size_t>(B) * kv_dim);
        std::vector<float> attn_out(static_cast<size_t>(B) * q_dim);
        std::vector<float> proj_out(static_cast<size_t>(B) * E);
        std::vector<float> gate_b(static_cast<size_t>(B) * info.n_ff);
        std::vector<float> up_b(static_cast<size_t>(B) * info.n_ff);
        std::vector<float> ffn_act(static_cast<size_t>(B) * info.n_ff);

        const int64_t n_ctx_kv = st.kv_end - st.kv_start;
        for (uint32_t il = 0; il < info.n_layer; ++il) {
            const Layer &L = layers[il];
            for (uint32_t t = 0; t < B; ++t) {
                rms_norm_row(h.data() + static_cast<size_t>(t) * E, L.attn_norm.data(), E, rms_eps,
                             x_norm.data() + static_cast<size_t>(t) * E);
            }
            const bool do_attn_conv = (conv_G > 0u && !L.attn_conv_base.empty() && L.attn_conv_proj != nullptr);
            if (do_attn_conv) {
                conv_coeff.resize(static_cast<size_t>(B) * 2u * conv_k * conv_G);
                matmul_rows(L.attn_conv_proj, x_norm.data(), B, conv_coeff.data());
                apply_conv(x_norm, B, L.attn_conv_base, conv_coeff, 0u);
            }
            matmul_rows(L.wq, x_norm.data(), B, q_b.data());
            matmul_rows(L.wk, x_norm.data(), B, k_b.data());
            matmul_rows(L.wv, x_norm.data(), B, v_b.data());

            for (uint32_t t = 0; t < B; ++t) {
                const int64_t pos = st.kv_end + static_cast<int64_t>(t);
                for (uint32_t hd = 0; hd < info.n_head; ++hd) {
                    float *qh = q_b.data() + (static_cast<size_t>(t) * info.n_head + hd) * info.head_dim;
                    if (!L.q_norm.empty()) rms_norm_row(qh, L.q_norm.data(), info.head_dim, rms_eps, qh);
                    rope_neox_inplace(qh, info.head_dim, pos, rope_theta);
                }
                for (uint32_t kh_i = 0; kh_i < info.n_kv; ++kh_i) {
                    float *kh = k_b.data() + (static_cast<size_t>(t) * info.n_kv + kh_i) * info.head_dim;
                    if (!L.k_norm.empty()) rms_norm_row(kh, L.k_norm.data(), info.head_dim, rms_eps, kh);
                    rope_neox_inplace(kh, info.head_dim, pos, rope_theta);
                }
            }

            // Cross + block attention over committed context window + draft block [0..lim_b).
            std::fill(attn_out.begin(), attn_out.end(), 0.0f);
            for (uint32_t t = 0; t < B; ++t) {
                const int64_t pos_t  = st.kv_end + static_cast<int64_t>(t);
                const int64_t win_lo = std::max<int64_t>(st.kv_start, pos_t - static_cast<int64_t>(info.window) + 1);
                const int64_t j_lo   = std::min<int64_t>(n_ctx_kv, std::max<int64_t>(0, win_lo - st.kv_start));
                const int64_t n_win  = n_ctx_kv - j_lo;
                const uint32_t lim_b = info.causal ? (t + 1u) : B;
                const size_t total_k = static_cast<size_t>(n_win) + static_cast<size_t>(lim_b);
                std::vector<float> scores(total_k);
                for (uint32_t hd = 0; hd < info.n_head; ++hd) {
                    const uint32_t kh_i = hd / gqa;
                    const float *qh = q_b.data() + (static_cast<size_t>(t) * info.n_head + hd) * info.head_dim;
                    float mx = -std::numeric_limits<float>::infinity();
                    for (int64_t jj = 0; jj < n_win; ++jj) {
                        const int64_t j = j_lo + jj;
                        const float *kh = st.kv[il].k.data() + (static_cast<size_t>(j) * info.n_kv + kh_i) * info.head_dim;
                        float d = 0.0f;
                        for (uint32_t e = 0; e < info.head_dim; ++e) d += qh[e] * kh[e];
                        const float sc = d * scale;
                        scores[static_cast<size_t>(jj)] = sc;
                        if (sc > mx) mx = sc;
                    }
                    for (uint32_t j = 0; j < lim_b; ++j) {
                        const float *kh = k_b.data() + (static_cast<size_t>(j) * info.n_kv + kh_i) * info.head_dim;
                        float d = 0.0f;
                        for (uint32_t e = 0; e < info.head_dim; ++e) d += qh[e] * kh[e];
                        const float sc = d * scale;
                        scores[static_cast<size_t>(n_win) + j] = sc;
                        if (sc > mx) mx = sc;
                    }
                    double sum = 0.0;
                    for (size_t j = 0; j < total_k; ++j) {
                        scores[j] = std::exp(scores[j] - mx);
                        sum += scores[j];
                    }
                    const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
                    float *oh = attn_out.data() + (static_cast<size_t>(t) * info.n_head + hd) * info.head_dim;
                    for (int64_t jj = 0; jj < n_win; ++jj) {
                        const int64_t j = j_lo + jj;
                        const float w = scores[static_cast<size_t>(jj)] * inv;
                        const float *vh = st.kv[il].v.data() + (static_cast<size_t>(j) * info.n_kv + kh_i) * info.head_dim;
                        for (uint32_t e = 0; e < info.head_dim; ++e) oh[e] += w * vh[e];
                    }
                    for (uint32_t j = 0; j < lim_b; ++j) {
                        const float w = scores[static_cast<size_t>(n_win) + j] * inv;
                        const float *vh = v_b.data() + (static_cast<size_t>(j) * info.n_kv + kh_i) * info.head_dim;
                        for (uint32_t e = 0; e < info.head_dim; ++e) oh[e] += w * vh[e];
                    }
                }
            }
            matmul_rows(L.wo, attn_out.data(), B, proj_out.data());
            if (do_attn_conv) {
                apply_conv(proj_out, B, L.attn_conv_base, conv_coeff, 1u);
            }
            for (size_t i = 0; i < h.size(); ++i) h[i] += proj_out[i];

            for (uint32_t t = 0; t < B; ++t) {
                rms_norm_row(h.data() + static_cast<size_t>(t) * E, L.ffn_norm.data(), E, rms_eps,
                             x_norm.data() + static_cast<size_t>(t) * E);
            }
            const bool do_ffn_conv = (conv_G > 0u && !L.ffn_conv_base.empty() && L.ffn_conv_proj != nullptr);
            if (do_ffn_conv) {
                conv_coeff.resize(static_cast<size_t>(B) * 2u * conv_k * conv_G);
                matmul_rows(L.ffn_conv_proj, x_norm.data(), B, conv_coeff.data());
                apply_conv(x_norm, B, L.ffn_conv_base, conv_coeff, 0u);
            }
            matmul_rows(L.wgate, x_norm.data(), B, gate_b.data());
            matmul_rows(L.wup, x_norm.data(), B, up_b.data());
            for (size_t i = 0; i < ffn_act.size(); ++i) ffn_act[i] = silu_f(gate_b[i]) * up_b[i];
            matmul_rows(L.wdown, ffn_act.data(), B, proj_out.data());
            if (do_ffn_conv) {
                apply_conv(proj_out, B, L.ffn_conv_base, conv_coeff, 1u);
            }
            for (size_t i = 0; i < h.size(); ++i) h[i] += proj_out[i];
        }

        const uint32_t want = std::min<uint32_t>(B - 1u, static_cast<uint32_t>(n_max));
        std::vector<float> h_pred(static_cast<size_t>(want) * E);
        for (uint32_t i = 0; i < want; ++i) {
            const float *src = h.data() + static_cast<size_t>(i + 1u) * E;
            float *dst       = h_pred.data() + static_cast<size_t>(i) * E;
            if (!out_norm.empty()) rms_norm_row(src, out_norm.data(), E, rms_eps, dst);
            else std::memcpy(dst, src, static_cast<size_t>(E) * sizeof(float));
        }

        const uint32_t V = info.vocab_size;
        std::vector<float> logits(static_cast<size_t>(want) * V);
        maya::exec::module_project_lm_head(*target, h_pred.data(), want, logits.data());

        if (sel_hidden && sel_pred && sel_succ && sel_rank > 0u) {
            std::vector<float> gate_h(static_cast<size_t>(want) * sel_rank);
            matmul_rows(sel_hidden, h_pred.data(), want, gate_h.data());
            const uint32_t tk = std::min<uint32_t>(sel_top_k, V);
            std::vector<int32_t> ids(V);
            std::vector<float> pred_v(sel_rank), succ_v(sel_rank);
            int32_t prev = last_token;
            for (uint32_t i = 0; i < want; ++i) {
                if (prev < 0 || static_cast<uint32_t>(prev) >= V) break;
                const float *row = logits.data() + static_cast<size_t>(i) * V;
                std::iota(ids.begin(), ids.end(), 0);
                std::partial_sort(ids.begin(), ids.begin() + static_cast<ptrdiff_t>(tk), ids.end(),
                                  [&](int32_t a, int32_t b) {
                                      return row[a] == row[b] ? a < b : row[a] > row[b];
                                  });
                if (!std::isfinite(row[ids[0]])) break;
                decode_row_f32(sel_pred, prev, pred_v.data());
                const float *gh = gate_h.data() + static_cast<size_t>(i) * sel_rank;
                int32_t best = ids[0];
                float best_sc = -std::numeric_limits<float>::infinity();
                for (uint32_t c = 0; c < tk; ++c) {
                    const int32_t cid = ids[c];
                    decode_row_f32(sel_succ, cid, succ_v.data());
                    float delta = 0.0f;
                    for (uint32_t r = 0; r < sel_rank; ++r) delta += pred_v[r] * succ_v[r] * gh[r];
                    const float sc = row[cid] + delta;
                    if (sc > best_sc) {
                        best_sc = sc;
                        best    = cid;
                    }
                }
                if (!std::isfinite(best_sc)) break;
                out_tokens.push_back(best);
                prev = best;
            }
        } else {
            for (uint32_t i = 0; i < want; ++i) {
                const float *row = logits.data() + static_cast<size_t>(i) * V;
                int32_t best     = 0;
                float   mx       = row[0];
                for (uint32_t v = 1u; v < V; ++v) {
                    if (row[v] > mx) {
                        mx   = row[v];
                        best = static_cast<int32_t>(v);
                    }
                }
                if (!std::isfinite(mx)) break;
                out_tokens.push_back(best);
            }
        }
    }
};

ModuleDFlash2Drafter::ModuleDFlash2Drafter(const std::string &draft_path, q4::backend &target_backend, int threads)
    : impl_(std::make_unique<Impl>(draft_path, target_backend, threads)) {}

ModuleDFlash2Drafter::ModuleDFlash2Drafter(std::unique_ptr<q4::gguf_model_file> opened_draft,
                                           q4::backend &target_backend, int threads)
    : impl_(std::make_unique<Impl>(std::move(opened_draft), target_backend, threads)) {}

ModuleDFlash2Drafter::~ModuleDFlash2Drafter() = default;

void ModuleDFlash2Drafter::begin(const int32_t * /*prompt*/, size_t /*n_prompt*/) {
    // In single-slot mode reset immediately; in --parallel N > 1 mode per-seq KV state
    // resets automatically per seq in run_propose without clobbering sibling slots.
    if (impl_->target->info().n_seq_max <= 1) {
        impl_->reset_all_kv(0);
    }
}

void ModuleDFlash2Drafter::propose(const q4::draft_query &q, q4::draft_proposal &out) {
    out.clear();
    if (!q.be || q.n_hist == 0u || q.n_max <= 0) return;
    impl_->run_propose(q.seq, q.hist[q.n_hist - 1u], q.n_max, q.n_free, q.p_min, out.tokens, &out.cum);
}

const ModuleDFlash2Info &ModuleDFlash2Drafter::info() const { return impl_->info; }

int ModuleDFlash2Drafter::max_draft_tokens() const {
    return impl_->info.block_size > 1u ? static_cast<int>(impl_->info.block_size - 1u) : 0;
}

}  // namespace maya::draft
