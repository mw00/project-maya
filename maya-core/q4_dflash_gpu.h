// Spec: docs/maya-core/spec/modules.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room GPU-resident DFlash2 drafter engine over q4_dev_ops (portable across CUDA, HIP, SYCL):
//   - GPU-resident weights and circular BF16 K/V cache on head_dev
//   - Fixed-shape block forward pass with CUDA/HIP graph capture & replay (eager fallback otherwise)
//   - Adaptive draft-head vocabulary shortlist with dynamic hot-token tracking & auto-widen/full-vocab fallback
//   - Per-confidence-bin EMA acceptance window gating with bounded recovery probe
#pragma once

#include "q4_dev.h"
#include "q4_dflash_cpu.h"
#include "q4_dflash_model.h"
#include "q4_quant.h"
#include "gpu/q4a_dflash2.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_norm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4 {

// Adaptive draft-head vocabulary shortlist tracker ([min_size .. max_size], default 2048..32768).
// Keeps hot conversation/output tokens in a compact shortlist and automatically widens on misses
// or falls back to full vocabulary if miss rate remains high at max_size.
class dflash_shortlist_tracker {
  public:
    struct config {
        int32_t vocab               = dflash_model::vocab;
        int32_t min_size            = 2048;
        int32_t max_size            = 32768;
        int32_t initial_size        = 4096;
        int32_t mask_token          = dflash_model::mask;
        float   widen_miss_rate     = 0.15f;
        float   fallback_miss_rate  = 0.35f;
        int32_t eval_window         = 32;
        bool    enabled             = true;
    };

    dflash_shortlist_tracker() : dflash_shortlist_tracker(config{}) {}
    explicit dflash_shortlist_tracker(const config & cfg) : cfg_(cfg) {
        if (cfg_.vocab <= 0) cfg_.vocab = 1;
        cfg_.min_size     = std::max<int32_t>(1, std::min<int32_t>(cfg_.min_size, cfg_.vocab));
        cfg_.max_size     = std::max<int32_t>(cfg_.min_size, std::min<int32_t>(cfg_.max_size, cfg_.vocab));
        cfg_.initial_size = std::max<int32_t>(cfg_.min_size, std::min<int32_t>(cfg_.initial_size, cfg_.max_size));
        if (cfg_.eval_window < 4) cfg_.eval_window = 4;
        reset();
    }

    void reset() {
        active_cap_   = cfg_.initial_size;
        full_vocab_   = !cfg_.enabled || (active_cap_ >= cfg_.vocab);
        hits_         = 0;
        misses_       = 0;
        win_hits_     = 0;
        win_misses_   = 0;
        widen_count_  = 0;
        fallback_cnt_ = 0;
        clock_        = 0;
        pos_of_.assign((size_t) cfg_.vocab, -1);
        ids_.clear();
        last_seen_.clear();
        pinned_.clear();
        ids_.reserve((size_t) active_cap_);
        last_seen_.reserve((size_t) active_cap_);
        pinned_.reserve((size_t) active_cap_);
        // Seed initial active shortlist with low token IDs (punctuation/common BPE) plus mask token.
        const int32_t seed_n = std::min<int32_t>(active_cap_, cfg_.vocab);
        for (int32_t id = 0; id < seed_n; ++id) {
            add_slot(id, id < std::min<int32_t>(256, seed_n));
        }
        if (cfg_.mask_token >= 0 && cfg_.mask_token < cfg_.vocab && !contains(cfg_.mask_token)) {
            promote_token(cfg_.mask_token, true);
        }
        dirty_ = true;
    }

    void observe_prompt(const int32_t * tokens, size_t n) {
        if (!tokens || n == 0) return;
        for (size_t i = 0; i < n; ++i) {
            const int32_t tok = tokens[i];
            if (tok < 0 || tok >= cfg_.vocab) continue;
            if (contains(tok)) {
                last_seen_[(size_t) pos_of_[(size_t) tok]] = ++clock_;
            } else {
                promote_token(tok, false);
            }
        }
    }

    // Observe a target-verified token; returns true on shortlist hit, false on miss.
    bool observe_token(int32_t tok) {
        if (tok < 0 || tok >= cfg_.vocab) return false;
        const bool hit = contains(tok);
        if (hit) {
            ++hits_;
            ++win_hits_;
            last_seen_[(size_t) pos_of_[(size_t) tok]] = ++clock_;
        } else {
            ++misses_;
            ++win_misses_;
            promote_token(tok, false);
        }
        const int32_t win_total = win_hits_ + win_misses_;
        if (win_total >= cfg_.eval_window) {
            const float mr = (float) win_misses_ / (float) win_total;
            if (mr > cfg_.widen_miss_rate && active_cap_ < cfg_.max_size) {
                active_cap_ = std::min<int32_t>(cfg_.max_size, active_cap_ * 2);
                ++widen_count_;
                if (active_cap_ >= cfg_.vocab) {
                    full_vocab_ = true;
                }
                dirty_ = true;
            } else if (mr > cfg_.fallback_miss_rate && active_cap_ >= cfg_.max_size && !full_vocab_) {
                full_vocab_ = true;
                ++fallback_cnt_;
                dirty_ = true;
            }
            win_hits_   = 0;
            win_misses_ = 0;
        }
        return hit;
    }

    bool                         contains(int32_t tok) const { return tok >= 0 && tok < cfg_.vocab && pos_of_[(size_t) tok] >= 0; }
    bool                         using_full_vocab() const { return full_vocab_; }
    int32_t                      active_capacity() const { return active_cap_; }
    int32_t                      active_size() const { return (int32_t) ids_.size(); }
    const std::vector<int32_t> & active_ids() const { return ids_; }
    bool                         dirty() const { return dirty_; }
    void                         clear_dirty() { dirty_ = false; }
    uint64_t                     hits() const { return hits_; }
    uint64_t                     misses() const { return misses_; }
    uint32_t                     widen_count() const { return widen_count_; }
    uint32_t                     fallback_count() const { return fallback_cnt_; }
    double                       hit_rate() const {
        const uint64_t tot = hits_ + misses_;
        return tot ? (double) hits_ / (double) tot : 1.0;
    }

  private:
    void add_slot(int32_t tok, bool pin) {
        const int32_t idx = (int32_t) ids_.size();
        pos_of_[(size_t) tok] = idx;
        ids_.push_back(tok);
        last_seen_.push_back(++clock_);
        pinned_.push_back(pin ? 1u : 0u);
    }

    void promote_token(int32_t tok, bool pin) {
        if (contains(tok)) {
            const size_t idx = (size_t) pos_of_[(size_t) tok];
            last_seen_[idx]  = ++clock_;
            if (pin) pinned_[idx] = 1u;
            return;
        }
        if ((int32_t) ids_.size() < active_cap_) {
            add_slot(tok, pin);
            dirty_ = true;
            return;
        }
        // Evict the oldest non-pinned slot.
        size_t   victim   = ids_.size();
        uint64_t best_age = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < ids_.size(); ++i) {
            if (pinned_[i] != 0u) continue;
            if (last_seen_[i] < best_age) {
                best_age = last_seen_[i];
                victim   = i;
            }
        }
        if (victim == ids_.size()) victim = ids_.size() - 1;
        pos_of_[(size_t) ids_[victim]] = -1;
        ids_[victim]                   = tok;
        last_seen_[victim]             = ++clock_;
        pinned_[victim]                = pin ? 1u : 0u;
        pos_of_[(size_t) tok]          = (int32_t) victim;
        dirty_                         = true;
    }

    config               cfg_;
    int32_t              active_cap_   = 0;
    bool                 full_vocab_   = false;
    bool                 dirty_        = true;
    uint64_t             hits_         = 0;
    uint64_t             misses_       = 0;
    int32_t              win_hits_     = 0;
    int32_t              win_misses_   = 0;
    uint32_t             widen_count_  = 0;
    uint32_t             fallback_cnt_ = 0;
    uint64_t             clock_        = 0;
    std::vector<int32_t> pos_of_;
    std::vector<int32_t> ids_;
    std::vector<uint64_t> last_seen_;
    std::vector<uint8_t> pinned_;
};

// Per-confidence-bin adaptive draft window gating with bounded recovery probe.
// Partitions top-token draft confidence in [0, 1] into 8 bins and tracks per-bin EMA acceptance rate.
class dflash_conf_gate {
  public:
    static constexpr int kBins = 8;

    struct config {
        float   ema_alpha         = 0.20f;
        float   floor_accept      = 0.15f;
        float   mid_accept        = 0.35f;
        float   high_accept       = 0.55f;
        int32_t warmup_samples    = 2;
        int32_t probe_interval    = 16;
        bool    enabled           = true;
    };

    struct bin_state {
        float    ema_acc       = 0.65f;
        uint32_t samples       = 0;
        int32_t  cooldown_left = 0;
        uint32_t skips         = 0;
        uint32_t probes        = 0;
    };

    dflash_conf_gate() : dflash_conf_gate(config{}) {}
    explicit dflash_conf_gate(const config & cfg) : cfg_(cfg) { reset(); }

    void reset() {
        for (auto & b : bins_) b = bin_state{};
    }

    static int bin_of(float conf) {
        if (!std::isfinite(conf) || conf <= 0.0f) return 0;
        if (conf >= 1.0f) return kBins - 1;
        return std::min(kBins - 1, std::max(0, (int) (conf * (float) kBins)));
    }

    int32_t recommend_window(int32_t max_drafts, float top_conf) {
        if (max_drafts <= 0) return 0;
        if (!cfg_.enabled) return max_drafts;
        bin_state & b = bins_[(size_t) bin_of(top_conf)];
        if ((int32_t) b.samples < cfg_.warmup_samples) {
            return max_drafts;
        }
        if (b.ema_acc < cfg_.floor_accept) {
            if (b.cooldown_left > 0) {
                --b.cooldown_left;
                ++b.skips;
                return 0;
            }
            // Bounded recovery probe so a difficult bin never locks out permanently.
            b.cooldown_left = cfg_.probe_interval;
            ++b.probes;
            return std::min<int32_t>(2, max_drafts);
        }
        if (b.ema_acc >= cfg_.high_accept) {
            return max_drafts;
        }
        if (b.ema_acc >= cfg_.mid_accept) {
            return std::max<int32_t>(2, (max_drafts + 1) / 2);
        }
        return std::min<int32_t>(2, max_drafts);
    }

    void observe(float top_conf, int32_t proposed, int32_t accepted) {
        if (proposed <= 0) return;
        const float rate = std::min(1.0f, std::max(0.0f, (float) accepted / (float) proposed));
        bin_state & b    = bins_[(size_t) bin_of(top_conf)];
        if (b.samples == 0) {
            b.ema_acc = rate;
        } else {
            b.ema_acc = (1.0f - cfg_.ema_alpha) * b.ema_acc + cfg_.ema_alpha * rate;
        }
        ++b.samples;
        if (b.ema_acc >= cfg_.floor_accept) {
            b.cooldown_left = 0;
        } else if (b.cooldown_left == 0) {
            b.cooldown_left = cfg_.probe_interval;
        }
    }

    const bin_state & bin(int idx) const {
        return bins_[(size_t) std::min(kBins - 1, std::max(0, idx))];
    }

  private:
    config                         cfg_;
    std::array<bin_state, kBins>   bins_{};
};

// Descriptor for a generic DFlash2 weight set (matches dflash_model defaults, or compact synthetic geometry in tests).
struct dflash_gpu_geom {
    int32_t width     = dflash_model::width;
    int32_t vocab     = dflash_model::vocab;
    int32_t mask      = dflash_model::mask;
    int32_t window    = dflash_model::window;
    int32_t heads     = dflash_model::heads;
    int32_t kv_heads  = dflash_model::kv_heads;
    int32_t dim       = dflash_model::dim;
    int32_t ffn       = dflash_model::ffn;
    int32_t block     = dflash_model::block;
    int32_t rank      = dflash_model::rank;
    int32_t top_k     = dflash_model::top_k;
    int32_t group     = dflash_model::group;
    int32_t n_layers  = (int32_t) dflash_model::taps.size();
    float   theta     = dflash_model::theta;
    float   eps       = dflash_model::eps;
};

struct dflash_gpu_layer_src {
    const gguf_tensor *attn_norm = nullptr, *attn_conv_base = nullptr, *attn_conv_proj = nullptr;
    const gguf_tensor *q = nullptr, *k = nullptr, *v = nullptr, *q_norm = nullptr, *k_norm = nullptr, *out = nullptr;
    const gguf_tensor *ffn_norm = nullptr, *ffn_conv_base = nullptr, *ffn_conv_proj = nullptr;
    const gguf_tensor *gate = nullptr, *up = nullptr, *down = nullptr;
};

struct dflash_gpu_weights_src {
    dflash_gpu_geom                  g;
    std::vector<dflash_gpu_layer_src> layers;
    const gguf_tensor *fc = nullptr, *enc_norm = nullptr, *output_norm = nullptr;
    const gguf_tensor *selector_hidden = nullptr, *selector_predecessor = nullptr, *selector_successor = nullptr;
    const gguf_tensor *target_tok_embd = nullptr, *target_output = nullptr;

    static dflash_gpu_weights_src from_model(const dflash_model & m, const gguf_tensor * tok_embd,
                                             const gguf_tensor * output) {
        dflash_gpu_weights_src s;
        s.g.n_layers = (int32_t) m.layers.size();
        s.layers.resize(m.layers.size());
        for (size_t i = 0; i < m.layers.size(); ++i) {
            const auto & ml = m.layers[i];
            auto &       dl = s.layers[i];
            dl.attn_norm      = ml.attn_norm;
            dl.attn_conv_base = ml.attn_conv_base;
            dl.attn_conv_proj = ml.attn_conv_proj;
            dl.q              = ml.q;
            dl.k              = ml.k;
            dl.v              = ml.v;
            dl.q_norm         = ml.q_norm;
            dl.k_norm         = ml.k_norm;
            dl.out            = ml.out;
            dl.ffn_norm       = ml.ffn_norm;
            dl.ffn_conv_base  = ml.ffn_conv_base;
            dl.ffn_conv_proj  = ml.ffn_conv_proj;
            dl.gate           = ml.gate;
            dl.up             = ml.up;
            dl.down           = ml.down;
        }
        s.fc                   = m.fc;
        s.enc_norm             = m.enc_norm;
        s.output_norm          = m.output_norm;
        s.selector_hidden      = m.selector_hidden;
        s.selector_predecessor = m.selector_predecessor;
        s.selector_successor   = m.selector_successor;
        s.target_tok_embd      = tok_embd;
        s.target_output        = output;
        return s;
    }
};

// GPU-resident DFlash2 forward engine over portable q4_dev_ops (CUDA/HIP/SYCL).
class dflash_gpu {
  public:
    static constexpr int32_t max_pos = 1048576;

    dflash_gpu(q4_dev_ops & ops, int dev, const dflash_gpu_weights_src & src, bool enable_graphs = true,
               bool enable_shortlist = false)
        : ops_(ops), dev_(dev), L_{dev, q4_queue_compute, {}}, g_(src.g),
          capacity_(src.g.window + src.g.block),
          kv_stride_(src.g.kv_heads * src.g.dim),
          conv_proj_out_((src.g.width / src.g.group) * 4),
          arena_(ops, dev, q4_mem::device, 64ull << 20),
          use_graphs_(enable_graphs && ops.info(dev).graphs),
          use_shortlist_(enable_shortlist),
          src_tok_embd_(src.target_tok_embd),
          src_output_(src.target_output),
          src_sel_pred_(src.selector_predecessor),
          src_sel_succ_(src.selector_successor) {
        if (g_.n_layers <= 0 || (int32_t) src.layers.size() != g_.n_layers ||
            g_.width <= 0 || g_.block < 2 || g_.dim <= 0 || (g_.dim % 2) != 0 ||
            g_.heads <= 0 || g_.kv_heads <= 0 || (g_.heads % g_.kv_heads) != 0 ||
            g_.group <= 0 || (g_.width % g_.group) != 0 || g_.vocab <= 0 || g_.rank <= 0) {
            throw error("DFlash2 GPU: invalid geometry");
        }
        if (!src.fc || !src.enc_norm || !src.output_norm || !src.selector_hidden ||
            !src.selector_predecessor || !src.selector_successor || !src.target_tok_embd || !src.target_output) {
            throw error("DFlash2 GPU: missing required tensor");
        }

        // Precompute RoPE inverse frequencies in double (exact match to dflash_cpu.h).
        const int half_dim = g_.dim / 2;
        freq_.resize((size_t) half_dim);
        for (int i = 0; i < half_dim; ++i) {
            freq_[(size_t) i] = std::pow((double) g_.theta, -(double) i / (double) half_dim);
        }

        // Upload DFlash2 weights once to head_dev.
        fc_           = upload_mat(src.fc);
        enc_norm_     = upload_f32(src.enc_norm);
        output_norm_  = upload_f32(src.output_norm);
        sel_hidden_   = upload_mat(src.selector_hidden);
        output_full_  = upload_mat(src.target_output);

        layers_.resize((size_t) g_.n_layers);
        for (int i = 0; i < g_.n_layers; ++i) {
            const auto & sl = src.layers[(size_t) i];
            auto &       dl = layers_[(size_t) i];
            dl.attn_norm      = upload_f32(sl.attn_norm);
            dl.attn_conv_base = upload_f32(sl.attn_conv_base);
            dl.attn_conv_proj = upload_mat(sl.attn_conv_proj);
            dl.q              = upload_mat(sl.q);
            dl.k              = upload_mat(sl.k);
            dl.v              = upload_mat(sl.v);
            dl.q_norm         = upload_f32(sl.q_norm);
            dl.k_norm         = upload_f32(sl.k_norm);
            dl.out            = upload_mat(sl.out);
            dl.ffn_norm       = upload_f32(sl.ffn_norm);
            dl.ffn_conv_base  = upload_f32(sl.ffn_conv_base);
            dl.ffn_conv_proj  = upload_mat(sl.ffn_conv_proj);
            dl.gate           = upload_mat(sl.gate);
            dl.up             = upload_mat(sl.up);
            dl.down           = upload_mat(sl.down);
            dl.cache_k        = alloc_dev<uint16_t>((size_t) capacity_ * (size_t) kv_stride_);
            dl.cache_v        = alloc_dev<uint16_t>((size_t) capacity_ * (size_t) kv_stride_);
            ops_.fill(L_, dl.cache_k, 0, (size_t) capacity_ * (size_t) kv_stride_ * sizeof(uint16_t));
            ops_.fill(L_, dl.cache_v, 0, (size_t) capacity_ * (size_t) kv_stride_ * sizeof(uint16_t));
        }

        // Persistent fixed-address workspaces for graph-captured block execution.
        const size_t B = (size_t) g_.block;
        d_meta_        = alloc_dev<int32_t>(2);
        d_rope_        = alloc_dev<float>(B * (size_t) g_.dim);
        d_anchor_embd_ = alloc_dev<float>((size_t) g_.width);
        d_mask_embd_   = alloc_dev<float>((size_t) g_.width);
        d_state_       = alloc_dev<float>(B * (size_t) g_.width);
        d_x_           = alloc_dev<float>(B * (size_t) g_.width);
        d_y_           = alloc_dev<float>(B * (size_t) g_.width);
        d_coeff_       = alloc_dev<float>(B * (size_t) conv_proj_out_);
        d_q_           = alloc_dev<float>(B * (size_t) g_.heads * (size_t) g_.dim);
        d_k_           = alloc_dev<float>(B * (size_t) kv_stride_);
        d_v_           = alloc_dev<float>(B * (size_t) kv_stride_);
        d_attn_y_      = alloc_dev<float>(B * (size_t) g_.heads * (size_t) g_.dim);
        d_gate_        = alloc_dev<float>(B * (size_t) g_.ffn);
        d_up_          = alloc_dev<float>(B * (size_t) g_.ffn);
        d_hidden_      = alloc_dev<float>((size_t) (g_.block - 1) * (size_t) g_.width);
        d_sel_proj_    = alloc_dev<float>((size_t) (g_.block - 1) * (size_t) g_.rank);
        d_logits_      = alloc_dev<float>((size_t) (g_.block - 1) * (size_t) g_.vocab);

        // Pre-upload mask embedding once to device.
        std::vector<float> mask_row((size_t) g_.width);
        dequant_tok_embd(g_.mask, mask_row.data());
        ops_.copy(L_, d_mask_embd_, mask_row.data(), (size_t) g_.width * sizeof(float));

        // Optional shortlist staging device buffer (capped at max_size rows of output head).
        dflash_shortlist_tracker::config scfg;
        scfg.vocab      = g_.vocab;
        scfg.mask_token = g_.mask;
        scfg.enabled    = use_shortlist_;
        shortlist_      = dflash_shortlist_tracker(scfg);
        if (use_shortlist_ && !shortlist_.using_full_vocab()) {
            const size_t max_rows = (size_t) std::min<int32_t>(32768, g_.vocab);
            const size_t rb       = (size_t) row_bytes(src.target_output->type, g_.width);
            d_shortlist_w_        = static_cast<uint8_t *>(arena_.take(max_rows * rb));
            shortlist_host_buf_.resize(max_rows * rb);
        }

        ops_.sync(L_);
    }

    ~dflash_gpu() {
        free_graph();
        release_append_bufs();
    }

    dflash_gpu(const dflash_gpu &)             = delete;
    dflash_gpu & operator=(const dflash_gpu &) = delete;

    void reset(int absolute_start = 0) {
        if (absolute_start < 0 || absolute_start > max_pos) {
            throw error("DFlash2 GPU: invalid start");
        }
        start_ = next_ = absolute_start;
    }

    int length() const { return next_; }
    const dflash_gpu_geom & geom() const { return g_; }
    dflash_shortlist_tracker & shortlist() { return shortlist_; }
    const dflash_shortlist_tracker & shortlist() const { return shortlist_; }
    uint64_t graph_captures() const { return graph_captures_; }
    uint64_t graph_replays() const { return graph_replays_; }
    bool     graphs_enabled() const { return use_graphs_; }

    // Append n rows of verified target hc_mixed taps: [n, n_layers * width].
    void append(const float * token_major_taps, int n) {
        if (n < 0 || n > max_pos - next_ || (n && !token_major_taps)) {
            throw error("DFlash2 GPU: invalid feature batch");
        }
        if (n == 0) return;
        const int skip = std::max(0, n - g_.window);
        const int m    = n - skip;
        const int pos0 = next_ + skip;
        const size_t tap_row = (size_t) g_.width * (size_t) g_.n_layers;
        const float * input  = token_major_taps + (size_t) skip * tap_row;

        ensure_append_bufs(m);
        ops_.copy(L_, d_app_in_, input, (size_t) m * tap_row * sizeof(float));

        q4a_mm mm_fc{};
        mm_fc.w   = fc_;
        mm_fc.x   = d_app_in_;
        mm_fc.ldx = (int32_t) tap_row;
        mm_fc.y   = d_app_x_;
        mm_fc.ldy = g_.width;
        mm_fc.T   = m;
        ops_.mm(L_, mm_fc);

        q4a_norm nm{};
        nm.x    = d_app_x_;
        nm.ldx  = g_.width;
        nm.y    = d_app_x_;
        nm.ldy  = g_.width;
        nm.rows = m;
        nm.n    = g_.width;
        nm.eps  = g_.eps;
        nm.w    = enc_norm_;
        ops_.norm(L_, nm);

        build_rope_table(pos0, m, h_app_rope_);
        ops_.copy(L_, d_app_rope_, h_app_rope_.data(), (size_t) m * (size_t) g_.dim * sizeof(float));

        for (int li = 0; li < g_.n_layers; ++li) {
            const auto & dl = layers_[(size_t) li];
            q4a_mm mmk{};
            mmk.w   = dl.k;
            mmk.x   = d_app_x_;
            mmk.ldx = g_.width;
            mmk.y   = d_app_k_;
            mmk.ldy = kv_stride_;
            mmk.T   = m;
            ops_.mm(L_, mmk);

            q4a_mm mmv{};
            mmv.w   = dl.v;
            mmv.x   = d_app_x_;
            mmv.ldx = g_.width;
            mmv.y   = d_app_v_;
            mmv.ldy = kv_stride_;
            mmv.T   = m;
            ops_.mm(L_, mmv);

            q4a_norm nk{};
            nk.x             = d_app_k_;
            nk.ldx           = g_.dim;
            nk.y             = d_app_k_;
            nk.ldy           = g_.dim;
            nk.rows          = m * g_.kv_heads;
            nk.n             = g_.dim;
            nk.eps           = g_.eps;
            nk.w             = dl.k_norm;
            nk.rope          = d_app_rope_;
            nk.rope_ld       = g_.dim;
            nk.rope_rows_per = g_.kv_heads;
            nk.n_rot         = g_.dim;
            ops_.norm(L_, nk);

            q4a_dflash2_attn ka{};
            ka.op        = 0u;
            ka.n_tokens  = (uint32_t) m;
            ka.heads     = (uint32_t) g_.heads;
            ka.kv_heads  = (uint32_t) g_.kv_heads;
            ka.dim       = (uint32_t) g_.dim;
            ka.window    = (uint32_t) g_.window;
            ka.capacity  = (uint32_t) capacity_;
            ka.start_pos = start_;
            ka.base_pos  = pos0;
            ka.k         = d_app_k_;
            ka.v         = d_app_v_;
            ka.cache_k   = dl.cache_k;
            ka.cache_v   = dl.cache_v;
            if (!ops_.dflash2_attn(L_, ka)) {
                throw error("DFlash2 GPU: backend missing dflash2_attn kernel");
            }
        }
        ops_.sync(L_);
        next_ += n;
    }

    // Run GPU-resident forward pass for one block anchored at `anchor`.
    // Writes logits [(block-1) * vocab] and projected selector hidden [(block-1) * rank] on host.
    void forward_block(int32_t anchor, std::vector<float> & logits_out, std::vector<float> & sel_proj_out) {
        if (anchor < 0 || anchor >= g_.vocab || next_ > max_pos - g_.block ||
            next_ - start_ < std::min(next_, g_.window - 1)) {
            throw error("DFlash2 GPU: invalid anchor or insufficient draft context");
        }
        const int32_t n_pred = g_.block - 1;

        // Refresh compact shortlist weight matrix if shortlist mode is active and dirty.
        const bool active_sl = use_shortlist_ && !shortlist_.using_full_vocab() && d_shortlist_w_ != nullptr;
        int32_t    head_rows = g_.vocab;
        if (active_sl) {
            if (shortlist_.dirty() || !graph_uses_shortlist_ || graph_head_rows_ != shortlist_.active_size()) {
                refresh_shortlist_weights();
                free_graph();  // shape changed; re-capture cleanly on next step
            }
            head_rows = shortlist_.active_size();
        } else if (graph_uses_shortlist_) {
            free_graph();
        }

        // Upload small per-step inputs (meta[2], rope[block, dim], anchor_embd[width]).
        const int32_t meta[2] = {start_, next_};
        ops_.copy(L_, d_meta_, meta, sizeof(meta));
        build_rope_table(next_, g_.block, h_rope_);
        ops_.copy(L_, d_rope_, h_rope_.data(), (size_t) g_.block * (size_t) g_.dim * sizeof(float));
        h_anchor_.resize((size_t) g_.width);
        dequant_tok_embd(anchor, h_anchor_.data());
        ops_.copy(L_, d_anchor_embd_, h_anchor_.data(), (size_t) g_.width * sizeof(float));

        const q4_wdesc & head_w = active_sl ? output_shortlist_ : output_full_;

        if (use_graphs_) {
            if (!warmed_up_) {
                // Warm up eagerly once so any lazy backend kernel checks occur outside graph capture.
                record_block_ops(head_w);
                warmed_up_ = true;
            } else {
                if (graph_id_ < 0) {
                    ops_.graph_begin(L_);
                    record_block_ops(head_w);
                    graph_id_            = ops_.graph_end(L_);
                    graph_uses_shortlist_ = active_sl;
                    graph_head_rows_     = head_rows;
                    ++graph_captures_;
                }
                ops_.graph_launch(L_, graph_id_);
                ++graph_replays_;
            }
        } else {
            record_block_ops(head_w);
        }

        sel_proj_out.resize((size_t) n_pred * (size_t) g_.rank);
        ops_.copy(L_, sel_proj_out.data(), d_sel_proj_, sel_proj_out.size() * sizeof(float));

        if (active_sl) {
            h_sl_logits_.resize((size_t) n_pred * (size_t) head_rows);
            ops_.copy(L_, h_sl_logits_.data(), d_logits_, h_sl_logits_.size() * sizeof(float));
            ops_.sync(L_);
            logits_out.assign((size_t) n_pred * (size_t) g_.vocab, -1.0e30f);
            const auto & ids = shortlist_.active_ids();
            for (int32_t i = 0; i < n_pred; ++i) {
                const float * src_r = h_sl_logits_.data() + (size_t) i * (size_t) head_rows;
                float *       dst_r = logits_out.data() + (size_t) i * (size_t) g_.vocab;
                for (int32_t j = 0; j < head_rows; ++j) {
                    dst_r[(size_t) ids[(size_t) j]] = src_r[(size_t) j];
                }
            }
        } else {
            logits_out.resize((size_t) n_pred * (size_t) g_.vocab);
            ops_.copy(L_, logits_out.data(), d_logits_, logits_out.size() * sizeof(float));
            ops_.sync(L_);
        }
    }

    int select_token(dflash_detail::proposal_tree & tree, int i, int prev) const {
        std::vector<float> pred((size_t) g_.rank), succ((size_t) g_.rank);
        dequant_code(src_sel_pred_, prev, pred.data());
        return tree.expand(i, prev, [&](int, int id, float unary, const float * h) {
            dequant_code(src_sel_succ_, id, succ.data());
            float delta = 0.0f;
            for (int r = 0; r < g_.rank; ++r) delta += pred[(size_t) r] * succ[(size_t) r] * h[r];
            return unary + delta;
        });
    }

    // Apply trilinear selector adjustment in-place to the top-k candidate logits of one row (used for T > 0 sampling).
    void apply_selector_logits(float * row_logits, const float * hidden_rank, int32_t prev) const {
        const int32_t k = std::min<int32_t>(g_.top_k, g_.vocab);
        std::vector<int32_t> ids((size_t) g_.vocab);
        std::iota(ids.begin(), ids.end(), 0);
        for (int32_t id = 0; id < g_.vocab; ++id) {
            if (!std::isfinite(row_logits[(size_t) id])) {
                throw error("DFlash2 GPU: nonfinite draft logit");
            }
        }
        std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int32_t a, int32_t b) {
            return row_logits[(size_t) a] == row_logits[(size_t) b] ? a < b
                                                                    : row_logits[(size_t) a] > row_logits[(size_t) b];
        });
        std::vector<float> pred((size_t) g_.rank), succ((size_t) g_.rank);
        dequant_code(src_sel_pred_, prev, pred.data());
        for (int32_t j = 0; j < k; ++j) {
            const int32_t id = ids[(size_t) j];
            dequant_code(src_sel_succ_, id, succ.data());
            float delta = 0.0f;
            for (int32_t r = 0; r < g_.rank; ++r) {
                delta += pred[(size_t) r] * succ[(size_t) r] * hidden_rank[(size_t) r];
            }
            const float adj = row_logits[(size_t) id] + delta;
            if (!std::isfinite(adj)) throw error("DFlash2 GPU: nonfinite selector score");
            row_logits[(size_t) id] = adj;
        }
    }

    void fill_shortlist_level(const float * row_logits, const float * hidden_rank,
                              dflash_detail::proposal_tree::level & lv, float & p_top_out) const {
        const int32_t k = std::min<int32_t>(dflash_model::top_k, g_.vocab);
        std::vector<int32_t> ids((size_t) g_.vocab);
        std::iota(ids.begin(), ids.end(), 0);
        float max_l = -std::numeric_limits<float>::infinity();
        for (int32_t id = 0; id < g_.vocab; ++id) {
            const float v = row_logits[(size_t) id];
            if (!std::isfinite(v)) throw error("DFlash2 GPU: nonfinite draft logit");
            if (v > max_l) max_l = v;
        }
        std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int32_t a, int32_t b) {
            return row_logits[(size_t) a] == row_logits[(size_t) b] ? a < b
                                                                    : row_logits[(size_t) a] > row_logits[(size_t) b];
        });
        double denom = 0.0;
        for (int32_t j = 0; j < k; ++j) {
            lv.ids[(size_t) j]   = ids[(size_t) j];
            lv.unary[(size_t) j] = row_logits[(size_t) ids[(size_t) j]];
            denom += std::exp((double) (lv.unary[(size_t) j] - max_l));
        }
        p_top_out = denom > 0.0 ? (float) (std::exp((double) (lv.unary[0] - max_l)) / denom) : 0.0f;
        const int32_t copy_r = std::min<int32_t>(g_.rank, dflash_model::rank);
        std::copy_n(hidden_rank, copy_r, lv.hidden.begin());
        if (copy_r < dflash_model::rank) {
            std::fill(lv.hidden.begin() + copy_r, lv.hidden.end(), 0.0f);
        }
    }

  private:
    struct gpu_layer {
        const float *attn_norm = nullptr, *attn_conv_base = nullptr;
        q4_wdesc     attn_conv_proj{};
        q4_wdesc     q{}, k{}, v{};
        const float *q_norm = nullptr, *k_norm = nullptr;
        q4_wdesc     out{};
        const float *ffn_norm = nullptr, *ffn_conv_base = nullptr;
        q4_wdesc     ffn_conv_proj{};
        q4_wdesc     gate{}, up{}, down{};
        uint16_t    *cache_k = nullptr, *cache_v = nullptr;
    };

    template <class T>
    T * alloc_dev(size_t count) {
        return static_cast<T *>(arena_.take(count * sizeof(T)));
    }

    q4_wdesc upload_mat(const gguf_tensor * t) {
        q4_wdesc w{};
        w.type      = t->type;
        w.n_in      = (int32_t) t->ne[0];
        w.n_out     = (int32_t) t->ne[1];
        w.row_bytes = (uint64_t) row_bytes(t->type, t->ne[0]);
        const size_t bytes = (size_t) w.row_bytes * (size_t) w.n_out;
        uint8_t *    dst   = static_cast<uint8_t *>(arena_.take(bytes));
        ops_.copy(L_, dst, t->data, bytes);
        w.data = dst;
        return w;
    }

    const float * upload_f32(const gguf_tensor * t) {
        size_t n = 1;
        for (uint32_t d = 0; d < t->n_dims; ++d) n *= (size_t) t->ne[d];
        float * dst = alloc_dev<float>(n);
        ops_.copy(L_, dst, t->data, n * sizeof(float));
        return dst;
    }

    void dequant_tok_embd(int32_t id, float * dst) const {
        const size_t rb = (size_t) row_bytes(src_tok_embd_->type, g_.width);
        dequantize_row(src_tok_embd_->type, src_tok_embd_->data + (size_t) id * rb, dst, g_.width);
    }

    void dequant_code(const gguf_tensor * table, int32_t id, float * dst) const {
        const size_t rb = (size_t) row_bytes(table->type, g_.rank);
        dequantize_row(table->type, table->data + (size_t) id * rb, dst, g_.rank);
    }

    void build_rope_table(int32_t pos0, int32_t n, std::vector<float> & out) const {
        const int half = g_.dim / 2;
        out.resize((size_t) n * (size_t) g_.dim);
        for (int32_t t = 0; t < n; ++t) {
            float * row = out.data() + (size_t) t * (size_t) g_.dim;
            const double p = (double) (pos0 + t);
            for (int i = 0; i < half; ++i) {
                const double ang   = freq_[(size_t) i] * p;
                row[2 * i]         = (float) std::cos(ang);
                row[2 * i + 1]     = (float) std::sin(ang);
            }
        }
    }

    void refresh_shortlist_weights() {
        const auto & ids = shortlist_.active_ids();
        const size_t rb  = (size_t) row_bytes(src_output_->type, g_.width);
        const size_t n   = ids.size();
        if (shortlist_host_buf_.size() < n * rb) shortlist_host_buf_.resize(n * rb);
        for (size_t i = 0; i < n; ++i) {
            std::memcpy(shortlist_host_buf_.data() + i * rb, src_output_->data + (size_t) ids[i] * rb, rb);
        }
        ops_.copy(L_, d_shortlist_w_, shortlist_host_buf_.data(), n * rb);
        output_shortlist_           = output_full_;
        output_shortlist_.data      = d_shortlist_w_;
        output_shortlist_.n_out     = (int32_t) n;
        shortlist_.clear_dirty();
    }

    void record_block_ops(const q4_wdesc & head_w) {
        const int32_t B = g_.block;
        // Row 0 = anchor embedding, rows 1..B-1 = mask embedding.
        ops_.copy(L_, d_state_, d_anchor_embd_, (size_t) g_.width * sizeof(float));
        for (int32_t t = 1; t < B; ++t) {
            ops_.copy(L_, d_state_ + (size_t) t * (size_t) g_.width, d_mask_embd_, (size_t) g_.width * sizeof(float));
        }

        for (int32_t li = 0; li < g_.n_layers; ++li) {
            const auto & dl = layers_[(size_t) li];

            // --- Attention residual block ---
            {
                q4a_norm nm{};
                nm.x = d_state_; nm.ldx = g_.width; nm.y = d_x_; nm.ldy = g_.width;
                nm.rows = B; nm.n = g_.width; nm.eps = g_.eps; nm.w = dl.attn_norm;
                ops_.norm(L_, nm);

                q4a_mm mc{};
                mc.w = dl.attn_conv_proj; mc.x = d_x_; mc.ldx = g_.width;
                mc.y = d_coeff_; mc.ldy = conv_proj_out_; mc.T = B;
                ops_.mm(L_, mc);

                q4a_dflash2_conv c0{(uint32_t) B, (uint32_t) g_.width, (uint32_t) g_.group, 2u, 0u,
                                    d_x_, dl.attn_conv_base, d_coeff_, d_x_};
                if (!ops_.dflash2_conv(L_, c0)) throw error("DFlash2 GPU: missing dflash2_conv");

                q4a_mm mq{}; mq.w = dl.q; mq.x = d_x_; mq.ldx = g_.width; mq.y = d_q_; mq.ldy = g_.heads * g_.dim; mq.T = B;
                q4a_mm mk{}; mk.w = dl.k; mk.x = d_x_; mk.ldx = g_.width; mk.y = d_k_; mk.ldy = kv_stride_; mk.T = B;
                q4a_mm mv{}; mv.w = dl.v; mv.x = d_x_; mv.ldx = g_.width; mv.y = d_v_; mv.ldy = kv_stride_; mv.T = B;
                ops_.mm(L_, mq);
                ops_.mm(L_, mk);
                ops_.mm(L_, mv);

                q4a_norm nq{};
                nq.x = d_q_; nq.ldx = g_.dim; nq.y = d_q_; nq.ldy = g_.dim;
                nq.rows = B * g_.heads; nq.n = g_.dim; nq.eps = g_.eps; nq.w = dl.q_norm;
                nq.rope = d_rope_; nq.rope_ld = g_.dim; nq.rope_rows_per = g_.heads; nq.n_rot = g_.dim;
                ops_.norm(L_, nq);

                q4a_norm nk{};
                nk.x = d_k_; nk.ldx = g_.dim; nk.y = d_k_; nk.ldy = g_.dim;
                nk.rows = B * g_.kv_heads; nk.n = g_.dim; nk.eps = g_.eps; nk.w = dl.k_norm;
                nk.rope = d_rope_; nk.rope_ld = g_.dim; nk.rope_rows_per = g_.kv_heads; nk.n_rot = g_.dim;
                ops_.norm(L_, nk);

                q4a_dflash2_attn ka{};
                ka.op       = 1u;
                ka.n_tokens = (uint32_t) B;
                ka.heads    = (uint32_t) g_.heads;
                ka.kv_heads = (uint32_t) g_.kv_heads;
                ka.dim      = (uint32_t) g_.dim;
                ka.window   = (uint32_t) g_.window;
                ka.capacity = (uint32_t) capacity_;
                ka.meta     = d_meta_;
                ka.q        = d_q_;
                ka.k        = d_k_;
                ka.v        = d_v_;
                ka.cache_k  = dl.cache_k;
                ka.cache_v  = dl.cache_v;
                ka.out      = d_attn_y_;
                if (!ops_.dflash2_attn(L_, ka)) throw error("DFlash2 GPU: missing dflash2_attn");

                q4a_mm mo{};
                mo.w = dl.out; mo.x = d_attn_y_; mo.ldx = g_.heads * g_.dim;
                mo.y = d_y_; mo.ldy = g_.width; mo.T = B;
                ops_.mm(L_, mo);

                q4a_dflash2_conv c1{(uint32_t) B, (uint32_t) g_.width, (uint32_t) g_.group, 2u, 1u,
                                    d_y_, dl.attn_conv_base, d_coeff_, d_y_};
                if (!ops_.dflash2_conv(L_, c1)) throw error("DFlash2 GPU: missing dflash2_conv");

                q4a_elem ea{};
                ea.op = q4_elem_add; ea.a = d_state_; ea.lda = g_.width; ea.b = d_y_; ea.ldb = g_.width;
                ea.y = d_state_; ea.ldy = g_.width; ea.rows = B; ea.n = g_.width;
                ops_.elem(L_, ea);
            }

            // --- FFN residual block ---
            {
                q4a_norm nm{};
                nm.x = d_state_; nm.ldx = g_.width; nm.y = d_x_; nm.ldy = g_.width;
                nm.rows = B; nm.n = g_.width; nm.eps = g_.eps; nm.w = dl.ffn_norm;
                ops_.norm(L_, nm);

                q4a_mm mc{};
                mc.w = dl.ffn_conv_proj; mc.x = d_x_; mc.ldx = g_.width;
                mc.y = d_coeff_; mc.ldy = conv_proj_out_; mc.T = B;
                ops_.mm(L_, mc);

                q4a_dflash2_conv c0{(uint32_t) B, (uint32_t) g_.width, (uint32_t) g_.group, 2u, 0u,
                                    d_x_, dl.ffn_conv_base, d_coeff_, d_x_};
                if (!ops_.dflash2_conv(L_, c0)) throw error("DFlash2 GPU: missing dflash2_conv");

                q4a_mm mg{}; mg.w = dl.gate; mg.x = d_x_; mg.ldx = g_.width; mg.y = d_gate_; mg.ldy = g_.ffn; mg.T = B;
                q4a_mm mu{}; mu.w = dl.up;   mu.x = d_x_; mu.ldx = g_.width; mu.y = d_up_;   mu.ldy = g_.ffn; mu.T = B;
                ops_.mm(L_, mg);
                ops_.mm(L_, mu);

                q4a_elem es{};
                es.op = q4_elem_swiglu; es.a = d_gate_; es.lda = g_.ffn; es.b = d_up_; es.ldb = g_.ffn;
                es.y = d_gate_; es.ldy = g_.ffn; es.rows = B; es.n = g_.ffn;
                ops_.elem(L_, es);

                q4a_mm md{};
                md.w = dl.down; md.x = d_gate_; md.ldx = g_.ffn;
                md.y = d_y_; md.ldy = g_.width; md.T = B;
                ops_.mm(L_, md);

                q4a_dflash2_conv c1{(uint32_t) B, (uint32_t) g_.width, (uint32_t) g_.group, 2u, 1u,
                                    d_y_, dl.ffn_conv_base, d_coeff_, d_y_};
                if (!ops_.dflash2_conv(L_, c1)) throw error("DFlash2 GPU: missing dflash2_conv");

                q4a_elem ea{};
                ea.op = q4_elem_add; ea.a = d_state_; ea.lda = g_.width; ea.b = d_y_; ea.ldb = g_.width;
                ea.y = d_state_; ea.ldy = g_.width; ea.rows = B; ea.n = g_.width;
                ops_.elem(L_, ea);
            }
        }

        // Output norm on rows 1..B-1 -> selector_hidden + output head logits.
        const int32_t n_pred = B - 1;
        q4a_norm no{};
        no.x = d_state_ + (size_t) g_.width; no.ldx = g_.width;
        no.y = d_hidden_; no.ldy = g_.width;
        no.rows = n_pred; no.n = g_.width; no.eps = g_.eps; no.w = output_norm_;
        ops_.norm(L_, no);

        q4a_mm ms{};
        ms.w = sel_hidden_; ms.x = d_hidden_; ms.ldx = g_.width;
        ms.y = d_sel_proj_; ms.ldy = g_.rank; ms.T = n_pred;
        ops_.mm(L_, ms);

        q4a_mm mh{};
        mh.w = head_w; mh.x = d_hidden_; mh.ldx = g_.width;
        mh.y = d_logits_; mh.ldy = head_w.n_out; mh.T = n_pred;
        ops_.mm(L_, mh);
    }

    void ensure_append_bufs(int m) {
        if (m <= app_cap_) return;
        release_append_bufs();
        const int cap = std::max(m, 64);
        const size_t tap_row = (size_t) g_.width * (size_t) g_.n_layers;
        d_app_in_   = static_cast<float *>(ops_.alloc(dev_, (size_t) cap * tap_row * sizeof(float), q4_mem::device));
        d_app_x_    = static_cast<float *>(ops_.alloc(dev_, (size_t) cap * (size_t) g_.width * sizeof(float), q4_mem::device));
        d_app_k_    = static_cast<float *>(ops_.alloc(dev_, (size_t) cap * (size_t) kv_stride_ * sizeof(float), q4_mem::device));
        d_app_v_    = static_cast<float *>(ops_.alloc(dev_, (size_t) cap * (size_t) kv_stride_ * sizeof(float), q4_mem::device));
        d_app_rope_ = static_cast<float *>(ops_.alloc(dev_, (size_t) cap * (size_t) g_.dim * sizeof(float), q4_mem::device));
        app_cap_    = cap;
    }

    void release_append_bufs() {
        auto rel = [&](float *& p) {
            if (p != nullptr) {
                try { ops_.release(dev_, p, q4_mem::device); } catch (...) {}
                p = nullptr;
            }
        };
        rel(d_app_in_);
        rel(d_app_x_);
        rel(d_app_k_);
        rel(d_app_v_);
        rel(d_app_rope_);
        app_cap_ = 0;
    }

    void free_graph() {
        if (graph_id_ >= 0) {
            try { ops_.graph_free(graph_id_); } catch (...) {}
            graph_id_ = -1;
        }
    }

    q4_dev_ops &           ops_;
    int                    dev_ = 0;
    q4_launch              L_{};
    dflash_gpu_geom        g_{};
    int32_t                capacity_      = 0;
    int32_t                kv_stride_     = 0;
    int32_t                conv_proj_out_ = 0;
    q4_arena               arena_;
    bool                   use_graphs_           = false;
    bool                   use_shortlist_        = false;
    bool                   warmed_up_            = false;
    int                    graph_id_             = -1;
    bool                   graph_uses_shortlist_ = false;
    int32_t                graph_head_rows_      = 0;
    uint64_t               graph_captures_       = 0;
    uint64_t               graph_replays_        = 0;
    int32_t                start_                = 0;
    int32_t                next_                 = 0;

    const gguf_tensor *    src_tok_embd_ = nullptr;
    const gguf_tensor *    src_output_   = nullptr;
    const gguf_tensor *    src_sel_pred_ = nullptr;
    const gguf_tensor *    src_sel_succ_ = nullptr;

    q4_wdesc               fc_{};
    const float *          enc_norm_     = nullptr;
    const float *          output_norm_  = nullptr;
    q4_wdesc               sel_hidden_{};
    q4_wdesc               output_full_{};
    q4_wdesc               output_shortlist_{};
    std::vector<gpu_layer> layers_;

    int32_t *              d_meta_        = nullptr;
    float *                d_rope_        = nullptr;
    float *                d_anchor_embd_ = nullptr;
    float *                d_mask_embd_   = nullptr;
    float *                d_state_       = nullptr;
    float *                d_x_           = nullptr;
    float *                d_y_           = nullptr;
    float *                d_coeff_       = nullptr;
    float *                d_q_           = nullptr;
    float *                d_k_           = nullptr;
    float *                d_v_           = nullptr;
    float *                d_attn_y_      = nullptr;
    float *                d_gate_        = nullptr;
    float *                d_up_          = nullptr;
    float *                d_hidden_      = nullptr;
    float *                d_sel_proj_    = nullptr;
    float *                d_logits_      = nullptr;
    uint8_t *              d_shortlist_w_ = nullptr;

    int                    app_cap_    = 0;
    float *                d_app_in_   = nullptr;
    float *                d_app_x_    = nullptr;
    float *                d_app_k_    = nullptr;
    float *                d_app_v_    = nullptr;
    float *                d_app_rope_ = nullptr;

    std::vector<double>    freq_;
    std::vector<float>     h_rope_;
    std::vector<float>     h_app_rope_;
    std::vector<float>     h_anchor_;
    std::vector<float>     h_sl_logits_;
    std::vector<uint8_t>   shortlist_host_buf_;
    dflash_shortlist_tracker shortlist_;
};

}  // namespace q4
