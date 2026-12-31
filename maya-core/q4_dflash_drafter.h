// Spec: docs/maya-core/spec/modules.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
#pragma once

#include "q4_dflash_cpu.h"
#include "q4_dflash_gpu.h"
#include "q4_draft.h"
#include "q4_model.h"
#include "q4_threads.h"

#include <cstdlib>
#include <memory>

namespace q4 {

// The verifier flushes accepted inputs before asking for a proposal. Never
// project features of speculative rows, even if the target computed them.
// Uses GPU-resident graph-captured dflash_gpu when the backend exposes q4_dev_ops,
// falling back transparently to dflash_cpu on CPU backends.
class dflash_drafter final : public drafter {
    using M = dflash_model;
    const model_tensors &      target_;
    M                          pack_;
    thread_pool                pool_;
    dflash_cpu                 cpu_net_;
    std::unique_ptr<dflash_gpu> gpu_net_;
    std::vector<float>         rows_;
    std::vector<float>         logits_buf_;
    std::vector<float>         sel_proj_buf_;
    int                        tree_width_ = 0;
    dflash_detail::proposal_tree tree_;
    dflash_conf_gate           conf_gate_;
    dflash_shortlist_tracker   cpu_shortlist_;
    std::vector<int32_t>       last_proposed_;
    float                      last_top_conf_ = 1.0f;
    size_t                     last_matched_  = 0;
    bool                       tracking_round_ = false;

    static bool env_flag(const char * name, bool fallback) {
        const char * v = std::getenv(name);
        if (!v || !*v) return fallback;
        return std::string(v) != "0" && std::string(v) != "off" && std::string(v) != "false";
    }

    static int32_t draw_dist(const std::vector<std::pair<int32_t, double>> & dist, double u) {
        if (dist.empty()) return -1;
        double acc = 0.0;
        for (const auto & x : dist) {
            acc += x.second;
            if (u < acc) return x.first;
        }
        return dist.back().first;
    }

    void finish_round_feedback() {
        if (!tracking_round_) return;
        if (!last_proposed_.empty()) {
            conf_gate_.observe(last_top_conf_, (int32_t) last_proposed_.size(), (int32_t) last_matched_);
        }
        last_proposed_.clear();
        last_matched_   = 0;
        tracking_round_ = false;
    }

    void compute_cpu_forward(int32_t anchor, std::vector<float> & logits_out, std::vector<float> & sel_proj_out) {
        // Run the CPU DFlash2 network for one block and collect full logits + selector_hidden rows.
        const auto embed = [&](int id, float * dst) {
            const auto * t = target_.tok_embd;
            dequantize_row(t->type, t->data + (size_t) id * row_bytes(t->type, M::width), dst, M::width);
        };
        const auto head = [&](const float * x, int n, float * dst) {
            const auto * t = target_.output;
            cpu::wmat_view w{t->data, t->type, M::width, M::vocab, size_t(row_bytes(t->type, M::width))};
            cpu::matmul(cpu::default_lane(), &pool_, w, x, M::width, n, dst, M::vocab);
        };
        // Forward via cpu_net_ using a lightweight capture of head outputs and selector projection.
        const int n_pred = M::block - 1;
        logits_out.resize((size_t) n_pred * (size_t) M::vocab);
        sel_proj_out.resize((size_t) n_pred * (size_t) M::rank);
        std::vector<float> hidden_cap((size_t) n_pred * (size_t) M::width);
        const auto cap_head = [&](const float * x, int n, float * dst) {
            std::copy_n(x, (size_t) n * (size_t) M::width, hidden_cap.data());
            head(x, n, dst);
            std::copy_n(dst, (size_t) n * (size_t) M::vocab, logits_out.data());
        };
        (void) cpu_net_.propose(anchor, embed, cap_head, nullptr);
        const auto * t = pack_.selector_hidden;
        cpu::wmat_view w{t->data, t->type, t->ne[0], t->ne[1], size_t(row_bytes(t->type, t->ne[0]))};
        cpu::matmul(cpu::default_lane(), &pool_, w, hidden_cap.data(), w.n_in, n_pred, sel_proj_out.data(), w.n_out);
    }

    static float softmax_top_prob(const float * row, int32_t vocab) {
        float max_l = -std::numeric_limits<float>::infinity();
        for (int32_t i = 0; i < vocab; ++i) {
            if (!std::isfinite(row[i])) throw error("DFlash2: nonfinite draft logit");
            if (row[i] > max_l) max_l = row[i];
        }
        double denom = 0.0;
        for (int32_t i = 0; i < vocab; ++i) {
            const float d = row[i] - max_l;
            if (d > -40.0f) denom += std::exp((double) d);
        }
        return denom > 0.0 ? (float) (1.0 / denom) : 0.0f;
    }

  private:
    void init_drafter(const model & target, int tree_width, backend * be) {
        if (tree_width < 0 || tree_width > 4) throw error("DFlash2: invalid tree width");
        if (target.hp().n_embd != M::width || target.hp().n_vocab != M::vocab ||
            !target_.tok_embd || !target_.output)
            throw error("DFlash2: incompatible target embedding or output");

        dflash_conf_gate::config gcfg;
        gcfg.enabled = env_flag("MAYA_DFLASH2_CONF_GATE", true);
        conf_gate_   = dflash_conf_gate(gcfg);

        const bool use_shortlist = env_flag("MAYA_DFLASH2_SHORTLIST", true);
        const bool use_graphs    = env_flag("MAYA_DFLASH2_GRAPHS", true);
        if (be != nullptr) {
            int           dev = 0;
            ::q4_dev_ops * ops = be->dev_ops(dev);
            if (ops != nullptr) {
                const auto src = dflash_gpu_weights_src::from_model(pack_, target_.tok_embd, target_.output);
                gpu_net_.reset(new dflash_gpu(*ops, dev, src, use_graphs, use_shortlist));
            }
        }
    }

  public:
    dflash_drafter(const model & target, const std::string & path, int threads, int tree_width = 0,
                   backend * be = nullptr)
        : target_(target.w()), pack_(path), pool_(threads), cpu_net_(pack_, cpu::default_lane(), &pool_),
          tree_width_(tree_width) {
        init_drafter(target, tree_width, be);
    }

    dflash_drafter(const model & target, std::unique_ptr<gguf_model_file> opened_draft, int threads,
                   int tree_width = 0, backend * be = nullptr)
        : target_(target.w()), pack_(std::move(opened_draft)), pool_(threads),
          cpu_net_(pack_, cpu::default_lane(), &pool_), tree_width_(tree_width) {
        init_drafter(target, tree_width, be);
    }

    bool                     is_gpu_resident() const { return gpu_net_ != nullptr; }
    const dflash_conf_gate & conf_gate() const { return conf_gate_; }
    const dflash_gpu *       gpu_engine() const { return gpu_net_.get(); }

    draft_source source() const override { return draft_source::trained; }
    const char * name() const override { return "dflash2"; }
    bool         reads_sequence() const override { return true; }

    void begin(const int32_t * prompt, size_t n) override {
        finish_round_feedback();
        if (gpu_net_) {
            gpu_net_->reset();
            gpu_net_->shortlist().reset();
            gpu_net_->shortlist().observe_prompt(prompt, n);
        } else {
            cpu_net_.reset();
            cpu_shortlist_.reset();
            cpu_shortlist_.observe_prompt(prompt, n);
        }
        conf_gate_.reset();
        tree_.depth = 0;
    }

    void wrote(int32_t tok) override {
        if (gpu_net_) {
            gpu_net_->shortlist().observe_token(tok);
        } else {
            cpu_shortlist_.observe_token(tok);
        }
        if (tracking_round_) {
            if (last_matched_ < last_proposed_.size() && last_proposed_[last_matched_] == tok) {
                ++last_matched_;
            } else {
                finish_round_feedback();
            }
        }
    }

    void propose(const draft_query & q, draft_proposal & out) override {
        out.clear();
        finish_round_feedback();
        const int64_t len = q.be->seq_len(q.seq);
        if (len < 0 || size_t(len + 1) != q.n_hist)
            throw error("DFlash2: pending token and target sequence disagree");
        const int count = tree_.limit(int(len), q.n_max);
        if (count < 1 || len > 1048576 - M::block) {
            tree_.depth = 0;
            return;
        }

        const bool sampled = (q.q_smp != nullptr && q.rng != nullptr);

        // Greedy sibling-branch resume when the target picked a non-primary branch of the last tree.
        if (!sampled && tree_.resume(int(len), q.hist, count, out.tokens, [&](int i, int parent) {
                return gpu_net_ ? gpu_net_->select_token(tree_, i, parent) : cpu_net_.select(tree_, i, parent);
            })) {
            out.cum.assign(out.tokens.size(), 1.0f);
            return;
        }
        tree_.depth = 0;

        // Sync verified target hc_mixed taps into GPU or CPU KV cache.
        const int cur_len = gpu_net_ ? gpu_net_->length() : cpu_net_.length();
        if (cur_len > len || len - cur_len > M::window) {
            const int start = std::max(0, int(len) - M::window);
            if (gpu_net_) gpu_net_->reset(start);
            else cpu_net_.reset(start);
        }
        const int first = gpu_net_ ? gpu_net_->length() : cpu_net_.length();
        if (!q.be->dflash_read(q.seq, first, rows_)) {
            if (gpu_net_) gpu_net_->reset();
            else cpu_net_.reset();
            return;
        }
        if (gpu_net_) {
            gpu_net_->append(rows_.data(), int(len) - first);
        } else {
            cpu_net_.append(rows_.data(), int(len) - first);
        }

        const int32_t anchor = q.hist[q.n_hist - 1];

        // Sampled decoding (T > 0): emit exact draft distributions out.q for lossless rejection sampling.
        if (sampled) {
            if (gpu_net_) {
                gpu_net_->forward_block(anchor, logits_buf_, sel_proj_buf_);
            } else {
                compute_cpu_forward(anchor, logits_buf_, sel_proj_buf_);
            }
            const int32_t V      = M::vocab;
            const int32_t n_pred = std::min<int32_t>(count, M::block - 1);
            int32_t       prev   = anchor;
            float         cum_c  = 1.0f;
            std::vector<std::pair<int32_t, double>> dist;

            // Evaluate step-0 confidence for per-confidence-bin adaptive window gating.
            const float step0_conf = softmax_top_prob(logits_buf_.data(), V);
            const int32_t gated_n  = std::max<int32_t>(q.n_free, conf_gate_.recommend_window(n_pred, step0_conf));
            const int32_t limit_n  = std::min<int32_t>(n_pred, gated_n);

            for (int32_t i = 0; i < limit_n; ++i) {
                float *       row_l = logits_buf_.data() + (size_t) i * (size_t) V;
                const float * row_h = sel_proj_buf_.data() + (size_t) i * (size_t) M::rank;
                if (gpu_net_) {
                    gpu_net_->apply_selector_logits(row_l, row_h, prev);
                } else {
                    // Apply trilinear selector adjustment on CPU path.
                    std::vector<int32_t> ids((size_t) V);
                    std::iota(ids.begin(), ids.end(), 0);
                    for (int32_t id = 0; id < V; ++id) {
                        if (!std::isfinite(row_l[id])) throw error("DFlash2: nonfinite draft logit");
                    }
                    std::partial_sort(ids.begin(), ids.begin() + M::top_k, ids.end(), [&](int32_t a, int32_t b) {
                        return row_l[a] == row_l[b] ? a < b : row_l[a] > row_l[b];
                    });
                    float pred[M::rank], succ[M::rank];
                    dequantize_row(pack_.selector_predecessor->type,
                                   pack_.selector_predecessor->data + (size_t) prev * row_bytes(pack_.selector_predecessor->type, M::rank),
                                   pred, M::rank);
                    for (int32_t j = 0; j < M::top_k; ++j) {
                        const int32_t id = ids[(size_t) j];
                        dequantize_row(pack_.selector_successor->type,
                                       pack_.selector_successor->data + (size_t) id * row_bytes(pack_.selector_successor->type, M::rank),
                                       succ, M::rank);
                        const float adj = dflash_detail::score(row_l[id], pred, succ, row_h);
                        if (!std::isfinite(adj)) throw error("DFlash2: nonfinite selector score");
                        row_l[id] = adj;
                    }
                }
                const float p_top = softmax_top_prob(row_l, V);
                if (i >= q.n_free && p_top < q.p_min) break;
                q.q_smp->distribution(row_l, dist);
                const int32_t d = draw_dist(dist, q.rng->uniform());
                if (d < 0) break;
                out.q.resize((out.tokens.size() + 1) * (size_t) V, 0.0f);
                float * qr = out.q.data() + out.tokens.size() * (size_t) V;
                for (const auto & x : dist) {
                    qr[(size_t) x.first] = (float) x.second;
                }
                out.tokens.push_back(d);
                cum_c *= std::min(1.0f, std::max(0.0f, qr[(size_t) d]));
                out.cum.push_back(cum_c);
                prev = d;
            }
            if (!out.tokens.empty()) {
                last_proposed_  = out.tokens;
                last_top_conf_  = step0_conf;
                last_matched_   = 0;
                tracking_round_ = true;
            }
            return;
        }

        // Greedy mode (GPU-resident or CPU fallback).
        tree_.start(int(len), q.n_max, tree_width_);
        if (gpu_net_) {
            gpu_net_->forward_block(anchor, logits_buf_, sel_proj_buf_);
            tree_.anchor = anchor;
            float   cum_c      = 1.0f;
            float   step0_conf = 1.0f;
            int32_t prev       = anchor;
            int32_t limit_n    = count;
            for (int i = 0; i < M::block - 1; ++i) {
                float p_top = 1.0f;
                gpu_net_->fill_shortlist_level(logits_buf_.data() + (size_t) i * (size_t) M::vocab,
                                               sel_proj_buf_.data() + (size_t) i * (size_t) M::rank,
                                               tree_.levels[(size_t) i], p_top);
                if (i == 0) {
                    step0_conf = p_top;
                    const int32_t gated = std::max<int32_t>(q.n_free, conf_gate_.recommend_window(count, step0_conf));
                    limit_n             = std::min<int32_t>(count, gated);
                }
                const int32_t tok = gpu_net_->select_token(tree_, i, prev);
                prev              = tok;
                if (i < limit_n) {
                    if (i >= q.n_free && p_top < q.p_min) {
                        limit_n = i;
                    } else {
                        out.tokens.push_back(tok);
                        cum_c *= std::min(1.0f, std::max(0.0f, p_top));
                        out.cum.push_back(cum_c);
                    }
                }
            }
            if (!out.tokens.empty()) {
                last_proposed_  = out.tokens;
                last_top_conf_  = step0_conf;
                last_matched_   = 0;
                tracking_round_ = true;
            }
            return;
        }

        const auto embed = [&](int id, float * dst) {
            const auto * t = target_.tok_embd;
            dequantize_row(t->type, t->data + (size_t) id * row_bytes(t->type, M::width), dst, M::width);
        };
        const auto head = [&](const float * x, int n, float * dst) {
            const auto * t = target_.output;
            cpu::wmat_view w{t->data, t->type, M::width, M::vocab, size_t(row_bytes(t->type, M::width))};
            cpu::matmul(cpu::default_lane(), &pool_, w, x, M::width, n, dst, M::vocab);
        };
        const auto ids = cpu_net_.propose(anchor, embed, head, &tree_);
        out.tokens.assign(ids.begin(), ids.begin() + count);
        out.cum.assign(out.tokens.size(), 1.0f);
    }
};

}  // namespace q4
