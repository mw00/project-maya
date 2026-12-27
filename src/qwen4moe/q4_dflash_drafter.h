// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
#pragma once

#include "q4_dflash_cpu.h"
#include "q4_draft.h"
#include "q4_model.h"
#include "q4_threads.h"

namespace q4 {

// The verifier flushes accepted inputs before asking for a proposal. Never
// project features of speculative rows, even if the target computed them.
class dflash_drafter final : public drafter {
    using M = dflash_model;
    const model_tensors & target_;
    M                     pack_;
    thread_pool           pool_;
    dflash_cpu            net_;
    std::vector<float>    rows_;
    int                   tree_width_;
    dflash_detail::proposal_tree tree_;

public:
    dflash_drafter(const model & target, const std::string & path, int threads, int tree_width = 0)
        : target_(target.w()), pack_(path), pool_(threads), net_(pack_, cpu::default_lane(), &pool_),
          tree_width_(tree_width) {
        if (tree_width < 0 || tree_width > 4) throw error("DFlash2: invalid tree width");
        if (target.hp().n_embd != M::width || target.hp().n_vocab != M::vocab ||
            !target_.tok_embd || !target_.output)
            throw error("DFlash2: incompatible target embedding or output");
    }

    draft_source source() const override { return draft_source::trained; }
    const char * name() const override { return "dflash2"; }
    bool reads_sequence() const override { return true; }
    void begin(const int32_t *, size_t) override { net_.reset(); tree_.depth = 0; }

    void propose(const draft_query & q, draft_proposal & out) override {
        out.clear();
        const int64_t len = q.be->seq_len(q.seq);
        if (len < 0 || size_t(len + 1) != q.n_hist)
            throw error("DFlash2: pending token and target sequence disagree");
        const int count = tree_.limit(int(len), q.n_max);
        if (count < 1 || len > 1048576 - M::block) {
            tree_.depth = 0;
            return;
        }
        // A sibling was selected by the target. Only its descendants enter
        // the next contiguous verification window. Project committed features
        // together at the next fresh block, never the rejected suffix.
        if (tree_.resume(int(len), q.hist, count, out.tokens,
                         [&](int i, int parent) { return net_.select(tree_, i, parent); })) return;
        tree_.depth = 0;
        if (net_.length() > len || len - net_.length() > M::window)
            net_.reset(std::max(0, int(len) - M::window));
        const int first = net_.length();
        if (!q.be->dflash_read(q.seq, first, rows_)) {
            net_.reset();
            return;
        }
        net_.append(rows_.data(), int(len) - first);
        const auto embed = [&](int id, float * dst) {
            const auto * t = target_.tok_embd;
            dequantize_row(t->type, t->data + id * row_bytes(t->type, M::width), dst, M::width);
        };
        const auto head = [&](const float * x, int n, float * dst) {
            const auto * t = target_.output;
            cpu::wmat_view w{t->data, t->type, M::width, M::vocab, size_t(row_bytes(t->type, M::width))};
            cpu::matmul(cpu::default_lane(), &pool_, w, x, M::width, n, dst, M::vocab);
        };
        tree_.start(int(len), q.n_max, tree_width_);
        const auto ids = net_.propose(q.hist[q.n_hist - 1], embed, head, &tree_);
        out.tokens.assign(ids.begin(), ids.begin() + count);
    }
};

}  // namespace q4
