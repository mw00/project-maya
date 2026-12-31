// Spec: docs/maya-core/spec/modules.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
//
// CPU reference for the Qwen4 DFlash2 draft. Only verified hc_mixed features
// enter history. Convolution and temporary attention rows are block-local.
#pragma once

#include "q4_dflash_model.h"
#include "q4_quant.h"
#include "cpu/q4_cpu.h"

#include <cmath>
#include <limits>
#include <numeric>

namespace q4 {
namespace dflash_detail {

using M = dflash_model;
using rows = std::vector<float>;
constexpr int groups = M::width / M::group;
constexpr int stride = M::kv_heads * M::dim;

inline void normalize(float * x, const float * scale, int n) {
    float sum = 0;
    for (int i = 0; i < n; ++i) sum += x[i] * x[i];
    const float gain = 1.f / std::sqrt(sum / float(n) + M::eps);
    for (int i = 0; i < n; ++i) x[i] *= gain * scale[i];
}

inline void rotate(float * x, int pos) {
    static constexpr int half_dim = M::dim / 2;
    static const auto freq = [] {
        std::array<double, half_dim> f{};
        for (int i = 0; i < half_dim; ++i) f[i] = std::pow(double(M::theta), -double(i) / half_dim);
        return f;
    }();
    for (int i = 0; i < half_dim; ++i) {
        const float c = float(std::cos(freq[i] * pos)), s = float(std::sin(freq[i] * pos));
        const float a = x[i], b = x[i + half_dim];
        x[i] = c * a - s * b;
        x[i + half_dim] = s * a + c * b;
    }
}

// Base is [side, lag, channel]. Dynamic coefficients are [token, side, lag, group].
// Traverse backwards to preserve the predecessor until its last use.
inline void convolve(rows & x, const float * base, const rows & coefficients, int side) {
    for (int t = M::block - 1; t >= 0; --t) {
        const float * d = coefficients.data() + (4 * t + 2 * side) * groups;
        const float * b = base + 2 * side * M::width;
        for (int i = 0; i < M::width; ++i) {
            const int j = t * M::width + i;
            const int g = i / M::group;
            x[j] = (b[i] + d[g]) * x[j] +
                   (t ? (b[M::width + i] + d[groups + g]) * x[j - M::width] : 0.f);
        }
    }
}

struct kv_row {
    std::array<uint16_t, stride> key, value;
};
using history = std::vector<kv_row>;

inline void attend(float * dst, const float * q, int h, int pos, int start, const history & cache) {
    const int off = (h / (M::heads / M::kv_heads)) * M::dim;
    const int first = std::max(start, pos + 1 - M::window);
    std::array<float, M::window> scores;
    float peak = -std::numeric_limits<float>::infinity();
    for (int i = first; i <= pos; ++i) {
        const auto * k = cache[i % cache.size()].key.data() + off;
        float dot = 0.f;
        for (int j = 0; j < M::dim; ++j) dot += q[j] * bf16_to_fp32(k[j]);
        scores[i - first] = dot / std::sqrt(float(M::dim));
        peak = std::max(peak, scores[i - first]);
    }
    std::fill_n(dst, M::dim, 0.f);
    float sum = 0.f;
    for (int i = first; i <= pos; ++i) {
        const auto * v = cache[i % cache.size()].value.data() + off;
        const float w = std::exp(scores[i - first] - peak);
        sum += w;
        for (int j = 0; j < M::dim; ++j) dst[j] += w * bf16_to_fp32(v[j]);
    }
    for (int j = 0; j < M::dim; ++j) dst[j] /= sum;
}

inline float score(float unary, const float * pred, const float * succ, const float * hidden) {
    float delta = 0.f;
    for (int i = 0; i < M::rank; ++i) delta += pred[i] * succ[i] * hidden[i];
    return unary + delta;
}

// The unary shortlist and hidden projection are shared by all parents at
// a depth. Expand only the branch which the target actually selected.
struct proposal_tree {
    struct level {
        std::array<int, M::top_k> ids{};
        std::array<float, M::top_k> unary{};
        std::array<float, M::rank> hidden{};
        std::array<int, 5> children{};
    };
    std::array<level, M::block - 1> levels{};
    int root = 0, depth = 0, width = 0, anchor = 0; // width counts alternatives beyond the primary

    static int limit(int pos, int requested) {
        return std::min({requested, M::block - 1, 127 - pos % 128});
    }

    void start(int pos, int requested, int alternatives) {
        root = pos;
        depth = limit(pos, requested);
        width = depth == std::min(requested, M::block - 1) ? alternatives : 0;
    }

    template<class Score>
    int expand(int i, int parent, Score evaluate) {
        if (width < 0 || width > 4) throw error("DFlash2: invalid tree width");
        auto & l = levels[i];
        std::array<int, M::top_k> order;
        std::iota(order.begin(), order.end(), 0);
        std::array<float, M::top_k> scores;
        for (int j : order) {
            scores[j] = evaluate(parent, l.ids[j], l.unary[j], l.hidden.data());
            if (!std::isfinite(scores[j])) throw error("DFlash2: nonfinite selector score");
        }
        std::partial_sort(order.begin(), order.begin() + width + 1, order.end(), [&](int a, int b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        for (int j = 0; j <= width; ++j) l.children[j] = l.ids[order[j]];
        return l.children[0];
    }

    // The backend has rolled back rejected rows. The history now includes
    // the pending replacement token, at absolute position pos.
    int follow(int pos, const int32_t * hist) {
        const int k = pos - root;
        if (!width || k < 1 || k >= depth || hist[root] != anchor) return 0;
        for (int i = 0; i < k - 1; ++i)
            if (hist[root + i + 1] != levels[i].children[0]) return 0;
        auto & siblings = levels[k - 1].children;
        for (int j = 1; j <= width; ++j) {
            if (siblings[j] != hist[pos]) continue;
            std::swap(siblings[0], siblings[j]);
            return k;
        }
        return 0;
    }

    template<class Select>
    bool resume(int pos, const int32_t * hist, int count, std::vector<int32_t> & tokens, Select select) {
        const int first = follow(pos, hist);
        if (!first) return false;
        depth = std::min(depth, first + count);
        int parent = hist[pos];
        for (int i = first; i < depth; ++i) {
            parent = select(i, parent);
            tokens.push_back(parent);
        }
        return true;
    }
};

}  // namespace dflash_detail

class dflash_cpu {
    using M = dflash_model;
    using rows = dflash_detail::rows;
    using tensor = const gguf_tensor *;
    const M & model_;
    const cpu::lane & lane_;
    thread_pool * pool_;
    static constexpr int capacity = M::window + M::block;
    static constexpr int max_pos = 1048576;
    std::array<dflash_detail::history, M::taps.size()> cache_;
    int start_ = 0, next_ = 0;

    static const float * weights(tensor t) { return reinterpret_cast<const float *>(t->data); }

    rows project(tensor t, const float * x, int n) const {
        cpu::wmat_view w{t->data, t->type, t->ne[0], t->ne[1], size_t(row_bytes(t->type, t->ne[0]))};
        rows y(size_t(n) * w.n_out);
        cpu::matmul(lane_, pool_, w, x, w.n_in, n, y.data(), w.n_out);
        return y;
    }

    // Verified context and proposed rows use the same K/V projections but
    // only proposed rows went through the layer's input norm and convolution.
    void store(size_t layer, const rows & x, int n, int pos) {
        const auto & l = model_.layers[layer];
        auto k = project(l.k, x.data(), n);
        const auto v = project(l.v, x.data(), n);
        for (int t = 0; t < n; ++t) {
            const int offset = t * dflash_detail::stride;
            for (int h = 0; h < M::kv_heads; ++h) {
                float * head = k.data() + offset + h * M::dim;
                dflash_detail::normalize(head, weights(l.k_norm), M::dim);
                dflash_detail::rotate(head, pos + t);
            }
            auto & dest = cache_[layer][(pos + t) % capacity];
            for (int i = 0; i < dflash_detail::stride; ++i) {
                dest.key[i] = fp32_to_bf16(k[offset + i]);
                dest.value[i] = fp32_to_bf16(v[offset + i]);
            }
        }
    }

    rows attention(size_t layer, const rows & x) {
        const auto & l = model_.layers[layer];
        store(layer, x, M::block, next_);
        auto q = project(l.q, x.data(), M::block);
        rows y(q.size());
        for (int t = 0; t < M::block; ++t) {
            for (int h = 0; h < M::heads; ++h) {
                const int offset = t * M::width + h * M::dim;
                auto * head = q.data() + offset;
                dflash_detail::normalize(head, weights(l.q_norm), M::dim);
                dflash_detail::rotate(head, next_ + t);
                dflash_detail::attend(y.data() + offset, head, h, next_ + t, start_, cache_[layer]);
            }
        }
        return project(l.out, y.data(), M::block);
    }

    rows feed_forward(const M::layer & l, const rows & x) const {
        auto gate = project(l.gate, x.data(), M::block);
        const auto up = project(l.up, x.data(), M::block);
        for (size_t i = 0; i < gate.size(); ++i)
            gate[i] = gate[i] / (1.f + std::exp(-gate[i])) * up[i];
        return project(l.down, gate.data(), M::block);
    }

    template<class F>
    void residual(rows & state, tensor norm, tensor base, tensor projection, F transform) const {
        rows x = state;
        for (int i = 0; i < M::block; ++i)
            dflash_detail::normalize(x.data() + i * M::width, weights(norm), M::width);
        const auto coeff = project(projection, x.data(), M::block);
        dflash_detail::convolve(x, weights(base), coeff, 0);
        auto y = transform(x);
        dflash_detail::convolve(y, weights(base), coeff, 1);
        for (size_t i = 0; i < y.size(); ++i) state[i] += y[i];
    }

    static void code(tensor table, int id, float * dst) {
        const auto * row = table->data + id * row_bytes(table->type, M::rank);
        dequantize_row(table->type, row, dst, M::rank);
    }

    static void shortlist(const float * logits, const float * hidden, dflash_detail::proposal_tree::level & l) {
        std::vector<int> ids(M::vocab);
        std::iota(ids.begin(), ids.end(), 0);
        for (int id : ids)
            if (!std::isfinite(logits[id])) throw error("DFlash2: nonfinite draft logit");
        std::partial_sort(ids.begin(), ids.begin() + M::top_k, ids.end(), [=](int a, int b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
        for (int i = 0; i < M::top_k; ++i) {
            l.ids[i] = ids[i];
            l.unary[i] = logits[ids[i]];
        }
        std::copy_n(hidden, M::rank, l.hidden.begin());
    }

public:
    int select(dflash_detail::proposal_tree & tree, int i, int prev) const {
        float pred[M::rank], succ[M::rank];
        code(model_.selector_predecessor, prev, pred);
        return tree.expand(i, prev, [&](int, int id, float unary, const float * h) {
            code(model_.selector_successor, id, succ);
            return dflash_detail::score(unary, pred, succ, h);
        });
    }

    dflash_cpu(const M & m, const cpu::lane & lane, thread_pool * pool)
        : model_(m), lane_(lane), pool_(pool) {
        for (auto & c : cache_) c.resize(capacity);
    }

    // To resume a prefix, reset to its oldest retained position, then replay
    // the last window of verified target features in chronological order.
    void reset(int absolute_start = 0) {
        if (absolute_start < 0 || absolute_start > max_pos) throw error("DFlash2: invalid start");
        start_ = next_ = absolute_start;
    }

    int length() const { return next_; }

    void append(const float * token_major_taps, int n) {
        if (n < 0 || n > max_pos - next_ || (n && !token_major_taps))
            throw error("DFlash2: invalid feature batch");
        if (!n) return;
        const int skip = std::max(0, n - M::window);
        const auto * input = token_major_taps + size_t(skip) * M::width * M::taps.size();
        auto x = project(model_.fc, input, n - skip);
        for (int t = 0; t < n - skip; ++t)
            dflash_detail::normalize(x.data() + t * M::width, weights(model_.enc_norm), M::width);
        for (size_t i = 0; i < cache_.size(); ++i) store(i, x, n - skip, next_ + skip);
        next_ += n;
    }

    // embed(id, dst) writes a single target embedding. head(rows, n, dst)
    // projects n normalized rows to raw vocabulary logits, without sampling.
    template<class Embed, class Head>
    std::array<int, M::block - 1> propose(int anchor, Embed embed, Head head,
                                         dflash_detail::proposal_tree * branches = nullptr) {
        if (anchor < 0 || anchor >= M::vocab || next_ > max_pos - M::block ||
            next_ - start_ < std::min(next_, M::window - 1))
            throw error("DFlash2: invalid anchor or insufficient draft context");
        rows state(M::block * M::width);
        for (int t = 0; t < M::block; ++t) embed(t ? M::mask : anchor, state.data() + t * M::width);
        for (size_t i = 0; i < model_.layers.size(); ++i) {
            const auto & l = model_.layers[i];
            residual(state, l.attn_norm, l.attn_conv_base, l.attn_conv_proj,
                     [&](const rows & x) { return attention(i, x); });
            residual(state, l.ffn_norm, l.ffn_conv_base, l.ffn_conv_proj,
                     [&](const rows & x) { return feed_forward(l, x); });
        }
        constexpr int n = M::block - 1;
        float * hidden = state.data() + M::width;
        for (int i = 0; i < n; ++i)
            dflash_detail::normalize(hidden + i * M::width, weights(model_.output_norm), M::width);
        rows logits(n * M::vocab);
        head(static_cast<const float *>(hidden), n, logits.data());
        const auto projected = project(model_.selector_hidden, hidden, n);
        std::array<int, n> result{};
        dflash_detail::proposal_tree linear;
        auto & tree = branches ? *branches : linear;
        tree.anchor = anchor;
        for (int i = 0; i < n; ++i) {
            shortlist(logits.data() + i * M::vocab, projected.data() + i * M::rank, tree.levels[i]);
            result[i] = select(tree, i, anchor);
            anchor = result[i];
        }
        return result;
    }
};

}  // namespace q4
