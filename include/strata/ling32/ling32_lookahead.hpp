// include/strata/ling32/ling32_lookahead.hpp - the lookahead router API of Ling-3.2-Air: per-layer demand prediction for the tiering lanes.
//
// Section 2 of the file holds two predictors per MoE layer il: lookahead_router_k2 and _k4, each S8_K [E, D] + an F32 bias.  Given the residual
// stream ENTERING layer s = max(0, il - k) they predict which experts layer il will route to:
//     u = x_pre_attn[s] * rsqrt(mean(x_pre_attn[s]^2) + 1e-6)        (unit RMSNorm, no gamma)
//     logits = u @ W^T + b ;  then the ALF-LB ranking of layer il: score = sigmoid(logits) + expert_bias[il], top-4 of 8 groups by top-2 sum,
//     best experts first.
// The engine evaluates this for single-token decode, verify batches and prefill chunks and hands the ranked lists to a DemandSink:
//   * Mode B (VRAM + pinned RAM) issues H2D DMA for the missing experts k = 2 layers ahead,
//   * Mode C (O_DIRECT) issues reads k = 4 layers ahead,
//   * Mode A (everything resident) needs no prefetch; the engine only logs how good the prediction was (LookaheadStats).
// The sink is called from a CUDA host callback (not from the compute thread): it must return quickly and not call CUDA.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace strata::ling32 {

constexpr int kLookaheadTopN = 32;          // ranked experts kept per token and prediction
constexpr int kLookaheadKs[2] = {2, 4};     // the two predictors

// The layer a prediction for `target_layer` is made at: s = max(0, target - k).
inline int lookahead_source_layer(int target_layer, int k) { return std::max(0, target_layer - k); }

// How a batch's per-token ranked lists are merged into one ranked list of experts.
enum class UnionRank : uint8_t { ByCount = 0, ByMass = 1 };  // by how many tokens name the expert (ties: best rank sum), or by the sum of rank-weights

// ranked: n tokens x top_n expert ids, best first.  Returns every expert named by any token, best first.
//   ByCount: more tokens naming it first, then the smaller sum of ranks, then the lower id.
//   ByMass:  a token gives its rank-r expert mass (top_n - r); larger total first, then lower id.
inline std::vector<int> rank_union(const int* ranked, int n, int top_n, UnionRank mode, int n_experts) {
    std::vector<int> count(n_experts, 0), rsum(n_experts, 0), mass(n_experts, 0);
    for (int t = 0; t < n; ++t)
        for (int r = 0; r < top_n; ++r) {
            const int e = ranked[static_cast<size_t>(t) * top_n + r];
            ++count[e];
            rsum[e] += r;
            mass[e] += top_n - r;
        }
    std::vector<int> ids;
    for (int e = 0; e < n_experts; ++e)
        if (count[e]) ids.push_back(e);
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
        if (mode == UnionRank::ByCount) {
            if (count[a] != count[b]) return count[a] > count[b];
            if (rsum[a] != rsum[b]) return rsum[a] < rsum[b];
        } else if (mass[a] != mass[b]) {
            return mass[a] > mass[b];
        }
        return a < b;
    });
    return ids;
}

// Receives a prediction as soon as it is computed.  ranked: n tokens x top_n expert ids of layer `target_layer` (best first), made from the
// input of layer lookahead_source_layer(target_layer, k); host memory valid only during the call.
class DemandSink {
public:
    virtual ~DemandSink() = default;
    virtual void on_prediction(int target_layer, int k, const int* ranked, int n_tokens, int top_n) = 0;
    // false: a forward of n_tokens makes no use of the predictions, so the engine does not compute them (the predictor GEMV, router and host callback of every layer cost
    // decode time).  The statistics and capture modes ignore this and always compute them.
    virtual bool wants_prediction(int n_tokens) const { (void)n_tokens; return true; }
};

// Prediction against truth, per layer and per predictor: top-K hit rate and routing-mass coverage, per token and for the union over a batch.
struct LookaheadStats {
    static constexpr int kKs = 4;
    static constexpr int kTopK[kKs] = {8, 10, 16, 24};
    static constexpr int kBudgets = 5;
    static constexpr int kBudget[kBudgets] = {16, 24, 32, 48, 64};
    struct Cell {
        double hit[kKs] = {}, mass[kKs] = {};      // sum over tokens of |true8 & predicted top-K| / 8, and of the routing weight (sum 1) of those experts
        double union_recall[kBudgets] = {};        // sum over batches of the share of the batch's true union found in the top-B of the ranked union (ByCount)
        int64_t tokens = 0, batches = 0;
    };
    std::vector<Cell> cell;                        // [layer * 2 + (k == 4)]
    int n_layers = 0;
    void init(int layers) { n_layers = layers; cell.assign(static_cast<size_t>(layers) * 2, Cell{}); }

    // one batch: true ids/weights [n][top_k] (weights sum to the routing scale; normalised here), predicted ranked lists [n][top_n]
    void add(int layer, int k, const int* true_idx, const float* true_w, int top_k, const int* ranked, int top_n, int n, int n_experts) {
        Cell& c = cell[static_cast<size_t>(layer) * 2 + (k == 4 ? 1 : 0)];
        for (int t = 0; t < n; ++t) {
            float tot = 0;
            for (int j = 0; j < top_k; ++j) tot += true_w[t * top_k + j];
            for (int q = 0; q < kKs; ++q) {
                int hits = 0;
                double m = 0;
                for (int j = 0; j < top_k; ++j) {
                    const int e = true_idx[t * top_k + j];
                    bool in = false;
                    for (int r = 0; r < std::min(kTopK[q], top_n); ++r) in = in || ranked[static_cast<size_t>(t) * top_n + r] == e;
                    if (in) { ++hits; m += true_w[t * top_k + j] / (tot > 0 ? tot : 1.0f); }
                }
                c.hit[q] += static_cast<double>(hits) / top_k;
                c.mass[q] += m;
            }
            ++c.tokens;
        }
        std::vector<char> in_true(n_experts, 0);
        int u = 0;
        for (int i = 0; i < n * top_k; ++i)
            if (!in_true[true_idx[i]]) { in_true[true_idx[i]] = 1; ++u; }
        const std::vector<int> order = rank_union(ranked, n, top_n, UnionRank::ByCount, n_experts);
        for (int q = 0; q < kBudgets; ++q) {
            int found = 0;
            for (int r = 0; r < std::min<int>(kBudget[q], static_cast<int>(order.size())); ++r) found += in_true[order[r]];
            c.union_recall[q] += static_cast<double>(found) / u;
        }
        ++c.batches;
    }
};

}  // namespace strata::ling32
