// include/strata/spec/ubtree.hpp - Compact T<=8 UBTree selector & greedy tree walk.
//
// Header-only, no device types: shared between CPU tests, DFlash2 host readback,
// Verifier tree staging, and the CLI/serve generation loop.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::spec {

struct TreePlan {
    static constexpr int kMaxT = 8;
    int T = 1;                             ///< active tree size in [1, kMaxT]
    int32_t tok[kMaxT] = {};               ///< tok[0] = anchor; tok[1..T-1] = drafted tokens
    int32_t parent[kMaxT] = {};            ///< parent[0] = -1; parent[u] in [0, u - 1]
    int32_t depth[kMaxT] = {};             ///< depth[0] = 0; depth[u] = depth[parent[u]] + 1
    uint32_t anc_mask[kMaxT] = {};         ///< strict ancestor bitmask (bit p set iff p is strict ancestor of u)
    float reach[kMaxT] = {};               ///< reach[0] = 1.0; reach[u] = prod of conditional probs along root->u

    /// True iff prefix [0..n-1] is a plain linear chain parent[u] == u - 1.
    bool is_linear_prefix(int n) const {
        const int lim = std::clamp(n, 1, T);
        if (parent[0] != -1) return false;
        for (int u = 1; u < lim; ++u) {
            if (parent[u] != u - 1) return false;
        }
        return true;
    }

    /// Prefix-optimal size T in [1, cap]: keep node u while reach[u] >= min_reach.
    /// Since best-first UBTree pops nodes in non-increasing reach order, every prefix
    /// {0, 1, ..., t - 1} is the exact globally optimal rooted subtree of size t.
    int prefix_for_threshold(int cap, double min_reach) const {
        const int lim = std::clamp(cap, 1, T);
        if (min_reach <= 0.0) return lim;
        int keep = 1;
        while (keep < lim && (double) reach[keep] >= min_reach) ++keep;
        return keep;
    }

    /// Renewal-reward (Dinkelbach) optimal prefix size T in [1, cap]:
    /// piecewise marginal row cost (c_slope_lo for T=2..4, c_slope_hi for T=5..8);
    /// admits node u (1-based size t=u+1) iff reach[u] >= min(max_thresh, max(peak_rate, session_rate) * dC(t)).
    int best_prefix_for_cost(int cap, double c0, double c_slope_hi, double session_rate = 0.0,
                             double max_thresh = 0.42, double c_slope_lo = -1.0) const {
        const int lim = std::min(cap, T);
        if (lim <= 1) return std::max(1, lim);
        const double s_lo = (c_slope_lo >= 0.0) ? c_slope_lo : c_slope_hi;
        double peak_rate = 1.0 / std::max(c0, 1e-6);
        double exp_tok = 1.0;
        double cost = std::max(c0, 1e-6);
        for (int t = 2; t <= lim; ++t) {
            exp_tok += (double) reach[t - 1];
            cost += (t <= 4) ? s_lo : c_slope_hi;
            peak_rate = std::max(peak_rate, exp_tok / std::max(cost, 1e-6));
        }
        const double lambda = std::max(peak_rate, session_rate);
        int keep = 1;
        while (keep < lim) {
            const double dc = (keep + 1 <= 4) ? s_lo : c_slope_hi;
            const double thresh = std::min(max_thresh, lambda * dc);
            if ((double) reach[keep] < thresh) break;
            ++keep;
        }
        return keep;
    }

    /// Expected accepted tokens (including guaranteed anchor verification) for prefix [0..n-1].
    double expected_tokens(int n) const {
        const int lim = std::clamp(n, 1, T);
        double e = 1.0;
        for (int u = 1; u < lim; ++u) e += (double) reach[u];
        return e;
    }
};

/// Exact host reference of best-first UBTree expansion (matching df2_select_tree on GPU).
/// `score_fn(int depth_idx, int32_t prev_tok, float out_scores[16])` fills the 16 unnormalized
/// logits for candidates `cand_tok[depth_idx * 16 + j]` (depth_idx in [0, rows - 1]).
template <typename ScoreFn>
inline TreePlan select_ubtree_host(int rows, int32_t anchor_tok, const int32_t* cand_tok, ScoreFn&& score_fn) {
    TreePlan plan{};
    rows = std::clamp(rows, 0, TreePlan::kMaxT - 1);
    plan.T = rows + 1;
    plan.tok[0] = anchor_tok;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.anc_mask[0] = 0u;
    plan.reach[0] = 1.0f;

    struct Cand {
        int parent;
        int depth;
        int32_t tok;
        int j;
        float reach;
    };
    Cand frontier[64];
    int f_n = 0;

    auto expand = [&](int u) {
        const int d = plan.depth[u];
        if (d >= rows) return;
        float sc[16];
        score_fn(d, plan.tok[u], sc);
        float smax = sc[0];
        for (int j = 1; j < 16; ++j) {
            if (sc[j] > smax) smax = sc[j];
        }
        float probs[16];
        float z = 0.0f;
        for (int j = 0; j < 16; ++j) {
            probs[j] = std::exp(sc[j] - smax);
            z += probs[j];
        }
        const float inv_z = z > 0.0f ? (1.0f / z) : 0.0f;
        for (int j = 0; j < 16; ++j) probs[j] *= inv_z;

        // Push top `rows` children (provably exact: a tree of size rows+1 can never pop > rows children of one node).
        bool used[16] = {};
        const int k_push = std::min(rows, 16);
        for (int k = 0; k < k_push && f_n < 64; ++k) {
            int bj = -1;
            float bv = -1.0f;
            for (int j = 0; j < 16; ++j) {
                if (used[j]) continue;
                if (bj < 0 || sc[j] > bv) {
                    bj = j;
                    bv = sc[j];
                }
            }
            if (bj < 0) break;
            used[bj] = true;
            frontier[f_n++] = Cand{u, d + 1, cand_tok[d * 16 + bj], bj, plan.reach[u] * probs[bj]};
        }
    };

    expand(0);
    for (int u = 1; u <= rows; ++u) {
        if (f_n <= 0) {
            plan.T = u;
            break;
        }
        int bi = 0;
        for (int i = 1; i < f_n; ++i) {
            const Cand& a = frontier[i];
            const Cand& b = frontier[bi];
            if (a.reach > b.reach ||
                (a.reach == b.reach && (a.depth < b.depth || (a.depth == b.depth && a.j < b.j)))) {
                bi = i;
            }
        }
        const Cand best = frontier[bi];
        frontier[bi] = frontier[--f_n];
        plan.tok[u] = best.tok;
        plan.parent[u] = best.parent;
        plan.depth[u] = best.depth;
        plan.anc_mask[u] = plan.anc_mask[best.parent] | (1u << best.parent);
        plan.reach[u] = best.reach;
        if (u < rows) expand(u);
    }
    return plan;
}

/// Walk the verified greedy target argmax tokens `ver_out[0..T-1]` down the tree starting from root 0.
/// Writes the accepted node indices `path_out[0..a]` (`path_out[0] == 0`, strictly increasing) and
/// emitted target tokens `emitted_out[0..a]` (`emitted_out[k] = ver_out[path_out[k]]`).
/// Returns `a` (number of accepted draft tokens; total emitted tokens is `a + 1`).
inline int walk_tree_greedy(const TreePlan& plan, int active_T, const int32_t* ver_out,
                            int32_t* path_out, int32_t* emitted_out) {
    const int T = std::clamp(active_T, 1, plan.T);
    int u = 0;
    int a = 0;
    path_out[0] = 0;
    emitted_out[0] = ver_out[0];
    while (true) {
        const int32_t target = ver_out[u];
        int match = -1;
        for (int v = u + 1; v < T; ++v) {
            if (plan.parent[v] == u && plan.tok[v] == target) {
                match = v;
                break;
            }
        }
        if (match < 0) break;
        ++a;
        path_out[a] = match;
        emitted_out[a] = ver_out[match];
        u = match;
    }
    return a;
}


/// Maximum provably bit-exact UBTree window size at decode position `pos0` before sparse QSA top-k
/// eviction begins (`pos0 + cap <= qsa_cap`, where `qsa_cap = idx_top_k + idx_block - 1`).
/// Within this regime QSA selection is the exact identity (all `0..pos0+depth` cells retained, zero
/// eviction), guaranteeing 0-ULP bitwise parity with T=1 decode on every root-to-node path.
/// Returns 0 when `pos0 + 2 > qsa_cap` so the caller seamlessly falls back to exact linear verify.
inline int ubtree_exact_qsa_cap(int64_t pos0, int64_t qsa_cap, int max_cap) {
    if (max_cap < 2) return 0;
    if (qsa_cap <= 0) return max_cap;
    if (pos0 + 2 > qsa_cap) return 0;
    const int64_t avail = qsa_cap - pos0;
    return (int) std::min<int64_t>((int64_t) max_cap, avail);
}


/// Precompute the exact heavy-child-last DFS schedule (max_stack <= 2 for all T <= 14) on host.
/// Writes T packed words into `ops_out[0..T-1]`:
///   bits 0..3:  node index u in [0, T-1]
///   bits 4..7:  (rslot + 1), where rslot in {-1, 0, 1} is stack slot to restore BEFORE u
///   bits 8..11: (sslot + 1), where sslot in {-1, 0, 1} is stack slot to save AFTER u
///   bit  16 on ops_out[0]: 1 iff the tree is strictly linear (parent[u] == u - 1 for all u >= 1).
/// Returns peak stack depth used (guaranteed <= 2 for all rooted trees with T <= 14).
inline int pack_tree_dfs_ops(const int32_t* parent, int T, int32_t* ops_out) {
    const int n = std::clamp(T, 1, TreePlan::kMaxT);
    uint8_t sz[TreePlan::kMaxT] = {};
    uint8_t cmask[TreePlan::kMaxT] = {};
    bool linear = (parent[0] == -1);
    for (int u = 0; u < n; ++u) sz[u] = 1u;
    for (int u = n - 1; u >= 1; --u) {
        const int p = std::clamp((int) parent[u], 0, u - 1);
        if (p != u - 1) linear = false;
        sz[p] = (uint8_t) (sz[p] + sz[u]);
        cmask[p] = (uint8_t) (cmask[p] | (1u << u));
    }
    int dfs_u[TreePlan::kMaxT];
    int dfs_r[TreePlan::kMaxT];
    int dfs_pop[TreePlan::kMaxT];
    int top = 0, sp = 0, max_sp = 0, n_out = 0;
    dfs_u[top] = 0; dfs_r[top] = -1; dfs_pop[top] = 0; ++top;
    while (top > 0) {
        --top;
        const int u = dfs_u[top];
        const int rslot = dfs_r[top];
        if (dfs_pop[top]) --sp;
        const unsigned m = (unsigned) cmask[u];
        int sslot = -1;
        if (m == 0u) {
        } else if ((m & (m - 1u)) == 0u) {
            int c = 0;
            while (((m >> c) & 1u) == 0u) ++c;
            dfs_u[top] = c; dfs_r[top] = -1; dfs_pop[top] = 0; ++top;
        } else {
            int heavy = -1, hsz = -1;
            for (int c = 1; c < n; ++c) {
                if (((m >> c) & 1u) && (int) sz[c] > hsz) { hsz = (int) sz[c]; heavy = c; }
            }
            sslot = sp++;
            if (sp > max_sp) max_sp = sp;
            dfs_u[top] = heavy; dfs_r[top] = sslot; dfs_pop[top] = 1; ++top;
            // Push light children in descending order so the smallest light child (first_light) is popped FIRST
            // right after parent `u` (needing rslot = -1), while subsequent children restore from `sslot`.
            int first_light = -1;
            for (int c = 1; c < n; ++c) {
                if (((m >> c) & 1u) && c != heavy) { first_light = c; break; }
            }
            for (int c = n - 1; c >= 1; --c) {
                if (((m >> c) & 1u) && c != heavy) {
                    dfs_u[top] = c;
                    dfs_r[top] = (c == first_light) ? -1 : sslot;
                    dfs_pop[top] = 0;
                    ++top;
                }
            }
        }
        ops_out[n_out++] = (u & 15) | (((rslot + 1) & 15) << 4) | (((sslot + 1) & 15) << 8);
    }
    for (int i = n_out; i < TreePlan::kMaxT; ++i) ops_out[i] = 0;
    if (linear && n_out > 0) ops_out[0] |= (1 << 16);
    return max_sp;
}

/// Additive T<=16 rooted token-tree plan for R9700 (STRATA_R9700_Q4=1), leaving TreePlan::kMaxT == 8 untouched.
struct TreePlan16 {
    static constexpr int kMaxT = 32;
    int T = 1;
    int32_t tok[kMaxT] = {};
    int32_t parent[kMaxT] = {};
    int32_t depth[kMaxT] = {};
    uint32_t anc_mask[kMaxT] = {};
    float reach[kMaxT] = {};
    float draft_p[kMaxT] = {};          ///< optional conditional draft prob for Leviathan multi-branch walk
    const float* d_draft_p = nullptr;   ///< optional device-resident draft prob buffer (nullable for greedy)

    bool is_linear_prefix(int n) const {
        const int lim = std::clamp(n, 1, T);
        if (parent[0] != -1) return false;
        for (int u = 1; u < lim; ++u) if (parent[u] != u - 1) return false;
        return true;
    }
};

inline int walk_tree16_greedy(const TreePlan16& plan, int active_T, const int32_t* ver_out,
                              int32_t* path_out, int32_t* emitted_out) {
    const int T = std::clamp(active_T, 1, plan.T);
    int u = 0, a = 0;
    path_out[0] = 0;
    emitted_out[0] = ver_out[0];
    while (true) {
        const int32_t target = ver_out[u];
        int match = -1;
        for (int v = u + 1; v < T; ++v) {
            if (plan.parent[v] == u && plan.tok[v] == target) { match = v; break; }
        }
        if (match < 0) break;
        ++a;
        path_out[a] = match;
        emitted_out[a] = ver_out[match];
        u = match;
    }
    return a;
}

/// Heavy-child-last DFS op packer for arbitrary rooted trees up to T=16 (provably bounds stack depth <= 3).
inline int pack_tree16_dfs_ops(const int32_t* parent, int T, int32_t* ops_out) {
    const int n = std::clamp(T, 1, TreePlan16::kMaxT);
    bool linear = (parent[0] == -1);
    for (int u = 1; u < n; ++u) if (parent[u] != u - 1) linear = false;
    uint32_t child_mask[TreePlan16::kMaxT] = {};
    uint8_t sz[TreePlan16::kMaxT] = {};
    for (int u = 0; u < n; ++u) sz[u] = 1;
    for (int u = n - 1; u >= 1; --u) {
        const int p = parent[u];
        if (p >= 0 && p < u) { child_mask[p] |= (1u << u); sz[p] += sz[u]; }
    }
    int dfs_u[TreePlan16::kMaxT], dfs_r[TreePlan16::kMaxT], dfs_pop[TreePlan16::kMaxT];
    int top = 0, sp = 0, max_sp = 0, n_out = 0;
    dfs_u[top] = 0; dfs_r[top] = -1; dfs_pop[top] = 0; ++top;
    while (top > 0) {
        --top;
        const int u = dfs_u[top], rslot = dfs_r[top], do_pop = dfs_pop[top];
        if (do_pop) --sp;
        int sslot = -1;
        const uint32_t m = child_mask[u];
        if (m == 0u) {
        } else if ((m & (m - 1u)) == 0u) {
            int c = 0; while (((m >> c) & 1u) == 0u) ++c;
            dfs_u[top] = c; dfs_r[top] = -1; dfs_pop[top] = 0; ++top;
        } else {
            int heavy = -1, hsz = -1;
            for (int c = 1; c < n; ++c)
                if (((m >> c) & 1u) && (int) sz[c] > hsz) { hsz = (int) sz[c]; heavy = c; }
            sslot = sp++;
            if (sp > max_sp) max_sp = sp;
            dfs_u[top] = heavy; dfs_r[top] = sslot; dfs_pop[top] = 1; ++top;
            int first_light = -1;
            for (int c = 1; c < n; ++c) if (((m >> c) & 1u) && c != heavy) { first_light = c; break; }
            for (int c = n - 1; c >= 1; --c) {
                if (((m >> c) & 1u) && c != heavy) {
                    dfs_u[top] = c; dfs_r[top] = (c == first_light) ? -1 : sslot; dfs_pop[top] = 0; ++top;
                }
            }
        }
        ops_out[n_out++] = (u & 31) | (((rslot + 1) & 15) << 5) | (((sslot + 1) & 15) << 9);
    }
    for (int i = n_out; i < TreePlan16::kMaxT; ++i) ops_out[i] = 0;
    if (n_out > 0) {
        ops_out[0] |= (1 << 17);   // 5-bit node id encoding for T<=32
        if (linear) ops_out[0] |= (1 << 16);
    }
    return max_sp;
}

/// Purely deterministic acceptance-regime gate for UBTree speculation.
/// Activates tree speculation only in the low-acceptance regime (e.g., hard prose/reasoning
/// where tree branching adds +0.15..+0.25 tok/rd, far exceeding the ~0.10 ms/rd tree cost),
/// while keeping high-acceptance code/boilerplate streams on the zero-overhead native linear
/// path (0 tree graph captures, 0 df2_select_tree launches).
/// Depends strictly on integer accepted-token counts and selector probabilities (zero wall-clock
/// dependence -> 100% deterministic across runs).
struct UbTreeRegimeGate {
    static constexpr int    kWarmupRounds = 6;
    static constexpr double kOnThresh     = 3.15;
    static constexpr double kOffThresh    = 3.55;
    static constexpr double kAlpha        = 0.125;

    int    n_obs  = 0;
    double sum    = 0.0;
    double ema    = 4.0;
    bool   active = false;
    bool   latched = false;
    double round0_elin = 0.0;

    /// Expected linear accepted tokens (including root token) from DFlash2 probabilities.
    static inline double expected_linear_al(const float* probs, int n_drafts) {
        double e = 1.0;
        double prod = 1.0;
        for (int i = 0; i < n_drafts; ++i) {
            const double p = (probs[i] > 0.0f) ? ((probs[i] < 1.0f) ? (double) probs[i] : 1.0) : 0.0;
            prod *= p;
            e += prod;
        }
        return e;
    }

    /// Observe one completed non-suffix DFlash2 round:
    ///   n_acc = committed tokens including root (>= 1)
    ///   e_lin = expected_linear_al(dprob, n_drafts) (>= 1.0; if < 1.0, uses n_acc alone)
    /// Returns the updated active state.
    inline bool observe(int n_acc, double e_lin = 0.0) {
        const double acc = (n_acc < 1) ? 1.0 : (double) n_acc;
        const double obs = (e_lin >= 1.0) ? (0.5 * acc + 0.5 * e_lin) : acc;
        ++n_obs;
        if (n_obs <= kWarmupRounds) {
            sum += obs;
            ema = sum / (double) n_obs;
            if (n_obs == kWarmupRounds && ema < kOnThresh) active = true;
        } else {
            ema = (1.0 - kAlpha) * ema + kAlpha * obs;
            if (!active && ema < kOnThresh) active = true;
            else if (active && ema > kOffThresh) active = false;
        }
        return active;
    }

    /// One-shot Round-0 latch (zero mid-run transitions, zero double graph captures):
    /// latches active = (e_lin < thresh) once from Round 0's DFlash2 linear probabilities.
    inline bool latch_round0(double e_lin, double thresh = 3.60) {
        if (!latched) {
            round0_elin = e_lin;
            active = (e_lin < thresh);
            latched = true;
        }
        return active;
    }
};

}  // namespace strata::spec
