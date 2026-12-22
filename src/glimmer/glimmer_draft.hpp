#pragma once
// src/glimmer/glimmer_draft.hpp - host side of a verify block: copies of earlier text, and draft trees.
//
// A verify block has up to 16 rows. Row 0 is the last committed token; every other row names its parent row and one more
// token. The target's token at a row (its argmax, or its sample) selects the child to go on with, so whatever the block's
// shape, the output is distributed as plain decoding's.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::glimmer {

struct DraftBlock {
    static constexpr int kMax = 16;
    int n = 0;
    int32_t ids[kMax] = {};
    int parent[kMax] = {};       // < the row itself
    int32_t depth[kMax] = {};    // tokens after row 0
    uint32_t mask[kMax] = {};    // the row and its ancestors, one bit a row

    void add(int32_t id, int par) {
        ids[n] = id;
        parent[n] = par;
        depth[n] = n ? depth[par] + 1 : 0;
        mask[n] = (n ? mask[par] : 0u) | (1u << n);
        ++n;
    }
    void chain(const std::vector<int32_t>& t, int rows) {
        n = 0;
        for (int i = 0; i < rows; ++i) add(t[static_cast<size_t>(i)], i - 1);
    }
    // The row that continues `row` with token `id`, or -1.
    int child(int row, int32_t id) const {
        for (int c = row + 1; c < n; ++c)
            if (parent[c] == row && ids[c] == id) return c;
        return -1;
    }
};

// The `rows` most probable nodes of the drafter's distribution. cand_ids: 15 positions x 16 candidates; scores[r][p][s]:
// position r's candidate s after candidate p of position r - 1 (p = 0 at r = 0). A path's weight is the product of its
// steps' softmax over the 16 candidates at temperature tau, times keep for each step.
inline void build_tree(DraftBlock& b, int32_t anchor, const int32_t* cand_ids, const float* scores, int rows, float tau, float keep) {
    struct Node { float lp; int par, pos, cand; };
    std::vector<Node> open;
    open.reserve(256);
    const float lkeep = std::log(keep);
    auto expand = [&](int row, int pos, int pred, float lp) {
        if (pos >= 15) return;
        const float* s = scores + (static_cast<size_t>(pos) * 16 + pred) * 16;
        const float mx = *std::max_element(s, s + 16);
        float z = 0.0f;
        for (int i = 0; i < 16; ++i) z += std::exp((s[i] - mx) / tau);
        const float lz = std::log(z);
        for (int i = 0; i < 16; ++i) open.push_back({lp + (s[i] - mx) / tau - lz + lkeep, row, pos, i});
    };
    b.n = 0;
    b.add(anchor, -1);
    expand(0, 0, 0, 0.0f);
    while (b.n < rows && !open.empty()) {
        size_t best = 0;
        for (size_t i = 1; i < open.size(); ++i) if (open[i].lp > open[best].lp) best = i;
        const Node nd = open[best];
        open[best] = open.back();
        open.pop_back();
        b.add(cand_ids[nd.pos * 16 + nd.cand], nd.par);
        expand(b.n - 1, nd.pos + 1, nd.cand, nd.lp);
    }
}

// Finds the longest earlier occurrence of the text's last tokens and proposes what followed it. The index is a hash chain
// over kGram tokens, extended as the text grows and cut back where a new request departs from the last one.
class CopyDrafter {
public:
    static constexpr int kGram = 3, kMaxMatch = 64, kMaxTries = 32, kBits = 17;

    void reset(const std::vector<int32_t>& text) {
        size_t same = 0;
        while (same < h_.size() && same < text.size() && h_[same] == text[same]) ++same;
        if (head_.empty()) head_.assign(size_t{1} << kBits, -1);
        for (size_t i = h_.size(); i > same; --i) {   // newest first: each chain head goes back to its previous entry
            if (i >= kGram) head_[key(i - 1)] = prev_[i - 1];
        }
        h_.resize(same);
        prev_.resize(same);
        for (size_t i = same; i < text.size(); ++i) push(text[i]);
    }
    void push(int32_t t) {
        h_.push_back(t);
        prev_.push_back(-1);
        const size_t i = h_.size() - 1;
        if (i + 1 >= kGram) {
            int32_t& hd = head_[key(i)];
            prev_[i] = hd;
            hd = static_cast<int32_t>(i);
        }
    }
    // out: the last token and the rows - 1 that followed the match. Returns the match's length (0: none of min_match).
    int propose(int rows, int min_match, std::vector<int32_t>& out) const {
        const int n = static_cast<int>(h_.size());
        if (n <= kGram) return 0;
        int best = 0, at = -1, tries = 0;
        for (int p = prev_[static_cast<size_t>(n - 1)]; p >= 0 && tries < kMaxTries && best < kMaxMatch; p = prev_[static_cast<size_t>(p)], ++tries) {
            int m = 0;
            while (m < kMaxMatch && m <= p && h_[static_cast<size_t>(p - m)] == h_[static_cast<size_t>(n - 1 - m)]) ++m;
            if (m > best) { best = m; at = p; }
        }
        if (best < min_match) return 0;
        out.resize(static_cast<size_t>(rows));
        out[0] = h_.back();
        for (int i = 1; i < rows; ++i) {   // past the end of the text the copy goes on with its own tokens
            const int s = at + i;
            out[static_cast<size_t>(i)] = s < n ? h_[static_cast<size_t>(s)] : out[static_cast<size_t>(s - n + 1)];
        }
        for (const int32_t t : out) if (t < 0) return 0;   // rows of a picture are no tokens
        return best;
    }

private:
    size_t key(size_t i) const {
        uint64_t x = 0;
        for (int k = 0; k < kGram; ++k) x = (x + static_cast<uint32_t>(h_[i - static_cast<size_t>(k)]) + 1u) * 0x9e3779b97f4a7c15ULL;
        return static_cast<size_t>(x >> (64 - kBits));
    }
    std::vector<int32_t> h_, prev_, head_;
};

}  // namespace strata::glimmer
