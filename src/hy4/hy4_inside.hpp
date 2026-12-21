// maya-hy4's HY4_HOT_INSIDE, the part with no GPU in it: at which tokens of an answer the experts in VRAM may change.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

namespace hy4 {

/// The swap points of an answer, as counts of its own tokens (thinking included): never rounds or time, so a repeat of
/// a request from the same state swaps at the same tokens.  No window of drafts crosses a point (InsideCursor::drafts), so
/// drafting on or off does too.  "600,1200,2048,+2048": at these, then every 2048 more.  "+128": every 128.
struct InsidePoints {
    std::vector<long long> at;   // (rising)
    long long step = 0;          // (after the last of `at`, every so many; 0: no more)
    bool on() const { return !at.empty() || step > 0; }
    /// Unset, empty or "0": none.  false: not a list as above (then none)
    static bool parse(const char* s, InsidePoints& out) {
        out = InsidePoints();
        if (!s || !*s || std::string(s) == "0") return true;
        InsidePoints p;
        for (const char* c = s;;) {
            const bool plus = *c == '+';
            if (plus) ++c;
            if (*c < '0' || *c > '9') return false;
            char* e = nullptr;
            const long long v = std::strtoll(c, &e, 10);
            if (v < 1 || v > (1ll << 40) || (!plus && !p.at.empty() && v <= p.at.back())) return false;
            if (plus) p.step = v;
            else p.at.push_back(v);
            if (*e == 0) break;
            if (*e != ',' || plus) return false;   // (the step comes last)
            c = e + 1;
        }
        out = std::move(p);
        return true;
    }
    /// HY4_HOT_INSIDE_SWAPS: the most swaps at a point.  Unset, empty or "all": no limit; -1: not a count
    static int most(const char* s) {
        if (!s || !*s || std::string(s) == "all") return 1 << 30;
        char* e = nullptr;
        const long long v = std::strtoll(s, &e, 10);
        return *s < '0' || *s > '9' || *e ? -1 : (int) std::min(v, 1ll << 30);
    }
    /// The first point after n tokens; -1: none
    long long after(long long n) const {
        for (long long v : at)
            if (v > n) return v;
        if (step <= 0) return -1;
        const long long base = at.empty() ? 0 : at.back();
        return base + ((std::max(n, base) - base) / step + 1) * step;
    }
};

/// --parallel N (HY4_CHATS_MOVE, HY4_HOT_INSIDE and HY4_HOT_INSIDE_SWAPS as set, null or empty: not set): whether the experts move
/// while several answers are written.  They do unless HY4_CHATS_MOVE is 0.  With no word about the points they are the ones it was
/// measured with, every 128 tokens and at most 200 swaps at each, for an answer that is alone too.  Points that are set stay as
/// they are, "0" among them: then nothing moves inside an answer
inline bool two_move(const char* move, const char* at, const char* most, InsidePoints& p, int& n_most) {
    if (move && *move && std::atoi(move) == 0) return false;
    if (!at || !*at) {
        InsidePoints::parse("+128", p);
        if (!most || !*most) n_most = 200;
    }
    return p.on() && n_most > 0;
}

/// One answer's way through its points
struct InsideCursor {
    const InsidePoints* p = nullptr;   // (null: none)
    long long next = -1;
    explicit InsideCursor(const InsidePoints* pts) : p(pts), next(pts ? pts->after(0) : -1) {}
    /// `produced` tokens are out, the last of them not read yet: true once at each point
    bool due(long long produced) {
        if (next < 0 || produced < next) return false;
        next = p->after(produced);
        return true;
    }
    /// The most drafts the next window may have (`room` without points): were all kept, the token after them would be
    /// the point's
    long long drafts(long long produced, long long room) const {
        return next < 0 ? room : std::min(room, std::max(0ll, next - produced - 1));
    }
};

/// A round of swaps as batches of copies (HY4_SWAP_PIPE), item i for GPU gpu[i], direct[i]: its file pages are registered.
/// pipe: every GPU's direct ones first, a batch each, then the ones through the bounce, at most `slots` a batch, the GPUs in
/// turn - so each link has work while the next batch is gathered.  Else a GPU after the other, all through the bounce
struct SwapBatch {
    int gpu = 0;
    bool direct = false;
    std::vector<int> items;
};
inline std::vector<SwapBatch> swap_batches(const std::vector<int>& gpu, const std::vector<char>& direct, int n_gpu, int slots,
                                           bool pipe) {
    std::vector<SwapBatch> out;
    std::vector<std::vector<SwapBatch>> through((size_t) std::max(0, n_gpu));
    size_t most = 0;
    for (int d = 0; d < n_gpu; ++d) {
        SwapBatch now{d, true, {}};
        std::vector<SwapBatch>& mine = through[(size_t) d];
        for (size_t i = 0; i < gpu.size(); ++i) {
            if (gpu[i] != d) continue;
            if (pipe && direct[i]) {
                now.items.push_back((int) i);
                continue;
            }
            if (mine.empty() || (int) mine.back().items.size() >= std::max(1, slots)) mine.push_back({d, false, {}});
            mine.back().items.push_back((int) i);
        }
        if (!now.items.empty()) out.push_back(std::move(now));
        most = std::max(most, mine.size());
    }
    if (!pipe) {
        for (auto& m : through) out.insert(out.end(), m.begin(), m.end());
        return out;
    }
    for (size_t k = 0; k < most; ++k)
        for (auto& m : through)
            if (k < m.size()) out.push_back(std::move(m[k]));
    return out;
}

}  // namespace hy4
