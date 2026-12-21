// src/ds4/ds4_admit.hpp - maya-ds4's admission serialisation (MAYA_DS4_SERIAL_MIN): should a request wait for one that
// is still reading its prompt?  Only a reading request holds anyone - an answering one has its state already (and its
// answer has nothing to do with the waiting prompt).  The wait pays only when the state the reading request leaves will
// offer the waiting one clearly more than a conversation free now: its whole prompt when the waiter continues it, else
// its latest restore point at or before where their tokens first differ - the rule prompt_begin's restore follows.
// Pictures cut the shared run at the first span of either prompt that is not the same picture at the same place (a
// span is read whole; another picture there shares nothing from that place), and an ablation setting that differs
// shares nothing at all.  Pure logic, no GPU (tests/ds4_admit_test.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace maya::ds4 {

// A picture as admission compares it: where its span starts, and the hash of its pixels
struct PicKey {
    int64_t start = 0;
    uint64_t hash = 0;
};

// A conversation as admission sees it: the prompt it holds or reads, and the restore points its state will hold at
// that prompt's end - the marks its read stops at, the end (checkpoint 0) and the position before it (checkpoint 1).
struct SerialAct {
    const std::vector<int>* ids = nullptr;   // its prompt
    bool reading = false;                    // its prompt is being read (a prompt read to its end is answering)
    bool ablated = false;                    // its state was read with the ablation projection on
    std::vector<PicKey> pics;                // its pictures, in prompt order
    std::vector<int64_t> points;             // restore points at or before its prompt's end
};

// The request asking for admission.
struct SerialAsk {
    const std::vector<int>* ids = nullptr;
    bool ablated = false;
    std::vector<PicKey> pics;                // its pictures, in prompt order
    bool cold = false;                       // reads from token 0 by ask: never waits
    bool stopped = false;                    // its STOP already came: never waits
    bool free_ok = true;                     // a conversation is free for it now (false: it waits for one anyway)
    int64_t free_reuse = 0;                  // most a free conversation, a slot or a kept shared start offers it
};

// What `ask` reuses from the state `a` leaves at its prompt's end: the whole of `a`'s prompt when `ask` continues it,
// else the latest restore point at or before where their tokens first differ (short of `ask`'s last token, which a
// prompt always reads).  Zero when the ablation setting differs or the prompts share no prefix.
inline int64_t serial_reuse(const SerialAct& a, const SerialAsk& b) {
    if (a.ids == nullptr || b.ids == nullptr || a.ids->empty() || b.ids->empty()) return 0;
    if (a.ablated != b.ablated) return 0;
    const size_t lim = std::min(a.ids->size(), b.ids->size());
    size_t c = 0;
    while (c < lim && (*a.ids)[c] == (*b.ids)[c]) ++c;
    const auto same = [](const std::vector<PicKey>& v, const PicKey& q) {
        return std::any_of(v.begin(), v.end(), [&](const PicKey& x) { return x.start == q.start && x.hash == q.hash; });
    };
    for (const PicKey& q : b.pics)
        if ((size_t) q.start < c && !same(a.pics, q)) c = (size_t) q.start;
    for (const PicKey& q : a.pics)
        if ((size_t) q.start < c && !same(b.pics, q)) c = (size_t) q.start;
    int64_t best = 0;
    for (int64_t p : a.points)
        if (p > best && p <= (int64_t) c && p < (int64_t) b.ids->size()) best = p;
    return best;
}

// Which reading conversation `ask` waits for (its index in `acts`; -1: none) and what it would reuse from it.  It
// waits while that state offers at least serial_min tokens and half the request - and, when a conversation is free
// (or a slot or a kept start offers its own reuse), clearly more than that: `free_reuse` plus `margin` (4096).
struct SerialHold {
    int act = -1;
    int64_t reuse = 0;
};
inline SerialHold serial_hold(const std::vector<SerialAct>& acts, const SerialAsk& ask, int serial_min,
                              int64_t margin = 4096) {
    SerialHold h;
    if (serial_min <= 0 || ask.cold || ask.stopped || ask.ids == nullptr || ask.ids->empty()) return h;
    for (size_t i = 0; i < acts.size(); ++i) {
        const SerialAct& a = acts[i];
        if (!a.reading) continue;   // (an answering request holds no one: its prompt is through, its answer is its own)
        const int64_t r = serial_reuse(a, ask);
        if (r < serial_min || r < (int64_t) ask.ids->size() / 2 || r <= h.reuse) continue;
        if (ask.free_ok && r <= ask.free_reuse + margin) continue;
        h.act = (int) i;
        h.reuse = r;
    }
    return h;
}

}  // namespace maya::ds4
