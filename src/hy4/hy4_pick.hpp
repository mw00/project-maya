// src/hy4/hy4_pick.hpp - maya-hy4 --parallel: which free conversation a request takes.
#pragma once

#include <algorithm>
#include <cstddef>
#include <tuple>
#include <vector>

namespace hy4 {

/// One conversation as the choice sees it.  free: nobody writes in it, the request fits its context and no request ahead
/// in the line waits for it.  from: the request's tokens it holds already, size: the tokens in it, used: when it last ran
struct ChatView {
    bool free = false;
    std::size_t from = 0, size = 0;
    unsigned long long used = 0;
    bool kept = false;       // (MAYA_HY4_SLOT_KEEP: what it loses is set aside first ...
    std::size_t back = 0;    //  ... and so many of the request's tokens are there once a kept one is taken back into it)
    bool whole = true;       // (the answer it asks for fits too)
    bool large = false;      // (it holds more tokens than a later conversation can)
};

/// A shared start this long always counts, whatever is dropped for it (mm3::kSlotKeepReuse)
constexpr std::size_t kKeepReuse = 512;

/// The conversation to take, -1: none.  The rule of mm3::pick_slot: the one that holds most of the request, then one that
/// loses nothing (an empty one), then the least recently used, then the first - it has the engine's whole context and the
/// restore points.  A shared start of under kKeepReuse tokens counts only where the conversation is continued whole
/// (mm3::pick_slot: also from half of what is dropped on.  Here a chat template's few tokens took a short chat that way).
/// What a kept one brings back counts as what is there; as much of both: the chat goes on where it is.
/// Before all of that: a large chat is given up (the request would drop more tokens of it than it reuses, or a kept one would
/// replace it) only when no other free place has the room for the request, for the places are not of one size here: it fits
/// into the first one only.
/// Where the answer would be cut short there, another one that has the room for all of it is taken, if that one is empty
/// or kept first, and if no more than kMoreRead tokens are read again for it
constexpr std::size_t kMoreRead = 8192;
inline int pick_chat(const std::vector<ChatView>& v) {
    int best = -1;
    std::tuple<bool, std::size_t, bool, bool> b_worth;
    for (int c = 0; c < (int) v.size(); ++c) {
        const ChatView& x = v[(std::size_t) c];
        if (!x.free) continue;
        const bool swap = x.back > x.from;   // (a kept one comes into it: all it holds makes room)
        const std::size_t there = swap ? x.back : x.from, drop = swap ? x.size : x.size - std::min(x.from, x.size);
        const bool goes_on = !swap && drop == 0;
        const std::size_t use = goes_on || there >= kKeepReuse ? there : 0;
        const bool given_up_last = x.large && (swap || drop > use);
        const std::tuple<bool, std::size_t, bool, bool> worth(!given_up_last, use, !swap || use == 0, drop == 0);
        if (best < 0 || worth > b_worth || (worth == b_worth && x.used < v[(std::size_t) best].used)) {
            best = c;
            b_worth = worth;
        }
    }
    if (best < 0 || v[(std::size_t) best].whole) return best;
    const auto there = [&](const ChatView& x) { return x.back > x.from ? x.back : x.from; };
    for (int c = 0; c < (int) v.size(); ++c) {
        const ChatView& x = v[(std::size_t) c];
        if (x.free && x.whole && (x.kept || x.size == 0) && there(x) + kMoreRead >= there(v[(std::size_t) best])) return c;
    }
    return best;
}

}  // namespace hy4
