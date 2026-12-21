// src/hy4/hy4_chats_max.hpp - how many requests Hy4-Flash answers at once (--chats, --parallel): the most there may be, and
// how many of those asked for a start has the room for.  Nothing of the engine is in here
#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>

namespace hy4 {

inline constexpr int kChatsMax = 8;

// why so many chats cannot start here ("": they can)
inline std::string chats_refused(int chats) {
    if (chats >= 1 && chats <= kChatsMax) return "";
    return std::to_string(chats) + " chats at once (--chats, --parallel): Hy4-Flash runs 1 to " + std::to_string(kChatsMax);
}

// what a start's plan says of a number of chats
struct ChatsPlan {
    bool ok = true;
    bool fewer = false;                // (not ok: fewer chats may be.  False: it is not a matter of how many)
    std::string why;
};
struct ChatsFit {
    int n = 1;
    std::string why;                   // (why not as many as asked for; "": all of them)
};
// The most chats up to `asked` that plan(n) takes, one at least.  plan is asked from `asked` down to 2
template <typename F> ChatsFit chats_fit(int asked, F&& plan) {
    ChatsFit r;
    for (int n = std::min(asked, kChatsMax); n > 1; --n) {
        const ChatsPlan p = plan(n);
        if (p.ok) {
            r.n = n;
            return r;
        }
        if (r.why.empty()) r.why = p.why;   // (the number asked for: that is the question)
        if (!p.fewer) break;
    }
    return r;
}
// the line before READY where fewer chats start than asked for ("": all of them do)
inline std::string chats_fit_note(int asked, const ChatsFit& f) {
    if (f.n >= asked) return "";
    const std::string n = std::to_string(f.n), s = "NOTE --parallel " + std::to_string(asked) + " falls back to " + n + " on this PC's GPUs: ";
    return s + (f.n > 1 ? n + " requests are answered at once, the others wait their turn" : std::string("one request is answered at a time")) + " - " + f.why;
}

// HY4_CHATS_BREAK (a fault put in on purpose: ChatFault) and HY4_CHATS_HASH are for tests: `asked` is --chats-test or
// --chats-fault on the command line, and without it what the environment says (value: null, not set) counts for nothing
inline int chats_test_env(bool asked, const char* value) { return asked && value ? std::atoi(value) : 0; }

// HY4_ROWS: on, 0: off (value: null, not set)
inline bool rows_asked(const char* value) { return !(value && *value && std::atoi(value) == 0); }

// a fault that sits only where the server goes with HY4_ROWS=0 (ChatFault: the row counts, the window, the move, the ring): with
// the Rows on it never comes, and a test that asks for it would pass without it.  13 and 14 (a read's positions, its restore
// points) the other way round: only with the Rows is a prompt read between the answers
inline bool chats_fault_never(int fault, bool rows) {
    return rows ? fault == 2 || fault == 5 || fault == 6 || fault == 11 : fault == 13 || fault == 14;
}

// what a start with --chats-fault says, on stderr and in the server's log, whether a fault is set or not
inline std::string chats_fault_line(int fault) {
    return "TEST START (--chats-fault): " + (fault ? "HY4_CHATS_BREAK=" + std::to_string(fault) + " puts a fault in on purpose, ANSWERS CAN BE WRONG"
                                                   : std::string("HY4_CHATS_BREAK can put faults in, none is set")) + ". Not for use";
}

}  // namespace hy4
