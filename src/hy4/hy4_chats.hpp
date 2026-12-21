// src/hy4/hy4_chats.hpp - several chats at once (--parallel N): what each one owns, and the run of their answers.  Their rows
// go through the model together (hy4_rows.hpp, HY4_ROWS).  With HY4_ROWS=0 each has a window of its own and they take turns on
// a layer split of two GPUs: while one GPU runs its layers for chat A, the other one runs its own for chat B.
// ("Chat" here is the docs' and the server's "conversation".)
// The engine's plain members (Layer::kv, hring, tokens ...) are the BOUND chat's: a GPU takes another chat by exchanging
// them (Impl::chat_bind), so attention, ffn, head_tail and dfly_draft are the same code for one chat and for several.
//
// Who may touch what while several chats run over two GPUs:
//   stage 0 (thread 0, t_pp_stage 0, GPU pp.g0): layers [0, pp.split), and the sequence's host values (ChatSeq)
//   stage 1 (thread 1, t_pp_stage 1, GPU pp.g1): layers [pp.split, end), the head, the accept, the next draft step, and
//                                                ChatHead.  It never reads `tokens` or `end`: a window's Engram rows
//                                                are all looked up before stage 0 lets it go
//   both: the CPU lane behind pp_lane_mu (pp_live true); the scores of HY4_HOT: thread 0 alone (chat_settle)
// A GPU's bound chat changes only when nothing is queued there that reads the old one's pointers on the HOST (launches take
// the pointers by value: work queued before the exchange is safe).
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

#include <cuda_runtime.h>
#include "hy4_chats_max.hpp"
#include "hy4_snap.hpp"

namespace hy4 {

// HY4_CHATS_BREAK=n (tests: with --chats-test or --chats-fault only): one fault put in on purpose.  A test that passes with it proves nothing.  (10: not used)
enum ChatFault {
    kFaultCache = 1,       // layer 5's cache is not exchanged: two chats write into the first one's
    kFaultRowCounts = 2,   // a window starts with the row counts of whoever was there last
    kFaultPicks = 3,       // stage 0 takes stage 1's place for HY4_HOT's picks away (Rows: a request counts its window's first rows)
    kFaultStart = 4,       // the first run fails before it begins
    kFaultWindow = 5,      // the fifth window fails
    kFaultMove = 6,        // experts move while a window is between the two GPUs
    kFaultSlot = 7,        // a move of experts leaves two slots the wrong way round
    kFaultPinned = 8,      // no pinned memory for the windows
    kFaultLoad = 9,        // the first load of a kept conversation stops half way
    kFaultRing = 11,       // the rows that dropped drafts wrote over are forgotten
    kFaultEngram = 12,     // every window has one set of Engram rows (Rows too), the next window's lookups write over them
    kFaultPos = 13,        // the drafter writes its positions into h_pos, a read's first chunk has its own there (two GPUs: rd_pos names it)
    kFaultSnap = 14,       // a restore point's rows are looked for by the ring of whatever conversation the first GPU has (two GPUs)
};

// ---- a chat's state (hy4_chats_state.inc) ----

// a trunk layer's caches (Layer::kv, ring, pooled, ivg, ivr: ivg's rows - the engine's `ring` before).  A chat after the
// first keeps rings of its own, smaller size
struct ChatRows {
    uint16_t* kv = nullptr;
    int ring = 0, ivr = 0;
    float *pooled = nullptr, *ivg = nullptr;
};
// stage 1's: the trunk's states and the drafter's picks of the last window (Dfly::snap ...).  The drafter's layers read
// their trunk layer's kv: exchanged with it
struct ChatHead {
    float* hring = nullptr;
    int hring_n = 0;                   // (its rows: head_tail and the draft step use this, not `ring`)
    int *snap = nullptr, *snap_nk = nullptr;
    int64_t snap_p0 = -1;
    int snap_T = 0;
};
// stage 0's: the sequence on the host.  Nothing on stage 1's thread may read these, `ring` neither: a window takes its
// positions, its Engram rows and its picks' place along (ChatWin), a prompt's read its restore points (hy4_snap_copy.inc:
// by the rings of the layers and the states), so exchanging them with stage 0's layers is enough
struct ChatSeq {
    int ring = 0;                      // (Impl::ring: how far a rewind may go)
    std::vector<int> tokens;
    int64_t end = 0, ring_lo = 0, mtp_done = 0, mtp_apos = -1;
    int mtp_atok = -1;
    std::vector<SnapPoint> snaps;      // (chat 0 alone has restore points)
    std::vector<SnapPic> snap_pic;
};
struct Chat {
    int64_t max_ctx = 0;               // (chat 0: the engine's; the others: --chat-ctx, never above it)
    std::vector<ChatRows> rows;        // [trunk layers], by index into L
    ChatHead head;
    ChatSeq seq;
};
struct Chats {
    std::vector<Chat> c;               // (empty: one chat, nothing here is used)
    int bound[2] = {0, 0};             // (the chat whose state a stage's members hold; its own entry in c is stale then)
};

// ---- a window in flight (hy4_chats_run.inc) ----

// HY4_HOT's picks of a window, until its kept rows are known (Hot::pend ...).  Both stages write it, each its own layers
struct WindowPicks {
    std::vector<int> pend;             // [n_layer][W][n_used]
    std::vector<char> on;              // [n_layer]
    int64_t pos = 0;
    int T = 0;
};

// a chat's window between the stages
struct ChatWin {
    int chat = 0, T = 0;
    int64_t p0 = 0;
    std::vector<int> ids;              // the token and its drafts
    int* pos = nullptr;                // pinned [3][Tc]: the positions, as Impl::h_pos
    float* hx = nullptr;               // pinned [W][hc][E]: stage 0's state on its way to the other GPU
    float* logits = nullptr;           // pinned [W][n_vocab]
    cudaEvent_t ev_read = nullptr;     // (stage 0's GPU has read the host's rows: h_x and its Engram rows)
    cudaEvent_t ev_out = nullptr;      // (hx is there)
    WindowPicks pend;
};

// (the bits of rows of logits into a hash: FNV)
inline constexpr uint64_t kRowsHash = 1469598103934665603ull;
inline uint64_t rows_hash(const float* rows, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits;
        std::memcpy(&bits, rows + i, 4);
        h = (h ^ bits) * 1099511628211ull;
    }
    return h;
}

// what a run is asked for, and what it gives: one chat's answer, its prompt read before.  It begins with the draft step after
// `tok` and parks (pause, park_after) behind an accept, where Model::chat_bind, draft and forward or another run can go on
struct ChatJob {
    int chat = 0;
    int tok = -1;                      // the answer's first token (the prompt's last row's top), or the one to go on with
    int64_t pos = -1;                  // tok's position (-1: the chat's end.  Model::forward's last window may reach past it:
                                       // drafts that were not kept).  Back: the next token's
    int n_draft = 0;
    float floor = 0.8f;
    // The caller's accept, on the second stage's thread: a window's rows of logits (rows [0, T), row i behind ids[i], ids[0]
    // the chat's `tok`).  kept: how many of the window's tokens stay, 1 .. T; next: the token behind them.  False: the answer
    // is at its end (kept is set then too).  It may write into the rows (penalties)
    std::function<bool(float* rows, const int* ids, int T, int& kept, int& next)> accept;
    std::function<int()> drafts;       // how many drafts the next window may have, n_draft at most (same thread)
    long long park_after = 0;          // (parks after so many rounds of this run; 0: no limit)
    int tag = -1;                      // (the caller's: which request it is - an ended one's entry may be reused by another)
    // out
    uint64_t hash = kRowsHash;         // (rows_hash of the kept rows' logits: a position once, however the windows are cut)
    long long rounds = 0, offered = 0, kept = 0;
    bool ended = false;
    bool parked = false;               // (not at its end: tok is the token to go on with, its position the chat's end)
};
// how: the two stages overlapped on two threads; one step after another on this thread in the order the chats came; or
// on this thread in a random order (seed) with everything that belongs to no chat filled with garbage at every border
enum class ChatRun { kOverlap, kSerial, kShuffle };
// (--parallel N with HY4_ROWS) a request that comes while the answers run: its prompt read between their windows, then
// its answer joins them, the others write on meanwhile.  ask and join run on the runner's first-stage thread between two
// steps (never beside each other, nor beside a prompt's chunk of the first stage), the accepts beside them
struct ChatRead {
    int chat = -1;                     // the conversation it reads into: none of the run's (refused otherwise)
    std::vector<int> ids;              // the tokens read, from pos on: the prompt but its last token (HY4_LAST_ALONE)
    int64_t pos = 0;
    const std::atomic<bool>* stop = nullptr;   // (its request's STOP: no chunk read after the one that sees it)
};
struct ChatJoin {
    const std::atomic<bool>* line = nullptr;   // (set by any thread: a line waits, ask runs at the next step)
    // the lines taken, `line` cleared first, the answers that ended told.  True with a read to weave in - only where
    // can_read (no read under way: one at a time).  r.chat may be the conversation of an answer that ended in this run (a
    // follow-up turn): the read waits until its last window is through, then goes on from its end
    std::function<bool(ChatRead& r, bool can_read)> ask;
    // its end: `read` of r.ids read into r.chat (all: done; fewer: a STOP or a failure cut it, the chat ends at r.pos +
    // read; -1: refused before anything moved).  run: the answers still run - true with the job that joins them: tok the
    // prompt's last token at r.pos + read, drafts() 0 on its first window (that window's row draws the first token).
    // run false (the run failed or ended first): no job is taken
    std::function<bool(const ChatRead& r, int read, bool run, ChatJob& j)> join;
    // after each of its chunks but the last one (join tells that one): so many of r.ids are read.  On the thread of the
    // accepts, always before its join
    std::function<void(int read)> told;
};

}  // namespace hy4
