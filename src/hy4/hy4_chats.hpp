// src/hy4/hy4_chats.hpp - two chats at once on a layer split of two GPUs (--parallel 2): while one GPU runs its layers for
// chat A, the other one runs its own for chat B.  ("Chat" here is the docs' and the server's "conversation".)
// The engine's plain members (Layer::kv, hring, tokens ...) are the BOUND chat's: a GPU takes another chat by exchanging
// them (Impl::chat_bind), so attention, ffn, head_tail and dfly_draft are the same code for one chat and for two.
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
// stage 0's: the sequence on the host.  Nothing on stage 1's thread reads these: a window takes its positions, its
// Engram rows and its picks' place along (ChatWin), so exchanging them with stage 0's layers is enough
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

}  // namespace hy4
