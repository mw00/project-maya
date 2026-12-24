// Project Maya - qwen4moe
//
// The conversation state of the protocol loop (docs/qwen4moe/PROTOCOL.md section 7): what one backend sequence holds,
// the restore points taken over it, the conversations set aside, and the file they are kept in across starts.
//
//   LIVE. One backend sequence holds the last request's prompt and what it wrote (the last written token not read),
//   with its token history. A new prompt goes on from the longest of: the live sequence when it is a prefix of the
//   prompt and shorter than it; a restore point whose inputs are a prefix of it, shorter than it. Anything else reads
//   from 0.
//   RESTORE POINTS (checkpoints). Planned before a prompt is read (prepare), in this order of priority: len - 1; the
//   root (`shared=`, else where the prompt's second turn token is: the end of the system prompt); where its last turn
//   token is (a next turn that drops the reasoning leaves the prompt there); the server's `marks=` and `tail=`; every
//   `every` inputs (the latest first). Then one every `written_every` written tokens. At most points_max of them,
//   holding at most points_bytes together: room is made BEFORE a point is taken (backend::rp_bytes_at), so the budget
//   is never exceeded, not even during a read; the least recently used are given up first, a root point last.
//   KEPT CONVERSATIONS (backend::state_io). When a prompt continues a conversation set aside further than the live
//   one, the live one is set aside (as bytes: seq_write + rp_write of its points) and the other taken back (seq_read +
//   rp_read). A live conversation that a prompt would cut by keep_min tokens or more is set aside too (a copy). At
//   most keep_max are set aside, holding at most keep_bytes, the least recently used given up first. PAUSE keep pins
//   the live conversation: set aside, it is given up last, until a prompt takes it back.
//   THE FILE. save() writes the live and the kept conversations (the most recently used first, within file_bytes) to
//   `file` under a temporary name, then renames it; load() reads them back as kept ones. Its layout (STATE.md section
//   4): a header with the identity `key` (engine version, model file, K/V type, MTP), then one record per
//   conversation with its own CRC-32. A file or record that fails a check is skipped (said in the log), never trusted.
//
// One thread drives it (the engine's worker), as the backend.

#pragma once

#include "nc_backend.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace nc {

struct convo_options {
    int      points_max    = 8;           // restore points of the live conversation (0: none)
    uint64_t points_bytes  = UINT64_MAX;  // what they may hold together (0: none)
    int64_t  every         = 4096;        // a point every n prompt inputs (0: none)
    int64_t  written_every = 0;           // a point every n written tokens (0: none)
    int32_t  turn_id       = -1;          // the turn token (<|im_start|>); -1: none
    int      keep_max      = 0;           // conversations set aside besides the live one (0: none, PAUSE keep's one)
    uint64_t keep_bytes    = UINT64_MAX;  // what they may hold together in RAM
    int64_t  keep_min      = 1024;        // the shortest conversation set aside (inputs)
    int      keep_points   = 0;           // restore points one set aside takes along (0: all of them)
    std::string file;                     // the kept conversations' file ("" : none)
    std::string key;                      // the identity a file must carry
    uint64_t file_bytes    = UINT64_MAX;  // the most the file may hold
};

// The server's restore positions for one prompt (7.4); -1: none.
struct convo_marks {
    std::vector<int32_t> marks;
    int64_t              tail   = -1;  // the server's tail position (a position of the prompt, 7.4)
    int64_t              shared = -1;  // the end of what conversations share (the root)
};

// One picture placed inside a prompt, used to compute the safe KV prefix reuse cap across turns.
struct picture_mark {
    int64_t  start    = 0;  // index of the picture's first input in prompt ids
    uint64_t digest   = 0;  // pixel content digest
    int64_t  span_len = 0;  // number of prompt inputs covered by this picture
};

inline bool operator==(const picture_mark & a, const picture_mark & b) {
    return a.start == b.start && a.digest == b.digest && a.span_len == b.span_len;
}

// Returns the longest prefix length before the first differing picture between `prev` and `cur`
// (INT64_MAX when both picture lists are identical).
inline int64_t picture_reuse_cap(const std::vector<picture_mark> & prev,
                                 const std::vector<picture_mark> & cur) {
    const size_t common = prev.size() < cur.size() ? prev.size() : cur.size();
    for (size_t i = 0; i < common; ++i) {
        if (!(prev[i] == cur[i])) {
            return prev[i].start < cur[i].start ? prev[i].start : cur[i].start;
        }
    }
    if (prev.size() != cur.size()) {
        return prev.size() > common ? prev[common].start : cur[common].start;
    }
    return INT64_MAX;
}

// Shared by the conversations of one engine (--parallel): the ones set aside are one list any of them takes from, under
// one keep_max / keep_bytes, and a prompt that shares more with another conversation (busy or not) than with what it
// could go on from starts as a copy of that prefix (backend::seq_fork), so a new conversation with the same system
// prompt neither reads it again nor cuts the one it shares it with.
class convo_pool {
  public:
    convo_pool();
    ~convo_pool();
    struct state;

  private:
    friend class convo;
    std::shared_ptr<state> s_;
};

class convo {
  public:
    using log_fn = std::function<void(const std::string &)>;

    convo(backend & be, const convo_options & o, log_fn log, convo_pool * pool = nullptr);
    ~convo();

    convo(const convo &)             = delete;
    convo & operator=(const convo &) = delete;

    // The live sequence (made on first use).
    int32_t seq();
    // The inputs the live sequence holds.
    const std::vector<int32_t> & live() const;
    // How many of ids' first inputs the live sequence can go on from (as it is, or from a restore point).
    int64_t reach(const std::vector<int32_t> & ids) const;

    // Before ids are read: brings the live sequence to the longest usable prefix of ids shorter than them (taking a
    // kept conversation back, setting the live one aside), takes the len - 1 point when the live state ends right
    // there, and plans the points to take while ids[reused..] is read (snap_at, room made for them). Returns reused.
    // cold: reuse is off for this request (a cold measurement): nothing is restored and 0 is returned, while the
    // live conversation is still set aside (when keep is on, or pinned) and the prompt's points are planned as usual.
    int64_t prepare(const std::vector<int32_t> & ids, const convo_marks & m, std::vector<int64_t> & snap_at,
                    bool cold = false, const std::vector<picture_mark> & pics = {});
    // After the append of ids[from..]: n_done of them were read; the points it took.
    void read(const std::vector<int32_t> & ids, int64_t from, int64_t n_done, const std::vector<restore_point> & rps);
    // One written token was appended (the decode loop); takes the written_every point.
    void written(int32_t tok);
    // PAUSE keep: the live conversation is pinned until a prompt continues it or takes it back.
    void keep();
    // The steering setting (nc_backend.h: the control vector, the refusal direction) this conversation is read with;
    // 0 = none. A prompt with another setting starts over: the live sequence and its points are dropped and the
    // conversations set aside are given up, since their state is only valid with the setting they were read with. A
    // steered conversation is never set aside, kept for a next turn or written to the file.
    void set_steer(uint32_t key);
    // After a failure: nothing of the live conversation is trusted (the kept ones stay).
    void drop();

    // The file (no-ops without one or without backend::state_io). Never throw: a failure is a log line.
    void load();
    void save();

    // How far a prompt of ids could go on from this conversation's state: the longest usable prefix of ids the live
    // conversation or a conversation set aside reaches (0: none). For the choice of a conversation (--parallel).
    int64_t reach_of(const std::vector<int32_t> & ids) const;
    // For the tests and the log.
    size_t                kept() const;
    uint64_t              kept_bytes() const;
    std::vector<int64_t>  point_positions() const;  // the live conversation's, ascending
    uint64_t              point_bytes() const;

    struct impl;

  private:
    std::unique_ptr<impl> p_;
};

// CRC-32 (IEEE 802.3, reflected, as zlib's crc32), for the file's records.
uint32_t crc32_of(const uint8_t * data, size_t n, uint32_t crc = 0);

}  // namespace nc
