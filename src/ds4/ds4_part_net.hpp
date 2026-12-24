// src/ds4/ds4_part_net.hpp - the pool's link: one TCP connection between the front (the PC that runs the first layers
// and talks to the server) and a part server (the PC that runs the last layers, the head, the sampling and the DSpark
// drafter).  Frames: op (u32), flags (u32), length (u64), the payload; both ends little-endian.  TCP_NODELAY, large
// buffers, a timeout on every wait (a dead link is an error, never a hang).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace maya::ds4::part {

enum Op : uint32_t {
    kHello = 1,
    kWin = 2,       // a window through the part's layers (prompt windows, a decode step)
    kVerify = 3,    // a verify window: the part judges the drafts, keeps / undoes its rows, drafts the next round
    kSample = 4,
    kDraft = 5,
    kChunks = 6,    // a run of chunks: its plan and tokens; kChunk frames follow, one a chunk
    kChunk = 7,
    kReset = 8,
    kCheckpoint = 9,
    kRestore = 10,
    kPin = 11,
    kMark = 12,
    kBegin = 13,
    kPenalties = 14,
    kBias = 15,
    kLogprobs = 16,
    kSync = 17,
    kBye = 18,
    kShm = 19,       // a front on the part's own PC: the name and size of the shared memory its chunks' rows go through
    kChunkShm = 20,  // a chunk whose rows wait in a slot of that memory: the slot, the bytes, then kChunk's header
    kStepRuns = 21,  // --parallel over the link: a multi-conversation step (one token each, or verify windows)
    kVerdictMulti = 22, // a multi step's verify window: the part judges its drafts, keeps / undoes its rows, seeds its drafter
    kSampleMulti = 23,  // a multi step's row: the part samples from its logits
    kDraftMulti = 24,   // the DSpark drafter for n conversations in one pass
    kAblate = 25,       // per-conversation abliteration switch (mirrored)
    kPipeStep = 26,     // MAYA_DS4_PIPE over the link: a group's step + sampling args; reply carries its tokens
    kPipeSpec = 27,     // MAYA_DS4_PIPE_SPEC over the link: a group's verify windows, verdicts + next drafts
    kReply = 100,
};

class Conn {
public:
    Conn() = default;
    ~Conn();
    Conn(const Conn&) = delete;
    Conn& operator=(const Conn&) = delete;
    // the front: connect to host:port within timeout_ms
    bool connect(const std::string& host, int port, int timeout_ms, std::string& err);
    // USB4 stream transport (Linux /dev/tbstreamN): open a long-lived stream device; both ends open their paired
    // device (the driver completes the USB4 path) - no listen/accept, the same fd is the whole connection.
    bool connect_device(const std::string& path, std::string& err);
    // the part server: listen on port, then accept() one front at a time
    bool listen(int port, std::string& err);
    bool accept(std::string& err);
    void close();
    bool ok() const { return fd_ >= 0; }
    // every wait after this gives up after ms (0: none)
    void set_timeout(int ms);
    bool send_frame(uint32_t op, const void* a, size_t na, const void* b = nullptr, size_t nb = 0,
                    const void* c = nullptr, size_t nc = 0);
    // a frame's header, then its payload into `out` (resized)
    bool recv_frame(uint32_t& op, std::vector<uint8_t>& out);
    std::string last_error() const { return err_; }
    std::string peer() const { return peer_; }

private:
    bool send_all(const void* p, size_t n);
    bool recv_all(void* p, size_t n);
    bool wait_ready(short events, int& left_ms);
    long long fd_ = -1, lfd_ = -1;
    uint32_t allowed_peer_ = 0;   // listener's front, in network byte order (0: any)
    bool stream_ = false;   // fd_ is a /dev/tbstreamN character device, not a TCP socket
    int timeout_ms_ = 0;
    std::string err_, peer_;
};

// Two programs on one PC (a front and a part, each on its own GPU): a block of host memory both map.  The front's GPU
// writes a chunk's rows straight into one of its two slots (the front pins the block), the part copies them out and
// frees the slot - no socket carries the rows.  A header page holds a state word a slot (0 free, 1 full).
class Shm {
public:
    Shm() = default;
    ~Shm() { close(); }
    Shm(const Shm&) = delete;
    Shm& operator=(const Shm&) = delete;
    // the front: a new block of two slots of `cap` bytes each (the name: for the part's open())
    bool create(size_t cap, std::string& err);
    // the part: the front's block
    bool open(const std::string& name, size_t cap, std::string& err);
    // the name off the file system (the mappings stay): once both sides hold it
    void unlink();
    void close();
    bool ok() const { return p_ != nullptr; }
    const std::string& name() const { return name_; }
    size_t cap() const { return cap_; }
    uint8_t* base() const { return p_; }
    size_t bytes() const { return bytes_; }
    uint8_t* slot(int i) const { return p_ + kHdr + (size_t) i * cap_; }
    bool full(int i) const;
    void set_full(int i, bool f);
    static constexpr size_t kHdr = 4096;

private:
    uint8_t* p_ = nullptr;
    size_t bytes_ = 0, cap_ = 0;
    std::string name_;
    bool owner_ = false;
};

// a payload written and read field by field
struct Writer {
    std::vector<uint8_t> b;
    template <class T> void put(const T& v) {
        const size_t o = b.size();
        b.resize(o + sizeof(T));
        std::memcpy(b.data() + o, &v, sizeof(T));
    }
    void put_bytes(const void* p, size_t n) {
        const size_t o = b.size();
        b.resize(o + n);
        if (n) std::memcpy(b.data() + o, p, n);
    }
    void put_str(const std::string& s) {
        put<uint32_t>((uint32_t) s.size());
        put_bytes(s.data(), s.size());
    }
};
struct Reader {
    const uint8_t* p = nullptr;
    size_t n = 0, at = 0;
    bool bad = false;
    Reader(const std::vector<uint8_t>& v) : p(v.data()), n(v.size()) {}
    template <class T> T get() {
        T v{};
        if (at + sizeof(T) > n) {
            bad = true;
            return v;
        }
        std::memcpy(&v, p + at, sizeof(T));
        at += sizeof(T);
        return v;
    }
    const uint8_t* bytes(size_t k) {
        if (at + k > n) {
            bad = true;
            return nullptr;
        }
        const uint8_t* q = p + at;
        at += k;
        return q;
    }
    std::string str() {
        const uint32_t k = get<uint32_t>();
        const uint8_t* q = bytes(k);
        return q ? std::string((const char*) q, k) : std::string();
    }
};

// Parse and validate the tail of a kChunk end frame (after sentinel k == -1):
// two int32_t fields (took == -1 || took >= 0, front_ok in {0, 1}) with no truncation or trailing bytes.
inline bool parse_chunk_end_frame(Reader& r, int& took, int& front_ok) {
    const int32_t t = r.get<int32_t>();
    const int32_t fok = r.get<int32_t>();
    if (r.bad || (t != -1 && t < 0) || (fok != 0 && fok != 1) || r.at != r.n) return false;
    took = t;
    front_ok = fok;
    return true;
}

// Terminal events observed by the part server while draining a kChunks run's end frame.
enum class PoolChunkEndEvent {
    kValidEnd = 0,     // received k == -1 with valid (took, front_ok)
    kMalformed = 1,    // received malformed chunk or end frame (k == -3)
    kTimeout = 2,      // timed out waiting for the end frame
    kDisconnect = 3,   // link closed before or during end-frame wait (k == -2 or !pc->ok())
};

// Unified reply and invalidation contract for a pool kChunks run on the part server:
// - Success:     valid end with front_ok == 1, took in {-1, expected_n}, local run_ok, and healthy session
//                -> keep remote state, reply status 0 + payload int32(1).
// - Explicit 0:  valid end with front_ok == 0 (or count mismatch / local halt) on a healthy session
//                -> invalidate remote state, reply status 0 + payload int32(0).
// - Malformed:   k == -3 (either while waiting for rows or for end)
//                -> invalidate remote state, record fatal session error, send status 1 error envelope.
// - Timeout:     no end frame arrived in time
//                -> invalidate remote state, record fatal session error, send status 1 error envelope.
// - Disconnect:  k == -2 or closed socket
//                -> invalidate remote state BEFORE returning from part_session (no reply possible).
struct PoolChunkEndDecision {
    bool invalidate = false;
    bool disconnect = false;
    bool session_error = false;
    int32_t reply_value = 0;
};

inline PoolChunkEndDecision decide_pool_chunk_end(PoolChunkEndEvent ev, int took, int front_ok, int expected_n,
                                                  bool local_run_ok, bool session_ok) {
    PoolChunkEndDecision d;
    if (ev == PoolChunkEndEvent::kDisconnect) {
        d.invalidate = true;
        d.disconnect = true;
        return d;
    }
    if (ev == PoolChunkEndEvent::kMalformed || ev == PoolChunkEndEvent::kTimeout || !session_ok) {
        d.invalidate = true;
        d.session_error = true;
        return d;
    }
    const bool took_ok = (took == -1 || took == expected_n);
    if (front_ok == 1 && took_ok && local_run_ok) {
        d.invalidate = false;
        d.reply_value = 1;
        return d;
    }
    d.invalidate = true;
    d.reply_value = 0;
    return d;
}

// Parse a part server kReply payload produced by part_reply_send():
// - status != 0: int32 status + error string (returns false with err populated)
// - status == 0: int32(0) + double busy_ms (required 12-byte header) + optional op payload.
//   Strips the 8-byte busy_ms field in place so callers read status + payload.
inline bool parse_reply_envelope(std::vector<uint8_t>& out, double& busy_ms, std::string& err) {
    Reader r(out);
    const int32_t st = r.get<int32_t>();
    if (r.bad) {
        err = "pool: truncated reply from the part";
        return false;
    }
    if (st != 0) {
        const std::string msg = r.str();
        err = "pool: the part failed: " + (r.bad ? std::string("truncated error message") : msg);
        return false;
    }
    const double b = r.get<double>();
    if (r.bad) {
        err = "pool: status-0 reply missing busy-time header";
        return false;
    }
    busy_ms = b;
    out.erase(out.begin() + 4, out.begin() + 12);
    return true;
}

// Validate the part server's kChunks status-0 reply payload on the front.
// Reply must carry exact int32(1) when ok_here == true, and int32(0) when ok_here == false, with zero trailing bytes.
inline bool validate_pool_chunk_reply(bool ok_here, int32_t their, bool reader_bad, std::string& err,
                                      bool has_trailing = false) {
    if (reader_bad || has_trailing || (their != 0 && their != 1)) {
        err = "pool: malformed chunk reply from the part";
        return false;
    }
    if (ok_here && their != 1) {
        err = "pool: the part did not finish the run";
        return false;
    }
    if (!ok_here && their != 0) {
        err = "pool: the part did not invalidate the failed run";
        return false;
    }
    return true;
}

// Parse and validate a complete wire kReply payload for kChunks matching part_reply_send():
// status (4B == 0) + busy_ms (8B double) + result word (4B int32 in {0, 1}), zero trailing bytes.
inline bool parse_and_validate_pool_chunk_reply(const std::vector<uint8_t>& wire_reply, bool ok_here,
                                                double& busy_ms, int32_t& their, std::string& err) {
    std::vector<uint8_t> buf = wire_reply;
    if (!parse_reply_envelope(buf, busy_ms, err)) return false;
    Reader r(buf);
    (void) r.get<int32_t>();
    their = r.get<int32_t>();
    return validate_pool_chunk_reply(ok_here, their, r.bad, err, r.at != r.n);
}

}  // namespace maya::ds4::part
