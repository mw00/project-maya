// Spec: docs/maya-core/spec/mongrelkv.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// The conversation state of the protocol loop (docs/maya-core/PROTOCOL.md section 7): what one backend sequence holds,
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

#include "q4_backend.h"

#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

// Ordered image span + content digest bound to a live or parked conversation (H41b).
struct convo_image_span {
    int64_t  start  = 0;
    int64_t  length = 0;
    int32_t  p0     = 0;
    uint64_t digest = 0;

    bool operator==(const convo_image_span & o) const noexcept {
        return start == o.start && length == o.length && p0 == o.p0 && digest == o.digest;
    }
    bool operator!=(const convo_image_span & o) const noexcept { return !(*this == o); }
};

// Exact steering identity bound to a live or parked conversation (Q4CV v2, G20).
// Two requests may share or resume KV / recurrent state iff their steering_binding
// matches identically (hash, IEEE-754 scale bits, and active flags).
enum : uint32_t {
    steer_flag_none     = 0u,
    steer_flag_cvec     = 1u << 0,  // control vector active for this conversation
    steer_flag_ablate   = 1u << 1,  // refusal ablation active for this conversation
    steer_flag_cvec_add = 1u << 2,  // control vector mode is add (vs project)
};

struct steering_binding {
    uint64_t steering_hash  = 0;     // 64-bit FNV-1a digest over active steer_table params (0 when unsteered)
    float    steering_scale = 0.0f;  // representative active scale (0.0f when unsteered; -0 canonicalized to +0)
    uint32_t steering_flags = 0u;    // steer_flag_* bitmask

    bool active() const { return steering_flags != 0u || steering_hash != 0u; }

    static uint32_t canonical_scale_bits(float s) {
        if (s == 0.0f) {
            return 0u;
        }
        uint32_t u = 0;
        std::memcpy(&u, &s, sizeof u);
        return u;
    }

    bool operator==(const steering_binding & o) const {
        return steering_hash == o.steering_hash &&
               canonical_scale_bits(steering_scale) == canonical_scale_bits(o.steering_scale) &&
               steering_flags == o.steering_flags;
    }
    bool operator!=(const steering_binding & o) const { return !(*this == o); }
};

// Computes a deterministic 64-bit FNV-1a steering_binding from loaded steer_table(s) and
// per-request toggles (cvec_on, ablate_on). Returns all-zero binding when unsteered.
steering_binding compute_steering_binding(const steer_table * cvec, bool cvec_on,
                                          const steer_table * ablate, bool ablate_on);

// Combines precomputed per-table digests/scales (e.g. from serve_options) with per-request toggles.
steering_binding make_steering_binding(uint64_t cvec_hash, float cvec_scale, bool cvec_add, bool cvec_on,
                                       uint64_t ablate_hash, float ablate_scale, bool ablate_on);

// Resolved slot-parking environment settings (G39: MAYA_NC_SLOT_* aliases over MAYA_Q4_SLOT_*).
struct slot_env_config {
    bool        keep_on       = false;  // MAYA_NC_SLOT_KEEP / MAYA_Q4_SLOT_KEEP (0..1, default 0)
    int         keep_cap      = 4;      // MAYA_NC_SLOT_CAP  / MAYA_Q4_SLOT_CAP  (0..64, default 4)
    int64_t     keep_min      = 1024;   // MAYA_NC_SLOT_MIN  / MAYA_Q4_SLOT_MIN  (1..INT32_MAX, default 1024)
    int64_t     keep_mib      = 0;      // MAYA_NC_SLOT_MIB  / MAYA_Q4_SLOT_MIB  (0..2^40, default 0)
    int64_t     file_mib      = 16384;  // MAYA_NC_SLOT_FILE_MIB / MAYA_Q4_SLOT_FILE_MIB (1..2^40, default 16384)
    std::string file;                   // MAYA_NC_SLOT_FILE / MAYA_Q4_SLOT_FILE (default: default_file)
    bool        file_from_env = false;
};

// Resolves all 6 slot-parking env vars with MAYA_NC_SLOT_* preferred over MAYA_Q4_SLOT_*
// (matching docs/SETTINGS.md and src/nemochonk/nc_main.cpp), enforcing [lo, hi] range bounds.
// `getenv_fn` defaults to std::getenv when empty (injectable for deterministic tests).
slot_env_config resolve_slot_env(const std::string & default_file,
                                 const std::function<void(const std::string &)> & warn = nullptr,
                                 const std::function<const char *(const char *)> & getenv_fn = nullptr);
struct convo_options {
    int      points_max    = 8;           // restore points of the live conversation (0: none)
    uint64_t points_bytes  = UINT64_MAX;  // what they may hold together (0: none)
    int64_t  every         = 4096;        // a point every n prompt inputs (0: none)
    int64_t  written_every = 0;           // a point every n written tokens (0: none)
    int32_t  turn_id       = -1;          // the turn token (<|im_start|>); -1: none
    int      keep_max      = 0;           // conversations set aside besides the live one (0: none, PAUSE keep's one)
    uint64_t keep_bytes    = UINT64_MAX;  // what they may hold together in RAM
    int64_t  keep_min      = 1024;        // the shortest conversation set aside (inputs)
    std::string file;                     // the kept conversations' file ("" : none)
    std::string key;                      // the model/engine identity a file must carry
    std::string projector_key;            // vision projector identity ("none" when text-only)
    uint32_t n_vocab       = 0;           // vocabulary range bound (0: use backend::info().n_vocab)
    uint64_t file_bytes    = UINT64_MAX;  // the most the file may hold
};

// The server's restore positions for one prompt (7.4); -1: none.
struct convo_marks {
    std::vector<int32_t> marks;
    int64_t              tail   = -1;  // the server's tail position (a position of the prompt, 7.4)
    int64_t              shared = -1;  // the end of what conversations share (the root)
};

class convo {
  public:
    using log_fn = std::function<void(const std::string &)>;

    convo(backend & be, const convo_options & o, log_fn log);
    ~convo();

    convo(const convo &)             = delete;
    convo & operator=(const convo &) = delete;

    // The live sequence (made on first use).
    int32_t seq();
    // The inputs the live sequence holds.
    const std::vector<int32_t> & live() const;
    // The ordered image spans + digests bound to the live conversation.
    const std::vector<convo_image_span> & live_image_spans() const;
    // Updates the live conversation's ordered image spans (trimmed to live().size()).
    void set_image_spans(const std::vector<convo_image_span> & spans);

    // Before ids are read: brings the live sequence to the longest usable prefix of ids shorter than them (taking a
    // kept conversation back, setting the live one aside), respecting ordered image spans + digests (trimming KV to
    // the earliest mismatch rather than dropping valid prefix), takes the len - 1 point when the live state ends right
    // there, and plans the points to take while ids[reused..] is read (snap_at, room made for them). Returns reused.
    // cold: reuse is off for this request (a cold measurement): nothing is restored and 0 is returned, while the
    // live conversation is still set aside (when keep is on, or pinned) and the prompt's points are planned as usual.
    // keep_slot: false for keep=0 read-only fork (hit prefix KV without erasing, refreshing, or evicting kept slots).
    int64_t prepare(const std::vector<int32_t> & ids, const convo_marks & m, std::vector<int64_t> & snap_at,
                    bool cold = false, const std::vector<convo_image_span> & spans = {}, bool keep_slot = true,
                    const std::string & cache_salt = {});
    // After the append of ids[from..]: n_done of them were read; the points it took.
    void read(const std::vector<int32_t> & ids, int64_t from, int64_t n_done, const std::vector<restore_point> & rps);
    // Records `n_reused` prefix tokens attached directly onto an empty sequence by a cross-slot
    // shared PrefixBlockPool (Unified Cache Phase 3), and re-plans restore points for the suffix.
    void adopt_shared_prefix(const std::vector<int32_t> & ids, int64_t n_reused, const convo_marks & m,
                             std::vector<int64_t> & snap_at);
    // One written token was appended (the decode loop); takes the written_every point.
    void written(int32_t tok);
    // PAUSE keep: the live conversation is pinned until a prompt continues it or takes it back.
    void keep();
    // The steering setting (q4_backend.h: the control vector, the refusal direction) this conversation is read with;
    // 0 = none. Legacy convenience wrapper over set_steering_binding().
    // keep_slot: false for keep=0 read-only forks so steering selection never parks or evicts kept owners.
    void set_steer(uint32_t key, bool keep_slot = true);
    // Exact steering binding (Q4CV v2, G20): switches the active steering hash, scale, and flags.
    // On a change with keep_slot=true, a live conversation eligible for parking is parked with its own binding
    // (rather than cross-contaminating the new steering context), and parked conversations with other bindings stay
    // isolated and never match lookups for a different steering_binding.
    // When keep_slot=false, binds the steering identity solely for the upcoming read-only ephemeral fork without
    // modifying, parking, or evicting the live or kept owners.
    void set_steering_binding(const steering_binding & binding, bool keep_slot = true);
    steering_binding current_steering_binding() const;
    // Disposes of any active keep=0 read-only ephemeral fork (freeing its private sequence or restoring the
    // preserved live owner) so a subsequent turn can never reuse or expose it. Idempotent when no fork or
    // pending suspended restoration is active; throws (leaving the suspended backup intact for save/retry)
    // if restoring a suspended live owner fails.
    void end_ephemeral();
    // After a failure on a keep=1 owner: nothing of the live conversation is trusted (the kept ones stay).
    // When an ephemeral keep=0 fork is active, disposes only of the ephemeral fork and preserves real owners.
    void drop();

    // MongrelKV prefix/slot/SSD cache isolation: atomically hydrates `q4rs_state` into the live
    // sequence under a cryptographic `mongrelkv:<sha256>` isolation salt. Isolated conversations
    // never alias standard text prefix caches, are never saved into kept RAM slots or the Q4CV
    // SSD file, and drop automatically when a standard request or a request with a different salt
    // arrives.
    void inject_mongrel_kv(const std::vector<int32_t> & prefix_ids, const std::vector<uint8_t> & q4rs_state,
                           const std::string & isolation_salt);
    // Plans restore points on the continuation suffix after inject_mongrel_kv() (never below the
    // injected prefix boundary) and returns reused == prefix_ids.size().
    int64_t prepare_mongrel_continuation(const std::vector<int32_t> & ids, const convo_marks & m,
                                         std::vector<int64_t> & snap_at);
    const std::string & isolation_salt() const;
    const std::string & cache_salt() const;
    int64_t             injected_prefix_len() const;

    // The file (no-ops without one or without backend::state_io). Never throw: a failure is a log line.
    void load();
    void save();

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

}  // namespace q4
