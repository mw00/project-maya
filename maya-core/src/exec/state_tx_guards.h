// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// state_tx_guards.h - Reusable, model-agnostic state-transaction guards for:
//   - B1/D3: resident physical prefix chain clear/truncate/rewind, full steering
//            identity hashing, seal-identity mixed-suffix isolation, and RAII
//            prefix-pool pin acquisition handles.
//   - B4/F1: immutable ping-pong buffer pairs across graph capture + recoverable
//            eager retry, plus collision-free per-source restriction hashing.
//   - B6/D4: pre-window snapshot metadata (owner/start/generation/init) and
//            provisional speculative hidden-row commit/rollback guards.
//   - D2:    single terminal event latch and RAII scope-exit restoration.
//   - D5:    side-effect-free adaptive draft vocabulary transactions, immediate
//            post-reserve multi-step cleanup guards, checked per-slot draft
//            buffer layout arithmetic, and device window bounds checks.
//   - D6:    contiguous tap watermark tracking with gap refill/suspend rules.
#pragma once

#include "src/mem/prefix_block_pool.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace maya::exec {

// -----------------------------------------------------------------------------
// Generic RAII scope-exit guard (noexcept destructor, dismissible)
// -----------------------------------------------------------------------------

template <class Fn>
class ScopeExitGuard {
public:
    explicit ScopeExitGuard(Fn fn) noexcept(std::is_nothrow_move_constructible<Fn>::value)
        : fn_(std::move(fn)), active_(true) {}

    ScopeExitGuard(const ScopeExitGuard &) = delete;
    ScopeExitGuard &operator=(const ScopeExitGuard &) = delete;

    ScopeExitGuard(ScopeExitGuard &&o) noexcept(std::is_nothrow_move_constructible<Fn>::value)
        : fn_(std::move(o.fn_)), active_(o.active_) {
        o.active_ = false;
    }

    ~ScopeExitGuard() noexcept {
        if (active_) {
            try {
                fn_();
            } catch (...) {
            }
        }
    }

    void dismiss() noexcept { active_ = false; }

private:
    Fn   fn_;
    bool active_ = false;
};

template <class Fn>
inline ScopeExitGuard<Fn> make_scope_exit(Fn fn) {
    return ScopeExitGuard<Fn>(std::move(fn));
}

// Restores slot and steering selections independently so a throw from one
// restoration never skips the other. Captures the first thrown exception into
// `first_err` when provided so callers can rethrow on normal paths instead of
// swallowing failures silently.
template <class SlotFn, class SteerFn>
inline bool restore_selection_independently(SlotFn &&restore_slot, SteerFn &&restore_steer,
                                            std::exception_ptr *first_err = nullptr) noexcept {
    bool ok = true;
    try {
        restore_slot();
    } catch (...) {
        ok = false;
        if (first_err && !(*first_err)) *first_err = std::current_exception();
    }
    try {
        restore_steer();
    } catch (...) {
        ok = false;
        if (first_err && !(*first_err)) *first_err = std::current_exception();
    }
    return ok;
}

// -----------------------------------------------------------------------------
// B1 / D3: Resident physical prefix chain & full steering identity guards
// -----------------------------------------------------------------------------

inline void clear_resident_prefix_chain(std::vector<maya::kv::Hash128> &physical_chain) noexcept {
    physical_chain.clear();
}

// Drop physical resident prefix claims for any block at or past the first
// overwritten row (`write_pos`). Keeps only complete blocks strictly before
// `write_pos`.
inline void truncate_resident_prefix_chain_for_write(std::vector<maya::kv::Hash128> &physical_chain,
                                                     uint32_t write_pos,
                                                     uint32_t block_tokens) noexcept {
    if (block_tokens == 0u) {
        physical_chain.clear();
        return;
    }
    const size_t keep_blocks = static_cast<size_t>(write_pos / block_tokens);
    if (physical_chain.size() > keep_blocks) {
        physical_chain.resize(keep_blocks);
    }
}

// Trim logical and physical prefix chains together on direct rewind or window
// rollback. Returns the number of complete blocks retained.
inline uint32_t trim_prefix_chain_for_rewind(std::vector<maya::kv::Hash128> &logical_chain,
                                             std::vector<maya::kv::Hash128> &physical_chain,
                                             uint32_t &shared_prefix_tokens,
                                             uint32_t new_pos,
                                             uint32_t block_tokens) noexcept {
    const uint32_t keep_blocks =
        (block_tokens > 0u)
            ? std::min<uint32_t>(static_cast<uint32_t>(logical_chain.size()), new_pos / block_tokens)
            : 0u;
    logical_chain.resize(keep_blocks);
    if (physical_chain.size() > keep_blocks) {
        physical_chain.resize(keep_blocks);
    }
    shared_prefix_tokens = keep_blocks * block_tokens;
    return keep_blocks;
}

inline uint32_t canonical_f32_bits(float v) noexcept {
    if (v == 0.0f) return 0u;
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// Rolling prefix-history digest helpers binding Q4RF fixed-only restore points
// to the exact retained token/embedding + steering history (Finding 02).
// A zero hash (`kPrefixHistoryUnknown`) marks unknown legacy lineage lacking Q4SM
// and propagates forward (absorbing) so portable positive fixed-only restores over
// unknown legacy images are always refused.
inline constexpr uint64_t kPrefixHistoryInit    = 0x9e3779b97f4a7c15ull;
inline constexpr uint64_t kPrefixHistoryUnknown = 0ull;
inline constexpr uint32_t kFixedMetaTag         = 0x4D463451u;  // "Q4FM"
inline constexpr uint32_t kFixedSizesTag        = 0x5A463451u;  // "Q4FZ" (legacy layout: u32 nl, ...)
inline constexpr uint32_t kFixedSizesV2Tag      = 0x32463451u;  // "Q4F2" (v2 layout: u8 storage_mode, u32 nl, ...)
inline constexpr uint32_t kFullMetaTag          = 0x4D533451u;  // "Q4SM"
inline constexpr uint32_t kRingMetaTag          = 0x4D523451u;  // "Q4RM"

// Finding 37: Checked logical-size and legacy 256-byte rounded fixed-slice helpers.
inline size_t legacy_aligned_fixed_bytes(size_t logical_bytes) noexcept {
    if (logical_bytes == 0u) return 0u;
    const size_t rem = logical_bytes & 255u;
    if (rem == 0u) return logical_bytes;
    if (logical_bytes > std::numeric_limits<size_t>::max() - (256u - rem)) return logical_bytes;
    return logical_bytes + (256u - rem);
}

inline bool fixed_slice_matches_logical_or_legacy(size_t actual_bytes, size_t logical_bytes) noexcept {
    if (logical_bytes == 0u) return actual_bytes == 0u;
    return actual_bytes == logical_bytes || actual_bytes == legacy_aligned_fixed_bytes(logical_bytes);
}

inline uint64_t mix_u64_fnv(uint64_t h, uint64_t v) noexcept {
    constexpr uint64_t kFnvPrime = 1099511628211ull;
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xffull;
        h *= kFnvPrime;
    }
    return h;
}

inline uint64_t compute_prefix_history_step(uint64_t prev_hash, uint32_t token,
                                            uint64_t steering_digest) noexcept {
    if (prev_hash == kPrefixHistoryUnknown) return kPrefixHistoryUnknown;
    uint64_t h = prev_hash;
    h = mix_u64_fnv(h, 1ull);  // token step kind
    h = mix_u64_fnv(h, static_cast<uint64_t>(token));
    h = mix_u64_fnv(h, steering_digest);
    return (h == 0ull) ? 1ull : h;
}

inline uint64_t compute_prefix_embd_step(uint64_t prev_hash, const float *row, size_t n_embd,
                                         uint64_t steering_digest) noexcept {
    if (prev_hash == kPrefixHistoryUnknown) return kPrefixHistoryUnknown;
    uint64_t h = prev_hash;
    h = mix_u64_fnv(h, 2ull);  // embd step kind
    h = mix_u64_fnv(h, static_cast<uint64_t>(n_embd));
    h = mix_u64_fnv(h, steering_digest);
    if (row != nullptr) {
        for (size_t i = 0; i < n_embd; ++i) {
            h = mix_u64_fnv(h, static_cast<uint64_t>(canonical_f32_bits(row[i])));
        }
    }
    return (h == 0ull) ? 1ull : h;
}

inline uint64_t compute_prefix_opaque_step(uint64_t prev_hash, uint64_t opaque_salt,
                                           uint64_t steering_digest) noexcept {
    if (prev_hash == kPrefixHistoryUnknown) return kPrefixHistoryUnknown;
    uint64_t h = prev_hash;
    h = mix_u64_fnv(h, 3ull);  // opaque stage/loaded step kind
    h = mix_u64_fnv(h, opaque_salt);
    h = mix_u64_fnv(h, steering_digest);
    return (h == 0ull) ? 1ull : h;
}

inline uint64_t compute_prefix_tokens_digest(const uint32_t *tokens, size_t count,
                                             uint64_t steering_digest) noexcept {
    uint64_t h = kPrefixHistoryInit;
    if (tokens != nullptr) {
        for (size_t i = 0; i < count; ++i) {
            h = compute_prefix_history_step(h, tokens[i], steering_digest);
        }
    }
    return h;
}

// Full 64-bit FNV-1a digest over all steering parameters that affect KV state:
// active toggle, add-vs-project mode, embedding width, every scale, and every
// direction element (so distinct direction tables with equal scales never collide).
inline uint64_t compute_steering_identity_digest(bool ablate_active, bool steer_add, int64_t steer_n_embd,
                                                 const std::vector<float> &scales,
                                                 const std::vector<float> &dirs) noexcept {
    if (!ablate_active) return 0ull;
    constexpr uint64_t kFnvOffset = 1469598103934665603ull;
    constexpr uint64_t kFnvPrime  = 1099511628211ull;
    auto mix_u64 = [&](uint64_t &h, uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (i * 8)) & 0xffull;
            h *= kFnvPrime;
        }
    };
    uint64_t h = kFnvOffset;
    mix_u64(h, 1ull);
    mix_u64(h, steer_add ? 1ull : 0ull);
    mix_u64(h, static_cast<uint64_t>(steer_n_embd));
    mix_u64(h, static_cast<uint64_t>(scales.size()));
    for (float sc : scales) {
        mix_u64(h, static_cast<uint64_t>(canonical_f32_bits(sc)));
    }
    mix_u64(h, static_cast<uint64_t>(dirs.size()));
    for (float d : dirs) {
        mix_u64(h, static_cast<uint64_t>(canonical_f32_bits(d)));
    }
    return h;
}

// Establish slot sealing identity on the first actual write and mark mixed
// suffixes private when steering identity changes mid-sequence.
inline void track_seal_identity_before_write(uint32_t cur_pos, const std::string &current_key,
                                             std::string &slot_seal_key, bool &mixed_private) {
    if (cur_pos == 0u) {
        slot_seal_key = current_key;
        mixed_private = false;
        return;
    }
    if (slot_seal_key.empty()) {
        slot_seal_key = current_key;
        return;
    }
    if (slot_seal_key != current_key) {
        mixed_private = true;
    }
}

inline void update_seal_identity_on_rewind(uint32_t new_pos, uint32_t shared_prefix_tokens,
                                           std::string &slot_seal_key, bool &mixed_private) noexcept {
    if (new_pos == 0u) {
        slot_seal_key.clear();
        mixed_private = false;
    } else if (new_pos <= shared_prefix_tokens) {
        mixed_private = false;
    }
}

// Owning RAII pin guard for preallocated prefix-block acquisitions.
// Immediately owns every acquired block pin so vector growth or late exceptions
// cannot leak a pool pin.
struct AcquiredPrefixSlice {
    uint32_t                  block_idx  = 0u;
    uint32_t                  stream_idx = 0u;
    maya::kv::Hash128         hash{};
    maya::kv::PrefixBlockView view{};
};

class ScopedPrefixPinBatch {
public:
    explicit ScopedPrefixPinBatch(maya::kv::PrefixBlockPool *pool, size_t reserve_count = 0u)
        : pool_(pool) {
        if (reserve_count > 0u) slices_.reserve(reserve_count);
    }

    ScopedPrefixPinBatch(const ScopedPrefixPinBatch &) = delete;
    ScopedPrefixPinBatch &operator=(const ScopedPrefixPinBatch &) = delete;

    ~ScopedPrefixPinBatch() noexcept { release_all(); }

    bool acquire(uint32_t block_idx, uint32_t stream_idx, const maya::kv::Hash128 &bh) {
        if (!pool_) return false;
        if (slices_.size() == slices_.capacity()) {
            slices_.reserve(std::max<size_t>(slices_.capacity() * 2u, 16u));
        }
        maya::kv::PrefixBlockView bv{};
        if (!pool_->acquire_block(bh, bv)) {
            return false;
        }
        // Capacity was guaranteed above so emplace_back cannot throw after acquire.
        slices_.push_back(AcquiredPrefixSlice{block_idx, stream_idx, bh, bv});
        return true;
    }

    void release_all() noexcept {
        if (pool_) {
            for (const auto &s : slices_) {
                try {
                    pool_->release_block(s.hash);
                } catch (...) {
                }
            }
        }
        slices_.clear();
    }

    void dismiss() noexcept { pool_ = nullptr; }

    const std::vector<AcquiredPrefixSlice> &slices() const noexcept { return slices_; }
    bool empty() const noexcept { return slices_.empty(); }
    size_t size() const noexcept { return slices_.size(); }

private:
    maya::kv::PrefixBlockPool       *pool_ = nullptr;
    std::vector<AcquiredPrefixSlice> slices_;
};

// -----------------------------------------------------------------------------
// B4 / F1: Immutable ping-pong buffer pair across graph capture & eager retry
// -----------------------------------------------------------------------------

template <class T>
struct PingPongPair {
    T *src = nullptr;
    T *dst = nullptr;
};

// Executes a graph-captured (or eager) segment that logically reads `live_cur`
// and writes `live_alt`. Both capture and any recoverable eager retry receive
// the exact same immutable (src, dst) pair without mutating host pointers inside
// the callback; host ownership swaps exactly once after successful completion.
template <class T, class RunSegFn, class EmitPairFn>
inline void run_ping_pong_segment(T *&live_cur, T *&live_alt, bool use_segment,
                                  RunSegFn &&run_seg, EmitPairFn &&emit_pair) {
    const PingPongPair<T> fixed{live_cur, live_alt};
    auto body = [&emit_pair, fixed]() {
        emit_pair(fixed.src, fixed.dst);
    };
    if (use_segment) {
        run_seg(body);
    } else {
        body();
    }
    std::swap(live_cur, live_alt);
}

// Collision-free 64-bit hash over an arbitrary-length per-source restriction
// bitmap, kept strictly separate from output mode (argmax vs logits) flags.
inline uint64_t hash_source_restriction_vector(const std::vector<uint8_t> &restricted,
                                               uint64_t base_gen = 0ull) noexcept {
    constexpr uint64_t kFnvOffset = 1469598103934665603ull;
    constexpr uint64_t kFnvPrime  = 1099511628211ull;
    uint64_t h = kFnvOffset ^ base_gen;
    h *= kFnvPrime;
    const uint64_t n = static_cast<uint64_t>(restricted.size());
    for (int i = 0; i < 8; ++i) {
        h ^= (n >> (i * 8)) & 0xffull;
        h *= kFnvPrime;
    }
    for (size_t i = 0; i < restricted.size(); ++i) {
        const uint8_t bit = restricted[i] ? 1u : 0u;
        h ^= static_cast<uint64_t>(bit) ^ (static_cast<uint64_t>(i & 0xffu) << 1);
        h *= kFnvPrime;
    }
    return h;
}

// Complete descriptor stored behind a multi-source 64-bit graph hash so collisions or
// same-shape storage/mode/capacity changes are rejected by exact equality (Finding 15).
struct SourceCaptureDescriptor {
    bool                  with_argmax          = false;
    bool                  all_logits           = false;
    uint32_t              hc_mult              = 0u;
    uint32_t              cand_blk             = 0u;
    uint32_t              cand_topk            = 0u;
    uint64_t              expert_residency_gen = 0u;
    uint64_t              scratch_gen          = 0u;
    uint64_t              slot_storage_gen     = 0u;
    uint64_t              owner_lifetime       = 0u;
    std::vector<uint8_t>  restricted;
    std::vector<uint32_t> source_kv_caps;
    std::vector<uint64_t> source_store_ptrs;

    bool operator==(const SourceCaptureDescriptor &o) const noexcept {
        return with_argmax == o.with_argmax && all_logits == o.all_logits &&
               hc_mult == o.hc_mult && cand_blk == o.cand_blk && cand_topk == o.cand_topk &&
               expert_residency_gen == o.expert_residency_gen &&
               scratch_gen == o.scratch_gen && slot_storage_gen == o.slot_storage_gen &&
               owner_lifetime == o.owner_lifetime && restricted == o.restricted &&
               source_kv_caps == o.source_kv_caps && source_store_ptrs == o.source_store_ptrs;
    }
    bool operator!=(const SourceCaptureDescriptor &o) const noexcept { return !(*this == o); }

    uint64_t hash64() const noexcept {
        uint64_t h = hash_source_restriction_vector(restricted, expert_residency_gen);
        h = mix_u64_fnv(h, with_argmax ? 1ull : 0ull);
        h = mix_u64_fnv(h, all_logits ? 1ull : 0ull);
        h = mix_u64_fnv(h, (static_cast<uint64_t>(hc_mult) << 32) | static_cast<uint64_t>(cand_blk));
        h = mix_u64_fnv(h, static_cast<uint64_t>(cand_topk));
        h = mix_u64_fnv(h, scratch_gen);
        h = mix_u64_fnv(h, slot_storage_gen);
        h = mix_u64_fnv(h, owner_lifetime);
        h = mix_u64_fnv(h, static_cast<uint64_t>(source_kv_caps.size()));
        for (uint32_t cap : source_kv_caps) h = mix_u64_fnv(h, static_cast<uint64_t>(cap));
        h = mix_u64_fnv(h, static_cast<uint64_t>(source_store_ptrs.size()));
        for (uint64_t ptr : source_store_ptrs) h = mix_u64_fnv(h, ptr);
        return h;
    }
};

// -----------------------------------------------------------------------------
// B6 / D4: Pre-window snapshot metadata & provisional MTP state rollback
// -----------------------------------------------------------------------------

struct PreWindowSnapshotMeta {
    bool     valid          = false;
    bool     init_flag      = false;
    uint64_t owner_lifetime = 0u;
    uint64_t prefix_ver     = 0u;
    uint32_t start_pos      = 0u;
    uint32_t end_pos        = 0u;
    uint64_t window_gen     = 0u;
    uint32_t window_len     = 0u;

    void arm(uint64_t owner, uint32_t pos0, uint64_t gen, uint32_t len, bool pre_init,
             uint64_t pver = 0u) noexcept {
        if (len == 0u || pos0 > std::numeric_limits<uint32_t>::max() - len) {
            clear();
            return;
        }
        valid          = true;
        init_flag      = pre_init;
        owner_lifetime = owner;
        prefix_ver     = pver;
        start_pos      = pos0;
        end_pos        = pos0 + len;
        window_gen     = gen;
        window_len     = len;
    }

    void clear() noexcept {
        valid          = false;
        init_flag      = false;
        owner_lifetime = 0u;
        prefix_ver     = 0u;
        start_pos      = 0u;
        end_pos        = 0u;
        window_gen     = 0u;
        window_len     = 0u;
    }

    bool matches(uint64_t owner, uint32_t pos0, uint64_t gen) const noexcept {
        return valid && owner != 0u && gen != 0u &&
               owner_lifetime == owner && start_pos == pos0 && window_gen == gen;
    }

    bool matches_full(uint64_t owner, uint64_t pver, uint32_t pos0, uint32_t cur_end,
                      uint64_t gen, uint32_t len) const noexcept {
        return valid && owner != 0u && gen != 0u && len > 0u &&
               owner_lifetime == owner && prefix_ver == pver &&
               start_pos == pos0 && end_pos == cur_end &&
               window_gen == gen && window_len == len &&
               cur_end >= start_pos && (cur_end - start_pos) == len;
    }
};

// Pure validation helpers for native MTP draft history continuity (D4 / R3 / Finding 14).
inline bool mtp_fresh_history_allowed(uint32_t pos0, bool had_prev_h) noexcept {
    if (had_prev_h) return pos0 > 0u;
    return pos0 == 0u;
}

inline bool mtp_can_extend_history(bool has_h, uint32_t pos0, uint32_t committed_mtp_pos,
                                   uint64_t mtp_owner_lifetime, uint64_t active_owner_lifetime,
                                   uint64_t mtp_prefix_ver, uint64_t active_prefix_ver) noexcept {
    if (!has_h || pos0 == 0u) return false;
    if (active_owner_lifetime == 0u || mtp_owner_lifetime != active_owner_lifetime) return false;
    if (mtp_prefix_ver != active_prefix_ver) return false;
    return committed_mtp_pos == (pos0 - 1u);
}

inline bool mtp_draft_history_ready(bool has_h, uint32_t position, uint32_t committed_mtp_pos,
                                    uint64_t mtp_owner_lifetime, uint64_t active_owner_lifetime,
                                    uint64_t mtp_prefix_ver, uint64_t active_prefix_ver,
                                    bool verify_window_open = false) noexcept {
    if (verify_window_open) return false;
    if (!has_h || position == 0u) return false;
    if (active_owner_lifetime == 0u || mtp_owner_lifetime != active_owner_lifetime) return false;
    if (mtp_prefix_ver != active_prefix_ver) return false;
    return committed_mtp_pos == (position - 1u);
}

struct MtpProvisionalWindowState {
    bool     prev_has_h          = false;
    uint32_t prev_committed_pos  = 0u;
    uint64_t prev_owner_lifetime = 0u;
    uint64_t prev_prefix_ver     = 0u;

    void save(bool has_h, uint32_t committed_pos, uint64_t owner_lifetime, uint64_t prefix_ver) noexcept {
        prev_has_h          = has_h;
        prev_committed_pos  = committed_pos;
        prev_owner_lifetime = owner_lifetime;
        prev_prefix_ver     = prefix_ver;
    }

    void restore_on_zero_keep(bool &has_h, uint32_t &committed_pos,
                              uint64_t &owner_lifetime, uint64_t &prefix_ver) const noexcept {
        has_h          = prev_has_h;
        committed_pos  = prev_committed_pos;
        owner_lifetime = prev_owner_lifetime;
        prefix_ver     = prev_prefix_ver;
    }

    void clear() noexcept {
        prev_has_h          = false;
        prev_committed_pos  = 0u;
        prev_owner_lifetime = 0u;
        prev_prefix_ver     = 0u;
    }
};

// -----------------------------------------------------------------------------
// D2: Single terminal event latch (prevents duplicate ERR/DONE per request)
// -----------------------------------------------------------------------------

class SingleTerminalEventLatch {
public:
    void reset() noexcept { emitted_ = false; }
    bool try_claim() noexcept {
        if (emitted_) return false;
        emitted_ = true;
        return true;
    }
    bool emitted() const noexcept { return emitted_; }

private:
    bool emitted_ = false;
};

// -----------------------------------------------------------------------------
// D5: Adaptive draft vocabulary transaction, checked layout, & cleanup guard
// -----------------------------------------------------------------------------

struct AdaptiveVocabSnapshot {
    std::vector<uint32_t> recent_ring;
    uint32_t              cursor        = 0u;
    uint32_t              active_vocab  = 0u;
    uint32_t              floor_vocab   = 0u;
    uint32_t              hit_streak    = 0u;
    uint32_t              miss_streak   = 0u;
    uint32_t              committed_pos = 0u;
};

// Side-effect-free validation with commit-once adaptive draft vocabulary state
// and per-window restore snapshots (D5).
class AdaptiveVocabStateTx {
public:
    AdaptiveVocabStateTx(uint32_t ring_cap, uint32_t init_vocab, uint32_t floor_vocab, uint32_t max_vocab)
        : ring_cap_(std::max<uint32_t>(1u, ring_cap)), max_vocab_(std::max<uint32_t>(1u, max_vocab)) {
        cur_.recent_ring.reserve(ring_cap_);
        cur_.floor_vocab  = std::min(std::max<uint32_t>(1u, floor_vocab), max_vocab_);
        cur_.active_vocab = std::clamp(init_vocab, cur_.floor_vocab, max_vocab_);
    }

    // Validation is strictly side-effect free: returns whether `tok` is covered
    // by the current active shortlist without mutating streaks or recent history.
    bool validate_token_readonly(uint32_t tok) const noexcept {
        if (tok < cur_.active_vocab) return true;
        for (uint32_t r : cur_.recent_ring) {
            if (r == tok) return true;
        }
        return false;
    }

    // Snapshot before speculative window execution so partial or zero keep
    // restores the exact committed ring, cursor, vocabulary, floor, and streaks.
    AdaptiveVocabSnapshot snapshot() const { return cur_; }

    void restore(const AdaptiveVocabSnapshot &snap) { cur_ = snap; }

    // Commit one accepted token exactly once.
    void commit_token(uint32_t tok) {
        const bool hit = validate_token_readonly(tok);
        if (hit) {
            ++cur_.hit_streak;
            cur_.miss_streak = 0u;
            if (cur_.hit_streak >= 8u && cur_.active_vocab > cur_.floor_vocab) {
                cur_.active_vocab = std::max(cur_.floor_vocab, cur_.active_vocab - (cur_.active_vocab / 8u));
                cur_.hit_streak   = 0u;
            }
        } else {
            ++cur_.miss_streak;
            cur_.hit_streak = 0u;
            const uint32_t target = std::min(max_vocab_, std::max(cur_.active_vocab * 2u, tok + 1u));
            cur_.active_vocab     = std::max(cur_.floor_vocab, target);
        }
        if (cur_.recent_ring.size() < ring_cap_) {
            cur_.recent_ring.push_back(tok);
        } else {
            cur_.recent_ring[cur_.cursor % ring_cap_] = tok;
        }
        cur_.cursor = (cur_.cursor + 1u) % ring_cap_;
        ++cur_.committed_pos;
    }

    void commit_accepted_slice(const uint32_t *tokens, size_t count) {
        if (!tokens) return;
        for (size_t i = 0; i < count; ++i) commit_token(tokens[i]);
    }

    const AdaptiveVocabSnapshot &state() const noexcept { return cur_; }

private:
    uint32_t              ring_cap_  = 64u;
    uint32_t              max_vocab_ = 65536u;
    AdaptiveVocabSnapshot cur_{};
};

// Immediate post-reserve multi-step cleanup guard for speculative device runs (D5).
// Attempts each cleanup action independently on unwind, tracks whether backup
// succeeded before attempting restore, and marks the slot poisoned if restoration
// itself fails.
class ScopedDraftCleanupGuard {
public:
    using StepFn = std::function<void()>;

    ScopedDraftCleanupGuard() = default;
    ScopedDraftCleanupGuard(const ScopedDraftCleanupGuard &) = delete;
    ScopedDraftCleanupGuard &operator=(const ScopedDraftCleanupGuard &) = delete;

    void mark_reserved() noexcept { reserved_ = true; }
    void mark_backup_saved() noexcept { backup_saved_ = true; }
    void set_restore_step(StepFn fn) { restore_fn_ = std::move(fn); }
    void set_release_pages_step(StepFn fn) { release_pages_fn_ = std::move(fn); }
    void set_clear_outputs_step(StepFn fn) { clear_outputs_fn_ = std::move(fn); }
    void set_poison_slot_step(StepFn fn) { poison_slot_fn_ = std::move(fn); }

    void commit_success() noexcept { committed_ = true; }

    void run_cleanup_now() noexcept {
        if (cleaned_ || committed_ || !reserved_) return;
        cleaned_ = true;
        bool restore_failed = false;
        if (backup_saved_ && restore_fn_) {
            try {
                restore_fn_();
            } catch (...) {
                restore_failed = true;
            }
        }
        if (clear_outputs_fn_) {
            try {
                clear_outputs_fn_();
            } catch (...) {
            }
        }
        if (release_pages_fn_) {
            try {
                release_pages_fn_();
            } catch (...) {
                restore_failed = true;
            }
        }
        if (restore_failed && poison_slot_fn_) {
            try {
                poison_slot_fn_();
            } catch (...) {
            }
        }
    }

    ~ScopedDraftCleanupGuard() noexcept { run_cleanup_now(); }

private:
    bool   reserved_     = false;
    bool   backup_saved_ = false;
    bool   committed_    = false;
    bool   cleaned_      = false;
    StepFn restore_fn_;
    StepFn release_pages_fn_;
    StepFn clear_outputs_fn_;
    StepFn poison_slot_fn_;
};

// Checked per-slot draft buffer layout and device window bounds (D5 / C4).
struct PerSlotDraftLayout {
    static constexpr uint64_t kRawPickBytes      = 5248ull;  // 128 + 64 * 10 * 8
    static constexpr uint64_t kAlignedPickStride = 5376ull;  // 256-byte aligned
    static constexpr uint64_t kStopOffset        = 0ull;
    static constexpr uint64_t kTokensOffset      = 16ull;
    static constexpr uint64_t kProbsOffset       = 32ull;
    static constexpr uint64_t kScratchOffset     = 128ull;
    static constexpr uint64_t kHostPinStride     = 64ull;
    static constexpr uint64_t kHostPinPayload    = 48ull;
    static constexpr uint64_t kPoolAlign         = 256ull;

    static bool checked_mul(uint64_t a, uint64_t b, uint64_t &out) noexcept {
        if (a == 0ull || b == 0ull) {
            out = 0ull;
            return true;
        }
        if (a > (std::numeric_limits<uint64_t>::max() / b)) return false;
        out = a * b;
        return true;
    }

    static bool align_up_checked(uint64_t val, uint64_t align, uint64_t &out) noexcept {
        if (align == 0ull) return false;
        if (val > std::numeric_limits<uint64_t>::max() - (align - 1ull)) return false;
        out = ((val + align - 1ull) / align) * align;
        return true;
    }

    static bool compute_pool_stride(uint64_t raw_pool_bytes, uint64_t &stride_out) noexcept {
        return align_up_checked(raw_pool_bytes, kPoolAlign, stride_out);
    }

    static bool total_pick_bytes(uint32_t n_slots, uint64_t &bytes_out) noexcept {
        return checked_mul(static_cast<uint64_t>(n_slots), kAlignedPickStride, bytes_out);
    }

    static bool total_host_pin_bytes(uint32_t n_slots, uint64_t &bytes_out) noexcept {
        return checked_mul(static_cast<uint64_t>(n_slots), kHostPinStride, bytes_out);
    }

    static bool total_pool_save_bytes(uint32_t n_slots, uint64_t raw_pool_bytes, uint64_t &bytes_out) noexcept {
        uint64_t stride = 0ull;
        if (!compute_pool_stride(raw_pool_bytes, stride)) return false;
        return checked_mul(static_cast<uint64_t>(n_slots), stride, bytes_out);
    }

    static bool total_window_bytes(int32_t window_cap, uint32_t physical_ranges, uint64_t slot_bytes,
                                   uint64_t &bytes_out) noexcept {
        const uint64_t snaps = (window_cap > 1) ? static_cast<uint64_t>(window_cap - 1) : 0ull;
        uint64_t tmp = 0ull;
        if (!checked_mul(snaps, static_cast<uint64_t>(physical_ranges), tmp)) return false;
        return checked_mul(tmp, slot_bytes, bytes_out);
    }

    static bool slot_pick_offset(uint32_t slot, uint32_t n_slots, uint64_t &off_out) noexcept {
        if (slot >= n_slots) return false;
        return checked_mul(static_cast<uint64_t>(slot), kAlignedPickStride, off_out);
    }

    static bool slot_pin_offset(uint32_t slot, uint32_t n_slots, uint64_t &off_out) noexcept {
        if (slot >= n_slots) return false;
        return checked_mul(static_cast<uint64_t>(slot), kHostPinStride, off_out);
    }
};

struct DeviceWindowRangeCheck {
    bool     active     = false;
    uint32_t owner_slot = 0u;
    uint32_t start_pos  = 0u;
    uint32_t end_pos    = 0u;

    void arm(uint32_t slot, uint32_t start, uint32_t end) noexcept {
        active     = (end > start);
        owner_slot = slot;
        start_pos  = start;
        end_pos    = end;
    }

    void clear() noexcept {
        active     = false;
        owner_slot = 0u;
        start_pos  = 0u;
        end_pos    = 0u;
    }

    // Strict D5 rule: requires active range, matching owner, matching current
    // end, and start < keep <= end. Sets restore_index = keep - start - 1 on
    // partial rollback (keep < end).
    bool validate_keep(uint32_t slot, uint32_t cur_end, uint32_t keep_pos,
                       bool &is_full_accept, uint32_t &restore_index) const noexcept {
        is_full_accept = false;
        restore_index  = 0u;
        if (!active || slot != owner_slot || cur_end != end_pos) return false;
        if (keep_pos <= start_pos || keep_pos > end_pos) return false;
        if (keep_pos == end_pos) {
            is_full_accept = true;
            return true;
        }
        restore_index = keep_pos - start_pos - 1u;
        return true;
    }
};

// -----------------------------------------------------------------------------
// D6: Contiguous tap watermark state machine (gap refill vs safe suspend)
// -----------------------------------------------------------------------------

enum class TapWatermarkAction : uint8_t {
    AdvanceDirect = 0,  // contiguous or overlapping slice: advance watermark directly
    RefillGap     = 1,  // pos_start > synced: caller must copy [synced .. pos_start + count)
    Suspend       = 2,  // gap cannot be refilled: reset watermark & shadow, do not advertise end
};

struct TapWatermarkDecision {
    TapWatermarkAction action       = TapWatermarkAction::AdvanceDirect;
    uint32_t           copy_begin   = 0u;
    uint32_t           copy_count   = 0u;
    uint32_t           new_synced   = 0u;
};

inline TapWatermarkDecision plan_contiguous_tap_slice(
    uint32_t cur_synced, uint32_t pos_start, uint32_t count, bool can_refill_gap,
    uint32_t producer_available_end = std::numeric_limits<uint32_t>::max(),
    bool producer_identity_ok = true) noexcept {
    TapWatermarkDecision d{};
    if (!producer_identity_ok) {
        d.action     = TapWatermarkAction::Suspend;
        d.copy_begin = 0u;
        d.copy_count = 0u;
        d.new_synced = 0u;
        return d;
    }
    if (count == 0u) {
        if (cur_synced > producer_available_end) {
            d.action     = TapWatermarkAction::Suspend;
            d.copy_begin = 0u;
            d.copy_count = 0u;
            d.new_synced = 0u;
            return d;
        }
        d.action     = TapWatermarkAction::AdvanceDirect;
        d.copy_begin = pos_start;
        d.copy_count = 0u;
        d.new_synced = cur_synced;
        return d;
    }
    if (count > std::numeric_limits<uint32_t>::max() - pos_start) {
        d.action     = TapWatermarkAction::Suspend;
        d.copy_begin = 0u;
        d.copy_count = 0u;
        d.new_synced = 0u;
        return d;
    }
    const uint32_t slice_end = pos_start + count;
    if (slice_end > producer_available_end || cur_synced > producer_available_end) {
        d.action     = TapWatermarkAction::Suspend;
        d.copy_begin = 0u;
        d.copy_count = 0u;
        d.new_synced = 0u;
        return d;
    }
    if (pos_start <= cur_synced) {
        d.action     = TapWatermarkAction::AdvanceDirect;
        d.copy_begin = pos_start;
        d.copy_count = count;
        d.new_synced = std::max(cur_synced, slice_end);
        return d;
    }
    if (can_refill_gap) {
        d.action     = TapWatermarkAction::RefillGap;
        d.copy_begin = cur_synced;
        d.copy_count = slice_end - cur_synced;
        d.new_synced = slice_end;
        return d;
    }
    d.action     = TapWatermarkAction::Suspend;
    d.copy_begin = 0u;
    d.copy_count = 0u;
    d.new_synced = 0u;
    return d;
}

inline bool tap_context_ready_for_draft(bool taps_suspended, uint32_t required_pos,
                                        const std::vector<uint32_t> &synced_watermarks,
                                        size_t required_layers) noexcept {
    if (taps_suspended || required_layers == 0u || synced_watermarks.size() < required_layers) {
        return false;
    }
    for (size_t i = 0; i < required_layers; ++i) {
        if (synced_watermarks[i] < required_pos) return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Per-layer pending tap extent tracker bound to an in-flight producer step:
//   - Tracks contiguous [start, end) intervals per layer (rejecting gaps where
//     row p is skipped and only p+1 is written).
//   - Carries logical (start, logical_count, logical_tokens_digest) separately
//     from padded execution bucket count (exec_count >= logical_count) so padded
//     rows never mismatch the logical digest or leak past logical_count.
//   - Requires matching consumer step identity on every pending read.
// -----------------------------------------------------------------------------

struct PendingLayerTapTracker {
    bool                  active                = false;
    uint32_t              start_pos             = 0u;
    uint32_t              logical_count         = 0u;
    uint32_t              exec_count            = 0u;
    uint64_t              owner_lifetime        = 0u;
    uint64_t              prefix_ver            = 0u;
    uint64_t              logical_tokens_digest = 0u;
    std::vector<uint32_t> layer_written_end;

    void clear() noexcept {
        active                = false;
        start_pos             = 0u;
        logical_count         = 0u;
        exec_count            = 0u;
        owner_lifetime        = 0u;
        prefix_ver            = 0u;
        logical_tokens_digest = 0u;
        layer_written_end.clear();
    }

    bool arm(uint32_t start, uint32_t logical_n, uint32_t exec_n, uint64_t lifetime, uint64_t pver,
             uint64_t logical_digest, size_t n_layers) {
        if (logical_n == 0u || exec_n < logical_n ||
            exec_n > std::numeric_limits<uint32_t>::max() - start ||
            logical_digest == kPrefixHistoryUnknown) {
            clear();
            return false;
        }
        active                = true;
        start_pos             = start;
        logical_count         = logical_n;
        exec_count            = exec_n;
        owner_lifetime        = lifetime;
        prefix_ver            = pver;
        logical_tokens_digest = logical_digest;
        layer_written_end.assign(n_layers, start);
        return true;
    }

    // Record a contiguous layer write covering [write_start, write_start + write_count).
    // Rejects gaps (write_start > cur_end), writes before start_pos, overflow, or writes
    // extending past the armed execution bucket [start_pos, start_pos + exec_count).
    bool mark_layer_written_range(uint32_t layer_idx, uint32_t write_start, uint32_t write_count) noexcept {
        if (!active || layer_idx >= layer_written_end.size() || write_count == 0u) return false;
        if (write_count > std::numeric_limits<uint32_t>::max() - write_start) return false;
        const uint32_t write_end   = write_start + write_count;
        const uint32_t cur_end     = layer_written_end[layer_idx];
        const uint32_t exec_end    = start_pos + exec_count;
        const uint32_t logical_end = start_pos + logical_count;
        if (write_start < start_pos || write_start > cur_end || write_end > exec_end) {
            return false;
        }
        const uint32_t exposed_end = std::min(write_end, logical_end);
        if (exposed_end > cur_end) {
            layer_written_end[layer_idx] = exposed_end;
        }
        return true;
    }

    // Finding 19: Refuse pending tap credit whenever a device-staged position pointer is
    // used and the effective device start cannot be verified against the tracked host start.
    bool mark_layer_written_range_verified(uint32_t layer_idx, uint32_t write_start, uint32_t write_count,
                                           bool use_device_pos, bool device_pos_verified,
                                           uint32_t verified_device_pos) noexcept {
        if (use_device_pos && (!device_pos_verified || verified_device_pos != write_start)) {
            return false;
        }
        return mark_layer_written_range(layer_idx, write_start, write_count);
    }

    bool matches_pending_step(uint32_t prod_pos, uint64_t prod_lifetime, uint64_t prod_pver,
                              uint32_t req_start, uint32_t req_count,
                              bool has_consumer_identity,
                              uint64_t consumer_step_digest) const noexcept {
        if (!active || !has_consumer_identity) return false;
        if (start_pos != prod_pos || owner_lifetime != prod_lifetime || prefix_ver != prod_pver) return false;
        if (req_start != start_pos || req_count == 0u || req_count != logical_count) return false;
        if (logical_tokens_digest == kPrefixHistoryUnknown || logical_tokens_digest != consumer_step_digest) {
            return false;
        }
        return true;
    }

    uint32_t available_end_for_layer(uint32_t layer_idx, uint32_t committed_pos,
                                     uint64_t prod_lifetime, uint64_t prod_pver,
                                     uint32_t req_start, uint32_t req_count,
                                     bool has_consumer_identity,
                                     uint64_t consumer_step_digest) const noexcept {
        if (matches_pending_step(committed_pos, prod_lifetime, prod_pver, req_start, req_count,
                                 has_consumer_identity, consumer_step_digest)) {
            if (layer_idx < layer_written_end.size()) {
                const uint32_t logical_end = start_pos + logical_count;
                return std::min(logical_end, std::max(committed_pos, layer_written_end[layer_idx]));
            }
            return committed_pos;
        }
        return committed_pos;
    }
};

// -----------------------------------------------------------------------------
// Explicit thread-safe interruption, finite-input, and descriptor-backed input
// adapters plus wake/transport helpers for the stdio serve reader loop (never
// relying on concurrent pubsync() or invalid std::filebuf* downcasts).
// -----------------------------------------------------------------------------

class InterruptibleStreamBuf : public std::streambuf {
public:
    virtual void interrupt_read() noexcept = 0;
};

// Known-finite in-memory streambuf adapter for callers that supply finite text
// buffers without blocking underflow(). Marked final with deleted copy/move so
// get-area pointers can never dangle across transfers or blocking subclasses
// (Findings 12 & 48).
class FiniteStreamBuf final : public std::streambuf {
public:
    explicit FiniteStreamBuf(std::string data = {}) : data_(std::move(data)) { reset_ptrs(); }

    FiniteStreamBuf(const FiniteStreamBuf &)            = delete;
    FiniteStreamBuf &operator=(const FiniteStreamBuf &) = delete;
    FiniteStreamBuf(FiniteStreamBuf &&)                 = delete;
    FiniteStreamBuf &operator=(FiniteStreamBuf &&)      = delete;

    void set_data(std::string data) {
        data_ = std::move(data);
        reset_ptrs();
    }

protected:
    pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which) override {
        if ((which & std::ios_base::in) == 0) return pos_type(off_type(-1));
        constexpr off_type kMaxOff = std::numeric_limits<off_type>::max();
        if (data_.size() > static_cast<size_t>(kMaxOff)) return pos_type(off_type(-1));
        const off_type len = static_cast<off_type>(data_.size());
        off_type base_pos = 0;
        if (dir == std::ios_base::beg) {
            base_pos = 0;
        } else if (dir == std::ios_base::cur) {
            base_pos = static_cast<off_type>(gptr() - eback());
        } else if (dir == std::ios_base::end) {
            base_pos = len;
        } else {
            return pos_type(off_type(-1));
        }
        // Finding 48: Guard signed addition overflow BEFORE computing base_pos + off.
        if (off < -base_pos || off > (len - base_pos)) return pos_type(off_type(-1));
        const off_type next = base_pos + off;
        char *base = data_.empty() ? nullptr : &data_[0];
        setg(base, base + next, base + len);
        return pos_type(next);
    }

    pos_type seekpos(pos_type pos, std::ios_base::openmode which) override {
        return seekoff(static_cast<off_type>(pos), std::ios_base::beg, which);
    }

private:
    void reset_ptrs() noexcept {
        char *base = data_.empty() ? nullptr : &data_[0];
        setg(base, base, base + data_.size());
    }

    std::string data_;
};

// Explicit POSIX file-descriptor streambuf adapter. Callers that want pollable
// descriptor I/O (including pipes, sockets, and FIFOs) construct this concrete
// final type so serve_session reads its fd with exact runtime type checking and
// zero undefined base-to-derived casts, draining any prefetched bytes in
// [gptr(), egptr()) exactly once before switching to ::poll + ::read on fd().
class DescriptorStreamBuf final : public std::streambuf {
public:
    explicit DescriptorStreamBuf(int fd, bool close_on_destruct = false) noexcept
        : fd_(fd), close_on_destruct_(close_on_destruct) {
        setg(buf_.data(), buf_.data(), buf_.data());
    }

    ~DescriptorStreamBuf() override {
#if !defined(_WIN32)
        if (close_on_destruct_ && fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    DescriptorStreamBuf(const DescriptorStreamBuf &)            = delete;
    DescriptorStreamBuf &operator=(const DescriptorStreamBuf &) = delete;
    DescriptorStreamBuf(DescriptorStreamBuf &&)                 = delete;
    DescriptorStreamBuf &operator=(DescriptorStreamBuf &&)      = delete;

    int fd() const noexcept { return fd_; }

    int release_fd() noexcept {
        const int out = fd_;
        fd_ = -1;
        close_on_destruct_ = false;
        return out;
    }

protected:
    int_type underflow() override {
        if (gptr() < egptr()) {
            return traits_type::to_int_type(*gptr());
        }
#if !defined(_WIN32)
        if (fd_ < 0) return traits_type::eof();
        for (;;) {
            const ssize_t n = ::read(fd_, buf_.data(), buf_.size());
            if (n < 0) {
                if (errno == EINTR) continue;
                return traits_type::eof();
            }
            if (n == 0) return traits_type::eof();
            setg(buf_.data(), buf_.data(), buf_.data() + static_cast<size_t>(n));
            return traits_type::to_int_type(*gptr());
        }
#else
        return traits_type::eof();
#endif
    }

private:
    int                   fd_                = -1;
    bool                  close_on_destruct_ = false;
    std::array<char, 4096> buf_{};
};

// Reusable communicator-identity / barrier-taint state machine (Findings 16 & 42).
// Never clears barrier_acct_tainted solely from generation/capacity changes on an
// unverified lifetime, and declines graph reuse when immutable lifetime cannot be
// established.
struct CommIdentityTrackState {
    uint64_t uid                   = 0u;
    uint64_t comm_gen              = 0u;
    size_t   max_floats            = 0u;
    bool     using_tp_a2a          = false;
    bool     full_p2p              = false;
    int      root_rank             = 0;
    int      transport_code        = 0;
    const int *devices_data        = nullptr;
    std::vector<int> devices;
    uint64_t max_counters[15]      = {};
    bool     retired               = false;
    bool     barrier_acct_tainted  = false;
    bool     has_immutable_token   = false;
    uint64_t immutable_token       = 0u;
};

struct CommIdentitySample {
    uint64_t         comm_gen            = 0u;
    size_t           max_floats          = 0u;
    bool             using_tp_a2a        = false;
    bool             full_p2p            = false;
    int              root_rank           = 0;
    int              transport_code      = 0;
    const int       *devices_data        = nullptr;
    std::vector<int> devices;
    uint64_t         counters[15]        = {};
    bool             has_immutable_token = false;
    uint64_t         immutable_token     = 0u;
};

inline bool comm_identity_can_reuse_graph(const CommIdentitySample &s) noexcept {
    return s.has_immutable_token && s.immutable_token != 0u;
}

inline uint64_t comm_identity_observe(CommIdentityTrackState &e, const CommIdentitySample &s,
                                      uint64_t &next_uid_counter) {
    bool regressed = false;
    for (int i = 0; i < 15; ++i) {
        if (s.counters[i] < e.max_counters[i]) {
            regressed = true;
            break;
        }
    }
    const bool new_immutable_obj =
        s.has_immutable_token && s.immutable_token != 0u &&
        (!e.has_immutable_token || e.immutable_token != s.immutable_token);
    const bool replaced =
        e.uid == 0u || e.retired || !comm_identity_can_reuse_graph(s) || new_immutable_obj ||
        e.comm_gen != s.comm_gen || e.max_floats != s.max_floats ||
        e.using_tp_a2a != s.using_tp_a2a || e.full_p2p != s.full_p2p ||
        e.root_rank != s.root_rank || e.transport_code != s.transport_code ||
        e.devices_data != s.devices_data || e.devices != s.devices || regressed;
    if (replaced) {
        e.uid = ++next_uid_counter;
        e.retired = false;
        // Finding 16: Clear barrier_acct_tainted ONLY when an immutable owner-issued
        // lifetime token proves a genuinely new communicator object (never solely from
        // generation or capacity changes on an address that may retain host rank_acct_).
        if (new_immutable_obj) {
            e.barrier_acct_tainted = false;
        }
        e.has_immutable_token = s.has_immutable_token;
        e.immutable_token     = s.immutable_token;
        e.comm_gen            = s.comm_gen;
        e.max_floats          = s.max_floats;
        e.using_tp_a2a        = s.using_tp_a2a;
        e.full_p2p            = s.full_p2p;
        e.root_rank           = s.root_rank;
        e.transport_code      = s.transport_code;
        e.devices_data        = s.devices_data;
        e.devices             = s.devices;
        for (int i = 0; i < 15; ++i) e.max_counters[i] = s.counters[i];
    } else {
        for (int i = 0; i < 15; ++i) {
            if (s.counters[i] > e.max_counters[i]) e.max_counters[i] = s.counters[i];
        }
    }
    return e.uid;
}

inline void comm_identity_retire(CommIdentityTrackState &e, const uint64_t counters[15],
                                 bool taint_barrier_acct) noexcept {
    e.retired = true;
    if (taint_barrier_acct) e.barrier_acct_tainted = true;
    if (counters != nullptr) {
        for (int i = 0; i < 15; ++i) {
            if (counters[i] > e.max_counters[i]) e.max_counters[i] = counters[i];
        }
    }
}

// Finding 16: Fail-closed communicator identity registry core that treats ANY
// allocation failure during registration or retirement conservatively as tainted
// and ineligible for graph reuse (never returning an untainted UID on OOM).
struct CommIdentityRegistryCore {
    uint64_t next_uid        = 0u;
    bool     oom_tainted     = false;
    bool     oom_retired     = false;
    std::unordered_map<const void *, CommIdentityTrackState> entries;

    uint64_t observe_key(const void *key, const CommIdentitySample &s) noexcept {
        if (key == nullptr) return 0u;
        try {
            auto &e = entries[key];
            if (oom_tainted) e.barrier_acct_tainted = true;
            if (oom_retired) e.retired = true;
            return comm_identity_observe(e, s, next_uid);
        } catch (...) {
            oom_tainted = true;
            oom_retired = true;
            return 0u;
        }
    }

    void refresh_key(const void *key, const uint64_t counters[15]) noexcept {
        if (key == nullptr || counters == nullptr) return;
        auto it = entries.find(key);
        if (it == entries.end()) return;
        for (int i = 0; i < 15; ++i) {
            if (counters[i] > it->second.max_counters[i]) {
                it->second.max_counters[i] = counters[i];
            }
        }
    }

    void retire_key(const void *key, const uint64_t counters[15], bool taint_barrier_acct) noexcept {
        if (key == nullptr) {
            oom_retired = true;
            if (taint_barrier_acct) oom_tainted = true;
            return;
        }
        try {
            auto &e = entries[key];
            comm_identity_retire(e, counters, taint_barrier_acct);
        } catch (...) {
            oom_retired = true;
            oom_tainted = true;
        }
    }

    bool is_barrier_tainted(const void *key) const noexcept {
        if (oom_tainted || key == nullptr) return true;
        auto it = entries.find(key);
        if (it == entries.end()) return true;
        return it->second.barrier_acct_tainted;
    }
};

inline uint64_t compute_graph_replay_reduction_floats(uint32_t exec_tokens, uint64_t embd_dim) noexcept {
    uint64_t out = 0u;
    if (!PerSlotDraftLayout::checked_mul(static_cast<uint64_t>(exec_tokens), embd_dim, out)) {
        return 0u;
    }
    return out;
}

enum class WakeWriteStatus : uint8_t {
    Written     = 0,  // At least one wake byte was written
    WouldBlock  = 1,  // Non-blocking pipe already has unread wake bytes
    Failed      = 2,  // Permanent write failure; reader relies on bounded poll timeout
};

// Retries a non-blocking single-byte wake write across transient EINTR signals.
// `write_fn` returns (>0) on bytes written, 0 on no progress, or (-1) with `out_errno`.
template <class WriteFn>
inline WakeWriteStatus write_wake_byte_with_retry(WriteFn &&write_fn, int eintr_code,
                                                  int eagain_code, int ewouldblock_code,
                                                  int max_retries = 8,
                                                  int *attempts_out = nullptr) noexcept {
    int attempts = 0;
    for (int i = 0; i < max_retries; ++i) {
        ++attempts;
        int err = 0;
        const int64_t rc = write_fn(err);
        if (rc > 0) {
            if (attempts_out) *attempts_out = attempts;
            return WakeWriteStatus::Written;
        }
        if (rc < 0 && err == eintr_code) {
            continue;
        }
        if (rc < 0 && (err == eagain_code || err == ewouldblock_code)) {
            if (attempts_out) *attempts_out = attempts;
            return WakeWriteStatus::WouldBlock;
        }
        if (attempts_out) *attempts_out = attempts;
        return WakeWriteStatus::Failed;
    }
    if (attempts_out) *attempts_out = attempts;
    return WakeWriteStatus::Failed;
}

enum class WinStdinTransportMode : uint8_t {
    Unsupported = 0,
    Pipe        = 1,
    Disk        = 2,
    Console     = 3,
};

// Platform-independent classifier for Win32 GetFileType values:
// FILE_TYPE_DISK=1, FILE_TYPE_CHAR=2, FILE_TYPE_PIPE=3.
inline WinStdinTransportMode classify_win_stdin_mode(bool handle_valid, uint32_t win_file_type,
                                                     bool is_console) noexcept {
    if (!handle_valid) return WinStdinTransportMode::Unsupported;
    if (win_file_type == 3u) return WinStdinTransportMode::Pipe;
    if (win_file_type == 1u) return WinStdinTransportMode::Disk;
    if (win_file_type == 2u && is_console) return WinStdinTransportMode::Console;
    return WinStdinTransportMode::Unsupported;
}

}  // namespace maya::exec
