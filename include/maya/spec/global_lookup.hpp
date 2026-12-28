// include/maya/spec/global_lookup.hpp - process-wide bounded n-gram ring for lookup drafts.
//
// The per-request SuffixDrafter indexes the current conversation only.  This ring keeps a bounded window of recently
// committed tokens (prompt + accepted output) of the process's requests, each token tagged with its request id, and
// proposes a continuation when the current request's own lookup has no >= min_match (default 4) match.  The main
// model verifies every proposed token, so the ring only changes which drafts are tried.
//
// Default off (MAYA_DS4_GLOBAL_LOOKUP=0): the ring must be opted into (multi-tenant timing side channel).  Capacity is
// bounded; updates and lookups are serialized by one mutex.  The same committed token sequence yields the same ring.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace maya::spec {

class GlobalLookupRing {
public:
    static constexpr int WAYS = 4;

    explicit GlobalLookupRing(size_t capacity_tokens = 65536, int min_match = 4, int max_match = 32);

    /// Append tokens committed by request `owner`; a change of owner starts a new segment (continuations never cross
    /// segment boundaries).  Old tokens fall out of the bounded ring.
    void append(const int32_t* tokens, size_t n, uint64_t owner);

    /// Look up a continuation for `suffix[0..suffix_n-1]` (oldest to newest; the last min_match tokens are the key).
    /// Candidates belonging to `owner` are ignored (the current request's own history is the per-request drafter's).
    /// Returns the number of tokens written to `out` (0 = no match), and stores the matched suffix length in
    /// `*match_len` when non-null.
    int propose(const int32_t* suffix, int suffix_n, int max_k, uint64_t owner, int32_t* out,
                int* match_len = nullptr);

    uint64_t new_owner() { return next_owner_.fetch_add(1, std::memory_order_relaxed); }
    size_t capacity() const { return cap_; }
    size_t size() const;
    uint64_t rebuilds() const;   // (table rebuilds since clear)
    void clear();
    long long hits() const { return hits_.load(std::memory_order_relaxed); }
    long long offered() const { return offered_.load(std::memory_order_relaxed); }

private:
    struct Entry {
        int32_t tok = 0;
        uint64_t owner = 0;
    };
    struct Slot {
        uint64_t key = 0;                 // 4-gram hash + 1 (0 = empty)
        uint64_t pos[WAYS] = {};         // logical end positions, most recent first
        uint8_t n = 0;
    };
    void add_index(uint64_t pos);
    void rebuild_table();
    Slot* find_slot(uint64_t key, bool insert);
    uint64_t key_at(uint64_t end) const;
    bool valid(uint64_t p) const { return p >= lo() && p < next_pos_; }
    uint64_t lo() const { return next_pos_ > cap_ ? next_pos_ - cap_ : 0; }
    const Entry& entry(uint64_t p) const { return ring_[(size_t) (p % cap_)]; }

    size_t cap_;
    int min_match_, max_match_;
    std::vector<Entry> ring_;
    uint64_t next_pos_ = 0;
    std::vector<Slot> table_;
    size_t mask_ = 0;
    size_t used_ = 0;
    uint64_t rebuilds_ = 0;   // (diagnostics: table rebuilds - the regression bounds this)
    bool rebuilding_ = false;
    std::atomic<long long> hits_{0}, offered_{0};
    std::atomic<uint64_t> next_owner_{1};
    mutable std::mutex mu_;
};

/// Process-wide switch/ring (MAYA_DS4_GLOBAL_LOOKUP, alias DS4_GLOBAL_LOOKUP, default off; capacity from
/// MAYA_DS4_LOOKUP_RING_TOKENS, default 65536).
bool global_lookup_enabled();
GlobalLookupRing& global_lookup_ring();

}  // namespace maya::spec
