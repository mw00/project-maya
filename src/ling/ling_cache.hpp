// src/ling/ling_cache.hpp - shared cache vocabulary for the unified KV cache.
//
// Phase 0: types and adapter boundaries only.  The live decode path still uses
// the contiguous arena (paging off) or the segmented pool (paging on); this
// header deliberately does not own KV payloads and never becomes a decode
// lookup path.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ling {
namespace cache {

// Single opt-in gate for the KV prefix-tree regression logs.  The value is
// read once, on first use, and is off unless explicitly set to a non-zero
// string.  Keeping the gate here lets both the engine and the header-only
// store agree without changing any production call signature.
inline bool cache_dbg_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("MAYA_LING_DBG_CACHE");
        return v && *v && *v != '0';
    }();
    return enabled;
}

// What a RAM snapshot carries.  The distinction matters because a paged
// snapshot owns segment refs, while a contiguous snapshot owns RAM block refs.
// kKdaOnly is a weak checkpoint: it carries no MLA ownership and is valid only
// while the same slot/epoch/segment generation is still intact.
enum class RamSnapKind : uint8_t {
    kContiguousMla = 0,
    kPagedRefs = 1,
    kKdaOnly = 2,
};

inline const char* ram_snap_kind_name(RamSnapKind k) {
    switch (k) {
        case RamSnapKind::kContiguousMla: return "contiguous";
        case RamSnapKind::kPagedRefs: return "paged";
        case RamSnapKind::kKdaOnly: return "kda-only";
    }
    return "unknown";
}

// The two execution backends.  The cache tree decides *whether* a prefix can be
// reused; the backend decides *how* it is materialized.
enum class BackendKind : uint8_t {
    kContiguousArena = 0,  // paging off: one contiguous KV arena
    kSegmentedPool = 1,    // paging on: shared/CoW segment pool
};

inline const char* backend_kind_name(BackendKind k) {
    switch (k) {
        case BackendKind::kContiguousArena: return "contiguous-arena";
        case BackendKind::kSegmentedPool: return "segmented-pool";
    }
    return "unknown";
}

// Logical ownership of paging segments for one prefix node.
//
// [gpu][layer][logical_segment] -> physical segment id.  KDA layers keep an
// empty inner vector.  refs_held mirrors the number of add_ref() calls owned by
// this node and is only a sanity/debug counter; release remains the Model's
// responsibility because only it can lock the segment pool correctly.
struct PagingRefSet {
    std::vector<std::vector<std::vector<int>>> seg;
    size_t refs_held = 0;

    bool empty() const { return refs_held == 0; }

    void clear() {
        seg.clear();
        refs_held = 0;
    }
};

// Metadata-only node in the logical prefix tree.  Payload ownership stays with
// RamSnap / disk checkpoints; this struct is safe to copy and cheap to scan.
struct PrefixNode {
    uint64_t prefix_hash = 0;  // cumulative tokens + pictures at this boundary
    size_t n_tokens = 0;
    RamSnapKind kind = RamSnapKind::kContiguousMla;
    uint64_t used = 0;         // LRU clock
    uint32_t refs = 0;         // logical references to this node
};

// A lookup answer is intentionally backend-neutral: the caller gets a prefix
// length and the node kind, then asks the appropriate adapter to import it.
struct PrefixMatch {
    size_t n_tokens = 0;
    uint64_t prefix_hash = 0;
    RamSnapKind kind = RamSnapKind::kContiguousMla;
    bool found = false;
};

// Backend adapter contract.  Implementations live with the engine; this header
// only fixes the boundary so the cache tree and both backends can share one
// lookup result.
class CacheBackendAdapter {
public:
    virtual ~CacheBackendAdapter() = default;
    virtual BackendKind kind() const = 0;
    virtual size_t resident_bytes() const = 0;
};

// Phase 0 placeholder for the future tree index.  It is metadata-only: no KV
// payload, no decode lookup.  Keeping it here makes the later Phase 1 move of
// `ram_snaps`/`share_snaps` a mechanical refactor rather than an interface
// redesign.
class PrefixTreeCache {
public:
    void clear() { nodes_.clear(); }
    bool empty() const { return nodes_.empty(); }
    size_t size() const { return nodes_.size(); }

    void insert(const PrefixNode& node) { nodes_.push_back(node); }

    // Longest prefix not exceeding `n_tokens`.  This is a linear scan by design:
    // the cache is small (tens of snapshots), and decode never calls it.
    PrefixMatch lookup(size_t n_tokens) const {
        PrefixMatch best;
        for (const auto& n : nodes_) {
            if (n.n_tokens > n_tokens || n.n_tokens <= best.n_tokens) continue;
            best.found = true;
            best.n_tokens = n.n_tokens;
            best.prefix_hash = n.prefix_hash;
            best.kind = n.kind;
        }
        return best;
    }

private:
    std::vector<PrefixNode> nodes_;
};

}  // namespace cache
}  // namespace ling
