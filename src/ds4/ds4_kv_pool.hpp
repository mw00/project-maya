// src/ds4/ds4_kv_pool.hpp - shared VMM KV chunk pool.
//
// Logical lease state machine: a shared token budget (MAYA_DS4_KV_POOL_TOKENS) split into
// fixed granules (chunk_tokens). Slots hold leases; a lease grows on demand, idle leases
// shrink to one granule, and a prefill lease may be preempted back to one granule.
// The physical VMM chunk backend lives in ds4_kv_pool_vmm.hpp; this module is pure CPU and
// is unit-tested without a GPU (tests/ds4_kv_pool_test.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace maya::ds4::kvpool {

struct Lease {
    int id = -1;
    uint64_t tokens = 0;   // granted logical tokens (multiple of granule)
    uint64_t chunks = 0;   // granules currently owned
    bool busy = false;     // a step/prefill window in flight
    bool prefill = false;  // prefill/admission phase (the only preemptable state)
    uint64_t tick = 0;     // LRU stamp (last touch)
};

struct Metrics {
    uint64_t total_chunks = 0, used_chunks = 0, free_chunks = 0;
    uint64_t grows = 0, shrinks = 0, preemptions = 0, pressure_events = 0, aborts = 0, leases = 0;
};

class Pool {
  public:
    Pool() = default;
    Pool(uint64_t total_tokens, uint64_t granule_tokens) { (void) init(total_tokens, granule_tokens); }

    bool init(uint64_t total_tokens, uint64_t granule_tokens) {
        if (granule_tokens == 0 || total_tokens < granule_tokens) return false;
        granule_ = granule_tokens;
        total_chunks_ = total_tokens / granule_tokens;
        free_chunks_ = total_chunks_;
        used_chunks_ = 0;
        leases_.clear();
        next_id_ = 0;
        tick_ = 0;
        grows_ = shrinks_ = preemptions_ = pressure_events_ = aborts_ = 0;
        inited_ = true;
        return true;
    }

    bool inited() const { return inited_; }
    uint64_t granule_tokens() const { return granule_; }
    uint64_t total_chunks() const { return total_chunks_; }
    uint64_t free_chunks() const { return free_chunks_; }
    uint64_t used_chunks() const { return used_chunks_; }
    const std::vector<Lease>& leases() const { return leases_; }

    Metrics metrics() const {
        Metrics m;
        m.total_chunks = total_chunks_;
        m.used_chunks = used_chunks_;
        m.free_chunks = free_chunks_;
        m.grows = grows_;
        m.shrinks = shrinks_;
        m.preemptions = preemptions_;
        m.pressure_events = pressure_events_;
        m.aborts = aborts_;
        m.leases = leases_.size();
        return m;
    }

    Lease* find(int id) {
        for (Lease& l : leases_)
            if (l.id == id) return &l;
        return nullptr;
    }
    const Lease* find(int id) const {
        for (const Lease& l : leases_)
            if (l.id == id) return &l;
        return nullptr;
    }

    // A new slot: at least one granule. Returns the lease id or -1 when the budget cannot hold it.
    int create(uint64_t initial_tokens, bool prefill = false) {
        if (!inited_) return -1;
        const uint64_t want = chunks_for(initial_tokens);
        if (want > free_chunks_) {
            pressure_events_++;
            return -1;
        }
        Lease l;
        l.id = next_id_++;
        l.tokens = std::max(initial_tokens, want * granule_);
        l.chunks = want;
        l.prefill = prefill;
        l.tick = ++tick_;
        free_chunks_ -= want;
        used_chunks_ += want;
        leases_.push_back(l);
        return l.id;
    }

    // Grow `id` to cover need_tokens. First tries free granules, then shrinks idle leases,
    // then preempts busy prefill leases (LRU; never an already-decoding lease). `false` means
    // the caller must queue or answer 503 kv_pool_full.
    bool ensure(int id, uint64_t need_tokens) {
        Lease* l = find(id);
        if (l == nullptr) return false;
        l->tick = ++tick_;
        const uint64_t want = chunks_for(need_tokens);
        if (want <= l->chunks) {
            if (need_tokens > l->tokens) l->tokens = need_tokens;
            return true;
        }
        if (want > total_chunks_) {
            pressure_events_++;
            return false;
        }
        const uint64_t need = want - l->chunks;
        if (free_chunks_ >= need) {
            grant(*l, want, need_tokens);
            return true;
        }
        pressure_events_++;
        reclaim_idle(need);
        if (free_chunks_ >= need) {
            grant(*l, want, need_tokens);
            return true;
        }
        // Only in-flight prefill requests may be preempted; decoding sessions stay.
        std::vector<Lease*> victims;
        for (Lease& v : leases_)
            if (v.id != id && v.busy && v.prefill && v.chunks > 1) victims.push_back(&v);
        std::sort(victims.begin(), victims.end(), [](const Lease* a, const Lease* b) { return a->tick < b->tick; });
        for (Lease* v : victims) {
            const uint64_t give = v->chunks - 1;
            v->chunks = 1;
            v->tokens = granule_;
            used_chunks_ -= give;
            free_chunks_ += give;
            preemptions_++;
            if (free_chunks_ >= need) break;
        }
        if (free_chunks_ >= need) {
            grant(*l, want, need_tokens);
            return true;
        }
        return false;
    }

    // Reclaim idle leases' extra granules, least recently touched first, until `need_chunks` are free
    // or no idle lease has more than one granule left. Returns the granules freed. This is the
    // pressure-driven shrink: an idle slot keeps its cached conversation until the pool actually
    // needs the room (so a repeated prompt still finds its prefix in KV).  this reclaims a lease to
    // a single granule (its cached conversation is dropped); reclaiming only part of a lease is a
    // later refinement.
    uint64_t reclaim_idle(uint64_t need_chunks) {
        uint64_t freed = 0;
        std::vector<Lease*> idle;
        for (Lease& l : leases_)
            if (!l.busy && l.chunks > 1) idle.push_back(&l);
        std::sort(idle.begin(), idle.end(), [](const Lease* a, const Lease* b) { return a->tick < b->tick; });
        for (Lease* l : idle) {
            const uint64_t give = l->chunks - 1;
            l->chunks = 1;
            l->tokens = granule_;
            used_chunks_ -= give;
            free_chunks_ += give;
            freed += give;
            shrinks_++;
            if (freed >= need_chunks) break;
        }
        return freed;
    }

    // Shrink every idle lease to one granule. Returns the granules freed.  The engine shrinks
    // through reclaim_idle() when the pool is under pressure, and through this when the card
    // itself runs out (kv_pool_ensure's remap retry); tests/ds4_kv_pool_test.cpp checks the
    // shrink arithmetic with it too.
    uint64_t shrink_idle() {
        uint64_t freed = 0;
        for (Lease& l : leases_) {
            if (l.busy || l.chunks <= 1) continue;
            const uint64_t give = l.chunks - 1;
            l.chunks = 1;
            l.tokens = granule_;
            used_chunks_ -= give;
            free_chunks_ += give;
            freed += give;
            shrinks_++;
        }
        return freed;
    }

    void release(int id) {
        for (size_t i = 0; i < leases_.size(); ++i)
            if (leases_[i].id == id) {
                free_chunks_ += leases_[i].chunks;
                used_chunks_ -= leases_[i].chunks;
                leases_.erase(leases_.begin() + (long) i);
                return;
            }
    }

    void set_busy(int id, bool busy) {
        if (Lease* l = find(id)) l->busy = busy;
    }
    void set_prefill(int id, bool prefill) {
        if (Lease* l = find(id)) l->prefill = prefill;
    }

    void add_abort() { aborts_++; }

  private:
    uint64_t chunks_for(uint64_t tokens) const { return std::max<uint64_t>(1, (tokens + granule_ - 1) / granule_); }
    void grant(Lease& l, uint64_t want, uint64_t need_tokens) {
        const uint64_t need = want - l.chunks;
        l.chunks = want;
        l.tokens = std::max(need_tokens, want * granule_);
        used_chunks_ += need;
        free_chunks_ -= need;
        grows_++;
    }

    bool inited_ = false;
    uint64_t granule_ = 0, total_chunks_ = 0, free_chunks_ = 0, used_chunks_ = 0;
    int next_id_ = 0;
    uint64_t tick_ = 0;
    uint64_t grows_ = 0, shrinks_ = 0, preemptions_ = 0, pressure_events_ = 0, aborts_ = 0;
    std::vector<Lease> leases_;
};

}  // namespace maya::ds4::kvpool
