// src/spec/global_lookup.cpp - see include/maya/spec/global_lookup.hpp.
#include "maya/spec/global_lookup.hpp"

#include <algorithm>
#include <cstdlib>
#include <memory>

namespace maya::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

GlobalLookupRing::GlobalLookupRing(size_t capacity_tokens, int min_match, int max_match)
    : cap_(std::max<size_t>(capacity_tokens, 8)), min_match_(std::max(4, min_match)),
      max_match_(std::max(min_match_, max_match)) {
    ring_.assign(cap_, Entry{});
    size_t slots = 1;
    while (slots < cap_ * 2) slots <<= 1;
    table_.assign(slots, Slot{});
    mask_ = slots - 1;
}

uint64_t GlobalLookupRing::rebuilds() const {
    std::lock_guard<std::mutex> lk(mu_);
    return rebuilds_;
}

size_t GlobalLookupRing::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return (size_t) std::min<uint64_t>(next_pos_, cap_);
}

void GlobalLookupRing::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    std::fill(ring_.begin(), ring_.end(), Entry{});
    std::fill(table_.begin(), table_.end(), Slot{});
    next_pos_ = 0;
    used_ = 0;
    rebuilds_ = 0;
    hits_.store(0, std::memory_order_relaxed);
    offered_.store(0, std::memory_order_relaxed);
}

uint64_t GlobalLookupRing::key_at(uint64_t end) const {
    const uint64_t a = (uint32_t) entry(end - 3).tok, b = (uint32_t) entry(end - 2).tok;
    const uint64_t c = (uint32_t) entry(end - 1).tok, d = (uint32_t) entry(end).tok;
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1) ^ mix(d)) | 1ull;
}

GlobalLookupRing::Slot* GlobalLookupRing::find_slot(uint64_t key, bool insert) {
    // 75% load, not 50%: after a wrap the steady-state load is the ring's distinct-key count over
    // a 2x table (at most cap over cap*2 = 50%), so a 50% trigger refires every few inserts - a
    // full table rebuild on nearly every appended token (measured ~550 us/token). Rebuilding is
    // for clearing wrapped-out stale keys; 75% leaves that its whole second half of headroom.
    if (insert && !rebuilding_ && used_ * 4 >= table_.size() * 3) rebuild_table();
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            ++used_;
            return &s;
        }
    }
    return nullptr;
}

void GlobalLookupRing::rebuild_table() {
    rebuilding_ = true;
    ++rebuilds_;
    std::fill(table_.begin(), table_.end(), Slot{});
    used_ = 0;
    const uint64_t start = lo() + 3;   // (a key ends at p and reads p-3..p; skip wrapped-in stale slots)
    for (uint64_t p = start; p < next_pos_; ++p) {
        Slot* s = find_slot(key_at(p), true);
        if (s == nullptr) continue;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = p;
        if (s->n < WAYS) ++s->n;
    }
    rebuilding_ = false;
}

void GlobalLookupRing::add_index(uint64_t pos) {
    if (pos + 1 < 4) return;
    Slot* s = find_slot(key_at(pos), true);
    if (s == nullptr) return;
    for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
    s->pos[0] = pos;
    if (s->n < WAYS) ++s->n;
}

void GlobalLookupRing::append(const int32_t* tokens, size_t n, uint64_t owner) {
    if (tokens == nullptr || n == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < n; ++i) {
        const uint64_t pos = next_pos_;
        ring_[(size_t) (pos % cap_)] = Entry{tokens[i], owner};
        ++next_pos_;
        add_index(pos);
    }
}

int GlobalLookupRing::propose(const int32_t* suffix, int suffix_n, int max_k, uint64_t owner, int32_t* out,
                              int* match_len) {
    if (match_len != nullptr) *match_len = 0;
    if (suffix == nullptr || out == nullptr || suffix_n < min_match_ || max_k <= 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    if (next_pos_ < (uint64_t) min_match_) return 0;
    const int m = min_match_;
    // The table key is the last 4 tokens; a longer min_match still starts there and extends backwards below.
    const uint64_t a = (uint32_t) suffix[suffix_n - 4], b = (uint32_t) suffix[suffix_n - 3];
    const uint64_t c = (uint32_t) suffix[suffix_n - 2], d = (uint32_t) suffix[suffix_n - 1];
    const uint64_t key = mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1) ^ mix(d)) | 1ull;
    const Slot* s = find_slot(key, false);
    if (s == nullptr) return 0;
    int best_len = 0, best_cont = 0;
    uint64_t best_p = 0;
    const uint64_t lo_pos = lo();
    for (int w = 0; w < s->n; ++w) {
        const uint64_t p = s->pos[w];
        if (p >= next_pos_ || p < lo_pos) continue;
        const uint64_t own = entry(p).owner;
        if (own == owner) continue;   // the current request's own history: the per-request drafter has it
        int len = 0;
        while (len < max_match_ && len < suffix_n && p >= (uint64_t) len + lo_pos &&
               entry(p - (uint64_t) len).owner == own && entry(p - (uint64_t) len).tok == suffix[suffix_n - 1 - len])
            ++len;
        if (len < m || len < 4) continue;
        // continuation after p, staying inside this owner's segment
        int cont = 0;
        for (uint64_t q = p + 1; q < next_pos_ && cont < max_k && entry(q).owner == own; ++q, ++cont) {
        }
        if (cont == 0) continue;
        if (len > best_len || (len == best_len && cont > best_cont)) {
            best_len = len;
            best_p = p;
            best_cont = cont;
        }
    }
    if (best_len < m) return 0;
    const uint64_t own = entry(best_p).owner;
    int k = 0;
    for (uint64_t q = best_p + 1; q < next_pos_ && k < max_k && entry(q).owner == own; ++q) out[k++] = entry(q).tok;
    if (match_len != nullptr) *match_len = best_len;
    hits_.fetch_add(1, std::memory_order_relaxed);
    offered_.fetch_add(k, std::memory_order_relaxed);
    return k;
}

bool global_lookup_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_DS4_GLOBAL_LOOKUP");
        if (e == nullptr) e = std::getenv("DS4_GLOBAL_LOOKUP");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

GlobalLookupRing& global_lookup_ring() {
    static GlobalLookupRing ring([] {
        size_t cap = 65536;
        if (const char* e = std::getenv("MAYA_DS4_LOOKUP_RING_TOKENS")) {
            long long v = std::atoll(e);
            if (v >= 1024 && v <= (1ll << 20)) cap = (size_t) v;
        }
        return cap;
    }());
    return ring;
}

}  // namespace maya::spec
