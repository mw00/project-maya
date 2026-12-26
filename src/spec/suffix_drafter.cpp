// src/spec/suffix_drafter.cpp - see include/maya/spec/suffix_drafter.hpp.
#include "maya/spec/suffix_drafter.hpp"

#include <algorithm>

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

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)) {
    size_t cap = 1;
    while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
    max_cap_ = cap;
    // Start compact (<= 131072 slots = 4 MiB, enough for 64K tokens) and double on demand up to max_cap_.
    const size_t init_cap = std::min<size_t>(max_cap_, 131072u);
    table_.assign(init_cap, Slot{});
    mask_ = init_cap - 1;
    hist_.reserve(std::min<size_t>(capacity_tokens, 65536u));
}

void SuffixDrafter::grow_table() {
    const size_t next_cap = std::min(max_cap_, table_.size() * 2);
    if (next_cap <= table_.size()) return;
    std::vector<Slot> next(next_cap, Slot{});
    const size_t nmask = next_cap - 1;
    for (const Slot& s : table_) {
        if (s.key == 0) continue;
        for (size_t i = s.key & nmask;; i = (i + 1) & nmask) {
            if (next[i].key == 0) {
                next[i] = s;
                break;
            }
        }
    }
    table_.swap(next);
    mask_ = nmask;
}

void SuffixDrafter::reset() {
    hist_.clear();
    const size_t init_cap = std::min<size_t>(max_cap_, 131072u);
    if (table_.size() > init_cap) {
        std::vector<Slot>(init_cap, Slot{}).swap(table_);
        mask_ = init_cap - 1;
        used_ = 0;
    } else if (used_ > 0) {
        std::fill(table_.begin(), table_.end(), Slot{});
        used_ = 0;
    }
    if (hist_.capacity() > 131072u) {
        std::vector<int32_t>().swap(hist_);
        hist_.reserve(std::min<size_t>(max_cap_ / 2, 65536u));
    }
    last_match_ = 0;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    if (insert && used_ * 2 >= table_.size() && table_.size() < max_cap_) grow_table();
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
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        Slot* s = find_slot(key_at(end), true);
        if (s == nullptr) continue;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t) end;
        if (s->n < WAYS) ++s->n;
    }
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const Slot* s = find_slot(key_at(cur), false);
    if (s == nullptr) return 0;
    size_t best_end = 0;
    int best_len = 0;
    for (int w = 0; w < s->n; ++w) {
        const size_t p = s->pos[w];
        if (p >= cur) continue;                             // the current suffix itself
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
        if (len > best_len) { best_len = len; best_end = p; }   // most recent first, so ties keep the newer
    }
    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

int SuffixDrafter::recent(int32_t* out, int max_n) const {
    if (out == nullptr || max_n <= 0) return 0;
    const size_t n = std::min<size_t>(hist_.size(), (size_t) max_n);
    for (size_t i = 0; i < n; ++i) out[i] = hist_[hist_.size() - n + i];
    return (int) n;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out, int& match_len) const {
    match_len = 0;
    const size_t nh = hist_.size();
    const size_t tot = nh + (size_t) std::max(0, n_extra);
    if (nh < 4 || n_extra <= 0 || tot < 4 || max_k <= 0) return 0;
    auto at = [&](size_t idx) -> int32_t { return idx < nh ? hist_[idx] : extra[idx - nh]; };
    const size_t cur = tot - 1;
    const uint64_t a = (uint32_t) at(cur - 2), b = (uint32_t) at(cur - 1), c = (uint32_t) at(cur);
    const uint64_t key = mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    const Slot* s = nullptr;
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        if (table_[i].key == key) { s = &table_[i]; break; }
        if (table_[i].key == 0) break;
    }
    if (s == nullptr) return 0;
    size_t best_end = 0;
    int best_len = 0;
    for (int w = 0; w < s->n; ++w) {
        const size_t p = s->pos[w];
        if (p + 1 >= nh) continue;
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - len] == at(cur - len)) ++len;
        if (len > best_len) { best_len = len; best_end = p; }
    }
    if (best_len < min_match_) return 0;
    match_len = best_len;
    int k = 0;
    for (size_t q = best_end + 1; q < nh && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

}  // namespace maya::spec
