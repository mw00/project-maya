// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// parallel_batch.cpp - focused H25 multi-slot --parallel N orchestration,
// BatchThreadPool, #2199 DS4 ParLookupGate, and #2241 NemoChonk JSON lookup.
#include "parallel_batch.h"
#include "state_tx_guards.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace maya::exec {

namespace {

bool checked_mul_size(size_t a, size_t b, size_t &out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > (std::numeric_limits<size_t>::max() / b)) return false;
    out = a * b;
    return true;
}

uint64_t hash_canonical_physical_slots(std::vector<uint32_t> slots) noexcept {
    std::sort(slots.begin(), slots.end());
    uint64_t h = 1469598103934665603ull;
    constexpr uint64_t kPrime = 1099511628211ull;
    h ^= static_cast<uint64_t>(slots.size());
    h *= kPrime;
    for (uint32_t s : slots) {
        h ^= static_cast<uint64_t>(s) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= kPrime;
    }
    return h;
}

std::atomic<uint64_t> g_next_owner_lifetime_token{1u};

LocalUnusableOwnerTable &global_unusable_table() {
    static LocalUnusableOwnerTable tbl;
    return tbl;
}

void append_cstr(char *buf, size_t cap, size_t &len, const char *s) noexcept {
    if (!buf || cap == 0u || !s) return;
    while (len + 1u < cap && *s != '\0') {
        buf[len++] = *s++;
    }
    buf[len] = '\0';
}

void append_exception_ptr_text(char *buf, size_t cap, size_t &len, const std::exception_ptr &ep) noexcept {
    if (!ep) return;
    try {
        std::rethrow_exception(ep);
    } catch (const std::exception &ex) {
        const char *w = ex.what();
        append_cstr(buf, cap, len, (w && *w) ? w : "unknown error");
    } catch (...) {
        append_cstr(buf, cap, len, "non-standard exception");
    }
}

uint8_t outcome_severity(BatchCancelSlotOutcome o) noexcept {
    return static_cast<uint8_t>(o);
}

// Finding 09: Reconcile one touched owner against the entire report vector AND its saved
// pre-batch length with ZERO heap allocations. Returns true ONLY when final_selection_restored
// is true, the owner appears with one consistent (non-contradictory) outcome, and that outcome
// is either Untouched (pos_before == 0 or saved_len) or RolledBack with pos_before == saved_len.
// Invalidated, Unresolved, absent, contradictory, and position-mismatched owners return false.
bool reconcile_slot_against_reports(uint32_t slot, int64_t saved_len, bool final_selection_restored,
                                    const std::vector<BatchCancelSlotReport> &reports) noexcept {
    if (!final_selection_restored || saved_len < 0) return false;
    bool                   found = false;
    BatchCancelSlotOutcome out   = BatchCancelSlotOutcome::Unresolved;
    uint32_t               pos   = 0u;
    for (const auto &r : reports) {
        if (r.slot == slot) {
            if (!found) {
                found = true;
                out   = r.outcome;
                pos   = r.pos_before;
            } else if (r.outcome != out || r.pos_before != pos) {
                return false;
            }
        }
    }
    if (!found) return false;
    if (out == BatchCancelSlotOutcome::Untouched) {
        return (pos == 0u || static_cast<int64_t>(pos) == saved_len);
    }
    if (out == BatchCancelSlotOutcome::RolledBack) {
        return static_cast<int64_t>(pos) == saved_len;
    }
    return false;
}

void merge_slot_reports_noalloc(std::vector<BatchCancelSlotReport> &dst,
                                const std::vector<BatchCancelSlotReport> &incoming) noexcept {
    for (const auto &inc : incoming) {
        bool found = false;
        for (auto &cur : dst) {
            if (cur.slot == inc.slot) {
                if (outcome_severity(inc.outcome) > outcome_severity(cur.outcome)) {
                    cur.outcome = inc.outcome;
                }
                if (cur.pos_before == 0u && inc.pos_before != 0u) {
                    cur.pos_before = inc.pos_before;
                }
                found = true;
                break;
            }
        }
        if (!found && dst.size() < dst.capacity()) {
            dst.push_back(inc);
        }
    }
}

const char *recovery_suffix_cstr(bool len_failed, bool any_inv_failed, bool all_fb_quarantined) noexcept {
    if (any_inv_failed) {
        if (all_fb_quarantined) {
            return len_failed ? " (owner rollback/invalidation failed; quarantined)"
                              : " (owner invalidation failed; quarantined)";
        }
        return len_failed
                   ? " (owner state unresolved: length rollback, invalidation, and quarantine unavailable or failed)"
                   : " (owner state unresolved: invalidation and quarantine unavailable or failed)";
    }
    if (len_failed) {
        return " (owner length rollback failed; invalidated)";
    }
    return "";
}

// Finding 40: Pre-extracted C++17 unordered_set node pool so mirroring unresolved
// slots into a legacy std::unordered_set on unwind performs ZERO heap allocations.
template <typename KeyT>
class PreallocUnorderedSetNodes {
public:
    using SetT  = std::unordered_set<KeyT>;
    using NodeT = typename SetT::node_type;

    void prepare(SetT *target, const std::vector<KeyT> &candidates) {
        target_ = target;
        nodes_.clear();
        if (!target_ || candidates.empty()) return;
        SetT staging;
        staging.reserve(candidates.size());
        for (KeyT k : candidates) {
            if (target_->count(k) == 0u) {
                staging.insert(k);
            }
        }
        if (staging.empty()) return;
        // Pre-size target bucket array with headroom so insert(node_type&&) never rehashes.
        target_->reserve(target_->size() + staging.size() + 2u);
        nodes_.reserve(staging.size());
        while (!staging.empty()) {
            const KeyT k = *staging.begin();
            nodes_.emplace_back(k, staging.extract(staging.begin()));
        }
    }

    bool insert_noalloc(KeyT key) noexcept {
        if (!target_) return false;
        if (target_->count(key) > 0u) return true;
        for (auto &entry : nodes_) {
            if (entry.first == key && !entry.second.empty()) {
                NodeT nh = std::move(entry.second);
                (void) target_->insert(std::move(nh));
                return true;
            }
        }
        return false;
    }

private:
    SetT                                  *target_ = nullptr;
    std::vector<std::pair<KeyT, NodeT>>    nodes_;
};

class ScopedOwnerPin {
public:
    ScopedOwnerPin() noexcept = default;
    ~ScopedOwnerPin() { release(); }

    ScopedOwnerPin(const ScopedOwnerPin &)            = delete;
    ScopedOwnerPin &operator=(const ScopedOwnerPin &) = delete;

    bool acquire(uint64_t token, const void *key) noexcept {
        release();
        if (token != 0u) {
            if (!pin_local_unusable_owner_token(token)) return false;
            token_  = token;
            pinned_ = true;
            return true;
        }
        if (key != nullptr) {
            if (!pin_local_unusable_owner(key)) return false;
            key_    = key;
            pinned_ = true;
            return true;
        }
        return true;
    }

    void release() noexcept {
        if (!pinned_) return;
        if (token_ != 0u) {
            unpin_local_unusable_owner_token(token_);
        } else if (key_ != nullptr) {
            unpin_local_unusable_owner(key_);
        }
        token_  = 0u;
        key_    = nullptr;
        pinned_ = false;
    }

private:
    uint64_t    token_  = 0u;
    const void *key_    = nullptr;
    bool        pinned_ = false;
};

}  // namespace

bool LocalUnusableOwnerTable::ensure_reserved(uint64_t token, const void *key) noexcept {
    if (token == 0u && key == nullptr) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto &r : inline_owners_) {
        if (matches(r, token, key)) return true;
    }
    for (const auto &r : extra_owners_) {
        if (matches(r, token, key)) return true;
    }
    for (auto &r : inline_owners_) {
        if (!r.used) {
            r.token     = token;
            r.key       = (token != 0u) ? nullptr : key;
            r.slots.clear_all();
            r.pin_count = 0u;
            r.used      = true;
            return true;
        }
    }
    try {
        OwnerRecord rec{};
        rec.token     = token;
        rec.key       = (token != 0u) ? nullptr : key;
        rec.pin_count = 0u;
        rec.used      = true;
        extra_owners_.push_back(rec);
        return true;
    } catch (...) {
        return false;
    }
}

bool LocalUnusableOwnerTable::pin_owner(uint64_t token, const void *key) noexcept {
    if (token == 0u && key == nullptr) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto &r : inline_owners_) {
        if (matches(r, token, key)) {
            ++r.pin_count;
            return true;
        }
    }
    for (auto &r : extra_owners_) {
        if (matches(r, token, key)) {
            ++r.pin_count;
            return true;
        }
    }
    for (auto &r : inline_owners_) {
        if (!r.used) {
            r.token     = token;
            r.key       = (token != 0u) ? nullptr : key;
            r.slots.clear_all();
            r.pin_count = 1u;
            r.used      = true;
            return true;
        }
    }
    try {
        OwnerRecord rec{};
        rec.token     = token;
        rec.key       = (token != 0u) ? nullptr : key;
        rec.pin_count = 1u;
        rec.used      = true;
        extra_owners_.push_back(rec);
        return true;
    } catch (...) {
        return false;
    }
}

void LocalUnusableOwnerTable::unpin_owner(uint64_t token, const void *key) noexcept {
    if (token == 0u && key == nullptr) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto &r : inline_owners_) {
        if (matches(r, token, key)) {
            if (r.pin_count > 0u) --r.pin_count;
            if (r.pin_count == 0u && !r.slots.any()) r = OwnerRecord{};
            return;
        }
    }
    for (size_t i = 0; i < extra_owners_.size(); ++i) {
        if (matches(extra_owners_[i], token, key)) {
            if (extra_owners_[i].pin_count > 0u) --extra_owners_[i].pin_count;
            if (extra_owners_[i].pin_count == 0u && !extra_owners_[i].slots.any()) {
                extra_owners_[i] = extra_owners_.back();
                extra_owners_.pop_back();
            }
            return;
        }
    }
}

void LocalUnusableOwnerTable::mark(uint64_t token, const void *key, int32_t slot) noexcept {
    if (token == 0u && key == nullptr) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto &r : inline_owners_) {
        if (matches(r, token, key)) {
            r.slots.mark(slot);
            return;
        }
    }
    for (auto &r : extra_owners_) {
        if (matches(r, token, key)) {
            r.slots.mark(slot);
            return;
        }
    }
    for (auto &r : inline_owners_) {
        if (!r.used) {
            r.token = token;
            r.key   = (token != 0u) ? nullptr : key;
            r.slots.clear_all();
            r.slots.mark(slot);
            r.used  = true;
            return;
        }
    }
    // Finding 09 & 40: Never evict a live unresolved owner under sustained OOM;
    // try dynamic growth only if inline storage is saturated, and fail closed on bad_alloc.
    try {
        OwnerRecord rec{};
        rec.token = token;
        rec.key   = (token != 0u) ? nullptr : key;
        rec.slots.mark(slot);
        rec.used  = true;
        extra_owners_.push_back(rec);
    } catch (...) {
        bool recorded = false;
        for (auto &t : overflow_tags_) {
            if (matches_tag(t, token, key)) {
                recorded = true;
                break;
            }
        }
        if (!recorded) {
            for (auto &t : overflow_tags_) {
                if (!t.used) {
                    t.token = token;
                    t.key   = (token != 0u) ? nullptr : key;
                    t.used  = true;
                    recorded = true;
                    break;
                }
            }
        }
        if (!recorded) overflow_untracked_ = true;
        overflow_fail_closed_ = true;
    }
}

bool LocalUnusableOwnerTable::is_unusable(uint64_t token, const void *key, int32_t slot) const noexcept {
    if (token == 0u && key == nullptr) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (overflow_fail_closed_) return true;
    for (const auto &r : inline_owners_) {
        if (matches(r, token, key)) return r.slots.test(slot);
    }
    for (const auto &r : extra_owners_) {
        if (matches(r, token, key)) return r.slots.test(slot);
    }
    return false;
}

void LocalUnusableOwnerTable::clear_slot(uint64_t token, const void *key, int32_t slot) noexcept {
    if (token == 0u && key == nullptr) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto &r : inline_owners_) {
        if (matches(r, token, key)) {
            if (slot < 0) r.slots.clear_all();
            else r.slots.clear(slot);
            if (!r.slots.any() && r.pin_count == 0u) r = OwnerRecord{};
            return;
        }
    }
    for (size_t i = 0; i < extra_owners_.size(); ++i) {
        if (matches(extra_owners_[i], token, key)) {
            if (slot < 0) extra_owners_[i].slots.clear_all();
            else extra_owners_[i].slots.clear(slot);
            if (!extra_owners_[i].slots.any() && extra_owners_[i].pin_count == 0u) {
                extra_owners_[i] = extra_owners_.back();
                extra_owners_.pop_back();
            }
            return;
        }
    }
}

void LocalUnusableOwnerTable::retire_owner(uint64_t token, const void *key) noexcept {
    if (token == 0u && key == nullptr) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto &r : inline_owners_) {
        if (matches(r, token, key)) {
            r = OwnerRecord{};
        }
    }
    for (size_t i = 0; i < extra_owners_.size();) {
        if (matches(extra_owners_[i], token, key)) {
            extra_owners_[i] = extra_owners_.back();
            extra_owners_.pop_back();
        } else {
            ++i;
        }
    }
    bool any_ovf = overflow_untracked_;
    for (auto &t : overflow_tags_) {
        if (matches_tag(t, token, key)) {
            t = OverflowTag{};
        } else if (t.used) {
            any_ovf = true;
        }
    }
    overflow_fail_closed_ = any_ovf;
}

bool LocalUnusableOwnerTable::overflow_fail_closed() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return overflow_fail_closed_;
}

uint64_t allocate_owner_lifetime_token() noexcept {
    uint64_t tok = g_next_owner_lifetime_token.fetch_add(1u, std::memory_order_relaxed);
    if (tok == 0u) tok = g_next_owner_lifetime_token.fetch_add(1u, std::memory_order_relaxed);
    return tok;
}

bool ensure_local_unusable_owner_token_reserved(uint64_t owner_token) noexcept {
    return global_unusable_table().ensure_reserved(owner_token, nullptr);
}

bool pin_local_unusable_owner_token(uint64_t owner_token) noexcept {
    return global_unusable_table().pin_owner(owner_token, nullptr);
}

void unpin_local_unusable_owner_token(uint64_t owner_token) noexcept {
    global_unusable_table().unpin_owner(owner_token, nullptr);
}

void mark_local_unusable_owner_token(uint64_t owner_token, int32_t slot) noexcept {
    global_unusable_table().mark(owner_token, nullptr, slot);
}

bool is_local_unusable_owner_token(uint64_t owner_token, int32_t slot) noexcept {
    return global_unusable_table().is_unusable(owner_token, nullptr, slot);
}

void clear_local_unusable_owner_token(uint64_t owner_token, int32_t slot) noexcept {
    global_unusable_table().clear_slot(owner_token, nullptr, slot);
}

void retire_local_unusable_owner_token(uint64_t owner_token) noexcept {
    global_unusable_table().retire_owner(owner_token, nullptr);
}

bool ensure_local_unusable_owner_reserved(const void *owner_key) noexcept {
    return global_unusable_table().ensure_reserved(0u, owner_key);
}

bool pin_local_unusable_owner(const void *owner_key) noexcept {
    return global_unusable_table().pin_owner(0u, owner_key);
}

void unpin_local_unusable_owner(const void *owner_key) noexcept {
    global_unusable_table().unpin_owner(0u, owner_key);
}

void mark_local_unusable_owner(const void *owner_key, int32_t slot) noexcept {
    global_unusable_table().mark(0u, owner_key, slot);
}

bool is_local_unusable_owner(const void *owner_key, int32_t slot) noexcept {
    return global_unusable_table().is_unusable(0u, owner_key, slot);
}

void clear_local_unusable_owner(const void *owner_key, int32_t slot) noexcept {
    global_unusable_table().clear_slot(0u, owner_key, slot);
}

void clear_all_local_unusable_owners(const void *owner_key) noexcept {
    global_unusable_table().retire_owner(0u, owner_key);
}

void retire_local_unusable_owner(const void *owner_key) noexcept {
    global_unusable_table().retire_owner(0u, owner_key);
}

ValidatedBatchDecode validate_batch_decode_items(const std::vector<BatchDecodeItem> &items, uint32_t vocab_size,
                                                 const char *caller_tag) {
    if (items.size() > kMaxBatchSlots) {
        throw std::runtime_error(std::string(caller_tag) + ": decode_batch supports at most 8 slots");
    }
    ValidatedBatchDecode out{};
    out.active_idx.reserve(items.size());
    out.physical_slots.reserve(items.size());
    uint32_t physical_mask = 0u;
    bool any_high_slot = false;
    for (size_t i = 0; i < items.size(); ++i) {
        if (!items[i].active) continue;
        if (items[i].slot >= kMaxPhysicalSlots) {
            throw std::runtime_error(std::string(caller_tag) + ": decode_batch slot >= 1024");
        }
        if (items[i].token >= vocab_size) {
            throw std::runtime_error(std::string(caller_tag) + ": decode_batch token out of range");
        }
        for (uint32_t prev_slot : out.physical_slots) {
            if (prev_slot == items[i].slot) {
                throw std::runtime_error(std::string(caller_tag) + ": decode_batch duplicate active slot");
            }
        }
        if (items[i].slot >= 32u) {
            any_high_slot = true;
        } else {
            physical_mask |= (1u << items[i].slot);
        }
        out.physical_slots.push_back(items[i].slot);
        out.active_idx.push_back(i);
        if (items[i].want_logits) out.any_want_logits = true;
        if (items[i].ablate) out.any_ablate = true;
    }
    out.uses_dense_mask = any_high_slot;
    if (any_high_slot) {
        uint32_t dense_mask = 0u;
        for (size_t bi = 0; bi < out.active_idx.size(); ++bi) {
            dense_mask |= (1u << static_cast<uint32_t>(bi));
        }
        out.active_mask = dense_mask;
    } else {
        out.active_mask = physical_mask;
    }
    out.slots_hash = hash_canonical_physical_slots(out.physical_slots);
    return out;
}

uint32_t greedy_argmax_row(const float *row, uint32_t vocab_size) {
    uint32_t best = 0u;
    float best_v = -std::numeric_limits<float>::infinity();
    for (uint32_t v = 0; v < vocab_size; ++v) {
        if (row[v] > best_v) {
            best_v = row[v];
            best = v;
        }
    }
    return best;
}

void finalize_verify_slot_result(const BatchMtpVerifyItem &item, uint32_t vocab_size,
                                 BatchMtpVerifySlotResult &sr) {
    if (item.tokens.empty()) {
        throw std::runtime_error("verify_batch_mtp: empty token list for active verify item");
    }
    if (item.tokens.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("verify_batch_mtp: token count exceeds 32-bit limit");
    }
    if (vocab_size == 0u) {
        throw std::runtime_error("verify_batch_mtp: invalid vocab_size (0)");
    }
    const uint32_t count = static_cast<uint32_t>(item.tokens.size());
    size_t expected_logits = 0u;
    if (!checked_mul_size(static_cast<size_t>(count), static_cast<size_t>(vocab_size), expected_logits)) {
        throw std::runtime_error("verify_batch_mtp: logits size overflow");
    }
    if (item.want_logits && sr.logits.size() != expected_logits) {
        throw std::runtime_error("verify_batch_mtp: callback logits size mismatch");
    }
    if (sr.argmax.empty()) {
        if (sr.logits.size() != expected_logits) {
            throw std::runtime_error("verify_batch_mtp: callback returned neither valid argmax nor valid logits");
        }
        sr.argmax.resize(count);
        for (uint32_t r = 0; r < count; ++r) {
            const float *row = sr.logits.data() + static_cast<size_t>(r) * static_cast<size_t>(vocab_size);
            sr.argmax[r] = static_cast<int32_t>(greedy_argmax_row(row, vocab_size));
        }
    }
    if (sr.argmax.size() != static_cast<size_t>(count)) {
        throw std::runtime_error("verify_batch_mtp: callback argmax cardinality mismatch");
    }
    for (uint32_t r = 0; r < count; ++r) {
        if (sr.argmax[r] < 0 || static_cast<uint32_t>(sr.argmax[r]) >= vocab_size) {
            throw std::runtime_error("verify_batch_mtp: callback returned invalid or negative argmax token");
        }
    }

    sr.proposed = count - 1u;
    uint32_t acc = 0u;
    while (acc < sr.proposed && sr.argmax[acc] == static_cast<int32_t>(item.tokens[acc + 1u])) {
        ++acc;
    }
    sr.accepted = acc;
    sr.bonus_token = static_cast<uint32_t>(sr.argmax[acc]);
    sr.emitted.clear();
    sr.emitted.reserve(acc + 1u);
    for (uint32_t j = 0; j < acc; ++j) sr.emitted.push_back(item.tokens[j + 1u]);
    sr.emitted.push_back(sr.bonus_token);
}

BatchMtpVerifyResult run_verify_batch_mtp(const std::vector<BatchMtpVerifyItem> &items, uint32_t vocab_size,
                                          bool auto_rewind, const char *caller_tag,
                                          const VerifyBatchCallbacks &cb) {
    // Full preflight of ALL entries before selecting or advancing any slot (D2 / Findings 05, 08, 09, 40).
    if (items.size() > kMaxBatchSlots) {
        throw std::runtime_error(std::string(caller_tag) + ": verify_batch_mtp supports at most 8 slots");
    }
    if (vocab_size == 0u) {
        throw std::runtime_error(std::string(caller_tag) + ": verify_batch_mtp invalid vocab_size");
    }
    auto make_untouched_reports = [&]() -> std::vector<BatchCancelSlotReport> {
        std::vector<BatchCancelSlotReport> out;
        out.reserve(items.size());
        for (const auto &it : items) {
            if (!it.active) continue;
            BatchCancelSlotReport rep{};
            rep.slot       = it.slot;
            rep.pos_before = 0u;
            rep.outcome    = BatchCancelSlotOutcome::Untouched;
            out.push_back(rep);
        }
        return out;
    };
    const q4::request_cancelled &cancel_base   = BatchCancelledException::ensure_zero_alloc_base();
    const q4::error             &recovery_base = BatchRecoveryException::ensure_zero_alloc_base();

    const bool legacy_set_only_owner =
        (cb.unusable_slots != nullptr && cb.unusable_bitmap == nullptr &&
         cb.owner_token == 0u && cb.owner_key == nullptr);
    auto is_slot_unusable = [&](uint32_t slot) noexcept -> bool {
        if (cb.unusable_bitmap != nullptr && cb.unusable_bitmap->test(static_cast<int32_t>(slot))) return true;
        if (cb.unusable_slots != nullptr && cb.unusable_slots->count(slot) > 0u) return true;
        if (cb.owner_token != 0u && is_local_unusable_owner_token(cb.owner_token, static_cast<int32_t>(slot))) {
            return true;
        }
        if (cb.owner_key != nullptr && is_local_unusable_owner(cb.owner_key, static_cast<int32_t>(slot))) return true;
        if (legacy_set_only_owner &&
            is_local_unusable_owner(static_cast<const void *>(cb.unusable_slots), static_cast<int32_t>(slot))) {
            return true;
        }
        return false;
    };
    PreallocUnorderedSetNodes<uint32_t> prealloc_set_nodes;
    // Finding 40 & 46: Zero-allocation unresolved mark used inside noexcept rollback & final binding
    // recovery. For set-only adapters, insert directly into the pre-allocated node pool FIRST and
    // retire any address-keyed shadow mark so clearing the caller's set restores usability cleanly.
    auto mark_slot_unusable_noalloc = [&](uint32_t slot) noexcept {
        if (cb.unusable_bitmap != nullptr) {
            cb.unusable_bitmap->mark(static_cast<int32_t>(slot));
        }
        if (cb.owner_token != 0u) {
            mark_local_unusable_owner_token(cb.owner_token, static_cast<int32_t>(slot));
        } else if (cb.owner_key != nullptr) {
            mark_local_unusable_owner(cb.owner_key, static_cast<int32_t>(slot));
        } else if (legacy_set_only_owner) {
            if (prealloc_set_nodes.insert_noalloc(slot)) {
                clear_local_unusable_owner(static_cast<const void *>(cb.unusable_slots), static_cast<int32_t>(slot));
            } else {
                mark_local_unusable_owner(static_cast<const void *>(cb.unusable_slots), static_cast<int32_t>(slot));
            }
        }
    };
    // Finding 40 & 46: Mirror any unresolved slots into optional legacy std::unordered_set using
    // pre-extracted C++17 node_types so unwind performs ZERO heap allocations and retires shadow marks.
    auto mirror_unusable_set_after_rollback = [&](const std::vector<BatchCancelSlotReport> &reps,
                                                  bool sel_ok, uint32_t prev_s) noexcept {
        if (cb.unusable_slots == nullptr) return;
        auto try_insert_noalloc = [&](uint32_t s) noexcept {
            if (prealloc_set_nodes.insert_noalloc(s)) {
                if (legacy_set_only_owner) {
                    clear_local_unusable_owner(static_cast<const void *>(cb.unusable_slots), static_cast<int32_t>(s));
                }
            } else if (legacy_set_only_owner) {
                mark_local_unusable_owner(static_cast<const void *>(cb.unusable_slots), static_cast<int32_t>(s));
            }
        };
        for (const auto &rep : reps) {
            if (rep.outcome == BatchCancelSlotOutcome::Unresolved || !sel_ok) {
                try_insert_noalloc(rep.slot);
            }
        }
        if (!sel_ok) {
            try_insert_noalloc(prev_s);
            try { try_insert_noalloc(cb.get_active_slot()); } catch (...) {}
        }
    };
    auto check_any_item_cancelled = [&]() {
        for (const auto &cand : items) {
            if (cand.active && cand.cancel && cand.cancel->load(std::memory_order_relaxed)) {
                throw BatchCancelledException(cancel_base, make_untouched_reports(), /*final_selection_ok=*/true);
            }
        }
    };

    std::vector<size_t> active_indices;
    std::vector<uint32_t> physical_slots;
    active_indices.reserve(items.size());
    physical_slots.reserve(items.size());
    uint32_t physical_mask = 0u;
    bool any_high_slot = false;
    bool any_auto_rewind_win = false;
    for (size_t i = 0; i < items.size(); ++i) {
        const auto &it = items[i];
        if (!it.active) continue;
        // Finding 08: Produce an explicit Untouched per-slot report on EVERY pre-mutation cancellation!
        if (it.cancel && it.cancel->load(std::memory_order_relaxed)) {
            throw BatchCancelledException(cancel_base, make_untouched_reports(), /*final_selection_ok=*/true);
        }
        if (it.tokens.empty()) {
            throw std::runtime_error(std::string(caller_tag) + ": verify_batch_mtp active entry has empty tokens");
        }
        if (it.tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error(std::string(caller_tag) + ": verify_batch_mtp token count exceeds 32-bit signed limit");
        }
        size_t prod = 0u;
        if (!checked_mul_size(it.tokens.size(), static_cast<size_t>(vocab_size), prod)) {
            throw std::runtime_error(std::string(caller_tag) + ": verify_batch_mtp logits size overflow");
        }
        if (it.slot >= kMaxPhysicalSlots) {
            throw std::runtime_error(std::string(caller_tag) + ": verify_batch_mtp slot >= 1024");
        }
        if (is_slot_unusable(it.slot)) {
            throw std::runtime_error(std::string(caller_tag) + ": verify_batch_mtp slot is unusable until reset");
        }
        for (uint32_t prev_slot : physical_slots) {
            if (prev_slot == it.slot) {
                throw std::runtime_error(std::string(caller_tag) + ": verify_batch_mtp duplicate active slot");
            }
        }
        for (uint32_t tok : it.tokens) {
            if (tok >= vocab_size) {
                throw std::runtime_error(std::string(caller_tag) + ": verify_batch_mtp token out of range");
            }
        }
        if (cb.preflight_slot) {
            try {
                cb.preflight_slot(it.slot, static_cast<uint32_t>(it.tokens.size()));
            } catch (const q4::request_cancelled &) {
                throw BatchCancelledException(make_untouched_reports(), /*final_selection_ok=*/true);
            }
            // Finding 08/21: Re-check ALL active cancel flags immediately after each preflight_slot
            // callback so cancellation stops BEFORE invoking the next slot's preflight callback!
            check_any_item_cancelled();
        }
        if (auto_rewind && it.verify_window) any_auto_rewind_win = true;
        if (it.slot >= 32u) {
            any_high_slot = true;
        } else {
            physical_mask |= (1u << it.slot);
        }
        physical_slots.push_back(it.slot);
        active_indices.push_back(i);
    }

    // Finding 08: Re-check all per-request cancel flags after preflight completes (still zero mutation!).
    check_any_item_cancelled();

    BatchMtpVerifyResult res{};
    res.slots.resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        res.slots[i].slot   = items[i].slot;
        res.slots[i].active = items[i].active;
    }
    res.active_count      = static_cast<uint32_t>(active_indices.size());
    res.uses_dense_mask   = any_high_slot;
    res.physical_slots    = physical_slots;
    res.active_slots_hash = hash_canonical_physical_slots(physical_slots);
    if (any_high_slot) {
        uint32_t dense_mask = 0u;
        for (size_t bi = 0; bi < active_indices.size(); ++bi) {
            dense_mask |= (1u << static_cast<uint32_t>(bi));
        }
        res.active_mask = dense_mask;
    } else {
        res.active_mask = physical_mask;
    }
    if (active_indices.empty()) {
        return res;
    }

    if (!cb.get_active_slot || !cb.get_ablate || !cb.select_slot || !cb.set_ablate ||
        !cb.get_position || !cb.forward_all || (any_auto_rewind_win && !cb.window_keep)) {
        throw std::runtime_error(std::string(caller_tag) + ": verify_batch_mtp missing required callbacks");
    }
    // Findings 09 & 45: Require an independently reliable owner record BEFORE mutation
    // (closing the sole throwing invalidate_slot / quarantine_slot hole and cleanly signaling
    // unequipped plugin adapters via BatchGroupUnsupportedException before any mutation).
    const bool has_reliable_owner_record =
        (cb.unusable_bitmap != nullptr || cb.unusable_slots != nullptr ||
         cb.owner_token != 0u || cb.owner_key != nullptr);
    if (!has_reliable_owner_record) {
        throw BatchGroupUnsupportedException(
            std::string(caller_tag) +
            ": verify_batch_mtp requires an independently reliable owner record (unusable_bitmap, unusable_slots, owner_token, or owner_key)");
    }
    // Finding 40: Pin the active owner reservation in LocalUnusableOwnerTable BEFORE mutation
    // through the entire unwind so a zero-position sibling reset() can NEVER clear the active
    // OwnerRecord mid-unwind!
    ScopedOwnerPin owner_pin;
    if (cb.owner_token != 0u) {
        if (!owner_pin.acquire(cb.owner_token, nullptr)) {
            throw std::runtime_error(std::string(caller_tag) + ": failed to reserve unusable-owner recovery record");
        }
    } else if (cb.owner_key != nullptr) {
        if (!owner_pin.acquire(0u, cb.owner_key)) {
            throw std::runtime_error(std::string(caller_tag) + ": failed to reserve unusable-owner recovery record");
        }
    } else if (legacy_set_only_owner) {
        if (!owner_pin.acquire(0u, static_cast<const void *>(cb.unusable_slots))) {
            throw std::runtime_error(std::string(caller_tag) + ": failed to reserve unusable-owner recovery record");
        }
    }

    const auto select_for_recovery = [&](uint32_t slot) {
        if (cb.select_slot_recovery) {
            cb.select_slot_recovery(slot);
        } else {
            cb.select_slot(slot);
        }
    };
    const uint32_t                 prev_slot   = cb.get_active_slot();
    const bool                     prev_ablate = cb.get_ablate();
    const std::atomic<bool> *const prev_cancel = cb.get_cancel_flag ? cb.get_cancel_flag() : nullptr;

    // Finding 40: Pre-extract legacy set nodes BEFORE entering the mutating loop so unwind
    // performs ZERO heap allocations! (cancel_base and recovery_base are already prewarmed above.)
    if (cb.unusable_slots != nullptr) {
        std::vector<uint32_t> set_cands = physical_slots;
        set_cands.push_back(prev_slot);
        prealloc_set_nodes.prepare(cb.unusable_slots, set_cands);
    }

    // Finding 09: Restore all three bindings (slot selection, ablation, cancellation setter)
    // independently, returning true ONLY if every present binding restored without throwing.
    auto restore_all_bindings = [&](bool use_recovery_select, std::exception_ptr *first_err_out) noexcept -> bool {
        std::exception_ptr first_err;
        bool all_ok = true;
        try {
            if (use_recovery_select) {
                select_for_recovery(prev_slot);
            } else {
                cb.select_slot(prev_slot);
            }
        } catch (...) {
            all_ok = false;
            if (!first_err) first_err = std::current_exception();
        }
        try {
            cb.set_ablate(prev_ablate);
        } catch (...) {
            all_ok = false;
            if (!first_err) first_err = std::current_exception();
        }
        if (cb.set_cancel_flag) {
            try {
                cb.set_cancel_flag(prev_cancel);
            } catch (...) {
                all_ok = false;
                if (!first_err) first_err = std::current_exception();
            }
        }
        if (first_err_out != nullptr && !(*first_err_out) && first_err) {
            *first_err_out = first_err;
        }
        return all_ok;
    };
    auto unwind_restore = make_scope_exit([&]() noexcept {
        (void) restore_all_bindings(/*use_recovery_select=*/true, nullptr);
    });

    // Finding 40: Pre-size and initialize ALL BatchCancelSlotReport entries BEFORE the first
    // selection that can mutate an owner so the noexcept rollback lambda performs ZERO heap allocation!
    std::vector<BatchCancelSlotReport> cancel_reports(active_indices.size());
    for (size_t bi = 0; bi < active_indices.size(); ++bi) {
        cancel_reports[bi].slot       = items[active_indices[bi]].slot;
        cancel_reports[bi].pos_before = 0u;
        cancel_reports[bi].outcome    = BatchCancelSlotOutcome::Untouched;
    }

    struct AdvancedRecord {
        size_t               report_idx          = 0u;
        uint32_t             slot                = 0u;
        uint32_t             pos0                = 0u;
        bool                 pos_known           = false;
        bool                 may_have_open_win   = false;
        bool                 has_pre_image       = false;
        std::vector<uint8_t> pre_image;
    };
    std::vector<AdvancedRecord> advanced;
    advanced.reserve(active_indices.size());

    auto rollback_advanced = [&](std::exception_ptr *rec_err_out) noexcept -> bool {
        if (cb.set_cancel_flag) {
            try {
                cb.set_cancel_flag(prev_cancel);
            } catch (...) {
                if (rec_err_out && !(*rec_err_out)) *rec_err_out = std::current_exception();
            }
        }
        bool any_unresolved = false;
        auto set_report = [&](size_t ridx, uint32_t pos0, BatchCancelSlotOutcome out) noexcept {
            if (ridx < cancel_reports.size()) {
                cancel_reports[ridx].pos_before = pos0;
                cancel_reports[ridx].outcome    = out;
            }
        };
        // Restore or quarantine EVERY entered owner (including in-progress selection/mutation,
        // post-write throws, earlier slots already auto-rewound, and final binding failures)
        // with ZERO heap allocations (Findings 08, 09, 40).
        for (auto it_rec = advanced.rbegin(); it_rec != advanced.rend(); ++it_rec) {
            bool recovered = false;
            if (it_rec->pos_known && it_rec->may_have_open_win && cb.window_keep) {
                try {
                    select_for_recovery(it_rec->slot);
                    if (!cb.has_open_window || cb.has_open_window()) {
                        cb.window_keep(it_rec->pos0);
                        if (cb.get_position() == it_rec->pos0) {
                            recovered = true;
                        }
                    }
                } catch (...) {
                    if (rec_err_out && !(*rec_err_out)) *rec_err_out = std::current_exception();
                    recovered = false;
                }
            }
            if (!recovered && it_rec->pos_known && it_rec->has_pre_image && cb.restore_pre_image) {
                try {
                    select_for_recovery(it_rec->slot);
                    cb.restore_pre_image(it_rec->slot, it_rec->pre_image);
                    if (cb.get_position() == it_rec->pos0) {
                        recovered = true;
                    }
                } catch (...) {
                    if (rec_err_out && !(*rec_err_out)) *rec_err_out = std::current_exception();
                    recovered = false;
                }
            }
            if (recovered) {
                set_report(it_rec->report_idx, it_rec->pos0, BatchCancelSlotOutcome::RolledBack);
            } else {
                bool invalidated = false;
                if (cb.invalidate_slot) {
                    try {
                        cb.invalidate_slot(it_rec->slot);
                        invalidated = true;
                    } catch (...) {
                        if (rec_err_out && !(*rec_err_out)) *rec_err_out = std::current_exception();
                        invalidated = false;
                    }
                }
                if (!invalidated && cb.quarantine_slot) {
                    try {
                        cb.quarantine_slot(it_rec->slot);
                        invalidated = true;
                    } catch (...) {
                        if (rec_err_out && !(*rec_err_out)) *rec_err_out = std::current_exception();
                        invalidated = false;
                    }
                }
                if (!invalidated) {
                    any_unresolved = true;
                    mark_slot_unusable_noalloc(it_rec->slot);
                }
                set_report(it_rec->report_idx, it_rec->pos_known ? it_rec->pos0 : 0u,
                           invalidated ? BatchCancelSlotOutcome::Invalidated : BatchCancelSlotOutcome::Unresolved);
            }
        }
        return any_unresolved;
    };

    auto recover_final_selection = [&](std::exception_ptr *rec_err_out) noexcept -> bool {
        std::exception_ptr bind_err;
        const bool ok = restore_all_bindings(/*use_recovery_select=*/true, &bind_err);
        if (!ok) {
            if (rec_err_out && !(*rec_err_out) && bind_err) *rec_err_out = bind_err;
            auto quarantine_or_invalidate = [&](uint32_t s) noexcept {
                bool done = false;
                if (cb.quarantine_slot) {
                    try { cb.quarantine_slot(s); done = true; } catch (...) {}
                }
                if (!done && cb.invalidate_slot) {
                    try { cb.invalidate_slot(s); } catch (...) {}
                }
                mark_slot_unusable_noalloc(s);
            };
            quarantine_or_invalidate(prev_slot);
            try {
                const uint32_t cur_s = cb.get_active_slot();
                if (cur_s != prev_slot) quarantine_or_invalidate(cur_s);
            } catch (...) {
            }
            for (const auto &rep : cancel_reports) {
                mark_slot_unusable_noalloc(rep.slot);
            }
        }
        return ok;
    };

    // Unused-lambda cleanup: error formatting above uses zero-alloc append_exception_ptr_text.
    try {
        for (size_t bi = 0; bi < active_indices.size(); ++bi) {
            const size_t i = active_indices[bi];
            const auto &it = items[i];
            auto &sr       = res.slots[i];

            // Finding 08 & 40: Re-check per-request cancellation immediately before entering each
            // slot using the prewarmed non-allocating cancellation base!
            if (it.cancel && it.cancel->load(std::memory_order_relaxed)) {
                throw q4::request_cancelled(cancel_base);
            }

            // Finding 08: Record the slot as in-progress BEFORE select_slot/set_ablate/
            // set_cancel_flag/save_pre_image so a callback that mutates before throwing
            // cancellation NEVER retains the Untouched label!
            AdvancedRecord rec{};
            rec.report_idx        = bi;
            rec.slot              = it.slot;
            rec.pos0              = 0u;
            rec.pos_known         = false;
            rec.may_have_open_win = false;
            advanced.push_back(std::move(rec));
            cancel_reports[bi].outcome = BatchCancelSlotOutcome::Unresolved;

            cb.select_slot(it.slot);
            cb.set_ablate(it.ablate);
            if (cb.set_cancel_flag) {
                // Finding 08: Bind item-specific cancel pointer when supplied, preserving
                // any outer cancellation binding when the item has no separate flag.
                cb.set_cancel_flag(it.cancel ? it.cancel : prev_cancel);
            }
            const uint32_t pos0  = cb.get_position();
            const uint32_t count = static_cast<uint32_t>(it.tokens.size());
            advanced.back().pos0      = pos0;
            advanced.back().pos_known = true;
            cancel_reports[bi].pos_before = pos0;

            if (cb.save_pre_image) {
                advanced.back().has_pre_image = cb.save_pre_image(it.slot, advanced.back().pre_image);
            }
            advanced.back().may_have_open_win = it.verify_window;

            cb.forward_all(it.tokens.data(), count, it.verify_window,
                           it.want_logits ? &sr.logits : nullptr, &sr.argmax);
            finalize_verify_slot_result(it, vocab_size, sr);
            if (auto_rewind && it.verify_window) {
                cb.window_keep(pos0 + 1u + sr.accepted);
                advanced.back().may_have_open_win = false;
            }
            sr.committed_pos = cb.get_position();
            const uint32_t expected_pos =
                (auto_rewind && it.verify_window) ? (pos0 + 1u + sr.accepted) : (pos0 + count);
            if (sr.committed_pos != expected_pos) {
                throw std::runtime_error(std::string(caller_tag) +
                                         ": verify_batch_mtp committed physical position mismatch");
            }
        }

        // Finding 09: Keep rollback guard armed THROUGH ALL THREE final bindings
        // (slot selection, ablation, AND cancellation setter)!
        std::exception_ptr restore_err;
        (void) restore_all_bindings(/*use_recovery_select=*/false, &restore_err);
        if (restore_err) {
            std::rethrow_exception(restore_err);
        }
        unwind_restore.dismiss();
    } catch (const q4::request_cancelled &) {
        std::exception_ptr rec_err;
        (void) rollback_advanced(&rec_err);
        const bool sel_ok = recover_final_selection(&rec_err);
        unwind_restore.dismiss();
        mirror_unusable_set_after_rollback(cancel_reports, sel_ok, prev_slot);
        throw BatchCancelledException(cancel_base, std::move(cancel_reports), sel_ok, rec_err);
    } catch (const std::exception &e) {
        // Finding 09 & 40: Retain BOTH primary and recovery std::exception_ptr causes plus
        // per-slot reports and final binding status with ZERO heap allocations on unwind!
        const std::exception_ptr primary_err = std::current_exception();
        std::exception_ptr rec_err;
        const bool any_unres = rollback_advanced(&rec_err);
        const bool sel_ok    = recover_final_selection(&rec_err);
        unwind_restore.dismiss();
        mirror_unusable_set_after_rollback(cancel_reports, sel_ok, prev_slot);
        if (any_unres || !sel_ok) {
            char msg_buf[512]{};
            size_t msg_len = 0u;
            const char *ew = e.what();
            append_cstr(msg_buf, sizeof(msg_buf), msg_len, (ew && *ew) ? ew : (caller_tag ? caller_tag : "verify_batch_mtp"));
            if (any_unres) {
                append_cstr(msg_buf, sizeof(msg_buf), msg_len,
                            " (owner rollback unresolved; affected slot marked unusable until reset)");
            }
            if (!sel_ok) {
                append_cstr(msg_buf, sizeof(msg_buf), msg_len, " (recovery binding restore failed");
                if (rec_err) {
                    append_cstr(msg_buf, sizeof(msg_buf), msg_len, ": ");
                    append_exception_ptr_text(msg_buf, sizeof(msg_buf), msg_len, rec_err);
                }
                append_cstr(msg_buf, sizeof(msg_buf), msg_len, "; owners marked unusable until reset)");
            }
            throw BatchRecoveryException(recovery_base, msg_buf, std::move(cancel_reports), sel_ok, primary_err, rec_err);
        }
        throw;
    } catch (...) {
        const std::exception_ptr primary_err = std::current_exception();
        std::exception_ptr rec_err;
        const bool any_unres = rollback_advanced(&rec_err);
        const bool sel_ok    = recover_final_selection(&rec_err);
        unwind_restore.dismiss();
        mirror_unusable_set_after_rollback(cancel_reports, sel_ok, prev_slot);
        if (any_unres || !sel_ok) {
            char msg_buf[512]{};
            size_t msg_len = 0u;
            append_cstr(msg_buf, sizeof(msg_buf), msg_len, caller_tag ? caller_tag : "verify_batch_mtp");
            append_cstr(msg_buf, sizeof(msg_buf), msg_len, ": verify_batch_mtp non-standard exception");
            if (any_unres) {
                append_cstr(msg_buf, sizeof(msg_buf), msg_len,
                            " (owner rollback unresolved; affected slot marked unusable until reset)");
            }
            if (!sel_ok) {
                append_cstr(msg_buf, sizeof(msg_buf), msg_len, " (recovery binding restore failed");
                if (rec_err) {
                    append_cstr(msg_buf, sizeof(msg_buf), msg_len, ": ");
                    append_exception_ptr_text(msg_buf, sizeof(msg_buf), msg_len, rec_err);
                }
                append_cstr(msg_buf, sizeof(msg_buf), msg_len, "; owners marked unusable until reset)");
            }
            throw BatchRecoveryException(recovery_base, msg_buf, std::move(cancel_reports), sel_ok, primary_err, rec_err);
        }
        throw;
    }
    return res;
}

BatchThreadPool::BatchThreadPool(size_t n_workers) {
    workers_.reserve(n_workers);
    // Finding 27: Join already-started workers if creating a later thread throws,
    // and avoid copying std::function on worker threads outside a catch block.
    try {
        for (size_t i = 0; i < n_workers; ++i) {
            workers_.emplace_back([this, i]() {
                uint64_t seen = 0;
                for (;;) {
                    const std::function<void(size_t)> *task_ptr = nullptr;
                    size_t limit = 0;
                    size_t n_w   = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_work_.wait(lk, [&]() { return stop_ || epoch_ != seen; });
                        if (stop_) return;
                        seen     = epoch_;
                        task_ptr = fn_ptr_;
                        limit    = n_tasks_;
                        n_w      = workers_.size();
                    }
                    std::exception_ptr err;
                    if (task_ptr != nullptr && *task_ptr) {
                        try {
                            for (size_t lane = i + 1u; lane < limit; lane += n_w) {
                                (*task_ptr)(lane);
                            }
                        } catch (...) {
                            err = std::current_exception();
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (err && !worker_err_) worker_err_ = err;
                        if (++done_count_ == workers_.size()) {
                            cv_done_.notify_one();
                        }
                    }
                }
            });
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
        throw;
    }
}

BatchThreadPool::~BatchThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto &t : workers_) {
        if (t.joinable()) t.join();
    }
}

void BatchThreadPool::run(size_t total_lanes, const std::function<void(size_t)> &work) {
    if (total_lanes <= 1u) {
        if (total_lanes == 1u) work(0u);
        return;
    }
    if (workers_.empty()) {
        for (size_t i = 0; i < total_lanes; ++i) work(i);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        fn_ptr_     = &work;
        n_tasks_    = total_lanes;
        done_count_ = 0;
        worker_err_ = nullptr;
        ++epoch_;
    }
    // Finding 27: Guarantee completion wait even when caller lane 0 throws so workers
    // never outlive `work` or the caller's stack frame.
    auto wait_done = make_scope_exit([&]() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return done_count_ == workers_.size(); });
        fn_ptr_ = nullptr;
    });
    cv_work_.notify_all();
    std::exception_ptr lane0_err;
    try {
        work(0u);
    } catch (...) {
        lane0_err = std::current_exception();
    }
    std::exception_ptr w_err;
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return done_count_ == workers_.size(); });
        fn_ptr_ = nullptr;
        w_err   = worker_err_;
        worker_err_ = nullptr;
    }
    wait_done.dismiss();
    if (lane0_err) std::rethrow_exception(lane0_err);
    if (w_err) std::rethrow_exception(w_err);
}

void dispatch_plugin_step_batch(const std::vector<q4::step_input> &in, const PluginBatchOps &ops,
                                uint64_t &inputs_counter) {
    if (!ops.info || ops.info->n_ctx < 0 || ops.info->n_vocab == 0u) {
        throw q4::error("step_batch: invalid backend info");
    }
    if (!ops.require_seq || !ops.get_seq_len || !ops.add_seq_len || !ops.decode_batch) {
        throw q4::error("step_batch: missing batch callbacks");
    }

    // Full preflight across all entries (including across 8-slot chunk boundaries)
    // with overflow-safe subtraction before mutating any owner (Findings 05, 08, 09, 10, 40, 46).
    // Finding 46: NEVER key persistent unusable marks on the transient &inputs_counter address;
    // consult and update ONLY caller-bound stable owner_token / owner_key / bitmap / set.
    const bool has_persistent_owner_record =
        (ops.unusable_bitmap != nullptr || ops.unusable_seqs != nullptr ||
         ops.owner_token != 0u || ops.owner_key != nullptr);
    const bool legacy_set_only_owner =
        (ops.unusable_seqs != nullptr && ops.unusable_bitmap == nullptr &&
         ops.owner_token == 0u && ops.owner_key == nullptr);
    const bool has_callback_only_recovery =
        !has_persistent_owner_record && (ops.invalidate_seq || ops.quarantine_seq);

    auto is_seq_unusable = [&](int32_t seq) noexcept -> bool {
        if (ops.unusable_bitmap != nullptr && ops.unusable_bitmap->test(seq)) return true;
        if (ops.unusable_seqs != nullptr && ops.unusable_seqs->count(seq) > 0u) return true;
        if (ops.owner_token != 0u && is_local_unusable_owner_token(ops.owner_token, seq)) return true;
        if (ops.owner_key != nullptr && is_local_unusable_owner(ops.owner_key, seq)) return true;
        if (legacy_set_only_owner &&
            is_local_unusable_owner(static_cast<const void *>(ops.unusable_seqs), seq)) {
            return true;
        }
        return false;
    };
    PreallocUnorderedSetNodes<int32_t> prealloc_set_nodes;
    auto mark_seq_unusable_noalloc = [&](int32_t seq) noexcept {
        if (ops.unusable_bitmap != nullptr) {
            ops.unusable_bitmap->mark(seq);
        }
        if (ops.owner_token != 0u) {
            mark_local_unusable_owner_token(ops.owner_token, seq);
        } else if (ops.owner_key != nullptr) {
            mark_local_unusable_owner(ops.owner_key, seq);
        }
        if (ops.unusable_seqs != nullptr) {
            if (prealloc_set_nodes.insert_noalloc(seq)) {
                if (legacy_set_only_owner) {
                    clear_local_unusable_owner(static_cast<const void *>(ops.unusable_seqs), seq);
                }
            } else if (legacy_set_only_owner) {
                mark_local_unusable_owner(static_cast<const void *>(ops.unusable_seqs), seq);
            }
        }
    };

    std::vector<const q4::step_input *> active;
    std::vector<int64_t> saved_lens;
    active.reserve(in.size());
    saved_lens.reserve(in.size());
    std::unordered_set<int32_t> seen_seqs;
    seen_seqs.reserve(in.size());
    for (const auto &s : in) {
        if (s.seq < 0 || s.logits_out == nullptr) continue;
        if (static_cast<uint32_t>(s.seq) >= kMaxPhysicalSlots) {
            throw q4::error("step_batch: slot id out of range (>= 1024)");
        }
        if (is_seq_unusable(s.seq)) {
            throw q4::error("step_batch: sequence is unusable until reset");
        }
        ops.require_seq(s.seq);
        if (!seen_seqs.insert(s.seq).second) {
            throw q4::error("step_batch: duplicate sequence in batch");
        }
        const int64_t len = ops.get_seq_len(s.seq);
        if (len < 0 || len >= ops.info->n_ctx) {
            throw q4::error("step_batch: sequence length exceeds context");
        }
        if (s.token < 0 || static_cast<uint32_t>(s.token) >= ops.info->n_vocab) {
            throw q4::error("step_batch: token id out of vocabulary range");
        }
        if (s.cvec && ops.has_steer) {
            throw q4::error("step_batch: control vector steering is unsupported on batched step");
        }
        active.push_back(&s);
        saved_lens.push_back(len);
    }
    if (active.empty()) return;

    // Findings 09, 46 & 51: Require an independent persistent owner record BEFORE mutating
    // any slot (including single-chunk, multi-chunk, and multi-GPU calls). Guaranteed
    // pre-mutation decline via BatchGroupUnsupportedException allows callers (module_backend
    // and q4_serve) to fall back to working serial execution cleanly.
    if (has_callback_only_recovery) {
        throw BatchGroupUnsupportedException(
            "step_batch: sole invalidation/quarantine callback requires an independent persistent owner record");
    }
    if (!has_persistent_owner_record) {
        throw BatchGroupUnsupportedException(
            "step_batch: grouped step dispatch requires an independent persistent owner record");
    }

    // Finding 40: Prewarm exception bases outside any noexcept/unwind boundary BEFORE
    // pinning or mutating any slot.
    const q4::request_cancelled &cancel_base   = BatchCancelledException::ensure_zero_alloc_base();
    const q4::error             &recovery_base = BatchRecoveryException::ensure_zero_alloc_base();

    // Finding 40: Pin the active owner reservation BEFORE mutation through the entire unwind,
    // failing closed on OOM before touching any slot!
    ScopedOwnerPin owner_pin;
    if (ops.owner_token != 0u) {
        if (!owner_pin.acquire(ops.owner_token, nullptr)) {
            throw q4::error("step_batch: failed to reserve unusable-owner recovery record");
        }
    } else if (ops.owner_key != nullptr) {
        if (!owner_pin.acquire(0u, ops.owner_key)) {
            throw q4::error("step_batch: failed to reserve unusable-owner recovery record");
        }
    } else if (legacy_set_only_owner) {
        if (!owner_pin.acquire(0u, static_cast<const void *>(ops.unusable_seqs))) {
            throw q4::error("step_batch: failed to reserve unusable-owner recovery record");
        }
    }

    if (ops.unusable_seqs != nullptr) {
        std::vector<int32_t> set_cands;
        set_cands.reserve(active.size());
        for (const auto *sp : active) set_cands.push_back(sp->seq);
        prealloc_set_nodes.prepare(ops.unusable_seqs, set_cands);
    }

    // Finding 40: Pre-reserve report buffers BEFORE entering any mutating try block!
    const size_t report_cap = std::max<size_t>(active.size(), kMaxBatchSlots);
    std::vector<BatchCancelSlotReport> rec_reports;
    std::vector<BatchCancelSlotReport> merged_reports;
    rec_reports.reserve(report_cap);
    merged_reports.reserve(report_cap);

    struct OwnerRecoveryOutcome {
        bool               any_invalidation_failed   = false;
        bool               all_fallbacks_quarantined = true;
        std::exception_ptr first_error;
    };
    auto invalidate_or_quarantine_list = [&](const std::vector<int32_t> &seqs,
                                             std::vector<BatchCancelSlotReport> &reports_out) noexcept
        -> OwnerRecoveryOutcome {
        OwnerRecoveryOutcome out{};
        reports_out.clear();
        for (auto it = seqs.rbegin(); it != seqs.rend(); ++it) {
            bool inv_ok = false;
            if (ops.invalidate_seq) {
                try {
                    ops.invalidate_seq(*it);
                    inv_ok = true;
                } catch (...) {
                    if (!out.first_error) out.first_error = std::current_exception();
                    inv_ok = false;
                }
            }
            BatchCancelSlotOutcome slot_out = BatchCancelSlotOutcome::Invalidated;
            if (!inv_ok) {
                out.any_invalidation_failed = true;
                bool q_ok = false;
                if (ops.quarantine_seq) {
                    try {
                        ops.quarantine_seq(*it);
                        q_ok = true;
                    } catch (...) {
                        if (!out.first_error) out.first_error = std::current_exception();
                        q_ok = false;
                    }
                }
                if (!q_ok) {
                    out.all_fallbacks_quarantined = false;
                    slot_out = BatchCancelSlotOutcome::Unresolved;
                    mark_seq_unusable_noalloc(*it);
                }
            }
            if (reports_out.size() < reports_out.capacity()) {
                reports_out.push_back(BatchCancelSlotReport{static_cast<uint32_t>(*it), 0u, slot_out});
            }
        }
        return out;
    };

    // Stage outputs across ALL chunks and publish only after every chunk completes
    // and passes exact shape validation (Findings 05 & 09).
    const size_t V = static_cast<size_t>(ops.info->n_vocab);
    std::vector<std::vector<float>> staged_logits(active.size());
    std::vector<int32_t> touched_seqs;
    touched_seqs.reserve(active.size());

    try {
        for (size_t off = 0; off < active.size(); off += kMaxBatchSlots) {
            const size_t chunk = std::min<size_t>(kMaxBatchSlots, active.size() - off);
            std::vector<BatchDecodeItem> items;
            items.reserve(chunk);
            for (size_t i = 0; i < chunk; ++i) {
                const q4::step_input &s = *active[off + i];
                BatchDecodeItem bi{};
                bi.slot        = static_cast<uint32_t>(s.seq);
                bi.token       = static_cast<uint32_t>(s.token);
                bi.active      = true;
                bi.ablate      = s.ablate && ops.has_steer;
                bi.want_logits = true;
                items.push_back(bi);
                touched_seqs.push_back(s.seq);
            }
            BatchDecodeResult res = ops.decode_batch(items);
            if (res.logits.size() != chunk) {
                throw FixedMessageError(recovery_base, "step_batch: decode_batch logits count mismatch");
            }
            for (size_t i = 0; i < chunk; ++i) {
                if (res.logits[i].size() != V) {
                    throw FixedMessageError(recovery_base, "step_batch: decode_batch logits row width mismatch");
                }
                staged_logits[off + i] = std::move(res.logits[i]);
            }
        }
    } catch (const BatchCancelledException &bce) {
        // Finding 09 & 40: Catch structured BatchCancelledException BEFORE plain
        // q4::request_cancelled! Reconcile EVERY touched owner against one complete report
        // AND saved_lens[k] (blocking Invalidated, Unresolved, absent, contradictory, and
        // position-mismatched outcomes) with ZERO heap allocations.
        for (const auto &r : bce.reports()) {
            if (r.outcome == BatchCancelSlotOutcome::Invalidated ||
                r.outcome == BatchCancelSlotOutcome::Unresolved) {
                mark_seq_unusable_noalloc(static_cast<int32_t>(r.slot));
            }
        }
        if (touched_seqs.size() > kMaxBatchSlots) {
            const OwnerRecoveryOutcome rec = invalidate_or_quarantine_list(touched_seqs, rec_reports);
            merged_reports.clear();
            for (const auto &r : bce.reports()) {
                if (merged_reports.size() < merged_reports.capacity()) {
                    merged_reports.push_back(r);
                }
            }
            merge_slot_reports_noalloc(merged_reports, rec_reports);
            for (const auto &r : merged_reports) {
                if (r.outcome == BatchCancelSlotOutcome::Invalidated ||
                    r.outcome == BatchCancelSlotOutcome::Unresolved) {
                    mark_seq_unusable_noalloc(static_cast<int32_t>(r.slot));
                }
            }
            for (size_t k = 0u; k < touched_seqs.size(); ++k) {
                const uint32_t u = static_cast<uint32_t>(touched_seqs[k]);
                if (!reconcile_slot_against_reports(u, saved_lens[k], bce.final_selection_restored(), bce.reports()) ||
                    !reconcile_slot_against_reports(u, saved_lens[k], bce.final_selection_restored(), merged_reports)) {
                    mark_seq_unusable_noalloc(touched_seqs[k]);
                }
            }
            throw BatchCancelledException(cancel_base, std::move(merged_reports),
                                          bce.final_selection_restored(),
                                          bce.recovery_cause() ? bce.recovery_cause() : rec.first_error);
        }
        for (size_t k = 0u; k < touched_seqs.size(); ++k) {
            if (!reconcile_slot_against_reports(static_cast<uint32_t>(touched_seqs[k]), saved_lens[k],
                                                bce.final_selection_restored(), bce.reports())) {
                mark_seq_unusable_noalloc(touched_seqs[k]);
            }
        }
        throw;
    } catch (const q4::request_cancelled &) {
        // Finding 09: Plain request_cancelled carries no rollback proof; isolate and mark
        // every unproved touched owner unusable before rethrowing with ZERO allocs.
        (void) invalidate_or_quarantine_list(touched_seqs, rec_reports);
        for (int32_t s : touched_seqs) {
            mark_seq_unusable_noalloc(s);
        }
        throw;
    } catch (const BatchRecoveryException &bre) {
        // Finding 09 & 40: Dedicated typed catch preserving primary_cause, recovery_cause,
        // final_selection_restored, and reconciling EVERY touched owner against one complete
        // report AND saved_lens[k] with ZERO allocs!
        for (const auto &r : bre.reports()) {
            if (r.outcome == BatchCancelSlotOutcome::Invalidated ||
                r.outcome == BatchCancelSlotOutcome::Unresolved) {
                mark_seq_unusable_noalloc(static_cast<int32_t>(r.slot));
            }
        }
        if (!ops.invalidate_seq && !ops.quarantine_seq && touched_seqs.size() <= kMaxBatchSlots) {
            for (size_t k = 0u; k < touched_seqs.size(); ++k) {
                if (!reconcile_slot_against_reports(static_cast<uint32_t>(touched_seqs[k]), saved_lens[k],
                                                    bre.final_selection_restored(), bre.reports())) {
                    mark_seq_unusable_noalloc(touched_seqs[k]);
                }
            }
            throw;
        }
        const OwnerRecoveryOutcome rec = invalidate_or_quarantine_list(touched_seqs, rec_reports);
        merged_reports.clear();
        for (const auto &r : bre.reports()) {
            if (merged_reports.size() < merged_reports.capacity()) {
                merged_reports.push_back(r);
            }
        }
        merge_slot_reports_noalloc(merged_reports, rec_reports);
        for (const auto &r : merged_reports) {
            if (r.outcome == BatchCancelSlotOutcome::Invalidated ||
                r.outcome == BatchCancelSlotOutcome::Unresolved) {
                mark_seq_unusable_noalloc(static_cast<int32_t>(r.slot));
            }
        }
        for (size_t k = 0u; k < touched_seqs.size(); ++k) {
            const uint32_t u = static_cast<uint32_t>(touched_seqs[k]);
            if (!reconcile_slot_against_reports(u, saved_lens[k], bre.final_selection_restored(), bre.reports()) ||
                !reconcile_slot_against_reports(u, saved_lens[k], bre.final_selection_restored(), merged_reports)) {
                mark_seq_unusable_noalloc(touched_seqs[k]);
            }
        }
        char msg_buf[512]{};
        size_t msg_len = 0u;
        append_cstr(msg_buf, sizeof(msg_buf), msg_len, bre.what());
        append_cstr(msg_buf, sizeof(msg_buf), msg_len,
                    recovery_suffix_cstr(false, rec.any_invalidation_failed, rec.all_fallbacks_quarantined));
        if (rec.first_error) {
            append_cstr(msg_buf, sizeof(msg_buf), msg_len, " [outer recovery: ");
            append_exception_ptr_text(msg_buf, sizeof(msg_buf), msg_len, rec.first_error);
            append_cstr(msg_buf, sizeof(msg_buf), msg_len, "]");
        }
        throw BatchRecoveryException(recovery_base, msg_buf, std::move(merged_reports), bre.final_selection_restored(),
                                     bre.primary_cause() ? bre.primary_cause() : std::current_exception(),
                                     bre.recovery_cause() ? bre.recovery_cause() : rec.first_error);
    } catch (const std::exception &e) {
        const std::exception_ptr primary_err = std::current_exception();
        const OwnerRecoveryOutcome rec = invalidate_or_quarantine_list(touched_seqs, rec_reports);
        char msg_buf[512]{};
        size_t msg_len = 0u;
        append_cstr(msg_buf, sizeof(msg_buf), msg_len, e.what());
        append_cstr(msg_buf, sizeof(msg_buf), msg_len,
                    recovery_suffix_cstr(false, rec.any_invalidation_failed, rec.all_fallbacks_quarantined));
        if (rec.any_invalidation_failed) {
            throw BatchRecoveryException(recovery_base, msg_buf, std::move(rec_reports), true, primary_err, rec.first_error);
        }
        throw FixedMessageError(recovery_base, msg_buf);
    } catch (...) {
        const std::exception_ptr primary_err = std::current_exception();
        const OwnerRecoveryOutcome rec = invalidate_or_quarantine_list(touched_seqs, rec_reports);
        if (rec.any_invalidation_failed) {
            char msg_buf[512]{};
            size_t msg_len = 0u;
            append_cstr(msg_buf, sizeof(msg_buf), msg_len, "step_batch: unknown exception");
            append_cstr(msg_buf, sizeof(msg_buf), msg_len,
                        recovery_suffix_cstr(false, rec.any_invalidation_failed, rec.all_fallbacks_quarantined));
            throw BatchRecoveryException(recovery_base, msg_buf, std::move(rec_reports), true, primary_err, rec.first_error);
        }
        throw;
    }

    // Finding 09: Commit length callbacks BEFORE moving any staged logits or updating
    // counters. Track attempted entries BEFORE invoking add_seq_len and restore exact
    // saved absolute lengths (handling callbacks that mutate before throwing) plus
    // verified quarantine fallback if invalidation fails.
    auto restore_saved_lengths = [&](size_t attempted, std::exception_ptr *err_out = nullptr) noexcept -> bool {
        bool any_failed = false;
        for (size_t j = attempted; j > 0u; --j) {
            const size_t k = j - 1u;
            const int32_t seq = active[k]->seq;
            const int64_t want = saved_lens[k];
            try {
                if (ops.set_seq_len) {
                    ops.set_seq_len(seq, want);
                } else {
                    const int64_t cur = ops.get_seq_len(seq);
                    if (cur != want) {
                        ops.add_seq_len(seq, want - cur);
                    }
                }
            } catch (...) {
                if (err_out && !*err_out) *err_out = std::current_exception();
                any_failed = true;
            }
        }
        return any_failed;
    };

    size_t len_attempted = 0u;
    try {
        for (size_t idx = 0; idx < active.size(); ++idx) {
            len_attempted = idx + 1u;
            ops.add_seq_len(active[idx]->seq, 1);
        }
    } catch (const std::exception &e) {
        const std::exception_ptr primary_err = std::current_exception();
        std::exception_ptr len_err;
        const bool len_failed = restore_saved_lengths(len_attempted, &len_err);
        const OwnerRecoveryOutcome rec = invalidate_or_quarantine_list(touched_seqs, rec_reports);
        char msg_buf[512]{};
        size_t msg_len = 0u;
        append_cstr(msg_buf, sizeof(msg_buf), msg_len, e.what());
        append_cstr(msg_buf, sizeof(msg_buf), msg_len,
                    recovery_suffix_cstr(len_failed, rec.any_invalidation_failed, rec.all_fallbacks_quarantined));
        if (len_failed || rec.any_invalidation_failed) {
            throw BatchRecoveryException(recovery_base, msg_buf, std::move(rec_reports), true, primary_err,
                                         len_err ? len_err : rec.first_error);
        }
        throw FixedMessageError(recovery_base, msg_buf);
    } catch (...) {
        const std::exception_ptr primary_err = std::current_exception();
        std::exception_ptr len_err;
        const bool len_failed = restore_saved_lengths(len_attempted, &len_err);
        const OwnerRecoveryOutcome rec = invalidate_or_quarantine_list(touched_seqs, rec_reports);
        if (len_failed || rec.any_invalidation_failed) {
            char msg_buf[512]{};
            size_t msg_len = 0u;
            append_cstr(msg_buf, sizeof(msg_buf), msg_len, "step_batch: unknown exception");
            append_cstr(msg_buf, sizeof(msg_buf), msg_len,
                        recovery_suffix_cstr(len_failed, rec.any_invalidation_failed, rec.all_fallbacks_quarantined));
            throw BatchRecoveryException(recovery_base, msg_buf, std::move(rec_reports), true, primary_err,
                                         len_err ? len_err : rec.first_error);
        }
        throw;
    }

    for (size_t idx = 0; idx < active.size(); ++idx) {
        *active[idx]->logits_out = std::move(staged_logits[idx]);
    }
    inputs_counter += static_cast<uint64_t>(active.size());
}

bool dispatch_plugin_append_batch(const std::vector<q4::append_entry> &entries, const PluginBatchOps &ops,
                                  uint64_t &inputs_counter) {
    if (entries.empty()) return false;
    if (!ops.info || ops.info->n_ctx < 0 || ops.info->n_vocab == 0u) {
        throw q4::error("append_batch: invalid backend info");
    }
    if (!ops.require_seq || !ops.get_seq_len || !ops.add_seq_len) {
        throw q4::error("append_batch: missing batch callbacks");
    }

    // Preflight EVERY entry (including single-entry and serial fallback shapes,
    // cancellation, window limits, duplicates, mutual exclusion of tokens/embd,
    // and overflow-safe subtraction) BEFORE mutating any slot (Findings 05, 08, 09, 10, 40, 45, 46, 50).
    // Finding 46: NEVER key persistent unusable marks on the transient &inputs_counter address.
    const q4::request_cancelled &cancel_base   = BatchCancelledException::ensure_zero_alloc_base();
    const q4::error             &recovery_base = BatchRecoveryException::ensure_zero_alloc_base();

    const bool has_persistent_owner_record =
        (ops.unusable_bitmap != nullptr || ops.unusable_seqs != nullptr ||
         ops.owner_token != 0u || ops.owner_key != nullptr);
    const bool legacy_set_only_owner =
        (ops.unusable_seqs != nullptr && ops.unusable_bitmap == nullptr &&
         ops.owner_token == 0u && ops.owner_key == nullptr);
    const bool has_callback_only_recovery =
        !has_persistent_owner_record && (ops.invalidate_seq || ops.quarantine_seq);

    auto is_seq_unusable = [&](int32_t seq) noexcept -> bool {
        if (ops.unusable_bitmap != nullptr && ops.unusable_bitmap->test(seq)) return true;
        if (ops.unusable_seqs != nullptr && ops.unusable_seqs->count(seq) > 0u) return true;
        if (ops.owner_token != 0u && is_local_unusable_owner_token(ops.owner_token, seq)) return true;
        if (ops.owner_key != nullptr && is_local_unusable_owner(ops.owner_key, seq)) return true;
        if (legacy_set_only_owner &&
            is_local_unusable_owner(static_cast<const void *>(ops.unusable_seqs), seq)) {
            return true;
        }
        return false;
    };
    PreallocUnorderedSetNodes<int32_t> prealloc_set_nodes;
    auto mark_seq_unusable_noalloc = [&](int32_t seq) noexcept {
        if (ops.unusable_bitmap != nullptr) {
            ops.unusable_bitmap->mark(seq);
        }
        if (ops.owner_token != 0u) {
            mark_local_unusable_owner_token(ops.owner_token, seq);
        } else if (ops.owner_key != nullptr) {
            mark_local_unusable_owner(ops.owner_key, seq);
        }
        if (ops.unusable_seqs != nullptr) {
            if (prealloc_set_nodes.insert_noalloc(seq)) {
                if (legacy_set_only_owner) {
                    clear_local_unusable_owner(static_cast<const void *>(ops.unusable_seqs), seq);
                }
            } else if (legacy_set_only_owner) {
                mark_local_unusable_owner(static_cast<const void *>(ops.unusable_seqs), seq);
            }
        }
    };

    std::unordered_set<int32_t> seen;
    seen.reserve(entries.size());
    std::vector<int64_t> saved_lens;
    saved_lens.reserve(entries.size());
    // Findings 09, 45, 46 & 50: Require an independent persistent outer owner record
    // BEFORE entering grouped verification (module_backend now wires ops.owner_token for
    // CPU, single-GPU, and multi-GPU; unequipped multi-GPU verify still declines via
    // BatchGroupUnsupportedException -> return false before any mutation).
    bool can_batch = (entries.size() >= 2u && entries.size() <= kMaxBatchSlots &&
                      ops.verify_batch != nullptr && !has_callback_only_recovery &&
                      has_persistent_owner_record);
    for (const auto &e : entries) {
        if (e.opt.cancel && e.opt.cancel->load(std::memory_order_relaxed)) {
            // Finding 08: Upfront preflight cancellation touched zero slots; certify all Untouched.
            std::vector<BatchCancelSlotReport> untouched;
            untouched.reserve(entries.size());
            for (const auto &ent : entries) {
                BatchCancelSlotReport rep{};
                rep.slot    = ent.seq >= 0 ? static_cast<uint32_t>(ent.seq) : 0u;
                rep.outcome = BatchCancelSlotOutcome::Untouched;
                untouched.push_back(rep);
            }
            throw BatchCancelledException(cancel_base, std::move(untouched), /*final_selection_ok=*/true);
        }
        if (e.seq < 0 || static_cast<uint32_t>(e.seq) >= kMaxPhysicalSlots) {
            throw q4::error("append_batch: slot id out of range");
        }
        if (is_seq_unusable(e.seq)) {
            throw q4::error("append_batch: sequence is unusable until reset");
        }
        ops.require_seq(e.seq);
        if (!seen.insert(e.seq).second) {
            throw q4::error("append_batch: duplicate sequence in batch");
        }
        if (e.in.n < 1) {
            throw q4::error("append_batch: empty input");
        }
        const int64_t len = ops.get_seq_len(e.seq);
        if (len < 0 || len > ops.info->n_ctx || e.in.n > (ops.info->n_ctx - len)) {
            throw q4::error("append_batch: sequence length exceeds context");
        }
        saved_lens.push_back(len);
        if (static_cast<uint64_t>(e.in.n) > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            throw q4::error("append_batch: input count exceeds 32-bit signed limit");
        }
        if (e.opt.chunk < 0) {
            throw q4::error("append_batch: negative chunk size");
        }
        const bool has_tok  = (e.in.tokens != nullptr);
        const bool has_embd = (e.in.embd != nullptr);
        if (has_tok == has_embd) {
            throw q4::error("append_batch: exactly one of tokens or embd must be provided");
        }
        if (has_embd) {
            if (!ops.info->embd_input) {
                throw q4::error("append_batch: backend does not support embedding inputs");
            }
            if (e.in.pos == nullptr) {
                throw q4::error("append_batch: embedding inputs require explicit positions");
            }
            // Finding 08: Refuse verify_window=true on embedding inputs before any owner changes.
            if (e.opt.verify_window) {
                throw q4::error("append_batch: verify_window is unsupported with embedding inputs");
            }
        }
        if (e.opt.logits != q4::logits_mode::none &&
            e.opt.logits_out == nullptr && e.opt.argmax_out == nullptr && e.opt.top_out == nullptr) {
            throw q4::error("append_batch: logits requested with null output");
        }
        if (e.opt.verify_window &&
            (ops.info->verify_window <= 0 || e.in.n > static_cast<int64_t>(ops.info->verify_window))) {
            throw q4::error("append_batch: verify_window input count exceeds verify_window limit");
        }
        if (entries.size() > 1u && (e.opt.progress || !e.opt.snap_at.empty())) {
            throw q4::error("append_batch: unsupported progress or restore points in multi-entry batch");
        }
        if (!e.opt.snap_at.empty()) {
            int64_t prev_snap = len;
            for (int64_t sp : e.opt.snap_at) {
                if (sp <= prev_snap || (sp - len) > e.in.n) {
                    throw q4::error("append_batch: snap_at out of range or not strictly ascending");
                }
                prev_snap = sp;
            }
        }
        if (has_tok) {
            for (int64_t t = 0; t < e.in.n; ++t) {
                if (e.in.tokens[t] < 0 || static_cast<uint32_t>(e.in.tokens[t]) >= ops.info->n_vocab) {
                    throw q4::error("append_batch: token id out of vocabulary range");
                }
            }
        }
        // Finding 08: Preserve hard `chunk` upper bound (force serial chunked path when chunk < n).
        if (has_embd || e.in.pos != nullptr || (e.opt.cvec && ops.has_steer) ||
            (e.opt.chunk > 0 && e.in.n > e.opt.chunk) ||
            ops.info->verify_window <= 0 || e.in.n > static_cast<int64_t>(ops.info->verify_window) ||
            e.opt.progress || !e.opt.snap_at.empty() ||
            e.opt.logits == q4::logits_mode::none || e.opt.logits_out == nullptr ||
            e.opt.argmax_out != nullptr || e.opt.top_out != nullptr || e.opt.top_k > 0) {
            can_batch = false;
        }
    }
    if (!can_batch) return false;

    // Finding 40: Pin active owner reservation BEFORE mutation through the entire unwind,
    // failing closed on OOM before invoking verify_batch!
    ScopedOwnerPin owner_pin;
    if (ops.owner_token != 0u) {
        if (!owner_pin.acquire(ops.owner_token, nullptr)) {
            throw q4::error("append_batch: failed to reserve unusable-owner recovery record");
        }
    } else if (ops.owner_key != nullptr) {
        if (!owner_pin.acquire(0u, ops.owner_key)) {
            throw q4::error("append_batch: failed to reserve unusable-owner recovery record");
        }
    } else if (legacy_set_only_owner) {
        if (!owner_pin.acquire(0u, static_cast<const void *>(ops.unusable_seqs))) {
            throw q4::error("append_batch: failed to reserve unusable-owner recovery record");
        }
    }

    if (ops.unusable_seqs != nullptr) {
        std::vector<int32_t> set_cands;
        set_cands.reserve(entries.size());
        for (const auto &e : entries) set_cands.push_back(e.seq);
        prealloc_set_nodes.prepare(ops.unusable_seqs, set_cands);
    }

    // Finding 40: Pre-reserve report buffers BEFORE entering any mutating try block!
    const size_t report_cap = std::max<size_t>(entries.size(), kMaxBatchSlots);
    std::vector<BatchCancelSlotReport> rec_reports;
    std::vector<BatchCancelSlotReport> merged_reports;
    rec_reports.reserve(report_cap);
    merged_reports.reserve(report_cap);

    const size_t V = static_cast<size_t>(ops.info->n_vocab);
    std::vector<BatchMtpVerifyItem> items;
    items.reserve(entries.size());
    for (const auto &e : entries) {
        size_t expected_logits = 0u;
        if (!checked_mul_size(static_cast<size_t>(e.in.n), V, expected_logits)) {
            throw q4::error("append_batch: logits size overflow");
        }
        BatchMtpVerifyItem vi{};
        vi.slot          = static_cast<uint32_t>(e.seq);
        vi.active        = true;
        vi.ablate        = e.opt.ablate && ops.has_steer;
        vi.verify_window = e.opt.verify_window;
        vi.want_logits   = true;
        vi.cancel        = e.opt.cancel;  // Finding 08: carry per-request cancellation into verify_batch
        vi.tokens.resize(static_cast<size_t>(e.in.n));
        for (int64_t t = 0; t < e.in.n; ++t) {
            vi.tokens[static_cast<size_t>(t)] = static_cast<uint32_t>(e.in.tokens[t]);
        }
        items.push_back(std::move(vi));
    }

    struct OwnerRecoveryOutcome {
        bool               any_invalidation_failed   = false;
        bool               all_fallbacks_quarantined = true;
        std::exception_ptr first_error;
    };
    auto invalidate_or_quarantine_entries = [&](std::vector<BatchCancelSlotReport> &reports_out) noexcept
        -> OwnerRecoveryOutcome {
        OwnerRecoveryOutcome out{};
        reports_out.clear();
        for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
            bool inv_ok = false;
            if (ops.invalidate_seq) {
                try {
                    ops.invalidate_seq(it->seq);
                    inv_ok = true;
                } catch (...) {
                    if (!out.first_error) out.first_error = std::current_exception();
                    inv_ok = false;
                }
            }
            BatchCancelSlotOutcome slot_out = BatchCancelSlotOutcome::Invalidated;
            if (!inv_ok) {
                out.any_invalidation_failed = true;
                bool q_ok = false;
                if (ops.quarantine_seq) {
                    try {
                        ops.quarantine_seq(it->seq);
                        q_ok = true;
                    } catch (...) {
                        if (!out.first_error) out.first_error = std::current_exception();
                        q_ok = false;
                    }
                }
                if (!q_ok) {
                    out.all_fallbacks_quarantined = false;
                    slot_out = BatchCancelSlotOutcome::Unresolved;
                    mark_seq_unusable_noalloc(it->seq);
                }
            }
            if (reports_out.size() < reports_out.capacity()) {
                reports_out.push_back(BatchCancelSlotReport{static_cast<uint32_t>(it->seq), 0u, slot_out});
            }
        }
        return out;
    };

    // Finding 09 & 46: Pre-allocate last-row staging buffers BEFORE invoking verify_batch
    // so post-verifier staging performs ZERO heap allocations!
    std::vector<std::vector<float>> staged_out(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].opt.logits != q4::logits_mode::all) {
            staged_out[i].resize(V);
        }
    }
    BatchMtpVerifyResult res;
    try {
        res = ops.verify_batch(items, /*auto_rewind=*/false);
        if (res.slots.size() != entries.size()) {
            throw FixedMessageError(recovery_base, "append_batch: verify_batch slot count mismatch");
        }
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto &e  = entries[i];
            auto &sr       = res.slots[i];
            size_t expected_logits = 0u;
            if (!checked_mul_size(static_cast<size_t>(e.in.n), V, expected_logits)) {
                throw FixedMessageError(recovery_base, "append_batch: logits size overflow");
            }
            if (!sr.active || sr.slot != static_cast<uint32_t>(e.seq) ||
                sr.logits.size() != expected_logits) {
                throw FixedMessageError(recovery_base, "append_batch: verify_batch slot logits shape mismatch");
            }
            // Finding 08: Validate each slot's committed physical position against
            // pre_len + accepted_advance BEFORE publishing bookkeeping lengths or logits!
            if (static_cast<int64_t>(sr.committed_pos) != (saved_lens[i] + e.in.n)) {
                throw FixedMessageError(recovery_base, "append_batch: verify_batch committed physical position mismatch");
            }
            if (e.opt.logits == q4::logits_mode::all) {
                staged_out[i] = std::move(sr.logits);
            } else {
                const size_t off = sr.logits.size() - V;
                std::memcpy(staged_out[i].data(), sr.logits.data() + off, V * sizeof(float));
            }
        }
    } catch (const BatchGroupUnsupportedException &) {
        // Finding 45 & 50: Declined strictly before any slot mutation; fall back to serial cleanly
        // without throwing or marking any sequence unusable.
        return false;
    } catch (const BatchCancelledException &bce) {
        // Finding 08 & 09: Preserve verified per-slot rollback outcome report and
        // final_selection_restored verbatim, reconciling EVERY touched owner against one
        // complete report AND saved_lens[i] (blocking Invalidated, Unresolved, absent,
        // contradictory, and position-mismatched outcomes) with ZERO allocs.
        for (const auto &r : bce.reports()) {
            if (r.outcome == BatchCancelSlotOutcome::Invalidated ||
                r.outcome == BatchCancelSlotOutcome::Unresolved) {
                mark_seq_unusable_noalloc(static_cast<int32_t>(r.slot));
            }
        }
        for (size_t i = 0u; i < entries.size(); ++i) {
            if (!reconcile_slot_against_reports(static_cast<uint32_t>(entries[i].seq), saved_lens[i],
                                                bce.final_selection_restored(), bce.reports())) {
                mark_seq_unusable_noalloc(entries[i].seq);
            }
        }
        throw;
    } catch (const q4::request_cancelled &) {
        // Finding 09: Plain request_cancelled carries no rollback proof; isolate and mark
        // every unproved touched owner unusable before rethrowing with ZERO allocs.
        (void) invalidate_or_quarantine_entries(rec_reports);
        for (const auto &e : entries) {
            mark_seq_unusable_noalloc(e.seq);
        }
        throw;
    } catch (const BatchRecoveryException &bre) {
        // Finding 09 & 40: Preserve typed BatchRecoveryException, reconcile EVERY touched owner
        // against one complete report AND saved_lens[i], MERGE later outer recovery per-slot
        // outcomes, and throw with ZERO allocs!
        for (const auto &r : bre.reports()) {
            if (r.outcome == BatchCancelSlotOutcome::Invalidated ||
                r.outcome == BatchCancelSlotOutcome::Unresolved) {
                mark_seq_unusable_noalloc(static_cast<int32_t>(r.slot));
            }
        }
        if (!ops.invalidate_seq && !ops.quarantine_seq) {
            for (size_t i = 0u; i < entries.size(); ++i) {
                if (!reconcile_slot_against_reports(static_cast<uint32_t>(entries[i].seq), saved_lens[i],
                                                    bre.final_selection_restored(), bre.reports())) {
                    mark_seq_unusable_noalloc(entries[i].seq);
                }
            }
            throw;
        }
        const OwnerRecoveryOutcome rec = invalidate_or_quarantine_entries(rec_reports);
        merged_reports.clear();
        for (const auto &r : bre.reports()) {
            if (merged_reports.size() < merged_reports.capacity()) {
                merged_reports.push_back(r);
            }
        }
        merge_slot_reports_noalloc(merged_reports, rec_reports);
        for (const auto &r : merged_reports) {
            if (r.outcome == BatchCancelSlotOutcome::Invalidated ||
                r.outcome == BatchCancelSlotOutcome::Unresolved) {
                mark_seq_unusable_noalloc(static_cast<int32_t>(r.slot));
            }
        }
        for (size_t i = 0u; i < entries.size(); ++i) {
            const uint32_t u = static_cast<uint32_t>(entries[i].seq);
            if (!reconcile_slot_against_reports(u, saved_lens[i], bre.final_selection_restored(), bre.reports()) ||
                !reconcile_slot_against_reports(u, saved_lens[i], bre.final_selection_restored(), merged_reports)) {
                mark_seq_unusable_noalloc(entries[i].seq);
            }
        }
        char msg_buf[512]{};
        size_t msg_len = 0u;
        append_cstr(msg_buf, sizeof(msg_buf), msg_len, bre.what());
        append_cstr(msg_buf, sizeof(msg_buf), msg_len,
                    recovery_suffix_cstr(false, rec.any_invalidation_failed, rec.all_fallbacks_quarantined));
        if (rec.first_error) {
            append_cstr(msg_buf, sizeof(msg_buf), msg_len, " [outer recovery: ");
            append_exception_ptr_text(msg_buf, sizeof(msg_buf), msg_len, rec.first_error);
            append_cstr(msg_buf, sizeof(msg_buf), msg_len, "]");
        }
        throw BatchRecoveryException(recovery_base, msg_buf, std::move(merged_reports), bre.final_selection_restored(),
                                     bre.primary_cause() ? bre.primary_cause() : std::current_exception(),
                                     bre.recovery_cause() ? bre.recovery_cause() : rec.first_error);
    } catch (const std::exception &e) {
        const std::exception_ptr primary_err = std::current_exception();
        const OwnerRecoveryOutcome rec = invalidate_or_quarantine_entries(rec_reports);
        char msg_buf[512]{};
        size_t msg_len = 0u;
        append_cstr(msg_buf, sizeof(msg_buf), msg_len, e.what());
        append_cstr(msg_buf, sizeof(msg_buf), msg_len,
                    recovery_suffix_cstr(false, rec.any_invalidation_failed, rec.all_fallbacks_quarantined));
        if (rec.any_invalidation_failed) {
            throw BatchRecoveryException(recovery_base, msg_buf, std::move(rec_reports), true, primary_err, rec.first_error);
        }
        throw FixedMessageError(recovery_base, msg_buf);
    } catch (...) {
        const std::exception_ptr primary_err = std::current_exception();
        const OwnerRecoveryOutcome rec = invalidate_or_quarantine_entries(rec_reports);
        if (rec.any_invalidation_failed) {
            char msg_buf[512]{};
            size_t msg_len = 0u;
            append_cstr(msg_buf, sizeof(msg_buf), msg_len, "append_batch: unknown exception");
            append_cstr(msg_buf, sizeof(msg_buf), msg_len,
                        recovery_suffix_cstr(false, rec.any_invalidation_failed, rec.all_fallbacks_quarantined));
            throw BatchRecoveryException(recovery_base, msg_buf, std::move(rec_reports), true, primary_err, rec.first_error);
        }
        throw;
    }

    auto restore_saved_lengths = [&](size_t attempted, std::exception_ptr *err_out = nullptr) noexcept -> bool {
        bool any_failed = false;
        for (size_t j = attempted; j > 0u; --j) {
            const size_t k = j - 1u;
            const int32_t seq = entries[k].seq;
            const int64_t want = saved_lens[k];
            try {
                if (ops.set_seq_len) {
                    ops.set_seq_len(seq, want);
                } else {
                    const int64_t cur = ops.get_seq_len(seq);
                    if (cur != want) {
                        ops.add_seq_len(seq, want - cur);
                    }
                }
            } catch (...) {
                if (err_out && !*err_out) *err_out = std::current_exception();
                any_failed = true;
            }
        }
        return any_failed;
    };

    uint64_t total_inputs = 0u;
    size_t len_attempted = 0u;
    try {
        for (size_t i = 0; i < entries.size(); ++i) {
            len_attempted = i + 1u;
            ops.add_seq_len(entries[i].seq, entries[i].in.n);
            total_inputs += static_cast<uint64_t>(entries[i].in.n);
        }
    } catch (const std::exception &e) {
        const std::exception_ptr primary_err = std::current_exception();
        std::exception_ptr len_err;
        const bool len_failed = restore_saved_lengths(len_attempted, &len_err);
        const OwnerRecoveryOutcome rec = invalidate_or_quarantine_entries(rec_reports);
        char msg_buf[512]{};
        size_t msg_len = 0u;
        append_cstr(msg_buf, sizeof(msg_buf), msg_len, e.what());
        append_cstr(msg_buf, sizeof(msg_buf), msg_len,
                    recovery_suffix_cstr(len_failed, rec.any_invalidation_failed, rec.all_fallbacks_quarantined));
        if (len_failed || rec.any_invalidation_failed) {
            throw BatchRecoveryException(recovery_base, msg_buf, std::move(rec_reports), true, primary_err,
                                         len_err ? len_err : rec.first_error);
        }
        throw FixedMessageError(recovery_base, msg_buf);
    } catch (...) {
        const std::exception_ptr primary_err = std::current_exception();
        std::exception_ptr len_err;
        const bool len_failed = restore_saved_lengths(len_attempted, &len_err);
        const OwnerRecoveryOutcome rec = invalidate_or_quarantine_entries(rec_reports);
        if (len_failed || rec.any_invalidation_failed) {
            char msg_buf[512]{};
            size_t msg_len = 0u;
            append_cstr(msg_buf, sizeof(msg_buf), msg_len, "append_batch: unknown exception");
            append_cstr(msg_buf, sizeof(msg_buf), msg_len,
                        recovery_suffix_cstr(len_failed, rec.any_invalidation_failed, rec.all_fallbacks_quarantined));
            throw BatchRecoveryException(recovery_base, msg_buf, std::move(rec_reports), true, primary_err,
                                         len_err ? len_err : rec.first_error);
        }
        throw;
    }

    // Non-throwing final publication (std::vector move assignment is noexcept).
    for (size_t i = 0; i < entries.size(); ++i) {
        *entries[i].opt.logits_out = std::move(staged_out[i]);
    }
    inputs_counter += total_inputs;
    return true;
}

NcLookupJsonMode classify_nc_lookup_json_spec(const std::string &spec) {
    size_t b = 0;
    while (b < spec.size() && std::isspace(static_cast<unsigned char>(spec[b]))) ++b;
    size_t e = spec.size();
    while (e > b && std::isspace(static_cast<unsigned char>(spec[e - 1]))) --e;
    std::string low = spec.substr(b, e - b);
    for (char &c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low.empty() || low == "0" || low == "off" || low == "false" || low == "no") {
        return NcLookupJsonMode::Disabled;
    }
    if (low == "1" || low == "on" || low == "true" || low == "yes") {
        return NcLookupJsonMode::DynamicJsonStringOnly;
    }
    return NcLookupJsonMode::StaticDictSpec;
}

void ServeParallelLookupState::init(const std::string &engine_kind, const std::string &arch,
                                    bool has_ds4_cfg, const q4::par_lookup_gate_config &ds4_cfg,
                                    const std::string &nc_lookup_json) {
    is_ds4 = (engine_kind == "ds4" || arch == "deepseek4" || arch == "deepseek41" || arch == "ds4");
    is_nc  = (engine_kind == "nemochonk" || arch == "nemochonk");
    nc_json_string_lookup = false;
    nc_lookup_table.reset();
    if (is_ds4) {
        ds4_par_gate.set_config(has_ds4_cfg ? ds4_cfg : q4::par_lookup_gate::from_env());
    }
    if (is_nc) {
        std::string spec = nc_lookup_json;
        if (spec.empty()) {
            const char *env = std::getenv("MAYA_NC_LOOKUP_JSON");
            if (env && *env) spec = env;
        }
        const NcLookupJsonMode mode = classify_nc_lookup_json_spec(spec);
        if (mode == NcLookupJsonMode::DynamicJsonStringOnly) {
            nc_json_string_lookup = true;
        } else if (mode == NcLookupJsonMode::StaticDictSpec) {
            nc_json_string_lookup = true;
            nc_lookup_table = q4::nc_json_lookup_table::load_from_spec(spec);
        }
    }
}

void ServeParallelLookupState::adjust_draft_params(q4::draft_params &dp, bool opt_lookup) const {
    dp.lookup = dp.lookup && (opt_lookup || nc_lookup_table != nullptr || nc_json_string_lookup);
    if ((nc_lookup_table || nc_json_string_lookup) && dp.window > 1) {
        dp.lookup = true;
    }
}

std::unique_ptr<q4::nc_json_lookup_drafter>
ServeParallelLookupState::make_nc_drafter(const q4::draft_params &dp) const {
    if (nc_lookup_table && dp.lookup && dp.window > 1) {
        return std::make_unique<q4::nc_json_lookup_drafter>(nc_lookup_table);
    }
    return nullptr;
}

}  // namespace maya::exec

// --- #2199 DS4 ParLookupGate & #2241 NemoChonk JSON lookup implementations ---
namespace q4 {
namespace {

bool pb_to_whole(const std::string & s, int64_t & v) {
    if (s.empty() || s.size() > 18) return false;
    size_t i = 0;
    bool neg = false;
    if (s[0] == '-' || s[0] == '+') {
        neg = (s[0] == '-');
        i = 1;
    }
    if (i == s.size()) return false;
    int64_t acc = 0;
    for (; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        acc = acc * 10 + (s[i] - '0');
    }
    v = neg ? -acc : acc;
    return true;
}

struct json_val {
    enum class kind_t : uint8_t { null_v, bool_v, num_v, str_v, arr_v, obj_v };
    kind_t                          kind   = kind_t::null_v;
    bool                            b      = false;
    double                          num    = 0.0;
    int64_t                         i64    = 0;
    bool                            is_int = false;
    std::string                     str;
    std::vector<json_val>           arr;
    std::map<std::string, json_val> obj;
};

class mini_json_parser {
  public:
    explicit mini_json_parser(const std::string & src) : s_(src) {}

    json_val parse_root() {
        skip_ws();
        json_val v = parse_value(0);
        skip_ws();
        if (pos_ != s_.size()) {
            throw error("MAYA_NC_LOOKUP_JSON: trailing characters after JSON root");
        }
        return v;
    }

  private:
    void skip_ws() {
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_]);
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos_;
            else break;
        }
    }
    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }

    json_val parse_value(int depth) {
        if (depth > 64) throw error("MAYA_NC_LOOKUP_JSON: JSON nesting too deep");
        skip_ws();
        if (pos_ >= s_.size()) throw error("MAYA_NC_LOOKUP_JSON: unexpected end of JSON input");
        const char c = s_[pos_];
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') {
            json_val v;
            v.kind = json_val::kind_t::str_v;
            v.str  = parse_string();
            return v;
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            json_val v;
            v.kind = json_val::kind_t::bool_v;
            v.b    = true;
            return v;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            json_val v;
            v.kind = json_val::kind_t::bool_v;
            v.b    = false;
            return v;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            return json_val{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw error("MAYA_NC_LOOKUP_JSON: unexpected token in JSON");
    }

    std::string parse_string() {
        if (peek() != '"') throw error("MAYA_NC_LOOKUP_JSON: expected string opening quote");
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= s_.size()) throw error("MAYA_NC_LOOKUP_JSON: unterminated escape sequence");
                const char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) throw error("MAYA_NC_LOOKUP_JSON: truncated \\u escape");
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
                            else throw error("MAYA_NC_LOOKUP_JSON: invalid hex digit in \\u escape");
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default: throw error("MAYA_NC_LOOKUP_JSON: invalid escape character");
                }
            } else if (static_cast<unsigned char>(c) < 0x20u) {
                throw error("MAYA_NC_LOOKUP_JSON: unescaped control character in string");
            } else {
                out.push_back(c);
            }
        }
        throw error("MAYA_NC_LOOKUP_JSON: unterminated string");
    }

    json_val parse_number() {
        const size_t start = pos_;
        bool is_fp = false;
        if (peek() == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            throw error("MAYA_NC_LOOKUP_JSON: malformed number");
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (peek() == '.') {
            is_fp = true;
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                throw error("MAYA_NC_LOOKUP_JSON: malformed fractional number");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (peek() == 'e' || peek() == 'E') {
            is_fp = true;
            ++pos_;
            if (peek() == '+' || peek() == '-') ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                throw error("MAYA_NC_LOOKUP_JSON: malformed exponent");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        const std::string tok = s_.substr(start, pos_ - start);
        char *end = nullptr;
        const double d = std::strtod(tok.c_str(), &end);
        if (end != tok.c_str() + tok.size() || !std::isfinite(d)) {
            throw error("MAYA_NC_LOOKUP_JSON: non-finite number");
        }
        json_val v;
        v.kind = json_val::kind_t::num_v;
        v.num  = d;
        if (!is_fp && pb_to_whole(tok, v.i64)) v.is_int = true;
        return v;
    }

    json_val parse_array(int depth) {
        ++pos_;
        json_val v;
        v.kind = json_val::kind_t::arr_v;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return v;
        }
        for (;;) {
            v.arr.push_back(parse_value(depth));
            skip_ws();
            if (peek() == ',') { ++pos_; continue; }
            if (peek() == ']') { ++pos_; return v; }
            throw error("MAYA_NC_LOOKUP_JSON: expected ',' or ']' in array");
        }
    }

    json_val parse_object(int depth) {
        ++pos_;
        json_val v;
        v.kind = json_val::kind_t::obj_v;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return v;
        }
        for (;;) {
            skip_ws();
            const std::string key = parse_string();
            skip_ws();
            if (peek() != ':') throw error("MAYA_NC_LOOKUP_JSON: expected ':' in object");
            ++pos_;
            v.obj[key] = parse_value(depth);
            skip_ws();
            if (peek() == ',') { ++pos_; continue; }
            if (peek() == '}') { ++pos_; return v; }
            throw error("MAYA_NC_LOOKUP_JSON: expected ',' or '}' in object");
        }
    }

    const std::string & s_;
    size_t              pos_ = 0;
};

void extract_i32_array(const json_val & arr, std::vector<int32_t> & out, const char * field_name) {
    if (arr.kind != json_val::kind_t::arr_v) {
        throw error(std::string("MAYA_NC_LOOKUP_JSON: field '") + field_name + "' must be an array of token IDs");
    }
    out.clear();
    out.reserve(arr.arr.size());
    for (const json_val & elem : arr.arr) {
        if (elem.kind != json_val::kind_t::num_v || !elem.is_int || elem.i64 < 0 || elem.i64 > INT32_MAX) {
            throw error(std::string("MAYA_NC_LOOKUP_JSON: invalid token id in '") + field_name + "'");
        }
        out.push_back(static_cast<int32_t>(elem.i64));
    }
}

void parse_entry_item(const json_val & item, std::vector<nc_json_lookup_entry> & out) {
    nc_json_lookup_entry ent;
    if (item.kind == json_val::kind_t::arr_v) {
        extract_i32_array(item, ent.tokens, "tokens");
        if (!ent.tokens.empty()) out.push_back(std::move(ent));
        return;
    }
    if (item.kind != json_val::kind_t::obj_v) {
        throw error("MAYA_NC_LOOKUP_JSON: entry must be a JSON object or token array");
    }
    if (auto it = item.obj.find("id"); it != item.obj.end() && it->second.kind == json_val::kind_t::str_v) {
        ent.id = it->second.str;
    } else if (auto it2 = item.obj.find("name"); it2 != item.obj.end() && it2->second.kind == json_val::kind_t::str_v) {
        ent.id = it2->second.str;
    }
    if (auto w = item.obj.find("weight");
        w != item.obj.end() && w->second.kind == json_val::kind_t::num_v && w->second.num > 0.0) {
        ent.weight = static_cast<float>(w->second.num);
    }
    const json_val * trig_v = nullptr;
    if (auto it = item.obj.find("trigger"); it != item.obj.end()) trig_v = &it->second;
    else if (auto it2 = item.obj.find("key"); it2 != item.obj.end() && it2->second.kind == json_val::kind_t::arr_v)
        trig_v = &it2->second;

    const json_val * tok_v = nullptr;
    if (auto it = item.obj.find("tokens"); it != item.obj.end()) tok_v = &it->second;
    else if (auto it2 = item.obj.find("token_ids"); it2 != item.obj.end()) tok_v = &it2->second;
    else if (auto it3 = item.obj.find("draft"); it3 != item.obj.end()) tok_v = &it3->second;
    else if (auto it4 = item.obj.find("continuation"); it4 != item.obj.end()) tok_v = &it4->second;

    if (trig_v) extract_i32_array(*trig_v, ent.trigger, "trigger");
    if (tok_v) extract_i32_array(*tok_v, ent.tokens, "tokens");
    if (!ent.tokens.empty()) out.push_back(std::move(ent));
}

}  // namespace

par_lookup_gate_config par_lookup_gate::parse_env(const char * val) {
    par_lookup_gate_config cfg{};
    if (!val || !*val) return cfg;
    std::string s(val);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    std::string lower = s;
    for (char & c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower.empty() || lower == "auto") {
        cfg.mode             = par_lookup_mode::auto_gate;
        cfg.max_active_slots = 1u;
        return cfg;
    }
    if (lower == "0" || lower == "off" || lower == "false" || lower == "no") {
        cfg.mode             = par_lookup_mode::force_off;
        cfg.max_active_slots = 0u;
        return cfg;
    }
    if (lower == "1" || lower == "on" || lower == "true" || lower == "yes") {
        cfg.mode             = par_lookup_mode::force_on;
        cfg.max_active_slots = 8u;
        return cfg;
    }
    int64_t k = 0;
    if (pb_to_whole(lower, k) && k >= 2 && k <= 64) {
        cfg.mode             = par_lookup_mode::auto_gate;
        cfg.max_active_slots = static_cast<uint32_t>(k);
        return cfg;
    }
    return cfg;
}

par_lookup_gate_config par_lookup_gate::from_env() {
    return parse_env(std::getenv("MAYA_DS4_PAR_LOOKUP"));
}

bool par_lookup_gate::allow(uint32_t parallel_n, uint32_t active_slots) {
    ++stats_.checks;
    bool ok = true;
    if (parallel_n > 1u) {
        switch (cfg_.mode) {
            case par_lookup_mode::force_off: ok = false; break;
            case par_lookup_mode::force_on: ok = true; break;
            case par_lookup_mode::auto_gate:
            default: ok = active_slots <= cfg_.max_active_slots; break;
        }
    }
    if (ok) ++stats_.allowed;
    else ++stats_.gated;
    return ok;
}

uint64_t nc_json_lookup_table::hash_ngram(const int32_t * p, int32_t len) const {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (int32_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(p[i])) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
    }
    return h;
}

void nc_json_lookup_table::build_index() {
    index_.clear();
    const size_t m = static_cast<size_t>(min_match_);
    for (uint32_t ei = 0; ei < static_cast<uint32_t>(entries_.size()); ++ei) {
        const auto & ent = entries_[ei];
        if (!ent.trigger.empty()) {
            if (ent.trigger.size() >= m) {
                const uint64_t k = hash_ngram(ent.trigger.data() + (ent.trigger.size() - m), min_match_);
                index_[k].push_back(ref_loc{ei, static_cast<uint32_t>(ent.trigger.size() - 1u), true});
            }
        } else if (ent.tokens.size() > m) {
            for (size_t pos = m - 1u; pos + 1u < ent.tokens.size(); ++pos) {
                const uint64_t k = hash_ngram(ent.tokens.data() + (pos + 1u - m), min_match_);
                index_[k].push_back(ref_loc{ei, static_cast<uint32_t>(pos), false});
            }
        }
    }
}

std::shared_ptr<nc_json_lookup_table> nc_json_lookup_table::parse_json(const std::string & json_text,
                                                                       int32_t             min_match) {
    mini_json_parser parser(json_text);
    const json_val root = parser.parse_root();

    int32_t effective_min = min_match < 1 ? 1 : min_match;
    std::vector<nc_json_lookup_entry> entries;

    if (root.kind == json_val::kind_t::arr_v) {
        for (const json_val & item : root.arr) parse_entry_item(item, entries);
    } else if (root.kind == json_val::kind_t::obj_v) {
        if (auto mm_it = root.obj.find("min_match");
            mm_it != root.obj.end() && mm_it->second.kind == json_val::kind_t::num_v && mm_it->second.is_int &&
            mm_it->second.i64 >= 1 && mm_it->second.i64 <= 64) {
            effective_min = static_cast<int32_t>(mm_it->second.i64);
        }
        const json_val * arr_v = nullptr;
        for (const char * k : {"entries", "tools", "contexts", "items"}) {
            auto it = root.obj.find(k);
            if (it != root.obj.end()) { arr_v = &it->second; break; }
        }
        if (arr_v) {
            if (arr_v->kind != json_val::kind_t::arr_v) {
                throw error("MAYA_NC_LOOKUP_JSON: entries/tools/contexts/items must be an array");
            }
            for (const json_val & item : arr_v->arr) parse_entry_item(item, entries);
        } else {
            parse_entry_item(root, entries);
        }
    } else {
        throw error("MAYA_NC_LOOKUP_JSON: root JSON value must be an array or object");
    }

    auto tbl      = std::make_shared<nc_json_lookup_table>(effective_min);
    tbl->entries_ = std::move(entries);
    tbl->build_index();
    return tbl;
}

static std::string nc_trim_lower(const std::string &spec) {
    size_t b = 0;
    while (b < spec.size() && std::isspace(static_cast<unsigned char>(spec[b]))) ++b;
    size_t e = spec.size();
    while (e > b && std::isspace(static_cast<unsigned char>(spec[e - 1]))) --e;
    std::string out = spec.substr(b, e - b);
    for (char &c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

static bool nc_is_false_token(const std::string &low) {
    return low.empty() || low == "0" || low == "off" || low == "false" || low == "no";
}

static bool nc_is_true_token(const std::string &low) {
    return low == "1" || low == "on" || low == "true" || low == "yes";
}

std::shared_ptr<nc_json_lookup_table> nc_json_lookup_table::load_from_spec(const std::string & spec,
                                                                           int32_t             min_match) {
    if (spec.empty()) return nullptr;
    const std::string low = nc_trim_lower(spec);
    if (nc_is_false_token(low) || nc_is_true_token(low)) {
        // Boolean MAYA_NC_LOOKUP_JSON=0/1 controls dynamic JSON-string lookup without loading a static file.
        return nullptr;
    }
    size_t first_ns = 0;
    while (first_ns < spec.size() && std::isspace(static_cast<unsigned char>(spec[first_ns]))) ++first_ns;
    if (first_ns < spec.size() && (spec[first_ns] == '[' || spec[first_ns] == '{')) {
        return parse_json(spec, min_match);
    }
    std::ifstream f(spec, std::ios::binary);
    if (!f) throw error("MAYA_NC_LOOKUP_JSON: cannot open file '" + spec + "'");
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_json(ss.str(), min_match);
}

std::shared_ptr<nc_json_lookup_table> nc_json_lookup_table::from_env(int32_t min_match) {
    const char * env = std::getenv("MAYA_NC_LOOKUP_JSON");
    if (!env || !*env) return nullptr;
    return load_from_spec(env, min_match);
}

int32_t nc_json_lookup_table::match(const int32_t * hist, size_t n_hist, int32_t n_max,
                                    std::vector<int32_t> & out_tokens, std::vector<float> * out_cum) const {
    out_tokens.clear();
    if (out_cum) out_cum->clear();
    if (!hist || n_max <= 0 || n_hist < static_cast<size_t>(min_match_) || entries_.empty()) return 0;
    const size_t m = static_cast<size_t>(min_match_);
    const uint64_t key = hash_ngram(hist + (n_hist - m), min_match_);
    const auto it = index_.find(key);
    if (it == index_.end()) return 0;

    constexpr int32_t kMaxMatch = 64;
    const ref_loc *best_loc = nullptr;
    int32_t best_len = 0;
    float best_wt = -1.0f;

    for (const ref_loc & loc : it->second) {
        const auto & ent = entries_[loc.entry_idx];
        int32_t len = 0;
        if (loc.is_trig) {
            if (ent.trigger.size() > n_hist) continue;
            bool eq = true;
            for (size_t i = 0; i < ent.trigger.size(); ++i) {
                if (ent.trigger[i] != hist[n_hist - ent.trigger.size() + i]) { eq = false; break; }
            }
            if (!eq) continue;
            len = static_cast<int32_t>(ent.trigger.size());
        } else {
            const int64_t c = static_cast<int64_t>(loc.end_pos);
            const int64_t e = static_cast<int64_t>(n_hist - 1u);
            while (len < kMaxMatch && c - len >= 0 && e - len >= 0 &&
                   ent.tokens[static_cast<size_t>(c - len)] == hist[static_cast<size_t>(e - len)]) {
                ++len;
            }
            if (len < min_match_) continue;
        }
        if (len > best_len || (len == best_len && ent.weight > best_wt)) {
            best_len = len;
            best_wt  = ent.weight;
            best_loc = &loc;
        }
    }

    if (!best_loc) return 0;
    const auto & ent = entries_[best_loc->entry_idx];
    if (best_loc->is_trig) {
        const size_t take = std::min<size_t>(static_cast<size_t>(n_max), ent.tokens.size());
        out_tokens.assign(ent.tokens.begin(), ent.tokens.begin() + static_cast<ptrdiff_t>(take));
    } else {
        const size_t start = static_cast<size_t>(best_loc->end_pos) + 1u;
        const size_t avail = start < ent.tokens.size() ? (ent.tokens.size() - start) : 0u;
        const size_t take  = std::min<size_t>(static_cast<size_t>(n_max), avail);
        out_tokens.assign(ent.tokens.begin() + static_cast<ptrdiff_t>(start),
                          ent.tokens.begin() + static_cast<ptrdiff_t>(start + take));
    }
    if (out_cum && !out_tokens.empty()) {
        const float conf = std::min(0.99f, std::max(0.5f, 0.75f + 0.02f * static_cast<float>(best_len)));
        float c = 1.0f;
        out_cum->reserve(out_tokens.size());
        for (size_t i = 0; i < out_tokens.size(); ++i) {
            c *= conf;
            out_cum->push_back(c);
        }
    }
    return best_len;
}

void nc_json_lookup_drafter::propose(const draft_query & q, draft_proposal & out) {
    out.clear();
    last_match_ = 0;
    if (!table_ || !q.hist || q.n_hist == 0 || q.n_max <= 0) return;
    last_match_ = table_->match(q.hist, q.n_hist, q.n_max, out.tokens, &out.cum);
    if (last_match_ <= 0 || out.tokens.empty()) {
        out.clear();
        return;
    }
    for (size_t i = static_cast<size_t>(std::max<int32_t>(0, q.n_free)); i < out.tokens.size() && i < out.cum.size();
         ++i) {
        if (out.cum[i] < q.p_min) {
            out.tokens.resize(i);
            out.cum.resize(i);
            break;
        }
    }
}

}  // namespace q4
