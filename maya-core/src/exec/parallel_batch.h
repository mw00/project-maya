// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// parallel_batch.h - focused H25 multi-slot --parallel N orchestration helpers:
//   - B=1..8 batch decode validation, active-mask extraction, and argmax helpers
//   - Multi-conversation batched MTP verify (#2238/#2240) greedy acceptance + rewind orchestration
//   - Persistent low-overhead BatchThreadPool for parallel CPU multi-slot decode
//   - Clean-room DS4 ParLookupGate (#2199, MAYA_DS4_PAR_LOOKUP)
//   - Clean-room NemoChonk JSON prompt lookup (#2241, MAYA_NC_LOOKUP_JSON)
//   - Surgical backend/serve wiring helpers keeping gpu_model.cpp, module_backend.cpp,
//     and q4_serve.cpp minimal and merge-clean.
#pragma once

#include "q4_backend.h"
#include "q4_draft.h"
#include "src/exec/step_graph.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace maya::exec {

static constexpr uint32_t kMaxPhysicalSlots = 1024u;

// Validate items (<= kMaxBatchSlots, unique active physical slot IDs < 1024,
// token < vocab) and populate active_idx, active_mask, dense mapping, and flags.
// Preserves legacy physical bitmask when all active slots < 32; uses dense
// per-batch bits + explicit physical_slots + slots_hash when any slot >= 32
// (never shifting by a physical ID >= 32).
struct ValidatedBatchDecode {
    std::vector<size_t>   active_idx;
    std::vector<uint32_t> physical_slots;
    uint32_t              active_mask     = 0;
    bool                  uses_dense_mask = false;
    uint64_t              slots_hash      = 0;
    bool                  any_want_logits = false;
    bool                  any_ablate      = false;
};

ValidatedBatchDecode validate_batch_decode_items(const std::vector<BatchDecodeItem> &items, uint32_t vocab_size,
                                                 const char *caller_tag);

// Greedy argmax over a contiguous float row.
uint32_t greedy_argmax_row(const float *row, uint32_t vocab_size);

// Populate accepted count, bonus_token, and emitted tokens for a verified slot (#2238/#2240).
void finalize_verify_slot_result(const BatchMtpVerifyItem &item, uint32_t vocab_size,
                                 BatchMtpVerifySlotResult &sr);

// Finding 09 & 40: Fixed 1024-bit per-owner unusable-slot bitmap (zero heap
// allocation, O(1) mark/test/clear, never evicts any live slot mark).
struct UnusableSlotBitmap {
    static constexpr size_t kWords = (kMaxPhysicalSlots + 63u) / 64u;
    std::array<uint64_t, kWords> words{};

    void mark(int32_t slot) noexcept {
        if (slot < 0 || static_cast<uint32_t>(slot) >= kMaxPhysicalSlots) return;
        const uint32_t u = static_cast<uint32_t>(slot);
        words[u >> 6u] |= (uint64_t{1u} << (u & 63u));
    }

    bool test(int32_t slot) const noexcept {
        if (slot < 0 || static_cast<uint32_t>(slot) >= kMaxPhysicalSlots) return false;
        const uint32_t u = static_cast<uint32_t>(slot);
        return (words[u >> 6u] & (uint64_t{1u} << (u & 63u))) != 0u;
    }

    void clear(int32_t slot) noexcept {
        if (slot < 0 || static_cast<uint32_t>(slot) >= kMaxPhysicalSlots) return;
        const uint32_t u = static_cast<uint32_t>(slot);
        words[u >> 6u] &= ~(uint64_t{1u} << (u & 63u));
    }

    void clear_all() noexcept { words.fill(0u); }

    bool any() const noexcept {
        for (uint64_t w : words) {
            if (w != 0u) return true;
        }
        return false;
    }
};

// Finding 09, 40 & 46: Non-evicting, fail-closed unusable-owner table storing
// a full 1024-bit UnusableSlotBitmap per live owner. Inline storage handles up
// to kInlineOwnerCap distinct owners with ZERO heap allocations; beyond that,
// dynamic storage grows without touching inline entries, and under sustained
// OOM it NEVER evicts a live owner (latching overflow_fail_closed instead).
class LocalUnusableOwnerTable {
public:
    static constexpr size_t kInlineOwnerCap = 64u;

    struct OwnerRecord {
        uint64_t           token     = 0u;
        const void        *key       = nullptr;
        UnusableSlotBitmap slots{};
        uint32_t           pin_count = 0u;
        bool               used      = false;
    };

    bool ensure_reserved(uint64_t token, const void *key) noexcept;
    bool pin_owner(uint64_t token, const void *key) noexcept;
    void unpin_owner(uint64_t token, const void *key) noexcept;
    void mark(uint64_t token, const void *key, int32_t slot) noexcept;
    bool is_unusable(uint64_t token, const void *key, int32_t slot) const noexcept;
    void clear_slot(uint64_t token, const void *key, int32_t slot) noexcept;
    void retire_owner(uint64_t token, const void *key) noexcept;
    bool overflow_fail_closed() const noexcept;

private:
    static bool matches(const OwnerRecord &r, uint64_t token, const void *key) noexcept {
        if (!r.used) return false;
        if (token != 0u) return r.token == token;
        return key != nullptr && r.token == 0u && r.key == key;
    }

    static constexpr size_t kOverflowTagCap = 16u;

    struct OverflowTag {
        uint64_t    token = 0u;
        const void *key   = nullptr;
        bool        used  = false;
    };

    static bool matches_tag(const OverflowTag &t, uint64_t token, const void *key) noexcept {
        if (!t.used) return false;
        if (token != 0u) return t.token == token;
        return key != nullptr && t.token == 0u && t.key == key;
    }

    mutable std::mutex                      mu_;
    std::array<OwnerRecord, kInlineOwnerCap> inline_owners_{};
    std::vector<OwnerRecord>                extra_owners_;
    std::array<OverflowTag, kOverflowTagCap> overflow_tags_{};
    bool                                    overflow_untracked_   = false;
    bool                                    overflow_fail_closed_ = false;
};

// Execute multi-conv batched MTP verify loop across active slots using caller-provided
// select_slot / set_ablate / position / forward_all / window_keep callbacks.
struct VerifyBatchCallbacks {
    std::function<uint32_t()> get_active_slot;
    std::function<bool()>     get_ablate;
    std::function<void(uint32_t)> select_slot;
    std::function<void(bool)>     set_ablate;
    std::function<uint32_t()> get_position;
    std::function<void(const uint32_t *, uint32_t, bool, std::vector<float> *, std::vector<int32_t> *)> forward_all;
    std::function<void(uint32_t)> window_keep;
    // Optional preflight check invoked for every active slot before ANY slot advances.
    std::function<void(uint32_t slot, uint32_t n_tokens)> preflight_slot;
    // Optional pre-image capture/restore retained until the whole batch completes
    // (enables exact rollback after post-write throws or auto_rewind on earlier slots).
    std::function<bool(uint32_t slot, std::vector<uint8_t> &snap_out)>       save_pre_image;
    std::function<void(uint32_t slot, const std::vector<uint8_t> &snap)>     restore_pre_image;
    // Optional invalidation/quarantine callback invoked on affected slots if rollback
    // fails or is unavailable.
    std::function<void(uint32_t slot)> invalidate_slot;
    // Optional recovery-only slot selection that can park an already-quarantined outgoing
    // slot so sibling touched slots can still be restored cleanly (Finding 09).
    std::function<void(uint32_t slot)> select_slot_recovery;
    // Optional noexcept quarantine fallback invoked if invalidate_slot fails or is absent (Finding 09).
    std::function<void(uint32_t slot)> quarantine_slot;
    // Optional per-item cancel-flag wiring preserving any outer cancellation binding (Finding 08).
    std::function<const std::atomic<bool> *()>     get_cancel_flag;
    std::function<void(const std::atomic<bool> *)> set_cancel_flag;
    // Optional local unusable-slot registry, fixed zero-alloc bitmap, and stable owner lifetime
    // token / key used whenever final recovery or invalidation/quarantine fails (Findings 09, 40, 46).
    std::unordered_set<uint32_t>                  *unusable_slots  = nullptr;
    UnusableSlotBitmap                            *unusable_bitmap = nullptr;
    const void                                    *owner_key       = nullptr;
    uint64_t                                       owner_token     = 0u;
    // Optional zero-alloc check whether the currently selected slot has an open verify window
    // so rollback avoids invoking window_keep on a slot cancelled before window publication (Finding 40).
    // Appended at the end of VerifyBatchCallbacks so prior aggregate positions stay untouched.
    std::function<bool()>                          has_open_window;
};

// Thread-safe local unusable-owner registry (Findings 09, 40, 46):
// Process-unique monotonic lifetime tokens prevent reconstructed owners at reused
// addresses from inheriting retired unusable marks.
uint64_t allocate_owner_lifetime_token() noexcept;
bool     ensure_local_unusable_owner_token_reserved(uint64_t owner_token) noexcept;
bool     pin_local_unusable_owner_token(uint64_t owner_token) noexcept;
void     unpin_local_unusable_owner_token(uint64_t owner_token) noexcept;
void     mark_local_unusable_owner_token(uint64_t owner_token, int32_t slot) noexcept;
bool     is_local_unusable_owner_token(uint64_t owner_token, int32_t slot) noexcept;
void     clear_local_unusable_owner_token(uint64_t owner_token, int32_t slot) noexcept;
void     retire_local_unusable_owner_token(uint64_t owner_token) noexcept;

bool ensure_local_unusable_owner_reserved(const void *owner_key) noexcept;
bool pin_local_unusable_owner(const void *owner_key) noexcept;
void unpin_local_unusable_owner(const void *owner_key) noexcept;
void mark_local_unusable_owner(const void *owner_key, int32_t slot) noexcept;
bool is_local_unusable_owner(const void *owner_key, int32_t slot) noexcept;
void clear_local_unusable_owner(const void *owner_key, int32_t slot) noexcept;
void clear_all_local_unusable_owners(const void *owner_key) noexcept;
void retire_local_unusable_owner(const void *owner_key) noexcept;

// Finding 08: Explicit per-slot rollback outcome propagated out of cancelled
// grouped verification batches so callers retry ONLY provably rolled-back or
// untouched survivors and cleanly settle/invalidate any unconfirmed owner.
enum class BatchCancelSlotOutcome : uint8_t {
    Untouched   = 0,  // Slot was never entered; physical owner is unchanged.
    RolledBack  = 1,  // Slot was rewound/restored AND verified at pre-batch position.
    Invalidated = 2,  // Rollback failed or unavailable; owner was invalidated/quarantined.
    Unresolved  = 3,  // Rollback AND invalidation/quarantine failed or unverified.
};

struct BatchCancelSlotReport {
    uint32_t               slot       = 0u;
    uint32_t               pos_before = 0u;
    BatchCancelSlotOutcome outcome    = BatchCancelSlotOutcome::Unresolved;
};

// Finding 45: Raised strictly BEFORE any slot mutation when a grouped verify
// callback set lacks an independently reliable recovery owner, allowing plugin
// adapters to decline grouped execution and fall back to serial cleanly.
class BatchGroupUnsupportedException : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Finding 40: Non-allocating q4::error representation for unwind error conversions once
// the refcounted runtime_error base has been prewarmed outside any noexcept/unwind boundary.
class FixedMessageError : public q4::error {
public:
    FixedMessageError(const q4::error &prewarmed_base, const char *fixed_message) noexcept
        : q4::error(prewarmed_base), fixed_msg_{} {
        if (fixed_message != nullptr) {
            size_t n = 0u;
            while (n + 1u < fixed_msg_.size() && fixed_message[n] != '\0') {
                fixed_msg_[n] = fixed_message[n];
                ++n;
            }
            fixed_msg_[n] = '\0';
        }
    }

    const char *what() const noexcept override {
        return fixed_msg_[0] != '\0' ? fixed_msg_.data() : q4::error::what();
    }

private:
    std::array<char, 512> fixed_msg_{};
};

class BatchCancelledException : public q4::request_cancelled {
public:
    // Finding 40: Fallible (non-noexcept) first-use initializer for the refcounted base so
    // OOM on first construction in a fresh process throws cleanly instead of std::terminate().
    // Once constructed, copying the returned base via the prewarmed constructor is noexcept
    // and performs zero heap allocations.
    static const q4::request_cancelled &ensure_zero_alloc_base() {
        static const q4::request_cancelled kBase;
        return kBase;
    }

    static const q4::request_cancelled &zero_alloc_base() {
        return ensure_zero_alloc_base();
    }

    BatchCancelledException(const q4::request_cancelled &prewarmed_base,
                            std::vector<BatchCancelSlotReport> slot_reports,
                            bool final_selection_ok = true,
                            std::exception_ptr recovery_cause = nullptr) noexcept
        : q4::request_cancelled(prewarmed_base),
          reports_(std::move(slot_reports)),
          final_selection_restored_(final_selection_ok),
          recovery_cause_(std::move(recovery_cause)) {}

    explicit BatchCancelledException(std::vector<BatchCancelSlotReport> slot_reports,
                                     bool final_selection_ok = true,
                                     std::exception_ptr recovery_cause = nullptr)
        : BatchCancelledException(ensure_zero_alloc_base(), std::move(slot_reports),
                                  final_selection_ok, std::move(recovery_cause)) {}

    const std::vector<BatchCancelSlotReport> &reports() const noexcept { return reports_; }
    bool final_selection_restored() const noexcept { return final_selection_restored_; }
    std::exception_ptr recovery_cause() const noexcept { return recovery_cause_; }
    bool any_unresolved() const noexcept {
        for (const auto &r : reports_) {
            if (r.outcome == BatchCancelSlotOutcome::Unresolved) return true;
        }
        return false;
    }

    BatchCancelSlotOutcome outcome_for_slot(uint32_t slot, uint32_t *pos_before_out = nullptr) const noexcept {
        bool found = false;
        BatchCancelSlotOutcome out = BatchCancelSlotOutcome::Unresolved;
        uint32_t pos = 0u;
        for (const auto &r : reports_) {
            if (r.slot == slot) {
                if (!found) {
                    found = true;
                    out   = r.outcome;
                    pos   = r.pos_before;
                } else if (r.outcome != out || r.pos_before != pos) {
                    if (pos_before_out) *pos_before_out = 0u;
                    return BatchCancelSlotOutcome::Unresolved;
                }
            }
        }
        if (!found) {
            if (pos_before_out) *pos_before_out = 0u;
            return BatchCancelSlotOutcome::Unresolved;
        }
        if (pos_before_out) *pos_before_out = pos;
        return out;
    }

private:
    std::vector<BatchCancelSlotReport> reports_;
    bool                               final_selection_restored_ = true;
    std::exception_ptr                 recovery_cause_;
};

// Finding 09 & 40: Non-cancellation batch failure carrying original cause exception_ptr,
// separate recovery cause exception_ptr, per-slot rollback outcomes, and final binding
// restoration status with zero-allocation construction on unwind.
class BatchRecoveryException : public q4::error {
public:
    // Finding 40: Fallible (non-noexcept) first-use initializer for the refcounted base.
    static const q4::error &ensure_zero_alloc_base() {
        static const q4::error kBase("batch recovery error");
        return kBase;
    }

    static const q4::error &zero_alloc_base() {
        return ensure_zero_alloc_base();
    }

    BatchRecoveryException(const q4::error &prewarmed_base,
                           const char *fixed_message,
                           std::vector<BatchCancelSlotReport> &&slot_reports,
                           bool final_selection_ok,
                           std::exception_ptr primary_cause = nullptr,
                           std::exception_ptr recovery_cause = nullptr) noexcept
        : q4::error(prewarmed_base),
          fixed_msg_{},
          has_fixed_msg_(true),
          dyn_msg_(),
          reports_(std::move(slot_reports)),
          final_selection_restored_(final_selection_ok),
          primary_cause_(std::move(primary_cause)),
          recovery_cause_(std::move(recovery_cause)) {
        if (fixed_message != nullptr) {
            size_t n = 0u;
            while (n + 1u < fixed_msg_.size() && fixed_message[n] != '\0') {
                fixed_msg_[n] = fixed_message[n];
                ++n;
            }
            fixed_msg_[n] = '\0';
        }
    }

    BatchRecoveryException(std::string message,
                           std::vector<BatchCancelSlotReport> slot_reports,
                           bool final_selection_ok,
                           std::exception_ptr primary_cause = nullptr,
                           std::exception_ptr recovery_cause = nullptr)
        : q4::error(ensure_zero_alloc_base()),
          fixed_msg_{},
          has_fixed_msg_(false),
          dyn_msg_(std::move(message)),
          reports_(std::move(slot_reports)),
          final_selection_restored_(final_selection_ok),
          primary_cause_(std::move(primary_cause)),
          recovery_cause_(std::move(recovery_cause)) {}

    BatchRecoveryException(const char *fixed_message,
                           std::vector<BatchCancelSlotReport> &&slot_reports,
                           bool final_selection_ok,
                           std::exception_ptr primary_cause = nullptr,
                           std::exception_ptr recovery_cause = nullptr)
        : BatchRecoveryException(ensure_zero_alloc_base(), fixed_message, std::move(slot_reports),
                                 final_selection_ok, std::move(primary_cause), std::move(recovery_cause)) {}

    const char *what() const noexcept override {
        if (has_fixed_msg_) return fixed_msg_.data();
        return dyn_msg_.empty() ? q4::error::what() : dyn_msg_.c_str();
    }

    const std::vector<BatchCancelSlotReport> &reports() const noexcept { return reports_; }
    bool final_selection_restored() const noexcept { return final_selection_restored_; }
    std::exception_ptr primary_cause() const noexcept { return primary_cause_; }
    std::exception_ptr recovery_cause() const noexcept { return recovery_cause_; }
    bool any_unresolved() const noexcept {
        for (const auto &r : reports_) {
            if (r.outcome == BatchCancelSlotOutcome::Unresolved) return true;
        }
        return false;
    }

    BatchCancelSlotOutcome outcome_for_slot(uint32_t slot, uint32_t *pos_before_out = nullptr) const noexcept {
        bool found = false;
        BatchCancelSlotOutcome out = BatchCancelSlotOutcome::Unresolved;
        uint32_t pos = 0u;
        for (const auto &r : reports_) {
            if (r.slot == slot) {
                if (!found) {
                    found = true;
                    out   = r.outcome;
                    pos   = r.pos_before;
                } else if (r.outcome != out || r.pos_before != pos) {
                    if (pos_before_out) *pos_before_out = 0u;
                    return BatchCancelSlotOutcome::Unresolved;
                }
            }
        }
        if (!found) {
            if (pos_before_out) *pos_before_out = 0u;
            return BatchCancelSlotOutcome::Unresolved;
        }
        if (pos_before_out) *pos_before_out = pos;
        return out;
    }

private:
    std::array<char, 512>              fixed_msg_{};
    bool                               has_fixed_msg_            = false;
    std::string                        dyn_msg_;
    std::vector<BatchCancelSlotReport> reports_;
    bool                               final_selection_restored_ = true;
    std::exception_ptr                 primary_cause_;
    std::exception_ptr                 recovery_cause_;
};

BatchMtpVerifyResult run_verify_batch_mtp(const std::vector<BatchMtpVerifyItem> &items, uint32_t vocab_size,
                                          bool auto_rewind, const char *caller_tag,
                                          const VerifyBatchCallbacks &cb);

// Persistent worker thread pool for parallel CPU B=2..8 multi-slot decode.
class BatchThreadPool {
public:
    explicit BatchThreadPool(size_t n_workers);
    ~BatchThreadPool();

    BatchThreadPool(const BatchThreadPool &)            = delete;
    BatchThreadPool &operator=(const BatchThreadPool &) = delete;

    void run(size_t total_lanes, const std::function<void(size_t)> &work);

private:
    std::vector<std::thread>           workers_;
    std::mutex                         mu_;
    std::condition_variable            cv_work_;
    std::condition_variable            cv_done_;
    const std::function<void(size_t)> *fn_ptr_     = nullptr;
    std::exception_ptr                 worker_err_ = nullptr;
    size_t                             n_tasks_    = 0;
    size_t                             done_count_ = 0;
    uint64_t                           epoch_      = 0;
    bool                               stop_       = false;
};

// Surgical adapter helpers for plugin_backend::step_batch and plugin_backend::append_batch.
struct PluginBatchOps {
    const q4::backend_info *info        = nullptr;
    bool                    has_steer   = false;
    std::function<void(int32_t)>                       require_seq;
    std::function<int64_t(int32_t)>                    get_seq_len;
    std::function<void(int32_t, int64_t)>              add_seq_len;
    std::function<BatchDecodeResult(const std::vector<BatchDecodeItem> &)>            decode_batch;
    std::function<BatchMtpVerifyResult(const std::vector<BatchMtpVerifyItem> &, bool)> verify_batch;
    // Optional invalidation callback invoked on affected sequences if a multi-chunk
    // batch fails mid-way or a backend callback returns a malformed output shape.
    std::function<void(int32_t)>                       invalidate_seq;
    // Optional absolute length restoration and non-throwing quarantine fallback (Finding 09).
    std::function<void(int32_t, int64_t)>              set_seq_len;
    std::function<void(int32_t)>                       quarantine_seq;
    // Optional local unusable-sequence registry, fixed bitmap, and stable owner lifetime
    // token / key (Findings 09, 40, 46; never falls back to transient counter addresses).
    std::unordered_set<int32_t>                       *unusable_seqs   = nullptr;
    UnusableSlotBitmap                                *unusable_bitmap = nullptr;
    const void                                        *owner_key       = nullptr;
    uint64_t                                           owner_token     = 0u;
};

void dispatch_plugin_step_batch(const std::vector<q4::step_input> &in, const PluginBatchOps &ops,
                                uint64_t &inputs_counter);

// Returns true if handled via batched verify_batch; false if caller should fall back to q4::backend::append_batch.
bool dispatch_plugin_append_batch(const std::vector<q4::append_entry> &entries, const PluginBatchOps &ops,
                                  uint64_t &inputs_counter);

// --- Serve-session #2199 DS4 ParLookupGate & #2241 NemoChonk JSON lookup controller ---
enum class NcLookupJsonMode : uint8_t {
    Disabled             = 0,  // unset, "0", "off", "false", "no"
    DynamicJsonStringOnly = 1, // "1", "on", "true", "yes" (JSON-escaped tool-call prompt lookup without static dict)
    StaticDictSpec       = 2,  // inline JSON "{...}"/"[...]" or path to static dict JSON file
};

NcLookupJsonMode classify_nc_lookup_json_spec(const std::string &spec);

struct ServeParallelLookupState {
    bool                                      is_ds4 = false;
    bool                                      is_nc  = false;
    bool                                      nc_json_string_lookup = false;
    q4::par_lookup_gate                       ds4_par_gate{};
    std::shared_ptr<q4::nc_json_lookup_table> nc_lookup_table;

    void init(const std::string &engine_kind, const std::string &arch,
              bool has_ds4_cfg, const q4::par_lookup_gate_config &ds4_cfg,
              const std::string &nc_lookup_json);

    void adjust_draft_params(q4::draft_params &dp, bool opt_lookup) const;
    bool has_nc_table() const { return nc_lookup_table != nullptr; }
    std::unique_ptr<q4::nc_json_lookup_drafter> make_nc_drafter(const q4::draft_params &dp) const;
};

}  // namespace maya::exec
