// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// The calibration store: the numbers a PC measured for one model file, kept beside the model and read again by the
// setup (calibration and setup tools) and by the engine at its start.
//
// ONE FILE, ONE RECORD A LINE. `--cal-file` names it; the setup keeps one file a quant
// (<model folder>/maya-<module>/<module>-calibration[-<quant>].txt), so a folder that holds several quants holds one
// store each. A record line is a kind and then key=value fields:
//
//   drafting model=<file>:<bytes> backend=<name> engine=<version> host=<key> choice=<c> spec_min_p=<p> tok_s=<x> ...
//   run      model=<file>:<bytes> backend=<name> engine=<version> host=<key> quant=<q> cpu_threads=<n> ...
//
// The kind names what was measured and who writes it: `drafting` is the start's drafting choice (q4_draft_cal), `run`
// is what the calibration tool measured for the CPU backend (threads, prompt chunk, the speeds); a GPU backend
// adds its own kinds (the PCIe/CPU split, the chunk, the expert cache) with cal_put, and nothing else changes.
//
// THE KEY OF A RECORD is what it was measured for, and a record whose key is not this start's is stale - it is read as
// absent, never used as a number:
//   - host: the PC. cal_host_key() hashes the CPU's model name, the RAM, and the devices and driver of a GPU backend
//     (the CPU path: "none"). A new GPU, a new driver or another CPU therefore invalidates every record. A GPU
//     backend passes its own strings to cal_get/cal_put (the hook); the CPU backend leaves them empty.
//   - engine: the engine's version (q4_serve.h). A record measured by another build is not used.
//   - model: the file's name and byte count (cal_model_key) - a replaced or re-quantised file has another key.
//   - backend: "cpu", "cuda", "hip", "sycl" - a number measured on the CPU means nothing on a GPU.
// Fields this build does not know are kept, so a newer tool's record loses nothing when an older engine rewrites a
// record of another kind, and comments and lines of other kinds stay where they are.
//
// FILES LEARNED AT RUN TIME (the expert profile a GPU backend keeps) go BESIDE the store, in the same folder: the
// setup names them from the store's path (the setup tool's profile_path), one file each, so removing a
// calibration removes what was learned for it too and not what another quant's record learned.
//
// A STORE THAT IS NOT THERE, cannot be read, or holds damaged lines is never a failure: each is a warning (once)
// and the start goes on with the flags' defaults. Writes are atomic (a temporary file beside it, flushed to the disk
// and renamed over), so a start that dies mid-write leaves the old store whole.

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace q4 {

// One line of the store: its kind and its `key=value` fields, in the file's order.
struct cal_record {
    std::string                                      kind;
    std::vector<std::pair<std::string, std::string>> fields;

    // The field's value, or nullptr.
    const std::string * find(const std::string & name) const;
    // The field as text (`fallback` when it is not there).
    std::string         str(const std::string & name, const std::string & fallback = "") const;
    // The field as a number; false when it is not there or not a finite number this type holds.
    bool                number(const std::string & name, double & out) const;
    bool                integer(const std::string & name, int64_t & out) const;
    // The field set to `value` (replacing it where it is, appending it otherwise).
    void                set(const std::string & name, const std::string & value);
    // One line of the store's text, as cal_put writes it (`host` is added by cal_put).
    std::string         line() const;
};

// The PC's part of a record's key, 16 lowercase hex digits: FNV-1a-64 over
// `cpu=<cpu> ram=<n>GiB gpu=<gpu> driver=<driver>` (the text cal_host_text returns, with ' ', '\t', '=' and '|' as '_'
// in every part). CPU: /proc/cpuinfo's model name (busybox's `Hardware` line when there is none), or on Windows the
// registry's ProcessorNameString; RAM: /proc/meminfo's MemTotal in whole GiB, or on Windows GlobalMemoryStatusEx's
// total physical memory; `gpu` and `driver`: what the backend passes - "none" on the CPU path (the hook: a GPU
// backend passes the devices it runs on and the driver's version, e.g. cal_host_key("RTX 4090 x2", "595.58")). On a
// system that cannot tell (neither /proc nor the Windows calls), every part is "unknown": the key then matches every
// PC of it, since nothing there can tell them apart - a record is still checked against its engine version, model
// and backend.
std::string cal_host_key(const std::string & gpu = "", const std::string & driver = "");
// The same parts as text, for a log line: `cpu=<cpu> ram=<n>GiB gpu=<gpu> driver=<driver>`.
std::string cal_host_text(const std::string & gpu = "", const std::string & driver = "");

// A model file's part of a record's key: its file name and byte count, `name.gguf:123456789`, with ' ', '=', '\t'
// and '|' as '_' (a GGUF's name may hold any of them). A file that cannot be read: `name.gguf:0`.
std::string cal_model_key(const std::string & path);
// P1-07: Content-bound model key for generic run calibration hints: binds leaf + byte count to actual
// verified content digest so two distinct models with the same filename and byte size never collide.
std::string cal_model_key_with_digest(const std::string & path, const std::string & content_digest);

// The record of `kind` for this model, backend, engine and host. For `kind == "drafting"`,
// returns the committed-record view (agreeing with `cal_read_status`: consulting `<path>.tx`
// and `<path>.neg` so uncommitted staged writes are never exposed). For other kinds, the last
// matching record wins. A record of the same key but another host or engine is skipped (stale).
// No file: false, no warning.
bool cal_get(const std::string & path, const std::string & kind, const std::string & model_key,
             const std::string & backend_name, const std::string & engine, cal_record & out,
             std::string * warn = nullptr, const std::string & gpu = "", const std::string & driver = "");

// Raw file inspection helper: reads the last matching line directly from `path` without
// consulting drafting commit-log/sidecar state (explicitly separated from committed `cal_get`).
bool cal_get_raw(const std::string & path, const std::string & kind, const std::string & model_key,
                 const std::string & backend_name, const std::string & engine, cal_record & out,
                 std::string * warn = nullptr, const std::string & gpu = "", const std::string & driver = "");

// Committed-record lookup for `kind == "drafting"` implemented in q4_draft_cal.cpp and called
// by `cal_get` so both APIs share one exact committed-record view.
bool cal_get_committed_drafting(const std::string & path, const std::string & model_key,
                                const std::string & backend_name, const std::string & engine,
                                cal_record & out, std::string * warn = nullptr,
                                const std::string & gpu = "", const std::string & driver = "");

// Adds `in` (its kind, model, backend and engine set by the caller; host= is set here to this PC's key, and the
// fields are written in their order), replacing the record with the same key; every other line stays, in order.
// Atomic: written under a temporary name beside `path` and renamed over it. False, `warn` and the store untouched
// when it cannot be written.
bool cal_put(const std::string & path, const cal_record & in, std::string * warn = nullptr,
             const std::string & gpu = "", const std::string & driver = "");

// Cross-process + in-process exclusive transaction lock shared across all calibration
// writers/readers (q4_cal.cpp and q4_draft_cal.cpp) via `<store_path>.lock`.
class cal_file_lock {
public:
    cal_file_lock() = default;
    // When `for_write` is true, parent directories are created and failing to acquire the
    // OS lock sets `warn` and leaves `ok() == false`. When `for_write` is false, a missing
    // or read-only parent does not create directories and allows read-only inspection while
    // still failing closed on symlink/reparse lock targets.
    explicit cal_file_lock(const std::string & store_path, bool for_write = true, std::string * warn = nullptr);
    ~cal_file_lock();

    cal_file_lock(const cal_file_lock &) = delete;
    cal_file_lock & operator=(const cal_file_lock &) = delete;

    bool ok() const noexcept { return ok_; }
    bool has_os_lock() const noexcept { return os_locked_; }
    bool lock_absent() const noexcept { return lock_absent_; }
    // P1-06: True when a read-only lock observed that neither store nor sidecar existed and
    // no OS lock could be created (e.g. missing parent or read-only dir). Callers MUST return
    // a definite absent snapshot immediately without opening later arrivals!
    bool store_definitely_absent() const noexcept { return definite_absent_; }

private:
    void unlock() noexcept;

    bool     ok_              = false;
    bool     os_locked_       = false;
    bool     lock_absent_     = false;
    bool     definite_absent_ = false;
    bool     has_inproc_      = false;
    intptr_t os_handle_       = -1;
};

// P1-05: Deterministic durability fault-injection hook for verifying pre-rename, post-rename,
// post-unlink, pre-commit, post-write, flush, close, and rollback failure handling with
// independent fresh readers (null in production).
enum class cal_durability_stage : uint8_t {
    post_rename_parent_fsync = 1,
    post_unlink_parent_fsync = 2,
    pre_rename_write         = 3,
    pre_commit_tx            = 4,
    post_commit_write_tx     = 5,
    commit_flush_tx          = 6,
    commit_close_tx          = 7,
    commit_rollback_tx       = 8,
};
using cal_durability_fault_hook = bool (*)(cal_durability_stage stage, const std::string & path);
void set_cal_durability_fault_hook(cal_durability_fault_hook hook) noexcept;

// P1-05: Explicit outcome classification for commit-log appends distinguishing a completed
// commit, a completed commit followed by a close warning, a definitely uncommitted append,
// and an uncertain outcome after an unsuccessful rollback.
enum class cal_append_outcome : uint8_t {
    committed               = 0,
    committed_close_warning = 1,
    uncommitted             = 2,
    uncertain               = 3,
};

// Exclusive no-follow atomic file replacement shared by q4_cal and q4_draft_cal:
// rejects symlink/reparse targets, writes via O_CREAT|O_EXCL|O_NOFOLLOW (or CREATE_NEW),
// flushes/fsyncs the file, atomically replaces `path`, and fsyncs the parent directory on POSIX.
bool cal_atomic_write_exclusive(const std::string & path, const std::string & text, std::string * warn = nullptr);

// R8-P1-01: Under the writer lock, truncates and syncs a commit log back to the last complete
// newline boundary (or 0 bytes for an incomplete first line) without appending a newline.
bool cal_truncate_to_complete_line_boundary(const std::string & path, std::string * warn = nullptr);

// P1-05: Single durable publication point for calibration commits: appends a single
// newline-terminated record to an already-existing, already-directory-synced regular file
// (rejecting symlinks/reparse points), durably flushes/fsyncs, and checks & syncs rollback
// truncation on failure.
cal_append_outcome cal_append_durable_line_ex(const std::string & path, const std::string & line,
                                              std::string * warn = nullptr);
bool cal_append_durable_line(const std::string & path, const std::string & line, std::string * warn = nullptr);

// Syncs the parent directory of `path` on POSIX (no-op success on Windows) so file removal
// or replacement is durable across crashes.
bool cal_sync_parent_dir(const std::string & path, std::string * warn = nullptr);

// The store's lines (the file's text; empty when it is not there). For a tool that shows or edits it as text.
std::vector<std::string> cal_lines(const std::string & path);

}  // namespace q4
