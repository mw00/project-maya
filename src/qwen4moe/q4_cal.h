// Project Maya - qwen4moe
//
// The calibration store: the numbers a PC measured for one model file, kept beside the model and read again by the
// setup (tools/qwen4moe_cal.py, tools/qwen4moe_setup.py) and by the engine at its start (docs/QWEN4MOE_PLAN.md 3A
// "Calibration", checklist 9.4 and 9.5).
//
// ONE FILE, ONE RECORD A LINE. `--cal-file` names it; the setup keeps one file a quant
// (<model folder>/maya-qwen4moe/qwen4moe-calibration[-<quant>].txt), so a folder that holds several quants holds one
// store each. A record line is a kind and then key=value fields:
//
//   drafting model=<file>:<bytes> backend=<name> engine=<version> host=<key> choice=<c> spec_min_p=<p> tok_s=<x> ...
//   run      model=<file>:<bytes> backend=<name> engine=<version> host=<key> quant=<q> cpu_threads=<n> ...
//
// The kind names what was measured and who writes it: `drafting` is the start's drafting choice (q4_draft_cal), `run`
// is what tools/calibrate_qwen4moe.py measured for the CPU backend (threads, prompt chunk, the speeds); a GPU backend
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
// setup names them from the store's path (tools/qwen4moe_setup.py profile_path), one file each, so removing a
// calibration removes what was learned for it too and not what another quant's record learned.
//
// A STORE THAT IS NOT THERE, cannot be read, or holds damaged lines is never a failure: each is a warning (once)
// and the start goes on with the flags' defaults. Writes are atomic (a temporary file beside it, flushed to the disk
// and renamed over), so a start that dies mid-write leaves the old store whole.

#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>
#include <utility>
#include <vector>

namespace q4 {

class backend;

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

// The record of `kind` for this model, backend, engine and host. The last matching record wins; a record of the same
// key but another host or engine is skipped (stale). A line of this kind that cannot be parsed, and a file that
// cannot be read once it exists, set `warn` (one line) and are skipped. No file: false, no warning.
bool cal_get(const std::string & path, const std::string & kind, const std::string & model_key,
             const std::string & backend_name, const std::string & engine, cal_record & out,
             std::string * warn = nullptr, const std::string & gpu = "", const std::string & driver = "");

// Adds `in` (its kind, model, backend and engine set by the caller; host= is set here to this PC's key, and the
// fields are written in their order), replacing the record with the same key; every other line stays, in order.
// Atomic: written under a temporary name beside `path` and renamed over it. False, `warn` and the store untouched
// when it cannot be written.
bool cal_put(const std::string & path, const cal_record & in, std::string * warn = nullptr,
             const std::string & gpu = "", const std::string & driver = "");

// The store's lines (the file's text; empty when it is not there). For a tool that shows or edits it as text.
std::vector<std::string> cal_lines(const std::string & path);

// GPU auto-calibration (`gpu_run` record): measures & caches optimal prefill_chunk and hybrid PCIe/CPU expert split
// (when RAM-tier experts exist), keyed by model, backend, engine version, and GPU/driver host hash.
struct gpu_cal_options {
    std::string cal_file;
    std::string model_key;
    bool        recalibrate         = false;
    bool        prefill_chunk_given = false;
    int64_t     prefill_chunk       = 512;
    bool        pcie_share_given    = false;
    float       pcie_share          = 1.0f;
};

struct gpu_cal_result {
    bool    loaded        = false;  // loaded from fresh cached gpu_run record
    bool    measured      = false;  // measured on this start
    bool    saved         = false;  // persisted atomically to cal_file
    int64_t prefill_chunk = 512;
    float   pcie_share    = 1.0f;
    double  decode_tok_s  = 0.0;
    double  prefill_tok_s = 0.0;
};

gpu_cal_result run_gpu_calibration(backend & be, const gpu_cal_options & opt, std::ostream & log);

}  // namespace q4
