// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// maya-core --check-file (plan step 8.0): is a GGUF file set in the format of llama.cpp c1ba741d?
//
// The check reads only the files' headers - every split part, a separate n-gram table (engram file), the MTP file,
// the mmproj - and holds them against tools/qwen4/spec_manifest.json, which tools/qwen4/make_spec_manifest.py
// writes from the c1ba741d sources (every key the loader reads, every tensor with its shape as a function of the
// hparams, the layout rules, the allowed tensor types). Only the manifest, including the template digest, is built in.
//
// It prints one line per missing, unknown or mismatched key, tensor or rule, a few lines of facts per model (the
// chat template against Qwen4-35B-A3B.jinja, which quant it is and its tensor type mix, the VRAM and RAM its weights
// take), then one verdict line. Exit status: 0 clean; 1 something is missing, unknown or mismatched, or the file is
// refused (the dense Qwen4: maya-core runs the MoE model only, plan decision 3); 2 a file cannot be read, or a
// bad command line.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace q4 {
namespace check {

// the llama.cpp revision the manifest describes (INFO spec_ref=, the start log)
constexpr const char * k_spec_ref = "c1ba741d";

enum exit_code : int {
    k_clean      = 0,  // everything is in the c1ba741d format
    k_mismatch   = 1,  // missing, unknown or mismatched keys, tensors or rules; or a refused file
    k_unreadable = 2,  // a file cannot be read (or is no GGUF file), or a bad command line
};

struct options {
    std::vector<std::string> files;          // the files, in any mix (see usage())
    std::vector<std::string> ple;            // --ple FILE: an extra table given to every model, as llama.cpp's --ple
    bool                     headers_only = false;  // --headers-only: header stubs, no tensor data to look for
    std::string              manifest_path;  // --manifest FILE: another manifest than the built-in one
    std::string              template_path;  // --template FILE: compare against this file instead of the digest
};

// Checks the files and writes the report to out; returns an exit_code.
int run(const options & opt, std::ostream & out);

// The command line after "maya-core": args holds every word, "--check-file" among them.
int main_check_file(const std::vector<std::string> & args, std::ostream & out, std::ostream & err);

// The same from main()'s argc / argv (on Windows the words are taken again from the wide command line, so that
// paths keep their UTF-8 spelling whatever the console's code page).
int main_check_file(int argc, char ** argv);

const char * usage();

// --- the pieces the tests use ---------------------------------------------------------------------------------

// A JSON value: objects keep their order, integers stay exact (u64 included).
struct json {
    // user-provided: with a defaulted one, clang (icpx) with libstdc++ 13 in C++20 instantiates the vector of pairs
    // below while json is still incomplete, and fails
    json() {}

    enum kind_t { null_v, bool_v, int_v, num_v, str_v, arr_v, obj_v };
    kind_t                                    kind = null_v;
    bool                                      b    = false;
    int64_t                                   i    = 0;      // int_v (a u64 above INT64_MAX keeps its bits)
    bool                                      big  = false;  // int_v above INT64_MAX: read it with u64()
    double                                    d    = 0;      // num_v, and int_v as a double
    std::string                               s;
    std::vector<json>                         a;
    std::vector<std::pair<std::string, json>> o;

    const json * find(const std::string & key) const;  // nullptr when absent or not an object
    const json & at(const std::string & key) const;    // throws when absent
    uint64_t     u64() const { return (uint64_t) i; }
    bool         is_int() const { return kind == int_v; }
};

json        parse_json(const std::string & text);  // throws std::runtime_error with the byte offset
std::string sha256_hex(const void * data, size_t n);
uint64_t    fnv1a64(const std::string & s);

const std::string & builtin_manifest();  // tools/qwen4/spec_manifest.json as built in

// The layout rule ids the check implements (the manifest's layout_rules must all be among them).
std::vector<std::string> implemented_layout_rules();

// Every expression of a manifest parses, every function and variable it uses exists: "" or what is wrong.
std::string validate_manifest(const std::string & manifest_text);

// --- Phase 5B H3: Path-bound shard SHA-256 and rooted stable-handle verification ------------------------------

// Normalizes a model-relative path to POSIX '/' separators while rejecting empty strings,
// control characters, absolute paths, Windows drive/UNC prefixes, alternate data streams,
// '.' / '..' traversal segments, empty segments, trailing dots/spaces, and reserved Windows names.
bool normalize_relative_path(const std::string & raw, std::string & out_norm, std::string * err = nullptr);

// Validates a 64-character hexadecimal SHA-256 string (and outputs lowercase hex if requested).
bool is_valid_sha256_hex(const std::string & hex, std::string * out_lower = nullptr);

// Parses a split shard suffix (-NNNNN-of-MMMMM.gguf or .gguf_file) from a normalized relative path.
bool parse_shard_filename(const std::string & rel_path, std::string & group_prefix,
                          uint32_t & ordinal, uint32_t & count);

// Returns true when a normalized path looks like a malformed split shard filename
// (e.g. bad digit width, 0 ordinal/count, ordinal > count, or non-numeric -of- suffix).
bool is_malformed_split_filename(const std::string & rel_path);

// Verifies whether `sha256_hex` matches an approved SHA-256 string or array for the exact
// normalized relative path in the manifest (NO basename fallback). When `expected_revision`
// is non-empty, the manifest's `known_files.revision` must also match exactly.
bool verify_known_sha256(const std::string & relative_path, const std::string & sha256_hex,
                         const std::string & manifest_text = std::string(),
                         const std::string & expected_revision = std::string());

}  // namespace check

namespace h3 {

struct verified_os_handle_factory;

// RAII owner of a verified OS file or directory handle (POSIX fd / Win32 HANDLE),
// kept open from H3 verification through mapping, load, and reuse.
struct verified_os_handle {
    verified_os_handle() = default;
    ~verified_os_handle();
    verified_os_handle(const verified_os_handle &) = delete;
    verified_os_handle & operator=(const verified_os_handle &) = delete;

    bool     valid() const noexcept;
    intptr_t native_handle() const noexcept { return handle_; }
    // Duplicates the OS handle (FD_CLOEXEC / DuplicateHandle) so downstream mappers
    // bind directly to the verified kernel file object without pathname re-open.
    intptr_t duplicate_native_handle() const noexcept;
    // Per-handle mutex serializing cursor save/seek/read/restore on platforms without pread (Windows; P1-01).
    std::mutex & io_mutex() const noexcept { return io_mu_; }

private:
    friend struct verified_os_handle_factory;
    intptr_t           handle_ = -1;
    mutable std::mutex io_mu_;
};

struct file_identity {
    bool     valid      = false;
    uint64_t dev_or_vol = 0;   // POSIX st_dev / Windows dwVolumeSerialNumber
    uint64_t ino_or_idx = 0;   // POSIX st_ino / Windows (nFileIndexHigh << 32) | nFileIndexLow
    uint64_t size       = 0;
    int64_t  mtime_ns   = 0;

    bool same_object(const file_identity & o) const noexcept {
        return valid && o.valid && dev_or_vol == o.dev_or_vol && ino_or_idx == o.ino_or_idx &&
               size == o.size && mtime_ns == o.mtime_ns;
    }
    bool same_inode(const file_identity & o) const noexcept {
        return valid && o.valid && dev_or_vol == o.dev_or_vol && ino_or_idx == o.ino_or_idx;
    }
};

struct verified_shard_member {
    std::string                         rel_path;
    std::string                         role;
    std::string                         group_id;
    std::string                         revision;
    uint32_t                            shard_ordinal        = 0;
    uint32_t                            shard_count          = 0;
    uint64_t                            size                 = 0;
    std::string                         sha256;
    size_t                              matched_digest_index = 0;
    file_identity                       identity;
    std::shared_ptr<verified_os_handle> handle;  // kept open through mapping/load/reuse
    // F5: Explicit CLI companion drafters outside verified_root are validated and pinned
    // against their own rooted parent directory without weakening in-root traversal guards.
    std::string                         external_root;
    std::string                         external_leaf;
    file_identity                       external_root_identity;
    std::shared_ptr<verified_os_handle> external_root_handle;
    std::string                         release_choice_id = {};
    std::vector<std::string>            shared_choices    = {};

    std::string display_path(const std::string & default_root) const {
        if (!external_root.empty() && !external_leaf.empty()) {
            return external_root + "/" + external_leaf;
        }
        return default_root + "/" + rel_path;
    }
};

enum class proof_kind : uint8_t {
    unverified       = 0,
    local_unapproved = 1,
    approved_release = 2,
    approved_file    = 3,
};

const char * proof_kind_name(proof_kind kind) noexcept;

enum class container_kind : uint8_t {
    unknown = 0,
    gguf    = 1,
    fitq    = 2,
    exl3    = 3,
};

struct trusted_release_provenance {
    bool        valid = false;
    std::string manifest_text;      // exact manifest text used to derive choice (empty -> builtin)
    std::string manifest_sha256;    // SHA-256 of the resolved manifest source text
    std::string model_id;
    std::string approved_revision;
    std::string release_choice_id;
};

struct verified_shard_set {
    bool                                ok   = false;
    proof_kind                          kind = proof_kind::unverified;
    container_kind                      primary_container_kind = container_kind::unknown;
    std::string                         primary_rel_path;
    std::string                         verified_root;
    file_identity                       root_identity;
    std::shared_ptr<verified_os_handle> root_handle;  // kept open through reuse
    std::string                         model_id;
    std::string                         approved_revision;
    std::string                         release_choice_id;
    bool                                reject_unexpected_files = true;
    trusted_release_provenance          trusted_release;
    std::vector<verified_shard_member>  members;
    std::string                         error;

    bool is_approved_release() const noexcept { return ok && kind == proof_kind::approved_release; }
    void release_handles() noexcept;
    const verified_shard_member * find_member(const std::string & rel_path) const noexcept;
};

}  // namespace h3

namespace check {

using h3::container_kind;
using h3::proof_kind;
using h3::proof_kind_name;
using h3::trusted_release_provenance;
using h3::verified_os_handle;
using h3::file_identity;
using h3::verified_shard_member;
using h3::verified_shard_set;

struct shard_member_spec {
    std::string              rel_path;         // exact relative path under model_root
    uint64_t                 expected_size = 0;
    bool                     has_size      = false;
    std::vector<std::string> approved_sha256;  // approved 64-hex digests for this rel_path + revision
    uint32_t                 shard_ordinal = 0; // 1-based ordinal (0 if non-sharded companion)
    uint32_t                 shard_count   = 0; // total shard count (0 if non-sharded companion)
    std::string              role          = "model";
    std::string              group_id;         // explicit shard group ID (enables approved mixed-name Engram groups)
    std::string              release_choice_id; // optional per-member release choice (retained for manifest comparison)
    std::string              revision;         // optional per-member revision (must match approved_revision)
    bool                     required      = true;
    std::vector<std::string> shared_choices = {}; // optional explicit companion shared_choices list (precedes raw label)
};

struct shard_set_spec {
    std::string                    model_root;        // local directory root
    std::string                    model_id;          // optional bound production model package ID
    std::string                    approved_revision; // required approved revision (no cross-revision mixing)
    std::string                    release_choice_id; // optional complete release choice identifier
    std::vector<shard_member_spec> members;           // complete expected relative-path shard + companion set
    std::vector<std::string>       required_companion_roles; // mandatory companion roles (e.g. "ple", "engram", "mtp")
    bool                           require_exact_size      = false;
    bool                           require_primary_model   = true;
    bool                           reject_unexpected_files = true;
    bool                           complete_release_roster = false; // P1-02: defaults to file approval, not release!
    trusted_release_provenance     trusted_release;
};

// Builds a path-bound shard_set_spec from a manifest's known_files for the exact normalized
// relative paths (verifying revision agreement, release choice compatibility, exact sizes,
// mandatory primary/companion roles, and no basename fallback).
bool build_shard_set_from_manifest(const std::string & model_root,
                                   const std::string & approved_revision,
                                   const std::vector<std::string> & selected_rel_paths,
                                   shard_set_spec & out,
                                   std::string & err_out,
                                   const std::string & manifest_text = std::string(),
                                   const std::string & model_id = std::string(),
                                   const std::string & release_choice_id = std::string());

// Derives a complete compatible release choice directly from a manifest's known_files.
// Requires an explicit non-empty `release_choice_id` (no whole-revision unlabelled fallback),
// enforces model membership when `model_id` is non-empty, and admits optional explicitly
// requested compatible `companion_rel_paths` (e.g. MTP/, engram/, mmproj) from the same revision.
bool build_release_choice_from_manifest(const std::string & model_root,
                                        const std::string & approved_revision,
                                        const std::string & release_choice_id,
                                        shard_set_spec & out,
                                        std::string & err_out,
                                        const std::string & manifest_text = std::string(),
                                        const std::string & model_id = std::string(),
                                        const std::vector<std::string> & companion_rel_paths = {});

// Verifies every expected file once via a stable component-anchored OS handle (no symlinks/junctions,
// no traversal, no duplicates/case collisions/hard-link aliases, complete 1..N shard ordinals,
// exact sizes/digests, mandatory primary+companion roles, and optional rejection of unexpected files),
// retaining open OS handles on the root and every verified member.
verified_shard_set verify_rooted_shard_set(const shard_set_spec & spec);

// Revalidates a previously verified member or full shard set at load/reuse time using a stable
// component-anchored no-follow handle, verifying that the root, open member handles, object
// identities, full directory inventory (when reject_unexpected_files was set), and content hash
// (when rehash_content is true) remain unchanged.
bool revalidate_verified_member(const verified_shard_set & verified,
                                const std::string & rel_path,
                                std::string & err_out,
                                bool rehash_content = true);

bool revalidate_verified_shard_set(const verified_shard_set & verified,
                                   std::string & err_out,
                                   bool rehash_content = true);

// Explicitly re-establishes a previously verified shard set after moving its directory to
// `new_model_root`, re-anchoring and re-verifying every exact member size, digest, and inventory.
verified_shard_set rebind_moved_shard_set(const verified_shard_set & previous,
                                          const std::string & new_model_root);

// Builds and verifies a rooted handle-backed shard set for a live local model input
// (primary file + split parts including sibling MTP/Q8_0/engram and mixed-name splits +
// explicit companions such as PLE/MTP/mmproj/drafter) with open handles kept alive for
// gguf_model_file::open_verified(). Proof kind is explicitly `proof_kind::local_unapproved`
// (NOT `approved_release`). By default `compute_hash` is false so unapproved local launches
// validate fast `(dev, ino, size, mtime_ns)` metadata without full-file SHA-256 passes;
// callers needing cryptographic digests pass `compute_hash = true`.
verified_shard_set verify_local_model_files(const std::string & primary_path,
                                            const std::vector<std::string> & extra_paths,
                                            const std::string & ple_path,
                                            const std::string & mtp_path,
                                            const std::string & mmproj_path,
                                            const std::string & model_id = std::string(),
                                            const std::string & revision = "local-verified",
                                            const std::string & drafter_path = std::string(),
                                            bool auto_pair_companions = true,
                                            bool compute_hash = false);

// Builds and verifies a rooted handle-backed proof for a FITQ/EXL3 checkpoint file or
// directory plus optional companions (PLE/MTP/mmproj/drafter) without symlink traversal.
// By default `compute_hash` is false for fast metadata-only local startup.
verified_shard_set verify_local_container_files(const std::string & container_path,
                                                const std::string & ple_path = std::string(),
                                                const std::string & mtp_path = std::string(),
                                                const std::string & mmproj_path = std::string(),
                                                const std::string & drafter_path = std::string(),
                                                const std::string & model_id = std::string(),
                                                const std::string & revision = "local-verified",
                                                bool compute_hash = false);

// R4-P1-03: Separate accounting of digest input bytes (H3 verification + POSIX snapshot digest)
// and POSIX snapshot copy bytes.
uint64_t verified_hash_bytes_total() noexcept;
void     reset_verified_hash_bytes_total() noexcept;
uint64_t verified_snapshot_copy_bytes_total() noexcept;
uint64_t verified_snapshot_hash_bytes_total() noexcept;
void     add_verified_snapshot_copy_bytes(uint64_t n) noexcept;
void     add_verified_snapshot_hash_bytes(uint64_t n) noexcept;
void     reset_verified_io_counters() noexcept;

// P1-01: Shared canonical bound-model-id check used by both inspect.cpp and q4_model.cpp.
// Exact canonical lowercase equality only (rejects alternate spellings such as "QWEN4MOE" or "qwen4").
bool validate_canonical_bound_model_id(const std::string & bound_id,
                                       const std::string & expected_canonical_id,
                                       std::string & err_out);

// P0-05: Canonical shared CLI option, operand, and mode-ownership table used by both main() and --check-file parsers.
enum class cli_opt_owner : uint8_t {
    main_only       = 0,
    check_file_only = 1,
    shared_meta     = 2,  // --help, -h
    shared_both     = 3,  // --ple
};

enum cli_mode_bit : uint32_t {
    cli_mode_meta          = 1u << 0,   // --help, -h, --version, --licence, --license
    cli_mode_list          = 1u << 1,   // --backends, --packs
    cli_mode_inspect       = 1u << 2,   // --inspect
    cli_mode_module_check  = 1u << 3,   // --module-check
    cli_mode_backend_probe = 1u << 4,   // --backend-probe
    cli_mode_exact_suite   = 1u << 5,   // --exact-suite
    cli_mode_probe         = 1u << 6,   // --probe
    cli_mode_plan          = 1u << 7,   // --plan
    cli_mode_kv_caps       = 1u << 8,   // --kv-capabilities
    cli_mode_sampler_test  = 1u << 9,   // --sampler-test
    cli_mode_serve         = 1u << 10,  // --serve
    cli_mode_info          = 1u << 11,  // --info
    cli_mode_ids           = 1u << 12,  // --ids, --prompt-ids, --tokens
    cli_mode_ppl           = 1u << 13,  // --ppl
    cli_mode_kld           = 1u << 14,  // --kld, --kld-tokens
    cli_mode_bench_lane    = 1u << 15,  // --bench-lane
    cli_mode_encode_image  = 1u << 16,  // --encode-image
    cli_mode_check_file    = 1u << 17,  // --check-file
};

constexpr uint32_t cli_mode_model_exec =
    cli_mode_serve | cli_mode_info | cli_mode_ids | cli_mode_ppl | cli_mode_kld | cli_mode_bench_lane;
constexpr uint32_t cli_mode_all = 0xFFFFFFFFu;

struct cli_opt_spec {
    const char *  name;
    int8_t        operands;  // 0 = flag, 1 = 1 operand, 2 = 2 operands, -1 = optional 1 operand
    cli_opt_owner owner;
    uint32_t      allowed_modes;
};

const cli_opt_spec * find_cli_opt(const std::string & tok);
bool                 is_known_cli_opt(const std::string & tok);
bool                 is_cli_option_token(const std::string & tok);
// Consumes `spec.operands` operand tokens from `args` starting after index `idx` (advancing `idx`),
// rejecting missing operands and any known/long option token in operand position.
bool                 consume_cli_operands(const cli_opt_spec & spec,
                                          const std::vector<std::string> & args,
                                          size_t & idx,
                                          std::vector<std::string> & out_vals,
                                          std::string & err_out);

// P1-01 + R5-P1-03: Inspects 4-byte magic or reads full/ranged bytes directly from a pinned
// verified OS handle (zero pathname reopen, serialized positioned reads on Windows, pread on POSIX).
bool verified_member_has_magic(const verified_shard_member & mem, const char magic[4], std::string & err_out);
bool verified_member_has_gguf_magic(const verified_shard_member & mem, std::string & err_out);
bool verified_member_has_fitq_magic(const verified_shard_member & mem, std::string & err_out);
bool read_verified_member_bytes(const verified_shard_member & mem,
                                std::string & out,
                                std::string & err_out,
                                size_t max_bytes = (256ull << 20));
bool read_verified_handle_range(const verified_os_handle & handle,
                                uint64_t file_size,
                                uint64_t offset,
                                uint64_t length,
                                std::vector<uint8_t> & out,
                                std::string & err_out);

}  // namespace check
}  // namespace q4
