// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// GGUF reader for the Maya-Core engine. It maps a model file (and the other parts of a split model, and any extra
// files given with it), parses the key/value metadata and the tensor directory, and checks every size and offset
// against the file, so a damaged or truncated file is reported as an error instead of being read out of bounds.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - the file set rules of src/llama-model-loader.cpp
// (the llama_model_loader constructor: numbered parts, extra shards, the PLE table file), described in
// docs/maya-core/SPEC.md 1.6.
//
// Self-contained: the C++ standard library and the operating system's file mapping (POSIX mmap, Win32 file mapping).

#pragma once

// The Metal compiler (src/qwen4moe/metal/) reads only the type ids and q4_i8g128_row_bytes: the kernels name types by
// these ids, and the rest of the reader is host code.
#if !defined(__METAL_VERSION__)
#    include <atomic>
#    include <cstddef>
#    include <cstdint>
#    include <memory>
#    include <mutex>
#    include <stdexcept>
#    include <string>
#    include <unordered_map>
#    include <vector>
#endif

namespace q4 {

#if !defined(__METAL_VERSION__)
// Every load or format problem is thrown as q4::error with a message meant for the user.
struct error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// GGUF metadata value types, numbered as in the file format.
enum class gv : uint32_t {
    u8 = 0, i8 = 1, u16 = 2, i16 = 3, u32 = 4, i32 = 5, f32 = 6, boolean = 7,
    str = 8, arr = 9, u64 = 10, i64 = 11, f64 = 12,
};

const char * gv_name(gv t);

#endif  // !__METAL_VERSION__

// ggml tensor type ids, numbered as in GGUF files. Only the layout facts live here (block size, block bytes);
// the dequantisers are in q4_quant.
enum ggml_type_id : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q8_1 = 9,
    T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15,
    T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ2_S = 22,
    T_IQ4_XS = 23, T_I8 = 24, T_I16 = 25, T_I32 = 26, T_I64 = 27, T_F64 = 28, T_IQ1_M = 29, T_BF16 = 30,
    T_TQ1_0 = 34, T_TQ2_0 = 35, T_MXFP4 = 39, T_NVFP4 = 40, T_Q1_0 = 41, T_Q2_0 = 42, T_F8_E4M3 = 43,
    T_COUNT = 44,
    // Engine-internal tensor type ids for FITQ 1.0 views, EXL3 safetensors, and load-time dense INT8
    // (outside ggml's 0..T_COUNT-1 range).
    T_FITQ       = 0x120,
    T_FITQ_TABLE = 0x121,
    T_I8G128     = 0x122,
    T_EXL3       = 0x123,
};

#if !defined(__METAL_VERSION__)
struct type_info {
    const char * name;
    int64_t      block;  // elements per block
    int64_t      bytes;  // bytes per block
};

// nullptr for an id that is unknown or was removed from the format
const type_info * get_type_info(uint32_t type);
const char *      type_name(uint32_t type);
// bytes of one row of ne0 elements; throws if ne0 is not a whole number of blocks
uint64_t          row_bytes(uint32_t type, int64_t ne0);

struct gguf_kv {
    std::string key;
    gv          type     = gv::u8;
    gv          arr_type = gv::u8;  // element type when type == arr
    uint64_t    n        = 0;       // element count when type == arr

    // scalar value, kept in the widest form of its kind
    uint64_t u = 0;     // u8 u16 u32 u64 boolean
    int64_t  i = 0;     // i8 i16 i32 i64
    double   f = 0.0;   // f32 f64
    std::string s;      // str

    std::vector<uint8_t>     raw;   // numeric array: its little-endian elements as stored
    std::vector<std::string> strs;  // string array
};

struct fitq_tensor_desc;
struct fitq_table_desc;
struct fitq_backing {
    virtual ~fitq_backing() = default;
};
struct exl3_tensor_desc;
struct exl3_backing {
    virtual ~exl3_backing() = default;
    virtual void release_shard_range_cache(uint32_t part, uint64_t off, uint64_t len) noexcept {
        (void) part;
        (void) off;
        (void) len;
    }
    virtual void release_all_shard_caches() noexcept {}
};

struct gguf_tensor {
    std::string              name;
    uint32_t                 n_dims = 0;
    int64_t                  ne[4]  = {1, 1, 1, 1};  // ggml order: ne[0] is the contiguous dimension
    uint32_t                 type        = 0;        // ggml type id (or T_FITQ / T_FITQ_TABLE / T_EXL3)
    uint64_t                 offset      = 0;        // offset in its part's data section
    uint64_t                 file_offset = 0;        // absolute byte offset within its part file
    uint32_t                 part        = 0;        // which file holds it: an index for gguf_model_file::part_path()
    const uint8_t *          data   = nullptr;       // mapped bytes
    uint64_t                 nbytes = 0;
    const std::string *      file_path = nullptr;    // FITQ container holding data, when it maps one
    uint64_t                 file_off  = 0;          // byte offset of data in file_path (0 when unknown)
    const fitq_tensor_desc * fq     = nullptr;       // non-null when type == T_FITQ
    const fitq_table_desc *  fqt    = nullptr;       // non-null when type == T_FITQ_TABLE
    const exl3_tensor_desc * exl3   = nullptr;       // non-null when type == T_EXL3

    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    int64_t nrows() const { return ne[1] * ne[2] * ne[3]; }
    std::string shape_str() const;
};

class mapped_file;

// P1-03: Truthful backing immutability state for mapped verified files.
// Files <= 64 MiB on POSIX are snapshotted into private anonymous PROT_READ pages (snapshot_immutable).
// Files > 64 MiB on POSIX are checked for read-only filesystem / immutable inode / memfd write-seal
// backing (readonly_store_immutable); otherwise they use zero-copy MAP_PRIVATE and are explicitly
// classified as writable_external_backing rather than silently claiming lifetime immutability.
enum class backing_immutability : uint8_t {
    unverified = 0,
    snapshot_immutable,
    readonly_store_immutable,
    writable_external_backing,
};

const char * backing_immutability_name(backing_immutability b) noexcept;

// P1-03: Probes durable kernel-level immutability on a verified OS handle (inode FS_IMMUTABLE_FL or
// memfd write+shrink seal on Linux; exclusive-write handle on Windows). Never treats POSIX ST_RDONLY
// mount view alone as ruling out writable bind aliases.
backing_immutability probe_verified_handle_durable_immutability(intptr_t native_handle) noexcept;

namespace h3 {
struct verified_shard_set;
}

// the tensor a PLE table file (convert_hf_to_gguf.py --ple-only) holds, and nothing else
extern const char * const k_ple_table_tensor;  // "per_layer_token_embd.weight"

class gguf_model_file {
public:
    // Opens a GGUF file. When it is part 1 of a split model (split.count > 1), the other parts are opened from the
    // same directory with the standard "<prefix>-NNNNN-of-MMMMM.gguf" names. Throws q4::error.
    static std::unique_ptr<gguf_model_file> open(const std::string & path);

    // Opens a model given as several files, by the rules of llama.cpp's loader (-m with --shard / --ple):
    //  - paths[0] is the model, or part 1 of a split model. Its numbered parts are found beside it by name; a given
    //    path with the same file name as one of them replaces it (the parts may be in different directories). When
    //    part 1's own name is not numbered, the paths must be exactly its parts, in order.
    //  - Every other path is an extra file whose tensors join the model. A tensor name may not repeat, except that
    //    an extra file holding only per_layer_token_embd.weight (a PLE table file) replaces the model's table.
    //  - When such a PLE table file is given, one numbered part may be missing or hold only the table: it is then
    //    taken to have held only the table, provided the other parts hold all the other tensors.
    // The same path given twice counts once. Metadata comes from the first file only. Throws q4::error.
    static std::unique_ptr<gguf_model_file> open(const std::vector<std::string> & paths);
    // Opens one file on its own: split keys are not followed (a part of a split model reads as that part alone).
    static std::unique_ptr<gguf_model_file> open_file(const std::string & path);
    // Opens directly from an H3-verified rooted shard set using its pinned open OS handles (ZERO pathname
    // re-derivation, ZERO silent sibling guessing, ZERO missing-companion tolerance). Throws q4::error.
    // When `merge_ple` is false, verified PLE companions are left unmerged so callers (e.g. q4::model)
    // can parse and run full PLE compatibility checks before calling merge_verified_companion().
    static std::unique_ptr<gguf_model_file> open_verified(
        const std::shared_ptr<const h3::verified_shard_set> & verified,
        bool merge_ple = true,
        bool require_lifetime_immutability = false);
    // Opens one explicit member (e.g. MTP or PLE companion) directly from its H3-verified handle.
    static std::unique_ptr<gguf_model_file> open_verified_member(
        const std::shared_ptr<const h3::verified_shard_set> & verified,
        const std::string & rel_path,
        bool require_lifetime_immutability = false);
    // R4-P1-03 + P1-01: Single verified open operation for a whole model and ALL its companions
    // (backbone, PLE/engram, MTP, mmproj, optional GGUF drafter): revalidates the shard set ONCE
    // and distributes opened members directly from their pinned OS handles (zero redundant re-hashing).
    struct verified_open_bundle {
        std::unique_ptr<gguf_model_file> model;
        std::unique_ptr<gguf_model_file> ple;
        std::unique_ptr<gguf_model_file> mtp;
        std::unique_ptr<gguf_model_file> mmproj;
        std::unique_ptr<gguf_model_file> drafter;
        std::string                      ple_label;
        std::string                      mtp_label;
        std::string                      mmproj_label;
        std::string                      drafter_label;
        std::string                      drafter_rel_path;
        bool                             drafter_is_gguf = false;
    };
    static verified_open_bundle open_verified_bundle(
        const std::shared_ptr<const h3::verified_shard_set> & verified,
        bool merge_ple = false,
        bool open_drafter_as_gguf = false,
        bool already_just_verified = false,
        bool require_lifetime_immutability = false);
    // Merges an already-opened, compatibility-checked verified companion (e.g. PLE table) without
    // re-opening or re-mapping by pathname.
    void merge_verified_companion(std::unique_ptr<gguf_model_file> companion, bool allow_override);
    // Attaches an H3-verified proof handle set to an opened container (e.g. FITQ or EXL3).
    void set_verified_proof(std::shared_ptr<const h3::verified_shard_set> proof) noexcept {
        verified_proof_ = std::move(proof);
    }
    // P1-03: Records backing immutability of container owners held outside `parts_` (FITQ / EXL3)
    // so weakest-backing computation remains accurate even after merging GGUF companions into `parts_`.
    void set_container_immutability(backing_immutability b) noexcept {
        has_container_backing_ = true;
        container_backing_     = b;
    }
    // Opens a FITQ 1.0 model folder or .fitq file and exposes it through the standard gguf_model_file view.
    static std::unique_ptr<gguf_model_file> open_fitq(const std::string & path);
    // P1-01 + R5-P1-03: Opens a FITQ container exclusively from an H3-verified shard set's pinned OS handles.
    static std::unique_ptr<gguf_model_file> open_fitq_verified(
        const std::shared_ptr<const h3::verified_shard_set> & verified,
        bool already_just_verified = false,
        bool require_lifetime_immutability = false);
    static std::unique_ptr<gguf_model_file> open_fitq_verified_no_revalidate(
        const std::shared_ptr<const h3::verified_shard_set> & verified,
        bool require_lifetime_immutability = false);
    // Opens a multi-shard HuggingFace safetensors EXL3 directory and exposes it through gguf_model_file.
    static std::unique_ptr<gguf_model_file> open_exl3_safetensors(const std::string & path);
    // P1-01: Opens an EXL3 safetensors directory exclusively from an H3-verified shard set's pinned OS handles.
    static std::unique_ptr<gguf_model_file> open_exl3_safetensors_verified(
        const std::shared_ptr<const h3::verified_shard_set> & verified,
        bool already_just_verified = false,
        bool require_lifetime_immutability = false);
    static std::unique_ptr<gguf_model_file> open_exl3_safetensors_verified_no_revalidate(
        const std::shared_ptr<const h3::verified_shard_set> & verified,
        bool require_lifetime_immutability = false);
    ~gguf_model_file();

    const std::shared_ptr<const h3::verified_shard_set> & verified_proof() const noexcept { return verified_proof_; }
    backing_immutability immutability() const noexcept;
    bool                 has_lifetime_immutability() const noexcept;

    gguf_model_file(const gguf_model_file &) = delete;
    gguf_model_file & operator=(const gguf_model_file &) = delete;

    uint32_t            version() const { return version_; }
    const std::string & path() const { return path_; }
    size_t              n_parts() const { return part_paths_.size(); }  // files read (a skipped part is not one)
    const std::string & part_path(size_t i) const { return part_paths_.at(i); }
    size_t              n_skipped() const { return n_skipped_; }  // numbered parts skipped for a given PLE table
    // what the loader did beyond reading one file (an extra file, a replaced table, a skipped part), one line each
    const std::vector<std::string> & notes() const { return notes_; }
    uint64_t            data_bytes() const { return data_bytes_; }  // the bytes of the tensors in use, all files
    uint64_t            file_bytes() const { return file_bytes_; }  // all files read

    const std::vector<gguf_kv> & kvs() const { return kvs_; }
    const gguf_kv *              kv(const std::string & key) const;
    bool                         has(const std::string & key) const { return kv(key) != nullptr; }

    // Typed getters: false when the key is absent; q4::error when it is present with a type that cannot convert
    // without loss (integers convert between widths when the value fits; f32 and f64 convert to each other).
    bool get(const std::string & key, uint32_t & out) const;
    bool get(const std::string & key, int32_t & out) const;
    bool get(const std::string & key, uint64_t & out) const;
    bool get(const std::string & key, int64_t & out) const;
    bool get(const std::string & key, float & out) const;
    bool get(const std::string & key, bool & out) const;
    bool get(const std::string & key, std::string & out) const;

    // Arrays: strict integer arrays reject GGUF boolean arrays; generic get_arr allows flag arrays for legacy callers.
    bool get_arr(const std::string & key, std::vector<uint32_t> & out) const;
    bool get_arr(const std::string & key, std::vector<uint64_t> & out) const;
    bool get_arr(const std::string & key, std::vector<int32_t> & out) const;
    bool get_arr_strict(const std::string & key, std::vector<uint32_t> & out) const;
    bool get_arr_strict(const std::string & key, std::vector<uint64_t> & out) const;
    bool get_arr_strict(const std::string & key, std::vector<int32_t> & out) const;
    bool get_arr(const std::string & key, std::vector<float> & out) const;
    bool get_arr(const std::string & key, std::vector<std::string> & out) const;
    // number of elements of an array key (0 and false when absent or not an array)
    bool arr_len(const std::string & key, uint64_t & n) const;

    // A per-layer key that may be a strict integer scalar (broadcast to n entries) or strict integer array of n entries.
    bool get_key_or_arr(const std::string & key, std::vector<uint32_t> & out, size_t n) const;
    bool get_key_or_arr(const std::string & key, std::vector<float> & out, size_t n) const;
    // Boolean/flag per-layer scalar or array (confined strictly to boolean flags like attention.recurrent_layers).
    bool get_bool_key_or_arr(const std::string & key, std::vector<uint8_t> & out, size_t n) const;

    bool                is_fitq() const { return fitq_ != nullptr; }
    bool                is_exl3() const { return exl3_ != nullptr; }
    void                release_exl3_range_cache(uint32_t part, uint64_t off, uint64_t len) const noexcept;
    void                release_all_exl3_caches() const noexcept;
    using exl3_range_release_observer_fn = void (*)(uint32_t part, uint64_t off, uint64_t len, void * ctx) noexcept;
    using exl3_all_release_observer_fn   = void (*)(void * ctx) noexcept;
    void set_exl3_cache_release_observer(exl3_range_release_observer_fn range_fn,
                                         exl3_all_release_observer_fn   all_fn,
                                         void *                         ctx) noexcept;

    const std::vector<gguf_tensor> & tensors() const { return tensors_; }
    const gguf_tensor *              tensor(const std::string & name) const;

    // Lease-safe GGUF unmap (> 55 GiB default): consumers holding direct pointers into the OS mmap
    // hold an `mmap_lease` guard. `try_unmap_over_threshold` unmaps OS mappings only when the total
    // mapped size exceeds `threshold_bytes` AND zero active leases remain (or defers until release).
    class mmap_lease {
    public:
        mmap_lease() = default;
        explicit mmap_lease(gguf_model_file * owner) noexcept;
        ~mmap_lease();
        mmap_lease(const mmap_lease &) = delete;
        mmap_lease & operator=(const mmap_lease &) = delete;
        mmap_lease(mmap_lease && o) noexcept;
        mmap_lease & operator=(mmap_lease && o) noexcept;
        void reset() noexcept;
        explicit operator bool() const noexcept { return owner_ != nullptr; }

    private:
        gguf_model_file * owner_ = nullptr;
    };

    mmap_lease acquire_mmap_lease() noexcept;
    uint32_t   mmap_lease_count() const noexcept { return mmap_leases_.load(std::memory_order_acquire); }
    uint64_t   total_mapped_bytes() const noexcept;
    bool       is_unmapped() const noexcept { return unmapped_.load(std::memory_order_acquire); }
    bool       try_unmap_over_threshold(uint64_t threshold_bytes = 55ULL * 1024ULL * 1024ULL * 1024ULL,
                                        bool defer_if_leased = true) noexcept;

private:
    gguf_model_file();
    friend struct fitq_view_builder;
    friend struct exl3_view_builder;
    void release_mmap_lease() noexcept;
    bool unmap_parts_locked() noexcept;

    std::string                                  path_;
    uint32_t                                     version_    = 0;
    uint64_t                                     data_bytes_ = 0;
    uint64_t                                     file_bytes_ = 0;
    size_t                                       n_skipped_  = 0;
    size_t                                       n_backbone_files_ = 1;
    std::vector<std::unique_ptr<mapped_file>>    parts_;
    std::vector<std::string>                     part_paths_;
    std::vector<std::string>                     notes_;
    std::vector<gguf_kv>                         kvs_;
    std::unordered_map<std::string, size_t>      kv_index_;
    std::vector<gguf_tensor>                     tensors_;
    std::unordered_map<std::string, size_t>      tensor_index_;
    std::unique_ptr<fitq_backing>                         fitq_;
    std::unique_ptr<exl3_backing>                         exl3_;
    exl3_range_release_observer_fn                        exl3_range_obs_        = nullptr;
    exl3_all_release_observer_fn                          exl3_all_obs_          = nullptr;
    void *                                                exl3_obs_ctx_          = nullptr;
    bool                                                  has_container_backing_ = false;
    backing_immutability                                  container_backing_     = backing_immutability::unverified;
    std::shared_ptr<const h3::verified_shard_set>      verified_proof_;
    mutable std::mutex                           mmap_mu_;
    std::atomic<uint32_t>                        mmap_leases_{0};
    std::atomic<bool>                            unmapped_{false};
    bool                                         deferred_unmap_     = false;
    uint64_t                                     deferred_threshold_ = 0;
};

// The names of the regular files in a directory (UTF-8 on every OS), sorted; empty when it cannot be read.
std::vector<std::string> list_files(const std::string & dir);
// whether a regular file exists at path
bool file_exists(const std::string & path);
#endif  // !__METAL_VERSION__

}  // namespace q4

// Row stride in bytes for T_I8G128: n_in signed int8 codes followed by (n_in / 128) float scales, padded to 16 B.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr uint64_t q4_i8g128_row_bytes(int64_t n_in) {
    return (((uint64_t) n_in + (uint64_t) (n_in / 128) * 4ull) + 15ull) & ~15ull;
}
