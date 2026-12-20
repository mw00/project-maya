#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_file.hpp
//
// Strata NemoChonk `.strata v1.2` (`16 KiB` page-aligned, `0x20` section table)
// and multi-part (`NAME-01.strata`, `NAME-02.strata`, ...) container reader,
// Section 0 ZSTD manifest extractor, Section 5 `"STCHK31\0"` golden vector
// verifier, Section 3/4 expert slab reader, and `--gpu-plan` dry-run memory
// sizing planner.
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include "strata/nemochonk/nemochonk_codecs.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::nemochonk {

struct TrunkTensorMeta {
    std::string name;
    uint64_t    offset  = 0;
    uint64_t    bytes   = 0;
    uint32_t    rows    = 0;
    uint32_t    cols    = 0;
    uint8_t     code_id = CODEC_NONE;
    bool        fwht128 = false;
    // Full manifest shape (rows/cols above flatten the leading dims).
    std::vector<uint64_t> shape;
    // Engine-internal name (`layers.<lid>.gdp.w_in`, `layers.<lid>.moe.gate`, ...) for a
    // real-pack tensor (`layers.<lid>.attention.w_gdp_in.weight`, ...); empty if none.
    std::string engine_name;
};

// One Section 5 golden record as checked against the engine's own codec decoders.
struct Section5RecordCheck {
    std::string code;
    uint8_t     code_id      = CODEC_NONE;
    uint32_t    n_elems      = 0;
    double      max_abs_err  = 0.0;  // |decode - stored reference|
    double      max_rel_err  = 0.0;  // relative to |reference| (nonzero elems)
    double      dot_f32_ref  = 0.0;
    double      dot_f32_got  = 0.0;
    double      dot_fwht_ref = 0.0;
    double      dot_fwht_got = 0.0;
    bool        has_dots     = false;
    bool        ok           = false;
};

struct Section5CheckReport {
    // "STCHK31" (binary header + f32 references, synthetic fixtures) or
    // "json" (u32 json_len + JSON records + blob with fp16 references and dots, real packs).
    std::string                      format;
    uint32_t                         version = 0;
    std::vector<Section5RecordCheck> records;
};

struct Section2BlobMeta {
    std::string name;
    uint64_t    offset  = 0;
    uint64_t    bytes   = 0;
    uint32_t    rows    = 0;
    uint32_t    cols    = 0;
    uint8_t     code_id = CODEC_NONE;
};

struct DryRunPlanOptions {
    uint64_t      free_vram_bytes   = 0;
    uint64_t      avail_ram_bytes   = 0;
    uint64_t      requested_context = 32768ull;
    KvCacheFormat kv_format         = KvCacheFormat::FP8_E4M3;
    uint32_t      running_slots     = 1u;
    bool          include_dmtp5     = false;
    bool          unified_memory    = false;
};

struct DryRunMemoryPlan {
    bool        fits_at_start             = false;
    std::string refusal_reason;
    uint64_t    fixed_vram_bytes          = 0;
    uint64_t    kv_floor_bytes            = 0;
    uint64_t    expert_vram_bytes         = 0;
    uint64_t    expert_ram_pinned_bytes   = 0;
    uint64_t    expert_ssd_bytes          = 0;
    uint32_t    vram_resident_experts     = 0;
    uint32_t    total_experts             = 0;
    double      resident_pct              = 0.0;
    uint64_t    max_start_context_fp8     = 0;
    uint64_t    max_start_context_k8v4    = 0;
    uint64_t    max_full_vram_context_fp8 = 0;

    std::string to_json() const;
    std::string to_summary() const;
};

class NemoChonkPackReader {
public:
    NemoChonkPackReader();
    ~NemoChonkPackReader();

    NemoChonkPackReader(const NemoChonkPackReader&) = delete;
    NemoChonkPackReader& operator=(const NemoChonkPackReader&) = delete;
    NemoChonkPackReader(NemoChonkPackReader&&) noexcept;
    NemoChonkPackReader& operator=(NemoChonkPackReader&&) noexcept;

    // Opens single-file `.strata v1.2` or multi-part `NAME-01.strata .. -NN.strata`.
    // When `metadata_only == true` (used by `--gpu-plan`), reads only header +
    // Sections 0, 2, 3, and 5 metadata without reading/mapping Section 1 or Section 4 payloads.
    bool open(const std::string& path, std::string& err, bool metadata_only = false);
    void close() noexcept;
    bool is_open() const noexcept { return !parts_.empty(); }

    // Validates every codec golden vector in Section 5 at load time. Two wire formats:
    //  - binary `"STCHK31\0"` (f32 references, `tol` = max abs error), used by the synthetic fixtures;
    //  - real packs: `u32 json_len` + JSON `{version, seed, x_offset, records[]}` + blob holding the
    //    encoded bytes, fp16 decoded references and a float32 test vector x. Each record is decoded
    //    with the engine codecs and compared to the fp16 reference (rel 1e-3) and to dot_f32 =
    //    dot(dec, x) and dot_fwht128 = dot(dec, FWHT128(x)) (1e-4 of sum |dec*x|).
    bool verify_section5_selfcheck(std::string& err, float tol = 1e-4f) const;
    bool verify_section5_selfcheck(std::string& err, float tol, Section5CheckReport* report) const;

    // Per-expert routing prior used for residency order: Section 2 `strp_prior_f32` when the
    // pack has it (real packs), else the directory aux1 float (synthetic fixtures). Same order as experts().
    const std::vector<float>& expert_p_hit() const noexcept { return expert_p_hit_; }
    // True when Section 3 aux0/aux1 carry the w1/w2 encoded byte lengths (real packs:
    // aux0 == w2_offset for every entry) instead of a layer id and a p_hit float.
    bool expert_aux_is_byte_lengths() const noexcept { return expert_aux_bytes_; }

    const StrataFileHeaderV12&            header() const noexcept { return header_; }
    const ModelConfig&                    config() const noexcept { return cfg_; }
    const std::string&                    manifest_json() const noexcept { return manifest_json_; }
    const std::vector<TrunkTensorMeta>&   trunk_tensors() const noexcept { return trunk_tensors_; }
    const TrunkTensorMeta*                find_trunk_tensor(const std::string& name) const noexcept;
    const std::vector<Section2BlobMeta>&  section2_blobs() const noexcept { return section2_blobs_; }
    const Section2BlobMeta*               find_section2_blob(const std::string& name) const noexcept;

    bool read_trunk_tensor_bytes(const std::string& name, void* dst, size_t max_bytes, std::string& err) const;
    bool read_trunk_tensor_bytes(const std::string& name, std::vector<uint8_t>& out, std::string& err) const;
    bool read_section2_blob(const std::string& name, void* dst, size_t max_bytes, std::string& err) const;
    bool read_section2_blob(const std::string& name, std::vector<uint8_t>& out, std::string& err) const;

    const std::vector<StrataExpertEntryV11>& experts() const noexcept { return experts_; }
    const StrataExpertEntryV11*              find_expert(uint32_t moe_slot, uint32_t expert_id) const noexcept;
    const std::vector<uint16_t>&             vram_load_order() const noexcept { return vram_load_order_; }
    const std::vector<StrpProfileRecord>&    strp_records() const noexcept { return strp_records_; }
    const uint8_t (*e8p_table() const noexcept)[8] { return e8p_table_; }

    uint32_t part_count() const noexcept { return static_cast<uint32_t>(parts_.size()); }
    const std::vector<std::string>& part_paths() const noexcept { return part_paths_; }

    bool read_section(uint32_t section_id, std::vector<uint8_t>& out, std::string& err) const;
    bool read_expert_slab(
        uint32_t     moe_slot,
        uint32_t     expert_id,
        void*        dst,
        size_t       max_bytes,
        std::string& err
    ) const;

    DryRunMemoryPlan compute_dry_run_gpu_plan(const DryRunPlanOptions& opts) const;
    DryRunMemoryPlan compute_dry_run_gpu_plan(
        uint64_t      free_vram_bytes,
        uint64_t      avail_ram_bytes,
        uint64_t      requested_context = 32768ull,
        KvCacheFormat kv_format         = KvCacheFormat::FP8_E4M3,
        uint32_t      running_slots     = 1u,
        bool          include_dmtp5     = false,
        bool          unified_memory    = false
    ) const;

private:
    struct PartFile;
    struct SectionSlice {
        size_t   part_idx       = 0;
        uint64_t file_offset    = 0;
        uint64_t logical_offset = 0;
        uint64_t byte_length    = 0;
    };

    bool read_section_range(
        uint32_t     section_id,
        uint64_t     rel_offset,
        void*        dst,
        size_t       bytes,
        std::string& err
    ) const;

    std::vector<std::unique_ptr<PartFile>>    parts_;
    std::vector<std::string>                  part_paths_;
    std::vector<SectionSlice>                 section_slices_[6];
    StrataFileHeaderV12                       header_{};
    ModelConfig                               cfg_{};
    std::string                               manifest_json_;
    std::vector<TrunkTensorMeta>              trunk_tensors_;
    std::unordered_map<std::string, size_t>   trunk_index_;
    std::unordered_map<std::string, size_t>   trunk_alias_index_;
    std::vector<float>                        expert_p_hit_;
    bool                                      expert_aux_bytes_ = false;
    std::vector<Section2BlobMeta>             section2_blobs_;
    std::unordered_map<std::string, size_t>   section2_index_;
    std::vector<StrataExpertEntryV11>         experts_;
    std::vector<uint16_t>                     vram_load_order_;
    std::vector<StrpProfileRecord>            strp_records_;
    alignas(64) uint8_t                       e8p_table_[256][8]{};
};

} // namespace strata::nemochonk
