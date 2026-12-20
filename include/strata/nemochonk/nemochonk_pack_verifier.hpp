#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_pack_verifier.hpp
//
// First-party C++20 `.strata v1.2 / v3.1` Zero-Day Pack Auditor supporting all
// four NemoChonk-Nano-95B-A7B release shard profiles:
//   - profile 0: TieredCore   (`nemochonk_nano_v31`)
//   - profile 1: UnifiedCore  (`nemochonk_nano_v31`)
//   - profile 3: VisionShard  (`nemochonk_vision_v31`)
//   - profile 4: DrafterShard (`nemochonk_dmtp5_v31`)
//
// Validates:
//   1. 16 KiB (`16,384 B`) file size, section offset, and byte-length alignment
//      across all non-empty sections `0..5`.
//   2. Multi-part `-01/-02` header consistency (`part_index`, `part_count`,
//      `companion_sha256`) and fail-closed refusal on non-Part-1 entrypoints.
//   3. Section-0 ZSTD manifest decompression, architecture tag validation, and
//      `vocab_size` sanity (`131,072`, `262,144`, and synthetic fixtures).
//   4. Core expert directory (`n_moe_layers * n_experts` entries): 16 KiB slab
//      alignment, non-overlapping Section-4 slabs, `STRP` probabilities in [0, 1],
//      and codec distribution histogram (`MXFP4`, `S2_E8P`, `S3_K`, `S4_K`,
//      `S6_K`, `S8_K`).
//   5. Drafter packs (`profile 4`): `DMTP5V31` 64 B header (`version == 310`),
//      `lora_A`/`lora_B`/`litetree_proj`, and `dmtp5.screen_head.weight` (`MXFP4`).
//   6. Section-5 `"STCHK31\0"` golden self-check and optional streaming SHA-256
//      verification across every non-empty section with zero OpenSSL dependency.
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include "strata/nemochonk/nemochonk_file.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct PackAuditOptions {
    bool  verify_all_sha256 = false;
    bool  verify_section5   = true;
    float selfcheck_tol     = 1e-4f;
};

struct PackSectionSummary {
    uint32_t    section_id     = 0u;
    uint32_t    part_index     = 0u;
    uint64_t    file_offset    = 0ull;
    uint64_t    byte_length    = 0ull;
    bool        sha256_checked = false;
    bool        sha256_ok      = false;
    std::string sha256_hex;
};

struct PackAuditReport {
    bool                            ok                       = false;
    std::string                     path;
    std::vector<std::string>        part_paths;
    uint16_t                        profile                  = 0u;
    std::string                     profile_name;
    std::string                     arch;
    uint32_t                        vocab_size               = 0u;
    uint32_t                        n_moe_layers             = 0u;
    uint32_t                        n_experts                = 0u;
    uint64_t                        total_file_bytes         = 0ull;
    uint32_t                        part_count               = 0u;
    uint64_t                        section5_vectors_checked = 0ull;
    bool                            section5_checked         = false;
    bool                            section5_ok              = false;
    std::string                     section5_format;          // "STCHK31" or "json"
    uint32_t                        section5_version         = 0u;
    std::vector<Section5RecordCheck> section5_records;
    bool                            sha256_verified_all      = false;
    double                          elapsed_ms               = 0.0;
    std::vector<PackSectionSummary> sections;
    std::map<std::string, uint64_t> codec_histogram;
    std::vector<std::string>        errors;
    std::vector<std::string>        warnings;

    std::string to_json() const;
    std::string to_human_summary() const;
};

class NemoChonkPackVerifier {
public:
    static PackAuditReport verify_file(
        const std::string&      path,
        const PackAuditOptions& opts = PackAuditOptions{}
    );

    static PackAuditReport verify_file(
        const std::string& path,
        bool               verify_all_sha256
    );

    static const char* profile_name(uint16_t profile) noexcept;

    // Self-contained FIPS 180-4 SHA-256 helpers (zero external OpenSSL dependency)
    static std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) noexcept;
    static std::string             sha256_hex(const void* data, size_t len);
    static std::string             bytes_to_hex(const uint8_t* data, size_t len);
};

} // namespace strata::nemochonk
