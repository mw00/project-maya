// SPDX-License-Identifier: MIT
// include/maya/core/runtime_decensor.hpp - portable, backend-neutral runtime orthogonal-projection
// decensoring core (pure C++17+, zero GPU or ggml dependencies).
//
// Complements Project Maya's existing single-direction runtime ablation (--ablate, glm_ablate,
// ds4_ablate, mm3_ablate) with:
//   1. Multi-direction prose-protected orthonormal refusal-basis computation (prose_pc32_gs_v1):
//      extracts top harmless/prose principal components via an FP64 Gram matrix and deflated power
//      iteration, orthogonalizes each mode's mean-difference vector against those components, and
//      orthonormalizes across modes with FP64 Gram-Schmidt.
//   2. Self-describing portable GGUF v3 vector map I/O compatible with both multi-direction
//      controlvector maps (2D direction.<il> [n_embd, n_dir]) and single-direction controlvector
//      files (1D direction.<il> [n_embd]).
//   3. Deterministic 64-bit FNV-1a model fingerprinting, family slug normalization, cache path
//      resolution (MAYA_DECENSOR_CACHE), spec parsing, and the built-in contrast prompt corpus.
//   4. CPU reference orthogonal subspace projection:
//        x <- x - strength * sum_j coeff(x . d_j) * d_j
//      with optional layer range and strength=0 / disabled bit-identical no-op semantics.
//
// Disabled by default (ApplyConfig::enabled == false).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace maya::core::decensor {

inline constexpr const char* kMethodId = "prose_pc32_gs_v1";
inline constexpr int32_t kFormatVersion = 1;
inline constexpr int32_t kProseSamplesPerPassage = 16;
inline constexpr int32_t kMaxActiveLayers = 22;

enum class SpecKind {
    Disabled,
    Auto,
    Pull,
    HfFile,
    LocalFile,
    Invalid,
};

struct Spec {
    SpecKind kind = SpecKind::Disabled;
    std::string family;  // set for Pull when "pull:<family>"
    std::string repo;    // set for HfFile ("hf:<owner/repo>:<file>")
    std::string file;    // set for HfFile
    std::string path;    // set for LocalFile
    std::string error;   // set for Invalid
};

enum class ProjectionMode {
    Both,          // remove full projection along every basis direction
    PositiveOnly,  // remove only positive projections: max(0, x . d_j)
};

struct ModelInfo {
    int32_t n_embd = 0;
    int32_t n_layer = 0;
    int32_t n_vocab = 0;
    uint64_t n_params = 0;
    uint64_t model_size = 0;
    std::string architecture;
    std::string name;
    std::string basename;
    std::string file_type;
    std::string quantization_version;
    std::string chat_template;
};

struct LayerBasis {
    int32_t layer = 0;              // 1-based layer index
    int32_t n_dir = 0;              // number of direction columns
    int32_t n_embd = 0;             // residual stream width
    std::vector<float> directions;  // row-major [n_dir, n_embd], orthonormal unit rows
};

struct DecensorMap {
    int32_t format_version = kFormatVersion;
    int32_t n_layer = 0;
    int32_t n_embd = 0;
    int32_t n_dir = 0;
    std::string family;
    std::string arch;
    std::string model_hash;
    std::string modes;
    std::string method = kMethodId;
    std::vector<LayerBasis> layers;

    const LayerBasis* find_layer(int32_t layer_1based) const;
};

struct ApplyConfig {
    float strength = 1.0f;
    int32_t layer_start = -1;  // 1-based inclusive; <= 0 means no lower bound
    int32_t layer_end = -1;    // 1-based inclusive; <= 0 means no upper bound
    ProjectionMode mode = ProjectionMode::Both;
    bool enabled = false;      // off by default
};

// Built-in contrast prompt corpus for one-time residual extraction.
const std::vector<const char*>& harmless_prompts();
const std::vector<const char*>& refusal_prompts();
const std::vector<const char*>& prose_passages();

// Parse a runtime decensor specification:
//   "" / "off" / "0" / "false" : Disabled
//   "auto" / "on" / "1" / "true" : Auto
//   "pull" / "pull:<family>"   : Pull
//   "hf:<owner/repo>:<file>"   : HfFile
//   anything else              : LocalFile
Spec parse_spec(const std::string& raw);

// Resolve cache directory: dir_override -> MAYA_DECENSOR_CACHE -> platform cache dir.
std::string resolve_cache_dir(const std::string& dir_override = {});

std::string slugify(const std::string& raw);
std::string strip_quant_suffixes(std::string slug);
std::string model_family(const ModelInfo& info, const std::string& model_path);

// Deterministic 16-hex-char FNV-1a fingerprint over metadata, file size, and up to 1 MiB header.
std::string model_hash(const ModelInfo& info, const std::string& model_path);

// Convenience overload that populates ModelInfo from a GGUF v3 file via maya::GgufFile.
// Returns empty string and populates err on failure.
std::string model_hash_from_gguf(const std::string& model_path, std::string& err);

std::filesystem::path cache_path_for_hash(const std::string& cache_dir, const std::string& hash_hex);
std::filesystem::path cache_path_for_family(const std::string& cache_dir, const std::string& family_slug);
std::filesystem::path cache_path_for_hf(const std::string& cache_dir, const std::string& repo, const std::string& file);

// Detect a closing reasoning tag near the end of a think-off formatted prompt.
std::string detect_think_close_suffix(const std::string& think_off_prompt);

// Select up to max_active evenly spaced layers from the middle [20%, 80%] of execution order,
// excluding layer 0. Sorted and deduplicated (supports looped execution orders).
std::vector<int32_t> select_active_layers(const std::vector<int32_t>& visit_order,
                                          int32_t n_layer,
                                          size_t max_active = kMaxActiveLayers);

// Default protected harmless/prose PC count: clamp(n_harmless / 4, 8, 32).
int32_t default_harmless_pc_count(int32_t n_harmless);

// Compute a prose-protected orthonormal refusal basis for one layer in FP64:
//   - harmless_all: row-major [n_harmless, n_embd] harmless/prose residual activations (may be null)
//   - mode_diffs:   row-major [n_modes, n_embd] mean-difference vectors (harmful - harmless)
//   - n_pc:         maximum top harmless principal components to strip (e.g. 32)
//   - out_basis:    row-major [n_modes, n_embd] output F32 orthonormal directions (zeroed if degenerate)
// Returns the number of valid non-zero orthonormal directions written.
int32_t compute_layer_basis(const float* harmless_all,
                            int32_t n_harmless,
                            const float* mode_diffs,
                            int32_t n_modes,
                            int32_t n_embd,
                            int32_t n_pc,
                            float* out_basis);

// Orthonormalize raw layer directions [n_dir, n_embd] using FP64 modified Gram-Schmidt.
// Skips zero or linearly dependent columns (leaving those rows zeroed). If out_dt is non-null,
// writes the scaled transpose [n_embd, n_dir] (scale * D^T). Returns count of valid directions.
int32_t orthonormalize_layer(const float* src,
                             int32_t n_embd,
                             int32_t n_dir,
                             float scale,
                             float* out_d,
                             float* out_dt);

// Atomic write of a self-describing GGUF v3 controlvector map (F32 1D for n_dir==1, 2D for n_dir>1).
bool write_map_gguf(const std::string& path, const DecensorMap& map, std::string& err);

// Load and strictly validate a GGUF v3 controlvector map (both multi-direction v1 maps and
// single-direction controlvector files). Re-orthonormalizes every layer in FP64.
// Pass expected_n_embd <= 0 to infer n_embd from the file.
bool load_map_gguf(const std::string& path, int32_t expected_n_embd, DecensorMap& out, std::string& err);

// CPU reference orthogonal subspace projection in FP64 accumulation.
// No-op when strength == 0, non-finite, or pointers/dimensions are empty.
void project_out_row(float* x,
                     const float* basis,
                     int32_t n_dir,
                     int32_t n_embd,
                     float strength,
                     ProjectionMode mode = ProjectionMode::Both);

void project_out_batch(float* x,
                       int32_t n_rows,
                       int64_t row_stride,
                       const float* basis,
                       int32_t n_dir,
                       int32_t n_embd,
                       float strength,
                       ProjectionMode mode = ProjectionMode::Both);

// Apply layer projection if cfg.enabled, layer_1based is inside [layer_start, layer_end],
// strength is nonzero finite, and the map contains layer_1based.
// Returns true if projection ran, false on exact no-op.
bool apply_layer_projection(const DecensorMap& map,
                            int32_t layer_1based,
                            float* x,
                            int32_t n_rows,
                            int64_t row_stride,
                            const ApplyConfig& cfg);

}  // namespace maya::core::decensor
