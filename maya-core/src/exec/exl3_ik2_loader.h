// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// exl3_ik2_loader.h - Clean-room Inkling 2 Mini EXL3 weight loader, trellis/Hadamard
// codecs (mcg / mul1 / uniform tile, 1.5..8.0 bpw), and #1537 active-expert shortlist
// cache & deterministic ranking filter.
#pragma once

#include "q4_gguf.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::exl3_ik2 {

constexpr uint32_t kGlobalLayer = std::numeric_limits<uint32_t>::max();

enum class Exl3Codebook : uint32_t {
    Mcg         = 0u,
    Mul1        = 1u,
    UniformTile = 2u,
};

enum class Exl3Role : uint32_t {
    AttnQ = 0u,
    AttnK,
    AttnV,
    AttnOutput,
    AttnGate,
    AttnRel,
    AttnSinkProj,
    FfnGateInp,
    Output,
    FfnGateUpExps,
    FfnGateExps,
    FfnUpExps,
    FfnDownExps,
};

// Bit-width & codebook utilities (supports 1.5..8.0 bpw: bits_x2 in {3,4,5,6,7,8,10,12,16}).
bool         valid_bits_x2(uint32_t bits_x2);
uint32_t     bpw_to_bits_x2(float bpw);
float        bits_x2_to_bpw(uint32_t bits_x2);
bool         parse_codebook(const std::string &name, Exl3Codebook &out);
const char * codebook_name(Exl3Codebook cb);

// Byte sizes for one 16x16 trellis tile or one 256-elem H6 tile.
size_t trellis_tile_bytes(uint32_t bits_x2);
size_t expected_matrix_bytes(Exl3Codebook cb, uint32_t n_out, uint32_t n_in, uint32_t bits_x2);

// Clean-room deterministic MCG / MUL1 trellis state decoder (matches q4k_ik2_exl3.h).
float  decode_trellis_state_f32(uint32_t state, uint32_t width, Exl3Codebook cb);
double decode_trellis_state_fp64(uint32_t state, uint32_t width, Exl3Codebook cb);

// Orthonormal 16-pt and 128-pt Walsh-Hadamard transforms (FP32 and FP64).
void fwht_f32(float *vec, uint32_t dim, uint32_t had_dim);
void fwht_fp64(double *vec, uint32_t dim, uint32_t had_dim);

// Descriptor for one Inkling-2 EXL3 quantized matrix (dense: n_expert == 1; MoE: n_expert > 1).
struct Exl3MatrixView {
    std::string   stem;
    uint32_t      phys_layer           = kGlobalLayer;
    Exl3Role      role                 = Exl3Role::AttnQ;
    Exl3Codebook  codebook             = Exl3Codebook::Mul1;
    uint32_t      bits_x2              = 8u;
    uint32_t      n_in                 = 0u;
    uint32_t      n_out                = 0u;
    uint32_t      n_expert             = 1u;
    uint32_t      had_dim_in           = 16u;   // 16, 128, or 0 if no suh rotation
    uint32_t      had_dim_out          = 16u;   // 16, 128, or 0 if no svh rotation
    bool          tile_hadamard        = false; // for Exl3Codebook::UniformTile
    const uint8_t *trellis_data        = nullptr;
    size_t        trellis_bytes        = 0u;
    size_t        expert_trellis_bytes = 0u;
    std::vector<float> suh;                     // [n_in] or [n_expert * n_in]
    bool          suh_per_expert       = false;
    std::vector<float> svh;                     // [n_out] or [n_expert * n_out]
    bool          svh_per_expert       = false;
    std::vector<float> expert_scale;            // [n_expert], default 1.0f

    bool is_moe() const { return n_expert > 1u; }
    float bpw() const { return bits_x2_to_bpw(bits_x2); }

    const uint8_t *expert_trellis(uint32_t e) const;
    const float   *expert_suh(uint32_t e) const;
    const float   *expert_svh(uint32_t e) const;
    float          scale_of(uint32_t e) const;
};

// Clean-room packers (quantize FP32 weights into EXL3 trellis + suh/svh or H6 uniform tiles).
void pack_trellis_matrix(const float *w_fp32, uint32_t n_out, uint32_t n_in,
                         uint32_t bits_x2, Exl3Codebook cb,
                         uint32_t had_dim_in, uint32_t had_dim_out,
                         uint64_t seed,
                         std::vector<uint8_t> &trellis_out,
                         std::vector<float> &suh_out,
                         std::vector<float> &svh_out);

void pack_uniform_tile_matrix(const float *w_fp32, uint32_t n_out, uint32_t n_in,
                              uint32_t bits_x2, bool tile_hadamard,
                              uint64_t seed,
                              std::vector<uint8_t> &tiles_out,
                              std::vector<float> &suh_out,
                              std::vector<float> &svh_out,
                              uint32_t had_dim_in = 0u,
                              uint32_t had_dim_out = 0u);

// Exact dequantization & CPU GEMM (FP32 SIMD/scalar fallback + FP64 reference).
void dequant_matrix_f32(const Exl3MatrixView &m, uint32_t expert, float *out_f32);
void dequant_matrix_fp64(const Exl3MatrixView &m, uint32_t expert, double *out_fp64);

void cpu_gemm_f32(const Exl3MatrixView &m, uint32_t expert, const float *x, float *y, uint32_t T);
void cpu_gemm_fp64(const Exl3MatrixView &m, uint32_t expert, const float *x, double *y, uint32_t T);

// Exact FP64 Inkling-2 MoE reference (gate_up fused OR separate gate + up -> SiTU -> down -> weighted sum).
void cpu_moe_forward_fp64(const Exl3MatrixView *m_gu,
                          const Exl3MatrixView *m_g,
                          const Exl3MatrixView *m_u,
                          const Exl3MatrixView &m_d,
                          const float *x, const int32_t *sel, const float *wts,
                          uint32_t T, uint32_t k_used,
                          float gate_cap, float up_cap,
                          double *out_fp64);

// ---- #1537 Inkling 2 Mini EXL3 Active-Expert Shortlist -----------------------------------------
struct Exl3ShortlistConfig {
    bool     enabled          = true;
    uint32_t capacity         = 32u;
    bool     bypass_full_scan = false;
    uint32_t decay_interval   = 256u;

    // Reads MAYA_IK2_EXL3_SHORTLIST, MAYA_IK2_EXL3_SHORTLIST_CAP, MAYA_IK2_EXL3_SHORTLIST_BYPASS.
    static Exl3ShortlistConfig from_env(uint32_t default_cap = 32u);
};

struct Exl3ShortlistStats {
    uint64_t lookups             = 0u;
    uint64_t hits                = 0u;
    uint64_t misses              = 0u;
    uint64_t admissions          = 0u;
    uint64_t evictions           = 0u;
    uint64_t full_scan_fallbacks = 0u;
    uint64_t experts_touched     = 0u;
    uint64_t experts_skipped     = 0u;
    uint64_t h2d_bytes           = 0u;
    uint32_t resident_count      = 0u;
    uint32_t capacity            = 0u;
};

struct Exl3ShortlistAction {
    uint32_t expert_id      = 0u;
    int32_t  slot           = -1;     // >= 0: resident shortlist slot; -1: overflow transient slot
    bool     need_upload    = false;  // true on cache miss / admission or overflow staging
    bool     is_hit         = false;
    int32_t  evicted_expert = -1;
};

struct Exl3ShortlistPlan {
    bool                             used_shortlist = false;
    std::vector<Exl3ShortlistAction> active_experts;
};

class Exl3ExpertShortlist {
public:
    void configure(uint32_t n_phys_layers, uint32_t n_expert, const Exl3ShortlistConfig &cfg);
    void reset();

    bool     configured() const { return n_expert_ > 0u && !layers_.empty(); }
    bool     enabled() const { return cfg_.enabled && !cfg_.bypass_full_scan; }
    uint32_t capacity() const { return eff_capacity_; }
    uint32_t n_expert() const { return n_expert_; }
    const Exl3ShortlistConfig &config() const { return cfg_; }

    // Plans one step's active experts for `phys_layer` with deterministic ranking and tie-breaking:
    //   priority = (hits desc, last_step desc, expert_id asc).
    // Only unique active experts in `sel_ids[0..n_sel)` are touched; unselected experts are skipped.
    void plan_step(uint32_t phys_layer, const int32_t *sel_ids, size_t n_sel, Exl3ShortlistPlan &out_plan);

    void record_h2d_bytes(uint32_t phys_layer, uint64_t bytes);

    bool                  is_resident(uint32_t phys_layer, uint32_t expert_id) const;
    int32_t               slot_of(uint32_t phys_layer, uint32_t expert_id) const;
    std::vector<uint32_t> resident_experts_ranked(uint32_t phys_layer) const;

    Exl3ShortlistStats stats() const;
    Exl3ShortlistStats layer_stats(uint32_t phys_layer) const;

private:
    struct Entry {
        uint64_t hits      = 0u;
        uint64_t last_step = 0u;
        int32_t  slot      = -1;
    };
    struct LayerState {
        std::vector<Entry>   entries;
        std::vector<int32_t> slot_owner;  // [eff_capacity_], -1 if free
        uint64_t             step_seq = 0u;
        uint32_t             resident = 0u;
        Exl3ShortlistStats   stats{};
    };

    Exl3ShortlistConfig     cfg_{};
    uint32_t                n_expert_     = 0u;
    uint32_t                eff_capacity_ = 0u;
    std::vector<LayerState> layers_;
};

// ---- GGUF / Embedded EXL3 Loader for Inkling 2 Mini --------------------------------------------
struct Exl3Ik2Summary {
    uint32_t     n_dense_tensors   = 0u;
    uint32_t     n_moe_tensors     = 0u;
    uint64_t     total_packed_bytes = 0u;
    Exl3Codebook default_codebook  = Exl3Codebook::Mul1;
    uint32_t     default_bits_x2   = 8u;
    uint32_t     default_had_dim   = 16u;
    uint32_t     suggested_shortlist_cap = 32u;
};

class Exl3Ik2Loader {
public:
    // Parses EXL3 metadata and discovers/validates all Inkling-2 EXL3 tensors in a GGUF file.
    // Throws std::invalid_argument / std::runtime_error on malformed EXL3 tensors or bit-widths.
    void parse_from_gguf(const q4::gguf_model_file &file,
                         uint32_t n_phys_layers,
                         uint32_t n_embd, uint32_t n_head, uint32_t n_kv_head,
                         uint32_t head_dim, uint32_t rel_length,
                         uint32_t n_expert, uint32_t n_ff, uint32_t n_vocab);

    void clear();

    bool has_any_exl3() const { return !matrices_.empty(); }
    bool has_moe_exl3() const { return summary_.n_moe_tensors > 0u; }
    bool has_dense_exl3() const { return summary_.n_dense_tensors > 0u; }

    const Exl3MatrixView *find(uint32_t phys_layer, Exl3Role role) const;
    const Exl3MatrixView *find_by_stem(const std::string &stem) const;
    const std::vector<Exl3MatrixView> &all() const { return matrices_; }
    const Exl3Ik2Summary &summary() const { return summary_; }

    // Programmatic registration (for unit tests / embedded EXL3 packs).
    void register_matrix(Exl3MatrixView view);

private:
    static uint64_t role_key(uint32_t phys_layer, Exl3Role role) {
        return (static_cast<uint64_t>(phys_layer) << 32) | static_cast<uint64_t>(role);
    }

    Exl3Ik2Summary                       summary_{};
    std::vector<Exl3MatrixView>          matrices_;
    std::unordered_map<uint64_t, size_t> by_role_;
    std::unordered_map<std::string, size_t> by_stem_;
};

}  // namespace maya::exl3_ik2
