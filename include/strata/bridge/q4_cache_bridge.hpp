// include/strata/bridge/q4_cache_bridge.hpp - Strata Cache Bridge: translate the live cache of one hybrid
// (Gated DeltaNet + QSA) model into the cache of another, without re-prefilling the history.
//
// Clean-room implementation of the method described in arXiv:2611.12062v1 ("Translating KV Caches Between
// Hybrid-Attention Language Models"), specialised to Strata's cache objects:
//
//   QSA K/V      per target QSA layer l, the nu source QSA layers closest to l's relative depth (depth_matched_layers)
//                are un-rotated on their leading rope_dims channels (analytic inverse RoPE, angles in float64), joined
//                with the target token embedding e_T(id_t), mapped by W^K / W^V (+ bias), and the K result is rotated
//                again at the same position.  The map therefore never sees a position and needs no extrapolation.
//   QSA indexer  raw 128-d target indexer keys are predicted from [K_hat_unrot || e_T(id)] by P_l (+ c_l) and pooled
//                exactly as the engine pools native keys (IxPooledBuilder: F16 round, mean of 4, weighted RMSNorm,
//                RoPE on 64 dims at the block's first position, the cell-0 spare).
//   GDN state    O(1) in the context length: S'_{l,qh,u} = sum_v A_{l,qh,u,v} S_{s(l),qh,v} B_{l,qh,u,v}, where heads are
//                addressed canonically by (key head qh, value sub-head v) so a `.strata` (grouped: qh = vh / VPK) and a
//                GGUF (tiled: qh = vh % hk) cache translate identically.
//   conv hist    not mapped: the caller replays the last `replay_tail` (default 12) prompt tokens natively on the target
//                (plan_handoff).  12 >= the 3-step GDN conv history and the 9-step PLE history, so both are rebuilt
//                exactly, and the replayed tokens are the assistant template tail the method holds back anyway.
//   multi-turn   SegmentTable tags [begin, end) ranges with the model that produced them; translate_turn only
//                translates ranges whose origin is not the target, then re-tags them, so a second call is a no-op.
//
// Portable C++20, no GPU dependency.  The CPU paths are the reference implementation (and fast enough for the GDN
// map); q4_cache_bridge_cuda.cu adds the batched 128x128 GEMMs of the GDN map on CUDA (STRATA_BRIDGE_HAVE_CUDA).
#pragma once

#include "strata/bridge/strata_bridge_file.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::bridge {

// ---- GDN head pairing --------------------------------------------------------------------------------------------

/// Which key head a value head reads.  Grouped: the HF checkpoint order kept by `.strata` packs (repeat_interleave),
/// qh = vh / VPK.  Tiled: the GGUF converters' order, qh = vh % hk (strata/kernels/gdn_pairing.hpp).
enum class GdnPairing : uint32_t { Grouped = 0, Tiled = 1 };
/// Memory order of one layer's recurrent state.  RowHeadCol: [dk][hv][dv] (the engine's GdnState::S, the GDN test
/// fixture's state0).  HeadRowCol: [hv][dk][dv].
enum class GdnStateOrder : uint32_t { RowHeadCol = 0, HeadRowCol = 1 };

struct GdnCacheLayout {
    GdnPairing pairing = GdnPairing::Grouped;
    GdnStateOrder order = GdnStateOrder::RowHeadCol;
};

/// Physical value head of canonical (qh, v).
inline uint32_t gdn_physical_head(GdnPairing p, uint32_t hk, uint32_t vpk, uint32_t qh, uint32_t v) {
    return p == GdnPairing::Grouped ? qh * vpk + v : v * hk + qh;
}
inline uint32_t gdn_key_head(GdnPairing p, uint32_t hk, uint32_t vpk, uint32_t vh) {
    return p == GdnPairing::Grouped ? vh / vpk : vh % hk;
}
inline uint32_t gdn_sub_head(GdnPairing p, uint32_t hk, uint32_t vpk, uint32_t vh) {
    return p == GdnPairing::Grouped ? vh % vpk : vh / hk;
}
/// Element (row, col) of head vh lives at `offset + row * row_stride + col`.
struct GdnHeadView {
    size_t offset;
    size_t row_stride;
};
GdnHeadView gdn_head_view(const HybridGeometry& g, GdnStateOrder order, uint32_t vh);

/// Re-lay one layer's state of the same model from one cache layout to another (src and dst must not alias).
void gdn_relayout_state(const HybridGeometry& g, const float* src, GdnCacheLayout from, float* dst, GdnCacheLayout to);
/// The conv history [conv_channels][conv_hist]: q and k channels are per key head and keep their place; the value
/// channels are per value head and move with the pairing.
void gdn_relayout_hist(const HybridGeometry& g, const float* src, GdnPairing from, float* dst, GdnPairing to);

// ---- depth matching ------------------------------------------------------------------------------------------------

/// The nu source layers (of n_src, same layer type) closest to target layer l's relative depth (of n_dst): source
/// coordinate x = (l + 1) * n_src / n_dst - 1 clamped to [0, n_src - 1]; layers ordered by |s - x|, ties to the lower
/// index.  nu = 2 straddles x; with n_src == n_dst the first entry is l itself.  The Python trainer uses the same rule.
std::vector<uint32_t> depth_matched_layers(uint32_t l, uint32_t n_dst, uint32_t n_src, uint32_t nu);

// ---- partial RoPE ----------------------------------------------------------------------------------------------------

/// Float64: angle = pos * theta^(-2i/rope_dims) evaluated in double (exact enough for positions past 2^20; matches
/// the engine's STRATA_ROPE_TABLE float64 table).  EngineFloat32: the default CUDA kernels' arithmetic,
/// (float) pos * powf(powf(theta, -2/rope_dims), i), cosf / sinf - use it to invert keys those kernels rotated.
enum class RopeAngleMode : uint32_t { Float64 = 0, EngineFloat32 = 1 };

struct RopeConfig {
    uint32_t head_dim = 256;
    uint32_t rope_dims = 64;   ///< rotated leading slice; pair i rotates channels (i, i + rope_dims / 2) (NeoX halves)
    double theta = 1e7;
    RopeAngleMode mode = RopeAngleMode::Float64;
};

/// cos / sin of the rope_dims / 2 pair angles at `pos`.
void rope_cos_sin(const RopeConfig& r, int64_t pos, double* cos_out, double* sin_out);
/// Rotate (inverse = false) or un-rotate one head in place, in double arithmetic.
void rope_apply(const RopeConfig& r, const double* cs, const double* sn, double* head, bool inverse);
/// Float convenience: rotate / un-rotate `n_heads` consecutive heads of width head_dim at `pos`.
void rope_apply_f32(const RopeConfig& r, int64_t pos, float* heads, uint32_t n_heads, bool inverse);

// ---- QSA indexer pooling ---------------------------------------------------------------------------------------------

/// The engine's pooled indexer (strata/kernels/native_qsa_indexer.hpp) on the CPU: every raw key is rounded through
/// F16; cells 0..2 of a block wait in `tail`; on a block's last cell its 4 keys are averaged, RMS-normalised with
/// gamma, rotated on rope_dims channels at pos_base + 4 * b and written to pooled[b], with the spare (`dead`, cell 0
/// repeated, rotated at 0) after it.  Translated raw keys built here reproduce what the target would have built.
class IxPooledBuilder {
public:
    bool reset(const HybridGeometry& g, std::vector<float> gamma, int32_t pos_base, int64_t max_cells,
               RopeAngleMode mode, std::string* err);
    /// Append raw keys [n][idx_dim] for cells [p0, p0 + n); p0 must equal cells().
    bool append(const float* raw, int64_t p0, int64_t n, std::string* err);
    /// Seed the incomplete block from the engine's ix_tail ([3][idx_dim], already F16-rounded) for cells [.., cells).
    bool seed(int64_t cells, const float* tail, const float* dead, const float* pooled_prefix, std::string* err);

    int64_t cells() const { return cells_; }
    uint32_t dim() const { return dim_; }
    const std::vector<float>& pooled() const { return pooled_; }   ///< [max_cells / block + 1][idx_dim]
    const std::vector<float>& tail() const { return tail_; }       ///< [block - 1][idx_dim]
    const std::vector<float>& dead() const { return dead_; }       ///< [idx_dim]
    int32_t block_pos() const { return block_pos_; }

private:
    uint32_t dim_ = 0, block_ = 4;
    RopeConfig rope_{};
    double eps_ = 1e-6;
    int32_t pos_base_ = 0;
    int64_t max_cells_ = 0, cells_ = 0;
    int32_t block_pos_ = 0;
    std::vector<float> gamma_, tail_, dead_, pooled_;
};

/// Round a float through IEEE binary16 (round to nearest even), as the engine's F16 raw-key store does.
float f16_round(float x);

// ---- the bridge ------------------------------------------------------------------------------------------------------

/// e_T(id): writes token_dim floats (the target's embed_tokens row).  Called from one thread.
using EmbedFn = std::function<void(int32_t token_id, float* out)>;

/// One QSA layer's K and V rows: row t at k + t * stride (kv_width floats, heads consecutive, head_dim each).
struct QsaLayerConstView {
    const float* k = nullptr;
    const float* v = nullptr;
    int64_t stride = 0;
};
struct QsaLayerView {
    float* k = nullptr;
    float* v = nullptr;
    int64_t stride = 0;
};

struct TranslateOptions {
    int n_threads = 0;                             ///< 0: hardware concurrency
    int64_t pos_base = 0;                          ///< RoPE position of token 0
    RopeAngleMode src_rope = RopeAngleMode::Float64;
    RopeAngleMode dst_rope = RopeAngleMode::Float64;
};

/// What the caller replays natively on the target after a handoff of n_tokens.
struct HandoffPlan {
    int64_t translate_end = 0;   ///< translate tokens [0, translate_end); the source GDN state must be the one at this point
    int64_t replay_begin = 0;    ///< then run tokens [replay_begin, replay_begin + replay_count) on the target
    int64_t replay_count = 0;
};

class CacheBridge {
public:
    /// Takes the file, validates every tensor against the two geometries, and prepares the layer tables.
    bool init(BridgeFile file, std::string* err);
    bool load(const std::string& path, std::string* err);

    const BridgeFile& file() const { return file_; }
    const HybridGeometry& src() const { return file_.src; }
    const HybridGeometry& dst() const { return file_.dst; }
    const std::vector<uint32_t>& qsa_sources(uint32_t l) const { return qsa_src_[l]; }
    uint32_t gdn_source(uint32_t l) const { return gdn_src_[l]; }

    HandoffPlan plan_handoff(int64_t n_tokens, int64_t n_tail = -1) const;

    /// QSA K/V of tokens [t0, t1) for every target layer.  src: n_qsa source layers; dst: n_qsa target layers (rows
    /// t0..t1-1 written).  token_ids is indexed by absolute token; required when the bridge was trained with token
    /// embeddings.  ix_raw (optional): [dst.n_qsa][t1 - t0][dst.idx_dim] predicted raw indexer keys.
    bool translate_qsa(const QsaLayerConstView* src, const QsaLayerView* dst, int64_t t0, int64_t t1,
                       const int32_t* token_ids, const EmbedFn& embed, float* ix_raw, const TranslateOptions& opt,
                       std::string* err) const;

    /// Recover token ids of [t0, t1) from the first source QSA layer's K through the L0 codebook (flag
    /// kBridgeFlagL0Codebook): nearest codebook row (L2) to l0.proj * unrot(K).  ids_out indexed from t0.
    bool recover_token_ids(const QsaLayerConstView& src_layer0, int64_t t0, int64_t t1, int32_t* ids_out,
                           const TranslateOptions& opt, std::string* err) const;

    /// GDN recurrent states, O(1): src_states[s] is source GDN layer s (layout src_layout), dst_states[l] target layer
    /// l (written whole).
    bool translate_gdn(const float* const* src_states, GdnCacheLayout src_layout, float* const* dst_states,
                       GdnCacheLayout dst_layout, const TranslateOptions& opt, std::string* err) const;

    /// Canonical A / B of target GDN layer l: [hk][vpk_dst][vpk_src][dk_dst][dk_src] and [..][dv_src][dv_dst].
    const float* gdn_a(uint32_t l) const { return gdn_a_[l]; }
    const float* gdn_b(uint32_t l) const { return gdn_b_[l]; }
    /// false when the (qh, u, v) block of A or B is all zero (skipped).
    bool gdn_block_live(uint32_t l, uint32_t qh, uint32_t u, uint32_t v) const;

private:
    BridgeFile file_;
    std::vector<std::vector<uint32_t>> qsa_src_;
    std::vector<uint32_t> gdn_src_;
    std::vector<const BridgeTensor*> wk_, bk_, wv_, bv_, ixp_, ixc_;
    std::vector<const float*> gdn_a_, gdn_b_;
    std::vector<uint8_t> gdn_live_;
    const BridgeTensor* l0_proj_ = nullptr;
    const BridgeTensor* l0_codebook_ = nullptr;
    std::vector<float> l0_norm2_;
};

/// Tensor names (shared with the Python exporter).
std::string qsa_tensor_name(uint32_t layer, const char* what);   ///< "qsa.<l>.<what>", what in wk bk wv bv ixp ixc
std::string gdn_tensor_name(uint32_t layer, const char* what);   ///< "gdn.<l>.<what>", what in a b

/// The shapes init() requires (for writers and tests).
std::vector<std::pair<std::string, std::vector<uint64_t>>> expected_bridge_tensors(const BridgeFile& header);

// ---- multi-turn segments ---------------------------------------------------------------------------------------------

struct Segment {
    int64_t begin = 0;
    int64_t end = 0;
    uint64_t origin = 0;   ///< model id that produced the cache of [begin, end)
};

class SegmentTable {
public:
    /// Append [begin, end) produced by `origin`; begin must equal end() (the history is contiguous).
    bool append(int64_t begin, int64_t end, uint64_t origin, std::string* err);
    /// Ranges whose origin is not `target`, in order.
    std::vector<Segment> pending(uint64_t target) const;
    /// Mark [begin, end) as now held natively by `target` (after translation); merges equal neighbours.
    void retag(int64_t begin, int64_t end, uint64_t target);
    const std::vector<Segment>& segments() const { return segs_; }
    int64_t end() const { return segs_.empty() ? 0 : segs_.back().end; }

private:
    std::vector<Segment> segs_;
};

struct TurnStats {
    int64_t tokens_translated = 0;
    int segments_translated = 0;
    bool gdn_translated = false;
};

/// One handoff turn: translate every pending (non-target-origin) segment's QSA K/V (+ indexer keys into ix, one
/// builder per target QSA layer, may be null), then the GDN state once if anything was pending, and re-tag.  Segments
/// already held by the target are never touched, so repeating the call translates nothing.
struct TurnCaches {
    const QsaLayerConstView* src_qsa = nullptr;
    const QsaLayerView* dst_qsa = nullptr;
    IxPooledBuilder* ix = nullptr;
    const float* const* src_gdn = nullptr;
    GdnCacheLayout src_gdn_layout{};
    float* const* dst_gdn = nullptr;
    GdnCacheLayout dst_gdn_layout{};
};
bool translate_turn(const CacheBridge& bridge, SegmentTable& table, uint64_t target_id, const TurnCaches& caches,
                    const int32_t* token_ids, const EmbedFn& embed, const TranslateOptions& opt, TurnStats* stats,
                    std::string* err);

// ---- CUDA (q4_cache_bridge_cuda.cu, built only with STRATA_BRIDGE_HAVE_CUDA) ----------------------------------------

/// The GDN map on the GPU: A / B uploaded once (FP32), then batched 128x128 GEMMs over every (layer, qh, u, v).
struct GdnDeviceBridge;
GdnDeviceBridge* gdn_device_create(const CacheBridge& bridge, std::string* err);
void gdn_device_destroy(GdnDeviceBridge* d);
/// d_src[s] / d_dst[l]: device pointers to whole-layer states (host arrays of device pointers).  stream: cudaStream_t.
bool gdn_device_translate(GdnDeviceBridge* d, const float* const* d_src, GdnCacheLayout src_layout,
                          float* const* d_dst, GdnCacheLayout dst_layout, void* stream, std::string* err);

}  // namespace strata::bridge
