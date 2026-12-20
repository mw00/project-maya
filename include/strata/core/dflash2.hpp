// DFlash2 parallel block-diffusion drafter (CUDA / HIP).
//
// The pack defines the hidden width, target tap layers, attention heads and grouped convolution.
// The block holds the anchor and seven masks. The rank-256 selector walks the head's top 16
// candidates at each position, producing seven draft tokens from one forward pass.
//
//   context    concatenate the target taps -> fc -> hidden_norm -> per-layer K (norm + rope) and V -> ring
//   block      8 rows: embed(anchor), embed(mask) x 7; per layer
//                rms -> dynamic 2-tap conv (prepare) -> q, k, v -> q/k norm + rope -> attention over the ring + the block's own keys
//                -> o -> conv (finish) + residual -> rms -> conv (prepare) -> gate/up -> silu*up -> down -> conv (finish) + residual
//   selector   final norm -> head over the draft vocabulary (rows 1..7) -> top-16 -> walk
//
// The ring holds only COMMITTED rows (an accepted window row's taps arrive after the verify window), and the block's keys stay outside
// it, so a rejected draft leaves nothing to roll back.  One CUDA graph per context-row count n = 1..8 holds the context update and the
// block; the host stages the positions and the anchor and waits for the 7 drafts.
#pragma once
#include <cstdlib>

#include "strata/core/session.hpp"
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>
#include "strata/core/green_ctx.hpp"

#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include "strata/spec/ubtree.hpp"

#include <vector>

namespace strata::core {

class NativeHead;

class Dflash2Drafter {
public:
    static constexpr int kRows = 8;           ///< block rows: the anchor + 7 masks
    static constexpr int kDrafts = kRows - 1;
    static constexpr int kRing2048 = 2048;    ///< positions the deferred-rows buffer holds
    static constexpr int kRing = 2064;        ///< K/V slots per layer: the 2048 window + slack for rows written ahead of a rejection

    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// Reads the pack (tools/dflash2_pack.py) to the GPU `device` and allocates the ring and the buffers.
    bool load(const std::string& pack_path, int device, std::string& err);
    /// The target's embedding and head (and the draft vocabulary file, "" or missing: the whole head).
    /// `head_device` >= 0 and not this card's: the head sits on another card (a layer split's last stage); the draft vocabulary's rows are gathered there and
    /// copied over once, so the drafter can sit on the first stage's card.
    bool bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err, int head_device = -1);
    /// STRATA_DF2_HEAD=native (CUDA / HIP): bind() ignores the vocabulary file and runs the draft head on the target's whole head (no pruned copy).
    static bool head_native() { const char* e = std::getenv("STRATA_DF2_HEAD"); return e != nullptr && e[0] == 'n'; }
    /// DF-05: before bind, the MTP drafter's gathered draft-head rows and vocabulary (device pointers it keeps owning) when they are the same bytes this
    /// drafter would gather; bind then uses them instead of a second copy (about 213 MiB on Flash-Next) and checks the vocabulary against the file.
    struct SharedHead { const uint8_t* rows = nullptr; const int32_t* vocab_dev = nullptr; const std::vector<int32_t>* vocab_host = nullptr; int64_t n = 0; int type = -1; };
    void share_head(const SharedHead& s) { shared_ = s; }
    bool head_shared() const { return dhead_shared_; }
    /// Tests: an embedding callback and a head given as raw rows of `head_type` (a native_mmvq type).
    using EmbedFn = std::function<void(const int32_t* tokens_dev, int n, float* out, cudaStream_t)>;
    bool bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err);

    /// Batch slots and layer splits.  A slot's drafter shares this one's immutable pack, embedding callback and draft head (same card) and owns only
    /// its ring, buffers, streams and graphs (about 100 MiB): `clone_alloc` after the parent's `load`, `clone_bind` after its `bind`, then `set_max_drafts` and `prepare` as for the parent.
    bool clone_alloc(const Dflash2Drafter& parent, std::string& err);   ///< after the parent's load: streams and buffers (before the expert cache is sized)
    bool clone_bind(const Dflash2Drafter& parent, std::string& err);    ///< after the parent's bind: the shared head, embedding and the draft logits
    /// Copy another drafter's context (ring, tags, token history, epoch) exactly: a request that moves between the solo session and a batch slot.  Same card.
    bool copy_state_from(Dflash2Drafter& src, std::string& err);
    /// A fixed device buffer [kRows][taps][n_embd] on this drafter's card: where a layer split's stages land their taps (Verifier::gather_taps) and the
    /// graphs are captured on it.  Allocated at load.
    float* landing() const { return landing_; }
    int device() const { return device_; }
    int n_taps() const { return (int) taps_.size(); }
    int64_t ring_hi() const { return ring_hi_; }

    /// DEFERRED CONTEXT (batch slots): a round with no spare window rows needs no draft, so a slot's drafter skips its forward work for that round.  The committed
    /// rows' taps wait in a pinned host buffer instead (last 2048 positions of one contiguous run, allocated at the first deferral); catch_up replays
    /// them through context() (the same kernels, in order, so the ring ends up as if every row had been taken at once) when spare rows return.
    /// defer_rows returns where to write `n` rows of taps for positions pos0 ... (a position that does not follow the held run starts a new one); the caller
    /// fills them (and waits for the copy) before the next catch_up.
    float* defer_rows(int64_t pos0, int n, std::string& err);
    bool has_deferred() const { return dpend_hi_ > dpend_lo_; }
    int64_t deferred_count() const { return dpend_hi_ - dpend_lo_; }
    int64_t deferred_hi() const { return dpend_hi_; }
    const float* deferred_row(int64_t pos) const { return dpend_ + (size_t) (pos % kRing2048) * (size_t) (taps_.size() * (size_t) N_); }
    /// Replays the held rows below `upto` (at most the last 2047 of them) into the ring and drops them from the run (rows from `upto` on stay held).
    bool catch_up(int64_t upto, std::string& err);
#ifdef STRATA_RTX30_CUDA
    void clear_deferred();
#else  // not STRATA_RTX30_CUDA: the base text
    void clear_deferred() { dpend_lo_ = dpend_hi_ = 0; }
#endif  // STRATA_RTX30_CUDA
    int64_t n_catchups = 0, n_catchup_rows = 0, n_deferred_rows = 0;
    double ms_catchup = 0;

    /// A new request: the ring is empty again.
    void reset();
    /// Serve: a request starts with prompt `ids` (n tokens) and the session continues at `resume`.  The drafter keeps the token history of the rows its ring
    /// was filled for, and (RING LOG, below) the activation rows those K/V rows were made from.  The window the first draft will read is the n - 2047 ... n - 1
    /// positions; the part of it below `resume` is not read again by the prompt, so it must already be in the ring:
    ///   - the live lineage's history agrees with ids[0, resume) (a conversation going on, a repeated or rewound prefix): the ring slots a later, longer turn
    ///     overwrote (the ring wraps every 2064 positions) are rebuilt from the log;
    ///   - a parked lineage (kept in the stash when another conversation took over) agrees: it is swapped in and the window rebuilt from its log;
    ///   - neither: the ring starts over and `*cold` is set (the drafts are poor for the first rounds, never wrong: the verify decides).
    /// `*cold` is also set when some of the window's rows could not be rebuilt (never logged).
    bool begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold);
    /// RING LOG (STRATA_DF2_RING_LOG=0 turns it off, which restores the pre-log behaviour for A/Bs).  Every context update copies the activation rows the K/V of all
    /// layers are computed from (the int8 codes and block scales after hidden_norm)
    /// into a host log of the lineage; a rebuild runs the layers' K/V projections, norms, rope and ring writes over the logged rows, with the same kernels, so the
    /// rebuilt K/V bytes are those of the original update.  A lineage replaced by another is moved (not copied) into a stash of STRATA_DF2_LOG_MIB (default 256) MiB.
    struct RingStats {
        int64_t requests = 0, rebuilds = 0, rows_rebuilt = 0, rows_missing = 0, stash_hits = 0, stash_stores = 0, stash_evictions = 0, cold_starts = 0;
        double ms_rebuild = 0, ms_swap = 0;
    };
    RingStats ring_stats;
    int64_t last_rebuilt = 0, last_missing = 0;   ///< the last begin_request: ring rows rebuilt, rows that could not be
    double last_ms = 0;
    bool last_swapped = false;                    ///< ... and whether a parked lineage was brought back
    bool ring_log_on() const { return log_on_; }
    /// Allocates the log's pinned staging and turns the log on (STRATA_DF2_RING_LOG=0 keeps it off). alloc() calls it; a clone that skips alloc() calls it after its
    /// own allocation, on its device. Without it the log stays off and begin_request uses the pre-log rule.
    void init_ring_log();
    /// A request moves between two drafters whose rings were copied on the device (solo <-> a --parallel slot): the host side goes with it. The lineage's log is
    /// shared copy-on-write, the tag shadow and the epoch are copied (the caller copies kring_/vring_/tag_ on the device).
    void copy_log_state_from(const Dflash2Drafter& src);
    uint64_t ring_log_bytes() const;     ///< host bytes of the live lineage's log
    uint64_t ring_stash_bytes() const;   ///< host bytes of the parked lineages
    uint64_t ring_scratch_bytes() const { return rb_bytes_; }   ///< VRAM of the rebuild scratch (0 until the first rebuild)
    /// Serve: rows [pos0, pos0 + n) were committed with these tokens (a prompt chunk, a prompt window, a decode window's accepted rows).
    void note_rows(const int32_t* toks, int64_t n, int64_t pos0);
    /// Context rows without a draft: `n` rows of taps (device, [n][n_taps * n_embd]) for positions pos0 ... pos0 + n - 1.
    bool context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    /// The same without the wait: the rows are queued on the drafter's stream (n <= kRows) and a later context_wait() (or the next draft / context call, which
    /// waits first) finds them done.  The taps must stay as they are until then.  --draft auto keeps the idle drafter current this way, overlapped with the other's draft.
    bool context_async(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    bool context_wait(std::string& err);
    /// One round: the new context rows (n_new >= 1: the committed window rows, taps device [n_new][n_taps * n_embd], positions pos0 ...; > kRows flushes context() then runs block-only exec_[0]),
    /// then the block for `anchor` (the last committed token, at pos0 + n_new).  `drafts` / `probs` get kDrafts entries (the
    /// selector's pick and its probability).  The taps pointer must be the same device buffer on every call (graphs are captured on it).
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err);
    /// Block-only 2nd-block chained draft at anchor position `s` using existing KV ring (0 KV mutation, 0 rollback).
    bool draft_block_only(int64_t s, int32_t anchor, int32_t* drafts, float* probs, std::string& err);
    /// Overlap-bridged block-only draft: places `n_prefix` (1..5) known tail tokens of Block 1 into block slots 0..n_prefix-1
    /// at RoPE `s_start..s_start+n_prefix-1` and MASK in remaining slots, outputting `8 - n_prefix` new drafts.
    bool draft_block_overlap(int64_t s_start, const int32_t* prefix_toks, int n_prefix,
                             int32_t* drafts, float* probs, int& n_out, std::string& err);
    /// R9700 Addition 1: 128K QSA-sparse drafter KV pool + Eagle-3 feature-conditioned adapter.
    bool sparse_kv_enabled() const { return sparse_kv_on_; }
    bool has_eagle_proj() const { return has_eagle_proj_; }
    void reset_long_pool(int prompt_stride = 1);
    bool context_long(const float* taps_dev, int64_t n, int64_t pos0, int stride, std::string& err);
    void set_qsa_sel(const int32_t* sel_row_dev, int sel_cap) { qsa_sel_row_ = sel_row_dev; qsa_sel_cap_ = sel_cap; }
    /// Eagle-3 feature-conditioned overlap draft (uses Block-1 saved fn_ + kdraft_/vdraft_ + eagle_proj.weight).
    bool draft_block_eagle(int64_t s_start, const int32_t* prefix_toks, int src_row0, int n_prefix, int n_draft_kv,
                           int32_t* drafts, float* probs, int& n_out, std::string& err);
    /// R9700 Phase-3 Breakthrough A: 2 x 8 = 16-row single-tile WMMA batched conditional 2-branch DFlash2.
    /// Runs Branch 0 (pfx0[0..n_prefix-1], MASK..) and Branch 1 (pfx1[0..n_prefix-1], MASK..) in ONE M=16 WMMA pass
    /// (reading 215 MiB weights + 55 MiB head ONCE), returning conditional TreePlan16 sub-trees for both branches.
    bool draft_block_2branch(int64_t s0, const int32_t* pfx0, int64_t s1, const int32_t* pfx1, int n_prefix,
                             strata::spec::TreePlan16& out0, strata::spec::TreePlan16& out1, std::string& err,
                             bool refresh_sparse_kv = false, bool use_eagle = false, int src_row0 = 0, int n_draft_kv = 0);

    /// draft() in two halves: draft_launch queues the round's graph and returns, draft_finish waits and reads the picks.  Several drafters (batch slots, each on its
    /// own stream) can launch first and finish after, so their graphs run at the same time.
    bool draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err);
    bool draft_finish(int32_t* drafts, float* probs, std::string& err);

    /// Captures the eight round graphs (n_new = 1..8) on `taps` now, so no round pays for a capture.
    bool prepare(const float* taps_dev, std::string& err);

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    /// Opt-in (STRATA_DF2_OVERLAP_CTX=1): pre-capture context-only CUDA graphs ctx_exec_[1..kRows] on cs2_
    /// so speculative context updates can overlap the target's lm_head via an external taps_ready event.
    bool prepare_spec_ctx(const float* taps_dev, std::string& err);
    /// Queue speculative context update for `n` rows at `pos0` on cs2_, waiting on `taps_ready_ev` before running ctx_exec_[n].
    void spec_ctx_launch(cudaEvent_t taps_ready_ev, int n, int64_t pos0);
    /// Synchronize (bounded by timeout_ms) and discard any in-flight speculative context update, invalidating host and GPU ring tags.
    void spec_ctx_cancel(int timeout_ms = 5000);
    bool spec_ctx_ready() const { return spec_ctx_ready_; }
    bool spec_ctx_in_flight() const { return spec_ctx_in_flight_; }
#endif

    /// The most drafts a window will use (the engine's widest window - 1, 1..kDrafts; default kDrafts).  The head, the top-k and the selector's walk run for that
    /// many rows only: the first `n` drafts and probabilities are bitwise the ones a full block makes (every row is its own column, the walk goes left to right);
    /// draft() returns token 0 with probability 0 for the rest.  Before prepare() / the first draft(); a later change drops the captured graphs.
    void set_max_drafts(int n);
    /// Spec S2 (STRATA_UBTREE): enable zero-retrain compact T<=8 UBTree selection inside the draft graph.
    void set_tree_mode(bool on, bool tail_sink = true);
    bool tree_mode() const { return tree_mode_; }
    /// Populate `plan` from the most recent draft() / draft_finish() when tree_mode() is enabled.
    void last_tree(strata::spec::TreePlan& plan) const;
    /// R9700 Phase-2: enable zero-retrain Bayes-optimal T<=16 Tree16 selection inside the draft graph.
    void set_tree16_mode(bool on, bool tail_sink = true);
    bool tree16_mode() const { return tree16_mode_; }
    /// Populate `plan` (T<=16) from the most recent draft() / draft_block_only() when tree16_mode() is enabled.
    void last_tree16(strata::spec::TreePlan16& plan) const;

    uint64_t vram_bytes() const { return vram_; }
    int64_t n_draft_vocab() const { return n_dvocab_; }
    int n_embd() const { return N_; }
    int n_layers() const { return L_; }
    int n_kv_heads() const { return NKV_; }
    int mask_token() const { return mask_token_; }   ///< the token whose embedding fills the block's 7 mask rows (the split engine stages the block's embeddings itself)
    const std::vector<int>& tap_layers() const { return taps_; }
    const std::string& pack_tap() const { return pack_tap_; }
    const std::string& pack_source() const { return pack_source_; }
    cudaStream_t stream() const { return cs_; }
    /// Opt-in G2 disjoint Green Context partition (#8962): bind drafter streams to decode_ctx.
    void set_green_ctx(const GreenPartition* gp) { green_ = gp; }
    /// Diagnostics (STRATA_DF2_DUMP): the final normalized block rows of the last draft(), host copy.
    bool debug_rows(std::vector<float>& rows, std::string& err);
    /// Tests: the whole ring as it is now (layer-major: per layer K then V, each [KV heads][kRing slots][128]) and its slot tags (epoch << 32 | position, -1 none).
    bool debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err);

    double ms_draft = 0, ms_gpu = 0, ms_ctx = 0, ms_capture = 0;
    int64_t rounds = 0;

private:
    struct Tensor { std::string name, dtype; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    const Tensor& find(const std::string& name) const;
    const void* q8(const std::string& name) const { return blob_ + find(name).off; }
    const float* f32(const std::string& name) const { return reinterpret_cast<const float*>(blob_ + find(name).off); }
    /// planar Q8 matrices (1..3 of them, same input width) times the planar activations in xqp_ / xdp_ (ncols columns)
    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd, bool prefer_tc = false);
    bool record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope = true,
                        const int32_t* pos_dev = nullptr, const int32_t* epoch_dev = nullptr);
    bool record_block(cudaStream_t cs, std::string& err, bool rope = true);
    bool capture(int n, const float* taps, std::string& err);
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    bool capture_spec_ctx(int n, const float* taps, std::string& err);
    cudaError_t clear_ring_tags_gpu(int64_t pos0, int count, cudaStream_t cs);
    void spec_ctx_cancel_impl(int timeout_ms, cudaStream_t extra_drain);
#endif
    bool alloc(std::string& err);
    struct Prof;
    Prof* prof_ = nullptr;
    void stamp(const char* name);
    void prof_collect();
    void prof_report() const;
    void prof_free();

    int device_ = -1;
    const GreenPartition* green_ = nullptr;
    cudaStream_t cs_ = nullptr;
    std::vector<Tensor> tensors_;
    uint8_t* blob_ = nullptr;
    bool blob_shared_ = false;      ///< blob_ (and the bound head) belong to the parent drafter (clone_for_slot)
    float* landing_ = nullptr;
#ifdef STRATA_RTX30_CUDA
    float* dpend_ = nullptr;        ///< pinned host (or bounded-pool pageable fallback): deferred taps, row = position % kRing2048
    size_t dpend_bytes_ = 0;
    bool dpend_pinned_ = true;
#else  // not STRATA_RTX30_CUDA: the base text
    float* dpend_ = nullptr;        ///< pinned host: deferred taps, row = position % kRing2048
#endif  // STRATA_RTX30_CUDA
    int64_t dpend_lo_ = 0, dpend_hi_ = 0;
    bool make_streams(std::string& err);
    uint64_t vram_ = 0;
    bool q4_ = false;   // the pack's matrices are Q4_0 (tools/dflash2_pack.py --q4_0)
    static constexpr int kMaxLayers = 8;
    int conv_stride() const { return 4 * (N_ / group_); }  // two convolutions of two taps each
    // DF2P v1 Flash-Next defaults; cfg records override these before allocation.
    int N_ = 2560, L_ = 5, NH_ = 32, NKV_ = 8, HD_ = 128, I_ = 7680, window_ = 2048, group_ = 16, rank_ = 256, mask_token_ = 0;
    float theta_ = 10000.0f, eps_ = 1e-6f;
    std::vector<int> taps_;
    std::string pack_tap_, pack_source_;
    int64_t vocab_ = 0;

    // target pieces
    EmbedFn embed_;
    const void* head_w_ = nullptr;
    int head_type_ = -1;
    int64_t n_dvocab_ = 0;
    int32_t* dvocab_ = nullptr;
    uint8_t* dhead_ = nullptr;      ///< the draft vocabulary's head rows (owned), or null with head_w_ the whole head
    SharedHead shared_;             ///< offered by the MTP drafter (DF-05)
    bool dhead_shared_ = false;     ///< dhead_ / dvocab_ are the MTP drafter's, not freed here
    bool bound_ = false;

    // device buffers
    int32_t* d_meta_ = nullptr;     ///< [0..7] context positions, [8..15] block positions, [16] anchor token, [17] anchor position, [24..31] block tokens
    int32_t* h_meta_ = nullptr;     ///< host staging of d_meta_ (mapped; m_meta_ is its device alias)
    int32_t* m_meta_ = nullptr;
    int32_t* h_out_ = nullptr;      ///< pinned: 7 draft tokens then 7 probabilities
    float* hp_out_ = nullptr;
    void *kring_[kMaxLayers] = {}, *vring_[kMaxLayers] = {};
    bool ring_bf16_ = false;        ///< CUDA sm_80+ BF16 KV ring (halves KV ring VRAM & bandwidth, bit-exact with TC attention)
    float *rt_ctx_ = nullptr, *rt_blk_ = nullptr;   ///< rope tables of the context rows and of the block rows: one allocation, rt_blk_ = rt_ctx_ + 8 * 128
    double* rope_inv_ = nullptr;   ///< theta^(-2 i / 128), once
    cudaEvent_t ev_hs_[2] = {};     ///< the selector's projection runs beside the head
    uint8_t* xq_ = nullptr;         ///< the head's q8_1 activations
    uint8_t* xil_ = nullptr;        ///< their interleaved copy (the head's native_mmvq_il kernel, CUDA)
    uint8_t* xqp_ = nullptr;        ///< planar activations of the drafter's own GEMMs (kernels/dflash2.hpp)
    float* xdp_ = nullptr;
    uint8_t* xqc_ = nullptr;        ///< the same for the context update, which runs beside the block
    float* xdc_ = nullptr;
    cudaStream_t cs2_ = nullptr;    ///< the context update's branch of the round graph
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr, ev_ctx_[kMaxLayers] = {};
    bool fork_ = false;             ///< recording the forked graph: layer l's attention waits for ev_ctx_[l]
    float *fcy_ = nullptr, *hctx_ = nullptr, *kc_ = nullptr, *vc_ = nullptr;
    float *h_ = nullptr, *xn_ = nullptr, *xc_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qn_ = nullptr, *k_ = nullptr, *v_ = nullptr, *kblk_ = nullptr;
    float *ao_ = nullptr, *o_ = nullptr, *gate_ = nullptr, *up_ = nullptr, *mlp_ = nullptr, *part_ = nullptr, *fn_ = nullptr;
    float *logits_ = nullptr, *topval_ = nullptr, *hsel_ = nullptr, *out_prob_ = nullptr;
    int32_t *toptok_ = nullptr, *out_tok_ = nullptr;
    uint32_t* topscratch_ = nullptr;
    cudaGraphExec_t exec_[kRows + 1] = {};
    cudaGraphExec_t exec_tree_[kRows + 1] = {};
    cudaGraphExec_t exec_eagle_[5] = {};
    cudaGraphExec_t exec_2br_[5] = {};
    cudaGraphExec_t exec_2br_eagle_[5] = {};
    float* fn_2br_ = nullptr;
    double ms_eagle_gpu = 0.0;
    double ms_2br_gpu = 0.0;
    int eagle_rounds = 0;
    int rounds_2br = 0;
    bool record_block_2branch(cudaStream_t cs, int n_prefix, bool use_eagle, std::string& err, bool rope = true);
    bool capture_2branch(int n_prefix, bool use_eagle, std::string& err);
    // ---- R9700 Addition 1: 128K QSA-sparse KV pool & Eagle-3 feature conditioning
    static constexpr int kPosMapCap = 135168;
    bool sparse_kv_on_ = false;
    bool has_eagle_proj_ = false;
    int long_cap_ = 0;
    int long_cursor_ = 0;
    int long_stride_ = 1;
    int local_keep_ = 1912;
    int max_long_keys_ = 128;
    uint16_t* kpool_[kMaxLayers] = {};
    uint16_t* vpool_[kMaxLayers] = {};
    uint16_t* ksparse_all_ = nullptr;
    uint16_t* vsparse_all_ = nullptr;
    int32_t* pos_to_slot_ = nullptr;
    int32_t* d_sparse_slots_ = nullptr;
    int32_t* d_nlong_ = nullptr;
    int32_t* d_long_slots_tmp_ = nullptr;
    const int32_t* qsa_sel_row_ = nullptr;
    int qsa_sel_cap_ = 0;
    // Eagle-3 Block-1 -> Block-2 saved hidden state + drafted K/V
    float* fn_save_ = nullptr;
    float* eagle_feat_ = nullptr;
    float* kdraft_[kMaxLayers] = {};
    float* vdraft_[kMaxLayers] = {};
    bool record_block_eagle(cudaStream_t cs, int n_prefix, std::string& err, bool rope = true);
    bool capture_eagle(int n_prefix, std::string& err);
    const float* graph_taps_ = nullptr;
    int ndraft_ = kDrafts;
    bool tree_mode_ = false;
    bool tree16_mode_ = false;
    bool tree_sink_ = true;          ///< drafts a window can use (set_max_drafts)
    int64_t have_ctx_ = 0;
    // ---- ring log (see begin_request)
    static constexpr int kLogChunk = 256;   ///< positions per log chunk (allocated on first use: a window logged near the end of a long prompt costs 8 chunks)
    struct LogChunk { std::vector<int8_t> q; std::vector<float> d; std::vector<uint8_t> ok; };   ///< codes [kLogChunk][N_], scales [kLogChunk][N_ / 32], row logged
    struct Lineage {
        std::vector<int32_t> hist;                        ///< the token of every position the ring was filled for (serve)
        std::vector<std::shared_ptr<LogChunk>> chunks;    ///< the activation rows by position / 256 (copy on write: a stashed copy shares them)
        bool logged(int64_t pos) const;
        uint64_t bytes() const;
        void truncate(int64_t keep, int width);           ///< forget the rows of positions >= keep
        LogChunk& writable(size_t chunk, int width);      ///< the chunk, allocated or un-shared first
    };
    Lineage cur_;                                         ///< the lineage the ring belongs to
    std::deque<Lineage> stash_;                           ///< parked lineages, newest last
    bool log_on_ = false;           ///< set by init_ring_log() once the pinned staging exists
    uint64_t stash_budget_ = 256ull << 20;
    int8_t* h_logq_ = nullptr;      ///< pinned: the last update's codes [kRows][N_] ...
    float* h_logd_ = nullptr;       ///< ... and scales [kRows][N_ / 32], filled by the update's graph
    int64_t pend_pos0_ = -1;        ///< positions the update in flight will leave in h_log*
    int pend_n_ = 0;
    int64_t slot_pos_[kRing] = {};  ///< host shadow of the device ring tags: (epoch << 32 | position) of the row each slot holds, -1 none
    uint8_t* rb_q_ = nullptr;       ///< rebuild scratch (device): the window's codes, scales and positions
    float* rb_d_ = nullptr;
    int32_t* rb_pos_ = nullptr;
    uint64_t rb_bytes_ = 0;
    void log_stage(int64_t pos0, int n);       ///< an update of rows [pos0, pos0 + n) is queued: remember where its h_log* rows go, mark the slots
    void log_flush();                          ///< after the stream sync: move the staged rows into the lineage's log
    void log_rows(int64_t pos0, int n, const int8_t* q, const float* d);
    bool rebuild(int64_t lo, int64_t hi, int64_t* rebuilt, int64_t* missing, std::string& err);
    void stash_push(Lineage&& l);
    void invalidate_ring();                    ///< a new epoch: every slot is stale, the shadow forgets them
    bool record_kv(int n, cudaStream_t cs, const uint8_t* xq, const float* xd, const int32_t* pos, std::string& err,
                   const int32_t* epoch_dev = nullptr);
    // Opt-in STRATA_DF2_KV_FUSE=1 and STRATA_DF2_ATTN_SPLIT=1 device state
    int attn_chunks_ = kernels::kDf2MaxChunks;
    bool kv_fuse_ = false;
    bool kv_fuse_q4_ = false;
    kernels::Df2KvLayerDesc* d_kv_desc_ = nullptr;
    float* kc_all_ = nullptr;
    float* vc_all_ = nullptr;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    // Opt-in STRATA_DF2_OVERLAP_CTX=1 speculative context overlap state
    cudaGraphExec_t ctx_exec_[kRows + 1] = {};
    int32_t* d_ctx_meta_ = nullptr;
    int32_t* h_ctx_meta_ = nullptr;
    int32_t* m_ctx_meta_ = nullptr;
    cudaEvent_t ev_spec_ctx_done_ = nullptr;
    const float* spec_ctx_taps_ = nullptr;
    bool spec_ctx_ready_ = false;
    bool spec_ctx_in_flight_ = false;
    bool spec_ctx_ev_valid_ = false;
    bool spec_ctx_timed_out_ = false;
    int spec_ctx_n_ = 0;
    int64_t spec_ctx_pos0_ = -1;
    int32_t spec_ctx_epoch_ = 0;
#endif
    int64_t ring_hi_ = 0;           ///< one past the highest position written in this epoch
    bool ctx_pending_ = false;      ///< context_async() queued rows nobody has waited for yet
    int32_t epoch_ = 0;             ///< stamped into the ring tags: a new epoch makes every older slot invalid
    int64_t* tag_ = nullptr;        ///< per ring slot: (epoch << 32 | position) of the row it holds, -1 none
    cudaEvent_t ev_a_ = nullptr, ev_b_ = nullptr;
    bool timing_ = false;
    bool launched_ = false;         ///< draft_launch ran, draft_finish has not
    int launch_n_ = 0;
    int64_t launch_pos0_ = 0;
    std::chrono::steady_clock::time_point launch_t0_{};
    // Lazy batched context scratch (kCtxBatch = 64 rows, ~2.2 MiB) for fast zero-sync prompt context updates
    struct CtxBatch;
    CtxBatch* ctx_batch_ = nullptr;
    bool ensure_ctx_batch(std::string& err);
    void free_ctx_batch();
};

}  // namespace strata::core
