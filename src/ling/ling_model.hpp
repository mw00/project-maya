// src/ling/ling_model.hpp - Ling-3.2-air (llama.cpp bailingmoe3) inference engine.
// Supports 1..N GPUs (layer split with verified peer copies), adaptive per-expert VRAM/RAM/NVMe-SSD tiers,
// GPU PCIe fetch (CUDA-graphable), AVX2 CPU lane with GPU-parity mode, double-buffered batched prefill,
// FP16 / INT8 MLA latent KV cache up to 262K context, persistent restore points, vision, and blk.42 MTP + lookup.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "hy4_kernels.cuh"
#include "hy4_lane.hpp"
#include "hy4_tp.hpp"
#include "ling_kernels.cuh"
#include "ling_rope.hpp"

namespace ling::kv_index { struct RamHolderLedger; }

#include "ling_restore.hpp"
#include "ling_sys.hpp"
#include "ling_vision.hpp"

namespace maya {
class GgufFile;
struct TensorInfo;
}

namespace ling {

class GgufSet;   // ling_model.cu: a GGUF whole or in llama.cpp's shards

// Recoverable request-scoped routing/input error (fails the request, engine stays alive).
struct RouteError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Fatal sticky GPU error (names the first faulting kernel; engine exits cleanly for server restart).
struct GpuFaultError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class OffloadMode {
    kAuto = 0,   // measured per-PC split between GPU PCIe fetch, mix, and CPU lane
    kGpu  = 1,   // GPU adaptive VRAM cache + GPU fetch_copy (CUDA graph)
    kMix  = 2,   // GPU adaptive VRAM cache + up to mix_k_gpu misses on GPU + CPU lane for rest
    kCpu  = 3,   // GPU VRAM hits + CPU lane for all misses (no pinning required)
};

// MLA latent KV storage format. Legacy keeps the existing bool kv_q8 path byte-for-byte;
// NVFP4/RK4V4 opt in to 4-bit rotated latent (288 B / 272 B per row vs q8 544 B).
enum class KvFmt : int { Legacy = 0, NVFP4 = 1, RK4V4 = 2 };

// Bytes per physical lat row. Legacy defers to the kv_q8 bool (fp16/q8) exactly as before.
inline size_t kv_lat_row_bytes(KvFmt fmt, bool kv_q8, int kv_lora) {
    if (fmt == KvFmt::NVFP4) return (size_t) 2 * (128 + 16);  // 288 = 2×(128 code + 16 scale)
    if (fmt == KvFmt::RK4V4) return (size_t) 2 * (128 + 8);   // 272 = 2×(128 code + 8 scale)
    return kv_q8 ? (size_t) kv_lora + (size_t) (kv_lora / 32) * 2
                 : (size_t) kv_lora * sizeof(uint16_t);
}
inline const char* kv_fmt_name(KvFmt fmt, bool kv_q8) {
    if (fmt == KvFmt::NVFP4) return "nvfp4";
    if (fmt == KvFmt::RK4V4) return "rk4v4";
    return kv_q8 ? "q8" : "f16";
}
// Disk-snapshot KV format code (matches sys::KvFormatCode in ling_restore.hpp).
inline uint32_t kv_format_code(KvFmt fmt, bool kv_q8) {
    if (fmt == KvFmt::NVFP4) return 2;
    if (fmt == KvFmt::RK4V4) return 3;
    return kv_q8 ? 1u : 0u;
}

struct Config {
    int n_layers = 0;        // trunk blocks (block_count - nextn)
    int n_layer_all = 0;     // including MTP block
    int n_nextn = 0;
    int n_embd = 0, n_head = 0, vocab = 0;
    int ctx_train = 262144;  // bailingmoe3.context_length from GGUF
    int eos_id = -1;
    std::vector<int> stop_ids;  // EOS / EOT ids read from GGUF metadata & vocab
    bool is_stop_id(int tok) const {
        for (int s : stop_ids) if (s == tok) return true;
        return false;
    }
    float eps = 1e-6f;
    bool kda[64] = {};       // head_count_kv[il] == 0
    int d_conv = 0, kda_head = 0;
    float kda_lb = 0.0f;
    int kv_lora = 0, n_rot = 0, qk_head = 0, v_head = 0, qk_nope = 0;
    float rope_base = 0.0f;
    int n_expert = 0, n_used = 0, n_group = 0, n_group_used = 0;
    int n_ff = 0, n_ff_exp = 0, n_ff_shexp = 0, n_dense_lead = 0;
    float w_scale = 0.0f;
    bool w_norm = false;
    float clamp_exp[64] = {}, clamp_shexp[64] = {};
    int d_inner() const { return n_head * kda_head; }
};

struct Options {
    int ctx = 8192;
    int prefill_chunk = 2048;        // 1: token-by-token prefill; >1: attention/tile chunk size
    int prefill_block = 0;           // <= 0: derive from GPU VRAM pool & expert count; > 0: explicit macro-block cap
    bool ep_prefill = false;         // opt-in multi-GPU EP prefill relay
    double expert_vram_gib = -1.0;   // < 0: free VRAM minus headroom per GPU
    double reserve_gb = 0.0;         // extra VRAM held free per GPU (also used for 8/12/16 GB emulation)
    double pin_ram_gib = -1.0;       // < 0: derive from host available RAM; 0: off; > 0: explicit cap in GiB
    double ram_cap_gib = -1.0;       // < 0: auto (avail - 8 GiB); >= 0: cap RAM expert tier (remainder goes to NVMe SSD)
    std::vector<int> gpus = {0};     // CUDA device ordinals (layer split when size > 1)
    bool tp = false;                 // --tp: tensor-parallel attention/shared + disjoint VRAM experts across GPUs
    std::vector<int> tp_heads;       // optional per-GPU head counts for asymmetric TP (empty = even split)
    std::vector<int> layer_split;    // optional per-GPU layer counts summing to n_layers (empty = even MoE split; ignored with --tp)
    bool auto_sort_gpus = true;      // sort GPUs non-display & larger VRAM first by default (--no-auto-sort-gpus opts out)
    OffloadMode offload = OffloadMode::kAuto;
    int mix_k_gpu = 1;               // in kMix mode, max misses fetched on GPU per layer
    int cpu_threads = -1;            // hy4::Lane threads (-1: physical cores in affinity mask - 2)
    bool kv_q8 = false;              // INT8 MLA latent cache (672 B/layer/tok vs 1152 B FP16)
    KvFmt kv_fmt = KvFmt::Legacy;    // opt-in 4-bit rotated latent (--kv nvfp4|rk4v4); Legacy = kv_q8 bool path
    bool use_graph = true;           // CUDA graph for single-token / windowed decode
    bool cache_warm = true;          // warm VRAM expert cache from prompt routing frequencies
    bool no_promo = false;           // disable per-token async VRAM promotions (for isolated placement checks)
    bool load_mtp = false;           // also load blk.<n_layers> MTP block
    bool mtp_catchup_kv = false;     // --mtp-catchup kv: skip draft catch-up attention/MoE, write KV row only
    bool repeatable = false;         // --repeatable only: same answers for 1 or N GPUs and any VRAM/CPU expert split (Q8_K lane parity, no fused cross-layer norm); a normal run can differ in the last digit between 1 and N GPUs
    bool lane_parity = false;        // CPU = GPU Q8_K per-256 rounding & exact warp-lane reduction
    int lookahead = -1;              // -1: auto (measure & keep if faster), 0: off, 1: on
    int lookup_min_gram = 2;         // --lookup-min-gram 2..16: shortest suffix match reused as a draft
    bool direct_io = false;          // buffered SSD reads by default (wins on NVMe under cgroup caps); --direct opts in
    bool recalibrate = false;        // ignore cached per-PC calibration and re-measure
    bool no_profile = false;         // disable default expert placement profile
    std::string profile_path;        // binary LNGP expert profile path
    std::string profile_out;         // optional output path to save accumulated routing profile
    std::string cal_file;            // keyed per-PC calibration file (default data/ling-calibration.txt)
    LingRopeScaling rope;            // opt-in YaRN RoPE scaling (default off)
    std::string restore_dir;         // opt-in unified KV-store root (segments + ckpt + index.db; empty = OFF)
    size_t restore_dir_max_mb = 2048; // total KV-store disk cap in MiB (segment/ckpt files; must fit one snapshot)
    std::string seam_dir;
    std::string mmproj_path;
};

struct TierStats {
    unsigned long long picks = 0;
    unsigned long long vram_hits = 0;
    unsigned long long copied = 0;
    unsigned long long zero_copy = 0;
    unsigned long long cpu_lane = 0;
    unsigned long long admitted = 0;
    unsigned long long ram_fetch = 0;
    unsigned long long ssd_fetch = 0;
    unsigned long long graph_captures = 0;
    unsigned long long launches_per_tok = 0;
};

class Model {
public:
    Model(const std::string& path, const Options& opt);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const Config& cfg() const { return c_; }
    const std::string& info() const { return info_; }
    const std::string& start_plan_line() const { return start_plan_line_; }
    const std::string& cal_key_str() const { return cal_key_; }
    const std::string& cal_file_path() const { return cal_file_; }
    const std::string& gguf_path() const { return gguf_path_; }
    const Options& opts() const { return o_; }
    int output_dev() const { return o_.tp ? gpus_[0].dev : gpus_.back().dev; }
    cudaStream_t output_stream() const { return o_.tp ? gpus_[0].s : gpus_.back().s; }
    bool has_mtp() const { return mtp_loaded_; }
    bool kv_q8() const { return o_.kv_q8; }
    KvFmt kv_fmt() const { return o_.kv_fmt; }
    const float* last_h_nextn() const { return gpus_.back().hn; }
    double last_warm_s() const { return last_warm_s_; }
    int cpu_threads_used() const { return lane_ ? lane_->threads() + 1 : 0; }
    double pcie_share() const { return pcie_share_; }
    const std::string& cal_file() const { return cal_file_; }
    const std::string& cal_key() const { return cal_key_; }
    int cpu_threads() const { return o_.cpu_threads; }
    bool direct_io_active() const {   // every shard's reader (a shard can fall back to buffered reads on its own)
        return !ssd_readers_.empty() && std::all_of(ssd_readers_.begin(), ssd_readers_.end(),
                                                    [](const auto& r) { return r->direct_active(); });
    }
    bool lookahead_active() const { return lookahead_on_; }
    double kv_gb() const { return total_kv_gb_; }
    double vram_gb() const { return total_vram_gb_; }
    double ram_gb() const { return total_ram_gb_; }
    double ssd_gb() const { return total_ssd_gb_; }
    size_t experts_all() const { return total_experts_; }
    size_t experts_vram() const { return total_vram_experts_; }
    size_t experts_ram() const { return total_ram_experts_; }
    size_t experts_ssd() const { return total_ssd_experts_; }
    int active_offload_mode() const { return (int) active_offload_; }

    // Wait for background library/kernel warmup to complete (idempotent, called automatically before compute).
    void wait_warmup();

    struct Image {
        int64_t start = 0;
        int width = 0;
        int height = 0;
        std::vector<float> rows;
    };
    const VisionGeo* vision() const { return (vision_ && vision_->loaded()) ? &vision_->geo() : nullptr; }
    const char* vision_room() const;
    size_t vision_room_bytes() const { return (vision_ && vision_->loaded()) ? vision_->max_room_bytes() : 0; }
    bool encode_image(const uint8_t* rgb, int width, int height, std::vector<float>& out_rows, std::string& err,
                      uint64_t hash = 0);
    bool vlend(size_t& lent_mib, std::string& err);
    bool vreclaim(std::string& err);
    bool is_vlent() const { return vlent_; }
    void set_images(std::vector<Image> imgs);
    int rope_delta() const { return rope_delta_; }
    void set_rope_delta(int d) { rope_delta_ = d; }
    int max_ctx() const { return o_.ctx; }
    int prefill_block() const { return prefill_block_; }
    size_t kda_snapshot_bytes() const;
    int prefill_chunk_size() const { return gpus_.empty() ? o_.prefill_chunk : gpus_[0].pf_cap; }

    using KdaSnapshot = sys::RestoreSnapshotData;
    const sys::RestoreExpect& restore_expect() const { return restore_expect_; }
    void save_kda_snapshot(KdaSnapshot& snap, const std::vector<int>& tokens,
                           const std::vector<std::pair<int64_t, uint64_t>>& pics, bool include_mla = true) const;
    void restore_kda_snapshot(const KdaSnapshot& snap, bool kda_only = false);
    bool save_restore_disk(const KdaSnapshot& snap, const std::string& dir, std::string& err,
                           const kv_index::RamHolderLedger* holders = nullptr) const;
    bool load_restore_disk(const std::string& dir, std::vector<KdaSnapshot>& out,
                           std::vector<std::string>* skipped_logs = nullptr) const;
    // Lazy disk catalog: metadata/tokens/block refs only (no KDA/MLA payload).
    // materialize_restore() reads one selected checkpoint when admit() needs it.
    bool load_restore_catalog(const std::string& dir, std::vector<KdaSnapshot>& out,
                              std::vector<std::string>* skipped_logs = nullptr) const;
    bool materialize_restore(const KdaSnapshot& catalog_entry, KdaSnapshot& out, std::string& err,
                             const kv_index::RamHolderLedger* holders = nullptr) const;
    // Refresh disk-index usage for every checkpoint whose token prefix this request covers.
    void touch_restore_usage(const std::vector<int>& tokens) const;
    bool save_profile_now(const std::string& path, std::string& err) const;

    // MAYA_LING_SEQS / --parallel: several conversations, each with its own KDA + MLA state.
    int n_seq() const { return n_seq_; }
    int seq_ctx() const { return seq_ctx_; }
    void seq_bind(int s);

    // MAYA_LING_PAGING (phases A/B).  paging_share_prefix makes `dst` reference `src`'s sealed
    // physical segments for the first n_tok MLA positions; later writes to those positions
    // transparently copy-on-write the whole segment.  Both sessions must be valid.
    bool paging_enabled() const { return paging_on_; }
    int paging_segment_tokens() const { return paging_seg_tok_; }
    int paging_segment_capacity() const { return paging_nseg_; }   // per (gpu, MLA layer)
    void paging_share_prefix(int dst_seq, int src_seq, int n_tok);

    // Serve-side automatic prefix sharing (MAYA_LING_PAGING).  A snapshot OWNS one refcount per
    // referenced physical MLA segment (payload stays in the pool) plus the KDA state captured
    // exactly at tokens.size().  One snapshot may be imported by several sessions.
    struct PagingPrefixSnap {
        int n_tok = 0;
        std::vector<int> tokens;                                   // exact prefix this snapshot represents
        std::vector<std::pair<int64_t, uint64_t>> pics;            // picture sigs (start, hash); also filled in multi-serve
        int rope_delta = 0;
        uint32_t kv_q8 = 0;              // disk KV format code
        // [gpu][layer][logical_seg] -> physical seg id; KDA layers keep an empty inner vector.
        std::vector<std::vector<std::vector<int>>> seg;
        // KDA ONLY: states/convs filled; mla_lat/mla_kpe intentionally empty.
        KdaSnapshot kda;
        std::vector<std::string> seg_hashes;                        // reserved for disk persistence
        size_t refs_held = 0;                                       // sanity: add_ref calls made by this snapshot
    };
    // Export tokens[0..n) of session `s` into `out`; `s` MUST be the currently bound session.
    // Every referenced segment (including a short tail) is sealed and ref-counted by `out`.
    bool paging_export_prefix(int s, const std::vector<int>& tokens,
                              const std::vector<std::pair<int64_t, uint64_t>>& pics,
                              PagingPrefixSnap& out, std::string& err);
    // Release refs owned by `out` (idempotent); call on snapshot-cache eviction.
    void paging_release_prefix(PagingPrefixSnap& out);
    // Import `snap` into session `d` (MUST be bound): rewire its page tables to the shared
    // segments and restore KDA/rope/token-history.  `reused_out` receives the prefix length.
    bool paging_import_prefix(int d, const PagingPrefixSnap& snap, int* reused_out = nullptr);
    // Read a snapshot's sealed COLD segments back into a contiguous KdaSnapshot.  Used only
    // by the cold-flush path; live decode never calls this.
    bool paging_materialize_snapshot(const PagingPrefixSnap& snap, KdaSnapshot& out,
                                     std::string& err);
    // Drop all segment refs held by session `d` and re-arm its private ACTIVE segments.
    // Must be called on slot recycling -- reset() alone never releases them (leak otherwise).
    bool paging_release_session(int d);
    // Promote a KdaSnapshot carrying contiguous mla_lat/mla_kpe bytes (e.g. load_restore_disk
    // output) into fresh sealed pool segments; the result is importable via paging_import_prefix.
    bool paging_promote_prefix(const KdaSnapshot& snap, PagingPrefixSnap& out, std::string& err);

    // ---- KV rotation (MAYA_LING_KV_ROTATE) ---------------------------------------------------
    // Static, session-level HOT residency: admit() puts a session's MLA KV into the per-GPU VRAM
    // HOT bank for its whole lifetime; release() writes it back unconditionally and frees the
    // slots.  No LRU / no eviction: a session leaving COLD stays COLD until it is re-admitted.
    // Every entry point is an inert no-op unless paging=1 && kv_host>0 && MAYA_LING_KV_ROTATE=1.
    bool paging_rotate_enabled() const { return paging_rotate_on_; }
    bool paging_rotate_admit(int s);      // true = session s is HOT on all MLA layers; false = stays COLD
    bool paging_rotate_try_promote(int s);// promote an already-decoding COLD session into a freed HOT slot
    void paging_rotate_release(int s);    // unconditional HOT->COLD writeback + slot free (finish hook)
    void paging_rotate_stats(std::string& out) const;

    void reset();

    const float* step(int token, int pos);
    // Pipelined decode: step_issue launches a token's kernels on every GPU without the end-of-step
    // synchronization; step_finish does the route/fault check once after several issues.  Two calls in
    // alternation let the layer-split streams of two conversations overlap (conversation A on the last
    // card while B is on the first).  Only the multi-conversation serve loop uses these.
    const float* step_issue(int token, int pos);
    void step_finish();

    const float* prefill(const int* tokens, int n, int pos0, std::vector<float>* all_logits_host = nullptr,
                         const std::function<bool(int, int)>& on_progress = nullptr,
                         const std::atomic<bool>* stop_flag = nullptr);

    const float* mtp_step(const float* h_nextn_dev, int next_token, int pos);
    void mtp_prepare(const float* h_nextn_dev, int next_token, int pos);
    void mtp_kv_row(const float* h_nextn_dev, int next_token, int pos);

    static constexpr int kMaxWin = 4;
    const float* step_window(const int* tokens, int W, int pos0);
    void commit_window(int n_accept, int W, int pos0, const int* tokens);

    // Propose up to max_k draft tokens using blk.42 MTP with per-token floor + cumulative confidence cut.
    // Optionally outputs full draft distributions (for exact Leviathan rejection sampling when temp > 0).
    void mtp_draft(int base_tok, int base_pos, int max_k, float floor, std::vector<int>& drafts,
                   std::vector<float>& confs, float floor0 = 0.0f, float cum_min = 0.0f,
                   std::vector<std::vector<float>>* draft_logits_out = nullptr,
                   float temperature = 0.0f, int top_k = 0, float top_p = 1.0f,
                   std::mt19937_64* rng = nullptr,
                   std::vector<std::vector<std::pair<int, double>>>* draft_dists_out = nullptr);

    int argmax_logits(const float* logits_dev);
    void argmax_rows(const float* logits_dev, int W, int* out_ids);

    double vram_res_frac() const { return vram_res_frac_; }
    TierStats stats() const;
    std::string detokenize_one(int id) const;
    std::string detokenize(const std::vector<int>& ids) const;

private:
    static constexpr int kPfBatch = 32;
    static constexpr int kPfPmapRing = 8;

    struct Mat {
        const uint8_t* p = nullptr;
        int type = 0;
        int k = 0, n = 0;
        size_t ld = 0;
    };

    // Vision-row cache: encoded image rows keyed by the picture hash (FNV-1a over dims + pixels).
    // Rows are immutable for a given hash, so repeated turns skip the tower.  LRU by bytes; env
    // MAYA_LING_VISION_CACHE_MB (default 256, 0 disables).
    std::unordered_map<uint64_t, std::vector<float>> vision_row_cache_;
    std::deque<uint64_t> vision_row_cache_lru_;
    size_t vision_row_cache_bytes_ = 0;
    size_t vision_row_cache_cap_b_ = 256ull << 20;

    // --- KV segment paging (MAYA_LING_PAGING) ------------------------------------------------
    // Segment states are host-side metadata; the payload lives in a per-GPU, per-MLA-layer flat
    // pool whose rows are addressed by the device page table (logical row -> physical pool row).
    enum : unsigned char {
        kPagingSegFree   = 0,
        kPagingSegActive = 1,   // private, writable (only the last, not-yet-full segment)
        kPagingSegSealed = 2    // full, read-only, may be referenced by several sessions
    };
    struct PagingSegPool {
        std::vector<unsigned char> state;  // [n_seg]
        std::vector<int> refs;             // [n_seg] number of session page tables pointing at a segment
        int next_free = 0;
        // ---- KV rotation (MVP: static session-level HOT slots, no LRU) ----
        // All of these stay zero/empty when rotation is off; no dirty[]/touch[]/evict by design.
        std::vector<unsigned char> bank;   // [n_seg] 0=COLD(host, canonical), 1=HOT(vram mirror)
        std::vector<int> hot_slot;         // [n_seg] slot index inside the HOT bank; -1 when COLD
        std::vector<int> hot_free;         // stack of free HOT slot indices
        int n_hot = 0;                     // HOT capacity of this (gpu, layer) pool
        void init(int n) {
            state.assign((size_t) n, kPagingSegFree);
            refs.assign((size_t) n, 0);
            next_free = 0;
            bank.assign((size_t) n, 0);
            hot_slot.assign((size_t) n, -1);
            hot_free.clear();
            n_hot = 0;
        }
        void init_hot(int n) {
            n_hot = std::max(0, n);
            hot_free.resize((size_t) n_hot);
            for (int i = 0; i < n_hot; ++i) hot_free[(size_t) i] = i;
        }
        int hot_alloc() {
            if (hot_free.empty()) return -1;
            const int slot = hot_free.back();
            hot_free.pop_back();
            return slot;
        }
        void hot_release(int slot) {
            if (slot >= 0 && slot < n_hot) hot_free.push_back(slot);
        }
        int alloc() {
            const int n = (int) state.size();
            for (int pass = 0; pass < 2; ++pass) {
                const int b = pass == 0 ? next_free : 0;
                const int e = pass == 0 ? n : next_free;
                for (int i = b; i < e; ++i) {
                    if (state[(size_t) i] == kPagingSegFree) {
                        state[(size_t) i] = kPagingSegActive;
                        refs[(size_t) i] = 1;
                        next_free = i + 1;
                        return i;
                    }
                }
            }
            return -1;
        }
        void add_ref(int s) {
            if (s >= 0 && s < (int) refs.size()) ++refs[(size_t) s];
        }
        void release(int s) {
            if (s < 0 || s >= (int) state.size()) return;
            if (--refs[(size_t) s] <= 0) {
                refs[(size_t) s] = 0;
                state[(size_t) s] = kPagingSegFree;
            }
        }
    };
    struct PagingSession {
        // [gpu][layer][logical_seg] -> physical segment id in that (gpu, layer)'s pool.
        // INVARIANT I1: this id map is NEVER changed by rotation (only page-table rows move).
        std::vector<std::vector<std::vector<int>>> seg;
        // ---- KV rotation ----
        std::vector<std::vector<int*>> table_cold;        // [gpu][layer] canonical device page table (seg_id*st+off)
        std::vector<std::vector<int*>> table_hot;         // [gpu][layer] HOT mirror table (hot_slot*st+off)
        std::vector<std::vector<unsigned char>> resident; // [gpu][layer] 0=COLD, 1=HOT
    };
    // -----------------------------------------------------------------------------------------

    struct Layer {
        int dev_idx = 0;
        bool kda = false;
        int kvr_slot = -1;      // this layer's place in its GPU's kept K/V tiles (prompt only; -1 = none)
        int kvr_filled = 0;     // kept tiles written so far in this prompt
        const float* attn_norm = nullptr;
        const float* ffn_norm = nullptr;
        // KDA
        Mat wq, wk, wv, wo, wf, wbeta, wg;
        const float *conv_q = nullptr, *conv_k = nullptr, *conv_v = nullptr;
        const float *dt_bias = nullptr, *ssm_a = nullptr, *ssm_a_neg = nullptr, *ssm_norm = nullptr;
        float* conv_state = nullptr;
        float* state = nullptr;
        float* conv_bak = nullptr;
        float* state_tmp = nullptr;
        float* w_kda_buf = nullptr;
        // MLA
        Mat wqm, wkva, wkb, wvb, wgate, wom;
        const float* kv_a_norm = nullptr;
        void* lat = nullptr;
        uint16_t* k_pe = nullptr;
        // KV paging: logical row -> physical row in this layer's segment pool (live pointer, per session).
        int* page_table = nullptr;
        int layer_idx = -1;        // global layer index (for the host-side paging metadata)
        size_t lat_row_bytes = 0;  // bytes per physical row of the paged lat pool
        // Dense or Shared FFN
        Mat fg, fu, fd;
        // MoE
        const void* router_w = nullptr;
        int router_type = 0;
        const float* rb_dev = nullptr;
        int etg = 0, etu = 0, etd = 0;
        // gate and up experts of different types: the kernels' two passes (Args / SetArgs::tu), never the CPU lane
        bool mixed_gu() const { return etu != etg; }
        int tu_arg() const { return mixed_gu() ? etu : 0; }
        size_t eg_ld = 0, eu_ld = 0, ed_ld = 0;
        size_t tr[3] = {0, 0, 0};
        size_t blob = 0;
        // GGUF file offsets for SSD-backed / file-order reads
        uint64_t gate_file_off = 0, up_file_off = 0, down_file_off = 0;
        int gate_file = 0, up_file = 0, down_file = 0;   // the shard of each (split GGUF)
        size_t eg_stride = 0, eu_stride = 0, ed_stride = 0;
        bool ssd_backed = false;
        // Expert memory tiers
        uint8_t* host_blobs = nullptr;
        size_t host_bytes = 0;
        bool host_pinned = false;
        bool host_registered = false;
        bool host_nohuge = false;
        int n_res = 0;
        size_t vram_pool_off = 0;
        hy4::k::FetchLayer fl;
        hy4::CpuExperts cex;
        std::vector<int> h_slot;
        std::vector<int> h_owner;
        std::vector<float> h_score;
        std::vector<uint32_t> pf_counts;
        std::vector<uint32_t> profile_counts;  // cumulative routing counts across session
        bool cpu_cache_ready = false;
        int promo_pending_e = -1;
        int promo_pending_v = -1;
        int promo_pending_sl = -1;
        cudaEvent_t ev_promo = nullptr;
        // Lookahead prefetch transition table: next_top[prev_e] -> predicted expert in next layer
        std::vector<int16_t> la_next;
        int last_top_e = -1;
    };

    // One conversation's mutable state.  Weights, expert tier machinery and the decode scratch are shared;
    // these KDA / MLA buffers belong to a conversation.  seq_bind() swaps them into Layer so every kernel keeps
    // reading `l.state`, `l.lat`, ... unchanged (the glm_multi.cu SeqCtx trick).
    struct SeqState {
        std::vector<float*> conv_state;   // [n_layers]
        std::vector<float*> state;        // [n_layers]
        std::vector<float*> state_tmp;    // [n_layers]
        std::vector<void*> lat;           // [n_layers]
        std::vector<uint16_t*> k_pe;      // [n_layers]
        std::vector<std::vector<int*>> page_table;  // [gpu][layer] KV-paging device tables of this conversation
        std::vector<int> mtp_tokens;
        int mtp_done = 0;
        float* hring = nullptr;                  // per-conversation MTP hidden ring (VRAM), swapped in seq_bind
        std::vector<float> pf_h_host;            // per-conversation prompt-final hidden (full-prompt MTP catch-up)
        int pf_pos0 = 0;
        int rope_delta = 0;
        std::vector<Image> images;
    };

    struct Gpu {
        int dev = 0;
        int numa_node = -1;
        int l0 = 0, l1 = 0;
        int tp_h0 = 0, tp_h = 0, tp_di0 = 0, tp_di = 0;
        int tp_ff0 = 0, tp_ff = 0, tp_sh0 = 0, tp_sh = 0;
        std::vector<Layer> tp_layers;
        cudaStream_t s = nullptr;
        cudaStream_t s_copy = nullptr;
        cudaStream_t s_d2h = nullptr;
        cublasHandle_t blas = nullptr;
        cudaEvent_t ev_xfer = nullptr;
        cudaEvent_t ev_route = nullptr;
        cudaEvent_t ev_d2h = nullptr;
        cudaEvent_t ev_norm = nullptr;
        cudaEvent_t ev_sh = nullptr;
        cudaEvent_t ev_copy[2] = {nullptr, nullptr};
        cudaEvent_t ev_comp[2] = {nullptr, nullptr};
        uint8_t* vram_pool = nullptr;
        size_t vram_pool_bytes = 0;
        std::vector<void*> dev_allocs;
        std::vector<void*> host_allocs;
        float* tp_dev_part = nullptr;
        float* tp_dev_sum = nullptr;
        uint32_t* tp_dev_flags = nullptr;
        // decode scratch
        float *x = nullptr, *cur = nullptr, *out = nullptr, *hn = nullptr;
        int8_t *xq = nullptr, *xq2 = nullptr;
        float *xd = nullptr, *xd2 = nullptr;
        float *q = nullptr, *k = nullptr, *v = nullptr, *qc = nullptr, *kc = nullptr, *vc = nullptr;
        float *f = nullptr, *g2 = nullptr, *g1 = nullptr, *beta = nullptr, *raw_o = nullptr;
        float *qm = nullptr, *kvall = nullptr, *q_abs = nullptr, *ctxo = nullptr, *o128 = nullptr, *gate = nullptr;
        int8_t *q8n = nullptr, *q8c = nullptr;
        float *d8n = nullptr, *d8c = nullptr;
        float* mla_part = nullptr;
        float *gu = nullptr, *eh = nullptr, *shact = nullptr, *part = nullptr, *shout = nullptr, *moe = nullptr;
        float *rlog = nullptr, *d_w = nullptr, *d_cpu_out = nullptr, *logits = nullptr;
        int *d_ids = nullptr, *d_step = nullptr, *d_iota = nullptr;
        // KV-paging PoC (MAYA_LING_CELLTEST=pad): cells=[-1,0,1,...] with n_sel+1. Only used when the env is set.
        int *d_poc_cells = nullptr, *d_poc_nsel = nullptr;
        int* d_page_table = nullptr;   // paging PoC (MAYA_LING_CELLTEST=perm): logical row -> physical row
        // MAYA_LING_PAGING: per-layer device page tables of the currently bound conversation.
        // Indexed by the global layer index; nullptr on KDA / non-hosted layers.
        int* page_table_per_layer[64] = {};
        int* d_route_err = nullptr;
        int* h_route_err = nullptr;
        unsigned long long* h_stats = nullptr;
        int* d_mrope_pos = nullptr;
        int mrope_cap = 0;
        unsigned long long* d_plan = nullptr;
        int8_t *ehq = nullptr, *shq = nullptr;
        float *ehd = nullptr, *shd = nullptr;
        float* d_top = nullptr;
        float* d_arg_val = nullptr;
        int* d_arg_idx = nullptr;
        int* d_arg_out = nullptr;
        int* h_arg_out = nullptr;
        k::RoutePack* d_route_pack = nullptr;
        k::RoutePack* h_route_pack = nullptr;
        k::RoutePackWin* d_route_win = nullptr;
        k::RoutePackWin* h_route_win = nullptr;
        int* h_neg1 = nullptr;
        int* d_pos_win = nullptr;
        int* h_pos_win = nullptr;
        int* d_tok_win = nullptr;
        int* h_tok_win = nullptr;
        int8_t* x2q = nullptr;
        float* x2d = nullptr;
        unsigned long long* grp_ptr = nullptr;
        int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
        int* d_arg_rows = nullptr;
        int* h_arg_rows = nullptr;
        float* d_top_pair = nullptr;
        float* h_top_pair = nullptr;
        hy4::k::FetchScratch fxs;
        int* h_step = nullptr;
        int* h_ids = nullptr;
        float* h_w = nullptr;
        int* h_who = nullptr;
        float* h_cur = nullptr;
        float* h_cpu_out = nullptr;
        float* h_top = nullptr;
        float* h_xfer = nullptr;
        // prefill scratch
        int pf_cap = 0;
        int* pf_tok_ids = nullptr;
        float *pf_x = nullptr, *pf_pipe_x = nullptr, *pf_cur = nullptr, *pf_out = nullptr, *pf_moe = nullptr;
        uint16_t *pf_x16 = nullptr, *pf_w16 = nullptr;
        float *pf_tmp = nullptr;
        size_t pf_tmp_bytes = 0;

        uint8_t* kvr_buf = nullptr;   // a long prompt's kept expanded MLA K/V tiles (ling_kv_reuse.hpp)
        size_t kvr_bytes = 0;
        int kvr_tiles = 0;            // tiles kept for this prompt (<= kvr_stride)
        int kvr_stride = 0;           // tiles a layer the buffer actually holds (resident pool: fixed)
        int kvr_fmt = 0;              // kv_reuse::kF16 or kFp8 (LING_EXPANDED_KV=fp8)
        bool kvr_resident = false;    // buffer is a persistent pool, not freed at prompt end
        int *pf_ids = nullptr, *pf_bounds = nullptr, *pf_tok = nullptr, *pf_row_of = nullptr;
        int *pf_pmap[2] = {nullptr, nullptr};
        float *pf_w = nullptr;
        uint8_t* pf_stage[2] = {nullptr, nullptr};
        int* h_pf_ids = nullptr;
        float* h_pf_w = nullptr;
        int h_pf_cap = 0;
        int* h_pf_pmap[kPfPmapRing] = {};
        cudaEvent_t ev_pmap[kPfPmapRing] = {};
        uint64_t pf_pmap_seq = 0;
        int* d_max_rows = nullptr;
        int* h_max_rows = nullptr;
        uint8_t* h_pf_stage[2] = {nullptr, nullptr};
        // CUDA graphs
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        bool graph_ready = false;
        cudaGraph_t wgraph[kMaxWin] = {};
        cudaGraphExec_t wgraph_exec[kMaxWin] = {};
        bool wgraph_ready[kMaxWin] = {};
    };

    struct MtpWeights {
        const float* enorm = nullptr;
        const float* hnorm = nullptr;
        const float* out_norm = nullptr;
        Mat eh_proj;
        Layer layer;
        float* emb_buf = nullptr;
        int8_t* eh_q = nullptr;
        float* eh_d = nullptr;
        float* hring = nullptr;
        float* h_tmp = nullptr;
        static constexpr int kRing = 256;
    };

    struct VlendSaved {
        Layer* l = nullptr;
        std::vector<int> owners;
        int sl_first = 0;
    };

    Config c_;
    Options o_;
    std::string gguf_path_;
    OffloadMode active_offload_ = OffloadMode::kGpu;
    std::string info_;
    std::string start_plan_line_;
    std::string cal_key_;
    std::string cal_file_;
    sys::CpuTopology cpu_topo_;
    sys::RestoreExpect restore_expect_;
    std::unique_ptr<hy4::Lane> lane_;
    std::vector<std::unique_ptr<sys::DirectGgufReader>> ssd_readers_;   // one a shard
    std::vector<Gpu> gpus_;
    std::vector<std::vector<bool>> p2p_mat_;
    std::vector<Layer> layers_;
    std::vector<SeqState> seq_;       // per-conversation state (empty when n_seq_ == 1)
    int cur_seq_ = 0;
    // Set by restore_kda_snapshot: the next prefill must use the one-token-at-a-time path.
    // The batched (chunked) prefill path mis-handles a restored cache at a large pos0 (the
    // KV is already in place but the batched attention reads it wrongly -> NaN routing).
    // Cleared by the next prefill() call; one restored request pays the slower path only.
    bool step_prefill_once_ = false;
    int n_seq_ = 1;
    int seq_ctx_ = 0;                 // KV rows per conversation (<= o_.ctx)
    // KV segment paging metadata (host-only; device state is the page tables + segment pools).
    bool paging_on_ = false;
    int paging_seg_tok_ = 16384;
    int paging_nseg_ = 0;
    int paging_nlogseg_ = 0;
    int paging_write_pos_ = 0;        // logical position the next KV store writes at
    std::mutex paging_mu_;            // TP decode threads share the host-side segment metadata
    std::vector<std::vector<PagingSegPool>> paging_pools_;  // [gpu][layer]
    std::vector<PagingSession> paging_sessions_;            // [session]
    // ---- KV rotation (MAYA_LING_KV_ROTATE) ----
    bool paging_rotate_on_ = false;                  // paging=1 && kv_host>0 && env MAYA_LING_KV_ROTATE=1
    double paging_rotate_budget_gib_ = 5.0;          // env MAYA_LING_KV_ROTATE_GIB, per-GPU HOT budget
    int paging_hot_segs_ = 0;                        // HOT slots per (gpu, MLA layer)
    std::vector<std::vector<void*>> kv_hot_lat_;      // [gpu][global_layer] VRAM HOT bank lat base
    std::vector<std::vector<uint16_t*>> kv_hot_kpe_;  // ... k_pe base
    std::vector<std::vector<void*>> kv_cold_lat_;     // [gpu][global_layer] canonical COLD pool lat base (UVA host)
    std::vector<std::vector<uint16_t*>> kv_cold_kpe_;
    uint64_t paging_rotate_bytes_ = 0;                // observability: total H2D+D2H bytes moved
    uint64_t paging_rotate_in_segs_ = 0;
    uint64_t paging_rotate_out_segs_ = 0;

    std::vector<int> tp_own_;        // [n_layers * n_expert] when o_.tp: owning GPU index, or -1 for CPU lane
    std::unique_ptr<hy4::Crew> tp_crew_;
    std::unique_ptr<hy4::Summer> tp_summer_;
    float* tp_part_host_ = nullptr;  // pinned [ngpu * tp_buf_rows_ * E]
    float* tp_sum_host_ = nullptr;   // pinned [tp_buf_rows_ * E]
    int tp_buf_rows_ = 0;
    bool tp_direct_ = false;
    float* tp_mapped_part_ = nullptr;
    float* tp_mapped_sum_ = nullptr;
    uint32_t* tp_mapped_flags_ = nullptr;
    uint32_t tp_seq_ = 0;
    Layer& layer_at(int gi, int il) { return o_.tp ? gpus_[(size_t) gi].tp_layers[(size_t) il] : layers_[(size_t) il]; }
    const Layer& layer_at(int gi, int il) const { return o_.tp ? gpus_[(size_t) gi].tp_layers[(size_t) il] : layers_[(size_t) il]; }
    Mat emb_, out_w_;
    const float* out_norm_ = nullptr;
    size_t max_blob_ = 0;
    int prefill_block_ = 0;
    bool mtp_loaded_ = false;
    MtpWeights mtp_;
    bool any_host_unpinned_ = false;
    // KV-to-host (MAYA_LING_KV_HOST_GIB): budget bookkeeping across all MLA layers.
    size_t kv_host_left_bytes_ = 0;
    bool kv_host_logged_ = false;
    std::vector<std::string> vocab_tokens_;
    unsigned long long cpu_lane_picks_ = 0;
    unsigned long long cpu_admitted_ = 0;
    mutable unsigned long long ram_fetch_picks_ = 0;
    mutable unsigned long long ssd_fetch_picks_ = 0;
    unsigned long long graph_captures_ = 0;
    unsigned long long launches_per_tok_ = 0;
    int tok_promo_budget_ = 0;
    int promo_rr_ = 0;
    double last_warm_s_ = 0.0;
    double vram_res_frac_ = 1.0;
    double pcie_share_ = 0.0;
    double total_vram_gb_ = 0.0;
    double total_ram_gb_ = 0.0;
    double total_ssd_gb_ = 0.0;
    double total_kv_gb_ = 0.0;
    size_t total_experts_ = 0;
    size_t total_vram_experts_ = 0;
    size_t total_ram_experts_ = 0;
    size_t total_ssd_experts_ = 0;
    bool lookahead_on_ = false;
    double base_cpu_ms_per_exp_ = 0.0;
    double cpu_ema_ms_per_exp_ = 0.0;
    int busy_pc_shift_ = 0;
    int mtp_done_ = 0;
    std::vector<int> mtp_tokens_;
    std::vector<float> mtp_pf_h_host_;  // prompt final hidden states for full-prompt MTP catch-up
    int mtp_pf_pos0_ = 0;
    std::unique_ptr<VisionTower> vision_;
    std::vector<Image> images_;
    int rope_delta_ = 0;
    LingRopeScaling rope_;           // prepared from Options::rope after GGUF config is known
    bool vlent_ = false;
    std::vector<VlendSaved> vlend_saved_;
    std::thread warmup_thread_;
    std::atomic<bool> warmup_done_{true};
    std::string last_kernel_;

    void* dev_alloc(Gpu& g, size_t bytes);
    void kv_reuse_begin(int pos0, int n);   // a prompt's kept K/V tiles: sized from free VRAM (or none)
    void kv_reuse_preallocate();            // strict resident pool: allocate once at model load, or throw
    void kv_reuse_reset();                  // drop this prompt's metadata, keep a resident pool
    void kv_reuse_release();                // reset + free a non-resident prompt buffer
    void kv_reuse_free();                   // force-free every buffer, including a resident pool
    void* host_alloc(Gpu& g, size_t bytes);
    void* host_alloc_mapped(Gpu& g, size_t bytes);  // pinned host, returns UVA device pointer
    void set_dev(int dev);
    void check_token_id(int tok, const char* where) const;
    void check_route_and_fault(const char* stage);
    bool read_expert_blob(const Layer& l, int e, uint8_t* dst) const;
    void run_cpu_entries(Layer& l, const std::vector<hy4::CpuEntry>& entries, const float* x, int T, float* out);
    void peer_setup_verified();
    void start_warmup_async();
    void calibrate_split_and_threads();
    void load_layer_weights(Layer& l, int il, Gpu& g, const GgufSet& gf,
                            const std::map<std::string, const maya::TensorInfo*>& want);
    // KV paging internals (ling_model.cu); opt-in, never touched when MAYA_LING_PAGING=0.
    void paging_init_state(int ngpu, int n_layers);
    void paging_sync_table(int gi, int il, int si, int* pt);
    void paging_prepare_write(const Layer& l, int il, int logical, int count);
    // KV rotation internals.  rotate_in/out assume paging_mu_ is already held by the caller;
    // table rebuild + stream sync are done before the pointer/page-table switch (invariant I4).
    void paging_sync_table_hot(int gi, int il, int s, int* pt);
    int  paging_hot_alloc(PagingSegPool& pool);
    void paging_hot_free(PagingSegPool& pool, int slot);
    bool paging_rotate_in(int gi, int il, int s);
    void paging_rotate_out(int gi, int il, int s);
    bool paging_rotate_place(int s);      // shared all-or-nothing placement behind admit/try_promote
    void paging_rotate_set_active(int s, int gi, int il, bool hot);
    void paging_rotate_free_seg(int gi, int il, int sid);
    void transfer_x(int g_from, int g_to, int T, bool prefill_buf);
    void transfer_buf(int g_from, int g_to, const float* p_src, float* p_dst, size_t floats);
    void transfer_bytes(int g_from, int g_to, const void* p_src, void* p_dst, size_t bytes);

    void decode_segment(int gi, bool capture_safe);
    void kda_decode_win(Gpu& gp, Layer& l, int il, int W, bool add_to_x);
    void mla_decode_win(Gpu& gp, Layer& l, int il, int W, bool add_to_x);
    void ffn_dense_decode_win(Gpu& gp, Layer& l, int il, int W, const float* next_norm, bool tp_partial = false);
    void ffn_moe_decode_win(Gpu& gp, Layer& l, int il, int W, const float* next_norm, bool tp_partial = false);
    void decode_segment_win(int gi, int W, bool capture_safe);
    void kda_decode(Gpu& gp, Layer& l, int il, bool seam, bool add_to_x = true);
    void mla_decode(Gpu& gp, Layer& l, int il, bool seam, bool add_to_x = true);
    void ffn_dense_decode(Gpu& gp, Layer& l, int il, bool seam, const float* next_norm = nullptr, bool tp_partial = false);
    void ffn_moe_decode(Gpu& gp, Layer& l, int il, bool seam, const float* next_norm = nullptr, bool tp_partial = false);
    void mtp_prefill_prompt(const int* tokens, int n, int pos0);

    void gemm_mat(Gpu& gp, const Mat& m, const uint16_t* a16, int T, float* out_f32);
    struct MacroBufs {
        float *x = nullptr, *cur = nullptr, *moe = nullptr, *w = nullptr;
        float *pipe_x = nullptr;
        int *ids = nullptr, *tok = nullptr, *row_of = nullptr;
    };
    void kda_prefill(Gpu& gp, Layer& l, int T, float* x_io, bool add_to_x = true);
    void mla_prefill(Gpu& gp, Layer& l, int T, int pos0, float* x_io, const int* mrope_pos = nullptr, int mrope_stride = 0, bool add_to_x = true);
    void ffn_dense_prefill(Gpu& gp, Layer& l, int il, int T, float* x_io, bool add_to_x = true);
    void ffn_moe_prefill_macro(int gi, Layer& l, int il, int B, bool is_last_block, bool layer_borrowed,
                               const std::vector<MacroBufs>& mbufs, bool tp_partial = false);
    void warm_vram_cache();

    void dump_seam_f32(Gpu& gp, const std::string& name, const float* dev, size_t n);
    void dump_seam_i32(Gpu& gp, const std::string& name, const int* dev, size_t n);
};

}  // namespace ling
