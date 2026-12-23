// src/hy4/hy4_model.hpp - maya-hy4: Tencent's Hy4-flash (a GGUF set, tools/hy4/pack_gguf.py) on the GPUs.
//
// The trunk's 42 layers split over the GPUs by their memory, each holding its layers' dense matrices, routed experts
// (in VRAM, an expert's gate | up | down a blob) and caches: the indexed layers' latent cache (F16, a row a position:
// the normed kv_cmpr, then the rotated k_pe), their indexer's pooled keys (F32, a row a group of kpool positions) and
// a ring of each position's pooling value | gate; the sliding-window layers' latent rows in a ring.  The Engram table
// stays in the model's file (read in place, the page cache keeping what it can), its rows gathered on the host.
//
// One forward runs a chunk of tokens through every layer: up to k::kMaxWin of them on the token path (GEMVs over int8
// inputs, ds4_iq's token / window experts - a decode step is a chunk of one), more on the prompt path (cuBLAS GEMMs
// over F16 weight bands, ds4_iq's expert sets); each token sees what the GGUF's reference graph (hy_v4_flash) gives it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "hy4_vision.hpp"
#include "hy4_kv_store.hpp"

namespace hy4 {

namespace kv_codec { struct Hy4Expect; }   // hy4_kv_codec.hpp, included by hy4_model.cu only

// (B3b) Pure admit primitives.  Host-side and CUDA-free so the candidate rules can be
// unit-tested without a model; hy4_main.cpp's admit_prefix() is the only runtime caller.
// In particular SQLite's `kv_ckpt.parent` is NOT an input here: it is a disk ledger for
// eviction / GC / touch only and never answers "how much of this request is a hit".
namespace admit {

struct PicRef {
    int64_t start = 0;   // position of the picture's first image token
    uint64_t hash = 0;   // FNV-1a of its size and pixels
};

// The longest strict token prefix of `cand` in `ids`, clamped back to the start of the
// first picture present on only one side (the old serve()/Slots::take scan).  A prompt's
// last token is always read again, so the ceiling is n_ids - 1: equal-length sequences
// are deliberately NOT a prefix.
inline size_t prefix_with_pics(const int32_t* ids, size_t n_ids,
                               const int32_t* cand, size_t n_cand,
                               const std::vector<PicRef>& want,
                               const std::vector<PicRef>& have) {
    if (n_ids == 0 || n_cand == 0) return 0;
    const size_t lim = std::min(n_cand, n_ids - 1);
    size_t c = 0;
    while (c < lim && ids[c] == cand[c]) ++c;
    for (const PicRef& q : have)
        if (q.start >= 0 && (size_t) q.start < c &&
            std::none_of(want.begin(), want.end(), [&](const PicRef& x) {
                return x.start == q.start && x.hash == q.hash; }))
            c = (size_t) q.start;
    for (const PicRef& x : want)
        if (x.start >= 0 && (size_t) x.start < c &&
            std::none_of(have.begin(), have.end(), [&](const PicRef& q) {
                return q.start == x.start && q.hash == x.hash; }))
            c = (size_t) x.start;
    return c;
}

struct CatalogCandidate {
    std::string rid;
    std::vector<int32_t> tokens;
    std::vector<PicRef> pics;
};
struct CatalogChoice {
    int index = -1;   // -1: no admissible checkpoint
    size_t len = 0;
};

// Ranked form used by admit: longest admissible checkpoint first, ties keep
// the first candidate.  A failed materialize can then fall through to the next
// candidate instead of leaving a bad/short-lived checkpoint shadowing a good
// shorter prefix and forcing a full prefill.
inline std::vector<size_t> pick_catalog_ranked(const int32_t* ids, size_t n_ids,
                                               const std::vector<PicRef>& want,
                                               const std::vector<CatalogCandidate>& cands) {
    std::vector<std::pair<size_t, size_t>> ok;
    ok.reserve(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        const CatalogCandidate& c = cands[i];
        if (c.tokens.empty() || c.tokens.size() >= n_ids) continue;
        const size_t m = prefix_with_pics(ids, n_ids, c.tokens.data(), c.tokens.size(), want, c.pics);
        if (m != c.tokens.size()) continue;   // ring_holds: resume only at the ckpt's end
        ok.emplace_back(m, i);
    }
    std::stable_sort(ok.begin(), ok.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    std::vector<size_t> out;
    out.reserve(ok.size());
    for (const auto& x : ok) out.push_back(x.second);
    return out;
}


// Pick the longest disk checkpoint that is a strict, picture-clamped token prefix and
// ends exactly at the shared point.  `match == tokens.size()` is the ring_holds rule:
// kv_store_save writes only at a 16K boundary, with a ring window that makes that end
// resumable, so no earlier position inside a checkpoint can be resumed without a copy.
// Ties keep the first (deterministic); SQLite parent is never consulted.
inline CatalogChoice pick_catalog(const int32_t* ids, size_t n_ids,
                                  const std::vector<PicRef>& want,
                                  const std::vector<CatalogCandidate>& cands) {
    const auto ranked = pick_catalog_ranked(ids, n_ids, want, cands);
    if (ranked.empty()) return CatalogChoice{};
    const size_t i = ranked.front();
    return CatalogChoice{(int) i, cands[i].tokens.size()};
}

}  // namespace admit

struct Options {
    std::string pack;
    std::vector<int> gpus;        // empty: every visible GPU
    int64_t max_ctx = 32768;
    int ring_slack = 16384;       // positions a sliding-window ring keeps beyond its window (how far a rewind may go
                                  // without starting over)
    double reserve_gb = 0.75;     // VRAM each GPU keeps free beyond the plan
    bool reserve_given = false;   // (--reserve-gb given: #1026 keeps what the run allocates after the plan beside it)
    bool pin_experts = false;     // --pin-experts: the routed experts' mapped pages locked in RAM (the CPU lane's
                                  // reads then never fault the page out to the disk; RAM held for the run)
    bool pin_engram = false;      // --pin-engram: the Engram table's mapped pages locked in RAM (same trade)
    int prefill_chunk = 0;        // a prompt's tokens a forward takes at once (more than k::kMaxWin: the GEMMs); 0: auto -
                                  // 4096, 2048 or 1024, the largest the VRAM holds beside the model and the pictures
    double vram_experts = 1.0;    // the share of each layer's routed experts kept in VRAM at most (the plan takes less
                                  // when they do not fit; the rest run on the CPU lane)
    int cpu_threads = -1;         // the CPU lane's workers besides the caller (-1: one a physical core but the first)
    int tp = -1;                  // tensor parallel over tp GPUs of one kind (0 / 1: the layer split; -1: auto -
                                  // the largest group of one kind when it holds everything; hy4_tp.hpp)
    // (opt-in peer mode) -1: off (the original layer-split / tp choice, byte-identical); >=0: the index into gpus of the
    // peer card, which holds NO transformer layers but a pool of routed-expert blobs; all layers run on the main card,
    // and each token's MoE runs as three parallel parts (main-card experts + peer-card experts + CPU lane) summed in a
    // fixed order.  Mutually exclusive with layer-split / tp / SplitPipe; fetch and HY4_HOT are turned off.  See
    // project-maya-our/research/PEER_PORT_IMPL_PLAN.md.
    int peer = -1;
    double peer_share = 0.5;          // the share of routed experts held by the peer card (the rest on the main card / CPU)

    int main_gpu = -1;            // the head's and the drafts' GPU, an index into gpus (-1: the fastest, measured)
    std::string profile;          // an expert profile (uint32 [layers][experts] routings): the most routed in VRAM
    std::string profile_out;      // where save_profile writes it (the read one's counts with this run's)
    bool mtp = false;             // load the MTP block (the GGUF's nextn layer, its BF16 rounded to Q8_0) for drafts
    bool dfly2 = false;           // load the DFly2 drafter (the pack's model.dfly_layers.* tensors) for drafts: a few
                                  // dense layers over the trunk's own caches, several tokens a pass (not with mtp)
    int snap_every = 0;           // restore points (hy4_snap.hpp): every snap_every positions (a multiple of the
                                  // indexer's pool, at least the window) the sliding-window rings' rows before it kept
                                  // in pinned host memory, so a prompt that leaves the sequence where the rings no
                                  // longer reach reads from the last point before the split instead of from 0 (0: none)
    std::vector<int> layer_split; // the first layer of each GPU after the first (empty: fill each GPU in turn)
    int kv = -1;                  // the latent cache's rows, the hy4::kv_quant::KvFmt code: 0 F16, 1 Q8 (the latent
                                   // int8 in blocks of 32 with F16 scales, the rotated part F16; the indexer's rows F16:
                                   // about 58% of the VRAM), 2 NVFP4, 3 RQ4 (D2a: format/row-width framework only - the
                                   // kernels cannot read them yet, so an explicit 2/3 is refused by Model::load),
                                   // -1 auto - F16 where the context fits in VRAM with it, then Q8 where it fits only
                                   // with them (the 4-bit candidates follow Q8 but D2a's auto skips them; any layout:
                                   // one GPU, the layer split, tensor parallel)
    int kv_streaming = -1;        // KV streaming: 0 off, 1 on, -1 auto (the default) - on where the context does not
                                  // fit in the VRAM without it (after 8-bit rows and no picture's room: a start that
                                  // failed before), or, with HY4_KV_MORE=1 (opt-in), where it gives every layer more
                                  // routed experts in VRAM (the cache fits, the experts do not - nothing read from the
                                  // host until a conversation passes the ring), and the RAM holds the rows;
                                  // kv_resident then the ring tried first
    int64_t kv_resident = 0;      // KV streaming: the indexed layers' cache rows kept in VRAM - a ring of the newest
                                  // positions (a chunk's at least); every position's row in pinned host memory, the
                                  // picked rows outside the ring read from there (the same bits: the same answers).
                                  // 0: off - every row in VRAM.  Off as well where the context is no larger
                                  // than the ring.
    int kv_spill = -1;            // KV spill (with KV streaming): 0 off, 1 on, -1 auto (the default) - where the RAM does not
                                  // hold every position's row beside its headroom: the newest positions' rows in RAM,
                                  // the others in a file on a drive (kv_spill_dir; the pack's directory by default),
                                  // read for the positions a token picks only - the same bits, the same answers.  Auto
                                  // only where nothing else starts this context, and not on a drive that reads slower
                                  // than HY4_KV_SPILL_MIN_MBS (default 10 MB/s in 4 KB reads one at a time, measured once at the start)
    std::string kv_spill_dir;
    bool vision = true;           // the vision tower (the pack's mmproj file) on the main GPU: a picture's room is lent by
                                  // the prompt buffers while it is read (made longer by what they lack of it, if anything)
    bool vision_auto = true;      // (not asked for by name: a pack without one runs text only, no error)
    bool room_report = false;     // --room-report: say how much less free VRAM each GPU could have had with this start's
                                  // choices unchanged (Model::room_report; the plan only - the start is the same)
    std::string gpu_fetch;        // --gpu-fetch off|auto|gpu|lane|K (empty: HY4_FETCH, else off) - see Impl::Fetch
    bool trial = false;           // a drafting trial's load (--drafting auto / on, hy4_main.cpp): the plan, the weights
                                  // and the caches as a start with this drafter has them - no warm-up, no measuring,
                                  // no 4-bit copies, no GPU fetch, nothing written (memory files, profile, room report)
    int parallel = 1;             // --parallel N: N conversations at once (1: the single-conversation serve loop, byte
                                  // identical to before).  max_ctx is per conversation; the VRAM plan reserves N caches.
    std::string control_vector;   // --control-vector FILE / --cvec FILE: Hy4 refusal-direction .bin (empty: none)
    float cvec_scale = 1.0f;      // --cvec-scale F (projection strength; >0)
    int cvec_default = 1;         // --cvec-default 0|1: request default when `cvec` is omitted (loaded vector only)
    std::string lora_file;        // --lora FILE: Hy4-flash LoRA GGUF adapter (empty: none, default off)
    float lora_scale = 1.0f;      // --lora-scale F (uses adapter_scale; alpha=0 is llama.cpp's sentinel)
    int lora_default = 0;         // --lora-default 0|1: request default when `lora` is omitted (loaded adapter only)
    bool verbose = false;
};

/// --drafting auto / on: the drafting a PC measured once is remembered by draft_file() in the line draft_key() names -
/// this PC (CPU, RAM, the lane's threads and kernels), its GPUs and driver, the model's pack and the start's options
/// that shape the plan (context, chunk, experts, VRAM kept free, layout, cache, pictures, HY4_HOT).  The file:
/// HY4_DRAFT_FILE, else beside HY4_Q4X_FILE (the server's data folder), else beside --profile; empty: none (then not
/// measured: the pack's drafter is taken, the MTP block first)
std::string draft_key(const Options& o);
std::string draft_file(const Options& o);
/// the GPUs a start with these options runs on (--gpus, else every visible one)
int gpus_of(const Options& o);

struct Stats {
    double load_s = 0;
    double vram_gb = 0;           // all the model's VRAM
    double engram_ms = 0;         // the host's Engram gathers
    int64_t tokens = 0;
    int experts_vram = 0, experts_all = 0;   // the routed experts in VRAM, all of them (the trunk's)
    int64_t experts = 0, cpu_experts = 0;    // routed experts run, and how many on the CPU lane
    double cpu_ms = 0;                       // the CPU lane's time
    int64_t streamed = 0;                    // experts a prompt's chunks copied to the GPUs (not in VRAM)
    double stream_ms = 0;                    // ... their copies into the pinned bounce
};

class Model {
public:
    Model();
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    bool load(const Options& o, std::string& err);
    /// Control vector (refusal-direction .bin): loaded state, cache tag, and per-slot/per-request switch.
    bool cvec_loaded() const;
    int cvec_default() const;
    std::string cvec_tag(bool on) const;
    void set_slot_cvec(int slot, bool on);
    void set_cvec_on(bool on) { set_slot_cvec(0, on); }
    bool slot_cvec(int slot) const;
    std::string slot_cvec_tag(int slot) const;
    /// Bind target slot first (seq_bind), then clear its memory-only cache state on a tag change
    /// and set the switch; returns whether the tag/switch changed.  Call before any cache query.
    bool cvec_begin_request(int slot, bool on);
    /// Independent LoRA GGUF adapter switch (orthogonal to cvec project-out; both may be on together,
    /// with the combined cache tag covering cvec + lora).
    bool lora_loaded() const;
    int lora_default() const;
    std::string lora_tag(bool on) const;
    void set_slot_lora(int slot, bool on);
    void set_lora_on(bool on) { set_slot_lora(0, on); }
    bool slot_lora(int slot) const;
    std::string slot_lora_tag(int slot) const;
    /// Combined ctrl tag (cvec + lora) used by every cache identity; "" when both are off.
    std::string ctrl_tag(bool cvec_on, bool lora_on) const;
    /// Bind target slot first (seq_bind), then update the combined switch/tag and clear memory-only state.
    bool ctrl_begin_request(int slot, bool cvec_on, bool lora_on);
    /// ids at positions pos0 .. pos0 + n - 1 (the caches hold the positions before pos0: resumable(pos0)); logits_out
    /// (if given) gets the logits of the last `want` positions, [want][vocab] F32
    bool forward(const int* ids, int n, int64_t pos0, int want, float* logits_out, std::string& err);
    /// The MTP block's drafts (Options::mtp): up to n tokens after `tok` at position pos (the caches hold the positions
    /// before it), each MTP step's top token and its probability, stopping after one below `floor`.  A forward keeps
    /// the block's caches in step with the trunk's (every forward runs it over its tokens), so the drafts after an
    /// accepted prefix need nothing else.  has_mtp(): the block is loaded.
    /// (base >= 0: the drafts after the first `base` only while every draft so far has a probability of at least `sure`)
    bool draft(int tok, int64_t pos, int n, float floor, std::vector<int>& drafts, std::vector<float>& conf,
               std::string& err, int base = -1, float sure = 0.0f);
    bool has_mtp() const;
    /// The DFly2 drafter is loaded (Options::dfly2): draft() is then its pass - up to n tokens after `tok` from one
    /// pass over the trunk's caches (nothing to keep in step: a forward leaves it what it needs).  has_draft(): either
    /// drafter; draft_default(): the drafts a round the loaded one is made for (3: the MTP block; the drafter's own
    /// count), draft_max() the most a round takes.
    bool has_dfly2() const;
    bool has_draft() const { return has_mtp() || has_dfly2(); }
    /// The drafters the pack holds, loaded or not: 1 the MTP block, 2 the DFly2 drafter (bits); gpu_count(): the GPUs
    /// this start runs on
    int pack_drafters() const;
    int gpu_count() const;
    int draft_default() const;
    /// (#1026) every GPU's free VRAM against its reserve, once loaded (`loaded`) and before each request: what the start
    /// and the requests allocate after the plan is kept for the next start (the pack's vram-late.txt); > 0: this start
    /// came out short - the MiB the next one keeps beside it
    int late_check(bool loaded);
    int draft_max() const;
    /// The routings counted (with the profile read at the load) to Options::profile_out; no file named: nothing.
    /// HY4_HOT, in a start that learns (its file missing, or HY4_HOT_LEARN=1): its experts' scores to its file as well
    bool save_profile(std::string& err) const;
    /// An answer's end: HY4_HOT counts the routes of its tokens fed before position `end` (the prompt and the answer's
    /// tokens but its last - the rows drafting and a plain decode both read; a token window's rows count once kept),
    /// so the next placement is the same with drafting on or off; -1: every row fed.  Before save_profile and idle()
    void answered(int64_t end);
    /// Between requests: HY4_HOT moves the experts in VRAM to what the scores call for (the answers' routing) - the
    /// only place it moves them, so an answer runs on one placement; nothing where it is off
    void idle();
    /// Page-lock a host buffer the logits go to (the copies then run at the link's speed, not through the driver's
    /// staging); unpin it before it is freed.  false: left as it was
    static bool pin(void* p, size_t bytes);
    static void unpin(void* p);
    /// Whether a forward may start at pos (the sliding-window rings still hold the window before it)
    bool resumable(int64_t pos) const;
    /// (Options::snap_every) The latest restore point at or before upto whose sequence is ids' start, put back
    /// in the rings and the sequence cut there: its position (a forward may start there); 0: none (err: a CUDA error)
    int64_t restore(const int* ids, int64_t upto, std::string& err);
    /// Conversations kept aside (hy4_main.cpp's MAYA_HY4_SLOT_*: DeepSeek's #356, ported).  slot_save: the state of the
    /// first toks.size() positions (toks: the caller's tokens in the caches, checked against the model's) - every
    /// indexed layer's and the MTP block's rows of each position (latent row, pooled indexer keys), the rows of the
    /// last `keep` positions of every ring (the sliding-window layers' latent rows, the indexer's value | gate, the
    /// trunk's final states the MTP block reads), and the tokens - into `out`, by position (a start with another ring
    /// size loads it).  slot_load puts it back in place of the caches' conversation: a forward from any position the
    /// slot holds a window for (the last one, or back to n - keep + 512) then gives what it would have without the
    /// switch.  A load that fails after writing any row leaves the model empty (end 0).  0 / false: err says why.
    /// (KV streaming and KV spill: the rows by position as well - from pinned memory and the drive, back into both)
    uint64_t slot_save(const std::vector<int>& toks, int64_t keep, std::vector<uint8_t>& out, std::string& err);
    bool slot_load(const uint8_t* data, size_t bytes, std::vector<int>& toks, int64_t& keep, std::string& err);

    /// (B3a, opt-in: MAYA_HY4_KV_STORE=1) The SQLite KV store's payload layer.  Both
    /// methods are inert unless the env is on, and nothing calls them yet (the
    /// admit arbiter is the next stage), so a default start is byte-identical.
    /// No seq_bind / SessionState / multi-slot / DFly snapshot code is touched.
    ///
    /// The store is a cold prefix cache at 16K-token boundaries: kv_store_save
    /// serialises the conversation through slot_save's *existing* row readers
    /// (host_rows / get_rows, including KV streaming and spill), cuts the result
    /// into one (lat / pool / ivg / hring) blob per block with SegmentCodec::pack,
    /// and hands already-packed bytes to kv_store::save + upsert_index.  Ring
    /// tails (SWA latent, ivg, hring) live in the last block only.  kv_store_restore
    /// reads the catalog and materializes the blobs, unpacks them into host views,
    /// then rebuilds a slot_save-format buffer and feeds it to slot_load - so the
    /// scatter into the live caches goes through slot_load's stream_rows / put_rows
    /// (tags, hi, spill) and never writes VRAM directly.
    static bool kv_store_enabled();
    /// The content fingerprint for a save/restore: slot_identity() plus the live
    /// geometry (n_layer / kv_lora / rope / ix_dim / ix_kpool / n_swa / max_ctx /
    /// kv_fmt / kv_rb / pool_b / ring / hring_bytes).  Mismatches fail by content id.
    kv_codec::Hy4Expect kv_store_expect() const;
    /// `tokens` must be a 16K-aligned prefix of the caches' own conversation.
    /// `rid_out`, when given, receives the checkpoint id for a later restore.
    bool kv_store_save(const std::string& root, const std::vector<int32_t>& tokens,
                       const std::vector<std::pair<int64_t, uint64_t>>& pics,
                       const kv_codec::Hy4Expect& ex, std::string& err,
                       std::string* rid_out = nullptr);
    /// (incremental) Gather and pack only the new 16K block at the end of a
    /// 16K-aligned prefix.  `parent_rid` is the checkpoint of the prefix one
    /// block shorter; empty means block 0 (a normal save).  The old blocks'
    /// shards are reused by content id, so a boundary save no longer re-reads
    /// the whole conversation.  On a missing parent the caller can fall back
    /// to kv_store_save.
    bool kv_store_save_block(const std::string& root, const std::vector<int32_t>& tokens,
                             const std::vector<std::pair<int64_t, uint64_t>>& pics,
                             const kv_codec::Hy4Expect& ex, const std::string& parent_rid,
                             size_t block, std::string& err, std::string* rid_out = nullptr);
    /// Gather + pack only `block` (the last 16K block of `tokens`) into the
    /// (lat, pool, ivg, hring) blobs.  No disk access; kv_store_save_block
    /// hands the blobs to save()/save_append().
    bool kv_store_prepare_block(const std::vector<int32_t>& tokens,
                                const std::vector<std::pair<int64_t, uint64_t>>& pics,
                                const kv_codec::Hy4Expect& ex, size_t block,
                                kv_store::Blobs& blobs, std::string& err);
    /// Restore a materialized checkpoint into the live caches.  The caller
    /// (admit, next stage) supplies `rid` from a strict-prefix match; this method
    /// re-checks the catalog, verifies every shard, and fails safely (the store
    /// expires a bad blob's checkpoint chain) before writing anything.
    // `catalog` is optional: admit already loaded it, so restore can skip its
    // second full catalog read.  A null pointer keeps the standalone path.
    bool kv_store_restore(const std::string& root, const std::string& rid,
                          const kv_codec::Hy4Expect& ex, std::string& err,
                          const std::vector<kv_store::CatalogEntry>* catalog = nullptr);
    /// (B3b opt-in: MAYA_HY4_KV_SWA_TAIL=2) Re-prefill window after a disk restore.
    /// On restore the SWA tails are absent, so the caller re-prefills [lo,hi) (hi =
    /// the checkpoint's own length N, lo = N - MAYA_HY4_SWA_REPLAY).  While a
    /// forward's absolute positions fall in [lo,hi), indexed layers skip their
    /// KV / indexer writes and keep the disk-restored originals; SWA layers write
    /// normally.  [-1,-1] (default) = no gating, byte-identical to the full path.
    /// The interval is absolute and stays set for the request (never cleared
    /// mid-flight) so async SplitPipe stage1 jobs decide by their own p0.
    void set_swa_replay(int64_t lo, int64_t hi);
    /// The configured re-prefill length (MAYA_HY4_SWA_REPLAY, default 1024).
    static int64_t swa_replay_tokens();
    /// (B3b opt-in: MAYA_HY4_SWA_SNAP_N>0) In-RAM ring of N SWA snapshots.  Capture
    /// at 16K/prompt/finish boundaries gathers the current slot's 30 SWA layers'
    /// most recent TOK rows into a process-wide pinned block, keyed by the content
    /// hash of tokens[0..N).  swa_snap_hit() looks up a disk-restored checkpoint's
    /// (ids prefix hash, N) and scatters the rows back into the live slot, so the
    /// bounded re-prefill can be skipped on slot churn.  RAM only (cleared on
    /// restart); default N=0 is byte-identical.  Both methods are inert if off.
    void swa_snap_capture(const int32_t* toks, int64_t pos,
                          const std::vector<std::pair<int64_t, uint64_t>>& pics);
    bool swa_snap_hit(const int* ids, size_t n_ids, int64_t N,
                      const std::vector<std::pair<int64_t, uint64_t>>& pics);


    /// (B3b, opt-in: MAYA_HY4_KV_STORE=1) RAM weak ("latent-only") checkpoints, one queue
    /// per conversation slot.  A weak checkpoint records tokens / pictures / lineage
    /// (slot, epoch) / the ring descriptor only - it copies NO latent rows - so it may be
    /// taken at every segment boundary, prompt boundary and finish tail cheaply.  It is
    /// usable only while the live per-slot rings still hold the window before its point
    /// (the same test as resumable()), the slot's epoch has not changed (a store/snap/slot
    /// restore rewrites rows and bumps it), AND the rows it reads have not been overwritten
    /// since (a forked prefill past the point drops it - MAYA_HY4_WEAK_PRUNE; without that
    /// prune a rewound prefill that misses every weak point can leave a stale longer point
    /// that later false-hits rows another sequence wrote).  Both methods are inert with the
    /// env off, so the single- and multi-slot paths stay byte-identical by default.
    /// `finish` marks a finish tail (otherwise the caller is taking a segment/prompt
    /// boundary); pictures are stored as (start, hash) and clamped to `tokens.size()`.
    void weak_capture(const std::vector<int32_t>& tokens,
                      const std::vector<std::pair<int64_t, uint64_t>>& pics, bool finish);
    /// Longest same-lineage, still-resumable checkpoint that is a strict, picture-clamped
    /// prefix of ids[0..n_ids).  0: none.  On a hit, same-lineage longer successors are
    /// invalidated (their rows will be overwritten by the suffix's prefill - Ling P0-3).
    /// Rejects points before the last restore: that restore wrote only ONE hring row.
    size_t weak_admit(const int32_t* ids, size_t n_ids,
                      const std::vector<std::pair<int64_t, uint64_t>>& pics);

    /// The engine and the model a slot is for: the version, the geometry, the rows' format, the MTP block, the pack's
    /// files and sizes (a slot of another is refused)
    std::string slot_identity() const;
    /// A slot's bytes for n positions keeping `keep` ring rows
    uint64_t slot_bytes(int64_t n, int64_t keep) const;
    /// The ring's rows (a slot keeps at most this many)
    int64_t ring_rows() const;
    /// The positions processed so far (the next forward's pos0 when continuing)
    int64_t end() const;

    /// --parallel N (Options::parallel): the number of independent conversation slots.  1 is the original single
    /// conversation engine - every allocation and code path is byte-identical to before.
    int n_seq() const;
    /// Bind conversation slot s in [0, n_seq()), swapping its caches and session state into the live engine.  A no-op
    /// when there is one slot or s is already bound.  Call between forwards/drafts, never from inside one: the DFly2
    /// picked-keys snapshot and the trunk's latent caches follow the bound slot.
    void seq_bind(int s);
    /// (--parallel N) Settle every GPU stream in flight.  The multi loop calls it between slots so one conversation's
    /// async logits copies / position scratch cannot be overwritten by the next one's forward.  A no-op with one slot.
    void sync_all();

    int vocab() const;
    /// Row r of the last forward's logits: its largest value's index (of equals the lowest - the host's argmax), found
    /// by the GPUs that computed the row's parts (tensor parallel with the head over the members); -1: not known, the
    /// caller's own walk over the row
    int row_top(int r) const;
    int64_t max_ctx() const;
    /// the most tokens a forward reads at once (the prompt path's chunk): a prompt in calls of this many reports its
    /// progress between them
    int chunk() const;
    /// (HY4_PP) whether a forward of n prompt tokens now would take HY4_PP's pipelined path (its gates, side-effect
    /// free; false with HY4_PP unset) - the server reads such a prompt in one forward instead of a chunk a call
    bool pipelines(int n) const;
    /// (HY4_SPLITPIPE) whether this load could host a two-stage decode (step-0 probe; no execution change yet).
    /// False when HY4_SPLITPIPE is unset or the layer split / drafter shape cannot support it.
    bool splitpipe_ok() const;
    /// (HY4_SPLITPIPE S4c) two-stage decode pipeline API.  All are inert / no-op when SplitPipe is not active.
    /// sp_active() is true only when the probe passed and buffers/worker are ready.  sp_start() launches the
    /// worker once; sp_submit_stage0() queues a window's stage0 and returns a job id; sp_wait_job() waits for
    /// its stage1 (logits D2H visible); sp_post_draft() produces the next round's drafts from the settled snap;
    /// sp_round_fence() is the single CUDA-error consumption point.  Non-SplitPipe loads never call these.
    bool sp_active() const;
    bool sp_prefill_ok() const;
    bool sp_dead() const;
    bool sp_start(std::string& err);
    void sp_stop();
    long sp_submit_stage0(const int* ids, int T, int64_t pos0, int want, float* logits_out, int slot, std::string& err);
    /// (PoC, HY4_SP_PREFILL=1) prefill chunk: run stage0 alone (overlaps the previous chunk's stage1), then
    /// sp_prefill_submit() binds the post-stage0 view and queues the job.  The caller waits the previous job
    /// before submitting, so view[slot] is free.
    bool sp_prefill_stage0(const int* ids, int T, int64_t pos0, int want, std::string& err);
    long sp_prefill_submit(const int* ids, int T, int64_t pos0, int want, float* logits_out, int slot, std::string& err);
    bool sp_wait_job(long job, int slot, std::string& err);
    bool sp_post_draft(int slot, int tok, int64_t pos, int n, float floor,
                       std::vector<int>& drafts, std::vector<float>& confs, std::string& err,
                       int base = -1, float sure = 0.0f);
    bool sp_round_fence(std::string& err);

    /// the GPUs a layer is split over (tensor parallel: 2 or more; 1: the layer split or one GPU)
    int tensor_parallel() const;
    int eos() const;
    const Stats& stats() const;
    /// (HY4_HIT_BREAKDOWN, opt-in) the fetch hit classes since load, as [total, real, swapped, mem_gpu, mem_cpu]
    /// read back from the GPU counters; empty when the switch is off or no fetch is running.
    std::vector<unsigned long long> fetch_hits() const;
    /// (HY4_SPLITPIPE_PROF, opt-in) cumulative SplitPipe stage wall time in microseconds, as
    /// [prologue, stage0, stage1, wait, worker_idle, round, rounds]; empty when off or SplitPipe inactive.
    std::vector<unsigned long long> splitpipe_prof() const;
    /// (HY4_SPLITPIPE_PROF) whether stage timing is on, so the caller can skip clock reads entirely when off.
    bool sp_prof_enabled() const;
    /// (HY4_SPLITPIPE_PROF) main-thread stage timing: add `us` microseconds to stage 0..5, bump rounds if stage==5.
    void sp_prof_add(int stage, unsigned long long us) const;
    std::vector<std::string> info_lines() const;
    /// The web app's map of the GPUs: a "VRAM dev=.. total=.. free=.. weights=.. kv=.. pool=.. slots=.. layers=a-b"
    /// line a GPU (serve/gpu_map.py), measured now
    std::vector<std::string> vram_lines() const;
    /// --room-report's measurement, the server's INFO keys (empty: not asked, or the start did not fit):
    /// "room_rows=f16|q8 room_drafter=0|1 room_streamed=0|1 room_gpus=<PCI bus id>,<free>,<slack>;..." - each GPU's
    /// free VRAM as the plan read it at the start (bytes) and how much less of it the start's choices hold with: the
    /// latent cache's rows, KV streaming, the drafter's room, the pictures, the GPUs' layout, that it starts at all
    std::string room_report() const;

    /// Pictures (Options::vision): the tower's geometry (nullptr: none loaded); a picture's rows, F32 [tokens][n_embd]
    /// (VisionGeo::tokens of them); and the request's pictures - each one's image tokens, the positions start ..
    /// start + rows - 1, take its rows instead of their embedding (the MTP block's too) and have no Engram lookups.
    /// Kept until set_images({}) at the request's end (the drafts' first step may read rows of the prompt).
    struct Image {
        int64_t start = 0;
        std::vector<float> rows;
    };
    const VisionGeo* vision() const;
    /// Where a picture's room comes from: "chunk" - lent by the head GPU's prompt buffers (idle while a picture is
    /// read; no VRAM kept for pictures), "free" - kept free between pictures (HY4_VISION_LEND=0);
    /// nullptr: no tower.  Its bytes for the largest picture this start reads; the pictures read so far each way.
    const char* vision_room() const;
    size_t vision_room_bytes() const;
    void vision_reads(long long& lent, long long& own) const;
    /// Rows are F32 [tokens(width,height)][n_embd].  The picture's FNV-1a (the same hash hy4_main.cpp's Pic.hash
    /// computes) is derived inside encode_image, so callers pass no hash and need no change: a host LRU keyed by it
    /// (MAYA_HY4_VISION_CACHE_MB, default 256, 0 off) can return the rows without re-running the vision tower.
    bool encode_image(const uint8_t* rgb, int width, int height, std::vector<float>& rows, std::string& err);
    void set_images(std::vector<Image> images);

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};

}  // namespace hy4
