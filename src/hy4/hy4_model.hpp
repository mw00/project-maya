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

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "hy4_mrope.hpp"
#include "hy4_snap.hpp"
#include "hy4_vision.hpp"

namespace hy4 {

struct ChatJob;
struct ChatJoin;
enum class ChatRun;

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
    int chats = 1;                // chats at once (hy4_chats.hpp; 1: one, nothing of it is allocated or used)
    int64_t chat_ctx = 65536;     // ... the context of each after the first (its caches are VRAM experts have otherwise)
    int chat_ring = 2048;         // ... and how far back its rings let it go without reading it again (ring_slack's)
    bool chats_tests = false;     // ... --chats-test or --chats-fault: HY4_CHATS_BREAK and HY4_CHATS_HASH are read
    std::vector<int> layer_split; // the first layer of each GPU after the first (empty: fill each GPU in turn)
    int kv = -1;                  // the latent cache's rows: 0 F16, 1 8-bit (the latent int8 in blocks of 32 with F16
                                  // scales, the rotated part F16; the indexer's rows F16: about 58% of the VRAM), -1
                                  // auto - F16 where the context fits in VRAM with it, 8-bit rows where it fits
                                  // only with them (any layout: one GPU, the layer split, tensor parallel)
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
    std::vector<double> free_want;   // each GPU's free bytes as a drafting trial read them just before this load: the
                                     // load waits until the driver has given the trial's back (hy4_free_wait.hpp)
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
    int64_t streamed_dma = 0;                // ... of them DMA'd from the model file's registered pages (HY4_STREAM_DMA)
};

class Model {
public:
    Model();
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    bool load(const Options& o, std::string& err);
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
    // Options::chats at once (hy4_chats.hpp): the chat every call here works on from now on - nothing in flight -
    // and the answers of several chats whose prompts were read that way
    bool chat_bind(int chat, std::string& err);
    int64_t chat_ctx(int chat) const;        // (a chat's context)
    int64_t chat_back(int chat) const;       // (how far before its end a chat can go on: its rings, or any place with restore points)
    int chat_bound() const;                  // (the chat whose caches forward() works on; -1: none whole)
    int chats_room() const;                  // (the chats this load has caches for)
    std::string chats_note() const;          // (the line for a start that holds fewer chats than asked for; "": all)
    std::string chats_why_not() const;       // (why chats cannot share the GPUs here; "": they can)
    bool chats_weave() const;                // (HY4_ROWS on this layout: a prompt read between the answers' windows - ChatJoin)
    bool chats_weave_two() const;            // (... over two GPUs' stages: kFaultPos and kFaultSnap show there alone)
    bool chats_reads(int n) const;           // (... and a read of n tokens can go there)
    /// Before a second chat joins the first: the host buffers of their windows are there, or are made now.  false: not to
    /// be had (nothing else changed, one chat alone goes on as before)
    bool chats_ready(std::string& err);
    // (pause: set by any thread - every chat parks behind its next accept, then the run is over)
    // (join: HY4_ROWS, the requests that come meanwhile read between the answers' windows - hy4_chats.hpp)
    bool chats_go(std::vector<ChatJob>& jobs, ChatRun how, uint64_t seed, std::string& err,
                  const std::atomic<bool>* pause = nullptr, const ChatJoin* join = nullptr);
    /// --rows-check (tests only, hy4_rows_check.inc): win[i] request i's window (its token, then drafts) at position pos[i]
    /// of chat i, whose prompt was read before - one Rows of all against each alone, every buffer of every
    /// layer.  0 the same, 1 not (lines on stdout), -1 err
    int rows_check(const std::vector<std::vector<int>>& win, const std::vector<int64_t>& pos, std::string& err);
    friend struct ChatsProbe;   // (the test driver's looks inside, hy4_chats_probe.hpp)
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
    /// Inside an answer (HY4_HOT_INSIDE), between two forwards: the same swaps, at most `most` of them, the routes of the
    /// rows before position `end` counted first.  can_swap(): HY4_HOT is on here and may swap (HY4_HOT_SWAPS not 0)
    bool can_swap() const;
    long long swaps() const;   // (experts moved since the start)
    bool swap_inside(int64_t end, int most, std::string& err);
    /// A round of swaps failed half way (here or in idle()): why, else empty.  No forward runs any more, only a new
    /// start helps - the server's engine ends then, so that the next request starts a fresh one
    const std::string& broken() const;
    /// Between requests: HY4_HOT moves the experts in VRAM to what the scores call for (the answers' routing) - the
    /// only place it moves them but for swap_inside; nothing where it is off.  Then HY4_STREAM_DMA_FOLLOW
    /// registers the pages of the ones that left VRAM, until `waits` says that a request has arrived (asked often)
    void idle(const std::function<bool()>& waits = {});
    /// Wait (max_s at most) for the load's background work on the CPU lane's experts - their reads into memory and
    /// HY4_STREAM_DMA's registration - to end; true: ended.  For timings that start on a settled engine
    bool settle(double max_s);
    /// Page-lock a host buffer the logits go to (the copies then run at the link's speed, not through the driver's
    /// staging); unpin it before it is freed.  false: left as it was
    static bool pin(void* p, size_t bytes);
    static void unpin(void* p);
    /// Whether a forward may start at pos (the sliding-window rings still hold the window before it)
    bool resumable(int64_t pos) const;
    /// (Options::snap_every) The latest restore point at or before upto whose sequence is ids' start, put back
    /// in the rings and the sequence cut there: its position (a forward may start there); 0: none (err: a CUDA error)
    /// (pics: the prompt's pictures, as snap_pictures has the sequence's - a point behind another picture is not taken)
    int64_t restore(const int* ids, int64_t upto, const std::vector<SnapPic>& pics, std::string& err);
    /// (... its position alone, nothing put back)
    int64_t restorable(const int* ids, int64_t upto, const std::vector<SnapPic>& pics) const;
    /// (... the pictures of the sequence the next forwards read, in the points they take)
    void snap_pictures(std::vector<SnapPic> pics);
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
    /// The engine and the model a slot is for: the version, the geometry, the rows' format, the MTP block, the pack's
    /// files and sizes (a slot of another is refused)
    std::string slot_identity() const;
    /// A slot's bytes for n positions keeping `keep` ring rows
    uint64_t slot_bytes(int64_t n, int64_t keep) const;
    /// The restore points a conversation of n tokens kept aside takes with it (snap_keep; copies in ordinary memory, after
    /// its slot_save), their bytes, and the copies put back after its slot_load
    std::vector<SnapCopy> snap_copies(int64_t n) const;
    uint64_t snap_copies_bytes(int64_t n) const;
    void snap_put_back(const std::vector<SnapCopy>& v);
    /// KV spill's file, where this start writes rows to a drive (empty: it does not)
    std::string kv_spill_file() const;
    /// The ring's rows (a slot keeps at most this many)
    int64_t ring_rows() const;
    /// The positions processed so far (the next forward's pos0 when continuing)
    int64_t end() const;

    int vocab() const;
    /// Row r of the last forward's logits: its largest value's index (of equals the lowest - the host's argmax), found
    /// by the GPUs that computed the row's parts (tensor parallel with the head over the members); -1: not known, the
    /// caller's own walk over the row
    int row_top(int r) const;
    int64_t max_ctx() const;
    /// the most tokens a forward reads at once (the prompt path's chunk): a prompt in calls of this many reports its
    /// progress between them
    int chunk() const;
    /// a prompt of n tokens' chunks as forward() reads them (HY4_EVEN_CHUNKS) -> cT; true where a caller that feeds
    /// chunks itself feeds these, for forward()'s tokens: a prompt longer than a chunk on the layer split of two GPUs
    /// (not with both HY4_EVEN_CHUNKS and HY4_PP off)
    bool chunks(int n, std::vector<int>& cT) const;
    // the positions [a, b) of a prompt the caller reads in several forwards (HY4_LANE_FULL: its first and last chunk);
    // 0, 0: each forward is a prompt of its own
    void reading(int64_t a, int64_t b);
    /// (HY4_PP) whether a forward of n prompt tokens now would take HY4_PP's pipelined path (its gates, side-effect
    /// free; false with HY4_PP off) - the server reads such a prompt in one forward instead of a chunk a call
    bool pipelines(int n) const;
    /// (HY4_PP) a pipelined forward's caller: `read(n)` is called on the forward's own thread with the prompt's first n
    /// tokens read, as its chunks end (not for the last one: the forward returns); `*stop` true: no further chunk is
    /// begun, the ones begun are finished, and forward returns true with end() before its last token and no logits.
    /// Both stay until the next call (nullptr, {}: none); a forward that is not pipelined does not look at them
    void watch(const std::atomic<bool>* stop, std::function<void(int)> read);
    /// the GPUs a layer is split over (tensor parallel: 2 or more; 1: the layer split or one GPU)
    int tensor_parallel() const;
    int eos() const;
    const Stats& stats() const;
    std::vector<std::string> info_lines() const;
    /// Each GPU's free bytes as the load first read them (none: it did not get there)
    const std::vector<double>& free_seen() const;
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
    /// Kept until set_images({}): once the prompt is read, with the MTP block at the request's end (its drafts' first
    /// step may read rows of the prompt).  HY4_AHEAD and HY4_ROWS_AHEAD are off until then.
    /// The rows are shared: the server may keep them for a later request (hy4_main.cpp's PicKeep) - nobody writes them
    struct Image {
        int64_t start = 0;
        std::shared_ptr<const std::vector<float>> rows;
    };
    const VisionGeo* vision() const;
    /// Where a picture's room comes from: "chunk" - lent by the head GPU's prompt buffers (idle while a picture is
    /// read; no VRAM kept for pictures), "free" - kept free between pictures (HY4_VISION_LEND=0);
    /// nullptr: no tower.  Its bytes for the largest picture this start reads; the pictures read so far each way.
    const char* vision_room() const;
    size_t vision_room_bytes() const;
    void vision_reads(long long& lent, long long& own) const;
    /// Pictures' rows: one after the other, or on both GPUs of a layer split (HY4_VISION_BOTH)
    struct Pixels {
        const uint8_t* rgb = nullptr;
        int width = 0, height = 0;
    };
    /// (stop: looked at before each picture - once set, true with the pictures not begun left without rows)
    bool encode_images(const std::vector<Pixels>& px, std::vector<std::vector<float>>& rows, std::string& err,
                       const std::atomic<bool>* stop = nullptr);
    void set_images(std::vector<Image> images);
    /// All pictures of the context's tokens (those the caches hold too), in order of their start: the rotary positions
    /// follow from them (hy4_mrope.hpp).  Set before a request's first forward, {} for a text; kept until the next call.
    bool set_pictures(std::vector<PicSpan> pics, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};

}  // namespace hy4
