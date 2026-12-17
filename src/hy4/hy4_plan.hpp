// maya-hy4's plan, the part with no GPU in it: what --kv auto and the pictures' room come to where the layers are
// split over the GPUs (one GPU too).  The model's own parts - its dense matrices and its caches - have no RAM fallback:
// they fit in VRAM or the engine does not start.  A start that fits with F16 cache rows and the room of the tower's
// largest picture (or with F16 rows where pictures are off) is never changed.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace hy4 {

/// A MoE layer's routed experts in VRAM (the INFO line's vram_slots, the Monitor's "Where the experts live"): those a GPU
/// holds - whole (the layer split: the layer's own slot map) or a slice of (tensor parallel: each member's and each
/// helper's map; every expert has its blocks on some member, so all of them) - the others the CPU lane's.  `maps`:
/// each holder's slot map for the layer (an expert's slot, -1 or past the map's end: not held there; null: none).
inline int experts_held(int n_expert, const std::vector<const std::vector<int>*>& maps) {
    int n = 0;
    for (int e = 0; e < n_expert; ++e)
        for (const std::vector<int>* m : maps)
            if (m && e < (int) m->size() && (*m)[(size_t) e] >= 0) {
                ++n;
                break;
            }
    return n;
}

struct KvPick {
    bool fits = false;       // the model's own parts fit in VRAM this way (false: nothing fits - the plan's error)
    bool q8 = false;         // the latent cache in 8-bit rows
    bool vision = false;     // a picture's room kept on the main GPU
    long long patches = 0;   // ... for a picture of this many patches at most (the tower's largest, or fewer)
};

/// The VRAM a start gives up on the main GPU for a picture whose encode takes `room` bytes: none where the head
/// GPU's prompt buffers (`lend` bytes of scratch in one block, idle while a picture is read - a picture comes before
/// its prompt) hold it - the tower works in them and nothing of the plan is given up for pictures; where they are
/// smaller, only what is missing (the block is made that much longer).  kv_pick's `room` is this: with every
/// picture's room lent, its steps with a picture are its steps without one.
inline double vision_keep(double room, double lend) { return room <= lend ? 0.0 : room - lend; }

/// What is tried, in order, and the first that fits taken - `fits(q8, room)`: the model's own parts fit in VRAM with
/// the cache in 8-bit rows (or F16) and `room` bytes kept free on the main GPU for a picture (0: none).  Pictures go
/// before the rows' precision, a picture of the tower's largest size before a smaller one:
///   1. as asked: F16 rows (8-bit with --kv q8) and the room of the largest picture (`n_max` patches: `room(n_max)`);
///   2. 8-bit rows (--kv auto only: `may_q8`) and that room;
///   3. F16 rows and the room of a smaller picture - the most patches that fit, `n_min` at least (the pictures are
///      then made smaller before they are read);
///   4. 8-bit rows (`may_q8`) and the room of a smaller picture;
///   5. F16 rows and no room: text only - only where pictures were not asked for by name (`vision_auto`);
///   6. 8-bit rows and no room (`may_q8` and `vision_auto`).
/// `q8`: --kv q8 (forced: the F16 steps are then its own, the 8-bit ones fall away).  `vision` false: 5 and 6 alone.
/// Nothing fits: {false, q8, vision && !vision_auto}.
template <class Fits, class Room>
KvPick kv_pick(Fits&& fits, bool q8, bool may_q8, bool vision, bool vision_auto, long long n_max, long long n_min,
               Room&& room) {
    const bool try_q8 = !q8 && may_q8;
    if (vision) {
        if (fits(q8, room(n_max))) return {true, q8, true, n_max};
        if (try_q8 && fits(true, room(n_max))) return {true, true, true, n_max};
        for (int step = 0; step < (try_q8 ? 2 : 1) && n_min > 0 && n_min < n_max; ++step) {
            const bool r = step ? true : q8;
            if (!fits(r, room(n_min))) continue;
            long long lo = n_min, hi = n_max;          // (lo fits, hi does not)
            while (hi - lo > 64) {
                const long long mid = lo + (hi - lo) / 2;
                if (fits(r, room(mid))) lo = mid;
                else hi = mid;
            }
            return {true, r, true, lo};
        }
        if (!vision_auto) return {false, q8, true, n_max};
    }
    if (fits(q8, 0.0)) return {true, q8, false, 0};
    if (try_q8 && fits(true, 0.0)) return {true, true, false, 0};
    return {false, q8, false, 0};
}

/// What a start's plan comes to with one prompt chunk: whether it fits at all, the GPUs in tensor parallel (0: the
/// layer split), the cache's rows, a picture's room and the largest picture it holds.
struct ChunkTry {
    bool ok = false;
    int tp = 0;
    bool q8 = false;
    bool vision = false;
    bool piped = false;      // HY4_PP can read prompts with pictures too in this plan (HY4_PP_VISION=2; chunk_keep's alone)
    long long pixels = 0;
    bool own = false;        // tensor parallel: the MTP block's pass on a scratch of its own (dense_pick's alone)
    bool head = false;       // tensor parallel: the output head's rows over the members too (dense_pick's alone)
    bool lane = false;       // tensor parallel: a part of the routed experts on the CPU lane (the group holds the rest)
    long long res = 0;       // the routed experts the plan keeps in VRAM, over the layers (dense_pick's alone)
};

/// A setting measured on NVIDIA GPUs alone: unset (or empty), on in the CUDA build and off in the AMD and Intel ones;
/// `0` off, another number on, in every build
#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
inline constexpr bool kNvBuild = false;
#else
inline constexpr bool kNvBuild = true;
#endif
inline bool nv_switch(const char* name, bool by_default = true) {
    const char* v = std::getenv(name);
    return v && *v ? std::atoi(v) != 0 : kNvBuild && by_default;
}
/// The same for a setting with levels: unset (or empty), `def` in the CUDA build and 0 in the others; a number: that level,
/// 0 to `most`
inline int nv_level(const char* name, int def, int most) {
    const char* v = std::getenv(name);
    return v && *v ? std::max(0, std::min(most, std::atoi(v))) : kNvBuild ? def : 0;
}
/// HY4_DFLY_SPLIT: the DFly2 drafter's layout on the layer split of n GPUs - unset: exactly two NVIDIA GPUs (more not
/// measured: the last GPU then holds the head and the drafter's layers whatever the ones between hold)
inline bool dfly_split(int n_gpus) { return n_gpus > 1 && nv_switch("HY4_DFLY_SPLIT", n_gpus == 2); }
/// Whether a start keeps that layout: not where the last GPU is too small for it - the layers as without the drafter fit
/// (`other_fits`) and the layout does not, or it holds less than half of the routed experts in VRAM that they do (the
/// drafts' gain, 53-55 -> 68-74 tok/s on two equal GPUs, does not make up for a collapse. Half: a margin, not measured)
inline bool dfly_split_holds(bool fits, long long experts, bool other_fits, long long other_experts) {
    return !other_fits || (fits && 2 * experts >= other_experts);
}

/// HY4_VISION_BOTH: unset or `auto` the warm-up's timing decides, `on` or another number than 0 on, else (`0`, `off`) off
enum class VisionBoth { off, on, timed };
inline VisionBoth vision_both(const char* v) {
    if (v == nullptr || *v == 0 || std::strcmp(v, "auto") == 0) return VisionBoth::timed;
    return std::strcmp(v, "on") == 0 || std::atoi(v) != 0 ? VisionBoth::on : VisionBoth::off;
}
/// HY4_VISION_BOTH=auto: whether a second vision tower on the layer split's other GPU pays, by the time one picture takes
/// on each (ms).  Each picture's weights go over the GPU's link again: one on a riser (x1) can be slower than a small
/// picture's whole encode.  Half of the pictures there only gains below twice the head GPU's time: 1.5 leaves a margin
inline bool vision_both_pays(double head_ms, double other_ms) { return head_ms > 0 && other_ms > 0 && other_ms < 1.5 * head_ms; }

/// The RAM (bytes) left to the system and the other programs where the engine takes memory the system cannot have back:
/// the larger of 8 GB and a tenth of the RAM, or `gb` (HY4_RAM_HEADROOM_GB's value; null: not set)
inline double ram_headroom(double total, const char* gb) {
    return gb ? std::max(0.0, std::atof(gb)) * 1073741824.0 : std::max(8.0 * 1073741824.0, 0.1 * total);
}

/// Whether the free RAM (its file cache counts as free) holds the CPU lane's experts and something beside them; a start
/// that does not know its free RAM (0) is not called short
inline bool ram_holds_lane(double avail, double lane) { return avail <= 0 || avail > 1.1 * lane + 2e9; }
/// HY4_STREAM_DMA: whether `bytes` of the CPU lane's pages may be registered for the GPUs on a PC of `total` bytes of RAM,
/// `avail` of them available (file cache included; 0: not known, then not) - else the limit they do not keep: the
/// headroom, or half of the RAM (`asked`, HY4_STREAM_DMA=1 by hand: the headroom alone).  Registered pages are file cache
/// the system cannot drop any more, and Linux goes on counting most of them as available: `bytes` is all of them, the
/// ones registered already too
enum class DmaRoom { fits, headroom, half };
inline DmaRoom dma_room(double avail, double total, double bytes, double headroom, bool asked) {
    if (!(avail > 0) || avail - bytes < headroom) return DmaRoom::headroom;
    return !asked && bytes > 0.5 * total ? DmaRoom::half : DmaRoom::fits;
}

/// HY4_STREAM_DMA_MB for EXL3 experts where it is not set, from the RAM in all (bytes; 0, not known: none): 30%, down to 100 MB.
/// Not from the RAM that is free: the limit is part of the prompt route's key, and has to be the same at every start
inline long long dma_auto_mb(double total) { return total > 0 ? (long long) (0.3 * total / 1e8) * 100 : 0; }

/// HY4_STREAM_DMA's registered page runs [first, second): sorted, none shares a page with another
using PageRun = std::pair<uintptr_t, uintptr_t>;
/// `v` sorted, the runs that overlap or touch merged
inline std::vector<PageRun> merge_runs(std::vector<PageRun> v) {
    std::sort(v.begin(), v.end());
    std::vector<PageRun> out;
    for (const PageRun& w : v) {
        if (!out.empty() && w.first <= out.back().second) out.back().second = std::max(out.back().second, w.second);
        else out.push_back(w);
    }
    return out;
}
inline uint64_t run_bytes(const std::vector<PageRun>& v) {
    uint64_t n = 0;
    for (const PageRun& r : v) n += (uint64_t) (r.second - r.first);
    return n;
}
/// HY4_STREAM_DMA_FOLLOW: the way from the runs registered (`have`) to the ones wanted, in steps that share no page with
/// one another: a run is released whole, so one that only loses or gains an expert goes and comes back in the same step.
/// A step's `release` first, then its `add`; runs in both lists stay and are in no step
struct RunStep {
    std::vector<PageRun> release, add;
    int64_t net() const { return (int64_t) run_bytes(add) - (int64_t) run_bytes(release); }
};
inline std::vector<RunStep> run_steps(const std::vector<PageRun>& have, const std::vector<PageRun>& want) {
    std::vector<PageRun> rel, add;
    std::set_difference(have.begin(), have.end(), want.begin(), want.end(), std::back_inserter(rel));
    std::set_difference(want.begin(), want.end(), have.begin(), have.end(), std::back_inserter(add));
    std::vector<RunStep> out;
    uintptr_t end = 0;
    for (size_t i = 0, j = 0; i < rel.size() || j < add.size();) {
        const bool r = j == add.size() || (i < rel.size() && rel[i] < add[j]);
        const PageRun& p = r ? rel[i++] : add[j++];
        if (out.empty() || p.first >= end) out.emplace_back();
        (r ? out.back().release : out.back().add).push_back(p);
        end = std::max(end, p.second);
    }
    return out;
}

/// HY4_STREAM_DMA_MB: which experts outside VRAM get their pages registered, where the limit does not take all.  cost: an
/// expert's bytes with the pages its ends touch (dma_cost); here: registered already, such a one stays (no other is worth
/// its release); then the ones prompts copied through the bounce most, then the ones the answers use most, then in order.
/// -> [cands] 1: wanted; the sum of their cost never above `limit`
struct DmaCand {
    uint64_t cost = 0;
    bool here = false;
    std::pair<int, float> need{0, 0.0f};
};
/// A piece of `bytes` at any address pins whole pages: under two more than it has bytes
inline uint64_t dma_cost(uint64_t bytes) { return bytes + 2 * 4096; }
inline std::vector<uint8_t> dma_choose(const std::vector<DmaCand>& cands, uint64_t limit) {
    std::vector<size_t> by(cands.size());
    for (size_t i = 0; i < by.size(); ++i) by[i] = i;
    std::stable_sort(by.begin(), by.end(), [&](size_t a, size_t b) {
        return cands[a].here != cands[b].here ? cands[a].here : cands[a].need > cands[b].need;
    });
    std::vector<uint8_t> want(cands.size(), 0);
    uint64_t sum = 0;
    for (const size_t i : by)
        if (cands[i].cost <= limit - sum) want[i] = 1, sum += cands[i].cost;
    return want;
}

/// HY4_ROUTE_THREE: a layer's experts outside VRAM, in a prompt's last chunk on the second GPU of a layer split, over three
/// ways at once - the first GPU (idle then: its own link, its sum back to the host), the second GPU's link, the CPU lane.
/// The ends are estimated from the prompt route's measured rates times fixed factors, so a prompt splits the same every time.
/// The factors were fitted on ONE PC: two RTX 3090s (PCIe 4.0 x16 and x4), a Ryzen 9 5900XT, Hy4-flash Maya-S, chunks of
/// 600 to 2,048 rows.  `late` experts and more on the own link run beside the sets in VRAM and slow each other: 1.43
struct ThreeRates {
    double lane_us = 0;    // an expert-token on the lane
    double first_us = 0;   // a MB streamed to the first GPU
    double own_us = 0;     // ... to the layer's own
};
struct ThreeSplit {
    int first = 0, own = 0, lane = 0;                      // experts: the first GPU's, the own link's, the lane's
    double first_us = 0, own_us = 0, lane_us = 0, us = 0;  // their ends, the layer's
};
/// `by`: the chunk's (tokens, expert), ascending: the lane takes the first `lane` of them, the own link the next `own`, the
/// first GPU the rest (the ones the most tokens use).  rows: the chunk's, row_bytes: one of the experts' input, as long as
/// one of their sum.  n_res: the layer's experts in VRAM, their sets run first on its GPU.  `late`: fewer own experts than
/// this are copied only behind those sets.  cap: the most experts over the two links
inline ThreeSplit three_split(const std::vector<std::pair<int, int>>& by, double blob, int rows, double row_bytes, int n_res,
                              const ThreeRates& r, int late, int cap) {
    const double mb = blob * 1e-6, sum_mb = rows * row_bytes * 1e-6;
    const double token = 1.02 * r.lane_us, lane_e = 3.63 * r.lane_us, first_e = 1.71 * r.first_us * mb;
    const double own_few = 1.12 * r.own_us * mb, own_many = 1.43 * r.own_us * mb;
    const double first_0 = 1000 + 2.4 * sum_mb * r.first_us;   // (the rows there, the sum back)
    const double add = 0.036 * sum_mb * 1e3;                   // (the two sums added on the host, after both)
    const double own_0 = 1200, own_late = 8.66 * n_res + 4.35 * rows;
    const int n = (int) by.size();
    ThreeSplit best;
    best.us = 1e30;
    double tokens = 0;
    for (int k = 0; k <= n; ++k) {
        if (k > 0) tokens += by[(size_t) k - 1].first;
        const int q = n - k;
        if (q > cap) continue;
        const double tl = k ? own_0 + token * tokens + lane_e * k : 0;
        if (tl >= best.us) break;   // (the lane alone is later from here on)
        for (int c = 0; c <= q; ++c) {
            const int f = q - c;
            const double to = !c ? 0 : c < late ? std::max(own_0, own_late) + own_few * c : own_0 + own_many * c;
            const double tf = f ? first_0 + first_e * f : 0;
            const double t = std::max(tl, std::max(to, tf)) + (f ? add : 0);
            if (t < best.us) best = {f, c, k, tf, to, tl, t};
        }
    }
    return best;
}

/// The prompt chunk of a start that names none (--chunk auto): the largest of `cands` (largest first) whose plan
/// `plan_at(chunk)` comes to what the plan at `base` comes to in everything that goes before the prompts' speed - the
/// same layout (tensor parallel over as many GPUs, or the layer split), the same rows of the cache, pictures as large.
/// A larger chunk never costs a picture, a context or tensor parallel; above `keep(the plan at base)` tokens, where
/// that is not 0 (chunk_keep), not a routed expert its place in VRAM either (on cards that hold a part of the experts
/// the scratch pushes some to the CPU lane, and each decoded token's layers wait on more CPU experts, while a longer
/// chunk streams a prompt's missing experts fewer times - two RTX 3090s, Hy4-flash Maya-S at 128K with the DFly2
/// drafter, maya --bench: 4096 decode 91.7 tok/s, prompts 2K 446 / 8K 680; 2048 100.8, 572 / 561; 1024 106.8, 524 / 505
/// - 2048 the middle): where it would, the next smaller one is tried, and `base` stays where none does (or where the
/// plan at `base` does not fit: that start's own error).
template <class PlanAt, class Cands, class Keep>
int chunk_pick(PlanAt&& plan_at, const Cands& cands, int base, Keep&& keep) {
    const ChunkTry ref = plan_at(base);
    if (!ref.ok) return base;
    const int keep_above = keep(ref);
    for (int c : cands) {
        if (c <= base) continue;
        const ChunkTry t = plan_at(c);
        if (t.ok && t.tp == ref.tp && t.q8 == ref.q8 && t.vision == ref.vision && t.pixels >= ref.pixels &&
            (t.lane == ref.lane || ref.lane) && (keep_above <= 0 || c <= keep_above || t.res >= ref.res))
            return c;
    }
    return base;
}
/// ... the experts not weighed
template <class PlanAt, class Cands>
int chunk_pick(PlanAt&& plan_at, const Cands& cands, int base) {
    return chunk_pick(plan_at, cands, base, [](const ChunkTry&) { return 0; });
}
/// HY4_CHUNK_KEEP_EXPERTS (`env`): the chunk above which chunk_pick weighs the routed experts, 0 = none. Unset (or
/// empty): 2048 where HY4_PP's pipeline can read the prompts - the layer split (not the helper split, tp -2) of exactly two NVIDIA GPUs without a
/// vision tower, or with one whose pictures it reads too (ref.piped) - and 0 elsewhere, as before: without the
/// pipeline the smaller chunk makes long prompts slower (one RTX 3090, Hy4-flash Maya-S with the DFly2 drafter: 2048
/// answers 37.0 tok/s, an 8K prompt 416; 4096 32.5 and 550).
/// HY4_PP=0 does not change it, so that the prompts are cut at the same places with the pipeline and without.
inline int chunk_keep(const char* env, size_t gpus, const ChunkTry& ref) {
    if (env && *env) return std::atoi(env) != 0 ? 2048 : 0;
    return kNvBuild && gpus == 2 && ref.tp >= 0 && ref.tp <= 1 && (!ref.vision || ref.piped) ? 2048 : 0;
}

/// The helper split's recorded graphs of token windows (HY4_HS_GRAPH): what a graph is recorded for. `mr`: pictures before
/// the window, whose table of rotary positions is an argument of the recorded kernels (without pictures they have none).
/// Another picture is the same key: the table is rewritten in place.
struct HsGraphKey {
    int T = 0, want = 0, p_bkt = 0;
    bool mr = false;
    bool operator<(const HsGraphKey& o) const {
        if (T != o.T) return T < o.T;
        if (want != o.want) return want < o.want;
        if (p_bkt != o.p_bkt) return p_bkt < o.p_bkt;
        return mr < o.mr;
    }
};

/// The bytes of the MTP block's own rows for a prompt chunk of `chunk` tokens of `n_embd` values: its input (two
/// states a token), its residual, the hidden states it reads and its output - five F32 rows a token.
inline double mtp_rows_bytes(long long chunk, long long n_embd) { return (double) chunk * (double) n_embd * 5 * 4; }

/// The MTP block's own VRAM by its file: `layer` = its bytes as the engine's layer_bytes counts them (its tensors, 256
/// a tensor, its caches), `kept` = the part of them (256 a tensor included) in tensors already quantized in the file.
/// A BF16 matrix is rounded to Q8_0 at load, so the plan counts 0.56 of the block - as it always has for the BF16
/// block of the download (kept 0: the same bytes).  A quantized tensor (a block made Q3_K / Q8_0 by hand, #1295) loads
/// as it is: its whole size, not 0.56 of it - the plan's room for it came out ~0.75 GB short on a 1.69 GB block.
/// `saved`: what a rounding smaller than Q8_0 takes off it (HY4_MTP_Q4K: the routed experts' Q8_0 bytes less their
/// Q4_K bytes), so the VRAM it frees holds more of the trunk's experts.
inline double mtp_block_bytes(double layer, double kept, double saved = 0) {
    return std::max(kept, 0.56 * (layer - kept) + kept - saved);
}

/// Start-up INFO line for the MTP block load: distinguishes a pure BF16 block (all matrices rounded at load), a
/// partially quantized block (only the remaining BF16 tensors rounded, quantized tensors kept as-is), and a fully
/// pre-quantized block (e.g. Q3_K/Q8_0, no BF16 tensors rounded).
inline std::string mtp_load_info(int n_q8, int n_kept, bool q4k_exps, const char* exp_type, double elapsed_s) {
    char buf[256];
    if (n_kept == 0) {
        std::snprintf(buf, sizeof buf, "INFO the MTP block (drafts): its BF16 matrices rounded to Q8_0%s in %.1f s",
                      q4k_exps ? ", its routed experts to Q4_K (HY4_MTP_Q4K)" : "", elapsed_s);
    } else if (n_q8 == 0 && !q4k_exps) {
        if (exp_type && *exp_type) {
            std::snprintf(buf, sizeof buf,
                          "INFO the MTP block (drafts): loaded as quantized (routed experts %s, no BF16 tensors rounded) in %.1f s",
                          exp_type, elapsed_s);
        } else {
            std::snprintf(buf, sizeof buf,
                          "INFO the MTP block (drafts): loaded as quantized (no BF16 tensors rounded) in %.1f s",
                          elapsed_s);
        }
    } else if (n_q8 == 0 && q4k_exps) {
        std::snprintf(buf, sizeof buf,
                      "INFO the MTP block (drafts): its remaining BF16 routed experts rounded to Q4_K (HY4_MTP_Q4K) (%d quantized kept) in %.1f s",
                      n_kept, elapsed_s);
    } else {
        std::snprintf(buf, sizeof buf,
                      "INFO the MTP block (drafts): its %d remaining BF16 %s rounded to Q8_0%s (%d quantized kept) in %.1f s",
                      n_q8, n_q8 == 1 ? "tensor" : "tensors",
                      q4k_exps ? ", its routed experts to Q4_K (HY4_MTP_Q4K)" : "", n_kept, elapsed_s);
    }
    return buf;
}

/// The indexed layers' dense prompt path (S = Q K^T over every key a sub-batch of `sub` tokens may see, on the tensor
/// cores, the indexer's picks kept by a mask): what its buffers come to for a span of `dense` key positions at most.
/// The engine's plan counts them and its scratch allocates them from these same three, so a span the plan took is a
/// span the GPUs hold.
/// - the scores and the probabilities (an F32 and an F16 value each): the sub-batch's rows (a token's `H` heads, 32
///   counted at most as before) times the keys - a window layer's (`n_swa` + the sub-batch) or the span's;
inline size_t dense_att_values(size_t sub, size_t H, size_t n_swa, size_t dense) {
    return std::max(sub * H * (n_swa + sub + 8), sub * std::min<size_t>(H, 32) * dense);
}
/// - the cache's F16 rows a layer's sub-batches read in order (an 8-bit cache's dequantized there): a window's and a
///   chunk's, or the span's and a sub-batch's;
inline size_t dense_kbuf_rows(size_t n_swa, size_t chunk, size_t dense, size_t sub) {
    return std::max(n_swa + chunk, dense + sub);
}
/// - and the mask (an F32 a key a token).  All of it, in bytes, for a latent row of `kv_row` values:
inline size_t dense_bytes(size_t sub, size_t H, size_t n_swa, size_t chunk, size_t dense, size_t kv_row) {
    return dense_att_values(sub, H, n_swa, dense) * 6 + sub * dense * 4 + dense_kbuf_rows(n_swa, chunk, dense, sub) * kv_row * 2;
}

/// The span of the dense prompt path a start takes: the largest of `cands` (largest first) whose plan `plan_at(span)`
/// comes to what the plan at `base` comes to - the same layout, the same rows of the cache, pictures as large, and
/// in tensor parallel the MTP block's pass still on its own scratch and the output head still over the members (each
/// token's head otherwise on the head's GPU alone: slower decoding), and as many routed experts in VRAM (a card that
/// holds a part of the experts would give some up for the span's buffers: other experts on the CPU lane, so slower
/// decoding and other rounding in every answer - there `base` stays).  A longer span only makes prompts between
/// `base` and it faster, so it never costs any of those, and never a start: `base` stays where no candidate keeps
/// them (or where the plan at `base` does not fit: that start's own error).
template <class PlanAt, class Cands>
int dense_pick(PlanAt&& plan_at, const Cands& cands, int base) {
    const ChunkTry ref = plan_at(base);
    if (!ref.ok) return base;
    for (int d : cands) {
        if (d <= base) continue;
        const ChunkTry t = plan_at(d);
        if (t.ok && t.tp == ref.tp && t.q8 == ref.q8 && t.vision == ref.vision && t.pixels >= ref.pixels &&
            t.own == ref.own && t.head == ref.head && t.res >= ref.res)
            return d;
    }
    return base;
}

/// The DFly2 drafter (a block of dense layers that proposes several tokens in one pass over a query block; each of
/// its layers reads one trunk layer's latent cache and that layer's indexer picks - it keeps no cache of its own).
/// The keys of the query block's rows (positions pos .. pos + rows - 1): row j sees the trunk layer's picks for the
/// last accepted position (`picks`, those below pos, in their order) and then the block's own positions pos .. pos + j.
/// keys [rows][ldk], nk [rows]; returns the widest list (0: ldk is too narrow - nothing written).
inline int dfly_keys(const int* picks, int n_picks, long long pos, int rows, int* keys, int ldk, int* nk) {
    int n = 0;
    for (int i = 0; i < n_picks; ++i) n += picks[i] >= 0 && picks[i] < pos;
    if (n + rows > ldk) return 0;
    for (int j = 0; j < rows; ++j) {
        int* k = keys + (size_t) j * (size_t) ldk;
        int c = 0;
        for (int i = 0; i < n_picks; ++i)
            if (picks[i] >= 0 && picks[i] < pos) k[c++] = picks[i];
        for (int q = 0; q <= j; ++q) k[c++] = (int) (pos + q);
        nk[j] = c;
    }
    return n + rows;
}
/// The drafter's kv_b projection [heads (nope + v)][kv_lora] (a head's key rows, then its value rows) as the engine's
/// two matrices: the row of head h's value r, and the engine's key matrix of a head - [kv_lora][nope], the head's key
/// rows transposed (a query's nope part goes through it into the latent space).
inline size_t dfly_kvb_k_row(int h, int r, int nope, int v) { return (size_t) h * (size_t) (nope + v) + (size_t) r; }
inline size_t dfly_kvb_v_row(int h, int r, int nope, int v) {
    return (size_t) h * (size_t) (nope + v) + (size_t) nope + (size_t) r;
}
/// k [nope][kv_lora] (a head's key rows) -> out [kv_lora][nope]
inline void dfly_k_b(const float* k, int nope, int kv_lora, float* out) {
    for (int c = 0; c < kv_lora; ++c)
        for (int i = 0; i < nope; ++i) out[(size_t) c * nope + i] = k[(size_t) i * kv_lora + c];
}
/// The bytes the drafter takes on the head's GPU beside its matrices (`file`: its tensors' bytes in the pack): the
/// drafts' copy of the output head (`head`: its bytes, 0 when the model's own head serves), the picks kept from the
/// trunk's last window and the query block's key lists (`layers` trunk layers, `win` rows, lists of `maxk` + `win`
/// positions), its rows and its FFN's (`win` rows of `n_embd` and of `ff`).
inline double dfly_bytes(double file, double head, long long layers, long long win, long long maxk, long long n_embd,
                         long long ff) {
    return file + head + (double) layers * (double) win * (double) (2 * maxk + win + 2) * 4 +
           (double) win * (double) (8 * n_embd + 3 * ff) * 4 + (double) (8u << 20);
}

}  // namespace hy4
