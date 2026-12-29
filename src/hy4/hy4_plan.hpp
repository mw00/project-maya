// maya-hy4's plan, the part with no GPU in it: what --kv auto and the pictures' room come to where the layers are
// split over the GPUs (one GPU too).  The model's own parts - its dense matrices and its caches - have no RAM fallback:
// they fit in VRAM or the engine does not start.  A start that fits with F16 cache rows and the room of the tower's
// largest picture (or with F16 rows where pictures are off) is never changed.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "hy4_kv_quant.hpp"   // KvFmt / kv_row_bytes: the plan's cache-row format codes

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
    bool q8 = false;         // the latent cache in 8-bit rows (a legacy mirror of `fmt` for existing callers)
    bool vision = false;     // a picture's room kept on the main GPU
    long long patches = 0;   // ... for a picture of this many patches at most (the tower's largest, or fewer)
    kv_quant::KvFmt fmt = kv_quant::KvFmt::F16;   // the cache row format this pick came to
};

/// The VRAM a start gives up on the main GPU for a picture whose encode takes `room` bytes: none where the head
/// GPU's prompt buffers (`lend` bytes of scratch in one block, idle while a picture is read - a picture comes before
/// its prompt) hold it - the tower works in them and nothing of the plan is given up for pictures; where they are
/// smaller, only what is missing (the block is made that much longer).  kv_pick's `room` is this: with every
/// picture's room lent, its steps with a picture are its steps without one.
inline double vision_keep(double room, double lend) { return room <= lend ? 0.0 : room - lend; }

/// What is tried, in order, and the first that fits taken - `fits(fmt, room)`: the model's own parts fit in VRAM with
/// the cache's rows in `fmt` and `room` bytes kept free on the main GPU for a picture (0: none).  Pictures go before
/// the rows' precision, a picture of the tower's largest size before a smaller one:
///   1. as asked: F16 rows (8-bit with --kv q8) and the room of the largest picture (`n_max` patches: `room(n_max)`);
///   2. a smaller row format (--kv auto only) and that room: Q8 (NVFP4/RQ4 only if kAuto4BitEnabled is ever enabled);
///   3. F16 rows and the room of a smaller picture - the most patches that fit, `n_min` at least (the pictures are
///      then made smaller before they are read);
///   4. each smaller row format and the room of a smaller picture;
///   5. F16 rows and no room: text only - only where pictures were not asked for by name (`vision_auto`);
///   6. each smaller row format and no room.
/// `fmt0`: the asked row format (--kv q8 forces Q8: the F16 steps are then its own, the smaller ones fall away).
/// `vision` false: 5 and 6 alone.
/// Nothing fits: {false, q8, vision && !vision_auto}.
///
/// The 4-bit formats are runnable but STRICTLY OPT-IN: auto keeps the Legacy F16 -> Q8 sequence
/// (byte-for-byte as before).  4-bit is selected only by an explicit --kv nvfp4|rq4.  Note:
/// letting auto silently downgrade to a lossy format when VRAM is tight broke the "opt-in default
/// off" contract and activated unverified combinations (e.g. TC-attention + 4-bit).  Flip this only
/// with an explicit product decision plus the corresponding acceptance tests.
inline constexpr bool kAuto4BitEnabled = false;   // opt-in: 4-bit only via explicit --kv nvfp4|rq4

template <class Fits, class Room>
KvPick kv_pick(Fits&& fits, kv_quant::KvFmt fmt0, bool may_q8, bool vision, bool vision_auto, long long n_max,
               long long n_min, Room&& room) {
    using kv_quant::KvFmt;
    const bool q8 = fmt0 == KvFmt::Q8;   // the forced-8-bit case; F16/Q8 are the legacy runnable formats
    const KvFmt base = fmt0;
    KvFmt small[3] = {KvFmt::Q8, KvFmt::NVFP4, KvFmt::RQ4};
    int n_small = 0;
    if (!q8 && may_q8 && fmt0 == KvFmt::F16) small[n_small++] = KvFmt::Q8;
    if (kAuto4BitEnabled && !q8) { small[n_small++] = KvFmt::NVFP4; small[n_small++] = KvFmt::RQ4; }
    const int n_step = n_small + 1;   // step 0: as asked; 1..n_small: smaller rows in that order
    auto fmt_at = [&](int s) { return s == 0 ? base : small[s - 1]; };
    auto pick = [&](bool fit, KvFmt f, bool vis, long long patches) {
        return KvPick{fit, f == KvFmt::Q8, vis, patches, f};
    };
    if (vision) {
        for (int s = 0; s < n_step; ++s)
            if (fits(fmt_at(s), room(n_max))) return pick(true, fmt_at(s), true, n_max);
        for (int s = 0; s < n_step && n_min > 0 && n_min < n_max; ++s) {
            const KvFmt f = fmt_at(s);
            if (!fits(f, room(n_min))) continue;
            long long lo = n_min, hi = n_max;          // (lo fits, hi does not)
            while (hi - lo > 64) {
                const long long mid = lo + (hi - lo) / 2;
                if (fits(f, room(mid))) lo = mid;
                else hi = mid;
            }
            return pick(true, f, true, lo);
        }
        if (!vision_auto) return pick(false, base, true, n_max);
    }
    for (int s = 0; s < n_step; ++s)
        if (fits(fmt_at(s), 0.0)) return pick(true, fmt_at(s), false, 0);
    return pick(false, base, false, 0);
}

/// What a start's plan comes to with one prompt chunk: whether it fits at all, the GPUs in tensor parallel (0: the
/// layer split), the cache's rows, a picture's room and the largest picture it holds.
struct ChunkTry {
    bool ok = false;
    int tp = 0;
    bool q8 = false;
    bool vision = false;
    long long pixels = 0;
    bool own = false;        // tensor parallel: the MTP block's pass on a scratch of its own (dense_pick's alone)
    bool head = false;       // tensor parallel: the output head's rows over the members too (dense_pick's alone)
    bool lane = false;       // tensor parallel: a part of the routed experts on the CPU lane (the group holds the rest)
    long long res = 0;       // the routed experts the plan keeps in VRAM, over the layers (dense_pick's alone)
    kv_quant::KvFmt fmt = kv_quant::KvFmt::F16;   // q8's format-bearing counterpart for chunk comparisons
};

/// The prompt chunk of a start that names none (--chunk auto): the largest of `cands` (largest first) whose plan
/// `plan_at(chunk)` comes to what the plan at `base` comes to in everything that goes before the prompts' speed - the
/// same layout (tensor parallel over as many GPUs, or the layer split), the same rows of the cache, pictures as large.
/// A larger chunk never costs a picture, a context or tensor parallel: where it would, the next smaller one is tried,
/// and `base` stays where none does (or where the plan at `base` does not fit: that start's own error).
template <class PlanAt, class Cands>
int chunk_pick(PlanAt&& plan_at, const Cands& cands, int base) {
    const ChunkTry ref = plan_at(base);
    if (!ref.ok) return base;
    for (int c : cands) {
        if (c <= base) continue;
        const ChunkTry t = plan_at(c);
        if (t.ok && t.tp == ref.tp && t.q8 == ref.q8 && t.fmt == ref.fmt && t.vision == ref.vision &&
            t.pixels >= ref.pixels && (t.lane == ref.lane || ref.lane))
            return c;
    }
    return base;
}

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
        if (t.ok && t.tp == ref.tp && t.q8 == ref.q8 && t.fmt == ref.fmt && t.vision == ref.vision && t.pixels >= ref.pixels &&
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

/// Diagnostic when Hy4 VRAM placement fails at zero VRAM experts (#2279).
/// When an explicit --chunk caused the overflow (the base chunk fits), name --chunk directly.
inline std::string chunk_oom_error(int requested_chunk, bool base_fits, long long max_ctx, bool q8_auto) {
    if (requested_chunk > 0 && base_fits) {
        return "requested --chunk " + std::to_string(requested_chunk) +
               " does not fit in VRAM; omit --chunk for auto or pass a smaller value";
    }
    constexpr long long kLeastCtx = 4096;
    std::string msg = std::string("the model's dense parts and caches do not fit in the GPUs' VRAM even with every routed "
                                  "expert on the CPU") +
                      (q8_auto ? " and the latent cache in 8-bit rows" : "");
    if (max_ctx > kLeastCtx) {
        msg += requested_chunk > 0
                   ? " (a smaller --chunk or --max-context, a smaller size of the model, or more GPUs)"
                   : " (--max-context smaller, a smaller size of the model, or more GPUs)";
    } else {
        msg += requested_chunk > 0
                   ? " (a smaller --chunk, a smaller size of the model, a card with more VRAM, or more GPUs)"
                   : " (at the smallest context, 4096 tokens: a smaller size of the model, a card with more VRAM, "
                     "or more GPUs)";
    }
    return msg;
}

}  // namespace hy4
