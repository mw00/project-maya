// src/hy4/hy4_kernels.cuh - maya-hy4's own kernels (hy4_kernels.cu): what Hy4-flash adds to the GGUF matrices that
// src/ds4/ds4_iq runs.  Every activation is F32 [rows][width] unless said otherwise; a "window" is T tokens of one
// sequence at positions pos[0..T-1] (consecutive), T <= kMaxWin on the token path, any T on the prompt path.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <cuda_runtime.h>

namespace hy4::k {

/// true on CDNA2 (gfx90a / MI200) - the only arch this branch's default-on kernels were measured on; the other
/// wave64 archs (gfx906/908/942/950), RDNA and every non-HIP backend keep their upstream paths unless an env
/// switch opts in.
inline bool cdna2_gpu() {
#if defined(MAYA_USE_HIP)
    static signed char known[64] = {};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (known[dev] == 0) {
        cudaDeviceProp p{};
        known[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                             std::strncmp(p.gcnArchName, "gfx90a", 6) == 0
                         ? 1
                         : -1;
        (void) cudaGetLastError();
    }
    return known[dev] == 1;
#else
    return false;
#endif
}

constexpr int kMaxWin = 16;   // the token / window path's tokens at most (ds4_iq's GEMVs take 16 columns)

/// Per-slot device pointers for batched multi-session decode (T <= kMaxWin).
/// When p[0] == nullptr, kernels use the single-pointer parameter unchanged.
struct BatchPtrs {
    void* p[kMaxWin] = {};
};

/// int8 rows with an F32 scale a 32 values (ds4_iq's GEMV / expert input): q[r][k], d[r][k / 32]; k % 32 == 0
void q8_rows(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s);
/// A kernel's own output as q8_rows' int8 rows as well (the token path: the GEMV after it then needs no q8_rows launch):
/// q [rows][k] and d [rows][k / 32] as q8_rows writes them - the same arithmetic on the values the kernel stores - and
/// q2 / d2 a second copy (another stream's GEMVs).  Taken where the kernel's rows are a multiple of 32 values: each
/// function says whether it wrote them.
struct Q8Out {
    int8_t* q = nullptr;
    float* d = nullptr;
    int8_t* q2 = nullptr;
    float* d2 = nullptr;
};
/// q8_rows' rows of x, each twice: rows 2 r and 2 r + 1 of q2 / d2 (q8_rows then dup_rows_q8)
void q8_rows_dup(const float* x, size_t ldx, int rows, int k, int8_t* q2, float* d2, cudaStream_t s);

/// ... rows of a [T][H][...] tensor head by head: q row h T + t from x + t ldt + h ldh (k values)
void q8_heads(const float* x, size_t ldt, size_t ldh, int T, int H, int k, int8_t* q, float* d, cudaStream_t s);
/// dst[r * ldd + i] = src[r * lds + i], i < n (rows r < rows)
void copy_cols(const float* src, size_t lds, float* dst, size_t ldd, int rows, int n, cudaStream_t s);
/// ring[pos[t] % R] = src[t] (rows of n floats)
/// (f16: the ring holds F16 values - --kv q8's indexer rows -, n / 2 floats a row)
void store_rows(const float* src, int T, int n, float* ring, int R, const int* pos, cudaStream_t s, bool f16 = false,
                const BatchPtrs* rings = nullptr);
/// y[c * ldy + r] = sum_i W[r][i] x[c * ldx + i], W F32 or BF16 rows of k (ld elements apart),
/// c < ncol (any), r < n
void gemv_f32w(const float* W, size_t ld, int k, int n, const float* x, size_t ldx, int ncol, float* y, size_t ldy,
               float alpha, cudaStream_t s);
void gemv_bf16w(const uint16_t* W, size_t ld, int k, int n, const float* x, size_t ldx, int ncol, float* y, size_t ldy,
                float alpha, cudaStream_t s);

/// y[r] = x[r] / sqrt(mean(x[r]^2) + eps) (* w), rows of n (x and y may be the same)
bool rmsnorm(const float* x, size_t ldx, int rows, int n, const float* w, float eps, float* y, size_t ldy, cudaStream_t s,
             Q8Out q8 = {});
/// Pre-allocate rmsnorm's per-device warp-sum scratch buffer on the current device (before any graph capture).
void rms_reserve();

/// The hyper-connections (iHC: Hy4's, without the comb term).  x [T][hc][E].
///   pre:  mixes = fn [2 hc][hc E] . rmsnorm(x flat) (no weight, eps);  pre = sigmoid(mix[0:hc] scale[0] + base[0:hc]) +
///         hc_eps;  post = sigmoid(mix[hc:] scale[1] + base[hc:]) mag + hc_eps;  cur[t] = sum_s pre[s] x[t][s]
///   head: the same with fn [hc][hc E], scale[0], base[hc] and no post
bool hc_pre(const float* x, int T, int hc, int E, const float* fn, const float* scale, const float* base, float eps,
            float hc_eps, float mag, float* cur, float* post, cudaStream_t s, const float* norm_w = nullptr,
            float norm_eps = 0.0f, bool fn_by_element = false, Q8Out q8 = {}, bool part_ready = false);
/// (fn_by_element, both: fn laid out by element - [hc E][its rows], the rows a multiple of 4 - not by row: an element's
///  weights side by side, read in 16-byte loads; the same sums)
void hc_head(const float* x, int T, int hc, int E, const float* fn, const float* scale, const float* base, float eps,
             float hc_eps, float* cur, cudaStream_t s, bool fn_by_element = false);
/// hc_pre's and hc_head's buffers for launches of up to T rows, made on the current device (at the load: a buffer grown
/// inside a forward is freed under a lock every GPU's thread takes)
void hc_reserve(int T);
/// x[t][s] += y[t] post[t][s]
void hc_post(float* x, int T, int hc, int E, const float* y, const float* post, cudaStream_t s);
/// ... with y's RMS norm (weight w, eps) first: the layer's post norm and the post-mix in one pass (yo: the normed y
/// written there too, null: not)
void hc_post_norm(float* x, int T, int hc, int E, const float* y, const float* post, const float* w, float eps,
                  cudaStream_t s, float* yo = nullptr);
/// Fused hc_post_norm + next hc_pre's partial reduction (eliminates the separate hc_part pass and residual re-read).
/// Returns true when the partial buffer was populated (pass part_ready=true to the immediately following hc_pre).
bool hc_post_norm_part(float* x, int T, int hc, int E, const float* y, const float* post, const float* w, float eps,
                       const float* next_fn, bool fn_by_element, cudaStream_t s);
/// (hc_pre with norm_w: cur is the RMS norm of the mix with that weight - the layer's attn_norm / ffn_norm folded in)

/// RoPE (ggml's NORM: consecutive pairs) in place over dims [off, off + n_rot) of every head: x[t][h][ld], h < nh,
/// theta = pos[t] base^(-i / n_rot)
void rope(float* x, int T, int nh, size_t ld, size_t ldt, int off, int n_rot, const int* pos, float base, cudaStream_t s);
/// Rotate q_pe in q [T][nh][ld] at [off..off+n_rot) and store directly as FP16 into qcat16 [T*nh][ldq] at [kl..kl+n_rot)
void rope_copy_f16(const float* q, int T, int nh, size_t ld, int off, int n_rot, const int* pos, float base,
                   uint16_t* qcat16, size_t ldq, int kl, cudaStream_t s);
/// A window's queries q [T][H][k] (k = nope + n_rot = 256) in one launch: rope over the last n_rot of each head, those
/// rotated values into qcat [T H][ldq] at column kl (copy_cols), and the first nope values' int8 rows for k_b
/// (q8_heads' layout).  false: not these shapes - nothing done (rope, q8_heads and copy_cols instead)
bool rope_q8_copy(float* q, int T, int H, int k, int nope, int n_rot, const int* pos, float base, float* qcat, size_t ldq,
                  int kl, Q8Out q8, cudaStream_t s);

/// The latent cache rows of a window: kv [T][kv_lora + rope] (the kv_a output) -> cache row slot(pos) as F16: the first
/// kv_lora normed (w, eps), the rest rotated at pos (base); slot = pos % ring (ring 0: pos).  q8: the row in 8 bits
/// instead - the kv_lora values as int8 in blocks of 32 (ggml's Q8_0 rounding), the blocks' F16 scales, then the
/// rotated part's values in F16 - kv_q8_row_bytes a row (512 + 64 values: 672 bytes, against F16's 1152)
size_t kv_q8_row_bytes(int kv_lora, int n_rot);
/// row bytes by cache row format code - 0 F16, 1 Q8, 2 NVFP4, 3 RQ4 (hy4::kv_quant::KvFmt):
/// 1152 / 672 / 400 / 400 bytes at 512 + 64.  The host plan uses kv_quant::kv_row_bytes; the kernels take this
/// code to pick their dequant path.
size_t kv_row_bytes(int fmt, int kv_lora, int n_rot);
/// KV streaming (an indexed layer's rows beyond the VRAM): the VRAM cache a ring whose slot p % ring holds position
/// tag[slot] (-1: none), and every position's row in host memory as well (rows: pinned and mapped, a row a position in
/// the cache's own format).  A reader takes a row from VRAM where the tag is the position, else from the host - the
/// same bits either way.  tag nullptr: off.
struct KvHost {
    int* tag = nullptr;
    uint16_t* rows = nullptr;
    // KV spill (the rows past what the RAM holds on a drive): hidx [positions] (device) the host slot of each position
    // (-1: on the drive only, -2: claimed by kv_need), the newest hres positions in slots p % hres (htag [hres],
    // device: the position each holds), the slots past them the rows a read brought from the drive (kv_need, then the
    // host, then kv_hidx).  hidx nullptr: position p's row at p, as before
    int* hidx = nullptr;
    int* htag = nullptr;
    int hres = 0;
};
/// KV spill: the positions a read takes that are neither in the VRAM ring nor in host memory, each once (hidx -1 ->
/// -2), into miss [cap] (host memory, mapped) with their count in mcount (device; the caller zeroes it); the slots
/// past the newest tier the read takes get fgen [slot - hres] = gen (host memory, mapped: kept while the host makes
/// room).  The positions: keys (T rows of ldk, nk[t] each) when given, else list's pools (n of kpool positions, those
/// below kend), else the span [k0, k0 + n).
void kv_need(const int* keys, int ldk, const int* nk, int T, const int* list, int kpool, int kend, int k0, int n,
             int ring, const KvHost& hs, int* fgen, int gen, int* miss, int* mcount, int cap, cudaStream_t s);
/// ... then hidx[set[2i]] = set[2i + 1] (n_set rows the host put in slots) and hidx[drop[2i]] = -1 where it still is
/// drop[2i + 1] (the slots given back); set and drop in host memory (mapped)
void kv_hidx(const int* set, int n_set, const int* drop, int n_drop, int* hidx, cudaStream_t s);
/// `fmt` is the KvFmt code; 0 F16 / 1 Q8 are unchanged, 2 NVFP4 / 3 RQ4 write 400B rows
/// (H256-rotated, quantized latent + untouched F16 k_pe).
void kv_store(const float* kv, int T, int kv_lora, int n_rot, const float* w, float eps, const int* pos, float base,
              uint16_t* cache, int ring, cudaStream_t s, int fmt = 0, const KvHost& hs = KvHost{},
              const BatchPtrs* caches = nullptr);
/// The picked rows of a sub-batch side by side: dst[t * ldk + j] = the cache row (row_bytes bytes, F16 or 8-bit: as
/// stored) of position keys[t * ldk + j], j < nk[t] - the attention then reads dst as a cache of consecutive rows
/// (lo[t] = t * ldk), each row fetched once whichever heads read it.
void kv_pick(const uint16_t* cache, int ring, size_t row_bytes, const int* keys, int ldk, const int* nk, int T,
             uint16_t* dst, cudaStream_t s, const KvHost& hs = KvHost{});
/// ... each picked position's row once for the whole sub-batch (its tokens pick much the same rows): dst the rows of
/// the positions picked, in no order, and keys2[t * ldk + j] the row there of keys[t * ldk + j] - the attention reads
/// dst through keys2, the same rows in the same order.  slot [positions] is -1 everywhere before and after (the
/// caller's, set once); count [1] and list [T * ldk] are scratch.
void kv_pick_union(const uint16_t* cache, int ring, size_t row_bytes, const int* keys, int ldk, const int* nk, int T,
                   int* slot, int* count, int* list, int* keys2, uint16_t* dst, cudaStream_t s,
                   const KvHost& hs = KvHost{});

/// MLA attention of a window over the latent cache: q [T][H][kv_lora + rope] (the absorbed q_nope, then the rotated
/// q_pe), the keys of token t either the positions keys[t][0 .. nk[t]) (keys non-null, ldk apart) or the range
/// [lo[t], lo[t] + nk[t]); cache row of position p: p % ring (ring 0: p).  out [T][H][kv_lora] = softmax(scale q.k,
/// with the head's sink) . v (v the row's first kv_lora values).  ws: the partial results' scratch (attn_ws_floats).
size_t attn_ws_floats(int T, int H, int kv_lora, int max_keys);
/// (q8: the cache's rows are kv_store's Q8_0 rows, dequantized as they are read)
/// `fmt` is the KvFmt code (0/1 legacy; 2/3 4-bit dequant at tile load).
void attention(const float* q, int T, int H, int kv_lora, int n_rot, const uint16_t* cache, int ring, const int* keys,
               int ldk, const int* lo, const int* nk, int max_keys, float scale, const float* sinks, float* ws,
               float* out, cudaStream_t s, int fmt = 0, Q8Out q8o = {}, const BatchPtrs* caches = nullptr);
/// A prompt's attention in one pass on NVIDIA's tensor cores (attn_flash_kernel): out[t][h] (512 values) for T tokens
/// at positions pos[t], each over its window (keys null: the `window` positions up to its own; window 0: every one
/// from 0) or its list keys[t][0 .. nk[t]) (positions); the cache's rows `ring` (0: a row a position), Q8 or F16; the
/// heads' sinks.  false: not taken here (AMD, HY4_ATTN_FLASH=0, a shape it does not take) - the caller's path instead
/// fmt = KvFmt code; 4-bit tile staging uses an extra 2KB shared row scratch in the token kernels (the TC
/// 4-bit kernel's warp-private scratch is 16KB).
bool attn_flash(const float* q, int T, int H, int kv_lora, int n_rot, const uint16_t* cache, int ring, const int* keys,
                int ldk, const int* nk, const int* pos, int window, float scale, const float* sinks, float* out,
                cudaStream_t s, int fmt);
/// The same over keys[t][0 .. nk[t]) on an RDNA GPU's matrix cores (gfx11; HY4_ATTN_WMMA=0 off, =1 also gfx12): a
/// prompt's tokens past the dense span - within rounding of attention's sums (F16 products of a split query and
/// split probabilities, in another order), so never a token window's.  false: not taken (another GPU, H not a
/// multiple of 16, no keys) - attention then.  attn_wmma_on: whether this device takes it.
bool attn_wmma_on();
/// fmt = KvFmt code; 4-bit returns false here (the format-aware attention() takes over).
bool attention_wmma(const float* q, int T, int H, int kv_lora, int n_rot, const uint16_t* cache, int ring,
                    const int* keys, int ldk, const int* nk, float scale, const float* sinks, float* out,
                    cudaStream_t s, int fmt = 0);
/// (HY4_ATTN_WIN_WMMA=1: a prompt chunk's window attention in one launch on RDNA's matrix cores; false: not taken;
///  fmt = KvFmt code, 4-bit returns false)
bool attention_wmma_window(const float* q, int T, int H, int kv_lora, int n_rot, const uint16_t* cache, int ring,
                           const int* pos, int window, float scale, const float* sinks, float* out, cudaStream_t s,
                           int fmt = 0);

/// x *= sigmoid(g), n values (optional amax_out fuses abs-max reduction for FP8 input quantization)
bool sigmoid_mul(float* x, const float* g, size_t n, cudaStream_t s, Q8Out q8 = {}, float* amax_out = nullptr);
/// Vectorized FP16 x16 * sigmoid(g) -> FP32 out with optional fused FP8 abs-max reduction
void sigmoid_mul_f16_to_f32(const uint16_t* x16, const float* g, float* out, size_t n, float* amax_out, cudaStream_t s);
/// h[r][i] = silu(g[r][i]) u[r][i] (g, u: rows ldg apart; h ldh apart; optional amax_out for FP8 quantization)
bool swiglu(const float* g, const float* u, size_t ldg, int rows, int n, float* h, size_t ldh, cudaStream_t s,
            Q8Out q8 = {}, float* amax_out = nullptr);
bool swiglu_fast_q8(const float* g, const float* u, int rows, int n, float* h, cudaStream_t s, Q8Out q8 = {});
/// y += x, n values
void add(float* y, const float* x, size_t n, cudaStream_t s);
/// Coalesced single-launch copy of per-layer CPU-lane inputs (ids, weights, lat) to mapped host buffers.
void pack_lane_d2h(const int* ids, const float* w, const float* lat, int n_id, int n_lat, int* h_ids, float* h_w,
                   float* h_lat, cudaStream_t s);
/// y += x w (each value by its own weight), n values
void addmul(float* y, const float* x, const float* w, size_t n, cudaStream_t s);

/// The router: logits [T][n_exp] -> sigmoid, top n_used by sigmoid + bias (bias may be null), weights = the picks'
/// sigmoids (/ their sum when norm) * scale -> ids [T][n_used], w [T][n_used]
void router(const float* logits, int T, int n_exp, const float* bias, int n_used, bool norm, float scale, int* ids,
            float* w, cudaStream_t s);
/// A window's expert entries grouped by expert (ds4_iq's grouped Args): entry e = t * 16 + j (j < n_used) of ids;
/// grp_ptr[g] = base + expert * stride, grp_start[g .. g + 1] its entries in grp_ent, *n_groups
/// slot (null: none): each expert's slot among the VRAM ones (base + slot stride), -1 for the CPU lane's - those entries
/// are left out and their weight w[t][j] zeroed (the lane adds their part)
/// (eptr, the GPU fetch's: each expert's blob wherever it lies - a VRAM slot, a staging slot, pinned RAM - 0 for none
///  of this GPU's; who [T][n_used], when given: 1 for an entry the CPU lane computes - left out, its weight zeroed -
///  so one expert may run here for one token and on the lane for another; slot is not read then)
/// cap > 0: no group of more than cap entries (an expert with more: several groups) -> true where that holds (false:
/// the groups as before, up to T entries each)
/// (lend, HY4_LEND's: the layer's lend table on the device - a slot s >= n1 (the layer's n_res) is a lent expert's,
///  its blob at lend[s - n1] in the idle prompt arena (hy4_lend.hpp's slot_addr); null: every slot at base + s stride)
bool group_experts(const int* ids, int T, int n_used, int n_exp, const uint8_t* base, size_t stride,
                   unsigned long long* grp_ptr, int* grp_start, int* grp_ent, int* n_groups, cudaStream_t s,
                   const int* slot = nullptr, float* w = nullptr, const unsigned long long* eptr = nullptr,
                   const int* who = nullptr, int cap = 0, const unsigned long long* lend = nullptr, int n1 = 0);
/// ... a token's alone (ds4_iq's plan form): plan[j] = base + ids[j] * stride
void plan_experts(const int* ids, int n_used, const uint8_t* base, size_t stride, unsigned long long* plan,
                  cudaStream_t s, const int* slot = nullptr, float* w = nullptr,
                  const unsigned long long* eptr = nullptr, const int* who = nullptr,
                  const unsigned long long* lend = nullptr, int n1 = 0);

/// The GPU fetch (a token window's routed experts that VRAM does not hold, computed by this GPU from a copy of the
/// layer's experts in pinned RAM): one layer's device state and a GPU's scratch for it
struct FetchLayer {
    int* slot = nullptr;         // [n_exp] each expert's VRAM slot (-1: none) - the layer's slot table, kept current
    int* owner = nullptr;        // [n_res] each slot's expert
    float* score = nullptr;      // [n_exp] each expert's decayed picks (the cache's: a miss takes the slot of the
                                 //  lowest scored expert not picked in the window when it scores higher)
    const unsigned long long* hptr = nullptr;   // [n_exp] each expert's blob in pinned RAM, as this GPU addresses it
    uint8_t* vram = nullptr;     // the layer's VRAM slots
    const int* own = nullptr;    // [n_exp] host-backed helper: each expert's owner unit (-1: none here); null: no filter
    int unit = 0;                // this unit's id; here = (own == nullptr || own[e] == unit)
    size_t blob = 0;
    int n_res = 0, n_exp = 0;
};
struct FetchScratch {
    unsigned long long* eptr = nullptr;   // [n_exp] (out) the window's experts' blobs where this GPU reads them
    int* who = nullptr;                   // [kMaxWin][16] (out) 1: the entry is the CPU lane's
    unsigned long long *src = nullptr, *dst = nullptr;   // [kMaxWin x 16] (out) the copies to make, *nf of them
    unsigned* nf = nullptr;
    uint8_t* stage = nullptr;             // n_stage staging slots (blob apart) for misses the cache does not take
    int n_stage = 0;
    unsigned long long* stats = nullptr;  // [8] (summed) picks, VRAM hits, copied, read in place, the lane's, admitted
};
/// The window's picks resolved: k_gpu < 0 - every entry this GPU's (a miss copied into the slot of a colder expert
/// when `cache`, else into a staging slot, else read in place); k_gpu >= 0 - the VRAM experts and each token's first
/// k_gpu others (in pick order) this GPU's, copied into staging slots, the rest the CPU lane's (who); the slots kept
/// (no cache).  decay: the scores' fading a token.  One block.
/// ahead: the picks are a guess at a later layer's (its router on this layer's input) - only the misses the cache
/// takes are listed (copied ahead of the layer), nothing else is written, the scores are left as they are
void fetch_resolve(const int* ids, int T, int n_used, const FetchLayer& fl, const FetchScratch& fs, int k_gpu,
                   bool cache, float decay, cudaStream_t s, bool ahead = false);
/// The copies fetch_resolve listed (pinned RAM -> VRAM, blob bytes each) by `blocks` blocks
void fetch_copy(const FetchScratch& fs, size_t blob, int blocks, cudaStream_t s);
/// out[t] = sum_j w[t][j] part[t * 16 + j] (part rows of n; the plan form: part[j], T 1) - entries of weight 0 skipped
bool moe_sum(const float* part, int T, int n_used, int n, const float* w, float* out, cudaStream_t s, Q8Out q8 = {});
/// Duplicate each row: dst[2 r] = dst[2 r + 1] = src[r] (int8 rows of k with their scales: the grouped form's input
/// rows, two a token: entry e reads row e >> 3)
void dup_rows_q8(const int8_t* q, const float* d, int rows, int k, int8_t* q2, float* d2, cudaStream_t s);

/// Engram.  rows: the window's looked-up rows, F8 E4M3 [T][cols][dim]; valid[t] 0 / 1 -> r [T][cols dim] = each row
/// RMS-normed (eps) times lookup_norm [cols][dim], times valid.  scale [T][cols] (or none): each row's own scale, its
/// values the codes times it (a table of per-row scaled codes with its scales beside it)
void engram_rows(const uint8_t* rows, const float* valid, int T, int cols, int dim, const float* lookup_norm, float eps,
                 float* r, cudaStream_t s, const float* scale = nullptr, bool bf16 = false);
/// kv [T][(hc + 1) E] (the fused key / value projection, without its bias kv_b [(hc + 1) E]) -> x[t][s] += delta, for
/// the tokens with valid[t]: delta[s][d] = rms(value + b)[d] gamma[d] (gate[s] + hc_scale[s][d]),
/// gate[s] = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))), dot = sum_d rms(x[s])[d] rms(key[s])[d] egate[s][d] / sqrt(E)
void engram_mix(float* x, const float* kv, const float* kv_b, int T, int hc, int E, const float* egate,
                const float* gamma, const float* hc_scale, const float* valid, float eps, cudaStream_t s);
void engram_mix_bf16(uint16_t* x16, const float* kv, const float* kv_b, int T, int hc, int E, const float* egate,
                     const float* gamma, const float* hc_scale, const float* valid, float eps, cudaStream_t s);

/// The indexer's pooled keys.  ivg ring [R][2 dim] (each token's value | gate row at slot pos % R): the groups g of
/// [g0, g0 + n) -> pooled[g] = rope(rmsnorm(sum_k softmax_k(gate_k + ape[k]) value_k) w) at position kpool g
/// (f16: pooled and the ivg ring hold F16 values - --kv q8's -, their rows half as many floats apart)
void ix_pool(const float* ivg, int ring, int g0, int n, int kpool, int dim, const float* ape, const float* w, float eps,
             int n_rot, float base, float* pooled, cudaStream_t s, bool f16 = false);
/// CUDA-graph-safe ix_pool reading g0 = pos[0] / kpool, g1 = (pos[T-1] + 1) / kpool on device.
void ix_pool_dev(const float* ivg, int ring, const int* pos, int T, int kpool, int dim, const float* ape, const float* w,
                 float eps, int n_rot, float base, float* pooled, cudaStream_t s, bool f16 = false);
/// Batched multi-session ix_pool_dev (one block per slot t < T; updates pool g = pos[t] / kpool when (pos[t]+1) % kpool == 0).
void ix_pool_dev_batch(const BatchPtrs& ivgs, int ring, const int* pos, int T, int kpool, int dim, const float* ape,
                       const float* w, float eps, int n_rot, float base, const BatchPtrs& pooleds, cudaStream_t s,
                       bool f16 = false);
/// CUDA-graph-safe copy of T KV cache rows at positions pos[0..T-1] into contiguous dst (device or mapped host).
void kv_copy_rows(const uint8_t* cache, uint8_t* dst, const int* pos, int T, size_t rb, cudaStream_t s);
/// Each token's scores over the pools it sees (g < nv[t] = pos[t] / kpool): score[t][g] = sum_h relu(q[t][h] . pk[g])
/// wt[t][h]; -inf beyond.  q [T][heads][dim], wt [T][heads]; score rows ld apart, n_pool columns
void ix_score(const float* q, const float* wt, int T, int heads, int dim, const float* pooled, const int* pos, int kpool,
              int n_pool, float* score, size_t ld, cudaStream_t s, bool f16 = false, int top = 0);
/// ... on an RDNA GPU's matrix cores (attn_wmma_on's devices; 16 heads of 128; HY4_IX_WMMA=0 off): the pools rounded
/// to F16, the products of a split query, in another order - the prompt path past the exact span alone.  false: not
/// taken (ix_score then)
bool ix_score_wmma(const float* q, const float* wt, int T, int heads, int dim, const float* pooled, const int* pos,
                   int kpool, int n_pool, float* score, size_t ld, cudaStream_t s, bool f16 = false);
/// ... from the heads' dot products of a GEMM (the prompt path): S[(t heads + h) ldS + j] = q[t][h] . pk[g0 + j],
/// j < n -> score[t][g0 + j] as ix_score's (the same sum over the heads; -inf from nv[t] on)
void ix_reduce(const float* S, size_t ldS, const float* wt, int T, int heads, const int* pos, int kpool, int g0, int n,
               float* score, size_t ld, cudaStream_t s);
/// The attention keys of each token: the top min(nv, top) of its scores' pools (their kpool positions each), then its
/// own group's positions up to itself -> keys[t][0 .. nk[t]), ldk apart
void ix_select(const float* score, size_t ld, int T, const int* pos, int kpool, int top, int* keys, int ldk, int* nk,
               cudaStream_t s);
/// Fill out[t] = pos[t] + 1 for t < T (used when ix_all selects all contiguous [0..pos[t]] without ix_select).
void pos_plus1(const int* pos, int T, int* out, cudaStream_t s);
/// Tensor parallel's exchange of those picks: ix_pack writes the min(nv, top) picked pools of T tokens as 16-bit
/// numbers into wire (mapped host memory, rows ldw apart - a multiple of 8) and fences them for the host; ix_unpack
/// makes keys[t][0 .. nk[t]) again from such rows (read past every cache) - ix_select's own keys, the tail its own
void ix_pack(const int* keys, int ldk, int T, const int* pos, int kpool, int top, uint16_t* wire, int ldw,
             cudaStream_t s);
void ix_unpack(const uint16_t* wire, int ldw, int T, const int* pos, int kpool, int top, int* keys, int ldk, int* nk,
               cudaStream_t s);
void ix_unpack_p2p(const uint16_t* const* peer_wires, int n_peers, int csb, int ksub, int ldw, int T, const int* pos,
                   int kpool, int top, int* keys, int ldk, int* nk, cudaStream_t s);
/// DFly2 drafter's per-layer key lists built directly on the GPU from snap[i][row][0..snap_nk[i][row]):
/// each row j < T gets the picks in [0, pos) in order followed by pos .. pos + j, into keys[i][j][0..ldk) and nk[i][j].
/// When ctl != nullptr, reads pos = ctl[1] and row = ctl[2] from device memory (CUDA-graph safe).
void dfly_expand_keys(const int* snap, const int* snap_nk, int n_layers, int W, int row, int maxk, int pos, int T,
                      int* keys, int ldk, int* nk, cudaStream_t s, const int* ctl = nullptr, int ix_all_max = 0);
/// DFly2.1 confidence head: out[0] = sigmoid(dot(h[0..E), w[0..E)) + dot(lc[0..R), w[E..E+R)) + b[0]).
/// When top != nullptr && out_id != nullptr, also records argmax id from top[0] into *out_id and prob into *out_conf.
void dfly_conf_prob(const float* h, int E, const float* lc, int R, const float* w, const float* b, float* out,
                    cudaStream_t s, const float* top = nullptr, int* out_id = nullptr, float* out_conf = nullptr);
/// Dequantize token embedding row *id_ptr (on device, Q8_0 or BF16) into F32 out[0..E).
void dfly_embed_from_dev(const uint8_t* tok_d, int tok_type, size_t tok_ld, const int* id_ptr, int E, int n_vocab,
                         float* out, cudaStream_t s);
/// Prepare DFly query block on device from ctl[4] = {tok, pos, row, ring_idx}:
/// x[0] = e0 = embed(tok), x[1..T-1] = embed(mask_id), pos_out[t] = pos + t, hl_out = hring[ring_idx].
void dfly_prep_block(const int* ctl, const uint8_t* tok_d, int tok_type, size_t tok_ld, int mask_id, int E, int T,
                     int n_vocab, const float* hring, float* x, float* e0, float* hl_out, int* pos_out, cudaStream_t s);
/// Record top1 argmax id and prob from device top[2] into *out_id and *out_conf (no host sync).
void dfly_record_slot(const float* top, int* out_id, float* out_conf, cudaStream_t s);
/// Fused argmax_i (a[i] + b[i]) for i in [0, n) -> *out_id (-1 on NaN), using 256 bytes of ws_val[64] + ws_idx[64].
void add_argmax(const float* a, const float* b, int n, float* ws_val, int* ws_idx, int* out_id, cudaStream_t s);
// Fused DFly2.1 LC prep: 2-block launch computing rmsnorm(hrow, hnorm)->xq[0..E-1] and
// rmsnorm(id_ptr ? embed(*id_ptr) : e0, enorm)->xq[E..2E-1] directly into Q8_0 (zero intermediate DRAM round-trips).
void dfly_lc_prep_q8(const float* hrow, const float* hnorm, const float* e0, const uint8_t* tok_d, int tok_type,
                     size_t tok_ld, const int* id_ptr, int n_vocab, const float* enorm, int E, float eps,
                     int8_t* xq, float* xd, cudaStream_t s);
// 1-block fused embed(*id_ptr or e0) + rmsnorm(enorm) -> Q8_0 (used with split-half batched hrow pre-pass).
void dfly_lc_enorm_q8(const float* e0, const uint8_t* tok_d, int tok_type, size_t tok_ld, const int* id_ptr,
                      int n_vocab, const float* enorm, int E, float eps, int8_t* xq, float* xd, cudaStream_t s);
bool dfly_post_add_norm_q8(float* x, const float* y, int T, int E, const float* w_post, const float* w_next, float eps,
                           float* out, cudaStream_t s, Q8Out q8 = {});
bool dfly_add_norm_q8(float* x, const float* y, int T, int E, const float* w_next, float eps, float* out,
                      cudaStream_t s, Q8Out q8 = {});
bool dfly_add_swiglu_q8(const float* cg, const float* cgh, int ci, float* h, cudaStream_t s, Q8Out q8 = {});
// Fused DFly2.1 LC c_out (Q4_0, R<=256, R%32==0) + add_argmax(row_logits + delta) -> out_id[0].
void dfly_cout_argmax_q40(const uint8_t* w, size_t ld, int R, int n_vocab, const float* lc_low,
                          const float* row_logits, float* ws_val, int* ws_idx, int* out_id, cudaStream_t s);
void dfly_cout_argmax_q80(const uint8_t* w, size_t ld, int R, int n_vocab, const float* lc_low,
                          const float* row_logits, float* ws_val, int* ws_idx, int* out_id, cudaStream_t s);
// Brief compute throughput probe on the current device (returns relative T-ops/s, > 0 on success).
double probe_compute();

/// The prompt path's attention as two GEMMs (the model's cuBLAS calls) and this between them: S [T H][nkr] (rows ldS
/// apart) the scores of tokens t (positions pos[t]) and heads h against the keys at positions k0 .. k0 + nkr - 1 ->
/// P (F16, ldP) = softmax(scale S, the head's sink) over the keys the token sees: window > 0 the last `window`
/// positions up to its own, else mask[t][j] == 0 (the indexer's picks, dsa_mask); 0 elsewhere
/// (window < 0: the mask alone - the keys a list, not the positions from k0: dsa_mask_list's)
/// (nv >= 0: only the first nv columns are keys - the rest the callers' padding to a multiple of 8, P 0 there)
void attn_softmax(const float* S, size_t ldS, int T, int H, int nkr, int k0, const int* pos, int window,
                  const float* mask, size_t ldm, float scale, const float* sinks, uint16_t* P, size_t ldP,
                  cudaStream_t s, int nv = -1);
/// mask[t][j] = 0 for every key position k0 + j among keys[t][0 .. nk[t]), -inf for the others
void dsa_mask(const int* keys, int ldk, const int* nk, int T, int k0, int nkr, float* mask, size_t ldm, cudaStream_t s);
/// dst[j] = the latent cache row of position k0 + j (row p % ring), j < n: a ring's rows in position order
/// (list: row j the position list[j / kpool] kpool + j % kpool instead - the rows of a list of pools, zeros for the
///  positions from kend on; kv_deq's too)
void kv_gather(const uint16_t* cache, int ring, int row, int k0, int n, uint16_t* dst, cudaStream_t s,
               const int* list = nullptr, int kpool = 1, int kend = 0, const KvHost& hs = KvHost{});
/// ... from a q8 cache (kv_store's 8-bit rows): dst[j] the F16 row of position k0 + j
/// fmt = KvFmt (0 F16, 1 Q8 - the original kernel -, 2 NVFP4, 3 RQ4); 4-bit rows are
/// dequantized and inverse-H256-rotated into the same F16 rows.  Default 1 = legacy Q8.
void kv_deq(const uint16_t* cache, int ring, int kv_lora, int n_rot, int k0, int n, uint16_t* dst, cudaStream_t s,
            const int* list = nullptr, int kpool = 1, int kend = 0, const KvHost& hs = KvHost{}, int fmt = 1);
/// The pools the keys of T tokens name (ix_select's keys: whole pools, kpool positions each, then the token's own
/// pool up to itself) among [0, n_pool): col[g] = pool g's rank among them in index order (-1: not named),
/// list[rank] = g, *n = how many
void ix_union(const int* keys, int ldk, const int* nk, int T, int kpool, int n_pool, int* col, int* list, int* n,
              cudaStream_t s);
/// dsa_mask over the columns of such a list (pool g's kpool positions at columns col[g] kpool ..): ncol columns
void dsa_mask_list(const int* keys, int ldk, const int* nk, int T, const int* col, int kpool, int ncol, float* mask,
                   size_t ldm, cudaStream_t s);
/// The prompt path.  dst[r][i] = F16(src[r * lds + i]), i < n
void to_f16(const float* src, size_t lds, int rows, int n, uint16_t* dst, size_t ldd, cudaStream_t s);
void to_bf16(const float* src, size_t lds, int rows, int n, uint16_t* dst, size_t ldd, cudaStream_t s);
/// (the busy experts' FP16 GEMMs, hy4_model.cu's experts_fat) dst[j][0 .. k) = F16 of x[idx[j]][0 .. k), n rows
void gather_f16(const float* x, size_t ldx, const int* idx, int n, int k, uint16_t* dst, cudaStream_t s);
/// ... h[j * ldh + c] = F16 of silu(min(g, limit)) clamp(u, -limit, limit) (limit 0: none), g = gu[j][c] and u =
/// gu[j][ff + c] (F16, the gate | up GEMM's rows) - ds4_iq's swiglu on those values
void swiglu_gu16(const uint16_t* gu, int n, int ff, float limit, uint16_t* h, size_t ldh, cudaStream_t s);
struct FatBatchMeta {
    int r0[8];
    int n[8];
};
void gather_f16_batch(const float* x, const uint16_t* xh, size_t ldx, const int* idx, FatBatchMeta meta, int count,
                      int n_pad, int k, uint16_t* dst, cudaStream_t s);
void swiglu_gu16_batch(const uint16_t* gu, FatBatchMeta meta, int count, int n_pad, int ff, float limit, uint16_t* hd,
                       cudaStream_t s);
void scatter_f32_batch(const float* src, FatBatchMeta meta, int count, int n_pad, int lat, float* sy, cudaStream_t s);
/// Fused 1-block-per-token prompt transition (T >= 32, hc == 4, E % 4 == 0, E <= 4096): updates x in place via
/// post-normed (y + y_add) and immediately computes the next sublayer's hc_pre (post_next and RMS-normed cur) while x
/// is still in registers (zero second DRAM read of x, zero partial buffer). post_next may alias post_prev.
bool hc_post_pre_prompt(float* x, int T, int hc, int E, const float* y, const float* post_prev, const float* w_post,
                        float eps, const float* fn, const float* scale, const float* base, float hc_eps, float mag,
                        float* cur, float* post_next, const float* norm_w, float norm_eps, bool fn_by_element,
                        cudaStream_t s, const float* y_add = nullptr, uint16_t* cur_f16 = nullptr, int ldc16 = 0);
/// BF16-residual variants of prompt HC (halves x DRAM bandwidth on prompt chunks, full FP32 internal math)
bool hc_post_pre_prompt_bf16(uint16_t* x16, int T, int hc, int E, const float* y, const float* post_prev,
                             const float* w_post, float eps, const float* fn, const float* scale, const float* base,
                             float hc_eps, float mag, float* cur, float* post_next, const float* norm_w, float norm_eps,
                             bool fn_by_element, cudaStream_t s, const float* y_add = nullptr);
bool hc_post_pre_prompt_bf16_fn16(uint16_t* x16, int T, int hc, int E, const float* y, const float* post_prev,
                                  const float* w_post, float eps, const uint16_t* fn16, const float* scale,
                                  const float* base, float hc_eps, float mag, float* cur, float* post_next,
                                  const float* nw, float neps, cudaStream_t s, const float* y_add = nullptr,
                                  float* amax_out = nullptr, uint16_t* cur_bf16 = nullptr, bool cur_as_f16 = false,
                                  bool y_bf16 = false);
bool hc_pre_prompt_bf16(const uint16_t* x16, int T, int hc, int E, const float* fn, const float* scale,
                        const float* base, float eps, float hc_eps, float mag, float* cur, float* post,
                        const float* norm_w, float norm_eps, bool fn_by_element, cudaStream_t s);
void hc_post_norm_prompt_bf16(uint16_t* x16, int T, int hc, int E, const float* y, const float* post, const float* w,
                              float eps, cudaStream_t s, const float* y_add = nullptr, bool y_bf16 = false);
void expand_streams_bf16(const float* e, int T, int hc, int E, uint16_t* x16, cudaStream_t s);
void expand_streams_bf16_from_bf16(const uint16_t* e16, int T, int hc, int E, uint16_t* x16, cudaStream_t s);
/// Fast dense prompt GEMM helpers (FP8 E4M3 for sm_89+ 170 TFLOPS cublasLt, per-row INT8, and 2D F16->F32)
void to_i8_row(const float* x, size_t ldx, int T, int K, int8_t* xq, float* xsc, cudaStream_t s);
void q80_to_i8_row(const uint8_t* w, size_t w_ld, int N, int K, int8_t* wq, float* wsc, cudaStream_t s);
void i32_scale_to_f32(float* y, size_t ldy, int T, int N, const float* xsc, const float* wsc, float alpha,
                      cudaStream_t s);
void f16_to_f32_2d(const uint16_t* src, float* dst, size_t ldy, int T, int N, cudaStream_t s);
void to_fp8_e4m3_tensor(const float* x, size_t ldx, int T, int K, uint8_t* x8, float* amax_tmp, float* scale_out,
                        cudaStream_t s, bool amax_precomputed = false);
void to_fp8_e4m3_tensor_f16(const uint16_t* x16, int T, int K, uint8_t* x8, const float* amax_in, float* scale_out,
                            cudaStream_t s);
void to_fp8_e4m3_tensor_bf16(const uint16_t* x16, int T, int K, uint8_t* x8, const float* amax_in, float* scale_out,
                             cudaStream_t s);
/// Native Blackwell (sm_120a) NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) block-scaled quantization helpers
bool sm120a_binary_ready();
size_t nvfp4_sf_bytes(int rows, int K);
void q80_to_nvfp4_vec16(const uint8_t* w, size_t w_ld, int N, int K, uint8_t* w4, uint8_t* sf, float prescale,
                        cudaStream_t s);
void bf16_w_to_nvfp4_vec16(const uint16_t* w, size_t w_ld_bytes, int N, int K, uint8_t* w4, uint8_t* sf, float prescale,
                           cudaStream_t s);
void to_nvfp4_vec16_f32(const float* x, size_t ldx, int T, int K, uint8_t* x4, uint8_t* sf, float prescale,
                        cudaStream_t s, int Tp = 0);
void to_nvfp4_vec16_f16(const uint16_t* x16, int T, int K, uint8_t* x4, uint8_t* sf, float prescale, cudaStream_t s,
                        int Tp = 0);
void to_nvfp4_vec16_bf16(const uint16_t* x16, int T, int K, uint8_t* x4, uint8_t* sf, float prescale, cudaStream_t s,
                         int Tp = 0);
void swiglu_to_nvfp4_vec16(const float* gate, const float* up, int T, int K, uint8_t* x4, uint8_t* sf, float prescale,
                           cudaStream_t s, int Tp = 0);
void sigmoid_mul_f16_to_nvfp4_vec16(const uint16_t* a16, const float* g, int T, int K, uint8_t* x4, uint8_t* sf,
                                    float prescale, cudaStream_t s, int Tp = 0);
bool hc_post_pre_prompt_bf16_fn16_nvfp4(uint16_t* x16, int T, int Tp, int hc, int E, const float* y,
                                        const float* post_prev, const float* w_post, float eps, const uint16_t* fn16,
                                        const float* scale, const float* base, float hc_eps, float mag,
                                        float* post_next, const float* nw, float neps, uint8_t* x4, uint8_t* xsf,
                                        float prescale, cudaStream_t s, const float* y_add = nullptr,
                                        uint16_t* cur_16 = nullptr, bool cur_as_f16 = false, bool y_bf16 = false);
bool hc_pre_prompt_bf16_fn16_nvfp4(const uint16_t* x16, int T, int Tp, int hc, int E, const uint16_t* fn16,
                                   const float* scale, const float* base, float eps, float hc_eps, float mag,
                                   float* post_next, const float* nw, float neps, uint8_t* x4, uint8_t* xsf,
                                   float prescale, cudaStream_t s);
bool rmsnorm_to_nvfp4_vec16(const float* x, int T, int Tp, int K, const float* nw, float eps, uint8_t* x4,
                            uint8_t* xsf, float prescale, cudaStream_t s);
void extract_nvfp4_tail_rows(const uint8_t* x4, const uint8_t* xsf, int T0, int Tr, int K, int N_tail,
                             uint8_t* tail_x4, uint8_t* tail_xsf, cudaStream_t s);
inline size_t ring_fp4_32_bytes(size_t n) { return (((n / 2) + 255) & ~255ull) + (((n / 32) * 2 + 255) & ~255ull); }
void ce_quant_fp4_32(const float* in, uint8_t* pkt, size_t n, cudaStream_t s);
void ce_dequant_add_quant_fp4_32(float* out, const uint8_t* recv_pkt, uint8_t* send_pkt, size_t n, bool wb,
                                 cudaStream_t s, uint16_t* out_bf16 = nullptr);
void ce_dequant_q8_add_quant_fp4_32(float* out, const uint8_t* recv_q8_pkt, uint8_t* send_fp4_pkt, size_t n, bool wb,
                                    cudaStream_t s);
void ce_dequant_fp4_32(float* out, const uint8_t* pkt, size_t n, cudaStream_t s, bool out_bf16 = false);
void ce_dequant_fp4_32_pair(float* out, const uint8_t* pkt0, size_t n0, const uint8_t* pkt1, size_t n1,
                            cudaStream_t s, bool out_bf16 = false);
void to_fp8_e4m3_rows(const float* x, int T, int K, uint8_t* x8, float* xsc, cudaStream_t s);
void q80_to_fp8_e4m3(const uint8_t* w, size_t w_ld, int N, int K, uint8_t* w8, float prescale, cudaStream_t s);
void bf16_to_fp8_e4m3(const uint16_t* w, size_t w_ld_bytes, int N, int K, uint8_t* w8, float prescale, cudaStream_t s);
void bf16_to_f16(const uint16_t* w, size_t w_ld_bytes, int N, int K, uint16_t* w16, cudaStream_t s, size_t ldd = 0);
void f16_to_fp8_e4m3_tensor(const uint16_t* x16, int T, int K, uint8_t* x8, float* amax_tmp, float* scale_out,
                            cudaStream_t s);
void kv_deq_fp8_k_vt(const uint16_t* cache, int ring, int kv_lora, int n_rot, int k0, int n, int n_pad, int dst_off,
                     int vt_stride, uint8_t* K8, uint8_t* VT8, float prescale, cudaStream_t s);
void q80_to_fp8_e4m3_dyn(const uint8_t* w, size_t w_ld, int N, int K, uint8_t* w8, float* amax_tmp, float* scale_out,
                         cudaStream_t s);
/// Softmax over FP16 pre-scaled scores (half DRAM traffic vs FP32 attn_softmax)
void attn_softmax_f16(const uint16_t* S16, size_t ldS, int T, int H, int nkr, int k0, const int* pos, int window,
                      const float* mask, size_t ldm, const float* sinks, uint16_t* P, size_t ldP, cudaStream_t s,
                      int nv = -1);
void attn_softmax_f16_to_fp8(const uint16_t* S16, size_t ldS, int T, int H, int nkr, int k0, const int* pos,
                             int window, const float* mask, size_t ldm, const float* sinks, uint8_t* P8, size_t ldP,
                             float p_prescale, cudaStream_t s, int nv = -1);
/// dst[i] = the F32 of BF16 src[i] (exact), n values
void bf16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t s);
void f16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t s);
/// A chunk's expert entries sorted by expert for ds4_iq's sets: entry e = t n_used + j of ids; bounds[x .. x + 1] the
/// sorted rows of expert x (n_exp + 1 values), tok[r] the token of sorted row r, row_of[e] the sorted row of entry e
/// (slot non-null: the bounds over the n_slots slots, an entry without one left out - row_of -1, its weight zeroed when
/// w is given)
void moe_sort(const int* ids, int T, int n_used, int n_exp, int* bounds, int* tok, int* row_of, cudaStream_t s,
              const int* slot = nullptr, float* w = nullptr, int n_slots = 0, const float* rw_in = nullptr,
              float* rw_sorted = nullptr);
/// out[t] = sum_j w[t][j] y[row_of[t n_used + j]] (rows of n; row_of -1: skipped)
void moe_combine(const float* y, const int* row_of, const float* w, int T, int n_used, int n, float* out,
                 cudaStream_t s, bool accumulate = false);
/// Same as moe_combine reading FP16 expert outputs (half DRAM traffic, used with INT8 TC Q4_0 MoE down kernel)
void moe_combine_f16(const uint16_t* y16, const int* row_of, const float* w, int T, int n_used, int n, float* out,
                     cudaStream_t s, bool accumulate = false);
/// GPU-side compact BM tile builder for prompt MoE (zero host sync): builds (expert << 16 | r_tile) list from bounds
void moe_build_tiles(const int* bounds, int n_exp, uint32_t* tiles, int* n_tiles, int max_tiles, cudaStream_t s,
                     int bm = 64);
/// Compact-tile BK=128 Q4_0 x Q8_0 INT8 Tensor Core prompt MoE (sm_80+): fused gate/up + SwiGLU + Q8_0 requant,
/// and BM=64 x BN=64 Q4_0 x Q8_0 down projection writing FP16 sy16
void moe_q40_gu_bk128(const uint8_t* wbase, size_t stride, size_t tr_g, size_t tr_u, int K, int N, float limit,
                      const int* bounds, const int* tok, const uint32_t* tiles, const int* d_ntiles, int max_grid_x,
                      const int8_t* xq, const float* xd, int8_t* hq, float* hd, cudaStream_t s);
void moe_q40_down_bm64_bn64(const uint8_t* wbase, size_t stride, size_t tr_d, int K, int N, const int* bounds,
                            const uint32_t* tiles, const int* d_ntiles, int max_grid_x, const int8_t* hq,
                            const float* hd, uint16_t* sy16, cudaStream_t s, const int* tok = nullptr,
                            const float* rw_sorted = nullptr, float* latout = nullptr, int T = 0,
                            bool accumulate = false);
/// Q4_0 -> FP8 E4M3 Tensor Core prompt MoE (sm_89+): fused gate/up + SwiGLU -> FP8 h8, and fused L2-atomic down
/// directly into latout (eliminating sy16 write + moe_combine_f16)
void moe_q40_gu_fp8(const uint8_t* wbase, size_t stride, size_t tr_g, size_t tr_u, int K, int N, float limit,
                    const int* bounds, const int* tok, const uint32_t* tiles, const int* d_ntiles, int max_grid_x,
                    const uint8_t* x8, const float* xsc, uint8_t* h8, float h_prescale, bool f32_acc, cudaStream_t s);
void moe_q40_down_fp8_atomic(const uint8_t* wbase, size_t stride, size_t tr_d, int K, int N, int T,
                             const int* bounds, const int* tok, const float* rw, const uint32_t* tiles,
                             const int* d_ntiles, int max_grid_x, const uint8_t* h8, float inv_hscale, float* latout,
                             bool accumulate, bool f32_acc, cudaStream_t s, bool use_bm128 = false);
/// Tensor parallel (hy4_tp.hpp): the members' partial sums through pinned host memory.  publish: n floats of src to
/// dst (mapped host memory), then *flag = v once every block's are written (counter: a device word of zero, the
/// blocks' tally); wait_pull: once *flag (mapped) reaches v (wrapping compare), n floats of src (mapped) into dst;
/// wait_flag: the wait alone; set_flag: *flag = v after the stream's work before it.  The waits give up after a minute
/// (an error: errors() counts it), so no device spins for good.
void publish(const float* src, float* dst, size_t n, unsigned* counter, unsigned* flag, unsigned v, cudaStream_t s,
             const float* plus = nullptr, const unsigned* v_base = nullptr);
void publish_bf16(const float* src, uint16_t* dst, size_t n, unsigned* counter, unsigned* flag, unsigned v,
                  cudaStream_t s, const float* plus = nullptr, const unsigned* v_base = nullptr);
void wait_pull_bf16(const unsigned* flag, unsigned v, float* dst, const uint16_t* src, size_t n, cudaStream_t s,
                    const unsigned* v_base = nullptr);
/// Direct GPU-to-GPU P2P Reduce-Scatter + All-Gather in BF16 (2..8 peers, double-buffered by sequence parity,
/// optional fused `plus` addend and optional non-P2P Helper partial `h_part` / `h_flag` in pinned host memory).
struct P2PArgs {
    uint16_t* rs_buf[8] = {};
    unsigned* rs_flg[8] = {};
    uint16_t* ag_buf[8] = {};
    unsigned* ag_flg[8] = {};
    size_t slot_elems = 0;
};
void p2p_rs_ag_bf16(int me, int n_peers, float* buf, size_t n, const P2PArgs& a, unsigned v, cudaStream_t s,
                    const float* plus = nullptr, const uint16_t* h_part = nullptr, const unsigned* h_flag = nullptr,
                    const unsigned* v_base = nullptr);
/// AMD under Windows (HIP): the runtime holds queued launches and copies back until the host waits on the GPU - the
/// work queued on `s` submitted now (cudaStreamQuery, which does not wait), as maya-ds4's and maya-mm3's own.  Where
/// the host or another GPU waits for a flag this stream sets, or the host works beside the GPU, the work must not sit
/// in the queue.  Elsewhere (Linux, and NVIDIA on Windows) nothing.  HY4_WIN_SUBMIT=0: off (A/B tests)
void submit(cudaStream_t s);
void wait_pull(const unsigned* flag, unsigned v, float* dst, const float* src, size_t n, cudaStream_t s,
               const unsigned* v_base = nullptr);
void wait_pull_bytes(const unsigned* flag, unsigned v, uint8_t* dst, const uint8_t* src, size_t bytes, cudaStream_t s,
                     const unsigned* v_base = nullptr);
void wait_flag(const unsigned* flag, unsigned v, cudaStream_t s, const unsigned* v_base = nullptr);
// A prefetch: the ranges' bytes read once (a word a 32-byte line, the ranges in their order) and nothing made of them -
// the GPU's cache then holds the last of them that fit it, for the kernels that read them next (a tensor-parallel
// member's GEMVs of a layer's dense weights, read here while its partial sum goes through the host)
struct Prefetch {
    static constexpr int kMax = 12;
    const uint8_t* p[kMax];
    uint32_t pre[kMax + 1];   // (lines before range i; pre[n]: all of them)
    int n = 0;
    // (the whole 4-byte words inside [w, w + bytes); small: a range of a few bytes too - a norm's or a mix's weights)
    void add(const uint8_t* w, size_t bytes, bool small = false) {
        const uint8_t* a = (const uint8_t*) (((uintptr_t) w + 3) & ~(uintptr_t) 3);
        const uint8_t* e = w + bytes;
        if (w == nullptr || n >= kMax || e < a + (small ? 4 : 64)) return;
        if (n == 0) pre[0] = 0;
        p[n] = a;
        pre[n + 1] = pre[n] + (uint32_t) ((size_t) (e - a - 4) / 32 + 1);
        ++n;
    }
};
void prefetch(const Prefetch& j, unsigned* sink, cudaStream_t s, int max_blocks = 0, int lines = 8);
void set_flag(unsigned* flag, unsigned v, cudaStream_t s, const unsigned* v_base = nullptr);
/// dst = a (na words) | b (nb) | c (nc), 4-byte words; split3 the other way
void pack3(const void* a, size_t na, const void* b, size_t nb, const void* c, size_t nc, void* dst, cudaStream_t s);
void split3(const void* src, void* a, size_t na, void* b, size_t nb, void* c, size_t nc, cudaStream_t s);
/// Same as pack3/split3, packing the first segment (na F32 values, na even) as BF16 (na/2 uint32 words) over the wire.
void pack3_bf16(const float* a, size_t na, const void* b, size_t nb, const void* c, size_t nc, void* dst, cudaStream_t s);
void split3_bf16(const void* src, float* a, size_t na, void* b, size_t nb, void* c, size_t nc, cudaStream_t s);
/// Prompt-chunk Q8_0 route pack/split: packs (xq[T*lat] bytes, xd[T*lat/32] floats, ids[T*16], rw[T*16]) = 3.4x smaller
void pack_route_q8(const int8_t* xq, const float* xd, const int* ids, const float* rw, int T, int lat, void* dst,
                   cudaStream_t s);
void split_route_q8(const void* src, int8_t* xq, float* xd, int* ids, float* rw, int T, int lat, cudaStream_t s);
/// Heterogeneous Lead + Expert-Helper mailbox (single-block coherent zero-copy for token windows):
/// publish_req: Lead writes (lat[T*lat_dim], ids[T*nu], rw[T*nu]) to mapped host `dst` and sets *flag = v.
/// wait_pull_req: Helper waits for *flag >= v and pulls (lat, ids, rw) with fresh loads.
/// publish_1blk: Helper writes n floats to mapped host `dst` and sets *flag = v (single block, no counter atomic).
/// wait_pull_add: Lead waits for *flag >= v, pulls n floats from mapped host `src` with fresh loads, and adds into `dst_add`.
void publish_req(const float* lat, const int* ids, const float* rw, int T, int lat_dim, int nu, float* dst,
                 unsigned* flag, unsigned v, cudaStream_t s);
void wait_pull_req(const unsigned* flag, unsigned v, const float* src, float* lat, int* ids, float* rw, int T,
                   int lat_dim, int nu, cudaStream_t s);
/// Q8_0 compressed token-window request wire: quantizes `lat` once on Lead into both local (q_out, d_out) and compact
/// mapped host packet (3.4x smaller PCIe write); Helper pulls straight into local (q_out, d_out), skipping q8_rows on both.
void publish_req_q8(const float* lat, const int* ids, const float* rw, int T, int lat_dim, int nu, float* dst,
                    unsigned* flag, unsigned v, int8_t* q_out, float* d_out, bool dup, cudaStream_t s,
                    const unsigned* v_base = nullptr);
void publish_route_q8(const int8_t* q_in, const float* d_in, bool dup_in, const int* ids, const float* rw, int T,
                      int lat_dim, int nu, float* dst, unsigned* flag, unsigned v, cudaStream_t s,
                      const unsigned* v_base = nullptr);
void wait_pull_req_q8(const unsigned* flag, unsigned v, const float* src, int8_t* q_out, float* d_out, bool dup,
                      int* ids, float* rw, int T, int lat_dim, int nu, cudaStream_t s,
                      const unsigned* v_base = nullptr);
void publish_1blk(const float* src, float* dst, size_t n, unsigned* flag, unsigned v, cudaStream_t s);
bool wait_pull_add(const unsigned* flag, unsigned v, const float* src, float* dst_add, size_t n, cudaStream_t s,
                   Q8Out q8 = {});
#if defined(MAYA_USE_HIP)
/// Native RDNA3/4 WMMA FP16 and FP32 GEMMs (src/hy4/hy4_rdna.inc): eliminates missing-arch rocBLAS/hipBLASLt overlay.
bool hip_blas_ok();
bool rdna_wmma_gpu();
bool rdna_gemm_f16_tn(const uint16_t* W, int ldW, int N, int K, const uint16_t* X, int ldX, int T, float* Y, int ldY,
                      float alpha, float beta, cudaStream_t s, int batch = 1, long long strideW = 0,
                      long long strideX = 0, long long strideY = 0);
bool rdna_gemm_f16_tn_out16(const uint16_t* W, int ldW, int N, int K, const uint16_t* X, int ldX, int T, uint16_t* Y,
                            int ldY, float alpha, float beta, cudaStream_t s, int batch = 1, long long strideW = 0,
                            long long strideX = 0, long long strideY = 0);
bool rdna_gemm_f16_nn(const uint16_t* A, int ldA, int N, int K, const uint16_t* X, int ldX, int T, float* Y, int ldY,
                      float alpha, float beta, cudaStream_t s);
bool rdna_gemm_f16_nn_out16(const uint16_t* A, int ldA, int N, int K, const uint16_t* X, int ldX, int T, uint16_t* Y,
                            int ldY, float alpha, float beta, cudaStream_t s);
bool rdna_gemm_f16_tn_scores(const uint16_t* W, int ldW, int N, int K, const uint16_t* X, int ldX, int T,
                             uint16_t* Y, int ldY, float alpha, int H, int k0, int nkr, const int* pos, int window,
                             cudaStream_t s);
void rdna_transpose_k_to_v_f16(const uint16_t* K, int ldK, int nkr, int nk_pad, int KL, uint16_t* VT, int ldVT,
                               cudaStream_t s);
bool rdna_gemm_f16_tn_out16_gate(const uint16_t* W, int ldW, int N, int K,
                                 const uint16_t* X, int ldX, int T,
                                 uint16_t* Y, int ldY, float alpha, cudaStream_t s,
                                 int batch, long long strideW, long long strideX, long long strideY,
                                 const uint16_t* G16, int ldG, long long strideG);
bool rdna_gemm_f16_tn_values(const uint16_t* VT, int ldVT, int N, int K, const uint16_t* P, int ldP, int T,
                             void* Y, int ldY, bool out_f16, int H, int k0, int nkr, const int* pos, int window,
                             cudaStream_t s, int out_T_tot = 0, int out_t0 = 0);
// (T_tot > 0: tokens t0 .. t0 + T - 1 of a head-major dst of T_tot tokens a head)
void pack_heads_f16(const void* x, bool in_f16, size_t ldt, size_t ldh, int T, int H, int K, uint16_t* dst, int ldd,
                    cudaStream_t s, int T_tot = 0, int t0 = 0);
void sigmoid_mul_f16_to_f16(const uint16_t* x16, int ldx, const void* g, int ldg, bool g_f16, uint16_t* out16,
                            int T, int K, int ldo, cudaStream_t s);
void rope_copy_f16_in16(const uint16_t* q16, size_t ldt, int T, int nh, size_t ld, int off, int n_rot, const int* pos,
                        float base, uint16_t* qcat16, size_t ldq, int kl, cudaStream_t s);
void swiglu_f16_to_f16(const uint16_t* g16, const uint16_t* u16, int ldg, int T, int K, uint16_t* out16, int ldo,
                       cudaStream_t s);
bool rdna_gemm_f32_tn(const float* W, int ldW, int N, int K, const float* X, int ldX, int T, float* Y, int ldY,
                      float alpha, float beta, cudaStream_t s, int batch = 1, long long strideW = 0,
                      long long strideX = 0, long long strideY = 0);
bool rdna_gemm_f32_nn(const float* A, int ldA, int N, int K, const float* X, int ldX, int T, float* Y, int ldY,
                      float alpha, float beta, cudaStream_t s, int batch = 1, long long strideA = 0,
                      long long strideX = 0, long long strideY = 0);
bool rdna_gemm_bf16_tn(const uint16_t* W, int ldW, int N, int K, const uint16_t* X, int ldX, int T, float* Y, int ldY,
                       float alpha, float beta, cudaStream_t s);
#else
inline bool hip_blas_ok() { return true; }
inline bool rdna_wmma_gpu() { return false; }
inline bool rdna_gemm_f16_tn(const uint16_t*, int, int, int, const uint16_t*, int, int, float*, int, float, float,
                             cudaStream_t, int = 1, long long = 0, long long = 0, long long = 0) {
    return false;
}
inline bool rdna_gemm_f16_tn_out16(const uint16_t*, int, int, int, const uint16_t*, int, int, uint16_t*, int, float,
                                   float, cudaStream_t, int = 1, long long = 0, long long = 0, long long = 0) {
    return false;
}
inline bool rdna_gemm_f16_nn(const uint16_t*, int, int, int, const uint16_t*, int, int, float*, int, float, float,
                             cudaStream_t) {
    return false;
}
inline bool rdna_gemm_f16_nn_out16(const uint16_t*, int, int, int, const uint16_t*, int, int, uint16_t*, int, float,
                                   float, cudaStream_t) {
    return false;
}
inline bool rdna_gemm_f16_tn_scores(const uint16_t*, int, int, int, const uint16_t*, int, int, uint16_t*, int, float,
                                    int, int, int, const int*, int, cudaStream_t) {
    return false;
}
inline void rdna_transpose_k_to_v_f16(const uint16_t*, int, int, int, int, uint16_t*, int, cudaStream_t) {}
inline bool rdna_gemm_f16_tn_out16_gate(const uint16_t*, int, int, int, const uint16_t*, int, int, uint16_t*, int,
                                        float, cudaStream_t, int, long long, long long, long long, const uint16_t*,
                                        int, long long) {
    return false;
}
inline bool rdna_gemm_f16_tn_values(const uint16_t*, int, int, int, const uint16_t*, int, int, void*, int, bool, int,
                                    int, int, const int*, int, cudaStream_t, int = 0, int = 0) {
    return false;
}
inline void pack_heads_f16(const void*, bool, size_t, size_t, int, int, int, uint16_t*, int, cudaStream_t, int = 0,
                           int = 0) {}
inline void sigmoid_mul_f16_to_f16(const uint16_t*, int, const void*, int, bool, uint16_t*, int, int, int,
                                   cudaStream_t) {}
inline void rope_copy_f16_in16(const uint16_t*, size_t, int, int, size_t, int, int, const int*, float, uint16_t*,
                               size_t, int, cudaStream_t) {}
inline void swiglu_f16_to_f16(const uint16_t*, const uint16_t*, int, int, int, uint16_t*, int, cudaStream_t) {}
inline bool rdna_gemm_f32_tn(const float*, int, int, int, const float*, int, int, float*, int, float, float,
                             cudaStream_t, int = 1, long long = 0, long long = 0, long long = 0) {
    return false;
}
inline bool rdna_gemm_f32_nn(const float*, int, int, int, const float*, int, int, float*, int, float, float,
                             cudaStream_t, int = 1, long long = 0, long long = 0, long long = 0) {
    return false;
}
inline bool rdna_gemm_bf16_tn(const uint16_t*, int, int, int, const uint16_t*, int, int, float*, int, float, float,
                              cudaStream_t) {
    return false;
}
#endif
/// A prompt chunk's sums in F16 (tensor parallel): each row of E values to F16 times 2^-s (s >= 0, the smallest that
/// brings its largest under 2^15: no overflow), the factor 2^s in sc[row]; unpack16 back (h * sc)
void pack16_rows(const float* x, int rows, int E, uint16_t* h, float* sc, cudaStream_t s);
void unpack16_rows(const uint16_t* h, const float* sc, int rows, int E, float* y, cudaStream_t s);
/// P2P Ring prompt AllReduce wire codecs & 1-kernel uint4 P2P Push Ring (Q8_64 1.03125 B/elem, Q6_64 0.78125 B/elem, BF16 2 B/elem)
inline size_t ring_q8_64_bytes(size_t n) { return ((n + 255) & ~255ull) + (((n / 64) * 2 + 255) & ~255ull); }
inline size_t ring_q6_64_bytes(size_t n) { return ((((n / 64) * 48) + 255) & ~255ull) + (((n / 64) * 2 + 255) & ~255ull); }
struct RingDev {
    uint8_t* recv[2] = {};
    unsigned* rflg[2] = {};
    unsigned* aflg[2] = {};
    unsigned* lcnt = nullptr;
    unsigned* lgen = nullptr;
};
void p2p_ring_q8(int r, int tp, float* buf, size_t sl, unsigned v, RingDev me, RingDev nxt, RingDev prv, int blocks,
                 cudaStream_t s, const uint8_t* hbuf = nullptr, const unsigned* hflg_rdy = nullptr,
                 unsigned* hflg_ack = nullptr);
void p2p_ring_q6(int r, int tp, float* buf, size_t sl, unsigned v, RingDev me, RingDev nxt, RingDev prv, int blocks,
                 cudaStream_t s, const uint8_t* hbuf = nullptr, const unsigned* hflg_rdy = nullptr,
                 unsigned* hflg_ack = nullptr);
void p2p_ring_bf16(int r, int tp, float* buf, size_t sl, unsigned v, RingDev me, RingDev nxt, RingDev prv, int blocks,
                   cudaStream_t s, const uint8_t* hbuf = nullptr, const unsigned* hflg_rdy = nullptr,
                   unsigned* hflg_ack = nullptr);
void quant_q8_64(const float* in, uint8_t* pkt, size_t n, cudaStream_t s);
void dequant_q8_64(float* out, const uint8_t* pkt, size_t n, cudaStream_t s);
void dequant_add_q8_64(float* acc, const uint8_t* pkt, size_t n, cudaStream_t s);
void ce_dequant_add_quant_q8_64(float* out, const uint8_t* recv_pkt, uint8_t* send_pkt, size_t n, bool wb,
                                cudaStream_t s);
void ce_dequant_q8_add_quant_q6_64(float* out, const uint8_t* recv_q8_pkt, uint8_t* send_q6_pkt, size_t n, bool wb,
                                   cudaStream_t s);
void ce_quant_q6_64(const float* in, uint8_t* pkt, size_t n, cudaStream_t s);
void ce_dequant_add_quant_q6_64(float* out, const uint8_t* recv_pkt, uint8_t* send_pkt, size_t n, bool wb,
                                cudaStream_t s, uint16_t* out_bf16 = nullptr);
void ce_dequant_q6_64(float* out, const uint8_t* pkt, size_t n, cudaStream_t s, bool out_bf16 = false);
void quant_bf16_1d(const float* in, uint16_t* out, size_t n, cudaStream_t s);
void dequant_bf16_1d(float* out, const uint16_t* in, size_t n, cudaStream_t s);
void dequant_add_bf16_1d(float* acc, const uint16_t* in, size_t n, cudaStream_t s);
/// x[t][s] = e[t] for every stream s < hc (the window's embeddings into the hyper-connections' streams)
void expand_streams(const float* e, int T, int hc, int E, float* x, cudaStream_t s);
/// The waits that gave up since the start (this device's)
unsigned wait_timeouts();
/// A row's top token and its probability: out[0] = the argmax (ties: the lower id, as an int's bits), out[1] =
/// softmax(row)[argmax]
void top1(const float* row, int n, float* out, cudaStream_t s);
/// ... of a part of a row (n values): out[0] its top value, out[1] that one's index (as bits), out[2] the sum of
/// exp(v - top) over the part, out[3] 0 - the row's top token and its probability are made of its parts' on the host
void top1_part(const float* row, int n, float* out, cudaStream_t s);
/// rows of n values, ld apart: each row's largest value's index (of equals the lowest, as a walk from the first) plus
/// i0 at out[2 r] (as bits) and the value at out[2 r + 1] - the index -1 where the row has a NaN or nothing above -inf
void row_top_reserve();
void row_top(const float* x, int rows, int n, size_t ld, int i0, float* out, cudaStream_t s);
/// Per-row draft token ids passed by value to row_sample_part (-1 for rows without a draft)
struct DraftIds {
    int id[kMaxWin];
};
/// Per-GPU exact plain-sampling reduction (temperature > 0, no penalties/top_k/top_p/min_p):
/// writes 8 floats per row to `out`: [0]=m_p, [1]=Z_p, [2]=draft_logit_p (-inf if outside [i0, i0+n)),
/// [3]=top1_g, [4]=bits(top1_id), [5]=top2_g, [6]=bits(top2_id), [7]=bits(arg_id; -1 on NaN).
void row_sample_part(const float* x, int rows, int n, size_t ld, int i0, float temperature, uint64_t seed,
                     DraftIds drafts, float* out, cudaStream_t s);
/// Per-GPU top-K candidate extraction (1 <= top_k <= 64) for non-penalised top_k/top_p/min_p sampling without
/// copying full logits to the host. Writes 130 floats per row (65 pairs): pair 0 = (bits(count), m_p), pairs
/// 1..count = (bits(global_id), logit). count = -1 indicates NaN / fallback.
void row_topk_part(const float* x, int rows, int n, size_t ld, int i0, int top_k, float* out, cudaStream_t s);
/// Refusal ablation: rows y[0 .. T) of stride dim lose their component along unit direction r:
///   y[t] -= scale * r * (r . y[t])
/// One 256-thread block per row with a fixed-order tree sum (row-independent, bit-reproducible). T <= 0: no-op.
void project_out(float* y, const float* r, float scale, int dim, int T, cudaStream_t s);
/// (tests) hc_pre writes its mixes [T][2 hc] here too (null: not)
void set_mix_out(float* p);
/// A launch failure since the last call (printed); 0 none
int errors();
/// The kernel of the first launch that failed in this process (empty: none).  A kernel's fault (an illegal memory
/// access) is sticky and reported at a later launch: CUDA_LAUNCH_BLOCKING=1 names the kernel that faulted
std::string first_fault();

}  // namespace hy4::k
