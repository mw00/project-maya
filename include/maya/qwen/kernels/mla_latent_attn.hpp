// strata/kernels/mla_latent_attn.hpp - Strata's own attention kernel for absorbed MLA over a compressed latent KV cache.
//
//   ctx[t][h][0..R) = sum_j softmax_j( scale * (q_abs[t][h] . c_lat[j] + q_rope[t][h] . k_pe[j]) ) * c_lat[j]
//
// for every query token t and head h, over the cache slots j that are visible to t.  The caller applies wv_b (and any gate) afterwards.
// One kernel family serves decode (1 query token), multi-token verify, chunked prefill and sparse selection; the geometry (heads,
// R = latent width, P = rope width) is a runtime parameter.  Clean-room: written from the maths (online softmax, split-K merge),
// not derived from any other attention kernel source.  Design notes and error tables: phaseA-tests/ling32/MLA-KERNEL.md.
//
// Layout conventions (all strides are in ELEMENTS of the pointer's type, the last dimension is contiguous):
//   q_abs  [token][head][R]   f32, strides qa_tok / qa_head      (the absorbed query: q_nope * wk_b)
//   q_rope [token][head][P]   f32, strides qr_tok / qr_head      (rotated; a different layout from q_abs is fine)
//   cache  slot rows: c_lat (R values) and k_pe (P values), either interleaved in one row ([c_lat | k_pe], pe == nullptr) or in a
//          separate k_pe array (pe != nullptr).  Types: f32, f16, or Q8_0 (R int8 + R/32 f16 scales, k_pe then always f16).
//   paging optional: slot s lives in row page_table[s / page_size] * page_size + s % page_size.
//
// Split-K: the key range is cut into n_split chunks (n_split <= 64) sized from the RESERVED length max_kv, never from device values,
// so a captured graph keeps its grid.  Every chunk writes an unnormalised partial (exp(s - chunk max) weighted sum), its chunk max
// and its softmax denominator; a merge kernel combines them (optionally with a per-head attention sink).  An empty chunk is
// (max = -inf, denominator = 0, partial = 0).
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace maya::qwen::kernels {

// kF16x2 (AMD gfx11 / gfx12 WMMA kernel only): an fp32-class cache stored as two fp16 planes per row, hi = fp16(x) and lo = fp16((x - hi) * 2048), row = [hi[R + P] | lo[R + P]] halves,
// k_pe interleaved after c_lat, lat_stride in halves (2 * (R + P) = 1152), dense visibility only (no kv_pos / selection / paging); R = 512, P = 64.
enum class MlaCacheType : int { kF32 = 0, kF16 = 1, kQ8_0 = 2, kF16x2 = 3 };

// Arithmetic of the two products.  kAuto picks the fastest accurate path of the device.
//   kSimt     : fp32 FMA everywhere (any CUDA GPU, sm_61+).  The reference-quality path.
//   kTcFast   : tensor cores (sm_80+), operands rounded to fp16 (1 mma per product): for fp16 / Q8_0 caches whose own rounding is larger.
//   kTcSplit  : tensor cores (sm_80+), every fp32 operand split into big + small tf32 parts (3 mma): about fp32 accuracy.
enum class MlaPrecision : int { kAuto = 0, kSimt = 1, kTcFast = 2, kTcSplit = 3 };

struct MlaLatentArgs {
    // ---- geometry
    int n_head = 0;      // heads per token
    int n_tok = 0;       // query tokens
    int R = 512;         // latent width (c_lat)
    int P = 64;          // rope width (k_pe)
    float scale = 0.0f;  // applied to the q.k sum (1 / sqrt(qk head dim))

    // ---- queries (f32)
    const float* q_abs = nullptr;
    int64_t qa_tok = 0, qa_head = 0;
    const float* q_rope = nullptr;
    int64_t qr_tok = 0, qr_head = 0;

    // ---- latent cache
    const void* lat = nullptr;            // c_lat rows (and k_pe after them when pe == nullptr)
    MlaCacheType type = MlaCacheType::kF32;
    int64_t lat_stride = 0;               // elements between slot rows (Q8_0: int8 elements); 0 = R (+ P when pe is interleaved)
    const void* lat_scales = nullptr;     // Q8_0 only: f16 scales [R/32] per row
    int64_t scale_stride = 0;             // f16 elements between the scale rows (0 = R / 32)
    const void* pe = nullptr;             // k_pe rows [slot][P], same type as lat (f16 for Q8_0); nullptr = interleaved after c_lat
    int64_t pe_stride = 0;                // elements between k_pe rows (0 = P)
    const void* lat_old = nullptr;        // STUDY switch (fp32 caches, scalar and tensor-core kernels): slots j < n_kv(t) - recent are read from this second cache of the same layout (an older, coarser copy)
    int recent = 0;                       // with lat_old: how many of the newest slots of every query are read from `lat` (the exact copy)
    const int* page_table = nullptr;      // optional; token t uses page_table + t * pt_tok
    int page_size = 0;
    int64_t pt_tok = 0;

    // ---- which slots a query may see.  Slot j of the dense range is visible when j < n_kv(t) and, if kv_pos is given,
    //      kv_pos[j] <= q_pos[t] and (window <= 0 || q_pos[t] - kv_pos[j] < window).
    //      n_kv(t) = n_kv_dev[t * n_kv_dev_stride] if n_kv_dev (stride 0 = a device scalar), else n_kv if > 0, else kv_base + t + 1 (causal).
    int kv_base = 0;
    const int* kv_base_dev = nullptr;     // device scalar replacing kv_base (graph replay at every position: nothing positional is a launch argument)
    int n_kv = 0;
    const int* n_kv_dev = nullptr;
    int n_kv_dev_stride = 1;
    const int* kv_pos = nullptr;          // [slot] absolute position of each slot (device)
    const int* q_pos = nullptr;           // [token] absolute position of each query (device)
    int window = 0;                       // sliding window (0 = off)
    bool n_kv_cap_by_qpos = false;        // n_kv(t) = min(n_kv(t), q_pos[t] + 1)   (verify windows that must equal one-token calls; needs q_pos)
    const uint32_t* sel_mask = nullptr;   // optional per-token bitmask over slots [token][mask_words] (bit set = selectable); combines with every other rule
    int mask_words = 0;
    int max_kv = 0;                       // reserved upper bound of the dense slot range / n_sel (sizes the grid); required

    // ---- sparse selection (optional): token t attends only to the slots sel[t * sel_tok + i], i < n_sel (negative = padding).
    //      The same visibility rules are applied to each selected slot.
    const int* sel = nullptr;
    int n_sel = 0;
    int64_t sel_tok = 0;

    // ---- outputs
    float* out = nullptr;                 // ctx [token][head][R] with strides out_tok / out_head (merged result; mla_latent_attn)
    int64_t out_tok = 0, out_head = 0;
    const float* sinks = nullptr;         // optional [head] attention-sink logits (added to the denominator in the merge)
    float* part = nullptr;                // [n_head][n_tok][n_split][R] unnormalised partials  (mla_latent_attn_partials)
    float* pmd = nullptr;                 // [n_head][n_tok][n_split][2] (chunk max, denominator)

    // ---- execution
    MlaPrecision precision = MlaPrecision::kAuto;
    bool allow_mma = true;                // false (or env STRATA_MLA_MMA=0) forces the scalar path
    bool bit_exact_per_query = false;     // chunking independent of n_tok, so one row of a batched call equals the one-token call bit for bit
    int n_split = 0;                      // 0 = automatic
    bool use_pdl = false;                 // launch with programmatic dependent launch (sm_90+, graph capturable)
    void* workspace = nullptr;            // used for part / pmd when they are null
    size_t workspace_bytes = 0;
};

struct MlaLatentPlan {
    int n_split = 1;
    int split_len = 0;                    // keys per chunk (multiple of 16)
    int variant = 0;                      // internal kernel id
    bool tensor_core = false;
    size_t part_floats = 0, pmd_floats = 0;
    size_t workspace_bytes = 0;           // bytes of workspace needed when part / pmd are not supplied (0 when n_split == 1 and direct)
    const char* name = "";
};

// Chooses chunking and kernel for the device the call will run on (the current device).  Returns cudaSuccess or cudaErrorInvalidValue.
cudaError_t mla_latent_plan(const MlaLatentArgs& a, MlaLatentPlan* plan);

// The chunk count the planner picks for a 512 + 64 geometry (callers that size their own scratch, like the Hy4 adapter, use it).
int mla_latent_suggest_splits(int n_head, int n_tok, int max_kv, MlaCacheType type, MlaPrecision precision, bool bit_exact_per_query);

// Full attention: partial kernel + merge (for n_split == 1 the partial kernel writes the final result directly).  `out` required.
cudaError_t mla_latent_attn(const MlaLatentArgs& a, cudaStream_t stream);

// Only the split-K partials into a.part / a.pmd (or the workspace), for callers that merge themselves.  Always writes the partial format,
// also for n_split == 1.
cudaError_t mla_latent_attn_partials(const MlaLatentArgs& a, cudaStream_t stream);

// Only the merge of existing partials (n_split taken from the plan of `a`).
cudaError_t mla_latent_attn_merge(const MlaLatentArgs& a, cudaStream_t stream);

}  // namespace strata::kernels
