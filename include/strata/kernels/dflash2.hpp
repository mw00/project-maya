// include/strata/kernels/dflash2.hpp - the small kernels of the DFlash2 drafter (core/dflash2.hpp).
//
// The drafter's matrices run through the engine's multi-column MMVQ (native_q8_0_mmvq); what is here is everything between
// them: the grouped dynamic 2-tap convolution, the per-head RMS norm + rotary rotation, the windowed non-causal attention over a
// K/V ring, the top-16 selection over the head's logits and the selector's left-to-right walk.  All launches are asynchronous on
// the given stream, allocate nothing and are graph-capturable.  Layouts are row-major f32 unless noted.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr int kDf2Rows = 8;            ///< block rows (the anchor + 7 masks) and the most context rows one update takes
constexpr int kDf2Kv = 8;              ///< Flash-Next K/V heads
constexpr int kDf2Gqa = 4;             ///< Flash-Next query heads per K/V head
constexpr int kDf2Hd = 128;            ///< head dim
constexpr int kDf2Chunk = 128;         ///< keys per attention block
constexpr int kDf2MaxChunks = 17;      ///< ceil((2047 context keys + 8 block keys) / kDf2Chunk)
constexpr int kDf2PartChunks = 33;     ///< SYCL: the attention partials hold up to 33 chunks of 64 keys (part: kDf2PartChunks x 8 x 32 x 130 floats)
constexpr int kDf2TopK = 16;
constexpr int kDf2TopBlocks = 64;      ///< partial top-k blocks per row (a block holds at most 4096 logits)

/// out[b][c] = sum_{o < 2, b - o >= 0} (base[o][c] + dyn[b * dyn_stride + o * groups + c / group]) * x[(b - o) * H + c]  (+ resid[b][c] when
/// resid != null; out may equal resid).  x is [rows][H]; base is [2][H]; `dyn` points at this convolution's [2][groups] slice of row 0.
void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H,
              int group, void* stream);

/// table[r][0][i], table[r][1][i] = cos, sin of pos[r] * theta^(-2 i / 128) for i < 64 (the angle reduced in double first, so a large
/// position keeps its precision under fast math).  table: [rows][2][64].
void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream);

/// Per (row, head): out = rope(rmsnorm(in) * gamma).  `in` rows are `in_stride` floats apart (heads * 128 contiguous per row).  The
/// rotation is the neox/rotate_half one over the whole head dim with row r's entry of `rope_table` (null: the norm only).  The result of row r goes to
/// out + slot(r) * heads * 128 with slot(r) = (slot_mod > 0 ? pos[r] % slot_mod : r).  `rope` false: the norm only.
void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod,
                   int rows, int heads, float eps, void* stream);

/// out[slot(r)][c] = in[r][c], slot as above (the value half of the ring write).
void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream);

/// Eight block rows attend over a head-major KV ring [kv_heads][ring_slots][128] and the block's own
/// keys and values [8][kv_heads][128]. Row i sees context j when anchor + i - j < window; `causal` masks later block keys on CUDA/HIP.
/// Four contiguous query heads share each tile. Partials are [kDf2MaxChunks][q_heads / 4][32][130].
/// q and the planar-quantized output both have row width q_heads * 128.
void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream, const int64_t* tag = nullptr, const int32_t* epoch = nullptr, bool causal = false);
/// Flash-Next geometry (also used by the SYCL backend; SYCL rejects causal mode).
void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag = nullptr, const int32_t* epoch = nullptr, bool causal = false);
/// True when the active device runs the CUDA sm_80+ BF16 TC attention path (so a BF16 KV ring is bit-exact and halves KV ring traffic).
bool df2_bf16_ring_supported();
/// Attention partial-chunk capacity required by df2_attention_bf16 (kDf2MaxChunks by default; 65 for kv_heads <= 4 or 33 for kv_heads > 4 when STRATA_DF2_ATTN_SPLIT=1 on CUDA sm_80+).
int df2_attn_part_chunks(int kv_heads);
/// BF16 KV ring variant of df2_attention (kring/vring hold uint16_t bf16 bits [kv_heads][ring_slots][128]; kblk/vblk stay float).
/// `max_chunks` is the caller-allocated chunk capacity of `part` (default kDf2MaxChunks; pass df2_attn_part_chunks(kv_heads) to enable STRATA_DF2_ATTN_SPLIT=1).
void df2_attention_bf16(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                        int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                        const int64_t* tag = nullptr, const int32_t* epoch = nullptr, bool causal = false, int max_chunks = kDf2MaxChunks);

/// The Q8 GEMM the drafter's matrices run on.  A weight matrix is TILED (see the layout note in dflash2.cu; df2_q8_tile makes it from GGUF Q8_0 blocks):
/// the int8 plane at `w` (n_out * n_in bytes) then the fp16 scale plane.  Activations are planar (df2_quant_rows and the fused quantizers below):
/// xq is int8 [col][n_in] (8 columns of n_in bytes), xd float [col][n_in / 32].  Up to 3 matrices that share the input run in one launch; y (matrix i)
/// is [ncols][n_out].  n_in a multiple of 512, n_out of 16, ncols 1..8 (the other columns of xq are read and dropped).
/// Bench only: pick a GEMM kernel variant (0 = the default).
/// df2_rope_table with the inverse frequencies computed once (df2_rope_inv: the same double-precision pow per i), so a round pays no pow: the same table, bitwise.
void df2_rope_inv(float theta, double* inv, void* stream);
void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream);
/// Fill pos[i] = pos0 + i for i in 0..rows-1 on the device (async batched context updates without host sync).
void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream);
/// The same table computed on the host (double precision, bitwise the CUDA kernel up to sincosf): table [rows][2][64].  The SYCL port uses this one: a kernel with FP64 operations on an Arc Alchemist (IGC DP emulation) slows every later kernel of the process by 2x or more, so the drafter has no device FP64.
void df2_rope_table_cpu(const int32_t* pos, int rows, float theta, float* table);
void df2_gemm_variant(int v);
/// Bench only: attention variants (bit 0 skips Q K^T, bit 1 skips P V).
void df2_attention_variant(int v);
/// Bench only (SYCL): keys per attention work-group, 64 or 128 (0 = the default).
void df2_attention_chunk(int ck);
/// q4: the weights are the Q4_0 nibble plane (n_out * n_in / 2 bytes, see gemm4_kernel in dflash2.cu) then the fp16 scale plane (df2_q4_tile); all matrices of a launch share the format.
/// prefer_tc: on CUDA sm_80+, run ncols <= 8 through the INT8 Tensor Core path (gemm_tc_kernel) so results are bitwise identical to ncols > 8 (gemm_batch_tc_kernel) across prefill, decode, and ring rebuild.
struct Df2Mat { const void* w; float* y; int n_out; bool q4 = false; };
void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream, bool prefer_tc = false);
/// Planar quantization of rows x[ncols][K].
void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream);
/// RMS norm (weights gamma) of `rows` rows of N, written to xn (optional) and quantized.
void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream);
/// df2_conv without residual, then quantized.
void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream, int block_len = 0);
/// silu(gate) * up of `rows` rows of I, quantized.
void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream);
/// GGUF Q8_0 blocks (34 bytes) of a matrix with rows of n_in -> the tiled qs plane and the tiled d plane (count = rows * n_in / 32 blocks).
void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream);
/// ggml Q4_0 blocks (18 bytes) of a matrix with rows of n_in -> the tiled nibble plane (n_out * n_in / 2 bytes) and the tiled d plane (Df2Mat::q4).
void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream);

/// h += conv(x) (the finish convolution with the residual), then the RMS norm of the new h (weights gamma) -> xn (optional) and the planar quantization.
/// rows <= 8, H <= 3072 (H a multiple of 32).
void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream, int block_len = 0);
/// The block's q (q_heads x 128) and k (k_heads x 128) per row: RMS norm and rope with the table of the block's positions -> qo, ko (row-major).
void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream);
/// The context update's write: K (norm + rope) and V of `rows` rows into the head-major rings at slot pos[r] % slots.  With `tag` (int64 per slot) the slot is
/// stamped (*epoch << 32 | pos) and the attention (same tag / epoch) ignores a slot whose stamp is not the position it expects.
void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag = nullptr, const int32_t* epoch = nullptr);
/// BF16 ring variant of df2_kv_ring (writes round-to-nearest-even bf16 bits matching attn_part_tc_kernel bit-for-bit).
void df2_kv_ring_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows,
                      int heads, float eps, void* stream, int64_t* tag = nullptr, const int32_t* epoch = nullptr);

/// Device descriptor for one drafter layer in df2_record_kv_all (stored in device memory to keep zero kernel stack spills).
struct Df2KvLayerDesc {
    const void* kq;
    const void* kd;       ///< fp16 scale plane (__half* on CUDA)
    const void* vq;
    const void* vd;       ///< fp16 scale plane (__half* on CUDA)
    const float* k_norm;
    void* kring;          ///< uint16_t* (BF16 ring) or float* (F32 ring)
    void* vring;          ///< uint16_t* (BF16 ring) or float* (F32 ring)
    float* kc_scratch;    ///< [kDf2Rows][heads * kDf2Hd]
    float* vc_scratch;    ///< [kDf2Rows][heads * kDf2Hd]
};
/// True when opt-in STRATA_DF2_KV_FUSE=1 is active and the current CUDA device supports sm_80+ all-layer fused record_kv.
bool df2_kv_fuse_supported();
/// Opt-in all-layer fused INT8 TC K/V projection + K-norm/RoPE/ring write (2 launches across all n_layers, 0-ULP bitwise
/// identical to per-layer df2_gemm(..., prefer_tc=true) + df2_kv_ring[_bf16]). `layers` is a device array of n_layers descriptors.
void df2_record_kv_all(const Df2KvLayerDesc* layers, int n_layers, int heads, const void* xq, const float* xd,
                       const int32_t* pos, const float* table, int slots, int n_in, int ncols, float eps,
                       bool q4, bool ring_bf16, void* stream, int64_t* tag = nullptr, const int32_t* epoch = nullptr);

/// Top-16 per row of logits [rows][n] (value-descending; ties to the lower index).  idx_map (optional) maps a column to a token id.
/// scratch: rows * kDf2TopBlocks * 16 * 2 words.  Outputs val[rows][16] and tok[rows][16].  n <= 4096 * kDf2TopBlocks.
void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream);

/// The candidate selector's walk: for row i = 0..rows-1 the 16 candidates' scores are unary[i][j] + dot(succ[tok[i][j]],
/// pred[prev] * hp[i]) over `rank` values (codebooks are bf16 rows of `rank`), the pick is the argmax, prev = the pick.  Writes
/// out_tok[i] and out_prob[i] (the softmax probability of the pick among the 16).  `prev0` is read from *anchor_tok on the device.
/// `cb_q4`: the codebooks are ggml Q4_0 rows in block order (rank / 32 blocks of 18 bytes a row: fp16 d, 16 bytes, value i in the low nibble of byte i,
/// value i + 16 in the high nibble; NOT tiled like the matrices), dequantized to fp32 ((q - 8) * d) before the same dot; default: bf16 rows.
void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4 = false);
void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, float* pair_scratch);

/// The verify window's tap: out[r][d] = mean over the hc streams c of (R[r][c][d] + bo[r][d] * 2 * sigmoid(inject[r][c] / hc)) - the layer output with
/// its pending FFN write (gr_write) applied, averaged over the streams.  R rows are `R_stride` floats apart, bo rows `bo_stride`, inject rows
/// `inj_stride`, out rows `out_stride`.
void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream);

/// out[r][:n_embd] = the mean of the hc streams of row r of R ([rows][hc][n_embd]) written to out + r * out_stride (a tap slot).
void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream);
/// Strided prompt landmark tap: out[r][:n_embd] = mean over hc of R[r * stride], r = 0..rows-1.
void df2_tap_rows_strided(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, int stride, void* stream);
/// Write BF16 K/V rows into a linear long-range KV pool [heads][pool_cap][128] at slot_ids[r] and record pos_to_slot[pos[r]] = slot.
void df2_kv_pool_write_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const int32_t* slot_ids,
                            const float* table, uint16_t* kpool, uint16_t* vpool, int pool_cap, int rows, int heads, float eps,
                            int32_t* pos_to_slot, int pos_map_cap, void* stream);
/// Dual BF16 KV write: writes local ring [heads][ring_slots][128] AND mirrors into long pool [heads][pool_cap][128] at (*long_slot0 + r) % pool_cap.
void df2_kv_ring_bf16_dual(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                           uint16_t* kring, uint16_t* vring, int ring_slots,
                           uint16_t* kpool, uint16_t* vpool, int pool_cap, const int32_t* long_slot0,
                           int32_t* pos_to_slot, int pos_map_cap,
                           int rows, int heads, float eps, void* stream, int64_t* tag = nullptr, const int32_t* epoch = nullptr);
/// Build deduplicated long-range landmark slot list from target QSA layer-39 sel_ids (<= max_long <= 1024 slots).
void df2_build_sparse_slots(const int32_t* qsa_sel_row, int sel_cap, const int32_t* pos_to_slot, int pos_map_cap,
                            const int32_t* anchor_pos, int local_keep, int max_long, int stride,
                            int32_t* out_slots, int32_t* out_nlong, void* stream);
void df2_gather_rope_sparse_kv(uint16_t* const* kpool_ptrs, uint16_t* const* vpool_ptrs, int pool_cap,
                               const int32_t* sparse_slots, const int32_t* n_long_ptr,
                               const int32_t* anchor_pos, int local_keep, int max_long,
                               const double* rope_inv, uint16_t* ksparse_all, uint16_t* vsparse_all,
                               int n_layers, int kv_heads, void* stream);
/// R9700 QSA-sparse BF16 WMMA attention: attends over n_long QSA-selected long-range keys + n_local recent ring keys + n_draft_kv Eagle-3 drafted keys + 8 block keys (<= 2063 total).
void df2_attention_bf16_sparse(const float* q, const uint16_t* kring, const uint16_t* vring,
                               const uint16_t* kpool, const uint16_t* vpool, int pool_cap,
                               const int32_t* sparse_slots, const int32_t* n_long_ptr, int local_keep,
                               const float* kdraft, const float* vdraft, const int32_t* n_draft_kv_ptr,
                               const float* kblk, const float* vblk, const int32_t* anchor_pos,
                               int ring_slots, int window, int q_heads, int kv_heads,
                               float* part, void* xq, float* xd, void* stream,
                               const int64_t* tag = nullptr, const int32_t* epoch = nullptr, bool causal = false, int n_branches = 1);
void df2_gather_2br_rows(const float* fn, int n_prefix, int m, int N, float* out, void* stream);
void df2_mtp_qsa_sparse_ids(int32_t* steps, int n, const int32_t* qsa_sel_row, int sel_cap,
                            int max_sparse, int local_win, int32_t* ids, int64_t ids_stride,
                            const int32_t* floor_cell, void* stream);
/// Eagle-3 helper: gather + quantize up to 4 rows of fn starting at *src_row0 (count = *n_prefix) for eagle_proj GEMM.
void df2_eagle_gather_quant(const float* fn, const int32_t* src_row0_ptr, const int32_t* n_prefix_ptr, int N,
                            void* xq, float* xd, void* stream);
/// Eagle-3 helper: inject h[r] += feat[r] for r < *n_prefix_ptr.
void df2_eagle_inject(float* h, const float* feat, const int32_t* n_prefix_ptr, int N, void* stream);
/// Fill pos[r] = pos0 + r * stride and slot_ids[r] = (slot0 + r) % pool_cap.
void df2_iota_pos_strided(int32_t* pos, int32_t* slot_ids, int32_t pos0, int stride, int32_t slot0, int pool_cap, int rows, void* stream);

/// R9700 Tree16 Bayes-optimal DFlash2 tree selector (T <= 16, rows in [1, 14]).
/// Provably maximizes E[C] = 1 + sum_{u=1..N-1} reach(u) over 1-block (wide) or 2-block chained (deep+forked) DFlash2 candidates.
void df2_select_tree16(const float* hp, const float* unary, const int32_t* tok,
                       const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows, int max_nodes,
                       const int32_t* anchor_tok, int32_t* out_tok, int32_t* out_parent,
                       int32_t* out_depth, uint32_t* out_anc, float* out_reach,
                       void* stream, bool q4_cb = false, const float* log_z_tail = nullptr);

}  // namespace strata::kernels
