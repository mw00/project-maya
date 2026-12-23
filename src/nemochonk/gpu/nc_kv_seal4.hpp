// Project Maya - nemochonk
//
// Seal4 Block-16 4-bit KV codec & fused MQA/GQA sparse attention (sm_70-safe, CUDA/HIP).
// Layout is bit-identical to Strata's core SealBlock4 format:
//   - per 16-token x 128-dim half-block: sign-rotated FWHT-128, 4-bit per-channel block mean
//     (FP16 mean_scale + 64B packed q4 mean), per-token FP16 residual RMS scale, 4-bit Lloyd-Max
//     codes of the normalized residuals (1136 B per block = 142 B/tok per pool at hd=256, nkv=1,
//     284 B/tok for K+V together).
//   - positions [0, 128) exact FP16 sink; last 256 positions exact FP16 ring; sealed blocks lag
//     the newest token by >= 32 so speculative rollbacks never touch a sealed block.
//   - Optional host-RAM streaming mirror using a direct modulo VRAM ring (no page table needed).
#pragma once

#include <cstddef>
#include <cstdint>

namespace nc {

inline constexpr int kSealBlockToks = 16;
inline constexpr int kSealSinkToks  = 128;
inline constexpr int kSealRingToks  = 256;
inline constexpr int kSealLagToks   = 32;
inline constexpr int kSealMaxSlots  = 64;

struct alignas(16) SealBlock4 {
    uint16_t mean_scale_f16;
    uint16_t pad0;
    uint8_t  mean_q4[64];
    uint16_t tok_std_f16[16];
    uint8_t  codes[16 * 64];
    uint8_t  pad1[12];
};
static_assert(sizeof(SealBlock4) == 1136, "SealBlock4 size must be 1136 bytes");

// Bytes per pool (K or V) per token for nkv KV heads of dim hd (multiple of 128).
inline constexpr size_t seal4_per_tok_bytes(int nkv, int hd) {
    return (size_t) nkv * (size_t) (hd / 128) * (sizeof(SealBlock4) / (size_t) kSealBlockToks);
}

// Bytes for `n_blocks` 16-token blocks of ONE pool (K or V).
inline constexpr size_t seal4_pool_bytes(int64_t n_blocks, int nkv, int hd) {
    return (size_t) n_blocks * (size_t) nkv * (size_t) (hd / 128) * sizeof(SealBlock4);
}

// Exact number of 16-token blocks needed to hold `n_tokens`.
inline constexpr int64_t seal4_blocks_for(int64_t n_tokens) {
    return (n_tokens <= 0) ? 0 : ((n_tokens + kSealBlockToks - 1) / kSealBlockToks);
}

// Fixed per-layer per-slot auxiliary FP16 sink (128 tok) + ring (256 tok) + sealed_until scalar.
inline constexpr size_t seal4_aux_bytes(int nkv, int hd) {
    const size_t sink_one = ((size_t) kSealSinkToks * (size_t) nkv * (size_t) hd * 2u + 15u) & ~size_t(15u);
    const size_t ring_one = ((size_t) kSealRingToks * (size_t) nkv * (size_t) hd * 2u + 15u) & ~size_t(15u);
    return 2u * sink_one + 2u * ring_one + 16u;
}

struct Seal4State {
    uint8_t *  k_seal       = nullptr;  // VRAM pool: ring_blocks (streamed) or max_blocks (resident)
    uint8_t *  v_seal       = nullptr;
    uint8_t *  host_k_seal  = nullptr;  // Pinned device-mapped host mirror (nullptr when fully resident)
    uint8_t *  host_v_seal  = nullptr;
    uint16_t * k_sink       = nullptr;  // [128][nkv][hd] FP16 in VRAM
    uint16_t * v_sink       = nullptr;
    uint16_t * k_ring       = nullptr;  // [256][nkv][hd] FP16 in VRAM
    uint16_t * v_ring       = nullptr;
    int32_t *  sealed_until = nullptr;  // [1] device scalar, multiple of 16, >= 128
    int64_t    ring_blocks  = 0;        // 0 = fully resident; >0 = VRAM ring capacity in 16-tok blocks
};

// Multi-slot descriptor passed by value to batched step_batch() kernels.
// Supports up to kSealMaxSlots concurrent sequences in ONE launch.
struct Seal4SlotTab {
    int             n_slots = 0;
    uint8_t *       k_seal[kSealMaxSlots];
    uint8_t *       v_seal[kSealMaxSlots];
    uint8_t *       host_k_seal[kSealMaxSlots];
    uint8_t *       host_v_seal[kSealMaxSlots];
    uint16_t *      k_sink[kSealMaxSlots];
    uint16_t *      v_sink[kSealMaxSlots];
    uint16_t *      k_ring[kSealMaxSlots];
    uint16_t *      v_ring[kSealMaxSlots];
    int32_t *       sealed_until[kSealMaxSlots];
    int64_t         ring_blocks[kSealMaxSlots];
    int64_t         pos[kSealMaxSlots];  // sequence position of row t (for append & attention n_vis = pos+1)
    // Several rows of one sequence next to each other (a token and its drafts, 16 at most: the seal lag keeps every
    // block a dropped draft could be in unsealed): how many of them follow row t. 0: a plain step.
    int32_t         more[kSealMaxSlots];
    int32_t         sealed_prev[kSealMaxSlots];  // written by the append: *sealed_until before it
};

// Carve sink/ring/sealed_until from `aux_base` (must be 16B-aligned and >= seal4_aux_bytes(nkv, hd)).
void seal4_assign_aux(Seal4State & out, uint8_t * k_pool, uint8_t * v_pool,
                      uint8_t * host_k_pool, uint8_t * host_v_pool,
                      void * aux_base, int nkv, int hd, int64_t ring_blocks);

// Async state control on `stream`.
void seal4_reset(const Seal4State & st, void * stream);
void seal4_set_sealed_until(const Seal4State & st, int32_t value, void * stream);
void seal4_rewind_host(const Seal4State & st, int64_t pos, void * stream);
int32_t seal4_sealed_until_sync(const Seal4State & st);

// Prefill append: N tokens at host-known pos0..pos0+N-1.
void seal4_append_host(const Seal4State & st, const float * k, const float * v,
                       int N, int64_t pos0, int nkv, int hd, void * stream);

// Graph-safe decode / verify-window append: N <= 16 tokens starting at *d_pos0 (or pos0_imm if d_pos0 == nullptr).
void seal4_append_dev(const Seal4State & st, const float * k, const float * v,
                      int N, int64_t pos0_imm, const int64_t * d_pos0, int nkv, int hd, void * stream);

// Multi-slot batched append: 1 token per slot across `tab.n_slots` slots in 3 launches total.
void seal4_append_slots(const Seal4SlotTab & tab, const float * k, const float * v,
                        int nkv, int hd, void * stream);

// Graph-safe multi-slot batched append: reads Seal4SlotTab from device memory `tab_d`.
void seal4_append_slots_dev(Seal4SlotTab * tab_d, int n_slots, const float * k, const float * v,
                            int nkv, int hd, void * stream);

// After an append whose row `row` began several rows of one sequence, of which only the first `keep` stay: takes back
// the sealing the dropped rows caused (the FP16 ring still has those tokens). tabs: one table per layer.
void seal4_cut_slots_dev(const Seal4SlotTab * tabs, int n_layers, int row, int keep, void * stream);

// How many blocks share one row of attention. Each walks its part of the 2048 tokens one after another, so a decode step
// with its few rows waits for memory and not for the cores: on a V100, 77K tokens deep, 64 blocks a row take 45-58 us a
// layer for 1-5 rows and 8 blocks 320-500 us. One number for every step size, so that a row's result does not depend on
// the rows beside it. Prompt chunks have rows enough: 8. MAYA_NC_SEAL4_SPLITS sets both. Less if `part_floats` is short.
inline constexpr int    kSealStepRows   = 16;
inline constexpr int    kSealStepSplits = 64;
inline constexpr size_t kSealPartFloats = 258u;
int seal4_splits(int rows, int nh, size_t part_floats);

// Fused Seal4 MQA/GQA sparse/dense attention for hd == 256, nkv == 1 (NemoChonk geometry).
// `sel_ids`: [T, topk] when do_sel == true, else nullptr (attends [0, pos0 + t + 1)).
// `scratch`: required when n_splits > 1, size >= T * nh * n_splits * 258 floats.
// `n_splits`: from seal4_splits(); <= 1 writes directly to `out`; > 1 writes partials to `scratch` and launches merge.
void seal4_attn_256(const Seal4State & st, const float * q_all, const int32_t * sel_ids,
                    int T, int nh, int nkv, int topk, float attn_scale,
                    int64_t pos0_imm, const int64_t * d_pos0, int pos_offset,
                    bool do_sel, int n_splits, float * scratch, float * out, void * stream);

// Multi-slot batched Seal4 attention: `tab.n_slots` rows, each attending its own slot's KV cache.
// `sel_ids`: [n_slots, topk] (or nullptr per-slot when pos+1 <= topk).
void seal4_attn_256_slots(const Seal4SlotTab & tab, const float * q_all, const int32_t * sel_ids,
                          int nh, int nkv, int topk, float attn_scale,
                          int n_splits, float * scratch, float * out, void * stream);

// Graph-safe multi-slot batched Seal4 attention: reads Seal4SlotTab from device memory `tab_d`.
void seal4_attn_256_slots_dev(const Seal4SlotTab * tab_d, int n_slots, const float * q_all, const int32_t * sel_ids,
                              int nh, int nkv, int topk, float attn_scale,
                              int n_splits, float * scratch, float * out, void * stream);

// Dequantize a contiguous block range [blk_begin, blk_end) (for unit tests / verification).
void seal4_dequant_rows(const Seal4State & st, int64_t pos0, int64_t n_rows,
                        int nkv, int hd, float * k_out, float * v_out, void * stream);

}  // namespace nc
