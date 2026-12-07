// Project Maya - qwen4moe
//
// q4_dev_forward.h - the schedule of one GPU step (docs/qwen4moe/GPU_DESIGN.md 4.13) and what it runs on (G12):
//   - q4a_fb / q4_dev_fb: G12's own small device kernels for the kernel families whose packages have not landed yet
//     (G11 head and MTP) and the cell position table of the dense attention mask: correct, not fast. A backend's
//     q4_dev_ops object also implements q4_dev_fb (gpu/q4g_backend.cu); the schedule finds it by dynamic_cast. When a
//     package lands, the lead swaps the fallback calls of its family in q4_dev_forward.cpp for the package's
//     q4_dev_ops method and drops the op here.
//   - q4_fwd: the buffers and views of one device's step (made by q4_dev_backend.cpp), and q4_dev_forward_step().
// The routing of the experts (G7) and the QSA top-k (G8) run on the device: a step reads nothing back before its
// logits, and a decode step can be captured once and replayed (q4_dev_backend.cpp, design 6.3).
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - the qwen4exp graph. The code here is written for this
// engine.
#pragma once
#include "gpu/q4a_common.h"
#include "gpu/q4a_fast.h"
#include "gpu/q4a_head.h"
#include "q4_dev.h"
#include "q4_dev_step.h"
#include "q4_dev_weights.h"
#include <cstdint>
#include <unordered_map>
#include <vector>

class q4_expert_tiers;  // q4_dev_tiers.h
class q4_lane_async;    // q4_dev_lane.h
namespace q4 {
class thread_pool;
}

// Tensor parallel by heads (q4w_plan::head_tp): one device's part of the trunk's attention and gated DeltaNet layers -
// its heads' projections (the plan's heads_dev[dev]), its heads' state and K/V in the local layouts (q4_fwd::htp_sl,
// htp_kl: the layouts of the model with 1/n of the heads; the page numbers the first device's), and its step's
// buffers. The first device (entry 0) holds the rest of the step, the QSA indexer among it, and gathers the heads'
// outputs before o_proj / ssm_out.
struct q4_fwd_htp {
    int                            dev         = 0;
    const std::vector<q4w_layer> * views       = nullptr;  // [n_planned]: this device's heads of each trunk layer
    uint8_t *                      rec         = nullptr;  // the step record (entry 0: q4_fwd::rec)
    q4_step *                      batch_steps = nullptr;  // [n_slots] per-slot T=1 step headers (batched decode)
    uint8_t *                      state       = nullptr;  // [n_slots][htp_sl->slot_bytes]
    uint8_t *                      pages       = nullptr;  // [pages][htp_kl->page_bytes] (streaming: n_dev_pages)
    uint8_t *                      pages_host  = nullptr;  // KV streaming: page n_dev_pages + i at + i * page_bytes
    int32_t                        n_dev_pages = 0;
    uint8_t *                      kv_stage       = nullptr;  // KV streaming: a layer's region of a sequence's pages
    uint64_t                       kv_stage_bytes = 0;
    const int32_t *                stage_tab      = nullptr;
    const int32_t *                page_tab    = nullptr;  // (entry 0: q4_fwd::page_tab)
    int32_t *                      picked      = nullptr;  // [T_cap][n_top]: a QSA layer's picked pools (entry 0: none)
    int32_t *                      n_sel       = nullptr;  // [T_cap]: QSA selected pool count per token (GGUF HTP)
    int32_t *                      cell_pos    = nullptr;  // [n_slots][n_ctx][3]: dense mask positions (entry 0: q4_fwd::cell_pos)
    float *                        in          = nullptr;  // [T_cap][E]: the layer's input (entry 0: none, B_CUR)
    // [T_cap] rows of: q and gate, q, k, v, gate, partial slots, the heads' output; the GDN's qkvz, ba, conv output, beta, g, o, y
    float * qf = nullptr, * q = nullptr, * k = nullptr, * v = nullptr, * att = nullptr;
    float * gate = nullptr, * part = nullptr;
    float * qkvz = nullptr, * ba = nullptr, * gx = nullptr, * beta = nullptr, * g = nullptr, * o = nullptr;
    float * y    = nullptr;
    float * back = nullptr;  // on the first device: this device's outputs coming back
};

// Tensor parallel (q4w_options::tp): a further device's buffers for the rows of the split matrices it holds: the
// product's input copied over, its rows, and (on the layers' device) those rows coming back.
struct q4_fwd_tp {
    int     dev  = 0;
    float * x    = nullptr;  // on dev
    float * y    = nullptr;  // on dev
    float * back = nullptr;  // on the layers' device
};

// Expert parallel (q4w_options::ep_budget): a further device that computes the routed experts it holds. At an MoE
// layer the step gathers the input rows of the columns routed to its experts (compactly, expert by expert), copies
// them over, runs the products there while the layers' device computes the other experts, and scatters the results
// back into the slot rows the combine reads. Same bits as one device (the same kernels on the same rows).
struct q4_fwd_ep {
    int               dev   = 0;
    const q4w_views * views = nullptr;  // the plan's dev_ep[dev]
    std::unordered_map<const void *, const std::vector<uint8_t *> *> slots;  // a table there -> its experts' slots
    // on dev, [T_cap * k0] rows each: the inputs, gate/up rows, activations, results; the identity columns; the
    // grouped product's tiles and columns' experts ([4 * (T_cap * k0 + n_expert)])
    float *   x = nullptr, * gu = nullptr, * act = nullptr, * y = nullptr;
    int32_t * ident = nullptr, * grp = nullptr;
    // on the layers' device: the gathered inputs, the results back ([T_cap * k0] rows), the columns' slots
    float *   x0 = nullptr, * y0 = nullptr;
    int32_t * idx0 = nullptr;
    // GPU-planned MoE fast path (on dev): per-layer expert masks, routed sel/wts, dynamic planner scratch, [T_cap][E] partial sum
    std::vector<const uint8_t *> dev_mask;
    int32_t * sel = nullptr, * tok_in = nullptr, * slot_pos = nullptr, * meta = nullptr;
    float *   wts = nullptr, * y_loc = nullptr, * sh = nullptr;
};

// The fallback kernels (q4_dev_fb::fb). Each op reads the fields its comment names; T, n0 and slot come from the device
// record (seq), the grid is sized for seq.T_cap, so a captured step replays them (6.3).
enum : int32_t {
    q4fb_embed,        // y[t][s][:] = a[t][:]                          rows T, n = E, hc
    q4fb_hc_mix,       // y[t][i] = (1/hc) sum_s a[t][s][i]*sigmoid(b[t][s][i])   a = xn, b = gate; T, n = E, hc
    q4fb_hc_combine,   // y[t][s][i] = a[t][i]*(2*sigmoid(b[t][s])) + y[t][s][i]  a = blk, b = inject; T, n = E, hc
    q4fb_kv_write,     // K (a) and V (b) rows [T][nkv*hd] of cells n0.. into the pages (kv)
    q4fb_qsa_pool,     // the pools pool0 .. n_pools-1: mean of the raw keys (st: unfinished pool, a: kraw [T][idim]),
                       // RMSNorm (eps) * w, rotated with the record's pool rows, into the pages (kv)
    q4fb_qsa_keep,     // the raw keys (a) of the step's cells after the last complete pool into the state (st), and of
                       // every step cell into the whole-cell rows (ka, when its base is not null)
    q4fb_qsa_score,    // y[t][p] = sum_h max(q[t][h] . kpool[p], 0) * alpha for p < visible(t), -inf up to ldy
                       // a = qn [T][ih*idim]; n = ih (heads), kv.hd = idim
    q4fb_qsa_topk,     // out_i32[t][0..n_top): top n_top visible pools ascending (-1 padded) from a[T][lda] scores
    q4fb_attn,         // attention of T queries (a = q [T][nh*hd]) over the kept cells, times sigmoid(b) (the gate,
                       // ldb), into y [T][nh*hd]; idx: picked pools [T][n_top] (-1: none; nullptr: every visible cell)
    q4fb_moe_gather,   // y[s][:] = a[s / k0][:]                        rows T*k0, n = E
    q4fb_moe_combine,  // y[t] = sum_{j<k_il} a[t*k0+j]*w[t*k0+j] (+ b[t]*c[t])   n = E
    q4fb_ple_gate,     // y[r] = sigmoid(sgn(s)*sqrt(max(|s|, 1e-6))), s = (a[r] . b[r]) * alpha, rows T*hc, n = E
    q4fb_ple_gated,    // y[t][s][i] = a[t][i] * b[t*hc+s]
    q4fb_ple_conv,     // the dilated causal conv of a [T][D] over the history (st), silu; y (res) += c + conv
    q4fb_tap,          // y[t][i] = (sum_s a[t][s][i]) * alpha         T, n = E, hc (backend::tap_read)
    q4fb_mtp_cat,      // y[t][s][0:n] = a[t][:], y[t][s][n:2n] = b[t][s][:]   (MTP: [enorm(e); hnorm(h_s)]) T, n = E, hc
    q4fb_rows_gather,  // y[r][:] = a[idx[r] / k0][:]                   rows T, n (expert parallel: a device's columns)
    q4fb_rows_scatter, // y[idx[r]][:] = a[r][:]                        rows T, n (and their results back)
    q4fb_cols_put,     // y[r][k0 + i] = a[r][i] (ldy; a's rows lda apart, 0: n): tensor parallel's rows, rows T, n
    q4fb_kv_stage,     // KV streaming: words 0 .. n-1 from kv.k_off of the pages pool0 .. n_pools-1 of the slot into
                       // y (u32 words, page k at k * n): one layer's K, V and pooled keys staged in VRAM, T pages
    q4fb_steer,        // a steering direction w on rows y[T][n]: add (kern 1) y += alpha * w, or project y -= alpha *
                       // (y . w) * w (the dot summed in order: q4_steer.h steer_row's arithmetic), one thread a row
    q4fb_cell_pos,     // yi[slot][n0 + t][0..2] = the record's input positions (t, y, x) of input t; n_ctx: yi's cells
    q4fb_moe_x,        // y[s][:] = a[s / k0][:] (row s of the prefill's gathered FFN input, s a slot) T * k_il, n = E
    q4fb_moe_comb,     // y[t][:] = sum_j a[t * k0 + j][:] * wts[t][j] + b[t][:]    T, n = E, k_il slots
    q4fb_n_ops
};

struct q4a_fb {
    int32_t       op = 0;
    q4a_seq       seq{};                  // the step record on the device; T_cap sizes the grid
    int32_t       T = 0, n0 = 0, slot = 0, n = 0, hc = 1;
    const float * a = nullptr;  int32_t lda = 0;
    const float * b = nullptr;  int32_t ldb = 0;
    const float * c = nullptr;  int32_t ldc = 0;
    const float * d = nullptr;            // optional additive [T][E] partial sum (moe_combine CPU-lane fast path)
    const float * w = nullptr;            // norm weight (qsa_pool), routing weights (moe_combine), conv taps (ple_conv)
    float *       y = nullptr;  int32_t ldy = 0;
    float         alpha = 1.0f, eps = 0.0f;
    int32_t *     yi = nullptr;           // cell_pos: the cell position table [n_slots][n_ctx][3]
    int32_t       n_ctx = 0;
    int32_t       k0 = 0, k_il = 0;       // moe: experts per token, experts summed
    const float * wts = nullptr;          // moe_comb: the routing weights [T][lwt]
    int32_t       lwt = 0;
    int32_t       kp = 0, n_pools = 0, pool0 = 0, n_top = 0;  // qsa
    const int32_t * idx = nullptr;        // attn: picked pools [T][n_top]
    int32_t *       out_i32 = nullptr;    // qsa_topk: output picked pools [T][n_top]
    const float * rope = nullptr;  int32_t n_rot = 0;  // qsa_pool: the pool rows [n_pools - pool0][n_rot]
    int32_t       nh = 0, nkv = 0;        // attn: query heads, kv heads (hd: kv.hd)
    int32_t       kern = 0, dil = 0, hist = 0;  // ple_conv
    q4a_kv        kv{};                    // kv_write, qsa_pool, qsa_score, attn (pages, kp_off, k_off, v_off)
    q4a_state     st{};                    // qsa_pool / qsa_keep (the unfinished pool), ple_conv (the history)
    q4a_state     ka{};                    // qsa_keep: the whole-cell raw keys of this layer (base null: none kept)
    const q4_step * step = nullptr;        // optional device step header (for graph-safe n0/slot/n_pools/pool0)
    uint8_t *     snap_base   = nullptr;   // optional per-token snapshots [T-1] (ple_conv)
    uint64_t      snap_stride = 0u;
    uint32_t      snap_bf16   = 0u;
};

// Coarse KV split bucket for graph-stable FlashDecoding dispatch (T <= 8): keeps 1..2048 in a single bucket so
// multi-T speculative graphs capture once instead of re-capturing at every 64/128/256/512/1024 boundary.
inline int32_t q4_attn_ns_bucket(int32_t max_keep) {
    return max_keep <= 2048 ? 32 : 64;
}

class q4_dev_fb {
  public:
    virtual ~q4_dev_fb() = default;
    virtual void fb(const q4_launch & l, const q4a_fb & a) = 0;
    // the canonical GEMV only (no fast path) for the next mm calls: true while repeatable
    virtual void set_fast(bool on) = 0;
    // the prompt-sized mm (T > 8) may take the fast GEMM bodies (4.3) whatever its weight class: true while the
    // batched prompt path runs (the bodies themselves are opt-in, MAYA_Q4_GPU_GEMM=f16|mma). The decode GEMV stays
    // per class (set_fast)
    virtual void set_prompt_fast(bool on) { (void) on; }
    // the weight class of the next mm calls (q4fast_*), so that a backend may pick its fast path per class (the
    // precision of the activation codes, a path a class does not have); 0: no class
    virtual void set_fast_class(uint32_t cls) { (void) cls; }
    // the device scratch of the fast path's quantised inputs, taken once at creation (no allocation inside a step):
    // floats for T_cap columns of the widest input; an mm that needs more throws
    virtual void reserve_fast(int dev, uint64_t floats) {
        (void) dev;
        (void) floats;
    }

    // Fast GPU-planned MoE ops (CUDA sm_80+ fast mode; no-op defaults elsewhere).
    virtual bool moe_gpu_supported(int dev) const {
        (void) dev;
        return false;
    }
    virtual void moe_router(const q4_launch & l, const q4a_router & a) {
        (void) l;
        (void) a;
    }
    virtual void moe_plan(const q4_launch & l, const q4a_moe_plan & a) {
        (void) l;
        (void) a;
    }
    virtual void fitq_moe_dyn(const q4_launch & l, const q4a_fitq_moe_dyn & a) {
        (void) l;
        (void) a;
    }
    virtual void swiglu_dyn(const q4_launch & l, const float * gu, float * act, const int32_t * meta, int32_t n_ff,
                            int32_t max_rows) {
        (void) l;
        (void) gu;
        (void) act;
        (void) meta;
        (void) n_ff;
        (void) max_rows;
    }
    virtual void moe_accum_local(const q4_launch & l, const q4a_moe_accum & a) {
        (void) l;
        (void) a;
    }
    virtual void vec_add(const q4_launch & l, float * dst, const float * src, uint64_t n) {
        (void) l;
        (void) dst;
        (void) src;
        (void) n;
    }
    virtual void mtp_add_e(const q4_launch & l, float * res, const float * e_proj, int32_t T, int32_t hc, int32_t E) {
        (void) l; (void) res; (void) e_proj; (void) T; (void) hc; (void) E;
    }
    virtual bool tp_mb_init(uint64_t slot_bytes) {
        (void) slot_bytes;
        return false;
    }
    virtual void tp_mb_send(int ch, const q4a_tp_xfer & x) {
        (void) ch;
        (void) x;
    }
    virtual void tp_mb_recv(int ch, const q4a_tp_xfer & x) {
        (void) ch;
        (void) x;
    }
    virtual void tp_mb_xchg(const q4a_tp_xchg_req & x) {
        (void) x;
    }
    virtual bool hc_fast_supported(int dev) const {
        (void) dev;
        return false;
    }
    virtual void norm_bf16(const q4_launch & l, const q4a_norm & a) {
        (void) l;
        (void) a;
    }
    virtual void hc_combine_norm_bf16(const q4_launch & l, const float * blk, const float * inj, float * res,
                                      const q4a_norm & na, int32_t hc, const q4_wdesc * next_inj = nullptr,
                                      float * next_inj_out = nullptr, float next_inj_alpha = 0.0f,
                                      int32_t out_mode = 0) {
        (void) l; (void) blk; (void) inj; (void) res; (void) na; (void) hc;
        (void) next_inj; (void) next_inj_out; (void) next_inj_alpha; (void) out_mode;
    }
    virtual void mm_x_i8g128(const q4_launch & l, const q4a_mm & a) {
        (void) l; (void) a;
    }
    virtual void mm_x_i8g128_multi(const q4_launch & l, const q4a_mm * a, int n) {
        (void) l; (void) a; (void) n;
    }
    virtual void down_sh_swiglu_i8(const q4_launch & l, const q4a_mm & a) {
        (void) l; (void) a;
    }
    virtual void mm_pair_bf16(const q4_launch & l, const q4a_mm & a0, const q4a_mm & a1) {
        (void) l; (void) a0; (void) a1;
    }
    virtual void gdn_conv_prep_fast(const q4_launch & l, const q4a_gdn & a) {
        (void) l; (void) a;
    }
    virtual void gdn_conv_prep_dec(const q4_launch & l, const q4a_gdn & a) {
        (void) l; (void) a;
    }
    virtual void gdn_scan_out_dec(const q4_launch & l, const q4a_gdn & a) {
        (void) l; (void) a;
    }
    virtual void bf16_to_f32(const q4_launch & l, float * dst, const uint16_t * src, uint64_t n) {
        (void) l; (void) dst; (void) src; (void) n;
    }
    virtual void mm_x_bf16(const q4_launch & l, const q4a_mm & a) {
        (void) l;
        (void) a;
    }
    virtual void hc_up_mix(const q4_launch & l, const q4a_hc_up_mix & a) {
        (void) l;
        (void) a;
    }
    // Monotonic counter bumped whenever an internal device scratch buffer reallocates (graph cache invalidation).
    virtual uint64_t scratch_gen() const { return 0; }
    // Fast GPU top-10 of one logits row (bit-exact with q4k_draft_pick; used by MTP draft_p).
    virtual bool topk10_supported(int dev) const {
        (void) dev;
        return false;
    }
    virtual void topk10_row(const q4_launch & l, const float * logits, int32_t n, int32_t id_base, q4a_top * out) {
        (void) l;
        (void) logits;
        (void) n;
        (void) id_base;
        (void) out;
    }
    // Fast GPU multi-row greedy argmax + non-finite check (bit-exact with host check_row + greedy argmax).
    virtual bool argmax_supported(int dev) const {
        (void) dev;
        return false;
    }
    virtual void argmax_rows(const q4_launch & l, const float * logits, int32_t n_rows, int32_t ld, int32_t n,
                             int32_t id_base, q4a_argmax * out) {
        (void) l;
        (void) logits;
        (void) n_rows;
        (void) ld;
        (void) n;
        (void) id_base;
        (void) out;
    }
    // Pre-rotate + int8-quantize [T][K] activations into a dedicated buffer (captured inside static per-layer graphs).
    virtual bool fitq_rot_a8_supported(int dev) const {
        (void) dev;
        return false;
    }
    virtual void fitq_rot_a8(const q4_launch & l, const q4_wdesc & w, const float * x, int32_t ldx, int32_t T,
                             float * xq_buf) {
        (void) l;
        (void) w;
        (void) x;
        (void) ldx;
        (void) T;
        (void) xq_buf;
    }
    // Lightweight in-graph GPU->host completion flag write (allows host routing to overlap with trailing graph ops).
    virtual bool host_signal_supported(int dev) const {
        (void) dev;
        return false;
    }
    virtual void host_signal(const q4_launch & l, uint32_t * flag_dev, uint32_t val) {
        (void) l;
        (void) flag_dev;
        (void) val;
    }
};

// Per-layer static CUDA graph handles for hybrid CPU+GPU decode (T <= 8): captures every static non-MoE layer prefix
// independently of head/argmax flags, plus the final head+MTP tail graph, while keeping routed MoE dynamic.
struct q4_layer_graphs {
    std::vector<int> * pre          = nullptr;  // [n_layer] static prefix graphs (shared across n_out/argmax_only)
    int *              tail         = nullptr;  // final layer hc_combine + last_h + head + lm_head + argmax + mtp_block
    bool               capture_pre  = false;
    bool               capture_tail = false;
};

// The weight classes whose GEMV may take the fast path (q4_fwd::fast; G3's dp4a path, not bit-exact): each class is
// on by default only when the end-to-end check against the CPU reference (top-1, KL) passes with it.
enum : uint32_t {
    q4fast_head   = 1u << 0,  // the output head
    q4fast_shexp  = 1u << 1,  // the shared expert's gate, up and down
    q4fast_attn   = 1u << 2,  // attention q, k, v, o
    q4fast_gdn    = 1u << 3,  // GDN qkv(z), z, beta/alpha, out
    q4fast_router = 1u << 4,  // the router and the shared gate
    q4fast_hc     = 1u << 5,  // the HC down / inject projections
    q4fast_qsa    = 1u << 6,  // the QSA indexer projections
    q4fast_ple    = 1u << 7,  // the PLE key / value projections
    q4fast_mtp    = 1u << 8,  // the MTP block's eh_proj
    q4fast_experts = 1u << 9,  // the routed experts (the decode MoE's two passes, q4k_gemvf.h)
};
// On by default: every class but the GDN's, at prec 2 (the 16-bit activation codes, q4g_backend.cu prec2_). The
// reference is the CPU backend's canonical FP32 arithmetic (q4_real_gpu: MAYA_Q4_CPU_LANE=off), and on UD-IQ1_S with
// one token per step this set gives chat 0 flips / KL max 1.400e-3, code 0 / 1.204e-08, multilingual 0 / 3.528e-08,
// against 2.3e-11 .. 1.1e-11 for the canonical path itself; a V100 does 38.2 tok/s of decode against 23.0 canonical.
// The GDN's qkv(z), z, beta/alpha and out products do not clear that gate: with them fast (every other class too) the
// multilingual golden adds one top-1 flip, KL max 7.733e-3 and a worst logits row rel 1.237e-1 against 9.015e-05
// without them -- a gated delta net carries each step's rounding of its own inputs into the next, so they stay
// canonical (MAYA_Q4_GPU_FAST=<mask> is the per-class A/B: the leave-one-out over the ten classes points at bit 3
// alone, every other class's removal leaves the flip in place).
constexpr uint32_t q4_fast_default = q4fast_head | q4fast_shexp | q4fast_attn | q4fast_router | q4fast_hc |
                                     q4fast_qsa | q4fast_ple | q4fast_mtp | q4fast_experts;
// The prec2_ default: the same set. A class's activation codes at prec 2 are the 16-bit ones (q4f_plan); prec 1 is the
// int8 code and the per-class A/B of MAYA_Q4_GPU_FASTP2=<mask>.
constexpr uint32_t q4_fast_prec2_default = q4_fast_default;

// What one step runs on: the views, layouts and device buffers of device 0 (one device in step 1).
struct q4_fwd {
    q4_dev_ops *            ops = nullptr;
    q4_dev_fb *             fb  = nullptr;
    const q4::model *       m   = nullptr;
    const q4w_plan *        plan = nullptr;
    const q4_step_layout *  lay = nullptr;
    const q4_state_layout * sl  = nullptr;
    const q4_kv_layout *    kl  = nullptr;
    q4_launch               L;
    // Pipeline layer-split stage bounds (defaults cover the full trunk for 1-GPU / EP / TP)
    int32_t                 stage_il0   = 0;
    int32_t                 stage_il1   = -1;    // < 0: hp.n_layer
    bool                    stage_first = true;  // run embedding (q4fb_embed)
    bool                    stage_last  = true;  // run last_h, head, output, argmax, mtp_block
    int32_t                 T_cap = 0, n_ctx = 0, max_pages = 0, n_slots = 0;
    bool                    mtp = false;
    uint32_t                fast = 0;       // q4fast_* classes on the fast path (0: canonical/--repeatable)
    int32_t                 prefill = -1;   // batched prompt steps (4.7): -1 = with f.fast, 0 / 1 forced
    // the refusal direction (--ablate, q4_steer.h; q4_dev_backend.cpp set_steer): with `ablate` the trunk's two
    // residual writes of every layer whose abl_scale is not 0 (the attention / GDN output, the MoE output, in B_BLK
    // before the combine reads them) become y -= abl_scale[l] * (y . dir_l) * dir_l (q4_dev_ops::steer), dir_l the
    // device row abl_dir + l * n_embd. A prompt chunk, a decode step and a verify window project each row the same
    // way (q4k_steer's dot depends on n_embd only); the MTP block (a drafter) never projects, the trunk that checks its
    // drafts does. Without `ablate` (or with every scale 0) the step queues exactly the kernels it queues without a
    // direction. Under MAYA_ABLATE_CAPTURE (q4_ablate_capture.h) an ablating step reads the plain writes (or the
    // streams' means) out to the host instead and projects nothing; such a step runs eagerly.
    bool                    ablate = false;
    const float *           abl_dir = nullptr;      // device [n_layer][n_embd] unit rows (nullptr: none loaded)
    std::vector<float>      abl_scale;              // host [n_layer]: a launch argument (0: the layer is not projected)
    bool                    host_sel = false;  // a step reads its expert selection back to the host
    bool                    moe_gpu = false;   // on-device MoE routing + tile planner (all experts in VRAM)
    bool                    tp_mb = false;     // 2-GPU zero-copy mapped pinned host TP mailbox
    uint64_t                tp_mb_slot = 0;    // bytes per mailbox slot
    q4_expert_tiers *       tiers = nullptr;  // the experts' RAM and drive tiers and the routing counts (or none)
    // GPU-planned MoE scratch on device 0 (allocated when moe_gpu is true)
    std::vector<const uint8_t *> moe_mask;  // [n_planned] per-layer device-0 expert residency mask ([ne] bytes)
    int32_t *               moe_tok_in     = nullptr;
    int32_t *               moe_slot_pos   = nullptr;
    int32_t *               moe_meta       = nullptr;
    int32_t *               moe_counts     = nullptr;  // optional [n_planned * ne] device atomic routing counts
    size_t                  moe_counts_ne  = 0;
    size_t                  moe_counts_n   = 0;
    // device memory
    uint8_t *       rec = nullptr;        // the step record on the device
    uint8_t *       state = nullptr;      // [n_slots] state blocks of sl->slot_bytes
    uint8_t *       win = nullptr;        // verify-window snapshots [win_cap - 1] blocks of sl->slot_bytes
    uint8_t *       pages = nullptr;
    uint8_t *       pages_host  = nullptr;  // KV streaming: the pages from n_dev_pages up (q4_kv_pages)
    int32_t         n_dev_pages = 0;
    const int32_t * page_tab = nullptr;   // [n_slots][max_pages]
    int32_t *       dev_i32 = nullptr;    // [q4_dev_forward_ints]: expert columns, picked pools, counts
    int32_t *       cell_pos = nullptr;   // [n_slots][n_ctx][3]: t, y, x of every cell (the dense attention mask)
    float *         dev_f32 = nullptr;    // [T_cap * k0]: routing weights
    int32_t *       dev_grp = nullptr;    // [4 * (T_cap * k0 + n_expert)]: a grouped FITQ product's tiles, columns' experts
    std::vector<q4_fwd_ep> ep;            // expert parallel: the further devices (empty: none)
    std::vector<q4_fwd_tp> tp;            // tensor parallel: per device (index = device; entry 0 unused)
    std::vector<q4_fwd_htp> htp;          // tensor parallel by heads: per device (empty: the heads not split)
    // steering this step (q4_backend.h steer_table): [0] the control vector, after every layer's FFN write on every
    // residual stream; [1] the refusal direction, out of each of a layer's two writes. dir: [n_layer][E] on the
    // device; scale: per layer (0: not steered); on: this call runs with it
    struct steer_ref {
        const float *              dir   = nullptr;
        const std::vector<float> * scale = nullptr;
        bool                       add   = false;
        bool                       on    = false;
    } steer[2];
    // pinned host memory for the MoE routing's round trip on the first device: the router's rows come back into its
    // first pin_probs bytes, and a layer's tables go out from the rest (a bump area, reset after the router's rows
    // are read: every copy out of it queued before has run by then). Null: pageable copies (synchronous)
    uint8_t *       pin       = nullptr;
    uint64_t        pin_probs = 0, pin_bytes = 0;
    const q4_state_layout * htp_sl = nullptr;  // their local state layout (GDN conv / ssm of the trunk)
    const q4_kv_layout *    htp_kl = nullptr;  // their local K/V page layout (the trunk's attention layers)
    // KV streaming: a prompt step (T > 1) reads one attention layer's K/V region of every page from here (staged once
    // a layer and step) instead of through PCIe per query; stage_tab: [n_slots][max_pages], page k -> k
    uint8_t *       kv_stage         = nullptr;
    uint64_t        kv_stage_bytes   = 0;
    const int32_t * stage_tab        = nullptr;
    bool            kv_slot_has_host = false;  // true iff the active slot has at least one KV page in host RAM
    float *         logits = nullptr;     // [64][n_vocab]
    // the raw indexer keys of every cell (docs/qwen4moe/STATE.md section 2): per QSA layer [n_ctx][idim] of the KV
    // type, per slot. The state block holds the unfinished pool only; a state record holds every cell and a cut
    // into an already pooled block re-pools it from these rows (q4_dev_backend.cpp).
    uint8_t *             kraw = nullptr;   // a slot's rows at kraw + slot*kraw_slot + kraw_off[layer]
    uint64_t              kraw_slot = 0;
    std::vector<uint64_t> kraw_off;         // per layer (n_layer_all entries; q4_none elsewhere)
    std::vector<float *> buf;              // named scratch, see q4_dev_forward.cpp (q4fwd_buf)
    // symmetric full-duplex 2-GPU TP2 (dev 1 mirrors trunk residual/HC/out/PLE scratch & weights)
    bool                 sym_ok    = false;
    const q4w_views *    sym_views = nullptr;
    std::vector<float *> sym_buf;
    // in-pass speculative verify state snapshots [0 .. spec_snap_max - 2] (for zero-replay seq_cut)
    bool                   spec_snap_on          = false;
    bool                   spec_snap_bf16        = false;
    int32_t                spec_snap_max         = 0;
    uint8_t *              spec_snap_main        = nullptr;  // [K][sl->slot_bytes] (non-HTP)
    uint8_t *              spec_snap_ple0        = nullptr;  // [K][ple_bytes] (HTP dev 0)
    uint64_t               spec_snap_ple0_stride = 0;
    std::vector<uint8_t *> spec_snap_htp;                    // [d] -> [K][htp_sl->slot_bytes] (HTP dev d)
    float *                spec_snap_last_h      = nullptr;  // [K][hc_dim] (dev 0)
    // inline prefill n-1 restore-point slot (single-step T prefill saves T-1 state directly without T=1 tail split)
    uint8_t *              prefill_snap_rp       = nullptr;
    // MTP GPU draft_pick output buffers ([20] on dev 0, [10] on dev 1)
    q4a_top *              draft_top[2]          = { nullptr, nullptr };
    // GPU greedy verify argmax output buffers ([2 * out_cap] on dev 0, [out_cap] on dev 1)
    bool                   argmax_only           = false;
    bool                   argmax_tp2            = false;
    q4a_argmax *           argmax_out[2]         = { nullptr, nullptr };
    // Separate-file external MTP drafter: device copy of mtp_tok_embd rows [T_cap][E] when distinct from trunk tok_embd
    float *                mtp_embd              = nullptr;
    // Multi-request batched decode: pre-populated per-slot T=1 headers [n_slots] and per-item pool RoPE [n_slots][n_rot]
    q4_step *              batch_steps           = nullptr;
    float *                batch_pool_rope       = nullptr;
    // taps: per tapped layer the device rows [T_cap][E] of the mean of the HC streams (empty: none)
    std::vector<int32_t> tap_layers;
    std::vector<float *> tap_rows;
    // host scratch
    std::vector<float>   h_f;
    std::vector<int32_t> h_i;
    // GPU-planned all-VRAM MoE selections counter (moe_fast_gpu / moe_sym; null when unused)
    uint64_t *           gpu_vram_picks = nullptr;
    // Hybrid CPU compute lane on GPU (computes non-VRAM experts on host concurrently with GPU VRAM experts)
    bool                 cpu_lane         = false;
    bool                 cpu_lane_force   = false;  // explicit --cpu-lane on (allows deterministic FITQ/EXL3 under repeatable)
    bool                 cpu_lane_prefill = false;  // allow hybrid FITQ CPU lane up to T_cap during prefill
    int32_t              cpu_lane_min_t   = 1;
    int32_t              cpu_lane_max_t   = 8;
    q4::thread_pool *    lane_pool        = nullptr;
    q4::thread_pool *    prefill_pool     = nullptr;  // wider core-pinned pool used for T > 8 prefill
    q4_lane_async *      lane_async       = nullptr;  // persistent async driver overlapping CPU lane with GPU MoE
    float *              lane_h_cur       = nullptr;  // pinned host [T_cap][E] (or [cpu_lane_max_t][E])
    float *              lane_h_y         = nullptr;  // pinned host [T_cap][E] weighted CPU expert partial sum
    float *              lane_h_out       = nullptr;  // pinned host [cpu_lane_max_t * k0][E]
    int32_t *            lane_h_idx       = nullptr;  // pinned host [cpu_lane_max_t * k0]
    float *              lane_d_out       = nullptr;  // device [cpu_lane_max_t * k0][E]
    int32_t *            lane_d_idx       = nullptr;  // device [cpu_lane_max_t * k0]
    uint64_t *           cpu_lane_picks   = nullptr;
    // Prefill DMA-staging buffer in VRAM for hot RAM experts (eliminates slow zero-copy PCIe reads & CPU stragglers)
    uint8_t *            stage_buf        = nullptr;  // device [stage_bytes]
    size_t               stage_bytes      = 0;
    const uint8_t **     stage_d_gu       = nullptr;  // device [ne] expert pointer table for staged gate_up (slot 0)
    const uint8_t **     stage_d_dn       = nullptr;  // device [ne] expert pointer table for staged down (slot 0)
    const uint8_t **     stage_h_gu       = nullptr;  // pinned host [ne]
    const uint8_t **     stage_h_dn       = nullptr;  // pinned host [ne]
    int                  stage_free_ev    = -1;       // compute-stream event when stage_buf is safe to overwrite
    // Double-buffered async prefill DMA ring for moe_fast_gpu (2 slots, 100% overlapped with compute)
    const uint8_t **     stage_d_gu2[2]   = { nullptr, nullptr };  // device [ne] per ring slot
    const uint8_t **     stage_d_dn2[2]   = { nullptr, nullptr };  // device [ne] per ring slot
    uint8_t *            stage_mask_d[2]  = { nullptr, nullptr };  // device [ne] batch mask per ring slot
    uint8_t *            vram_mask_d      = nullptr;               // device [n_layer * ne] VRAM-only expert mask
    uint8_t *            stage_meta_h     = nullptr;               // pinned host staging metadata arena
    size_t               stage_meta_bytes = 0;
    // Per-layer static CUDA graphs & coalesced H2D routing pack for hybrid CPU+GPU decode (T <= 8)
    q4_layer_graphs *    layer_graphs     = nullptr;
    uint8_t *            moe_pack_d       = nullptr;  // device [moe_pack_bytes]
    uint8_t *            moe_pack_h       = nullptr;  // pinned host [moe_pack_bytes]
    size_t               moe_pack_bytes   = 0;
    float *              moe_xq_cur       = nullptr;  // device pre-rotated [<=8][E] FITQ A8 activations for gate_up
    uint32_t *           pre_flag_h       = nullptr;  // zero-copy pinned host flag signaled inside g_pre[il]
    uint32_t *           pre_flag_d       = nullptr;  // device-accessible pointer to pre_flag_h
};

// Lifetime-aliased scratch arena layout (float offsets per q4_fwd::buf entry, 256-byte aligned).
struct q4_fwd_arena_layout {
    uint64_t              total_floats = 0;
    std::vector<uint64_t> offsets;
};
q4_fwd_arena_layout q4_dev_forward_arena(const q4::model & m, int32_t T_cap, int64_t n_ctx, bool mtp,
                                         bool compact_moe = false);

// The scratch the forward needs, in floats per buffer, for a step of up to T_cap inputs (q4_dev_backend.cpp
// allocates it, in this order, into q4_fwd::buf); mtp: with the MTP block's buffers.
std::vector<uint64_t> q4_dev_forward_bufs(const q4::model & m, int32_t T_cap, int64_t n_ctx, bool mtp);
std::vector<uint64_t> q4_dev_forward_sym_bufs(const q4::model & m, int32_t T_cap);

// The int32 values of q4_fwd::dev_i32 for a step of up to T_cap inputs.
int64_t q4_dev_forward_ints(const q4::model & m, int32_t T_cap, int64_t n_ctx);

// The trunk of one step whose record is on the device (f.rec): every layer, then the head on the step's out rows
// (logits rows into f.logits); with f.mtp the MTP block then runs over the step's inputs without logits (6.4: input
// i paired with the trunk's residual of input i - 1, the first with the slot's last_h before the step). The host
// header st must be the record's. Throws q4::error.
void q4_dev_forward_step(q4_fwd & f, const q4_step & st);
bool q4_dev_can_sym_tp2(const q4_fwd & f, int64_t T);

// Multi-request batched decode step: runs T = n_items independent sequences (1 token each) sharing all weight
// projections, hyper-connections, router, MoE (VRAM/EP/CPU-lane), norms, and output head while updating each
// sequence's own GDN/PLE/KV/QSA/last_h slot independently. Writes n_items rows of logits to f.logits.
void q4_dev_forward_batch_step(q4_fwd & f, const q4_step & st, const q4_batch_item * items, int32_t n_items);

// One draft step of the MTP block (q4_ref.cpp mtp_step): the record's single input (its token row) with the hc-wide
// h_in (device, D floats); writes the block's residual to h_out (device, D floats) and the MTP head's logits row to
// f.logits. The record's cells are the trunk's plus the drafts so far. Needs f.mtp.
void q4_dev_mtp_step(q4_fwd & f, const q4_step & st, const float * h_in, float * h_out, bool top_only = false,
                     int32_t draft_vocab = 0);

// The device scratch of q4_dev_mtp_step's two h rows (D floats each; nullptr without f.mtp).
float * q4_dev_mtp_h(q4_fwd & f, int which);
// The device residual stream buffer B_RES ([T_cap][hc_dim] floats; used for inter-stage handoff in layer-split mode).
float * q4_dev_forward_res(q4_fwd & f);
