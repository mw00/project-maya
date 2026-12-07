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
#include "q4_dev.h"
#include "q4_dev_step.h"
#include "q4_dev_weights.h"
#include <cstdint>
#include <vector>

class q4_expert_tiers;  // q4_dev_tiers.h
struct q4_tp_rank_exps;  // q4_dev_tp.h
struct q4a_moe_cpu_rpc;  // gpu/q4a_moe_exl3.h
namespace q4 {
class thread_pool;
}

// The fallback kernels (q4_dev_fb::fb). Each op reads the fields its comment names; T, n0 and slot come from the device
// record (seq), the grid is sized for seq.T_cap, so a captured step replays them (6.3).
enum : int32_t {
    q4fb_embed,        // y[t][s][:] = a[t][:]                                       rows T, n = E, hc
    q4fb_tap,          // y[t][i] = (sum_s a[t][s][i]) * alpha                      T, n = E, hc (backend::tap_read)
    q4fb_mtp_cat,      // y[t][s][0:n] = a[t][:], y[t][s][n:2n] = b[t][s][:]        (MTP: [enorm(e); hnorm(h_s)]) T, n = E, hc
    q4fb_cell_pos,     // yi[slot][n0 + t][0..2] = the record's input positions (t, y, x) of input t; n_ctx: yi's cells
    q4fb_moe_x,        // y[s][:] = a[s / k0][:] (row s of the prefill's gathered FFN input, s a slot) T * k_il, n = E
    q4fb_moe_comb,     // y[t][:] = sum_j a[t * k0 + j][:] * wts[t][j] + b[t][:]    T, n = E, k_il slots
    q4fb_moe_combine,  // y[t] = sum_{j<k_il} a[t*k0+j]*wts[t*lwt+j] (+ b[t]*c[t])  T, n = E (EXL3 / helper combine)
    q4fb_last_h,       // slot-independent MTP last_h update: reads slot & T from seq.step, updates st
    q4fb_steer_add,    // residual steering (add): y[r][i] += alpha * a[i], rows T*hc, n = E
    q4fb_steer_proj,   // residual steering (project): d = y[r] . a; y[r][i] -= (alpha * d) * a[i], rows T*hc, n = E
    q4fb_n_ops
};

struct q4a_fb {
    int32_t       op = 0;
    q4a_seq       seq{};                  // the step record on the device; T_cap sizes the grid
    int32_t       T  = 0;                 // > 0: explicit live T (helper GPUs without local seq.step)
    int32_t       n = 0, hc = 1;
    const float * a = nullptr;            // a row stride of n
    const float * b = nullptr;
    float *       y = nullptr;
    float         alpha = 1.0f;
    int32_t *     yi = nullptr;           // cell_pos: the cell position table [n_slots][n_ctx][3]
    int32_t       n_ctx = 0;
    int32_t       k0 = 0, k_il = 0;       // moe_x, moe_comb: the slots per input, the slots summed (in slot order)
    const float * wts = nullptr;          // moe_comb / moe_combine: the routing weights [T][lwt]
    int32_t       lwt = 0;
    const float * c   = nullptr;          // moe_combine: optional shared-expert gate [T]
    float         eps = 0.0f;             // steer_proj: != 0 selects repeatable sequential dot
    q4a_state     st{};                   // last_h: slot state block for last_h
};

class q4_dev_fb {
  public:
    virtual ~q4_dev_fb() = default;
    virtual void fb(const q4_launch & l, const q4a_fb & a) = 0;
    // the canonical GEMV only (no fast path) for the next mm calls: true while repeatable
    virtual void set_fast(bool on) = 0;
    // Tensor-core prefill fast path (T >= 16, repeatable off); default no-op for tests/emulation.
    virtual void set_prefill_fast(bool on) { (void) on; }
    // the prompt-sized mm (T > 8) may take the fast GEMM bodies (4.3) whatever its weight class: true while the
    // batched prompt path runs (the bodies themselves are opt-in, MAYA_Q4_GPU_GEMM=f16|mma). The decode GEMV stays
    // per class (set_fast)
    virtual void set_prompt_fast(bool on) { (void) on; }
    // the weight class of the next mm calls (q4fast_*), so that a backend may pick its fast path per class (the
    // precision of the activation codes, a path a class does not have); 0: no class
    virtual void set_fast_class(uint32_t cls) { (void) cls; }
    // the device scratch of the fast path's quantised inputs, taken once at creation (no allocation inside a step):
    // floats for T_cap columns of the widest input; an mm that needs more throws
    virtual void reserve_fast(int dev, uint64_t floats) = 0;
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
// the staging block of a helper's routed step (q4_fwd::helper::stage0 / stage): the slot lists [64], the table's
// counts [2], its entries [3 * 64] (gate / up from 0, down from 2 Z), then up to 8 input rows of n_embd floats
constexpr uint64_t q4_route_stage_cols = 0, q4_route_stage_gn = 256, q4_route_stage_gm = 272, q4_route_stage_cur = 9728;
inline uint64_t q4_route_stage_bytes(int64_t n_embd) {
    return q4_route_stage_cur + 8ull * (uint64_t) n_embd * 4u;
}

struct q4_fwd {
    // the layer split (design 6.1): this device's trunk layers [il0, il1) (il1 < 0: to the end); the first takes the
    // token rows, the last computes the head, last_h and the MTP block. The step's residual crosses to the next part
    // between them (q4_dev_backend.cpp).
    int32_t il0 = 0, il1 = -1;
    bool    first = true, last = true;
    q4_dev_ops *            ops = nullptr;
    q4_dev_fb *             fb  = nullptr;
    const q4::model *       m   = nullptr;
    const q4w_plan *        plan = nullptr;
    const q4_step_layout *  lay = nullptr;
    const q4_state_layout * sl  = nullptr;
    const q4_kv_layout *    kl  = nullptr;
    // Tensor Parallel (--tp N): optional per-rank sharded hparams, device weight views, host mirror of owned routed
    // expert device pointers, and AllReduce receive buffer [T_cap * E].
    const q4::hparams *     hp_ov   = nullptr;
    const q4w_views *       dev_ov  = nullptr;
    const q4_tp_rank_exps * tp_exps = nullptr;
    int32_t                 tp_rank      = 0;
    int32_t                 tp_n         = 1;
    float *                 tp_peer      = nullptr;
    bool                    tp_gdn       = false;
    bool                    tp_head      = false;
    bool                    tp_mtp       = false;
    int32_t                 tp_v0        = 0;        // vocab start offset for sharded lm_head
    int32_t                 tp_vn        = 0;        // vocab slice width (0 = unsharded hp.n_vocab)
    float *                 tp_ar_data   = nullptr;  // host-mapped [2 banks][2 ranks][tp_ar_stride]
    uint32_t *              tp_ar_flags  = nullptr;  // host-mapped [2 banks][2 ranks] (128B padded)
    uint32_t                tp_ar_stride = 0;        // floats per (bank, rank) slot
    std::vector<uint8_t>    tp_attn;
    std::vector<uint8_t>    tp_moe_ff;
    q4_launch               L;
    int32_t                 T_cap = 0, n_ctx = 0, max_pages = 0, n_slots = 0;
    bool                    mtp = false;
    uint32_t                fast = 0;     // q4fast_* classes on the fast GEMV (0: every mm canonical)
    int32_t                 prefill = -1;     // batched prompt steps (4.7): -1 = with f.fast, 0 / 1 forced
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
    bool                    host_sel = false;  // a step reads its expert selection back to the host (the routing
                                               // profile, the experts on the drive): such a step is never captured
    q4_expert_tiers *       tiers = nullptr;  // the experts' RAM and drive tiers and the routing counts (or none)
    // device memory
    uint8_t *       rec = nullptr;        // the step record on the device
    uint8_t *       state = nullptr;      // [n_slots] state blocks of sl->slot_bytes
    uint8_t *       win = nullptr;        // verify-window snapshots [win_cap - 1] blocks of sl->slot_bytes
    uint8_t *       pages = nullptr;
    uint8_t *       pages_ram = nullptr;
    int32_t         vram_pages = 0;
    const int32_t * page_tab = nullptr;   // [n_slots][max_pages]
    int32_t *       dev_i32 = nullptr;    // [q4_dev_forward_ints]: the chosen experts [T_cap][k0], the picked
                                          // pools [T_cap][n_top_max], their counts [T_cap]
    int32_t *       dev_nsel = nullptr;   // [T_cap]: QSA selected pool counts per token (on-device topk)
    int32_t *       cell_pos = nullptr;   // [n_slots][n_ctx][3]: t, y, x of every cell (the dense attention mask)
    bool            has_3d_pos = false;   // true when the active sequence contains 3D M-RoPE / image embedding rows
    float *         dev_f32 = nullptr;    // [T_cap * k0]: routing weights
    q4a_mm_gm *     dev_gm  = nullptr;    // [3 * n_expert]: an MoE layer's grouped EXL3 matrices (q4_dev_ops::mm_group)
    bool            group   = true;       // the grouped EXL3 experts if the backend has them (MAYA_Q4_NO_GROUP=1: off)
    bool            hc_fused = false;     // fused gated-residual HC kernels (repeatable off; up matrices repacked)
    bool            exl3_fast = false;    // fast EXL3 MUL1 (K <= 4) register-streaming & multi-matrix path (repeatable off)
    bool            moe_fast = false;     // fast fused EXL3 MUL1 MoE + router pipeline (repeatable off)
    bool            gdn_fast = false;     // fast fused GDN decode/verify pipeline (repeatable off)
    bool            attn_fast = false;    // fast split-KV attention + attn_prep + on-device QSA (repeatable off)
    bool            ple_fast = false;     // graph-ready PLE gate + conv kernels (repeatable off)
    bool            head_fast = false;    // graph-ready embed + mtp_in kernels (repeatable off)
    // Fast speculative verify snapshots (T in 2..8): per-GDN-layer scan inputs & conv snapshots, PLE history snapshots,
    // and final residual snapshots for last_h (last part only). Used by dev_backend::verify_commit().
    bool                  v_ready    = false;
    std::vector<float *>  v_gdn_x;        // [n_layer]: [8][cd]
    std::vector<float *>  v_gdn_beta;     // [n_layer]: [8][Hv]
    std::vector<float *>  v_gdn_g;        // [n_layer]: [8][Hv]
    std::vector<float *>  v_gdn_conv;     // [n_layer]: [7][cd * (dc - 1)]
    float *               v_ple_hist = nullptr;  // [7][hc_dim * ple_hist]
    float *               v_res      = nullptr;  // [7][hc_dim] (last part only)
    // the device router (q4_dev_ops::route, gpu/q4k_route.h) of steps of at most 64 slots with EXL3 experts: no host
    // round trip a layer. Off with MAYA_Q4_HOST_ROUTE=1, a drive tier (its ring is filled from the host) or expert
    // groups (routed on the host).
    bool       droute     = false;
    int32_t *  dev_sel    = nullptr;  // [64]: the experts by slot
    int32_t *  dev_gn     = nullptr;  // [2]: device 0's table counts
    uint32_t * dev_counts = nullptr;  // [n_planned][n_expert]: routing counts (added to the tiers' at the end)
    int8_t *   dev_loc    = nullptr;  // [n_planned][n_expert]: 0 on device 0, h + 1 on helper h (nullptr: no helper)
    std::vector<uint8_t> helper_layer;  // [n_planned]: a helper holds experts of the layer
    float *         logits = nullptr;     // [64][n_vocab]
    // the raw indexer keys of every cell (docs/qwen4moe/STATE.md section 2): per QSA layer [n_ctx][idim] of the KV
    // type, per slot. The state block holds the unfinished pool only; a state record holds every cell and a cut
    // into an already pooled block re-pools it from these rows (q4_dev_backend.cpp).
    uint8_t *             kraw = nullptr;   // a slot's rows at kraw + slot*kraw_slot + kraw_off[layer]
    uint64_t              kraw_slot = 0;
    std::vector<uint64_t> kraw_off;         // per layer (n_layer_all entries; q4_none elsewhere)
    std::vector<float *> buf;              // named scratch, see q4_dev_forward.cpp (q4fwd_buf)
    uint8_t *            arena_end = nullptr;  // end of contiguous aliased arena (for idle MoE DMA staging)
    // taps: per tapped layer the device rows [T_cap][E] of the mean of the HC streams (empty: none)
    std::vector<int32_t> tap_layers;
    std::vector<float *> tap_rows;
    // control-vector residual steering (set_steer / append_options::cvec): per-layer direction rows [n_layer][E] on
    // this device, per-layer scales, and per-step active switch set by dev_backend::append() (refusal ablation uses
    // ablate / abl_dir / abl_scale above).
    const float *        steer_cvec_dir = nullptr;
    std::vector<float>   steer_cvec_scale;
    bool                 steer_cvec_add = false;
    bool                 steer_cvec_on  = false;
    // host scratch
    std::vector<float>   h_f;
    std::vector<int32_t> h_i;
    // hybrid CPU expert lane + PCIe split: non-VRAM routed experts split between GPU PCIe (pcie_share) and CPU pool
    q4::thread_pool *    cpu_pool   = nullptr;
    float                pcie_share = 1.0f;
    uint64_t             cpu_routed = 0;
    // Hybrid CPU+GPU MoE prefill buffers (all in pinned mapped host memory; 0 bytes VRAM).
    struct pf_cpu_buf {
        float *    h_x            = nullptr;  // [T_cap * E]
        uint8_t *  cpu_mask       = nullptr;  // [256]
        int32_t *  h_cnt          = nullptr;  // [256]
        int32_t *  h_off          = nullptr;  // [257]
        int32_t *  h_slot         = nullptr;  // [T_cap * k0]
        float *    h_wt           = nullptr;  // [T_cap * k0]
        uint16_t * h_out_f16[2]   = {nullptr, nullptr};  // [T_cap * k0 * E] double-buffered
        int32_t *  h_out_slot[2]  = {nullptr, nullptr};  // [T_cap * k0] double-buffered
        int        ev_sc[2]       = {-1, -1};
        int32_t    t_cap          = 0;
        int32_t    k0_cap         = 0;
        int32_t    e_cap          = 0;
    };
    pf_cpu_buf *         pf_cpu     = nullptr;
    // Zero-copy host-mapped CPU RPC decode offload for RAM-tier K=4 MUL1 MoE experts inside CUDA graphs:
    uint8_t *            dev_cpu_mask = nullptr;  // [n_planned][ne] device byte mask: 1 = RAM expert on CPU
    q4a_moe_cpu_rpc *    cpu_rpc      = nullptr;  // host-mapped doorbell shared with spinning AVX-512 workers
    uint8_t *            dev_ram_mask = nullptr;  // [n_planned][ne] device byte mask: 1 = non-VRAM expert (Wave-0 priority)
    // multi-slot batched decode (dev_backend::step_batch): empty for single-slot steps; when non-empty (size == st.T),
    // token t belongs to sequence slot b_slot[t] at length b_n0[t] with its per-token q4_step header at b_step(t).
    std::vector<int32_t>  b_slot, b_n0, b_n_pools, b_pool0;
    std::vector<uint32_t> b_pool_rope_off;
    uint8_t *             b_steps     = nullptr;
    int32_t               b_steps_cap = 0;

    const q4_step * b_step(int64_t t) const {
        return reinterpret_cast<const q4_step *>(b_steps + (uint64_t) t * q4_step_header_bytes);
    }

    // Helper devices (q4_dev_backend.cpp, design 6.2): routed experts that device 0's VRAM does not hold, in the VRAM
    // of the other devices and computed there. A MoE layer with such experts selected copies its input rows to the
    // helper, runs them there (gather, gate / up, swiglu, down) and copies their rows of the expert outputs back
    // into device 0's, after device 0 has queued its own experts.
    struct helper {
        q4_launch L;
        // per planned layer: each routed expert's bytes on this device for gate, up, gate_up, down (nullptr: not here)
        std::vector<std::vector<const uint8_t *>> gate, up, gate_up, down;
        // EXL3 (q4_exl3.h): the sign-scale vectors of the layer's expert tensors on this device, stacked as on device 0
        std::vector<const uint16_t *> gate_suh, gate_svh, up_suh, up_svh, gu_suh, gu_svh, down_suh, down_svh;
        // scratch: the layer's input rows, the gathered rows, gate|up, swiglu, the expert outputs (T_cap * k0 rows),
        // the slot lists
        float *   s_cur = nullptr, *s_xs = nullptr, *s_gu = nullptr, *s_act = nullptr, *s_down = nullptr;
        int32_t * s_cols = nullptr;
        // the device router's (droute): device 0's table of this helper's expert addresses [n_planned][3][n_expert]
        // (gate, up, down; nullptr where the expert is not here), and a staging block on device 0 and its copy here:
        // the slot lists, the table's counts and entries (route stage layout below), the step's input rows
        const uint8_t ** rt_addr = nullptr;
        uint8_t *        stage0  = nullptr;
        uint8_t *        stage   = nullptr;
    };
    std::vector<helper>               helpers;
    std::vector<std::vector<int8_t>> helper_of;   // [layer][expert]: the helper holding it, -1: none
    float *                          down_in = nullptr;  // device 0: the helpers' expert output rows [T_cap*k0][E]
};

// The scratch the forward needs, in floats per buffer, for a step of up to T_cap inputs (q4_dev_backend.cpp
// allocates it, in this order, into q4_fwd::buf); mtp: with the MTP block's buffers.
std::vector<uint64_t> q4_dev_forward_bufs(const q4::hparams & hp, int32_t T_cap, int64_t n_ctx, bool mtp);
std::vector<uint64_t> q4_dev_forward_bufs(const q4::model & m, int32_t T_cap, int64_t n_ctx, bool mtp);
// Aliased sub-block scratch arena: persistent residual buffers + one shared overlay for disjoint HC/MTP/Attn/GDN/MoE/PLE
// sub-blocks. Returns total arena floats, and binds every q4_fwd::buf[0..B_N) into `arena` at 256-byte alignment.
uint64_t q4_dev_forward_arena_floats(const q4::hparams & hp, int32_t T_cap, int64_t n_ctx, bool mtp,
                                     bool compact_moe = false);
void     q4_dev_forward_bind(const q4::hparams & hp, int32_t T_cap, int64_t n_ctx, bool mtp, float * arena,
                             std::vector<float *> & out_buf, bool compact_moe = false);

// The int32 values of q4_fwd::dev_i32 for a step of up to T_cap inputs.
int64_t q4_dev_forward_ints(const q4::model & m, int32_t T_cap, int64_t n_ctx);

// The trunk of one step whose record is on the device (f.rec): every layer, then the head on the step's out rows
// (logits rows into f.logits); with f.mtp the MTP block then runs over the step's inputs without logits (6.4: input
// i paired with the trunk's residual of input i - 1, the first with the slot's last_h before the step). The host
// header st must be the record's. Throws q4::error.
void q4_dev_forward_step(q4_fwd & f, const q4_step & st);

// Tensor Parallel trunk step across ranks 0 .. tp_n - 1 simultaneously, with async P2P AllReduce on B_BLK after
// sharded GDN/Attention blocks and after MoE blocks, plus sharded/unsharded head, last_h and MTP.
void q4_dev_forward_step_tp(const std::vector<q4_fwd *> & ranks, const q4_step & st);

// Single-rank TP=2 graph-capturable step using zero-copy host-mapped AllReduce (tp_ar2); returns AR site count.
uint32_t q4_dev_forward_step_tp_rank(q4_fwd & f, const q4_step & st);

// One draft step of the MTP block (q4_ref.cpp mtp_step): the record's single input (its token row) with the hc-wide
// h_in (device, D floats); writes the block's residual to h_out (device, D floats) and the MTP head's logits row to
// f.logits. The record's cells are the trunk's plus the drafts so far. Needs f.mtp.
void q4_dev_mtp_step(q4_fwd & f, const q4_step & st, const float * h_in, float * h_out, int32_t draft_vocab = 0);

// Single-rank TP=2 graph-capturable MTP draft step using tp_ar2; returns AR site count.
uint32_t q4_dev_mtp_step_tp_rank(q4_fwd & f, const q4_step & st, const float * h_in, float * h_out);

// Eager multi-rank TP MTP draft step (for NO_GRAPHS, tp_n > 2, draft_row, or non-CUDA backends).
void q4_dev_mtp_step_tp(const std::vector<q4_fwd *> & ranks, const q4_step & st,
                        const std::vector<const float *> & h_in, const std::vector<float *> & h_out);

// The device scratch of q4_dev_mtp_step's two h rows (D floats each; nullptr without f.mtp).
float * q4_dev_mtp_h(q4_fwd & f, int which);

// The residual of a step on this part's device ([T][hc_dim] floats): what a layer split copies to the next part
float * q4_dev_res(q4_fwd & f);

// Whether an HC mixer site qualifies for the fused F16 decode path (hc == 4, E % 8 == 0, lr % 2 == 0, F16 weights,
// dots scratch fits in B_GATE). Shared between upload-time up repack (q4_dev_backend.cpp) and forward dispatch.
inline bool q4_hc_site_fusable(const q4_wdesc & down, const q4_wdesc & up, const q4_wdesc & inj, const q4_wdesc & di,
                               int32_t di_lo, int64_t hc, int64_t E) {
    if (hc != 4 || E <= 0 || (E & 7) != 0) {
        return false;
    }
    const int64_t D = hc * E;
    if (up.data == nullptr || up.type != q4::T_F16 || up.n_out != D || up.experts != nullptr || up.expert_stride != 0) {
        return false;
    }
    const int64_t lr = di.data != nullptr ? (int64_t) di_lo : (int64_t) down.n_out;
    if (lr <= 0 || (lr & 1) != 0 || up.n_in != lr || (lr + 5) * 4 > D) {
        return false;
    }
    if (di.data != nullptr) {
        return di.type == q4::T_F16 && di.n_in == D && di.experts == nullptr && di.expert_stride == 0 &&
               di.n_out >= lr && (di.n_out == lr || di.n_out == lr + hc);
    }
    if (down.data == nullptr || down.type != q4::T_F16 || down.n_in != D || down.experts != nullptr ||
        down.expert_stride != 0) {
        return false;
    }
    if (inj.data != nullptr) {
        return inj.type == q4::T_F16 && inj.n_in == D && inj.n_out == hc && inj.experts == nullptr &&
               inj.expert_stride == 0;
    }
    return true;
}
