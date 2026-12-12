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
#include "q4_dev_lane_fitq.h"
#include "q4_dev_step.h"
#include "q4_dev_weights.h"
#include <cstdint>
#include <functional>
#include <map>
#include <tuple>
#include <unordered_map>
#include <vector>

class q4_expert_tiers;  // q4_dev_tiers.h

// The fallback kernels (q4_dev_fb::fb). Each op reads the fields its comment names; T, n0 and slot come from the device
// record (seq), the grid is sized for seq.T_cap, so a captured step replays them (6.3).
enum : int32_t {
    q4fb_embed,     // y[t][s][:] = a[t][:]                                       rows T, n = E, hc
    q4fb_tap,       // y[t][i] = (sum_s a[t][s][i]) * alpha                      T, n = E, hc (backend::tap_read)
    q4fb_mtp_cat,   // y[t][s][0:n] = a[t][:], y[t][s][n:2n] = b[t][s][:]        (MTP: [enorm(e); hnorm(h_s)]) T, n = E, hc
    q4fb_cell_pos,  // yi[slot][n0 + t][0..2] = the record's input positions (t, y, x) of input t; n_ctx: yi's cells
    q4fb_moe_x,         // y[s][:] = a[s / k0][:] (row s of the prefill's gathered FFN input, s a slot) T * k_il, n = E
    q4fb_moe_comb,      // y[t][:] = sum_j a[t * k0 + j][:] * wts[t][j] + b[t][:]    T, n = E, k_il slots
    q4fb_moe_comb_bf16, // same as q4fb_moe_comb, with a stored as compact BF16 (uint16_t*) [T*k0][n] (fast mode only)
    q4fb_n_ops
};

struct q4a_fb {
    int32_t       op = 0;
    q4a_seq       seq{};                  // the step record on the device; T_cap sizes the grid
    int32_t       n = 0, hc = 1;
    const float * a = nullptr;            // a row stride of n
    const float * b = nullptr;
    float *       y = nullptr;
    float         alpha = 1.0f;
    int32_t *     yi = nullptr;           // cell_pos: the cell position table [n_slots][n_ctx][3]
    int32_t       n_ctx = 0;
    int32_t       k0 = 0, k_il = 0;       // moe_x, moe_comb: the slots per input, the slots summed (in slot order)
    const float * wts = nullptr;          // moe_comb: the routing weights [T][lwt]
    int32_t       lwt = 0;
};

// The prompt workspace of the tensor-core matrix products (the buffers a prompt-sized step converts its weights
// and inputs into; gpu/q4g_backend.cu tc_buf), as capacities: what the largest step of a device can ask for.
struct q4_tc_budget {
    uint64_t w16    = 0;  // uint16s for w16 and w16_lo (each)
    uint64_t x16    = 0;  // uint16s for x16
    uint64_t x16_lo = 0;  // uint16s for x16_lo
    uint64_t wr     = 0;  // floats for inv_wr
    uint64_t cs     = 0;  // floats for inv_cs
    uint64_t hcg    = 0;  // floats for hc_gate

    uint64_t bytes() const {
        return (2u * w16 + x16 + x16_lo) * sizeof(uint16_t) + (wr + cs + hcg) * sizeof(float);
    }
};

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
    // verify-window norms may run the fast norm over all rows in one launch so they match T = 1 decode
    virtual void set_verify_window(bool on) { (void) on; }
    // the weight class of the next mm calls (q4fast_*), so that a backend may pick its fast path per class (the
    // precision of the activation codes, a path a class does not have); 0: no class
    virtual void set_fast_class(uint32_t cls) { (void) cls; }
    // rebuilt shared kernels (MAYA_Q4_GPU_KERNELS2: on for FITQ in auto, off for GGUF in auto, off under --repeatable)
    virtual void     set_kernels2(bool on) { (void) on; }
    virtual uint64_t kernels2_launches() const { return 0; }
    // the device scratch of the fast path's quantised inputs, taken once at creation (no allocation inside a step):
    // floats for T_cap columns of the widest input; an mm that needs more throws
    virtual void reserve_fast(int dev, uint64_t floats) = 0;
    // the device scratch for FITQ input rotations and canonical/fast MoE temporaries (zero for GGUF models;
    // allocated once at creation so decode steps stay graph-capturable even under --repeatable)
    // The prompt workspace taken at placement (b.bytes() == 0: given back), so that a prompt chunk allocates nothing
    // and cannot run out of memory in the middle of a prompt. The plan counts b.bytes() on the device whether or not
    // the backend takes it here (a backend without this hook grows the buffers into the room the plan left).
    virtual void reserve_tc(int dev, const q4_tc_budget & b) {
        (void) dev;
        (void) b;
    }
    virtual void reserve_fitq(int dev, uint64_t floats) {
        (void) dev;
        (void) floats;
    }
    // Optional in-place 4-bit bit-plane output head and device greedy argmax (HIP gfx1151 fast path).
    virtual void set_bp4_head(int dev, const uint8_t * dptr, int32_t n_out, float max_lo_n2, void * ctrl) {
        (void) dev;
        (void) dptr;
        (void) n_out;
        (void) max_lo_n2;
        (void) ctrl;
    }
    virtual void set_head_argmax(bool on) { (void) on; }
    // Optional caller-owned prefill scratch slab (e.g. inside lend_slab_) for Tensor Core X_f16/W_f16 staging so
    // prefill TC buffers cost zero permanent decode VRAM.
    virtual void set_tc_scratch(int dev, uint8_t * ptr, uint64_t bytes) {
        (void) dev;
        (void) ptr;
        (void) bytes;
    }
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

// What one step runs on: the views, layouts and device buffers of this stage's device.
// The host's side of a step for the routed FITQ experts the RAM tier holds (q4_dev_lane_fitq.h; design 6.2). With
// `on`, an MoE layer of a step of at most t_max inputs reads its expert selection and its input rows back, has the
// host compute the down rows of the RAM-held experts it picked while the device computes the others, and uploads
// those rows for the down pass to add in slot order. The host's rows have the device's bits, so `on` may change from
// one step to the next and a result never depends on it; such a step is never captured in a graph. The backend makes
// one of these per device part (q4_dev_backend.cpp) and decides `on`.
struct q4_fwd_lane {
    bool              on    = false;
    int32_t           t_max = 0;
    q4_lane_pool *    pool  = nullptr;
    // the input signs of the RAM-held experts' matrices, copied from the mapped file (keyed by their address there)
    const std::unordered_map<const uint32_t *, std::vector<uint32_t>> * signs = nullptr;
    // a layer's scratch: the selection [T][k0], the input rows [T][n_embd], the down rows [T * k0][n_embd]
    std::vector<int32_t>           sel;
    std::vector<float>             cur, rows;
    int32_t *                      sel_pin  = nullptr;  // optional pinned USM buffers (SYCL: 1-sync D2H + async H2D)
    float *                        cur_pin  = nullptr;
    float *                        rows_pin = nullptr;
    std::vector<q4_lane_fitq_slot> slots;
    std::vector<int64_t>           at;           // per slot: its row t * k0 + j
    // since the backend was made: slots computed on the host, MoE layers that had some, and the seconds spent
    // reading the selection and the rows back, computing, and uploading
    uint64_t                       n_slots = 0, n_layers = 0;
    double                         s_read = 0.0, s_cpu = 0.0, s_up = 0.0;
    bool                           wsl2_sycl_fast = false;  // WSL2 SYCL: zero-copy rows_pin + split moe_down overlap
    // WSL2 SYCL post-only per-layer command graphs (T <= 4): pre[0] + post_lane[0..L-1] (41 graphs/T, ~66 MiB/T)
    // fuse down_comb + hc_post + next layer attn/GDN + router + D2H copies into 1 graph launch per layer while
    // keeping mid-layer moe_up/sh_down/moe_down_split(1) eager (overlapped behind CPU q4_lane_fitq_slots).
    struct layer_graph_set {
        std::vector<int>     pre;
        std::vector<int>     mid_lane;
        std::vector<int>     post_lane;
        std::vector<uint8_t> split_down;
    };
    using layer_graph_key = std::tuple<int32_t, int32_t, uint32_t, int32_t, int32_t, int32_t, uint32_t, uintptr_t>;
    bool                                       layer_graphs_ok = false;
    std::map<layer_graph_key, layer_graph_set> layer_graphs;

    void drop_graphs(q4_dev_ops * ops) noexcept {
        if (ops != nullptr) {
            auto free_one = [&](int g) {
                if (g >= 0) {
                    try {
                        ops->graph_free(g);
                    } catch (...) {
                    }
                }
            };
            for (const auto & kv : layer_graphs) {
                for (int g : kv.second.pre) { free_one(g); }
                for (int g : kv.second.mid_lane) { free_one(g); }
                for (int g : kv.second.post_lane) { free_one(g); }
            }
        }
        layer_graphs.clear();
    }
};
struct q4_fwd {
    q4_dev_ops *            ops = nullptr;
    q4_dev_fb *             fb  = nullptr;
    const q4::model *       m   = nullptr;
    const q4w_plan *        plan = nullptr;
    const q4_step_layout *  lay = nullptr;
    const q4_state_layout * sl  = nullptr;
    const q4_kv_layout *    kl  = nullptr;
    q4_launch               L;
    int32_t                 T_cap = 0, n_ctx = 0, max_pages = 0, n_slots = 0;
    int32_t                 attn_slots_max = 0;  // per-device decode attention slots_max (0: default 64; fixed at init)
    int32_t                 il0 = 0, il1 = -1;  // trunk layers [il0, il1) on this device (-1: hp.n_layer)
    bool                    do_embed = true;    // run q4fb_embed from rec into B_RES
    bool                    do_head  = true;    // update last_h, run head logits, run MTP alongside
    bool                    mtp = false;
    uint32_t                fast = 0;     // q4fast_* classes on the fast GEMV (0: every mm canonical)
    bool                    kernels2 = false;  // rebuilt shared kernels (MAYA_Q4_GPU_KERNELS2; off for GGUF in auto)
    bool                    is_sm70  = false;  // true on CUDA sm_70 (Volta) only
    bool                    skip_head_mm = false;  // backend runs sharded lm_head across GPUs after forward_step
    bool                    split_head   = false;  // V.output is repacked in-place as hi4|lo4 split-plane (sm_70)
    bool                    greedy_head  = false;  // step wants device greedy argmax into head_arg_dev (sm_70)
    float *                 head_cur     = nullptr;  // [out_cap][E] head input written by hc_mix when skip_head_mm
    float *                 head_arg_dev = nullptr;  // [8192] device scratch/result for split-plane greedy argmax
    int32_t                 draft_vocab = 0;   // draft-step head prefix rows (0: full n_vocab)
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
    q4_fwd_lane *           lane  = nullptr;  // RAM-held FITQ experts on the host (or none)
    // Placement by use (q4_dev_tiers.h): with sel_log, every MoE layer of a step of at most q4_sel_log_rows inputs
    // copies its expert selection [T][k0] into the device log q4_dev_forward_sel_log() at its planned layer (a copy
    // on the device: the step stays captured and nothing waits). The backend reads the log after the step.
    bool                    sel_log = false;
    q4::thread_pool *       pool  = nullptr;  // host CPU thread pool for RAM-tier routed experts (or none)
    // Reusable pinned host staging buffers for CPU RAM-tier routed experts (owned by dev_backend, sized for T_cap).
    int32_t *               cpu_sel  = nullptr;  // [T_cap * k0]
    float *                 cpu_cur  = nullptr;  // [T_cap * n_embd]
    float *                 cpu_lane = nullptr;  // [T_cap * k0 * n_embd]
    // Optional VRAM staging slab for DMA-staged GPU prefill of RAM-tier experts (carved from lend_slab_ during prefill).
    uint8_t *               pf_stage = nullptr;
    uint64_t                pf_stage_bytes = 0;
    // device memory
    uint8_t *       rec = nullptr;        // the step record on the device
    uint8_t *       state = nullptr;      // [n_slots] state blocks of sl->slot_bytes
    uint8_t *       win = nullptr;        // verify-window snapshots [win_cap - 1] blocks of sl->slot_bytes
    uint8_t *       pages = nullptr;
    uint8_t *       ram_pages = nullptr;  // hybrid KV: pinned/mapped RAM pool for page p >= vram_pages
    int32_t         vram_pages = 0;       // pages [0 .. vram_pages-1] in `pages`, [vram_pages..] in `ram_pages`
    const int32_t * page_tab = nullptr;   // [n_slots][max_pages]
    int32_t *       dev_i32 = nullptr;    // [q4_dev_forward_ints]: the chosen experts [T_cap][k0], the picked
                                          // pools [T_cap][n_top_max], their counts [T_cap]
    int32_t *       cell_pos = nullptr;   // [n_slots][n_ctx][3]: t, y, x of every cell (the dense attention mask)
    float *         dev_f32 = nullptr;    // [T_cap * k0]: their routing weights
    float *         logits = nullptr;     // [64][n_vocab]
    // the raw indexer keys of every cell (docs/qwen4moe/STATE.md section 2): per QSA layer [n_ctx][idim] of the KV
    // type, per slot. The state block holds the unfinished pool only; a state record holds every cell and a cut
    // into an already pooled block re-pools it from these rows (q4_dev_backend.cpp).
    uint8_t *             kraw = nullptr;   // a slot's rows at kraw + slot*kraw_slot + kraw_off[layer]
    uint64_t              kraw_slot = 0;
    std::vector<uint64_t> kraw_off;         // per layer (n_layer_all entries; q4_none elsewhere)
    std::vector<float *> buf;              // named scratch, see q4_dev_forward.cpp (q4fwd_buf)
    // taps: per tapped layer the device rows [T_cap][E] of the mean of the HC streams (empty: none)
    std::vector<int32_t> tap_layers;
    std::vector<float *> tap_rows;
    // optional hook invoked right before the PLE layer runs (overlaps host PLE decode + H2D with earlier layers)
    std::function<void()> before_ple;
};

// The scratch the forward needs, in floats per buffer, for a step of up to T_cap inputs (q4_dev_backend.cpp
// allocates it, in this order, into q4_fwd::buf); mtp: with the MTP block's buffers; with_ple: with PLE buffers;
// attn_slots: per-device fast decode attention slots_max (0: default 64).
std::vector<uint64_t> q4_dev_forward_bufs(const q4::model & m, int32_t T_cap, int64_t n_ctx, bool mtp,
                                          bool with_ple = true, int32_t attn_slots = 0);
// Phase-aliased byte layout for q4_fwd::buf inside one contiguous 256-byte-aligned slab: overlays the mutually
// exclusive Attention, GDN, MoE, PLE and MTP-entry scratch groups so large prefill chunks (e.g. T=12288) fit in ~2 GiB.
uint64_t q4_dev_forward_buf_layout(const q4::model & m, int32_t T_cap, int64_t n_ctx, bool mtp,
                                   bool with_ple, int32_t attn_slots, std::vector<uint64_t> & offsets);

// The selection log of placement by use: [n_layer_all][q4_sel_log_rows][k0] expert ids at the end of dev_i32 (its
// ints are part of q4_dev_forward_ints). A row a step did not write keeps what the backend filled it with.
// After those rows come [n_layer_all][n_expert] counts: a batched prompt chunk leaves there how many of its inputs
// picked each expert of a layer (the grouped path counts them on the device anyway).
constexpr int32_t q4_sel_log_rows = 8;
int32_t *         q4_dev_forward_sel_log(const q4_fwd & f);
int64_t           q4_dev_forward_sel_log_ints(const q4::model & m);  // both parts
int64_t           q4_dev_forward_sel_rows_ints(const q4::model & m); // the rows' part (the counts follow)
// A prompt chunk that does not take the batched path (a GGUF model with experts outside VRAM) has no counts: it
// leaves its whole selection [T][k0] a layer in a third part, [n_layer_all][T_cap][k0], after the other two.
int32_t *         q4_dev_forward_sel_chunk(const q4_fwd & f);
int64_t           q4_dev_forward_sel_chunk_ints(const q4::model & m, int32_t T_cap);

// The scratch buffers (indices into q4_fwd::buf) whose content is read outside the step that wrote it: the residual
// rows the backend copies between devices, and the MTP block's draft rows. A backend that keeps a second, smaller set
// of scratch for short steps shares these with the full set; every other buffer is free between two steps.
std::vector<int> q4_dev_forward_kept_bufs();

// Whether a prompt chunk takes this model's routed experts through their tables on the batched path (moe(): one
// read of a RAM-held expert a chunk), or falls to the per-slot path when a table is in the way (one read a pick).
// Today: FITQ experts yes, GGUF experts no. The memory plan weighs experts in RAM by it (q4_kv_to_ram).
bool q4_dev_forward_tables_batched(const q4::model & m);

// The residual stream buffer (B_RES, [T_cap][D] floats) of a forward stage (used for peer hops between devices).
float * q4_dev_forward_res(q4_fwd & f);

// The peak of the prompt workspace (q4_tc_budget) for a device stage that reads prompt chunks of up to T_cap inputs:
// from the model's shapes, the head's and the MTP block's included when the device holds them. Zero for T_cap <= 8
// (no prompt-sized step). The backend counts it in the plan (dev_need, dev_base_fixed) and hands it to reserve_tc.
q4_tc_budget q4_dev_tc_budget(const q4::model & m, int32_t T_cap, int64_t n_ctx, bool is_head, bool has_mtp);

// The int32 values of q4_fwd::dev_i32 for a step of up to T_cap inputs.
int64_t q4_dev_forward_ints(const q4::model & m, int32_t T_cap, int64_t n_ctx);

// The trunk of one step whose record is on the device (f.rec): every layer, then the head on the step's out rows
// (logits rows into f.logits); with f.mtp the MTP block then runs over the step's inputs without logits (6.4: input
// i paired with the trunk's residual of input i - 1, the first with the slot's last_h before the step). The host
// header st must be the record's. Throws q4::error.
void q4_dev_forward_step(q4_fwd & f, const q4_step & st);

// One draft step of the MTP block (q4_ref.cpp mtp_step): the record's single input (its token row) with the hc-wide
// h_in (device, D floats); writes the block's residual to h_out (device, D floats) and the MTP head's logits row to
// f.logits. The record's cells are the trunk's plus the drafts so far. Needs f.mtp.
void q4_dev_mtp_step(q4_fwd & f, const q4_step & st, const float * h_in, float * h_out);

// The device scratch of q4_dev_mtp_step's two h rows (D floats each; nullptr without f.mtp).
float * q4_dev_mtp_h(q4_fwd & f, int which);
