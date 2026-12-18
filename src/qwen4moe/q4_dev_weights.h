// Project Maya - qwen4moe
//
// q4_dev_weights.h - the weights of the GPU backend (docs/qwen4moe/GPU_DESIGN.md 3.3, 6.1, 6.2): the plan that turns
// a q4::model into the kernels' descriptors (q4_wdesc of gpu/q4a_mm.h, one per matrix) and FP32 vectors, with each
// tensor's device and tier, and the upload that copies the tensors' GGUF blocks unchanged from the mapped file to the
// devices (decision D3: the kernels decode the blocks in place, gpu/q4k_decode.h).
//
// The views are the reference's (q4_ref.cpp: view2d, load_vec and the layer setup of ref_engine):
//   - a matrix is its tensor's rows as stored: n_in = ne[0], n_out = ne[1], row_bytes = q4::row_bytes(type, ne[0]);
//     expert e of a 3-D expert tensor starts e * n_out * row_bytes after expert 0 (view2d's slice);
//   - merged tensors stay merged, one product each, and the outputs split where the reference splits them:
//     hc_*_down_inject rows [down: n_out - hc | inject: hc] (q4_ref.cpp:771), attn_qkv_gate rows [qkv: conv_dim |
//     z: value_dim] (:991), ssm_beta_alpha rows [beta: Hv | alpha: Hv] (:1007), ffn_gate_up_exps rows of an expert
//     [gate: n_ff | up: n_ff] (:1589);
//   - small tensors (the reference's load_vec: norm weights, conv taps, ssm_a, ssm_dt) are decoded once on the host
//     with q4::dequantize_row (the same bits) and uploaded as FP32 vectors;
//   - the layers planned are the reference's: the trunk, plus the MTP block when it is asked for; a fused attn_qkv is
//     refused as the reference refuses it; biases are not read (the reference does not read them);
//   - the PLE table (per_layer_token_embd, in the second file of a split model) is never uploaded: its rows are
//     gathered on the host (4.10); the token embedding stays on the host when the plan says so (3.3).
//
// Offsets and sizes are 64-bit throughout (an expert tensor of the real model is 151 MB, the PLE table 11.5 GB at
// offsets past 2^32 in its file). Host code only (q4_core): the device work goes through q4_dev_ops (q4_dev.h).

#pragma once

#include "gpu/q4a_mm.h"
#include "q4_model.h"

#include <cstdint>
#include <deque>
#include <string>
#include <utility>
#include <vector>

class q4_dev_ops;

// How a tensor reaches the kernels.
enum class q4w_kind : uint8_t {
    raw,   // its GGUF blocks, uploaded unchanged; the kernels decode them (q4_wdesc)
    vec,   // decoded once on the host to FP32 (q4::dequantize_row, the reference's load_vec) and uploaded as floats
    host,  // never uploaded: the PLE table, and the token embedding when the plan keeps it on the host
};

// Where a routed expert lives (design 6.2). Every other tensor of a planned layer is in VRAM.
enum class q4w_tier : uint8_t {
    vram,  // on its layer's device
    ram,   // host memory (the RAM tier): the CPU lane computes it, or the copy queue brings it to a VRAM slot
    file,  // the mapped file only (read ahead by the CPU lane)
};

const char * q4w_tier_name(q4w_tier t);

// An FP32 vector: a norm weight, conv taps, ssm_a, ssm_dt (the reference's load_vec, bit for bit)
struct q4w_vec {
    const float * data = nullptr;  // host views: the host copy; device views: the device copy
    int64_t       n    = 0;        // values (all of the tensor's elements, rows one after the other)

    explicit operator bool() const { return data != nullptr; }
};

// The kernels' view of one layer (a trunk layer or the MTP block): q4_ref.cpp's layer_w, with q4_wdesc for the
// matrices and q4w_vec for the small tensors. What the layer does not have stays empty (data == nullptr).
struct q4w_layer {
    int  dev  = 0;
    bool recr = false;  // gated DeltaNet (else full attention)
    bool qsa  = false;  // the reference's L.qsa: an attention layer with an indexer (!recr && is_qsa && idx_q_proj)
    bool ple  = false;
    bool mtp  = false;  // the MTP block (il >= n_layer)

    // hyper-connections. Merged hc_*_di: rows < hc_*_n_lo are the down rows, the hc rows after them the inject rows
    q4w_vec  hc_attn_norm, hc_ffn_norm;
    q4_wdesc hc_attn_up, hc_attn_di, hc_attn_down, hc_attn_inj;
    q4_wdesc hc_ffn_up, hc_ffn_di, hc_ffn_down, hc_ffn_inj;
    int32_t  hc_attn_n_lo = 0, hc_ffn_n_lo = 0;

    // full attention
    q4_wdesc wq, wk, wv, wo;
    q4w_vec  q_norm, k_norm;
    q4_wdesc idx_q, idx_k;  // QSA layers only (qsa)
    q4w_vec  idx_q_norm, idx_k_norm;

    // gated DeltaNet. Merged qkvz: rows < qkvz_n_lo (conv_dim) are qkv, then z; merged ba: rows < ba_n_lo (Hv) are
    // beta, then alpha
    q4_wdesc qkvz, qkv, z, ba, beta, alpha, ssm_out;
    q4w_vec  conv1d, dt, a, ssm_norm;
    int32_t  qkvz_n_lo = 0, ba_n_lo = 0;

    // PLE (its one layer)
    q4_wdesc ple_key, ple_value;
    q4w_vec  ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    // MoE FFN. The routed experts are 3-D descriptors: expert e at data + e * expert_stride, or at experts[e] when
    // only some experts are on the device (device views; nullptr = not resident). Merged gate_up: rows < n_ff of an
    // expert are the gate rows, then the up rows.
    q4_wdesc              gate_inp, gate_up_exps, gate_exps, up_exps, down_exps;
    int32_t               n_ff     = 0;  // hp.n_ff_exp[il]
    int32_t               n_expert = 0;
    std::vector<q4w_tier> expert_tier;   // [n_expert]
    q4_wdesc              shexp_gate_inp, gate_sh, up_sh, down_sh;

    // MTP block
    q4_wdesc eh_proj, eh_proj_embd, eh_proj_hidden;
    q4w_vec  enorm, hnorm, head_norm;
    q4_wdesc head_down, head_up;
};

// Every descriptor of the model: once over the mapped file (host pointers), once over the devices.
struct q4w_views {
    std::vector<q4w_layer> layers;  // the planned layers, in order
    q4_wdesc               tok_embd, output, mtp_output, head_down, head_up;
    q4w_vec                head_norm;
};

// One tensor the plan reads.
struct q4w_tensor {
    const q4::gguf_tensor * t     = nullptr;
    q4w_kind                kind  = q4w_kind::raw;
    int                     dev   = -1;  // its device; -1: the host only
    int                     layer = -1;  // -1: a global tensor (embedding, output, head, PLE table)
    bool                    experts = false;     // a 3-D routed expert tensor (per-expert tiers of its layer)
    bool                    dense8  = false;     // raw 2-D BF16 converted at load to T_I8G128 (MAYA_Q4_GPU_DENSE8)
    bool                    bp4_head = false;    // FITQ plain8 output.weight split in-place into [hi4 | lo4] planes
    bool                    fitq_repack = false; // FITQ stream repacked in-place to warp-tile IMMA order at upload
    bool                    mtp_q4  = false;     // external Q8_0 MTP dense/head converted at load to T_Q4_0
    uint64_t                expert_bytes = 0;    // experts: bytes of one expert (n_out * row_bytes)
    bool                    slots = false;       // experts: per-expert device slots and a table of their pointers
                                                 // (not every expert resident, or too large for one allocation)
    bool                    block = false;       // slots: the resident experts in one contiguous block (the
                                                 // pointers point into it), as the plan's bytes count them; else
                                                 // each expert has an allocation of its own (a device's max_alloc)
    uint64_t                bytes = 0;           // bytes the device holds (raw: the resident blocks; vec: 4 * n)
    uint64_t                fitq_meta_bytes = 0; // FITQ per-device metadata bytes (slice descs, signs, perm/map)
    const float *           host_vec = nullptr;  // vec: the host copy
    const q4_fitq_slice_desc * host_fitq = nullptr;  // T_FITQ: host slice descriptors (unique key per tensor)
    // filled by q4w_upload
    uint8_t *               dptr = nullptr;      // the device copy (raw: every resident expert; vec: the floats)
    std::vector<uint8_t *>  expert_ptrs;         // experts with only some resident: per-expert device slots
    void *                  dtable = nullptr;    // and the device table of their pointers ([n_expert], nullptr = not)
    void *                  lane_dtable = nullptr;  // T_FITQ experts: a second table for the steps that leave the
                                                    // RAM-held experts to the host (q4_dev_tiers.h lane_table)
    q4_fitq_slice_desc *    dfitq  = nullptr;    // T_FITQ: device slice descriptors ([1] or [n_expert])

    bool            is_fitq() const;
    uint64_t        expert_size(size_t x) const;
    const uint8_t * expert_host_src(size_t x) const;
    uint64_t        max_expert_bytes() const;
};

struct q4w_options {
    // weight bytes each device may take (free memory minus the reserve, the KV pages and the scratch: the caller's
    // sum); empty: one device without a limit
    std::vector<uint64_t> budget;
    std::vector<float>    split;         // layer split proportions per device (empty: by budget, 6.1)
    std::vector<int>      layer_counts;  // exact layer count per device (empty: auto or split)
    std::vector<uint64_t> max_alloc;  // the largest allocation per device (empty or 0: no limit)
    bool                  mtp = false;  // plan the MTP block too (the reference's L_all = n_layer_all)
    int                   embd = -1;    // token embedding: -1 on device 0 when it fits, else host; 0 host; 1 device 0
    uint64_t              ram_experts = UINT64_MAX;  // bytes of routed experts the RAM tier may hold (the rest: file)
    // the routed experts in hot order, hottest first: entries il * n_expert + e over the planned layers (a measured
    // expert profile, q4_dev_tiers.h); VRAM, then RAM take them in this order. Empty: by index (expert 0 of every
    // layer, then expert 1, ...); entries missing from a non-empty list follow in that order
    std::vector<uint32_t> hot;
    bool                  expert_tables = false;  // every routed expert tensor in per-expert slots and a table, even
                                                  // with every expert resident (tests: the tables' path)
    // on a device that holds any expert outside VRAM, every routed expert tensor in slots and a table: experts are
    // moved between VRAM and RAM as use shifts (q4_dev_tiers.h), and a layer wholly in VRAM must be able to give one
    // up. false (a backend that does not place by use): only the tensors with an expert outside VRAM, as before
    bool                  expert_tables_partial = true;
    bool                  dense8        = false;  // convert eligible raw 2-D BF16 dense tensors to T_I8G128 at load
    bool                  bp4_head      = false;  // split FITQ plain8 output.weight in-place into [hi4 | lo4] planes
    bool                  fitq_repack   = false;  // repack eligible VRAM FITQ tensors into warp-tile IMMA order at upload
    bool                  pin_mtp_vram  = false;  // keep MTP layer routed experts resident in VRAM (Pascal / opt-in)
    bool                  drop_mmap     = false;  // release clean mmap page-cache copies after upload (Pascal / opt-in)
    bool                  mtp_q4        = false;  // convert external Q8_0 MTP dense/head tensors to T_Q4_0 at load
    std::string           backend = "GPU";  // named when a type has no decoder (3.4): "tensor <name>: type <type> is
                                            // not supported by the <backend> backend"

    // Per-stage plan (the layer split): only the trunk layers in [layer_lo, layer_hi) are planned, and the plan's
    // device 0 is the absolute device `dev_base` (its allocations go there; the plan's own indices stay 0). The
    // output head and the MTP block are planned only when `last`; the token embedding (and the PLE table's host
    // view) only when `first`. The default plans the whole model on device 0, as before.
    int                   layer_lo = 0;
    int                   layer_hi = -1;   // -1: n_layer
    bool                  first    = true;
    bool                  last     = true;
    int                   dev_base = 0;
};

// The plan: q4w_make_plan fills everything but the device pointers; q4w_upload allocates, copies and fills `dev`.
// Move-only (the host views point into host_vecs).
struct q4w_plan {
    const q4::model *       m         = nullptr;
    int                     n_dev     = 1;
    uint32_t                n_layer   = 0;  // trunk layers
    uint32_t                n_planned = 0;  // planned layers: n_layer, plus the MTP block with options.mtp
    std::vector<int>        layer_dev;      // [n_planned]; -1: a layer outside this plan's range
    int                     embd_dev = -1;  // -1: the token embedding stays on the host
    int                     head_dev = 0;   // output, head (and the MTP block)
    // the stage's range and role (q4w_options): the plan's device 0 is the absolute device dev_base
    int                     layer_lo = 0, layer_hi = 0;
    bool                    first = true, last = true;
    int                     dev_base = 0;
    std::vector<q4w_tensor> tensors;
    q4w_views               host;  // over the mapped file and the host copies of the vectors
    q4w_views               dev;   // after q4w_upload: device pointers (empty views before; host-only ones stay empty)
    q4_wdesc                ple_tab;  // the PLE table (host view; never uploaded), with the scale below
    float                   ple_scale     = 1.0f;
    bool                    has_ple_scale = false;
    std::vector<uint64_t>   dev_bytes;   // weight bytes per device (tensors, vectors, expert tables)
    uint64_t                ram_bytes  = 0;  // routed experts in the RAM tier
    uint64_t                file_bytes = 0;  // routed experts left in the file
    uint64_t                host_bytes = 0;  // the PLE table and a host-side token embedding
    bool                    pin_mtp_vram = false;
    bool                    drop_mmap    = false;
    bool                    uploaded     = false;

    std::deque<std::vector<float>>              host_vecs;  // the host copies of the vec tensors (stable addresses)
    std::deque<std::vector<q4_fitq_slice_desc>> host_fitq;  // the host copies of T_FITQ slice descriptors
    std::vector<uint64_t>                       max_alloc;  // per-device max allocation limit (0: no limit)
    std::vector<std::pair<int, void *>>         allocs;     // device allocations of q4w_upload (dev, pointer)
    const uint8_t *                             bp4_head_dptr      = nullptr;
    int32_t                                     bp4_head_n_out     = 0;
    float                                       bp4_head_max_lo_n2 = 0.0f;

    q4w_plan()                              = default;
    q4w_plan(q4w_plan &&)                   = default;
    q4w_plan & operator=(q4w_plan &&)       = default;
    q4w_plan(const q4w_plan &)              = delete;
    q4w_plan & operator=(const q4w_plan &)  = delete;

    // one-line facts for the start-up INFO lines
    std::vector<std::string> describe() const;
};

// Plans the weights of m (throws q4::error: a type no device decoder reads, a fused attn_qkv, a layer that does not
// fit, ...). The plan keeps pointers into m: m must outlive it.
q4w_plan q4w_make_plan(const q4::model & m, const q4w_options & opt = {});

// True when two 2-D weight tensors hold the same underlying matrix (exact bytes for same-type small matrices, or
// matching dequantized rows across quantization formats). Used to share trunk output/embedding with a separate MTP
// file instead of uploading a duplicate 515 MiB head to VRAM.
bool q4w_same_matrix(const q4::gguf_tensor * a, const q4::gguf_tensor * b);

// Allocates the device memory of the plan and copies every resident tensor from the mapped file unchanged (pinned
// staging chunks of chunk_bytes, two of them in flight on each device's copy queue), the vectors and the expert tables;
// then fills plan.dev. Returns when every copy is done. Throws q4::error (what was allocated stays in plan.allocs for
// q4w_release).
void q4w_upload(q4_dev_ops & ops, q4w_plan & plan, uint64_t chunk_bytes = 64ull << 20);

// Frees the device memory of q4w_upload (the plan's device views are cleared).
void q4w_release(q4_dev_ops & ops, q4w_plan & plan);
