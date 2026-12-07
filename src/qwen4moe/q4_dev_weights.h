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
#include <functional>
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
    std::vector<int8_t>   expert_dev;    // [n_expert]: the device of a VRAM expert (expert parallel: any), else -1
    q4_wdesc              shexp_gate_inp, gate_sh, up_sh, down_sh, down_sh_lo;

    // MTP block
    q4_wdesc eh_proj;
    q4_wdesc eh_proj_e, eh_proj_h;  // eh_proj in two halves whose outputs add (a FITQ or EXL3 model's)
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
    uint64_t                expert_bytes = 0;    // experts: bytes of one expert (n_out * row_bytes)
    bool                    slots = false;       // experts: per-expert device slots and a table of their pointers
                                                 // (not every expert resident, or too large for one allocation)
    uint64_t                bytes = 0;           // bytes the device holds (raw: the resident blocks; vec: 4 * n)
    const float *           host_vec = nullptr;  // vec: the host copy
    // filled by q4w_upload
    uint8_t *               dptr = nullptr;      // the device copy (raw: every resident expert; vec: the floats)
    std::vector<uint8_t *>  expert_ptrs;         // experts with only some resident: per-expert device slots (on dev)
    std::vector<uint8_t *>  ep_ptrs;             // expert parallel: the slots of experts on other devices
    std::vector<void *>     ep_dtable;           // and each device's table ([n_dev]; nullptr: none there)
    bool                    x3_side = false;     // an EXL3 matrix's suh / svh (raw F16): expert parallel copies it
    uint8_t                 ep_sh   = 0;         // 1: gate/up row-half on EP dev 1; 2: down col-half on dev 0 + dev 1
    bool                    ep_sym  = false;     // mirrored onto EP dev 1 for symmetric full-duplex 2-GPU TP2
    uint8_t *               sh_lo_dptr = nullptr; // dev 0 contiguous left col-half of down_sh (ep_sh == 2)
    std::vector<uint8_t *>  ep_copy;             //   to further devices ([n_dev]; q4w_upload)
    // tensor parallel: the row parts (the plan sets dev, row0, rows; q4w_upload the parts' views); empty: not split
    std::vector<q4_tp_part> tp_parts;
    const q4_tp_split *     tp_split = nullptr;  // (q4w_upload) the device views' split, over tp_parts
    bool                    head_split = false;  // tensor parallel by heads: each device holds its heads' rows
                                                 // (q4w_plan::heads_dev), the whole tensor is not uploaded
    bool                    i8_dense   = false;  // fast-mode device-only BF16 -> T_I8G128 quantized dense matrix
    bool                    bf16_dense = false;  // fast-mode device-only F32 -> T_BF16 packed dense matrix
    void *                  dtable = nullptr;    // and the device table of their pointers ([n_expert], nullptr = not)
    // a FITQ tensor (q4_fitq.h): its side data; its experts are records of their own sizes (expert_bytes: the
    // largest, a slot's size), always in per-expert slots and a table
    const q4::fitq_side *   fq = nullptr;
    const q4_fitq_desc *    fq_host = nullptr;   // the kernels' descriptor over host memory
    std::vector<const q4_fitq_desc *> fq_dev;     // and over each device (q4w_upload)

    // expert x's bytes in the mapped file (a FITQ tensor: its record's span)
    const uint8_t * expert_src(size_t x) const;
    uint64_t        expert_size(size_t x) const;
    // exact file location (part index, absolute byte offset, byte length) for Direct I/O reads; false if not file-backed
    bool            expert_file_loc(size_t x, uint32_t & part, uint64_t & file_off, uint64_t & bytes) const;
};

struct q4w_options {
    // weight bytes each device may take (free memory minus the reserve, the KV pages and the scratch: the caller's
    // sum); empty: one device without a limit
    std::vector<uint64_t> budget;
    std::vector<int>      layer_cuts; // exact first-layer index for each device 1..n_layer_dev-1 (empty: auto/split)
    std::vector<float>    split;      // layer split proportions per device (empty: by budget, 6.1)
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
    // expert parallel: the routed-expert bytes each further device may hold (devices budget.size() .. after the
    // layers' devices). The layers stay on the budget's devices; every routed expert may take a VRAM slot on any
    // device, each layer's experts spread evenly (the device with fewest of that layer that has room), and a device
    // computes the experts it holds (q4_dev_forward.cpp). Empty: one device or a layer split.
    std::vector<uint64_t> ep_budget;
    // tensor parallel: the large dense matrices (attention q / o, the linear layers' projections, the shared expert,
    // the output head) split by rows, whole blocks of 128, over devices 0 .. tp - 1 (the further ones are ep_budget's)
    int                   tp = 1;
    // with tp: the trunk's attention and gated DeltaNet heads split over the devices where they can be
    // (q4w_heads_ok; q4w_plan::heads_dev), and of the other large matrices tp_rows split by rows: 0 none, 1 the output
    // head only, 2 every one (with the heads split 1 decodes faster without peer access between the GPUs)
    bool                  tp_heads = true;
    int                   tp_rows  = 2;
    bool                  fast_i8_dense = false;  // quantize eligible BF16 dense matrices to T_I8G128 on VRAM upload (fast mode only)
    std::string           backend = "GPU";  // named when a type has no decoder (3.4): "tensor <name>: type <type> is
                                            // not supported by the <backend> backend"
};

// The plan: q4w_make_plan fills everything but the device pointers; q4w_upload allocates, copies and fills `dev`.
// Move-only (the host views point into host_vecs).
struct q4w_plan {
    const q4::model *       m         = nullptr;
    int                     n_dev     = 1;  // the layers' devices, then the expert-parallel ones (q4w_options)
    int                     n_layer_dev = 1;  // the devices the layers are split over (0 .. n_layer_dev - 1)
    uint32_t                n_layer   = 0;  // trunk layers
    uint32_t                n_planned = 0;  // planned layers: n_layer, plus the MTP block with options.mtp
    std::vector<int>        layer_dev;      // [n_planned]
    int                     embd_dev = -1;  // -1: the token embedding stays on the host
    int                     head_dev = 0;   // output, head (and the MTP block)
    std::vector<q4w_tensor> tensors;
    q4w_views               host;  // over the mapped file and the host copies of the vectors
    q4w_views               dev;   // after q4w_upload: device pointers (empty views before; host-only ones stay empty)
    // expert parallel, after q4w_upload: per device (index = device; devices >= n_layer_dev), each planned layer's
    // routed-expert descriptors over that device's table (the other fields stay empty)
    std::vector<q4w_views>  dev_ep;
    bool                    sym_tp2 = false;  // symmetric full-duplex 2-GPU TP2 (dev_sym populated on dev 1)
    q4w_views               dev_sym;          // device 1's mirrored trunk HC/out/router/PLE + head views
    q4_wdesc                ple_tab;  // the PLE table (host view; never uploaded), with the scale below
    float                   ple_scale     = 1.0f;
    bool                    has_ple_scale = false;
    std::vector<uint64_t>   dev_bytes;   // weight bytes per device (tensors, vectors, expert tables)
    uint64_t                ram_bytes  = 0;  // routed experts in the RAM tier
    uint64_t                file_bytes = 0;  // routed experts left in the file
    uint64_t                host_bytes = 0;  // the PLE table and a host-side token embedding
    bool                    uploaded   = false;

    std::deque<std::vector<float>>    host_vecs;  // the host copies of the vec tensors (stable addresses)
    // FITQ descriptors (stable addresses): the slices of each FITQ tensor, its host and device descriptors, and the
    // host copies of the small parts the devices keep resident (sign vectors, row maps, input permutations)
    std::deque<std::vector<q4_fitq_slice>> fq_slices;
    std::deque<q4_fitq_desc>               fq_descs;
    std::deque<std::vector<uint32_t>>      fq_signs;
    std::deque<std::vector<int32_t>>       fq_ints;
    std::deque<q4_tp_split>                tp_splits;  // tensor parallel: one per split tensor (stable addresses)
    std::deque<q4::gguf_tensor>            side_tensors;  // EXL3 matrices' suh / svh as tensors of their own (raw F16)
    std::deque<std::vector<q4_tp_part>>    tp_part_store;
    // tensor parallel by heads (q4w_options::tp where the heads divide, q4w_heads_split): head_tp devices; per device
    // (index < head_tp), each planned layer's view of its heads (attention: wq, wk, wv, q_norm, k_norm; gated
    // DeltaNet: qkvz or qkv / z, ba or beta / alpha, conv1d, dt, a, ssm_norm) on that device (q4w_upload)
    int32_t                                head_tp = 1;
    std::vector<std::vector<q4w_layer>>    heads_dev;
    std::vector<std::pair<int, void *>> allocs;   // device allocations of q4w_upload (dev, pointer)

    q4w_plan()                              = default;
    q4w_plan(q4w_plan &&)                   = default;
    q4w_plan & operator=(q4w_plan &&)       = default;
    q4w_plan(const q4w_plan &)              = delete;
    q4w_plan & operator=(const q4w_plan &)  = delete;

    // one-line facts for the start-up INFO lines
    std::vector<std::string> describe() const;
};

// Tensor parallel by heads over n devices: device d takes, of an attention layer, query heads
// [d nh / n, (d + 1) nh / n) and kv heads likewise (a query head reads kv head h / (nh / nkv)); of a gated DeltaNet
// layer, key heads K_d = [d Hk / n, (d + 1) Hk / n) and the value heads that read them, V_d = { h : h % Hk in K_d } in
// increasing order (q4k_gdn_scan: value head h reads key head h % Hk) - so each device's heads are a gated DeltaNet of
// Hk / n and Hv / n heads of their own, in that order.
struct q4w_gdn_heads {
    std::vector<int32_t> vheads;    // V_d, global value heads in increasing order
    std::vector<int32_t> channels;  // its conv channels in the local order: q of K_d, k of K_d, v of V_d (S each)
};
q4w_gdn_heads q4w_gdn_split(const q4::hparams & hp, int d, int n);
// Whether every trunk layer's heads divide over n devices (query, kv, key and value heads; n > 1).
bool q4w_heads_split(const q4::hparams & hp, int n);
// Whether m's heads split over n devices (q4w_heads_split) and its projections can be cut by heads: separate q, k, v
// without biases, no EXL3 matrix among them, a FITQ one's rows of a device whole blocks of 128 (else why says which).
bool q4w_heads_ok(const q4::model & m, int n, std::string * why = nullptr);

// Plans the weights of m (throws q4::error: a type no device decoder reads, a fused attn_qkv, a layer that does not
// fit, ...). The plan keeps pointers into m: m must outlive it.
q4w_plan q4w_make_plan(const q4::model & m, const q4w_options & opt = {});

// Allocates the device memory of the plan and copies every resident tensor from the mapped file unchanged (pinned
// staging chunks of chunk_bytes, two of them in flight on each device's copy queue), the vectors and the expert tables;
// then fills plan.dev. Returns when every copy is done. Throws q4::error (what was allocated stays in plan.allocs for
// q4w_release).
void q4w_upload(q4_dev_ops & ops, q4w_plan & plan, uint64_t chunk_bytes = 64ull << 20);

// Optional load-time in-place FITQ payload repack into sm_80+ warp-tile IMMA order (no-op when unsupported).
// When `ram_expert_ptr` is supplied, layers whose experts reside solely in VRAM and pinned mapped RAM (no drive-tier
// experts) are also repacked in place across both tiers so GPU IMMA kernels and adapt() swaps operate seamlessly.
void q4w_fitq_repack(q4_dev_ops & ops, q4w_plan & plan,
                     const std::function<uint8_t *(const void * dtable, size_t x)> & ram_expert_ptr = {});

// Frees the device memory of q4w_upload (the plan's device views are cleared).
void q4w_release(q4_dev_ops & ops, q4w_plan & plan);
