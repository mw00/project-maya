// Project Maya - qwen4moe
//
// q4_dev_tp.h - Tensor Parallel weight sharding & multi-GPU upload (clean-room implementation).
// Shards trunk layers across devices 0 .. tp_n - 1 so all GPUs execute every layer concurrently:
//   - GDN layers: head-sharded (Hk / tp_n key heads, Hv / tp_n value heads) on qkv/z/beta/alpha/conv1d/dt/a/ssm_out
//   - Attention layers: head-sharded (nh / tp_n query heads, nkvh / tp_n KV heads) on wq/wk/wv/wo
//   - MoE routed experts: round-robin Expert Parallel (rank r owns experts with e % tp_n == r)
//   - MoE shared experts: layer-alternating ownership (rank il % tp_n owns layer il's shared expert)
//   - Head, output projection, and optional MTP block live unsharded on rank 0
#pragma once

#include "q4_dev.h"
#include "q4_dev_weights.h"
#include "q4_model.h"

#include <cstdint>
#include <utility>
#include <vector>

struct q4_tp_rank_exps {
    // Per trunk layer [n_layer]: host-side mirror of device expert pointers [n_expert] (nullptr for remote ranks),
    // read by moe_host for prefill (T > 8), GGUF models, and repeatable runs.
    std::vector<std::vector<const uint8_t *>> gate, up, gate_up, down;
};

struct q4_tp_plan {
    int                                 tp_n    = 1;
    bool                                tp_gdn  = false;
    bool                                tp_head = false;  // true if V.output is vocab-sharded across all ranks
    bool                                tp_mtp  = false;  // true if MTP layer is sharded across all ranks
    std::vector<uint8_t>                tp_attn;          // [n_layer_all]: 1 if attention layer il is head-sharded
    std::vector<uint8_t>                tp_moe_ff;        // [n_layer_all]: 1 if MoE layer il shards n_ff across ranks
    q4::hparams                         rank_hp;          // per-rank hparams (sharded trunk + sharded MTP if tp_mtp)
    std::vector<q4w_views>              views;            // [tp_n]: device weight views per rank
    std::vector<q4_tp_rank_exps>        exps;             // [tp_n]: host mirror of owned routed expert device pointers
    std::vector<uint64_t>               dev_bytes;        // [tp_n]: total weight bytes uploaded on each GPU
    std::vector<uint64_t>               exp_bytes;        // [tp_n]: routed trunk expert bytes on each GPU
    std::vector<uint64_t>               mtp_bytes;        // [tp_n]: MTP block bytes on each GPU
    std::vector<int64_t>                exp_slots;        // [tp_n]: routed trunk experts resident on each GPU
    std::vector<std::pair<int, void *>> allocs;           // (dev, ptr) device slabs freed by q4_tp_release
};

q4_tp_plan q4_tp_build(q4_dev_ops & ops, const q4::model & m, int tp_n, bool mtp, bool repack_hc);
void       q4_tp_release(q4_dev_ops & ops, q4_tp_plan & p);
