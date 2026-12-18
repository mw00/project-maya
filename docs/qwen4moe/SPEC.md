# qwen4moe: Qwen4 MoE specification

Project Maya - qwen4moe

Specification: llama.cpp PR #33626 (commit c1ba741d), MIT

This is the document the qwen4moe engine is written against. It describes what llama.cpp computes for a
Qwen4 MoE GGUF at commit `c1ba741d4b2f9f4a05b3689f21ccfd74c59e3b06` (PR #33626 "add qwen4", MIT License,
Copyright (c) 2023-2026 The ggml authors): the GGUF contract, the FP32 forward pass and its state, the
tokenizer and the chat format. It is written in our own words and formulas. No code is copied from llama.cpp;
the references only say where to look when a detail is in doubt.

Sections: 0 sources and notation, 1 GGUF, 2 primitive operations, 3 embedding and hyper-connections, 4 PLE,
5 Gated DeltaNet, 6 full attention with QSA, 7 MoE, 8 MTP, 9 state, 10 tokenizer, 11 chat template and
output parser, 12 precision hazards, 13 doubts, appendix A oracle settings, appendix B named tensors.

## 0. Sources and notation

### 0.1 References

"upstream: F:L" means file F, line L (or lines L1-L2), in the llama.cpp tree at commit c1ba741d. The files the
model path depends on most are copied byte for byte under `ref/llama.cpp-qwen4/` and keep their upstream line
numbers there (see `ref/llama.cpp-qwen4/README.md`). The other files are cited from a llama.cpp checkout at the
same commit. Short names used below:

| Short name | Path at c1ba741d | Copy under ref/llama.cpp-qwen4/ |
|---|---|---|
| qwen4exp.cpp | src/models/qwen4exp.cpp | yes |
| delta-net-base.cpp | src/models/delta-net-base.cpp | yes |
| hybrid-idx.cpp | src/llama-memory-hybrid-idx.cpp | yes |
| qwen4exp.py, qwen.py | conversion/qwen4exp.py, conversion/qwen.py | yes |
| template | models/templates/Qwen4-35B-A3B.jinja | yes |
| parser | common/parsers/qwen3-coder.cpp | yes |
| test-chat | tests/test-chat.cpp (Qwen4 parts in tests/test-chat.qwen4-excerpt.cpp) | excerpt |
| models.h | src/models/models.h | no |
| graph.cpp, graph.h | src/llama-graph.cpp, src/llama-graph.h | no |
| model.cpp | src/llama-model.cpp | no |
| loader.cpp | src/llama-model-loader.cpp | no |
| hparams.cpp, hparams.h | src/llama-hparams.cpp, src/llama-hparams.h | no |
| kv-cache.cpp, kv-cells.h | src/llama-kv-cache.cpp, src/llama-kv-cells.h | no |
| context.cpp | src/llama-context.cpp | no |
| llama-batch.cpp, llama-batch.h | src/llama-batch.cpp, src/llama-batch.h | no |
| vocab.cpp | src/llama-vocab.cpp | no |
| unicode.cpp | src/unicode.cpp | no |
| arch.cpp | src/llama-arch.cpp | no |
| ops.cpp, vec.cpp, vec.h, simd-mappings.h | ggml/src/ggml-cpu/ops.cpp, vec.cpp, vec.h, simd-mappings.h | no |
| unary-ops.cpp, ggml-cpu.c | ggml/src/ggml-cpu/unary-ops.cpp, ggml-cpu.c | no |
| sgemm.cpp, tiled.cpp | ggml/src/ggml-cpu/llamafile/sgemm.cpp, ggml/src/ggml-cpu/tiled/tiled.cpp | no |
| speculative.cpp | common/speculative.cpp | no |
| server-common.cpp | tools/server/server-common.cpp | no |

Float orders marked "(reference binary)" were read from the disassembly of the CPU build used for the
oracles (GCC 13.3, Release, `-O3 -march=native`, AVX-512 host), not from the C source: the compiler turns some
scalar loops into vector code or fused multiply-adds. See section 12.

### 0.2 Shapes and products

- Shapes are written in ggml order {ne0, ne1, ...}; ne0 is the contiguous dimension.
- A matrix weight with GGUF shape {n_in, n_out} holds n_out rows of n_in values. W·x is the vector y of length
  n_out with y[o] = Σ_i W[i, o]·x[i]: each output is the dot product of one row of W with x.
- A "wide" vector of width S = hc·E is hc streams of width E, stream s occupying elements [s·E, (s+1)·E).
  Weights of shape {E, hc} hold one column of E values per stream, stream s at elements [s·E, (s+1)·E).
- ⊙ is the elementwise product, σ the logistic sigmoid, [a; b] concatenation, ⌊·⌋ the floor.
- All activations are F32. Every elementwise operation rounds its result to F32 once. Where an order of
  operations matters it is spelled out; "f64" marks accumulations done in double precision.

### 0.3 Symbols

All GGUF keys carry the architecture prefix `qwen4exp.` (for example `qwen4exp.embedding_length`).

| Symbol | Meaning | Key |
|---|---|---|
| E | embedding width | embedding_length |
| L_all | all blocks, trunk plus MTP | block_count |
| L_mtp | MTP blocks (0 or 1) | nextn_predict_layers |
| L | trunk layers, L_all − L_mtp | |
| hc | residual streams | hyper_connection.count |
| R | HC low rank | hyper_connection.low_rank |
| S | wide residual width, hc·E | |
| H, H_kv, D | query heads, KV heads, head size | attention.head_count, attention.head_count_kv, attention.key_length |
| n_rot | rotated channels per head | rope.dimension_count |
| sec0..sec3 | IMRoPE sections | rope.dimension_sections |
| θ_b | RoPE base | rope.freq_base |
| H_i, d_i | indexer heads, indexer head size | attention.indexer.head_count, attention.indexer.key_length |
| B | indexer budget in cells | attention.indexer.top_k |
| P | compress ratio = cells per pool | attention.compress_ratios |
| d_k | Gated DeltaNet head size (q, k and v) | ssm.state_size |
| H_k, H_v | Gated DeltaNet key heads, value heads | ssm.group_count, ssm.time_step_rank |
| K_c | Gated DeltaNet conv kernel | ssm.conv_kernel |
| key_dim, value_dim, conv_dim | d_k·H_k, d_k·H_v, 2·key_dim + value_dim | value_dim must equal ssm.inner_size |
| n_exp, k_exp | experts, experts per token | expert_count, expert_used_count |
| F_e, F_s | expert width, shared-expert width | expert_feed_forward_length, expert_shared_feed_forward_length |
| N, G | PLE n-gram size, heads per n-gram | ple.ngram_size, ple.heads_per_ngram |
| H_p, d_p | PLE heads (N−1)·G, PLE row width | , embedding_length_per_layer_input |
| K_p | PLE conv kernel | ple.conv_kernel |
| ε | RMSNorm epsilon | attention.layer_norm_rms_epsilon |
| V | vocabulary size | tokenizer.ggml.tokens |

Two head-sharing rules coexist: in full attention, query head h reads KV head ⌊h/(H/H_kv)⌋ (consecutive query
heads share one KV head); in Gated DeltaNet, value head j reads key/query head j mod H_k (tiled).

## 1. GGUF

### 1.1 Identification

- `general.architecture` is `qwen4exp` (upstream: arch.cpp:50). Qwen4 has no architecture of its own: the PR
  changes the converter, the `qwen4` pre-tokenizer, the template, the chat parser, adds the 40-layer model type
  (qwen4exp.cpp:168-172) and a dense SwiGLU path for `expert_count` 0 (qwen4exp.cpp:301-306, 1228-1237); see
  `ref/llama.cpp-qwen4/pr-33626-c1ba741d.diff`.
- Maya's rule (plan step 2.3): a `qwen4exp` file is Qwen4, and goes to this engine, when any of three signals
  holds: `tokenizer.ggml.pre` is `qwen4`; the embedded chat template renders a thinking-off generation prompt
  ending in `<think></think>`, or contains the `<|im_start|>tool` turn; L = block_count − nextn_predict_layers
  is not 48. Otherwise it is Qwen3.8 and stays on that engine. An MTP-only file and a lone PLE table are not
  models. A dense file (`expert_count` absent or 0, or no `blk.0.ffn_gate_inp.weight`) is refused.

### 1.2 How keys are read

- A scalar key must have exactly the GGUF type of its field: UINT32 for counts, FLOAT32 for floats, STRING,
  BOOL. Any other type fails with "key %s has wrong type %s but expected type %s" (upstream: loader.cpp:169-170).
  A missing required key fails with "key not found in model: %s" (loader.cpp:433, 469).
- "u32 or per-layer" keys accept a UINT32 scalar, which applies to every layer, or an array of exactly L_all entries;
  another length fails with "key %s has wrong array length; expected %u, got %u" (loader.cpp:483). The array
  elements may be BOOL, UINT32 or INT32, and BOOL becomes 0 or 1 (loader.cpp:367-372, 395-399). Other element types
  fail with "%s has wrong array element type %s" (loader.cpp:380); non-array-able types with "%s is not a
  string/float32/uint32/int32/uint64 array" (loader.cpp:377).
- Fixed-capacity arrays longer than their capacity fail with "array length %u for key %s exceeds max %u"
  (loader.cpp:384). The capacities are 512 layers, 8 n-gram multipliers and 64 PLE heads (hparams.h:11-14).
- UINT64 arrays accept only UINT64 elements (loader.cpp:373).
- Keys not listed here are not read for this architecture. In particular `attention.scale`,
  `expert_weights_scale`, `expert_weights_norm` and `expert_gating_func` have no effect: the attention scale is
  always 1/sqrt(D), and the router is always softmax followed by renormalisation (qwen4exp.cpp:1072, 1239-1250).

### 1.3 Keys

| Key | Type | Required, default | Use | upstream |
|---|---|---|---|---|
| context_length | u32 | required | training context, no effect on the maths | model.cpp:1608 |
| embedding_length | u32 | required | E | model.cpp:1610 |
| block_count | u32 | required, 1..512 (assert) | L_all | model.cpp:1622-1623 |
| nextn_predict_layers | u32 | 0; ≤ L_all (assert) | L_mtp; L = L_all − L_mtp | model.cpp:1624-1625, hparams.cpp:362-364 |
| expert_count | u32 | 0 | n_exp; 0 is the dense variant (refused) | model.cpp:1626 |
| expert_used_count | u32 or per-layer | 0; ≤ n_exp, > 0 with experts (asserts) | k_exp | model.cpp:1628, 1656-1659 |
| expert_group_count, expert_group_used_count | u32 | 0 | group routing, active when the group count is above 1; Maya refuses that | model.cpp:1629-1630, 1660-1665 |
| feed_forward_length | u32 or per-layer | 0 | fallback for F_e and F_s | model.cpp:1692 |
| expert_feed_forward_length | u32 or per-layer | optional; else feed_forward_length / max(k_exp, 1) | F_e (layer 0's value sizes every layer) | qwen4exp.cpp:27, 229 |
| expert_shared_feed_forward_length | u32 | optional; else feed_forward_length | F_s | qwen4exp.cpp:28, 230 |
| attention.head_count | u32 or per-layer | optional in the loader; Maya requires it | H | model.cpp:1693 |
| attention.head_count_kv | u32 or per-layer | H | H_kv | model.cpp:1699-1701 |
| attention.key_length, attention.value_length | u32 | E/H | D; both must be equal (assert) | model.cpp:1747-1751, qwen4exp.cpp:464 |
| attention.layer_norm_rms_epsilon | f32 | required | ε, used by every RMSNorm | qwen4exp.cpp:29 |
| rope.dimension_count | u32 | D | n_rot | model.cpp:1754-1756 |
| rope.dimension_sections | array of exactly 4 (INT32 or UINT32), or one INT32 scalar | required | sec0..sec3 | qwen4exp.cpp:31 |
| rope.freq_base | f32 | 10000 | θ_b | model.cpp:1711-1712 |
| rope.scaling.type, rope.scaling.factor, rope.scale_linear, rope.scaling.attn_factor, YaRN keys | | none | Maya refuses anything but no scaling (factor 1, attn_factor 1) | model.cpp:1714-1740 |
| rope.section_order | string | "tyxz" | order of the 4 position components of embedding rows | model.cpp:1719-1723 |
| ssm.conv_kernel | u32 | required, > 0 | K_c | qwen4exp.cpp:33, 38 |
| ssm.inner_size | u32 | required, > 0 | must equal value_dim (graph assert) | qwen4exp.cpp:34, 39, 1110-1112 |
| ssm.state_size | u32 | required, > 0 | d_k | qwen4exp.cpp:35, 40 |
| ssm.time_step_rank | u32 | required, > 0 | H_v | qwen4exp.cpp:36, 41 |
| ssm.group_count | u32 | required, > 0 | H_k | qwen4exp.cpp:37, 42 |
| hyper_connection.count | u32 | required, > 1 | hc | qwen4exp.cpp:45, 49-52 |
| hyper_connection.low_rank | u32 | required, > 0 | R | qwen4exp.cpp:46, 53 |
| attention.indexer.head_count | u32 | required, > 0 | H_i | qwen4exp.cpp:56, 59 |
| attention.indexer.key_length | u32 | required, > 0 | d_i | qwen4exp.cpp:57, 60 |
| attention.indexer.top_k | u32 | required, > 0 | B | qwen4exp.cpp:58, 61 |
| attention.compress_ratios | u32 or per-layer | all 0 | P per layer; 0 = dense attention | qwen4exp.cpp:62-79 |
| attention.recurrent_layers | per-layer array (BOOL, UINT32 or INT32), or one UINT32 scalar | optional | layer il is Gated DeltaNet iff entry ≠ 0 | qwen4exp.cpp:152 |
| full_attention_interval | u32 | 4; > 0 | used when recurrent_layers is absent | qwen4exp.cpp:153-158 |
| ple.layers | UINT32 or INT32 array | absent or empty = no PLE | the PLE layer (0-based) | qwen4exp.cpp:89-104 |
| ple.ngram_size | u32 | required with PLE; 2..8 | N | qwen4exp.cpp:106, 121-123 |
| ple.heads_per_ngram | u32 | required with PLE | G; H_p = (N−1)·G must be 1..64 | qwen4exp.cpp:107, 116, 124-126 |
| ple.conv_kernel | u32 | required with PLE, > 0 | K_p | qwen4exp.cpp:108, 113 |
| ple.eos_token_id | u32 | required with PLE | the window reset token | qwen4exp.cpp:109 |
| ple.image_token_id | u32 | optional, 0 = absent | stands in for embedding rows | qwen4exp.cpp:111 |
| embedding_length_per_layer_input | u32 | required with PLE, > 0 | d_p | qwen4exp.cpp:112, 114 |
| ple.layer_multipliers | UINT64 array, N..8 entries | required with PLE | μ_0..μ_{N−1} | qwen4exp.cpp:128, 132 |
| ple.head_offsets | UINT64 array, H_p..64 entries | required with PLE | o_h | qwen4exp.cpp:129, 135-148 |
| ple.head_vocab_sizes | UINT64 array, H_p..64 entries | required with PLE | v_h | qwen4exp.cpp:130, 135-148 |

Derived rules:

- Layer kinds (qwen4exp.cpp:151-159). With `attention.recurrent_layers` present, layer il is linear (Gated
  DeltaNet) iff its entry is non-zero. Otherwise layer il is linear iff il < L and (il+1) mod interval ≠ 0, with
  interval = `full_attention_interval` (default 4). MTP blocks are never linear. Every other layer is a full
  attention layer.
- Compress ratio (qwen4exp.cpp:65-79). All non-zero entries of `attention.compress_ratios` must be equal; that
  value is P. P must be above 1 and divide B. The converter writes 0 for linear layers and P for every other
  layer, the MTP block included (qwen4exp.py:127-133).
- PLE (qwen4exp.cpp:85-149, 161-166). `ple.layers` must list exactly one layer, it must be below L_all and it
  must be a linear layer. Each head h must satisfy v_h > 0, o_h ≤ 2^31−1, v_h ≤ 2^31−1 and o_h + v_h ≤ 2^31−1.
  Arrays may be longer than required; only the first N (multipliers) or H_p (heads) entries are used.
- The converter writes no PLE key at all when the checkpoint has no PLE layer, and an MTP-only file carries none
  (qwen4exp.py:135-140).

### 1.4 Tensors

Notation: "opt" = optional, "merged or split" = the merged tensor is tried first and the split pair is required
only when it is absent (qwen4exp.cpp:241-255). The tensor names are in upstream: arch.cpp:550-909.

Global tensors (qwen4exp.cpp:186-224):

| Name | Shape | Notes |
|---|---|---|
| token_embd.weight | {E, V} | required |
| output.weight | {E, V} | opt; token_embd is used when absent |
| output_hc_norm.weight | {E, hc} | head mixer gammas; any shape with E·hc elements is accepted |
| output_hc_down.weight | {S, R} | head mixer |
| output_hc_up.weight | {R, S} | head mixer |
| per_layer_token_embd.weight | {d_p, rows} | PLE only; rows ≥ max_h(o_h + v_h), else "%s has %ld rows, too few for the PLE head ranges (%ld)" |
| per_layer_token_embd.scale | {1}, F32 | opt; required for an F8_E4M3 table; not F32 fails with "%s must be F32" |

There is no `output_norm`: the head mixer is the output norm.

Per block il (qwen4exp.cpp:226-316), for every trunk layer and the MTP block:

| Name (prefix `blk.<il>.`) | Shape | Kind |
|---|---|---|
| hc_attn_norm.weight, hc_ffn_norm.weight | {E, hc} | all; reshape allowed |
| hc_attn_up.weight, hc_ffn_up.weight | {R, S} | all |
| hc_attn_down_inject.weight, or hc_attn_down.weight + hc_attn_inject.weight | {S, R+hc}, or {S, R} + {S, hc} | all; merged or split; merged rows 0..R−1 are down, R..R+hc−1 inject |
| hc_ffn_down_inject.weight, or hc_ffn_down.weight + hc_ffn_inject.weight | same | all |
| attn_q.weight | {E, 2·D·H} | full attention; per head h: rows [2hD, 2hD+D) query, [2hD+D, 2hD+2D) gate |
| attn_k.weight, attn_v.weight | {E, D·H_kv} | full attention |
| attn_output.weight | {D·H, E} | full attention |
| attn_q_norm.weight, attn_k_norm.weight | {D} | full attention |
| indexer.q_proj.weight | {E, H_i·d_i} | full attention |
| indexer.k_proj.weight | {E, d_i} | full attention |
| indexer.q_norm.weight, indexer.k_norm.weight | {d_i} | full attention |
| attn_qkv_gate.weight, or attn_qkv.weight + attn_gate.weight | {E, conv_dim + value_dim}, or {E, conv_dim} + {E, value_dim} | linear; merged rows: q, k, v, then z |
| ssm_conv1d.weight | {K_c, conv_dim} | linear; must be F32 (kernel assert, ops.cpp:10098) |
| ssm_dt.bias | {H_v} | linear |
| ssm_a | {H_v} | linear; holds A = −exp(A_log) (qwen.py:472-473) |
| ssm_beta_alpha.weight, or ssm_beta.weight + ssm_alpha.weight | {E, 2·H_v}, or {E, H_v} twice | linear; merged rows 0..H_v−1 beta, H_v..2H_v−1 alpha |
| ssm_norm.weight | {d_k} | linear |
| ssm_out.weight | {value_dim, E} | linear |
| ple_key.weight | {E, S} | PLE layer |
| ple_value.weight | {E, E} | PLE layer |
| ple_norm_key.weight, ple_norm_query.weight, ple_norm_conv.weight | {E, hc} | PLE layer; reshape allowed |
| ple_conv1d.weight | {K_p, 1, S} | PLE layer; reshape allowed; tap k of channel c at element c·K_p + k |
| ffn_gate_inp.weight | {E, n_exp} | MoE |
| ffn_gate_up_exps.weight, or ffn_gate_exps.weight + ffn_up_exps.weight | {E, 2·F_e, n_exp}, or {E, F_e, n_exp} twice | MoE; merged rows 0..F_e−1 gate, F_e..2F_e−1 up |
| ffn_down_exps.weight | {F_e, E, n_exp} | MoE |
| ffn_gate_inp_shexp.weight | {E} | shared expert gate (one row) |
| ffn_gate_shexp.weight, ffn_up_shexp.weight | {E, F_s} | shared expert |
| ffn_down_shexp.weight | {F_s, E} | shared expert |

MTP block extras, il = L (qwen4exp.cpp:322-333): `nextn.eh_proj.weight` {2E, E}, `nextn.enorm.weight` {E},
`nextn.hnorm.weight` {E, hc} (reshape allowed), `nextn.hc_head_norm.weight` {E, hc}, `nextn.hc_head_down.weight`
{S, R}, `nextn.hc_head_up.weight` {R, S}.

Presence rules (model.cpp:4248-4266, qwen4exp.cpp:182): the trunk tensors are not required when
`blk.0.hc_attn_norm.weight` is absent (an MTP-only file); the MTP tensors are not required when
`nextn.eh_proj` is absent; when MTP is not loaded, the MTP tensors are skipped.

### 1.5 Refusal rules

Tier A, llama.cpp fails the load with an error (Maya refuses with the same condition):

1. Any key rule of 1.2 and 1.3: wrong scalar type, wrong array length or element type, too long arrays,
   missing required keys, the "> 0" and "> 1" checks ("%s must be greater than zero, got %u",
   "%s must be greater than one, got %u", qwen4exp.cpp:10-14, 49-52).
2. "QSA layers must share one compress ratio, got %u and %u"; "QSA needs a compress ratio above 1 that divides
   the budget, got %u and %u" (qwen4exp.cpp:65-79).
3. "%s lists %u layers, but only one PLE layer is supported"; "PLE layer %u is out of range"; "PLE n-gram size %u
   is out of range"; "PLE head count %u is out of range"; "%s has %u entries, but at least %u are required";
   "PLE head %u range does not fit the int32 row index"; "PLE layer %u is not a linear attention layer"
   (qwen4exp.cpp:17-24, 89-147, 160-165).
4. A missing required tensor ("%s: tensor '%s' not found", loader.cpp:947-979) or a wrong shape ("%s: tensor
   '%s' has wrong shape; expected %s, got %s", loader.cpp:1003-1008; "reshape allowed" tensors only need the
   same element count).
5. Tensors in the file that the architecture does not create: "%s: wrong number of tensors; expected %d, got %d"
   (loader.cpp:1574-1580).
6. Too few PLE table rows, a non-F32 PLE scale (qwen4exp.cpp:209-222); FP8 or NVFP4 weights without a `.scale`
   (loader.cpp:1348, 1568).

Tier B, llama.cpp loads the file but then aborts or misbehaves; Maya refuses at load with a clear message:

1. `attention.head_count` missing or 0; key_length ≠ value_length (asserts at qwen4exp.cpp:464, 1026);
   H not a multiple of H_kv; H_v not a multiple of H_k (delta-net-base.cpp:24); value_dim ≠ ssm.inner_size
   (qwen4exp.cpp:1110-1112).
2. `ssm_conv1d` not F32 (ops.cpp:10098).
3. n_rot odd or > D; n_rot > d_i (the indexer heads are rotated with n_rot, ops.cpp:6486-6491); the section sum
   larger than the head width of D or d_i (ops.cpp:6363).
4. H_p·d_p ≠ E (the PLE embedding feeds `ple_key` {E, S}; no load check, the product asserts).
5. K_p = 1 (no PLE history row is allocated, hparams.cpp:283-290, but the graph reads one).
6. L_mtp > 1 (graph assert, qwen4exp.cpp:592); an `attention.recurrent_layers` entry that marks the MTP block as
   linear (the MTP graph always builds an attention block, qwen4exp.cpp:654, 1026).
7. `attn_qkv.weight` present on a full-attention layer (it loads and leaves the separate weights empty; the graph
   then fails); q/k/v biases (they load and are ignored).
8. Per-layer `expert_used_count` or `expert_feed_forward_length` arrays that are not uniform (only layer 0's
   values are used for selection and sizes, see 7).

Tier C, Maya policy (not llama.cpp behaviour):

1. `expert_count` 0 (dense Qwen4) and `expert_group_count` > 1.
2. Any RoPE scaling (type other than none or linear, factor ≠ 1, attn_factor ≠ 1, YaRN keys).
3. Weight `.scale` or `.input_scale` tensors other than `per_layer_token_embd.scale`, `prism.hadamard.*` keys
   (model.cpp:2167, 2510-2560).
4. Quantised KV caches (llama.cpp then rotates q, k and v with a Hadamard matrix, qwen4exp.cpp:968-977); FP8
   caches are refused by llama.cpp itself for this architecture (context.cpp:4547-4549).
5. A file without trunk tensors (MTP-only, allowed by llama.cpp when L_mtp > 0, model.cpp:4252-4259).

### 1.6 Model file sets

A model may come as several files (upstream: loader.cpp, the `llama_model_loader` constructor; model.cpp:4248-4266
for MTP-only and trunk-only files). These files are not vendored; the line numbers are from a checkout at c1ba741d.
The rules, in our words:

1. The first file given carries the model's keys. Repeated paths count once.
2. Numbered parts: when the first file has `split.count` > 1 it must be part 1 (`split.no` = 0). Both keys are
   u16, as any key of 1.2. If its name ends in `-00001-of-0000N.gguf` the other parts are found by that name in its
   directory; a path given with a part's file name stands for that part (loader.cpp:614-631). Otherwise all N
   parts must be given, in order. Every later part must hold `split.no` (u16) equal to its index.
3. Extra files (shards) are the paths given beyond the numbered parts. A tensor may appear in only one file, except
   that a PLE table file replaces the table of the numbered parts.
4. A PLE table file holds exactly one tensor, `per_layer_token_embd.weight` (loader.cpp:647-649). When one is given,
   a numbered part that holds only the table is skipped, and a numbered part that cannot be opened is taken to have
   held only the table. The latter is accepted only if no part that was read holds the table, at most one part
   is skipped or missing, and the parts read hold `split.tensors.count` - 1 tensors. Otherwise the load fails
   (for a missing part, with the error of opening it).
5. Without extra files, the parts must hold exactly `split.tensors.count` tensors.
6. A file with an MTP block and no `blk.0.hc_attn_norm` is MTP-only, used as a separate draft model
   (common/speculative.cpp); a file without the nextn tensors is trunk-only and runs without drafting
   (model.cpp:4248-4266, presence rules of 1.4).

## 2. Primitive operations: exact CPU semantics

This section fixes what each building block computes on the reference binary, so that the later sections can
use the building blocks by name. fl(·) rounds to F32 (round to nearest even); fma(a, b, c) is a·b + c with one
rounding. "In order" means index order 0, 1, 2, ... unless said otherwise.

### 2.1 RMSNorm

For a row x of n values, weight γ and epsilon ε (upstream: ops.cpp:4258-4290):

1. S = Σ_i fl(x_i·x_i), each square rounded to F32 and then added in order in double precision.
2. m = F32(S / n), the division done in double precision.
3. r = fl(1 / fl(sqrtf(fl(m + ε)))).
4. y_i = fl(fl(x_i·r)·γ_i). Without a weight, y_i = fl(x_i·r).

The CPU backend fuses RMSNorm with the following weight multiply (ggml-cpu.c:3236-3251); the fused and unfused
forms give the same bits. Every norm in the model is this one with ε = `attention.layer_norm_rms_epsilon`:
HC norms, PLE norms, q/k norms, indexer norms, `ssm_norm`, `nextn.enorm`, `nextn.hnorm`. The converter stores
zero-centred gammas as 1 + w (qwen.py:478-479 for every `norm.weight` except the Gated DeltaNet
`linear_attn.norm.weight`; qwen4exp.py:206-210 for the PLE and indexer norms; see the comment at qwen4exp.cpp:374),
so the engine multiplies by the stored value as is.

"Grouped" norms (HC, PLE, `nextn.hnorm`) apply this per stream: each of the hc blocks of E values is one row, and
stream s uses column s of the {E, hc} weight.

### 2.2 L2 norm of the Gated DeltaNet q and k

For a head vector x of d = d_k values (models.h:14-18): y_i = fl(fl(x_i·r')·c), where r' is step 3 of 2.1 with
ε' = fl(ε / d) in place of ε, and c = fl(1 / sqrtf(d)). This is x/sqrt(‖x‖² + ε) up to rounding.

### 2.3 Scalar functions

From unary-ops.cpp, applied element by element with the C library (glibc libm):

- σ(x) = fl(1 / fl(1 + expf(−x))) (unary-ops.cpp:31-33).
- softplus(x) = x if x > 20, else log1pf(expf(x)) (unary-ops.cpp:80-82).
- sgn(x) = +1 for x > 0, −1 for x < 0, else 0 (unary-ops.cpp:7-9); |x| = fabsf(x) (unary-ops.cpp:3-5); sqrtf
  (unary-ops.cpp:51-53); clamp(x; lo, hi) = max(min(x, hi), lo) (ops.cpp:6176-6207).

SiLU and SwiGLU are vectorised (vec.cpp:459-498, 500-540): within each row of the tensor (ne0 contiguous
values), the values in complete 16-value blocks counted from the row start (vec.cpp:462, 503) use the SIMD
exponential of vec.h:1230-1255, an approximation whose maximum error the comment at vec.h:1227 gives as 1.45358
plus 0.5 ulp (inputs above 88.38 give +inf, below −103.97 give 0); the last (row length mod 16) values use libm
expf (vec.cpp:495-496, 537-538). silu(x) = fl(x / fl(1 + exp(−x))); swiglu(g, u) =
fl(silu(g)·u). The softmax exponentials (2.4) follow the same split. Row lengths: R for the HC low-rank
activation, conv_dim for the Gated DeltaNet conv output, S for the PLE conv output, F_e for each (expert, token),
F_s for the shared expert.

### 2.4 Softmax

For a row w of n values with scale c and an optional additive mask (ops.cpp:5985-6040, vec.cpp:704-779):

1. w_i = fl(w_i·c); with a mask, w_i = fl(w_i + mask_i).
2. M = max_i w_i.
3. e_i = exp(fl(w_i − M)), SIMD exponential for indices below 16·⌊n/16⌋, libm expf above.
4. Z: each 16-value block is summed in F32 by the 16-to-1 tree of 2.5 and the block sum is added in double
   precision; tail values are added one by one in double precision.
5. p_i = fl(e_i·F32(1/Z)), 1/Z computed in double and rounded to F32 once.

Used by attention (c = fl(1/sqrtf(D)), the mask of 6.3 or 6.6) and by the MoE router (c = 1, no mask).

### 2.5 Dot products and matrix products

Each output of a matrix product is one dot product of a weight row with an activation column, done by one of two
kernels on the reference binary (F32 weights, AVX-512, `-O3 -march=native`):

- tinyBLAS (sgemm.cpp:564-677): 16 lanes; lane l accumulates with FMA the products of the indices i ≡ l (mod 16)
  in increasing order, the last partial block being loaded with zero padding; then the lanes are reduced by a
  fixed tree: t_l = a_l + a_{l+8} (l < 8), u_l = t_l + t_{l+4} (l < 4), v_0 = u_0 + u_2, v_1 = u_1 + u_3, result
  = v_0 + v_1 (sgemm.cpp:275-277, `_mm512_reduce_add_ps` as GCC implements it).
- vec_dot (vec.cpp:11-137, simd-mappings.h:473-512): with n_b = n − (n mod 64), four 16-lane accumulators A_0..A_3,
  where A_j lane l accumulates with FMA the indices i = 64b + 16j + l < n_b; then B = (A_0 + A_2) + (A_1 + A_3)
  lane by lane and the same 16-to-1 tree; then the leftover indices n_b..n−1 are added to that F32 sum in order.
  In the reference binary the leftovers are computed as rounded products added in order for the first
  4·⌊(n − n_b)/4⌋ of them (vector blocks of 8, then one of 4), and the last (n mod 4) are fused into the
  running sum with FMA (read from the disassembly). For n < 64 the sum starts from 0 and only the leftover rule
  applies.

Which kernel runs (ggml-cpu.c:1396-1417, sgemm.cpp:4355-4359, 574-614):

- A dense weight product uses tinyBLAS when the activation matrix is contiguous, the product has n ≥ 2 columns
  (tokens) and m ≡ 0 (mod 4) output rows; otherwise vec_dot. The tile shape tinyBLAS picks does not change the
  per-output order, and neither does the thread count.
- Expert products (MUL_MAT_ID) always use vec_dot (ggml-cpu.c:1575-1630).
- In attention, the scores use vec_dot over D (the query is a permuted view); the value product runs over n_kv
  cells and follows the dense rule above with n = tokens and m = D.
- The tiled path (tiled/tiled.cpp:605-643) only handles K-quant and IQ weights and does not apply to F32, F16,
  BF16 or Q8_0.

Weight types: F16 weights keep F32 activations (the F16 vec_dot type is F32 in this tree, ggml-cpu.c:225-230).
tinyBLAS widens F16 weights and keeps the F32 order (sgemm.cpp:4501-4517), but the F16 vec_dot (vec.cpp:380-457)
has its own order: 64-blocks into four accumulators, then 16-blocks into the first, (A_0 + A_1) + (A_2 + A_3), the
16-to-1 tree, then the leftovers added in double. BF16 weights round the activations to BF16 first; quantised
weights quantise the activations to Q8_0 or Q8_K. The bit-level claims of this document are for F32 weights.

### 2.6 Other reductions and elementwise operations

- Elementwise add, multiply, divide and scale round once each. A scale by a constant uses the constant rounded to
  F32 first (1/hc, 1/P, 1/sqrtf(E), ...).
- sum_rows adds in order in double precision and rounds the total once (vec.h:1687-1697).
- argsort and top_k are described where they are used (6.6; section 7, item 2).

### 2.7 Short causal convolution

The Gated DeltaNet conv (ssm_conv, ops.cpp:10081-10132) computes, per channel and token, Σ_{k=0}^{K−1}
s_{t+k}·w_k over a window s of the padded input, accumulated in F32 from zero in tap order. In the reference
binary the first 4·⌊K/4⌋ taps are rounded products added in order and the last (K mod 4) taps are fused with FMA:
for K = 4 the result is fl(fl(fl(p_0 + p_1) + p_2) + p_3) with p_k = fl(s_{t+k}·w_k). The PLE conv (4.3) is a
matrix product with one output row, so it uses vec_dot of length K_p, which follows the same leftover rule.

## 3. Embedding and hyper-connections

### 3.1 Embedding

e_t is row x_t of `token_embd.weight`, widened to F32, with no scaling (qwen4exp.cpp:485, graph.cpp:2829-2996;
`embedding_scale` is not read). The wide residual starts as hc copies: h_s = e_t for every stream s
(qwen4exp.cpp:499-503).

### 3.2 Mixer

mix(h; γ, W_down, W_up, W_inj or W_di, il) maps the wide residual h ∈ R^S to a block input m ∈ R^E and, when an
inject weight exists, scatter logits j ∈ R^hc (qwen4exp.cpp:361-428). With c_hc = fl(1/hc):

1. x̂_s = RMSNorm(h_s)·γ_s for each stream (grouped norm, 2.1); x̂ = [x̂_0; ...; x̂_{hc−1}] ∈ R^S.
2. Merged weight W_di {S, R+hc}: [ℓ; j] = fl((W_di·x̂)·c_hc), ℓ the first R outputs, j the last hc
   (qwen4exp.cpp:381-389). Split weights: ℓ = fl((W_down·x̂)·c_hc) and j = fl((W_inj·x̂)·c_hc)
   (qwen4exp.cpp:391, 422-425). The two forms give the same values only if the matrix kernel (2.5) is the same:
   the merged product has R + hc output rows, the split ones R and hc.
3. u = silu(ℓ) ∈ R^R; g = W_up·u ∈ R^S, g_s its stream s (qwen4exp.cpp:393-394).
4. m[e] = c_hc·Σ_s x̂_s[e]·σ(g_s[e]):
   - Fused form, used for every mixer with il ≥ 0, that is all trunk and MTP mixers
     (qwen4exp.cpp:398-403, ops.cpp:11737-11755, enabled on CPU by default, context.cpp:309-316, 646-716;
     reference binary: libm expf, then one vfmadd231ss per stream):
     a = 0; for s = 0..hc−1: a = fma(x̂_s[e], σ(g_s[e]), a); m[e] = fl(c_hc·a).
   - Unfused form, used only by the trunk head mixer (il = −1, qwen4exp.cpp:404-419):
     q_s = fl(x̂_s[e]·σ(g_s[e])); a = q_0; a = fl(a + q_s) for s = 1..hc−1; m[e] = fl(a·c_hc).

### 3.3 Combine

With block output b ∈ R^E and scatter logits j (qwen4exp.cpp:430-458): w_s = fl(2·σ(j_s)) (the doubling is exact)
and h'_s[e] = fl(h_s[e] + fl(b[e]·w_s)) for every stream. The fused kernel (ops.cpp:11829-11848) and the unfused
graph give the same bits: without a comb matrix the reference binary computes a separate multiply and add (its
only FMA is in the comb loop, which qwen4exp does not use). A zero inject logit gives w_s = 1: a plain residual add.

### 3.4 Trunk layer and head

For il = 0..L−1 (qwen4exp.cpp:507-563):

1. If il is the PLE layer: h ← PLE(h) (section 4).
2. (m, j) = mix(h; `blk.il.hc_attn_*`).
3. b = GatedDeltaNet(m) on a linear layer (section 5), else Attention(m) (section 6).
4. h ← combine(h, b, j).
5. (m', j') = mix(h; `blk.il.hc_ffn_*`).
6. b' = FFN(m') (section 7).
7. h ← combine(h, b', j').

After the last layer, h is the MTP input h_nextn (S values per token, qwen4exp.cpp:565-568). The head is
(y, −) = mix(h; `output_hc_norm`, `output_hc_down`, `output_hc_up`, no inject, il = −1), unfused, and the logits are
W_out·y with W_out = `output.weight`, or `token_embd.weight` when the file has no output tensor
(qwen4exp.cpp:576-587, 194-197).

Row cropping: when not every token needs logits, the last layer drops the other rows after its token mixer and
before its first combine (qwen4exp.cpp:535-543; when the MTP needs every row, after h_nextn instead, 570-574,
graph.h:1194-1202). This changes no value of a kept row, but it changes the column count of the later products,
which can switch their kernel (2.5; section 12, item 6).

## 4. PLE: n-gram per-layer embeddings

Only the layer listed in `ple.layers` has this module. It runs on the wide residual before that layer's token
mixer (qwen4exp.cpp:514-516) and needs the recurrent cache row of a linear layer for its conv history.

### 4.1 The n-gram window

For a token at position p of sequence q (qwen4exp.cpp:1311-1370):

1. c_0 is the token id. For an embedding row (multimodal input) it is img_tok = `ple.image_token_id` when that
   key is non-zero, else `ple.eos_token_id` (qwen4exp.cpp:1317-1323, 118-120).
2. The predecessor at distance s (s = 1..N−1) is the token held by the KV cell of sequence q with the largest
   position ≤ p − s; when several cells share that position the highest cell index wins; there is none when
   p − s < 0 or no such cell exists (kv-cache.cpp:2196-2213, kv-cells.h:395-411). The cells already contain the
   current ubatch (kv-cache.cpp:2169-2170). A cell stores the token id of a text row and img_tok for an embedding
   row (kv-cache.cpp:1197-1205). In an embedding or mixed ubatch the target position is taken by ubatch order
   instead: the position of the token s places earlier among the ubatch's tokens of q, or, before the first
   one, that first token's position minus the shortfall (kv-cache.cpp:2177-2207).
3. Cut (qwen4exp.cpp:1344-1356): c_s is the predecessor at distance s as long as no predecessor at distance
   1..s is missing or equal to EOS. From the first missing or EOS predecessor on, c_s = EOS for every larger
   s (the EOS predecessor itself also reads EOS). The token's own c_0 never cuts.

A token that belongs to more than one sequence aborts the graph (qwen4exp.cpp:1336-1339).

For one text sequence this reduces to: c_s = the token at position p − s when p ≥ s and no EOS occurs at
positions p − s..p − 1; otherwise EOS from the first missing or EOS position on.

### 4.2 Hash and gather

With μ_j = `ple.layer_multipliers`[j], o_h = `ple.head_offsets`[h], v_h = `ple.head_vocab_sizes`[h], all
unsigned 64-bit (qwen4exp.cpp:1358-1369):

- for n = 2..N: z_n = (c_0·μ_0) XOR (c_1·μ_1) XOR ... XOR (c_{n−1}·μ_{n−1}), each product taken modulo 2^64 with
  c_j as an unsigned 64-bit value;
- for g = 0..G−1, head h = (n−2)·G + g reads table row r_h = (z_n mod v_h) + o_h (it fits in int32 by the load
  checks of 1.3).

The PLE input of the token is the concatenation z = [T(r_0); T(r_1); ...; T(r_{H_p−1})] ∈ R^{H_p·d_p}, head h at
elements [h·d_p, (h+1)·d_p), where T(r) is row r of `per_layer_token_embd.weight` converted to F32; when
`per_layer_token_embd.scale` exists, every value is then multiplied by that scalar, rounded once
(qwen4exp.cpp:1419-1440). H_p·d_p must equal E (tier B, item 4).

### 4.3 Module

Inputs: the wide residual h (S values) and z. With c_E = fl(1/sqrtf(E)) (qwen4exp.cpp:1442-1514):

1. κ = W_key·z ∈ R^S (`ple_key`), v = W_val·z ∈ R^E (`ple_value`) (lines 1450-1451).
2. Grouped norms (2.1): k̂_s = RMSNorm(κ_s)·γ^key_s, q̂_s = RMSNorm(h_s)·γ^query_s, for each stream s
   (lines 1454-1460).
3. a_s = fl(F32(Σ_e fl(k̂_s[e]·q̂_s[e]))·c_E): the products are rounded to F32, summed in order in double
   precision and rounded once (sum_rows), then scaled (lines 1463-1464).
4. gate_s = σ(sgn(a_s)·sqrtf(max(|a_s|, 1e-6f))): the clamp has upper bound +inf, and the product with sgn is
   exact (lines 1466-1467).
5. u_s = fl(v·gate_s): the same E values scaled per stream (lines 1471-1474).
6. n_s = RMSNorm(u_s)·γ^conv_s (lines 1477-1480).
7. Causal depthwise conv dilated by N, over the S channels c = s·E + e (lines 1482-1507):
   y_c(t) = Σ_{k=0}^{K_p−1} w_c[k]·n_c(t − (K_p−1−k)·N), where w_c[k] is element c·K_p + k of `ple_conv1d` and
   values before the current ubatch come from the state (4.4). It is computed as a matrix product with one
   output row, so each y_c(t) is a vec_dot of length K_p over k = 0..K_p−1 (2.5): the taps in groups of four as
   rounded products added in order, the last (K_p mod 4) taps fused.
8. o = silu(y), rows of S values (line 1509).
9. h' = fl(h + fl(u + o)) (line 1513).

### 4.4 State

Per sequence the PLE keeps, for each of the S channels, the last (K_p−1)·N values of n_c, oldest first, channel
after channel: (K_p−1)·N·S F32 values in the recurrent cache's PLE row (hparams.cpp:283-290). After a ubatch the
row holds the last (K_p−1)·N entries of [old row; this ubatch's values] for each channel (qwen4exp.cpp:1386-1417).
A new sequence starts from zeros.

## 5. Gated DeltaNet

Linear layers (1.3, layer kinds) replace attention by this block (qwen4exp.cpp:1095-1225). d = d_k throughout.

### 5.1 Projections, beta and decay

1. x = W_qkv·m ∈ R^{conv_dim} and z = W_z·m ∈ R^{value_dim}. The merged weight `attn_qkv_gate` gives both in one
   product, the first conv_dim outputs being x (qwen4exp.cpp:681-712). Within x: the q part (H_k·d values), the k
   part (H_k·d), the v part (H_v·d), each split into heads of d.
2. b = W_β·m ∈ R^{H_v}, α = W_α·m ∈ R^{H_v}; with the merged `ssm_beta_alpha` the first H_v outputs are b
   (qwen4exp.cpp:1118-1135).
3. β_j = σ(b_j) (line 1139).
4. γ_j = fl(softplus(fl(α_j + dt_j))·A_j), dt = `ssm_dt.bias`, A = `ssm_a` (lines 1142-1146). γ_j ≤ 0.

### 5.2 Short convolution

For each of the conv_dim channels c of x: y_c(t) = Σ_{k=0}^{K_c−1} w_c[k]·x_c(t − (K_c−1−k)), w_c[k] at element
c·K_c + k of `ssm_conv1d`, values before the ubatch from the conv state (zeros for a new sequence), summed in tap
order as in 2.7. Then x̄ = silu(y) over rows of conv_dim values (qwen4exp.cpp:1151-1170). The conv state keeps the
last K_c − 1 inputs x_c of each channel, oldest first, channel after channel ((K_c−1)·conv_dim values,
hparams.cpp:236-244).

### 5.3 Heads and L2 norm

q_i, k_i (i = 0..H_k−1) and v_j (j = 0..H_v−1) are the head slices of x̄ in the order of 5.1 (qwen4exp.cpp:1177-1194).
q̃_i = L2(q_i) and k̃_i = L2(k_i), 2.2 (qwen4exp.cpp:1201-1204, models.h:14-18).

### 5.4 Recurrence

Per sequence and value head j there is a d×d state M_j, stored as d rows of d values: element b·d + a, row b for
value index b, column a for key index a (ops.cpp:11386-11393). Value head j reads key and query head
i = j mod H_k (ops.cpp:11378-11379, tiled; delta-net-base.cpp:23-24 require H_v to be a multiple of H_k). With
c_d = fl(1/sqrtf(d)) (ops.cpp:11372), for each token in order (ops.cpp:11440-11481):

1. Decay: every element M ← fl(M·expf(γ_j)) (libm expf).
2. For each row b: δ_b = fl(fl(v_j[b] − D_b(k̃_i))·β_j), where D_b(x) is the vec_dot (2.5) of row b with x over
   a = 0..d−1. All δ are computed from the decayed state before any row changes.
3. For each row b and column a: M[b·d + a] = fma(k̃_i[a], δ_b, M[b·d + a]).
4. Output: o_j[b] = fl(D_b(q̃_i)·c_d), from the updated state.

The state after the ubatch's last token is written back (delta-net-base.cpp:287-319). The recurrent state row is
H_v·d² F32 values, head after head (hparams.cpp:246-273). With `rs_replay` (speculative rollback,
context.cpp:194-199) the kept tokens are replayed through steps 1-3 (ops.cpp:11395-11435), which gives the same
state as processing them in order.

### 5.5 Gated output

r_j = RMSNorm(o_j)·γ^ssm (one {d} weight shared by all heads, stored without the +1 fold), g_j = σ(z_j) with z
split into heads of d, out_j = fl(r_j·g_j) (qwen4exp.cpp:714-724: a sigmoid gate, where Qwen3.5 uses SiLU), and
the block output is W_ssm_out·[out_0; ...; out_{H_v−1}] (qwen4exp.cpp:1212-1221).

## 6. Full attention with QSA

Every layer that is not linear, and the MTP block, is a full-attention layer (qwen4exp.cpp:1018-1093). It uses
QSA (query-sparse attention with a lightning indexer) when its compress ratio is non-zero and the file has the
indexer tensors (line 1029), and plain causal attention otherwise.

### 6.1 Projections, norms and gate

1. F = W_q·m ∈ R^{2·D·H}. For query head h: q_h = F[2hD, 2hD + D) and gate_h = F[2hD + D, 2hD + 2D)
   (lines 1034-1059).
2. q_h ← RMSNorm(q_h)·γ^q (`attn_q_norm`, {D}, shared by heads) (line 1042).
3. K = W_k·m and V = W_v·m ∈ R^{D·H_kv}; k_g ← RMSNorm(k_g)·γ^k per KV head g; V has no norm (lines 1045-1062).
4. IMRoPE (6.2) on every q_h and k_g at the token's position (lines 1065-1066).
5. K and V are written to the token's KV cell; the scores then read every cell (6.7).

### 6.2 IMRoPE

RoPE type IMROPE (model.cpp:3987-3989) with `n_rot` rotated channels, four position components and the
sections sec0..sec3 (graph.cpp:1859-1880; kernel ops.cpp:6318-6439, 6486-6598). A text token at position p has
the components (t, h, w, e) = (p, p, p, 0) (llama-batch.cpp:199-217); an embedding row carries its own four.
There is no RoPE scaling: frequency scale 1, ext_factor 0, attn_factor 1 (model.cpp:2938-2954,
context.cpp:263-278), and no frequency-factor tensor.

For a head vector x of width W (D for attention, d_i for the indexer), with Θ = powf(θ_b, fl(−2/n_rot))
(ops.cpp:6503) and Σsec = sec0 + sec1 + sec2 + sec3:

1. Pair i = 0..n_rot/2 − 1 has the sector σ = i mod Σsec (ops.cpp:6368) and takes component h if σ mod 3 = 1 and
   σ < 3·sec1, else w if σ mod 3 = 2 and σ < 3·sec2, else t if σ mod 3 = 0 and σ < 3·sec0, else e
   (ops.cpp:6387-6396).
2. Its angle is φ_i = A_c(i) for that component c, where every component advances at every pair:
   A_c(0) = F32(p_c) and A_c(i+1) = fl(A_c(i)·Θ) (ops.cpp:6356-6359, 6414-6417). The angle is not p·Θ^i
   computed in one step.
3. cos_i = cosf(φ_i), sin_i = sinf(φ_i) (glibc libm; the reference binary computes both with one sincosf call),
   multiplied by mscale = 1 (exact).
4. NEOX pairing, channel i with channel i + n_rot/2 (reference binary, source ops.cpp:6423-6439, 6572):
   x'_i = fma(x_i, cos_i, −fl(x_{i+n_rot/2}·sin_i)) and x'_{i+n_rot/2} = fma(x_i, sin_i, fl(x_{i+n_rot/2}·cos_i)).
5. Channels n_rot..W−1 are copied unchanged (ops.cpp:6581-6594).

With the converter's default sections [11, 11, 10, 0] (qwen.py:740-753) the e component is never selected, so its
value does not matter.

### 6.3 Plain causal attention

Used when the layer has no QSA (graph.cpp:3197-3372, the non flash-attention path). For query head h the KV head
is g = ⌊h/(H/H_kv)⌋, consecutive query heads sharing one KV head. For every cell c < n_kv:

1. Score s_c = vec_dot over D of k_g(c) and q_h (2.5; the query is a permuted view, so this product never uses
   tinyBLAS) (graph.cpp:3312).
2. p = softmax(s; scale fl(1/sqrtf(D)), mask) (2.4; graph.cpp:3339, qwen4exp.cpp:1072). The mask is 0 for the cells
   of the token's sequence whose position is ≤ p, −inf for every other cell, including unused ones.
3. out_h[e] = Σ_c p_c·v_g(c)[e] for e < D, a matrix product with inner dimension n_kv in cell order (2.5:
   tinyBLAS when the ubatch has T ≥ 2 tokens and D mod 4 = 0, else vec_dot) (graph.cpp:3343-3349).
4. The heads are concatenated, head h at [h·D, (h+1)·D) (graph.cpp:3358-3361).

n_kv = min(cache size, max(256, roundup(u, 256))), u = one past the highest used cell (kv-cache.cpp:1316-1330).
The masked cells contribute p_c = 0, but their index still decides the lane and block of every product in step 3
(section 12, item 19).

### 6.4 QSA: the indexer cache and pooled keys

The indexer cache has one row of 2·d_i values per KV cell, cell for cell with the attention cache
(qwen4exp.cpp:472-476). For each token (qwen4exp.cpp:837-871):

1. The raw indexer key κ = W_ik·m ∈ R^{d_i} (`indexer.k_proj`, no norm, no rope) is written to the token's row
   as [κ; 0] (lines 838-843).
2. Pools (hybrid-idx.cpp:388-480; qwen4exp sets the "by order" mode, qwen4exp.cpp:80-83): the cells of a sequence
   are ranked by (position, cell index); ranks [jP, (j+1)P) form pool j once all P members exist. A pool is
   pooled once, by the ubatch that completes it, and its pooled key is kept in the second half of its last
   member's row (hybrid-idx.cpp:871-872).
3. Pooled key: r = κ_0 + κ_1 + ... + κ_{P−1}, the members' raw keys read back from the cache, added in rank order
   as a chain of F32 additions; then r ← fl(r·fl(1/P)); r ← RMSNorm(r)·γ^ik (`indexer.k_norm`); then IMRoPE at the
   four components (p_0, y_0, x_0, p_0) of the first member, where y_0 and x_0 are the first member's stored 2D
   components, which are (p_0, p_0) for text (qwen4exp.cpp:853-863, hybrid-idx.cpp:884-890, kv-cache.cpp:1189-1195).
   For text that is (p_0, p_0, p_0, p_0); a text token's own fourth component is 0 (doubt D1).

### 6.5 QSA: the indexer score

1. Query: Q_i = W_iq·m ∈ R^{H_i·d_i} (`indexer.q_proj`), split into H_i heads of d_i, each RMSNorm·γ^iq
   (`indexer.q_norm`) and IMRoPE at the token's position (qwen4exp.cpp:873-877).
2. Pool list (hybrid-idx.cpp:855-935): the pools of the sequences present in the ubatch, sequence by sequence in
   increasing id, each in rank order; padded with unused entries to n_pool = max(64, roundup(n + 1, 64))
   (hybrid-idx.cpp:365-367), n being the real pool count.
3. Visibility (hybrid-idx.cpp:937-969): for a token at position p of sequence q, the visible pools are the pools of
   q whose last member's position is ≤ p; with increasing positions these are the first min(#pools, ⌊(r+1)/P⌋)
   pools, r being the token's rank. The pool mask is 0 there and −inf elsewhere (F16 storage, exact).
4. Score of pool π (ops.cpp:12752-12801, qwen4exp.cpp:879-883): a = 0; for each indexer head j in order:
   a = fma(max(dot_j, 0), c_i, a), where dot_j is the vec_dot over d_i of query head j and the pooled key of π
   (2.5) and c_i = fl(1/sqrtf(d_i)); the score is fl(a + mask_π). Ties at 0 are common: every head whose dot is
   negative contributes exactly 0.

### 6.6 QSA: selection

1. n_top = min(n_pool, B/P) (qwen4exp.cpp:885). The picked pools are the result of libstdc++ std::partial_sort of
   the indices 0..n_pool−1 by score, greater first, keeping the first n_top (ops.cpp:8906-8950): a heap of the
   first n_top indices, then each later index replaces the heap's current lowest only when its score is
   strictly greater. The order of the picks does not matter.
2. A pick whose score is not above −inf (an invisible or padding pool) is ignored (ops.cpp:11925-11936).
3. Tail: n_tail = (r + 1) mod P; the cells at ranks r, r−1, ..., r − n_tail + 1 (hybrid-idx.cpp:971-1002).
4. The kept set is the members of every used pick plus the tail cells; the selection mask is 0 on the kept cells
   and −inf on all other n_kv cells (ops.cpp:11871-11953, qwen4exp.cpp:889-902). It replaces the causal mask:
   every kept cell is at or before the token in its own sequence.

Consequences. While ⌊(r+1)/P⌋ ≤ B/P, that is r + 1 < B + P, every visible pool is picked and the kept set is all
ranks 0..r: QSA then equals causal attention. Beyond that, at most B/P pools plus the tail are kept. When
(r + 1) mod P = 0 the tail is empty and the token's own cell is the last member of its newest pool, which may
not be picked (doubt D14).

### 6.7 QSA attention

The same as 6.3 with the selection mask in place of the causal mask: scores over all n_kv cells, softmax with
scale fl(1/sqrtf(D)), the value product over all n_kv cells in cell order (qwen4exp.cpp:959-1016). The selected
cell count n_sel (qwen4exp.cpp:804) only bounds the flash-attention kernel and does not change this path.

### 6.8 Output

out = [out_0; ...; out_{H−1}] ∈ R^{D·H}; attn = fl(out ⊙ σ(gate)) with gate = [gate_0; ...; gate_{H−1}]; the block
output is W_o·attn (qwen4exp.cpp:1083-1089).

## 7. MoE feed-forward

Every block (trunk and MTP) has the MoE FFN plus a shared expert (qwen4exp.cpp:1227-1281, graph.cpp:2425-2826).
For the block input x (E values per token):

1. Router: ℓ = W_r·x ∈ R^{n_exp} (`ffn_gate_inp`, the dense kernel rules of 2.5), π = softmax(ℓ) with scale 1
   and no mask (graph.cpp:2441, 2456).
2. Selection: the expert indices sorted by π, greater first, with std::sort (introsort; ops.cpp:8834-8884,
   comparator at 8877), the first k_exp kept (graph.cpp:2522). k_exp is the graph-wide expert_used_count.
3. Weights: w_i = π[e_i]; S = F32(Σ_i w_i) summed in order in double; S' = max(S, 6.103515625e-5) (a clamp at
   2^−14); w_i ← fl(w_i/S') (graph.cpp:2536-2568). No weight scale, bias or group routing applies (1.2).
4. Experts, each a vec_dot product (2.5, MUL_MAT_ID): g_i = W_gate^(e_i)·x and u_i = W_up^(e_i)·x (merged
   `ffn_gate_up_exps`: the first F_e rows are the gate); a_i = swiglu(g_i, u_i) = fl(silu(g_i)·u_i);
   y_i = W_down^(e_i)·a_i; y_i ← fl(y_i·w_i) (graph.cpp:2612-2626, 2676-2677, 2748, 2787-2789). There is no
   SwiGLU clamp for this architecture (model.cpp:1688-1690).
5. Sum: moe = y_0, then moe = fl(moe + y_i) for i = 1..k−1 in selection order, k being this layer's
   expert_used_count (graph.cpp:2802-2816).
6. Shared expert (lines 1253-1275): s = W_down^s·swiglu(W_gate^s·x, W_up^s·x) with the dense kernel rules;
   the gate γ_s = σ(dot), where dot is the vec_dot over E of `ffn_gate_inp_shexp` and x (a one-row product);
   the output is fl(moe + fl(s·γ_s)).

## 8. MTP block

One extra block, il = L (qwen4exp.cpp:590-679). It reads a token and an S-wide hidden state h and produces
logits for the following token and its own S-wide state.

### 8.1 Forward

1. e = row x of `token_embd` (or the embedding row itself) (lines 614-620).
2. ĥ_s = RMSNorm(h_s)·γ^hnorm_s per stream (`nextn.hnorm`, {E, hc}); ê = RMSNorm(e)·γ^enorm (lines 642-647).
3. h⁰_s = W_eh·[ê; ĥ_s] for every stream s (`nextn.eh_proj`, {2E, E}) (line 649). The converter builds W_eh by
   concatenating the checkpoint's embedding and hidden projections (qwen4exp.py:190-197). The product has hc
   columns per token, so it follows the tinyBLAS rule with n = hc ≥ 2 (2.5).
4. A full block on h⁰ with the MTP block's own tensors: mix, attention (QSA, 6), combine, mix, MoE FFN (7),
   combine (lines 652-660). All mixers use il = L ≥ 0, so they take the fused form of 3.2.
5. The output state h_mtp is the block's wide residual (lines 662-667).
6. Head: mix with `nextn.hc_head_norm`, `nextn.hc_head_down`, `nextn.hc_head_up`, no inject, il = L (fused form),
   then logits = W_out·y with the trunk's output matrix (lines 669-678).

### 8.2 Pairing during speculative decoding

From common/speculative.cpp at c1ba741d (not vendored):

- Catch-up: after the target model processes a batch, MTP row k receives the token of target row k and the
  target state h_nextn (3.4) of row k−1; the first token of each sequence in the batch receives the sequence's
  pending state (speculative.cpp:2133-2170). The pending state starts as zeros (speculative.cpp:1950, 2036),
  becomes the h_nextn of the last target row of each processed batch (speculative.cpp:2215-2240) and, once the
  drafts are verified, the h_nextn of verified row min(n_accepted, rows − 1) (speculative.cpp:2411-2431).
- Drafting: the first draft step feeds the last accepted token with the pending state
  (speculative.cpp:2278-2285); each later step feeds the sampled draft token with the MTP's own output state of
  the previous step (speculative.cpp:2325-2326).

The MTP context has its own KV and indexer caches and no recurrent state (qwen4exp.cpp:629-637).

## 9. State

Per sequence, everything a later ubatch needs (model.cpp:3421, 3444-3466, 3490-3510, hybrid-idx.cpp):

| Store | Per | Contents | Type |
|---|---|---|---|
| KV cache | full-attention layer, cell | K and V, D·H_kv each, after norm and RoPE (K) | the cache types; F32 under the oracle settings |
| Cell metadata | cell | position, sequence set, and the extension (x, y, tok): 2D components and the token or img_tok (kv-cells.h:45-57, kv-cache.cpp:1186-1208) | |
| Indexer cache | QSA layer, cell | [raw key; pooled key], 2·d_i values, cell for cell with the KV cache (6.4) | the K cache type |
| Conv state r | linear layer | (K_c−1)·conv_dim (5.2) | F32 (model.cpp:3501) |
| Delta state s | linear layer | H_v·d_k² (5.4) | F32 (model.cpp:3502) |
| PLE state p | the PLE layer | (K_p−1)·N·S (4.4) | F32 |
| Pool layout | sequence | ranked cells, pool starts, next start (hybrid-idx.cpp:388-480) | host |
| Pending h | sequence, MTP only | S values (8.2) | host |

The recurrent rows of a new sequence are zeroed before use (graph.cpp:4207-4210). The KV and indexer rows of an
unused cell are never read with a non-zero weight (they are masked), but their cell index still matters (6.3).
The MTP block has its own KV and indexer caches in its own context. Speculative rollback of the recurrent rows uses
`rs_replay` (5.4); the pool layout is recomputed from the first edited position (hybrid-idx.cpp:417-443).

## 10. Tokenizer

`tokenizer.ggml.model` is `gpt2` (byte-level BPE) and `tokenizer.ggml.pre` is `qwen4`, which selects the Qwen3.5
pre-tokenizer with `ignore_merges` on and `clean_spaces` off (vocab.cpp:2585-2589, 410-416).

1. Special tokens: when special parsing is on (the server's prompts), the text is first cut around every
   occurrence of a control or user-defined token text, which become single tokens (vocab.cpp:3656, 3831).
2. Pre-tokenizer (unicode.cpp:766-889, selected at 1390-1392), on each remaining fragment, by code point, with the
   Unicode categories of unicode-data.cpp. At each position the first rule that applies cuts one piece:
   1. An apostrophe followed by s, t, m or d, or by re, ve or ll, compared after lower-casing: 2 or 3 code points.
   2. A code point that is not CR, LF or a number, when it is a letter or mark or is followed by a letter or mark:
      it and the whole following run of letters and marks.
   3. A number: that one code point.
   4. An optional space followed by a run of code points that are not whitespace, letters, marks or numbers, then
      any following CR and LF code points. Every code point inside the fragment has a category (an unassigned one
      is UNDEFINED, unicode-data.cpp), so unassigned code points start and join the run; the `as_uint()` test only
      stops it at the fragment's end.
   5. A whitespace run that contains CR or LF: up to and including its last CR or LF.
   6. A whitespace run of two or more code points followed by more text in the fragment: the run without its last
      code point.
   7. Any other whitespace run: the whole run.
   8. Otherwise: one code point (unreachable inside a fragment, by 4).
3. Each piece is mapped to the GPT-2 byte alphabet (each UTF-8 byte to one code point, unicode.cpp:1581).
4. `ignore_merges`: a piece that is itself a vocabulary entry becomes that one token (vocab.cpp:739-742).
5. Otherwise BPE: start from the piece's code points; repeatedly merge the adjacent pair whose concatenation has
   the lowest merge rank (its index in `tokenizer.ggml.merges`), the leftmost pair first among equal ranks
   (vocab.cpp:270-283, 752-805).
6. Each final symbol becomes its token; a symbol that is not in the vocabulary is emitted byte by byte as the
   one-byte entries that exist (vocab.cpp:809-842). With the complete byte alphabet of the Qwen vocabulary this
   does not happen.
7. BOS and EOS are added only when `tokenizer.ggml.add_bos_token` or `add_eos_token` say so; both default to
   false (vocab.cpp:2140-2148, 3004-3016).
8. End of generation: the EOS and EOT ids plus every token whose text is `<|im_end|>` or `<|endoftext|>` (among
   other fixed names) (vocab.cpp:3277-3307).

## 11. Chat template and output parser

The template is `ref/llama.cpp-qwen4/models/templates/Qwen4-35B-A3B.jinja` (220 lines). The server renders it with
its Jinja engine; `tojson` writes ", " and ": " separators, does not escape non-ASCII text and keeps key order.

### 11.1 Rendering

1. Effort (template lines 94-114): `reasoning_effort` must be xhigh, high, low or off, and `enable_thinking`, when
   given, a boolean; otherwise the template raises. With enable_thinking unset, the effort is reasoning_effort or
   high; with true, the same, but off raises; with false, the effort is off, and any other given effort raises.
2. `preserve_thinking` (lines 115-119): a boolean, default true.
3. The first block is always the system line (lines 120-125):
   `<|im_start|>system` + newline + `Reasoning effort is set to ` + effort + `.`, then, when tools are given, two
   newlines and the tools block, then `<|im_end|>` and a newline. A system message of the conversation is not
   merged into it: it becomes a block of its own (item 6).
4. Tools block (lines 55-71): the fixed header of line 56, then each tool as tojson of {"type": "function",
   "function": ...} (a tool given as a bare function, or with a "function" member, is wrapped that way) followed by
   a newline, then the fixed footer of lines 69-70 (the call format).
5. Tool-result order (lines 126-174): a run of consecutive tool messages is sorted by the position of its
   tool_call_id among the call ids of the latest assistant message (a stable sort), but only when every message
   of the run resolves and all of its content is text; otherwise the run keeps its order.
6. Messages in order (lines 184-213); `developer` is rendered as `system`:
   - system and user: `<|im_start|>` + role + newline + content + `<|im_end|>` + newline. Content: a string as is;
     a list concatenates its text parts and the media placeholders of lines 24-29; another value is tojson.
   - assistant: `<|im_start|>assistant` + newline + `<think>` + reasoning + `</think>` + content + calls +
     `<|im_end|>` + newline. Reasoning comes from `reasoning_content`, else `reasoning`, trimmed; it is empty when
     preserve_thinking is false and the message precedes the last user message (lines 175-197). Content is
     trimmed.
   - each call (lines 72-93): `<tool_call>` + newline + `<function=` + name + `>` + newline, then per argument
     `<parameter=` + key + `>` + newline + value + newline + `</parameter>` + newline, then `</function>` + newline +
     `</tool_call>`; string values are written raw, other values as tojson; consecutive calls are written back to
     back. Arguments must be a mapping.
   - tool: `<|im_start|>tool` + newline + content + newline + `<|im_end|>` + newline, one block per message.
7. Generation prompt (lines 214-220): `<|im_start|>assistant` + newline + `<think>`, and `</think>` right after it
   when the effort is off.

### 11.2 Server mapping

`reasoning_effort` "none" or "off" sets enable_thinking false and drops the effort, because neither is among the
efforts the server detects for this template, {"low", "high", "xhigh"} (server-common.cpp:1653-1672;
test-chat.cpp:9893). An `enable_thinking` kwarg of true or false overrides the default (server-common.cpp:1643-1651).
Other effort values the template rejects are refused.

### 11.3 Output parser

The Qwen3-Coder parser handles this template (`ref/llama.cpp-qwen4/common/parsers/qwen3-coder.cpp`). The text
parsed is the generation prompt followed by the generated text.

1. Reasoning (lines 23-48, 84-95): the template renders `<think></think>` with thinking off, so the compact
   layout is detected. Reasoning is the text after `<think>` (leading whitespace skipped) up to the first
   `</think>`, newline + `</think>`, or `<tool_call>`; the newline before `</think>` is not part of the reasoning.
   It is extracted unless the reasoning format is none.
2. Without tools (or with tool_choice none) and without a response format, everything after the reasoning is
   content (line 198).
3. With tools (lines 107-195): content runs up to the first `<tool_call>`, dropping one or two newlines before it.
   A call is `<tool_call>` + newline + `<function=NAME>` + newline + arguments + `</function>` + newline +
   `</tool_call>`, then optional whitespace; further calls follow only with parallel_tool_calls. Each argument is
   `<parameter=KEY>` + newline + value + newline + `</parameter>` + newline. Required arguments may come in any
   order, then optional ones. A string-typed argument is the raw text up to newline + `</parameter>` + newline; a
   non-string one is JSON; a mixed-type one is tried as JSON first and kept as a string otherwise. tool_choice
   required demands at least one call.
4. With a response format (lines 98-104): the think block is consumed and the rest must be JSON of the schema.
5. When a grammar applies (tools or a response format), it constrains sampling from the first token
   (lines 201-207).

The goldens for the rendering and the parser are the Qwen4 cases of test-chat
(`ref/llama.cpp-qwen4/tests/test-chat.qwen4-excerpt.cpp`).

## 12. Precision hazards for matching llama.cpp to 1e-5

Each item is a place where a correct-looking implementation differs from the oracle by more than rounding noise,
or where bit equality needs a specific choice.

1. Flash attention. With flash attention (the default "auto" resolves to on for the CPU) K and V are converted to
   F16 before the kernel (graph.cpp:3241-3247) and the softmax is computed online in another order. Oracles run
   with `-fa off`.
2. Cache types. The default F16 KV and indexer caches round K, V and the raw indexer keys, and so also the pooled
   keys built from them. Oracles run with `-ctk f32 -ctv f32`. Quantised caches add a Hadamard rotation
   (qwen4exp.cpp:968-977) and are refused.
3. Selections. The QSA pool choice (6.6) and the MoE expert choice (7) are discrete: a last-bit difference in a
   score near the boundary changes the result by far more than 1e-5. QSA scores tie at exactly 0 whenever every
   indexer head's dot is ≤ 0; router probabilities can tie too. Bit-identical scores and the same tie rules are
   needed: the libstdc++ heap selection of std::partial_sort for QSA, the libstdc++ introsort (insertion sort up
   to 16 elements) of std::sort for MoE. A test that is not about selection should stay below r + 1 = B + P tokens
   (6.6) and avoid router ties.
4. Weight types. BF16 weights round the activations to BF16; quantised weights quantise them to Q8_0 or Q8_K;
   F16 weights keep F32 activations but have their own vec_dot order (2.5). Bit equality is defined for F32
   weights only.
5. Exponentials. SiLU, SwiGLU and softmax use the SIMD exponential of vec.h:1230-1255 for the complete 16-value
   blocks of each row (it has its own fused multiply-adds and an error up to about 2 ulp) and libm expf for the
   rest of the row; sigmoid, softplus, the fused HC gate, the GDN decay and the PLE gate use libm expf. The SIMD
   exponential must be reproduced operation by operation and libm must be glibc's (2.39 on the oracle host).
6. Kernel choice. tinyBLAS or vec_dot (2.5) depends on the column count n (n ≥ 2) and the row count m
   (m mod 4 = 0), so the same token gets different bits in a prompt (n ≥ 2) and in one-token decoding (n = 1);
   the row crop of 3.4 changes n for the last layer and the head; a merged weight changes m (for example
   `ssm_beta_alpha` has 2·H_v rows, `ssm_beta` H_v). Each product must apply the same rule.
7. Fused multiply-adds. The reference binary fuses exactly here: tinyBLAS and vec_dot accumulation (including
   the last n mod 4 elements of vec_dot), the ssm_conv tail (last K mod 4 taps), the fused HC accumulation (3.2),
   the GDN state update (5.4 step 3), the RoPE rotation (6.2 step 4), the indexer score (6.5) and inside the SIMD
   exponential. Everything else rounds every operation, including the fused combine (3.3), RMSNorm, the softmax
   normalisation and all elementwise ops. Built with `-ffp-contract=off` (plan 2.4 and 3.3), the CPU reference
   needs an explicit fmaf at each of these sites and must have none anywhere else.
8. Double-precision accumulations: the RMSNorm sum of squares (of F32-rounded squares), the softmax denominator
   (block sums added in double), sum_rows (PLE score, MoE weight sum). Accumulating them in F32 changes the last
   bits.
9. F32 constants, computed in float exactly as written: fl(1/hc), fl(1/P), fl(1/sqrtf(E)), fl(1/sqrtf(D)),
   fl(1/sqrtf(d_i)), fl(1/sqrtf(d_k)) (L2 norm and delta output), fl(ε/d_k), Θ = powf(θ_b, fl(−2/n_rot)),
   2^−14 = 6.103515625e-5, 1e-6f. For example fl(1/fl(sqrtf(x))) is not always the correctly rounded 1/√x.
10. Fixed orders: the chain sums of the unfused head mixer (streams in order), of the pooled key (members in rank
    order) and of the MoE output (selection order); the lane and block patterns of 2.5; the softmax block trees.
11. RoPE angles are iterated products (6.2), not powf(θ_b, ·) per pair; positions are converted to F32; sinf and
    cosf of angles up to the context length in radians depend on glibc's argument reduction.
12. Pooled-key position: the first member's (p, y, x, p), not the token's (p, p, p, 0) (6.4).
13. PLE hash: unsigned 64-bit products with wraparound, XOR, then the 64-bit modulus; no signed arithmetic
    (4.2).
14. Norm order: RMSNorm is fl(fl(x·r)·γ), not x·fl(r·γ); the L2 norm is fl(fl(x·r')·c).
15. PLE score: the products are rounded to F32 before the double sum (4.3 step 3).
16. Ubatch split: the recurrences, convolutions and pooled keys do not depend on how a prompt is split into
    ubatches, but the kernel choice of every product does (item 6, including the attention value product). Compare
    runs with the same split.
17. Threads: the thread count does not change any result (each output is produced by one thread in a fixed
    order; tinyBLAS tile shapes do not change the order within an output).
18. Head sharing: attention uses ⌊h/(H/H_kv)⌋, Gated DeltaNet uses j mod H_k (0.3). With H/H_kv = H_v/H_k the
    wrong rule still runs and silently gives other numbers.
19. Cell placement: the attention value product (6.3 step 3) and the softmax block sums put each cell's term in a
    lane, accumulator and block chosen by its cell index. Masked cells add zeros, so padding n_kv to 256 changes
    nothing as long as n_kv stays a multiple of 64, but a token stored in another cell changes the bits. A fresh
    single sequence fills cells 0, 1, 2, ... in order.
20. Masked entries: −inf must give an exponential of exactly 0 (the SIMD exponential flushes below −103.97, libm
    returns 0) and must not produce NaN; no row is fully masked (6.6).
21. Converter folds: the stored norm gammas already include the +1 (except `ssm_norm`) and `ssm_a` already holds
    −exp(A_log) (2.1, 1.4); folding again is wrong.

## 13. Doubts

Points where the source leaves a question open or where this document relies on an assumption.

1. D1, pooled-key fourth component: pooled keys are rotated with p in the e component, tokens with 0
   (hybrid-idx.cpp:884-890, llama-batch.cpp:211-214). With the default sections [11, 11, 10, 0] the e component
   is never selected, so this has no effect; for other sections it would.
2. D2, QSA ties: the result depends on libstdc++'s partial_sort; another standard library could pick other pools
   at a tie.
3. D3, MoE ties: the same for std::sort with more than 16 experts.
4. D4: H_p·d_p = E is not checked at load (tier B, item 4).
5. D5: per-layer `expert_used_count` and `expert_feed_forward_length` arrays: the selection count and the expert
   width come from one value for all layers, while the sum uses each layer's count; Maya refuses non-uniform
   arrays (tier B, item 8).
6. D6: a merged `attn_qkv` on a full-attention layer loads and then fails in the graph; q/k/v biases load and are
   ignored (tier B, item 7).
7. D7: several invalid files load and then abort on an assert (tier B); Maya refuses them at load.
8. D8: K_p = 1 has no history row but the graph reads one (tier B, item 5).
9. D9: the PR's dense variant (`expert_count` 0) is not covered here; Maya refuses it.
10. D10: only one MTP block is supported (qwen4exp.cpp:592).
11. D11: an F8_E4M3 PLE table with its scale is described from the code only; no such file was tested.
12. D12: weight scales other than the PLE scale and the Hadamard features are refused, not specified.
13. D13: RoPE scaling (YaRN and others) is refused, not specified.
14. D14: when (r + 1) mod P = 0 and more than B/P pools are visible, a token may not attend to itself. This is the
    upstream behaviour and is specified as such.
15. D15: the effort "off" is accepted by the template but is not among the efforts the server detects, so the
    server sends enable_thinking false and no effort; both routes render the same prompt.
16. D16: the task asks for 1e-5, the plan for a relative error ≤ 1e-4 (plan 3.2). Following this document
    should give bit equality on the oracle host with F32 weights; across hosts or libms 1e-5 may not hold.
17. D17: that chunked and one-shot prefill give the same recurrent states was derived from the code
    (qwen4exp.cpp:1485) and has not been run here.
18. D18: the float orders of section 2 were read from this build (GCC 13.3, `-O3 -march=native`, AVX-512). Other
    builds (AVX2, Arm, another compiler) have other orders and other fused multiply-adds.
19. D19: common/speculative.cpp is not vendored; its line references need a checkout of c1ba741d.
20. D20: the tiled value-head order (j mod H_k) relies on the converter reordering the value heads from the
    checkpoint's grouped order (qwen.py:558-582, 685-734). A file converted otherwise would run with wrong heads.
    A Hadamard-folded `out_proj` keeps the grouped order (qwen.py:729-731); that feature is refused.
21. D21: PLE aborts for a token that belongs to several sequences (qwen4exp.cpp:1336-1339).
22. D22: n_sel only sizes the flash-attention path; on the path specified here it has no effect.
23. D23: llama.cpp accepts a file without trunk tensors when it has an MTP block (model.cpp:4252-4259); Maya
    refuses it (tier C, item 5).
24. D24: `attention.recurrent_layers` could mark the MTP block as linear, but the MTP graph always builds
    attention (qwen4exp.cpp:654); Maya refuses such a file (tier B, item 6).

## Appendix A. Oracle settings

- llama.cpp at c1ba741d, CPU build `build-cpu`: Release, shared libraries, GGML_NATIVE, GGML_LLAMAFILE,
  GGML_CPU_REPACK and GGML_OPENMP on, BLAS and CUDA off; GCC 13.3, glibc 2.39. The host has AVX-512 (F, BW, CD,
  DQ, VL, IFMA, VBMI, FP16, BF16), FMA, F16C and AMX tiles; AMX and repacking only touch quantised weights.
- Programs in the build: llama-eval-callback, llama-simple, llama-speculative-simple, llama-tokenize,
  llama-gguf, llama-gguf-split, llama-quantize, test-llama-archs.
- Flags: `-fa off -ctk f32 -ctv f32`, F32 weights (an F16 or BF16 PLE table is also exact: its rows are widened
  without rounding), at most 2 threads (section 12, item 17: the count does not change results).
- The fused HC ops and the fused top-k mask resolve to enabled on the CPU (context.cpp:309-316, 646-716); the
  RMSNorm and multiply fusion is on (ggml-cpu.c:3236-3251). Both give the same bits as the unfused graph.
- For prompt-versus-decode comparisons, record the ubatch sizes (section 12, items 6 and 16).

## Appendix B. Named tensors for intermediate dumps

llama-eval-callback prints tensors by name; "-il" means the layer index is appended. In qwen4exp.cpp:

- Embedding and HC: model.input_embed (486), hc_init (503), hc_norm (377), hc_gate (395), hc_inject (389, 424),
  hc_mixed (420), hc_combine (455), ffn_out (557), l_last (562), h_nextn (567, 666), result_norm (582, 673),
  result_output (586, 677).
- PLE: ple_embd (1437), ple_gate (1468), ple_gated_value (1475), conv_state_at (1410), ple_conv_out (1511).
- Gated DeltaNet: linear_attn_qkvz (690), linear_attn_qkv_mixed (696, 706), z (699, 709), beta_alpha (1123),
  beta (1136), alpha (1137), beta_sigmoid (1140), a_softplus (1144), gate (1147), state_predelta (1165),
  conv_output_raw (1168), conv_output_silu (1171), q_conv, k_conv, v_conv (1196-1198), q_conv_predelta,
  k_conv_predelta, v_conv_predelta (1206-1208), final_output (1219), linear_attn_out (1222).
- Indexer: indexer_k_raw (839), indexer_pool_k_new (864), indexer_k (871), indexer_q (877), indexer_score (883),
  indexer_top_k (887), indexer_sel (900, 953).
- Attention: Qcur_full (1035), Qcur_reshaped (1040), Qcur_normed (1043), Kcur (1046, 1069), Vcur (1049, 1070),
  Kcur_normed (1053), gate_reshaped (1060), Qcur (1068), kq_mask_qsa (1005), kqv_out (1008), attn_pregate (1081),
  gate_sigmoid (1084), attn_gated (1087), attn_output (1090); inside graph.cpp: kq (3313), kq_soft_max (3341),
  kqv (3350).
- MoE (graph.cpp): ffn_moe_logits (2442), ffn_moe_probs (2473), ffn_moe_argsort (2523), ffn_moe_topk (2525),
  ffn_moe_weights (2537), ffn_moe_weights_sum (2551), ffn_moe_weights_sum_clamped (2562), ffn_moe_weights_norm
  (2565), ffn_moe_gate_up (2615), ffn_moe_gate (2624, 2639), ffn_moe_up (2626, 2630), ffn_moe_swiglu (2678),
  ffn_moe_down (2749), ffn_moe_weighted (2789), ffn_moe_out (2823); in qwen4exp.cpp: ffn_moe_out (1251),
  ffn_shexp (1262), shared_expert_gate (1266), shared_expert_gate_sigmoid (1269), ffn_shexp_gated (1272).
- Shared expert FFN (graph.cpp): ffn_up (2206), ffn_gate (2218, 2223), ffn_swiglu (2261).
- MTP: mtp_tok_embd (620), mtp_hnorm (643), mtp_enorm (647), mtp_eh_proj (650).
