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
| graph.cpp | src/llama-graph.cpp | no |
| model.cpp | src/llama-model.cpp | no |
| loader.cpp | src/llama-model-loader.cpp | no |
| hparams.cpp | src/llama-hparams.cpp | no |
| kv-cache.cpp | src/llama-kv-cache.cpp | no |
| vocab.cpp | src/llama-vocab.cpp | no |
| unicode.cpp | src/unicode.cpp | no |
| arch.cpp | src/llama-arch.cpp | no |
| ops.cpp, vec.cpp, vec.h | ggml/src/ggml-cpu/ops.cpp, vec.cpp, vec.h | no |
| unary-ops.cpp, ggml-cpu.c, sgemm.cpp | ggml/src/ggml-cpu/unary-ops.cpp, ggml-cpu.c, llamafile/sgemm.cpp | no |
| speculative.cpp | common/speculative.cpp | no |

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
- Maya's rule (plan step 2.3): a `qwen4exp` file whose `tokenizer.ggml.pre` is `qwen4`, or whose L is not 48,
  is a qwen4moe file. A file with `expert_count` 0 is refused.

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
| ssm_conv1d.weight | {K_c, conv_dim} | linear; must be F32 (kernel assert, ops.cpp:10097) |
| ssm_dt.bias | {H_v} | linear |
| ssm_a | {H_v} | linear; holds A = −exp(A_log) (qwen.py:471-488) |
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
2. `ssm_conv1d` not F32 (ops.cpp:10097).
3. n_rot odd or > D; n_rot > d_i (the indexer heads are rotated with n_rot, ops.cpp:6486-6491); the section sum
   larger than the head width of D or d_i (ops.cpp:6362).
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
HC norms, PLE norms, q/k norms, indexer norms, `ssm_norm`, `nextn.enorm`, `nextn.hnorm`. The converter has already
folded "1 + w" into the stored gammas where the checkpoint uses that form (qwen4exp.cpp:374, qwen.py:471-488), so
the engine multiplies by the stored value as is.

"Grouped" norms (HC, PLE, `nextn.hnorm`) apply this per stream: each of the hc blocks of E values is one row, and
stream s uses column s of the {E, hc} weight.

### 2.2 L2 norm of the Gated DeltaNet q and k

For a head vector x of d = d_k values (models.h:14-18): y_i = fl(fl(x_i·r')·c), where r' is step 3 of 2.1 with
ε' = fl(ε / d) in place of ε, and c = fl(1 / sqrtf(d)). This equals x/‖x‖ up to rounding.

### 2.3 Scalar functions

From unary-ops.cpp, applied element by element with the C library (glibc libm):

- σ(x) = fl(1 / fl(1 + expf(−x))) (unary-ops.cpp:31-33).
- softplus(x) = x if x > 20, else log1pf(expf(x)) (unary-ops.cpp:80-82).
- sgn(x) ∈ {−1, 0, +1}, with sgn(0) = 0; |x|; sqrtf; clamp by fmaxf/fminf (unary-ops.cpp:3-9, 51-53).

SiLU and SwiGLU are vectorised (vec.cpp:459-498, 500-...): within each row of the tensor (ne0 contiguous
values), the values in complete 16-value blocks counted from the row start use the SIMD exponential of
vec.h:1230-1255 (an exp approximation with a maximum error of about 1.5 ulp, per the comment at vec.h:1226-1229);
the last (row length mod 16) values use libm expf. silu(x) = fl(x / fl(1 + exp(−x))); swiglu(g, u) =
fl(silu(g)·u). The softmax exponentials (2.4) follow the same split. Row lengths: R for the HC low-rank
activation, conv_dim for the Gated DeltaNet conv output, S for the PLE conv output, F_e for each (expert, token),
F_s for the shared expert.

### 2.4 Softmax

For a row w of n values with scale c and an optional additive mask (ops.cpp:5985-6040, vec.cpp:704-780):

1. w_i = fl(w_i·c); with a mask, w_i = fl(w_i + mask_i).
2. M = max_i w_i.
3. e_i = exp(fl(w_i − M)), SIMD exponential for indices below 16·⌊n/16⌋, libm expf above.
4. Z: each 16-value block is summed in F32 by the 16-to-1 tree of 2.5 and the block sum is added in double
   precision; tail values are added one by one in double precision.
5. p_i = fl(e_i·F32(1/Z)), 1/Z computed in double and rounded to F32 once.

Used by attention (c = 1/sqrtf(D), mask from 6.7) and by the MoE router (c = 1, no mask).

### 2.5 Dot products and matrix products

Each output of a matrix product is one dot product of a weight row with an activation column, done by one of two
kernels on the reference binary (F32 weights, AVX-512, `-O3 -march=native`):

- tinyBLAS (sgemm.cpp:564-677): 16 lanes; lane l accumulates with FMA the products of the indices i ≡ l (mod 16)
  in increasing order, the last partial block being loaded with zero padding; then the lanes are reduced by a
  fixed tree: t_l = a_l + a_{l+8} (l < 8), u_l = t_l + t_{l+4} (l < 4), v_0 = u_0 + u_2, v_1 = u_1 + u_3, result
  = v_0 + v_1 (sgemm.cpp:275-276, the compiler's 512-bit horizontal add).
- vec_dot (vec.cpp:11-136, simd-mappings.h:473-512): with n_b = n − (n mod 64), four 16-lane accumulators A_0..A_3,
  where A_j lane l accumulates with FMA the indices i = 64b + 16j + l < n_b; then B = (A_0 + A_2) + (A_1 + A_3)
  lane by lane and the same 16-to-1 tree; then the leftover indices n_b..n−1 are added to that F32 sum in order.
  In the reference binary the leftovers are computed as rounded products added in order for the first
  4·⌊(n − n_b)/4⌋ of them (vector blocks of 8, then one of 4), and the last (n mod 4) are fused into the
  running sum with FMA (read from the disassembly). For n < 64 the sum starts from 0 and only the leftover rule
  applies.

Which kernel runs (ggml-cpu.c:1390-1417, 1475-1497, sgemm.cpp:4355-4374, 574-614):

- A dense weight product uses tinyBLAS when the activation matrix is contiguous, the product has n ≥ 2 columns
  (tokens) and m ≡ 0 (mod 4) output rows; otherwise vec_dot. The tile shape tinyBLAS picks does not change the
  per-output order, and neither does the thread count.
- Expert products (MUL_MAT_ID) always use vec_dot (ggml-cpu.c:1575-1630).
- In attention, the scores use vec_dot over D (the query is a permuted view); the value product runs over n_kv
  cells and follows the dense rule above with n = tokens and m = D.
- The tiled path (tiled/tiled.cpp:605-643) only handles K-quant and IQ weights and does not apply to F32, F16,
  BF16 or Q8_0.

Weight types: F16 weights are widened exactly and the activations stay F32 (the F16 vec_dot type is F32 in this
tree, ggml-cpu.c:218-230), with the same orders. BF16 weights round the activations to BF16 first; quantised
weights quantise the activations to Q8_0 or Q8_K. Only F32 (and F16) weights keep F32 activations.

### 2.6 Other reductions and elementwise operations

- Elementwise add, multiply, divide and scale round once each. A scale by a constant uses the constant rounded to
  F32 first (1/hc, 1/P, 1/sqrtf(E), ...).
- sum_rows adds in order in double precision and rounds the total once (vec.h:1687-1697).
- argsort and top_k are described where they are used (6.6, 7.2).

### 2.7 Short causal convolution

The Gated DeltaNet conv (ssm_conv, ops.cpp:10081-10132) computes, per channel and token, Σ_{k=0}^{K−1}
s_{t+k}·w_k over a window s of the padded input, accumulated in F32 from zero in tap order. In the reference
binary the first 4·⌊K/4⌋ taps are rounded products added in order and the last (K mod 4) taps are fused with FMA:
for K = 4 the result is fl(fl(fl(p_0 + p_1) + p_2) + p_3) with p_k = fl(s_{t+k}·w_k). The PLE conv (4.4) is a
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
     (qwen4exp.cpp:398-403, ops.cpp:11737-11754, enabled on CPU by default, context.cpp:309-312, 643-718):
     a = 0; for s = 0..hc−1: a = fma(x̂_s[e], σ(g_s[e]), a); m[e] = fl(c_hc·a).
   - Unfused form, used only by the trunk head mixer (il = −1, qwen4exp.cpp:404-419):
     q_s = fl(x̂_s[e]·σ(g_s[e])); a = q_0; a = fl(a + q_s) for s = 1..hc−1; m[e] = fl(a·c_hc).

### 3.3 Combine

With block output b ∈ R^E and scatter logits j (qwen4exp.cpp:430-458): w_s = fl(2·σ(j_s)) (the doubling is exact)
and h'_s[e] = fl(h_s[e] + fl(b[e]·w_s)) for every stream. The fused kernel (ops.cpp:11829-11848) and the unfused
graph give the same bits. A zero inject logit gives w_s = 1: a plain residual add.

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
which can switch their kernel (2.5, hazard H6).
