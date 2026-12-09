# qwen4moe: a new engine for Qwen4, written from scratch (plan)

Status: **approved on 2026-12-03 and in progress on this PR.** The decisions are in section 6, the test machines in section 8.

Revised on 2026-12-04 after an audit against llama.cpp `c1ba741d` and Maya's own code. The changes are folded into the
sections below; the questions they raise for the owner are at the end of section 6.

## 0. Ground rules

1. **Written from scratch, no legacy code.** `maya-qwen4moe` (`src/qwen4moe/`) holds no code copied or adapted
   from Maya's existing engine code: the shared libraries, kernels and tools, and the Qwen3.8 engine (section 4).
   It does not link or include any of it. Its file headers credit only Project Maya and, where the architecture is
   described, the llama.cpp PR (MIT), which is used as the specification, not as copied code.
2. **No `qwen4next`.** The engine does not touch or link the `maya` binary's qwen4exp path (`src/program/generate.cpp`,
   `src/core/*`), which will be deprecated. Nothing in the repo is literally named `qwen4next`; that path is the only
   thing that runs this architecture today.
3. **The specification is llama.cpp tag `b12957` plus PR #33626, commit `c1ba741d`** ("add qwen4"; tree `45408fb2`).
   The PR itself changes 9 files and only 21 lines of `qwen4exp.cpp`, so the maths is read from the whole tree at
   that commit:
   - `src/models/qwen4exp.cpp`, `src/models/delta-net-base.cpp`, `src/models/models.h`;
   - `ggml/include/ggml.h`, `ggml/src/ggml.c` and `ggml/src/ggml-cpu/ops.cpp`, for every op the graph uses;
   - `src/llama-graph.cpp`, `src/llama-memory-hybrid-idx.cpp`, `src/llama-memory-recurrent.cpp`, `src/llama-kv-cache.cpp`,
     `src/llama-kv-cells.h`, `src/llama-batch.cpp`, `src/llama-arch.cpp`, `src/llama-hparams.h/.cpp`,
     `src/llama-context.cpp` (rollback by replay), `src/llama-model.cpp` (`nextn_flags`) and `src/llama-model-loader.cpp`
     (split and PLE-only shards);
   - `common/speculative.cpp` (MTP drafting);
   - `conversion/qwen4exp.py`, `qwen.py`, `qwen3vl.py` and `base.py` (keys and file layouts);
   - the vision tower: `tools/mtmd/models/qwen3vl.cpp`, `mtmd-model.cpp`, `mtmd-image.cpp`, `mtmd-graph.cpp`, `mtmd.cpp`
     (positions, video frames) and `mtmd-helper-video-ffmpeg.cpp`;
   - the template, parser and vocab files: `models/templates/Qwen4-35B-A3B.jinja`, `common/parsers/qwen3-coder.cpp`,
     `src/llama-vocab.cpp` (`qwen4` pre-tokenizer, end-of-generation set), `tests/test-chat.cpp`.
4. **Day-one feature parity** with the union of what Maya's other engines do (section 3; 3C lists every row).
5. **No model until tomorrow.** Correctness is proved before then against llama.cpp built at `c1ba741d`, running
   small GGUFs with random weights that we generate in every shape Qwen4 can take (section 5). When the real
   model arrives, step 8 runs on it: on the CPU path in the workspace if the file fits, and on GPUs in Step 9.

## 1. What Qwen4 is (from the PR)

In llama.cpp, Qwen4 is not a new architecture. It runs through **`qwen4exp`**, the architecture of
Qwen3.8-Flash-Next, with these differences:

| | Qwen3.8 (qwen4exp) | Qwen4 (PR #33626) |
| --- | --- | --- |
| HF class | Qwen4ExpFor* | Qwen4MoeFor* (in scope); Qwen4For* (dense, out of scope) |
| GGUF `general.architecture` | `qwen4exp` | `qwen4exp` (same) |
| Layers | 48 | 40 (`35B_A3B`); others read from the file |
| FFN | MoE + shared expert | MoE + shared expert (the PR also adds a dense SwiGLU variant; **out of scope**, see section 6) |
| PLE n-gram embeddings | always | **optional** (`ple_layer_ids` may be empty: no PLE keys or tensors) |
| QSA compress ratio | on `full_attention` layers | on every layer that is not `linear_attention` (other layer types are possible) |
| Tokenizer | `qwen35` pre-tokenizer | **`qwen4`**: the qwen35 regex + `ignore_merges` (tiktoken-style); `tokenizer-compat/` dir |
| Chat template | `<think>\n…\n</think>\n\n` | compact `<think>…</think>` with no separators; `<think></think>` when off |
| Tool results | `<\|im_start\|>user\n<tool_response>` | `<\|im_start\|>tool\n` |
| Reasoning effort | low / medium / xhigh | `off`, `low`, `high` (default), `xhigh`; system line "Reasoning effort is set to X."; `medium` raises an error |
| Tool calls | Qwen3-Coder XML | Qwen3-Coder XML (same) |

Layer counts are trunk layers. The GGUF's `block_count` also counts the MTP block (a Qwen3.8 file with its MTP block
says 49), and llama.cpp's `n_layer()` is `block_count − nextn_predict_layers`.

The building blocks the engine has to implement, all read from GGUF metadata (nothing hard-coded):

- **Hyper-connections (HC):** `hc` parallel residual streams with low-rank down/up, a grouped RMSNorm and
  `2·sigmoid` scatter (`hc_attn_*`, `hc_ffn_*`, `hc_head_*`). The final mixer is the output norm. Exact maths below.
- **Gated DeltaNet linear attention:** conv1d + SiLU, l2-norm, beta/alpha, delta-rule state,
  gated RMSNorm with a **sigmoid** output gate. Merged `attn_qkv_gate` and `ssm_beta_alpha` weights, or the
  separate ones. The storage conventions (tiled V heads, `ssm_a`, folded norms) are in 2.2b.
- **QSA full attention:** q+gate interleaved per head, q/k norm, IMRoPE (sections from the file), GQA. The
  lightning-style indexer scores pooled keys (the normed and rotated mean of `compress_ratio` raw keys), keeps the
  top `top_k / ratio` pools plus the incomplete tail, and runs attention only over the cells it keeps. Layers with
  ratio 0 run dense attention. Exact maths below.
- **PLE (optional):** exactly one layer, applied before its attention mixer. A host-side 64-bit n-gram hash into a
  large shared table (lazy, possibly FP8 with a scale), a per-stream key/query norm, a signed-sqrt sigmoid gate, and a
  depthwise causal conv dilated by the n-gram size whose history lives in the recurrent state. An EOS predecessor cuts
  the window (the token's own EOS does not). Pictures hash as `ple.image_token_id`, or as EOS when the file has none.
  Exact maths below.
- **FFN:** softmax router over `n_expert`, top `n_expert_used`, renormalised; a shared expert with a scalar
  sigmoid gate.
- **MTP head:** exactly one extra layer (llama.cpp asserts `nextn_predict_layers == 1`): HC mixes, QSA attention,
  MoE + shared expert and its own head mixer, fed by `eh_proj([enorm(e); hnorm(h)])` for each HC stream. Exact maths
  below.
- **Vision:** a Qwen3-VL ViT tower (mmproj), with MRoPE positions for the picture tokens; video frames go through its
  temporal merge. At `c1ba741d` the tower's output must be `n_embd` wide, so an mmproj with deepstack layers is refused
  (2.2c).

### Exact maths at `c1ba741d`

Step 3 implements these; 3.1's per-op dumps check them.

**HC** (hc streams of `n_embd` values per token):
- xn = rms(stream) · gamma, with gamma `[n_embd, hc]` already stored as 1+w.
- lo = silu(W_down · flat(xn) / hc). The 1/hc comes before the SiLU.
- g = W_up · lo: one value per element per stream.
- Block input = mean over streams of xn · sigmoid(g).
- inject = W_inject · flat(xn) / hc.
- Combine: res_s += 2·sigmoid(inject_s) · block_out.
- The residual starts as hc copies of the token embedding. The head mixer has no inject, and there is no separate
  `output_norm`.

**PLE** (one layer, before that layer's attention HC mix):
- Rows: for n = 2..N only (no unigram), mixed_n = XOR over j < n of uint64(tok[p−j] · mult[j]), with wrapping
  multiplication. Each of the `heads_per_ngram` heads of that order reads row = mixed_n mod vocab[h] + offset[h].
- A missing or EOS predecessor turns it and every older one into EOS. The token's own EOS does not cut the window.
  EOS is the last id of HF's eos list.
- The gathered rows are concatenated head-slowest into `n_embd` values. An FP8 table is scaled after the gather.
- key = W_key · emb (hc·n_embd values); value = W_value · emb (n_embd values).
- s = ⟨rms(key) · g_k, rms(residual) · g_q⟩ / sqrt(n_embd), per stream.
- gate = sigmoid(sign(s) · sqrt(max(|s|, 1e-6))); gated = value · gate.
- residual += gated + silu(dwconv[kernel K, dilation N](rms(gated) · norm_conv)), with a history of (K−1)·N steps.

**QSA** (every layer that is not `linear_attention` and has ratio > 0):
- The indexer cache holds raw `index_k_proj(x)` per token: no norm, no rope.
- Pools are consecutive groups of `ratio` cells in sequence rank order, sorted by (pos, cell) and counted from the
  sequence's first cell. Rank is used, not position, so image cells that share t still form normal pools.
- A pooled key is computed once, when its pool completes: rope(rmsnorm(mean of the raw keys) · `index_k_norm`) at the
  first member's (t, y, x, t). For text that is (p, p, p, p).
- q_h = rope(rmsnorm(`index_q_proj(x)`_h) · `index_q_norm`) at the token's (t, y, x, z); text uses (p, p, p, 0).
  Both are rotated with the model's IMROPE `n_rot` (partial rotary), not with the indexer head size. For text the 4th
  slot differs (key p, query 0); this matters only when the rope sections give the 4th slot some rotary pairs.
- score = sum over heads of max(q_h · k, 0) / sqrt(idx_dim). There are no learned head weights.
- A token of rank r sees (r+1) div ratio complete pools plus a tail of (r+1) mod ratio cells counted back from itself.
  It keeps the top min(visible, top_k / ratio) pools plus the tail. There is no causal mask: the pick mask replaces it.
- The token is not forced into its own selection. When (r+1) is a multiple of ratio the tail is empty and its own
  pool competes like any other, so it can lose itself once more pools are visible than it keeps.
- A pool is first dropped once rank+1 ≥ top_k + ratio, so test prompts must be longer than that (1.3).

**MTP** (one block; drafting only when `nextn_predict_layers == 1`, otherwise drafting is off, with a log line):
- A full layer: hc_attn mix → QSA attention (the model's ratio) → hc_ffn mix → MoE + shared expert → its own
  `nextn.hc_head` mixer → the shared `output` (and `token_embd`). No PLE.
- Inputs at MTP position p+1: h_p, the trunk's hc-wide residual before the final mixer, RMS-normed per stream with
  hnorm; e = enorm(embed(x_{p+1})), copied to every stream; `eh_proj([e ; h_s])` for each stream, in that order.
- Draft step k > 1 feeds back the MTP block's own output residual as h, not the trunk's.
- The MTP block has its own K/V and indexer cache (no recurrent layer). It is written with (h_p, x_{p+1}) for every
  prompt and accepted token (the catch-up step) and rolled back together with the trunk.

## 2. Plan, step by step

**Gates.** Steps 1 to 7 are gated on the CPU tests and compile checks that run in the workspace and CI. GPU runtime
tests (4.6, 4.9 and the GPU rows of section 5) are written in their steps and run in Step 9.

**Order.**
- M0, in the workspace and CI, before any test PC: 1 → 2 (with 2.4) → 3 → 5 on the CPU path → the server pieces (3A)
  → the minimum of 7 (detection, launch, config) → 4, compile-checked → the rest of 6 and 7.
- When the model arrives (at any point in M0): 8.0 checks the file and 8.1 pins it. 8.2a runs in the workspace if the
  file fits its free disk (checked with `df` at 8.2a) and the workspace can download it; otherwise it moves to Step 9.
- M1 is Step 9. It starts only after M0 is complete and the owner confirms the PCs are free.
- So the model runs on the CPU path as soon as it arrives, if it fits. Every GPU run waits for Step 9.

One PR (**Qwen4 Support**, #7, branch `qwen4moe`; #6, the first PR, was closed when the work moved to this branch);
each step is one or more commits on it.

### Work in the tree at 650a5d8 (4 Dec)

| Item | In the tree | After this revision |
| --- | --- | --- |
| 1.1 | `ref/llama.cpp-qwen4/`: 11 files and the PR diff | kept; 1.1b adds the rest of ground rule 3 |
| Section 1 | `docs/qwen4moe/SPEC.md`: what `c1ba741d` computes, in our own words | kept: the engine is written against it |
| 1.2 | `tools/qwen4/make_tiny_gguf.py`, `q4gguf.py`, `tiny_bpe.py`; `tests/qwen4moe/tiny_manifest.json` | kept (section 6, D2); 1.2 adds shapes, layouts and the converter-made fixtures |
| 1.4 | `tools/check_qwen4moe_clean.py` | kept; its include and copy checks widen to section 4's clean set, and CI runs it (3B) |
| 1.5 | `tools/qwen4/make_chat_goldens.py`; `tests/qwen4moe/chat/` | changed: the Python render becomes the cross-check; the goldens come from `llama-server` |
| 2.1, 2.2 | `src/qwen4moe/q4_gguf.*`, `q4_model.*` | kept; 2.1b and 2.2b extend them |
| 2.4 | `src/qwen4moe/q4_quant.*`; `tests/qwen4moe/test_quant.cpp` with `quant_goldens.bin` (from ggml, `tools/qwen4/make_quant_goldens.cpp`) | kept: this is 2.4 |
| Step 3 | `src/qwen4moe/q4_ref.*`, `q4_threads.*` | kept |
| 4.0 | `src/qwen4moe/gpu/q4_gpu.h`, `q4_gpu_emu.h` (CUDA, HIP, CPU emulation); `src/qwen4moe/sycl/q4_sycl.h` (SYCL) | kept |
| 4.5 | `src/qwen4moe/q4_sampler.*` | kept |
| 4.8 | `tools/qwen4/gpu_toolchains.sh`, `sycl_toolchain.sh` (with `SYCL_TOOLCHAIN.md`, `sycl_probe.cpp`), `gpu_compile_check.sh` | kept: the workspace's compile gate |
| 5.1 | `docs/qwen4moe/PROTOCOL.md`; `serve/test_qwen4moe_contract.py` | kept; both follow 5.1 to 5.1d (for example the end set of 5.1c) |
| Step 5 | `src/qwen4moe/q4_main.cpp`, `q4_serve.*` (the engine process); `q4_backend.h`, `q4_backend_cpu.cpp` (the backend interface, on the CPU reference); `tests/qwen4moe/test_serve.cpp` | kept; they follow 5.1 to 5.1d as well |
| 3B | `cmake/qwen4moe.cmake`, built today through `tests/qwen4moe/CMakeLists.txt` | kept; 3B and section 4 add the top-level `include()` line, `MAYA_QWEN4MOE_ONLY=ON` and the configure-time check |

### Step 1: Specification and oracles (no GPU)
- [x] 1.1 Vendor the PR's reference files under `ref/llama.cpp-qwen4/` (MIT, with the commit pinned).
- [ ] 1.1b Complete `ref/llama.cpp-qwen4/`: every file ground rule 3 names, unchanged, plus the base tag `b12957`, the
      tree hash `45408fb2` and a script that rebuilds the full tree from `b12957` and the PR diff. The PR head may be
      force-pushed; this keeps the specification reproducible.
- [ ] 1.2 Fixtures: tiny random-weight `qwen4exp` GGUFs with Qwen4 metadata, written as the PR's converter writes them.
  - (a) The shape matrix. `tools/qwen4/make_tiny_gguf.py` writes it (its own GGUF writer, F32); it stays (section 6,
    D2). Shapes:
    - MoE+PLE+MTP, MoE without PLE, MoE+MTP; HC 2 and 4; odd layer patterns, from `attention.recurrent_layers`, from
      `full_attention_interval` and from both;
    - ratio 4 and 8, with `top_k` a multiple of the ratio and small enough that QSA drops pools (8 or 16; one file
      with 64); 1 indexer head (selection checks only) and 4;
    - 8 experts, top-2;
    - `n_k_heads` 2 with `n_v_heads` 4;
    - every merged weight present (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`, `ffn_gate_up_exps`), and
      every weight unmerged; a tied output;
    - partial rotary (`n_rot` < head size) with rope sections that use the 4th slot;
    - large odd 64-bit PLE multipliers, a prime vocab, real EOS and image ids, one file without
      `ple.image_token_id`, and an FP8 PLE table (F8_E4M3 plus its scale);
    - no `compress_ratios`;
    - every row length a multiple of 256, so K- and IQ-quantisation does not fall back to other types;
    - one dense file that must be refused.
  - (b) File layouts: one file; trunk-only plus `mtp-*.gguf`; `no-ple-*.gguf` plus `ple-*.gguf` (one tensor);
    a 2-way gguf-split.
  - (c) Required: at least two fixtures, with and without PLE and both with MTP, made by the PR's converter
    (`convert_hf_to_gguf.py`, CPU torch) from tiny random HF checkpoints, and exported as one file, as `--no-mtp`
    plus `--mtp`, and as `--no-ple` plus `--ple-only`. These are what a real download looks like.
  - (d) Types: F32 and BF16, and through `llama-quantize` Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS, plus IQ2/IQ3 with an
    imatrix from `llama-imatrix`. (The `gguf` Python package cannot quantise to K or IQ types.)
  - (e) Every fixture loads and runs in llama.cpp before it is used. Files that must be refused (dense, malformed)
    are written in Python.
- [ ] 1.2b Tiny mmproj fixtures, made by the PR's converter (`--mmproj`) from the tiny random HF checkpoints: one
      without deepstack layers, and one with them (refused, 2.2c).
- [ ] 1.3 Oracles: llama.cpp `b12957` + PR, built CPU-only and run in the workspace (never in CI), with the settings of
      section 5.
  - Prompts: at least 4·(top_k + ratio) tokens; decode steps that complete a pool; chunk boundaries inside a pool;
    a `seq_rm` inside a pool, then decode; EOS mid-sequence; chunked prefill vs one-shot.
  - Dumps: per layer through the eval-callback names of section 5, with `indexer_score` and `indexer_sel` as cell
    sets, and teacher-forced logits.
  - MTP: `--spec-type draft-mtp` on the tiny MoE+MTP GGUF, with the MTP logits dumped at each step.
  - Pictures: a small libllama harness that feeds random image embeddings at mtmd's positions (no ViT needed) into
    the tiny MoE+PLE GGUF: text-image-text prompts, nx ≠ ny, files with and without `ple.image_token_id`. One
    `llama-mtmd-cli` run on the tiny mmproj (1.2b).
  - Storage: compact goldens are committed as `tests/qwen4moe/oracle_*.bin` (teacher-forced logits, the QSA
    selections and a few activation probes per layer; a few MB each). The test manifest
    (`tests/qwen4moe/tiny_manifest.json` today) holds the fixture sha256s, the oracle settings and the bars. Full
    dumps stay outside git, regenerated by one script.
  - CI runs the engine on a small committed subset of the fixtures (a few MB, quantised, as `data/glm5-synth.gguf`
    already is) or on a pinned release asset checked against the manifest's sha256s. It compares against the
    committed goldens and never builds llama.cpp: the PR head may be force-pushed, the build is long and the dumps
    are large.
- [ ] 1.3b Tower oracle from libmtmd at `c1ba741d`: the preprocessed size (nx, ny), the per-layer tower activations and
      the final embeddings, for fixed pictures (square, non-square, below the minimum and above the maximum token
      count) and a clip of two or more frames.
- [ ] 1.4 `tools/check_qwen4moe_clean.py` (the provenance guard in section 4), run in CI
- [ ] 1.5 Chat and tokenizer oracles, stored as golden JSON under `tests/qwen4moe/chat/`:
  - (a) Parser: every Qwen4 peg case in the PR's `test-chat.cpp` (model output in; reasoning, content and tool calls
    out).
  - (b) Render: the PR's generation-prompt and chat-session strings, and `llama-server` `c1ba741d` `/apply-template`
    output (`--chat-template-file models/templates/Qwen4-35B-A3B.jinja`) for: the effort system turn with and without
    tools, plus a user system turn; the developer role; past reasoning kept (the default) and
    `preserve_thinking=false`; parallel tool calls; tool results out of order (reordered) and with an unknown id
    (left as is); media in a tool result; thinking off; each effort level; `medium` and conflicting settings (both
    must fail); image, video and audio parts. The transformers-style Python render
    (`tools/qwen4/make_chat_goldens.py`) must agree byte for byte, but it is only a cross-check: Maya's server renders
    with the same jinja2.
  - (c) Tokenizer: `models/ggml-vocab-qwen35.gguf` (with its `.inp`/`.out` texts) relabelled `qwen4`, through
    `llama-tokenize` at `c1ba741d`, on llama.cpp's tokenizer test texts plus random Unicode. 8.2 repeats it with the
    real vocab and `tokenizer-compat/`.

### Step 2: Loader and geometry
- [x] 2.1 `src/qwen4moe/q4_gguf.*`: a new GGUF reader (mmap, every key and tensor, all quant type ids).
- [ ] 2.1b The reader takes a list of files: the model file (or its `-0000N-of-0000M` parts), and
  - an optional MTP file (`mtp-*.gguf` beside it, or a flag): MTP-only, with no trunk layers (llama.cpp probes
    `blk.0.hc_attn_norm`) and its own embedding, norm and output; checked against the trunk's geometry and vocab;
  - an optional PLE table file (`ple-*.gguf` beside a `no-ple-*.gguf`, as llama.cpp's `--ple`/`--shard` loads it):
    exactly one tensor, `per_layer_token_embd.weight`, which overrides the table; checked against the PLE metadata the
    main file keeps. A missing numbered shard is then taken to have held only the table.
  - A trunk-only file (no nextn tensors) runs with drafting off and logs a line. A PLE model without its table is
    refused with a clear error.
- [x] 2.2 `q4_model.*`: every hparam from the file, with the same validity checks as the PR (compress ratio
      shared and >1 and divides top_k, PLE only on linear layers, hc > 1, array lengths) and clear errors.
- [ ] 2.2b Layout rules and defaults, exactly as in `c1ba741d`, each with a unit test:
  - Trunk layers = `block_count − nextn_predict_layers` (llama.cpp's `n_layer()`). Per-layer arrays keep exactly
    `block_count` entries, MTP block included, as the converter writes them and llama.cpp requires. Only the 40/48
    size checks and detection use the trunk count.
  - GDN V head j pairs with q/k head j % n_k: the converter tiles the V heads, where HF groups them.
  - `ssm_a` = −exp(A_log), used as stored; the decay is softplus(alpha + dt_bias) · ssm_a.
  - Every norm gamma except the GDN `ssm_norm` is already (1+w), the HC, PLE and indexer q/k norms included.
    Adding 1 again is wrong.
  - Merged tensors split as [down | inject] (1/hc applied before the split), [qkv | z], [beta | alpha] and
    [gate | up]. The unmerged forms are accepted too; pre-quantised and FP8 checkpoints keep them.
  - No `output.weight`: the output is tied to `token_embd`.
  - Absent keys: `compress_ratios` → dense attention (the indexer keys and tensors are still required on every
    non-linear layer); `ple.*` → no PLE; `ple.image_token_id` → EOS; `expert_feed_forward_length` → n_ff /
    n_expert_used; `expert_shared_feed_forward_length` → n_ff; `attention.recurrent_layers` →
    `full_attention_interval` (default 4).
  - The shared expert (`ffn_gate_inp_shexp`, `ffn_{gate,up,down}_shexp`) is required on every MoE layer, as the
    `c1ba741d` loader requires it.
- [ ] 2.2c The mmproj loader refuses, with one line, an mmproj whose output width is not the model's `n_embd`. A
      Qwen3-VL mmproj is `mm_1_b` wide times (1 + deepstack layers), and `c1ba741d` refuses the same file. Pictures
      are then off for that model.
- [ ] 2.3 Detection, in `tools/qwen4moe_detect.py` (new). It reads the whole header: Maya's `gguf_head` stops at
      `general.architecture` and sees none of these keys. For `general.architecture == qwen4exp`:
  1. Not a model, never listed or loaded as one: an MTP-only file (no `blk.0` trunk tensors such as `hc_attn_norm`;
     usually `mtp-*.gguf`, like unsloth's) and a PLE table (one tensor, `per_layer_token_embd.weight`).
  2. Trunk layers n_layer = `block_count − nextn_predict_layers` (0 when absent). The raw `block_count` is never
     compared: a Qwen3.8 file with its MTP block, such as CYBER-FROST's shipped GGUF, says 49.
  3. Qwen4 if any of these three signals holds; otherwise Qwen3.8, which stays on its engine:
     - `tokenizer.ggml.pre == "qwen4"`. This is only a hint: the converter writes it only when tokenizer.json has
       `ignore_merges`.
     - The embedded chat template renders a thinking-off generation prompt ending in `<think></think>` (the PR's own
       probe), or it contains the `<|im_start|>tool` turn.
     - n_layer ≠ 48.
  4. Dense (`expert_count` absent or 0, or no `blk.0.ffn_gate_inp.weight`): refused with one line (decision 3). A
     dense file usually has no `expert_count` key at all.
  - The log says which signal decided. `choose_family` routes a `--model-dir` or GGUF holding a Qwen4 file to
    qwen4moe before the `exl3_folder_family` / `deepseek` fallback. `set_up_qwen`, `gguf_reader.hpp`, `iq_pack.py`
    and `mtp_from_gguf.py` are not edited.
  - Unit tests: Qwen3.8 + MTP (block_count 49, nextn 1, pre `qwen35`) → Qwen3.8 engine; Qwen3.8 with 48 → Qwen3.8;
    Qwen4 40+1 with pre `qwen4` → qwen4moe; Qwen4 40 without the pre → qwen4moe; Qwen4 with 48 trunk layers, pre
    `qwen35` and the Qwen4 template → qwen4moe; dense with `expert_count` 0 and dense without the key → refused; the
    PLE-only and MTP-only files (unsloth's included) → not models. `tools/test_setup_qwen.py` and
    `serve/test_qwen_template.py` stay green as the Qwen3.8 regression gate.
- [ ] 2.4 Scalar CPU decoders for every GGUF type an upstream Qwen4 file may use: F32, F16, BF16, Q8_0, Q2_K to Q6_K,
      IQ1_S/M, IQ2_*, IQ3_*, IQ4_NL/XS, MXFP4, NVFP4, and F8_E4M3 with its scale.
  - Each is bit-exact (built with `-ffp-contract=off`) against ggml at `c1ba741d` on random blocks:
    `tests/qwen4moe/test_quant.cpp` against `quant_goldens.bin` (made by `tools/qwen4/make_quant_goldens.cpp`), in
    CI, without llama.cpp.
  - 4.1's GPU decoders are tested against these.
  - The CPU reference decodes weights row by row and never holds an FP32 copy (35B weights in FP32 are about 140 GB).
- [ ] 2.5 `src/qwen4moe/q4_os.{h,cpp}`, written fresh (the legacy `src/ds4/ds4_os.hpp` is off-limits): file mapping,
      direct/unbuffered reads and UTF-8 paths; pinned host memory with a fallback, plus a commit-limit check on
      Windows; thread affinity and NUMA; binary-mode stdio. Host code compiles with MSVC, with ROCm clang (Windows HIP
      builds its host code with ROCm clang and Ninja) and with icx.
  - HIP on Windows holds kernel launches until the host waits, so a host spin on GPU-written memory hangs. Any such
    wait calls `hipStreamQuery` at least every 1 ms, with a test for it. The build copies the runtime DLLs
    (`amdhip64_7.dll`, `amd_comgr*.dll`, `rocm_kpack.dll`) beside `maya-qwen4moe.exe`.
  - WSL2 (uranus): the model goes on WSL's own ext4 disk (`/mnt/c` reads at about 0.6 GB/s), and the pinned budget is
    sized for WSL (its GPU driver pins only about 1 GB, and WSL gets half the RAM by default).

### Step 3: CPU reference engine (the correctness baseline)
- [ ] 3.1 A scalar FP32 forward pass of every block in section 1 (the exact maths), plus MTP, written from the PR's
      maths. Weights are decoded row by row (2.4). Unit tests compare each formula with the dumped llama.cpp tensors:
      `hc_norm`, `hc_gate`, `hc_mixed`, `hc_inject`, `hc_combine`, `ple_embd`, `ple_gate`, `ple_conv_out`.
- [ ] 3.1b The vision tower on the CPU. Preprocessing: bicubic smart_resize, rounding half to even, spatial merge 2,
      8 to 4096 picture tokens by default; the mmproj's min/max-pixels keys (`clip.vision.image_min_pixels`,
      `image_max_pixels`), when present, set the range. (mtmd's `--image-min-tokens` / `--image-max-tokens` override
      both; 1.3b runs without them.) Tower: temporal merge, 2x2 spatial merge, learned position embeddings resized
      bilinearly with align-corners, LayerNorm, vision M-RoPE (four d_head/4 sections at base 10000), GELU FFN,
      merger. It matches 1.3b: nx and ny exactly, the embeddings within the manifest's bar.
- [ ] 3.2 Matches the Step 1 oracles within the bars of section 5. F32 or F16 weights with an F32 cache: logits rel.
      err ≤ 1e-4; QSA selection as in section 5 (near-ties flagged, forced selection); top-1 identical wherever the
      oracle's top-1/top-2 margin is above 1e-3.
- [ ] 3.3 It is also the lane-parity reference for repeatable greedy (`-ffp-contract=off`).
- [ ] 3.4 The state record of 3A on the CPU reference, each test within its bar: reject k = 0..N drafts at every
      draft length and compare the next logits with a fresh run of the accepted tokens; a rollback across a pool
      boundary; a restore point taken mid-pool; PAUSE/resume equals an uninterrupted run; MTP on vs off as
      teacher-forced logits on the same token stream (no greedy-token equality).

### Step 4: GPU kernels (CUDA, HIP and SYCL, all three from day one)
- [ ] 4.0 The portability layer, before any kernel: `src/qwen4moe/gpu/q4_gpu.h` (started; it covers CUDA, HIP, the CPU
      emulation `Q4_GPU_EMU` and, through `src/qwen4moe/sycl/q4_sycl.h`, SYCL). Maya needed a 2,278-line
      `sycl_compat`, a source rewriter and a 454-line `hip_compat` to run CUDA-shaped code; all are off-limits, so no
      kernel is written CUDA-first.
  - Each kernel body is written once. It compiles as `.cu` for CUDA and HIP, as plain C++ for the CPU emulation, and
    is included from a `.cpp` for SYCL.
  - Group-local memory is passed in as an argument: no `__shared__` arrays and no `<<<>>>` in kernel bodies.
  - The sub-group width is a compile-time parameter: 32 for NVIDIA and RDNA, 64 for gfx9, 16 or 32 for Intel.
    Shuffle and reduce helpers come with it.
  - Every CUDA kernel has a portable path that runs on sm_70: WMMA / FP16 MMA or plain FMA, with FP8 and BF16
    converted in software. Volta has no BF16 or m16n8k16 MMA, no cp.async and no FP8 conversion, and the V100s are
    the only NVIDIA cards the test PCs have. The sm_80, sm_89 and sm_120 fast paths are extras behind arch checks;
    each must match the portable path in the same parity test.
- [ ] 4.1 Quantised GEMV/GEMM for the GGUF types we ship (Q4_K, Q5_K, Q6_K, Q8_0, IQ2–IQ4, BF16, F16), with our own
      block decoders, tested against 2.4. F8_E4M3 (with its `.scale`/`.input_scale` tensors), NVFP4 and MXFP4 are
      added, or each is refused with a clear error naming the type. The FP8 PLE table is supported, with its scalar
      F32 scale applied after the gather. Every other type 2.4 decodes (Q2_K, Q3_K and IQ1_S/M among them, which
      llama-quantize's low-bit mixes use) is either supported or refused at load with a clear error naming it.
- [ ] 4.2 GDN: conv+preprocess, delta step for decode, a chunked scan for prefill, gated norm (sigmoid)
- [ ] 4.3 QSA: indexer projection, k-pool, block scores, top-k, sparse attention for decode (split-K) and prefill
      (tensor cores, with the sm_70 path of 4.0), with the KV formats of 3A
- [ ] 4.4 HC mix/combine, IMRoPE, RMSNorm variants, PLE gather/gate/conv, router softmax top-k, MoE grouped
      expert kernels, shared expert
- [ ] 4.5 The sampler: temperature, top_p, top_k, min_p, penalties, seed, logit_bias, logprobs
- [ ] 4.6 A parity test for each kernel against the Step 3 CPU reference, run on each backend. In the workspace and CI
      the tests run under the CPU emulation; on GPUs in Step 9.
- [ ] 4.7 SYCL (Intel Arc) builds of 4.1–4.5 from the same kernel sources (4.0), with our own SYCL layer (not
      `include/maya/sycl_compat`): instantiate and test, not a port.
- [ ] 4.8 Compile gates. Nothing runs on a GPU before Step 9, so every build is compile-checked first.
  - Workspace: `tools/qwen4/gpu_compile_check.sh` compiles every kernel for each architecture, with the compilers of
    `tools/qwen4/gpu_toolchains.sh` (CUDA 12.0 for sm_70 to sm_90, CUDA 13 for sm_75 to sm_120; HIP from Ubuntu's
    ROCm for gfx906, gfx90a, gfx1030 and gfx1100, plus gfx1101 to gfx1151 where its compiler knows them, and a clang
    stand-in for gfx1200/gfx1201) and of `tools/qwen4/sycl_toolchain.sh` (icpx).
  - Linux CI: `.github/workflows/qwen4moe-gpu-build.yml`, compile-only on ubuntu-latest in the vendors' devel
    containers: `nvidia/cuda` 12.x-devel (sm_70, and sm_60/61 for Pascal), 13.x-devel (sm_75 to sm_120), a ROCm 7.x
    dev image (gfx1151, gfx1100, gfx1201, gfx942) and `intel/oneapi-basekit` (spir64). Each job builds
    maya-qwen4moe with `MAYA_QWEN4MOE_ONLY=ON` and the kernel test programs, without running them, and runs the
    guard's configure-time check.
  - Windows CI: `.github/workflows/qwen4moe-windows-build.yml`, on windows-2022:
    - compile-only jobs: CUDA 12.x (arch 70) and CUDA 13.x (75;80;86;89;90;100;120) with MSVC and Ninja; the HIP SDK
      for Windows (ROCm clang; gfx1151;gfx1100;gfx1201); oneAPI icx with spir64. Each is installed as llama.cpp's
      `build-cuda-windows.yml` and `build-sycl.yml` install them. Each job builds `maya-qwen4moe.exe` and the kernel
      test programs without running them, runs the guard's configure-time check, and for HIP checks that the runtime
      DLLs are copied beside the exe;
    - a CPU-only MSVC build that runs the unit tests.
  - Approved on 4 Dec with a policy that saves Actions minutes (section 6, D1). The Linux workflow runs on
    milestone pushes (never on `[skip ci]` snapshots or docs-only pushes) and by hand. The Windows workflow runs by
    hand only, about 3 times before the merge. Before the merge `workflow_dispatch` cannot start them (it needs the
    file on the default branch), so each also starts from a label on the PR (`qwen4-gpu-build`, `qwen4-windows`) or a
    commit marker (`[qwen4-gpu]`, `[qwen4-windows]`).
  - A backend that does not compile, on Linux or Windows, blocks the merge, even one no test PC can run.
- [ ] 4.9 Vision-tower kernels on CUDA, HIP and SYCL, each with a parity test against 3.1b, and the offline checks
      `--encode-image FILE --dump-image OUT` (and `--images`), as maya-ds4, -hy4 and -mm3 have.

### Step 5: The engine process and the serve protocol
- [ ] 5.1 `maya-qwen4moe --serve` speaks the server's stdio protocol. `docs/qwen4moe/PROTOCOL.md` is its
      specification, written fresh from what `serve/server.py`'s engine client reads and writes and from the contract
      tests. No engine's serve loop is a source: `src/program/generate.cpp` is off-limits (ground rule 2), and
      maya-ling advertises `pause` without a PAUSE handler, so it is no model either.
  - Start: `NOTE` and `VRAM dev= pci= ... layers=a-b` lines, then `INFO` (5.1b). On stderr, one line per GPU
    `<dev>N VRAM before the expert pool: ... state/KV (<n> ctx) <gb>` for `_context_cost`. Then
    `READY <ctx> stop pause [multi=<n>]`. `pause` is printed because PAUSE is handled; without `pause` a fair slice
    stops the request and continues it later from prompt + written tokens. Without `multi=` the server never runs two
    requests at once.
  - Requests: `GEN`/`GENI <max_new> [rid=<n>] [key=value...] [embeddings file] <ids>`, with the GEN keys of 3A.
  - Replies: `PP`, `T`, `LP`, `STAT`, one `DP` per request before its `DONE` (10 fields), and `ERR`. With `multi=`,
    every T/LP/PP/DP/DONE/ERR line carries the rid as its second field.
  - `ERR ... non-finite ...` when a route meets NaN/Inf, with that conversation's state dropped. Before the first token
    the server reruns the request from token 0; after it, the answer ends with an error.
  - Commands: `STOP`, `STOP <rid>`, `PAUSE`, `PAUSE keep`, `PAUSE <rid>`, `PAUSE <rid> keep`, `WRAP`, `VLEND` (reply
    `VLENT <n>` or `ERR`), `VRECLAIM` (reply `VRECLAIMED`). `QUIT` writes the kept conversations and exits 0 within
    `MAYA_ENGINE_QUIT_S` (50 s).
  - Faults: on a GPU fault, print `END a GPU's state is unknown after this request (<why>) - the engine ends (exit 3)
    ...` before that request's DONE (the server's `END_REASON`), put the same words on stderr (`death_note`), then exit
    3. The watchdog's stderr line names "issue #29".
  - Server: widen `_context_cost`'s regex if the SYCL build names its devices other than `CUDA<n>` / `HIP<n>`.
- [ ] 5.1b INFO keys, checked by the contract test:
  - Always: `engine=<version> engine_kind=qwen4moe arch=qwen4exp context kv kv_resident expert_slots
    expert_cache_mib experts vram_slots vram_gb ram_slots ram_gb mtp spec lookup vision vision_lend cpu_threads
    pcie_share pcie_frac arena_mib eos spec_ref`. `engine=` is read as the engine's version. `engine_kind` is never
    `qwen`: that is Qwen3.8's, and the UI, the bench and the setup branch on it.
  - Request gates (the server answers 400 without them): `logit_bias=1` (logit_bias, ignore_eos), `logprobs=20` (LP
    lines; at least the request's top_logprobs), `ablate=1 ablate_default=0|1` (only with a direction loaded),
    `cvec=`.
  - `reserve_short=<mib>` when the late reserve came out short; the server then starts the engine once more.
  - Vision: `vision=qwen4moe image_token= image_start= image_end= vision_patch= vision_merge=`, or `vision=off`
    without a tower.
  - Windows: `gpu_commit_capped_gb`, `pagefile_hint_gb`.
  - STAT carries the `PROM_STAT` keys: `tok_s ms_tok vram_hit ram_fetch disk promo vram_used vram_slots ram_used
    ram_slots ram_gb vram_gb`.
- [ ] 5.1c End of generation:
  - The end set is `c1ba741d`'s end-of-generation set for the file's vocabulary: `tokenizer.ggml.eos_token_id`,
    `eot_token_id` and `eom_token_id` where present; every token whose text is on `llama-vocab.cpp`'s end list (for
    Qwen4 `<|im_end|>` and `<|endoftext|>`); and the FIM pad, repo and file-separator tokens llama.cpp detects
    (`<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>`).
  - `--eos a,b` replaces the set, as maya-ds4, -mm3, -hy4 and -ik2 take it. `INFO eos=` lists it.
  - The server's stop ids follow it (3A, server side); the oracles use it (section 5).
  - Tests: the set for the tiny vocabulary, and in 8.2 for the real one, equals llama.cpp's (`llama_vocab_is_eog`
    over every id).
- [ ] 5.1d `serve/test_qwen4moe_contract.py` (new; the same checks as `serve/test_ling_contract.py`, written fresh):
      Qwen4's think-end and EOS ids, engine_kind `qwen4moe`, the engine's own serve banner and bench line, and every
      line, key and command of 5.1 to 5.1c (restore points, cancel and `--parallel` included). It is parameterised on
      the engine path and the token ids, runs in CI against the CPU-only maya-qwen4moe on a tiny fixture, and is
      skipped when the exe or GGUF is absent. `serve/qwen4moe_fake_engine.py` lets the test check itself in CPU CI,
      as `glm_dsa_fake_engine.py` does for GLM. `serve/test_engine_contract.py` is GLM's contract (it starts
      `--glm-pack`, uses GLM token ids and asserts `engine_kind == glm-fast`); it is not edited.
- [ ] 5.2 Flag names follow the agreed set: `--serve --max-context --kv --drafting auto|off --gpus --cpu-threads
      --prefill-chunk --reserve-gb --profile --cal-file`, plus:
  - `--model FILE`: the GGUF, read in place (maya.py's `server_command` gets a qwen4moe branch, 3B);
  - `--layer-split auto|<first layers>`: `serve/server.py`'s `engine_args` adds it to every config with two or more
    GPUs unless the family is ik2 or ling (server.py:2599-2600). The engine takes it (3A, layer split).
  - `--parallel N`: written into the config at a start (maya.py:7412-7414); the server caps it by `MAYA_PAR_MAX`;
  - `--ep`, `--tp N`, `--vision on|off`;
  - `--ablate FILE --ablate-default on|off --ablate-layer N --ablate-scale X` (`serve/models.py`'s `ablate_args`
    writes them for every family in `ABLATE_FAMILIES`);
  - `--eos a,b` (5.1c);
  - every other 3A feature's flag, named as the other engines name it (3A, 3C).
  - The new qwen4moe branch in `serve/models.py` writes only names the engine takes. `CONTEXT_TESTED` gets an entry
    under INFO engine_kind `qwen4moe`.

### Step 6: Every optimisation and feature (section 3), each with a test or a bench line

3C's inventory says what is left; a row closes with its test.

### Step 7: Maya integration (section 3, part B)

### Step 8: When the model arrives
- [ ] 8.0 Is the file in the `c1ba741d` format? This comes first, before 8.1.
  - `tools/qwen4/spec_manifest.json` lists, from the vendored `c1ba741d` files: every `qwen4exp.*` and `tokenizer.*`
    key the loader reads (required or optional, type, array-length rule); every tensor name (shape as a function of
    the hparams, allowed types); the file layouts `c1ba741d` writes.
  - `maya-qwen4moe --check-file FILE...` prints the missing, unknown and mismatched keys and tensors. The setup runs
    it before it writes a config.
  - It also compares the file's embedded `tokenizer.chat_template` with the vendored `Qwen4-35B-A3B.jinja`. If they
    differ, it says so, and the owner decides which one the server renders (llama.cpp renders the embedded one by
    default).
  - Clean: go on to 8.1. Anything unknown or mismatched: stop step 8 and report to the owner. Following a newer
    llama.cpp revision changes the specification and needs the owner's go; nothing is adapted silently.
  - INFO carries `spec_ref=c1ba741d` (not `spec=`, which names the drafting mode), and the start log says the same.
- [ ] 8.1 Pin the download: every file (trunk, MTP, PLE table, split parts) with revision, sha256 and licence, and the
      mmproj (repo, revision, sha256) in the `"vision"` entry. Write `tools/qwen4/download.json` and add a
      `LICENSE.qwen4` if the licence needs it.
- [ ] 8.2 On the real file, against llama.cpp `b12957` + PR. Golden capture.
  - 8.2a The CPU reference: teacher-forced logits for 16 to 32 tokens on 3 prompts. In the workspace if the file fits
    its disk and the workspace can download it; otherwise in Step 9, on jupiter.
  - 8.2b CUDA on one V100 (Step 9): teacher-forced logits over the first 64 tokens of llama.cpp's greedy stream,
    within the bar; greedy agreement is counted where the top-1/top-2 margin is above 1e-3.
  - The token ids (with `tokenizer-compat/`) and the end set against llama.cpp; the tower's embeddings and the first
    tokens of a picture prompt against `llama-mtmd-cli`; `--ppl` and `--kld` against llama.cpp.
- [ ] 8.3 `--bench` on our cards; calibrate drafting, fit and contexts; fill in the docs' numbers (Step 9, row k).

### Step 9: Hardware validation on jupiter, sun and uranus

The machines, their rules and what no machine covers are in section 8. This step is the run itself.

- [ ] 9.0 Start rule
  - Step 9 starts only when everything else is ready, on one frozen commit:
    - Steps 1 to 8.1 are done, except the GPU runs (M0 in the order above).
    - Green on that commit: the CPU tests; the contract tests on the CPU engine and on the fake engine; the
      clean-room guard; the compile gates of 4.8 (Linux: CUDA sm_70 on 12.x and sm_75 to sm_120 on 13.x, HIP
      gfx1151/gfx1100/gfx1201/gfx942, SYCL; Windows: CUDA, HIP and SYCL).
    - The tiny-GGUF and vision-tower goldens are committed. The real model's goldens were made in the workspace if
      the file fits there. 9.1's llama.cpp build on jupiter is scripted when they were not, and for rows h and j on
      the real model.
  - `tools/qwen4/hw_validate.py --dry-run <machine>` (new, in the clean set) prints every command, the disk and RAM
    budget check and the expected time. The owner reads it first.
  - For each machine, the owner confirms that the overnight v1.1.94 release checks have finished and that the machine
    is free, then gives the go.
  - Exception (section 6, D5): row a's kernel parity on the tiny GGUFs starts on jupiter as soon as the kernels
    compile, ahead of the rest of this rule, once venus is shared with the session through Remote Control (ssh and
    scp only) and jupiter is free (its lane locks held by nobody, no release run).
  - Runs keep clear of each machine's nightly run, which pulls and builds the machine's own checkout
    (`docs/RELEASE-CHECKS.md` shows 03:30; check `crontab -l` or the scheduled tasks).
  - Addresses come from the owner. Never guess one, and never write a full address into the repo. uranus's comes
    first: .55 as given, but the release scripts used .77.
  - First record each machine's OSes, GPUs, driver and toolkit in `docs/QWEN4.md`.
- [ ] 9.0b venus and transport
  - venus does only the light work section 8 allows: ssh, scp and git archive. It builds nothing, runs no test,
    downloads no model, and relays only the source archive, golden files and logs.
  - Each machine downloads the real model itself, from `tools/qwen4/download.json` (pinned, sha256-checked), into our
    folder and within its disk rule. The model never passes through venus.
  - The workspace is a cloud VM with no route to the LAN. It reaches the machines only through the owner's Remote
    Control folder on venus (section 8); otherwise the owner runs the dry-run's commands.
- [ ] 9.0c How each machine is used, on top of section 8's rules
  - Our folder: a git archive of the frozen commit, unpacked in a folder of its own (for example
    `~/q4/Project-Maya-Dev`, so that its `../Maya-data` models folder is its own), with `build-q4-*` build
    directories and `XDG_CONFIG_HOME` pointed at a folder of its own.
  - Never touched: the machine's own checkout, `build/`, configs, models and `~/.config/project-maya`. No
    `--rebuild`. The legacy Qwen3.8 engine is never run; its regression check is the CPU-side routing and template
    tests plus the owner's own nightly.
  - `./maya.sh --setup` runs only in our folder, only for qwen4moe and only after asking. It is needed because the
    bench reads only a config the setup wrote.
  - Before each item, the quiet check that `maya_bench` and `maya_nightly` use: no other GPU process, CPU load under 2,
    no heat flag, no held lock. Then take the GPU lock(s), and release them afterwards: jupiter's lane locks
    `~/maya-ci/locks/gpuN` (passed to the bench with `MAYA_GPU_LOCKS`); sun's `radeon` lock, plus `~/hy4/locks/v100`
    for the eGPU; uranus's GPU lock.
  - On jupiter the harness polls `nvidia-smi` for section 8's 80 °C stop.
  - All machines: kill by PID only; no reboots.
  - No toolchain installs and no system-setting changes (page file, kernel parameters, boot) without asking.
    `.wslconfig` on uranus is allowed (section 6, D4) and is restored afterwards.
  - On uranus, ssh lands in PowerShell, so the harness has PowerShell and `wsl -e` forms of each command.
  - The harness writes one result file per item: commit, machine, OS, driver and toolkit, and pass, fail or not run
    with the reason. A dropped connection resumes without redoing passed items.
- [ ] 9.1 What each machine builds
  - jupiter: maya-qwen4moe and its tests (CUDA 12.x, arch 70), plus the CPU-only build. llama.cpp `b12957` + the
    vendored PR diff (tree `45408fb2` checked), CPU-only, in our folder:
    - when the real model's goldens could not be made in the workspace;
    - whenever rows h or j run on the real model. The workspace cannot make their oracles (logits at long positions,
      `llama-mtmd-cli` on the real mmproj). Without this build, those rows are recorded as not run on the real model.
  - sun: maya-qwen4moe and its tests (HIP gfx1151, ROCm 7.14). The CUDA sm_70 build for the mixed mode, in a build
    tree of its own (CUDA and HIP cannot share one), only if the owner confirms the V100 eGPU is attached.
  - uranus: maya-qwen4moe and its tests, SYCL: with icx on Windows and with icpx in WSL2. Then
    `./maya.sh --setup --backend intel` (qwen4moe only, after asking) on Windows and in WSL, a start and one bench
    line. CUDA sm_86 on Windows only if the owner has put the RTX 3050 back. Never CUDA under WSL2.
- [ ] 9.2 The matrix. "tiny" means the committed tiny GGUFs and tiny mmproj; "real" means the downloaded model and
      mmproj.

| Row | jupiter 1 GPU | jupiter 2 GPUs | jupiter 3 GPUs | sun gfx1151 (Linux) | uranus Windows | uranus WSL2 |
|---|---|---|---|---|---|---|
| a. Kernel parity (ctest): every GPU kernel, LLM and vision tower, against the CPU reference, every dtype | yes (BF16 and FP8 by conversion on Volta) | - | - | yes | yes | yes |
| a2. CPU lane | AVX-512 (Skylake-SP); NUMA on 2 sockets, the only NUMA machine | - | - | AVX-512 with VNNI/BF16 (Zen 5); unified-memory sizing from MemAvailable | AVX2 + AVX-VNNI under MSVC; P/E-core thread placement | AVX2 under gcc |
| b. Engine contract (`serve/test_qwen4moe_contract.py`, all lines and commands) | tiny, real | tiny with `--gpus 0,1 --layer-split auto --parallel 2` | tiny, real | tiny (real if allowed) | tiny, real | tiny, real |
| c. Tiny GGUFs against the llama.cpp goldens: every fixture; chunked = one-shot; MTP on vs off; restore = fresh | yes | yes | yes | yes | yes | yes |
| d. Real model against llama.cpp `c1ba741d` (8.2: teacher-forced logits, then 64 greedy tokens) | yes | yes | yes | if the disk rule allows | if it fits | if it fits |
| e. Multi-GPU modes, each against the 1-GPU logits (note e) | - | the modes of note e | the same with 3 GPUs, plus `--tp 3` | mixed AMD+NVIDIA, only with the eGPU | - | - |
| f. Drafting: MTP (on real if it has the head, else tiny); lookup; speculative sampling (`--sampler-test`); `--drafting auto` into the cal-file; `--mtp-check`; rollback across a pool boundary | yes | yes | yes | yes | yes | yes |
| g. KV formats against our f16-KV run: f16, q8, q4, fp8, k8v4, `--kv auto` | all | f16, q8 | f16, q8 | all | all | all |
| h. Long context, KV streaming off and on; teacher-forced logits at a few long positions against the llama.cpp CPU build, time-boxed | up to the trained maximum | - | up to the trained maximum | what the dashboard leaves free | what 12 GB with KV streaming allows | the same |
| i. Restore points: restore = fresh; a mid-pool restore; PAUSE/resume; kept conversations written at QUIT and read back after a restart | yes | - | yes, with `--parallel` | yes | yes (NTFS paths) | yes |
| j. Pictures: tiny mmproj end to end; on the real mmproj, one non-square picture and one clip of 2+ frames against `llama-mtmd-cli`; VRAM lending (VLEND/VRECLAIM); audio answered with 400 | yes | - | real | tiny (real if allowed) | yes | yes |
| k. Bench and data (note k) | 1x V100 | 2x V100 | 3x V100, plus the profile run | if real is allowed | yes | yes, from WSL's ext4 disk |
| l. Faults: the END / exit 3 path, through an injected fault only, never a provoked GPU fault | yes | - | - | no | yes | - |

  Notes on rows e and k:
  - e. The modes: layer split (auto and explicit), `--gpus`, `--ep`, `--tp 2`, `--parallel` 2 and 4. P2P on a pair
    that allows it, host-staged on a pair that does not (check `cudaDeviceCanAccessPeer`).
  - k. `./maya.sh --bench` as the standard has it: a quiet machine, the lock, a warm-up, 3 answers of 256 tokens, 2K
    and 8K prompts. Also the fit planner against measured use, `--calibrate` and `--speed-calibration`, and
    `maya_golden.py --capture` per layout. On 3 V100s, the profile run on the standard corpus gives
    `data/expert-profile-qwen4moe.bin`, and the bench runs again with it. In WSL2 the model sits on WSL's own ext4
    disk; a run from `/mnt/c` gives correctness only, no speed number.

  Machine notes:
  - jupiter runs first. It holds the real-model oracle when the workspace could not hold it, and the oracles of rows
    h and j (9.1). Delete our folder at the end.
  - sun: the owner gave both permissions the real-model rows need (section 6, D4): disk (our files may go above
    10 GB; check the free space first, about 26 GB on 3 Dec, enough for UD-IQ1_S at 21.3 GB, and delete them
    afterwards) and memory (the dashboard stopped by PID and always restarted afterwards). If the owner boots sun into Windows (HIP SDK), rows a to c and
    i to j run there too, plus two checks: the runtime DLLs sit beside the exe, and the launch flush of 2.5 works.
  - uranus: Windows first, then WSL2, on the same commit. A warm-up start comes before the timed rows (the first start
    after a build compiles kernels for about 10 minutes). In WSL the model sits on WSL's own ext4 disk, not `/mnt/c`,
    and the pinned budget stays small. If WSL's RAM is too small, `.wslconfig` may be changed (section 6, D4): Maya never
    writes it otherwise, the change needs `wsl --shutdown`, which stops everything running in WSL, and it is restored
    afterwards. Windows against WSL:
    compare the tiny-GGUF tokens and logits, and record any difference. Windows-only checks: a model path with
    non-ASCII characters; the commit and pinned caps in INFO; the stdio protocol in binary mode. The harness resumes
    when the machine drops offline.
- [ ] 9.3 Results and clean-up
  - `docs/QWEN4.md` gets a "Tested on" table: commit, machine, OS, driver and toolkit, GPUs, and each row as pass,
    fail or not run with the reason. `RELEASE-CHECKS.md` gets a row.
  - A failing row is fixed in the workspace and CI goes green. Then only the failed rows re-run on that machine,
    under the same rules.
  - At the end on each machine: copy the logs and result files back; delete our folder; release the locks; restore
    sun's and uranus's dashboards; check that free disk space is back to its starting figure.
  - Adding qwen4moe to a machine's `maya-nightly.json` is the owner's call, after merge.
- [ ] 9.4 What no machine covers is built and compile-checked (4.8) but ships untested. The list is in section 8;
      `docs/QWEN4.md`, `RELEASE-CHECKS.md`, the release notes and the setup's notice repeat it.

## 3. Feature checklist (day-one parity)

### A. Engine features (the union of maya, ds4, mm3, hy4, ik2, ling)

Platforms
- [ ] NVIDIA CUDA sm70+: Linux · Windows (not WSL2, which Maya does not support for NVIDIA). Pascal (sm_60/61)
      experimental, as the README says for the other engines: the portable path of 4.0, compile-checked, never tested.
- [ ] AMD HIP: Linux · Windows.
  - Validated targets gfx1100, gfx1151 and gfx1201.
  - Portable paths for gfx1030 (older dot4) and gfx1103 (no WMMA).
  - Wave64 gfx906/908/942/950 through our own wave64 handling (4.0), since `hip_compat`'s 32-lane mapping is
    excluded.
  - Strix Halo / Gorgon Halo unified memory, sized from MemAvailable.
- [ ] Intel SYCL: a discrete Arc A- or B-series card, 8 GB or more, one card (no engine supports integrated Intel
      graphics): Windows · WSL2 · native Linux.
  - The Level Zero runtime env (`ONEAPI_DEVICE_SELECTOR=level_zero:gpu`, `SYCL_CACHE_PERSISTENT=1`,
    `ZES_ENABLE_SYSMAN=1`); allocations split under the A-series' 4 GiB single-allocation limit; i915 direct
    submission; the WSL2 memory line.
  - Maya's Intel baseline today is plain decoding, text only, one request at a time (GLM and ik2). Drafting, vision
    and `--parallel` on Intel are new work: built, and untested until uranus.
- Apple Metal: out of scope
- [ ] CPU: AVX2 / AVX-512 expert lane, with a portable fallback for x86 without AVX2, aarch64 (DGX Spark / Grace) and
      ppc64le (the AC922), where the GLM path runs
- [ ] Windows on all three backends: the OS layer and the HIP-on-Windows rules of 2.5, and the Windows compile gate
      of 4.8.
- Hardware tests: jupiter (CUDA sm_70, 1 to 3 GPUs, Linux), sun (HIP gfx1151 on Linux, and on Windows if the owner
  boots it; the AVX-512 lane on Zen 5; mixed AMD + NVIDIA if the V100 eGPU is attached) and uranus (SYCL on one Arc
  B580 under Windows and WSL2; CUDA sm_86 on Windows if the RTX 3050 is back). Details in section 8 and Step 9;
  everything else ships untested (section 8).

Memory and placement
- [ ] Experts in three tiers, VRAM / RAM / SSD, with a hot cache and an expert profile / hot seed. The profile is
      saved as it learns (`--expert-profile-save[-every]`) and seeds the next start; `data/expert-profile-qwen4moe.bin`
      comes from `--profile-run` / `--profile-out` (Step 9, row k).
- [ ] Experts read in place from the mmap'd GGUF (`--mmap-experts on|off|auto`); an SSD cache in RAM with LRU or LFU
      (`--ssd-cache`, `--ssd-policy`); direct I/O; RAM-tier caps (`--pin-ram-gib`, `--ram-cap-gib`,
      `--expert-vram-gib`)
- [ ] CPU expert lane (our own threads, not hy4_lane)
- [ ] Multi-GPU:
  - Layer split `--layer-split auto|<first layers>` (the server adds it for every family but ik2 and ling), with a
    split search and P2P token states between GPUs.
  - Experts split across GPUs (maya-ik2 does it with `--gpus N`) and expert-parallel prefill (`--ep`, as maya-ling).
    qwen4moe's own `--gpus` takes the list the setup writes (`0,1`), as in `docs/qwen4moe/PROTOCOL.md`.
  - Tensor parallel `--tp N` with `--main-gpu`; GPU auto-sort.
  - Batched rows per part under `--parallel`. The server applies `MAYA_PAR_MAX` to `--parallel` itself.
- [ ] Mixed vendors:
  - AMD + NVIDIA: day one, Linux only as for DeepSeek, untested unless sun's eGPU is attached (no other test PC holds
    both vendors). Wiring in 3B (`serve/mixed_gpus.py`, `mixed_builds`).
  - A helper GPU for the experts VRAM leaves over, and a networked part server (`--remote-part`, `--part-from`,
    `--part-serve`). Each one not built at the merge is listed as "not yet" in 3C and `docs/QWEN4.md` (section 6, D3).
- [ ] NUMA placement · [ ] watchdog · [ ] fit planner `tools/qwen4moe_fit.py`
- [ ] VRAM reserve `--reserve-gb`, set by hand; the AMD setup's own reserve counts as the default.
- [ ] Late reserve, in our own code (not `src/core/vram_late.hpp`): measure the least free VRAM after the memory plan
      and between requests, and keep it per GPU, pack and setting in the pack's `vram-late.txt`
      (`MAYA_VRAM_LATE_MB=0|N`). A start that comes out short prints `INFO reserve_short=<mib>`, and the server starts
      it once more.
- [ ] Windows: pinned and commit caps reported (INFO `gpu_commit_capped_gb`, `pagefile_hint_gb`); a room report
      (`--room-report`).
- [ ] Unified memory (Strix Halo / Gorgon Halo gfx1151, DGX Spark GB10): one pool for experts and system, sized from
      MemAvailable.
- [ ] The PCIe/CPU split reported (INFO `pcie_frac`) and tunable per request.
- [ ] The prompt path borrows expert-pool room (`--prefill auto`, `MAYA_PREFILL_LEND_PCT`).
- [ ] INFO `arena_mib`, for the server's low-RAM warning.
- [ ] PLE table read lazily from the SSD/mmap with a row cache (it is large; possibly FP8 with a scalar scale)

Speed
- [ ] CUDA graphs for decode · [ ] chunked prefill (`--prefill-chunk`) with PP progress lines
- [ ] MTP speculative decoding with the model's own head (one block, chained; section 1), with a verify window: up to
      N drafts checked in one batched pass · [ ] prompt-lookup / suffix n-gram drafting
- [ ] Speculative sampling for sampled requests (temperature > 0): a point-mass draft d stands with probability
      p(d), else a draw from p with d removed, so the tokens keep the plain draw's distribution. `--sampler-test`
      checks it.
- [ ] Draft length adapts: a confidence floor (`--spec-min-p`, GEN `spec_min_p`) and a cumulative cut (`spec_cum`),
      learned per PC. MTP or lookup window chosen per round; `lookup_trust`.
- [ ] Drafting with `--parallel` above 1. One `DP` line per request before its DONE, with kept/offered per draft
      source (MTP head, lookup).
- [ ] `--drafting auto`, measured on Qwen4 request ids the server writes in the model's template (as
      `hy4_draft_ids` / `ik2_draft_ids` do) and kept in the cal-file. `--mtp-check` reports the MTP head's accept
      rate.
- DFlash/DFlash2-, DSpark- and DFly2-style drafters: out of scope on day one, because each needs drafter weights
  trained for the model and none exists for Qwen4 yet. llama.cpp's qwen4exp at `c1ba741d` already taps what its DFlash
  drafters read (each target layer's input as the mean of the HC streams, `t_layer_inp`).
- [ ] Keep the `t_layer_inp` tap and a drafter interface, so a drafter can be added when one is published.
- [ ] `--parallel` (several requests at once)
- [ ] Calibration: `tools/calibrate_qwen4moe.py` (new, in the clean set) measures the PCIe/CPU split, CPU threads,
      the draft floor and drafting on/off through the per-request tuning keys, without a restart. `child_env` passes
      in the engine's measured files (CPU-lane timing, hot experts, route rates, drafting). `maya.py --calibrate` and
      `--speed-calibration` cover the family (3B).

KV and context
- [ ] KV formats FP16 / Q8 / FP8 / Q4, with rotation where it helps; separate K and V formats (`--kv k8v4`);
      `--kv auto`. FP8 KV stays, as mm3 and ik2 ship it. llama.cpp refuses an FP8 cache for qwen4exp, so its oracle
      is our own FP16-KV run on the same file, with a tolerance and a top-1 agreement rate written down in advance.
- [ ] KV streaming for long context · [ ] KV spill to disk (`--kv-spill`, `--kv-spill-dir`)
- [ ] Context up to the model's maximum · [ ] prefix reuse (DONE `reused`) · [ ] kept conversations / slot keep
- [ ] One per-sequence state record, used by MTP rollback, restore points, prefix reuse, kept conversations, PAUSE and
      context reload. It holds:
  - GDN S and the GDN conv window of every linear layer;
  - the PLE conv window ((K−1)·ngram × hc·n_embd) of the PLE layer;
  - attention K/V;
  - indexer raw keys, pooled keys and the pool layout. Pools that hold a cell at or after an edit are stale; all of
    them are when the edit is at or before the sequence's first position;
  - per-cell token id and (t, y, x), since the PLE n-gram history is read back from them;
  - MTP K/V, MTP indexer and the pending h row.
  - Rolling back k rejected drafts: bring S and both conv windows back to the accepted length, by snapshot or by
    replaying the kept tokens (as `c1ba741d`'s rs_replay does); truncate K/V, the indexer and the cell tokens; drop
    the pool the rollback reopened, and re-pool it when it completes again.
  - Day one, a sequence's cells are its own: a shared start or prefix is copied into each sequence, as llama.cpp
    does. Sharing cells across sequences is a later optimisation, and it must keep the PLE history and the pool
    grouping per sequence.
  - Tests: 3.4.
- [ ] Conversation checkpoints of that state, kept with the KV:
  - N kept (`--prompt-cache`); one every M prompt tokens; a root one at the end of the system prompt;
  - one every K written tokens, so the server's own restarts (a think budget closed at a sentence end, the loop guard,
    a fair slice) continue inside the answer instead of re-reading the conversation;
  - the turn token read from the GGUF.
  - Qwen3.8 keeps 6 of about 118 MB, one every 16384 prompt and every 1024 written tokens, and a root one at 2048
    tokens or more. Without them, a 32K-token thinking closed by its budget took 88 s on a V100.
- [ ] Server: Qwen4 restore positions (`marks`/`tail`/`shared`; today computed for the DeepSeek and Ling templates
      only), sent by `restore_keys`.
- [ ] Kept conversations on disk: written at QUIT, model-keyed, size-capped, validated on load, with picture
      fingerprints; prefix keep.
- [ ] Restore points · [ ] PAUSE / resume · [ ] context reload, all through the state record

Answers and control
- [ ] Repeatable greedy across requests and starts (lane parity, `--repeatable`)
- [ ] Thinking budget: think_budget / think_end / think_soft. Server: `Service.run` adds the stop tables
      (`_think_stops`) only under `template.deepseek`, and `sampling_keys` writes think_soft only with them. The Qwen4
      template joins that condition, so the engine closes the thinking itself. Without it, the server's own close in
      `_sliced` stops the engine and calls it again from inside the answer, which a recurrent engine continues cheaply
      only from a decode checkpoint.
- [ ] GEN keys, the union the server writes (unknown keys are ignored): `temperature top_p top_k min_p penalty_repeat
      penalty_freq penalty_present penalty_last_n seed logit_bias rid logprobs ablate cvec think_budget think_end
      think_soft think_stop think_weak think_dig marks tail shared starts`. Also the per-request tuning keys that
      calibration measures with: `pcie_frac spec_min_p spec_cum suffix_draft lookup_trust cpu_threads read_chunks
      miss_skip_w miss_skip_from spec spec_n_min`.
- [ ] Sampling: temperature, top_p, top_k, min_p, repeat/freq/presence penalties (with penalty_last_n), seed, logit_bias
- [ ] logprobs (LP lines; INFO `logprobs=20`, else the server answers 400) · [ ] control vectors (cvec)
- [ ] Refusal ablation: flags `--ablate FILE --ablate-default on|off --ablate-layer N --ablate-scale X`; INFO
      `ablate=1 ablate_default=`; GEN `ablate=1` (the server answers 400 to `ablate: true` without the INFO key).
      Residual capture under `MAYA_ABLATE_CAPTURE`, in our own code (not `src/core/ablate_capture.hpp`), so that
      `tools/ablate_fit.py` can fit the Qwen4 direction. `qwen4moe` joins `ABLATE_FAMILIES` in `serve/models.py`,
      whose `ablate_args` then writes the flags.
- [ ] Vision: our own Qwen3-VL tower in the engine (1.2b, 1.3b, 2.2c, 3.1b, 4.9) plus `serve/qwen4moe_vision.py`.
  - Positions (M-RoPE): token i of an nx × ny picture placed at p0 gets t = p0, y = p0 + i div nx,
    x = p0 + i mod nx and 0 in the 4th slot. The text after it resumes at p0 + max(nx, ny).
  - PLE: image cells hash as `ple.image_token_id`, else as EOS, which cuts the n-gram window of the text that follows.
    Predecessors: for text, by position (the highest cell at the largest pos ≤ p−d); for image cells, by ubatch
    order, and by position before the picture.
  - QSA ranks image cells by (pos, cell). Dense layers (ratio 0) use the 2-D causal mask inside a picture (same t,
    compared on (y, x)).
  - Image embeddings are `n_embd` wide and copied to every HC stream; there is no deepstack input.
  - Video: supported, for parity with Maya's GLM-5.3 video path. Frames are taken as the server already cuts them for
    maya-vision (ffmpeg), go through the Qwen3-VL temporal merge exactly as mtmd does at `c1ba741d` (`[QWEN_VIDEO]`)
    and get temporal M-RoPE positions. The server sends video to qwen4moe instead of answering "reads pictures, not
    videos" (its rule for in-engine towers, `ENGINE_VISION`). Oracle: 1.3b's clip.
  - Audio (`<|audio_pad|>` in the template): refused with a clear 400, "audio is not supported for Qwen4". The PR has
    no audio encoder, and no Maya engine reads audio.
  - INFO `vision=qwen4moe` with the geometry keys, or `vision=off` (5.1b); the server branches on it.
  - The tower's VRAM is lent only while a picture is read (`vision_room`, VLEND/VRECLAIM); `--vision-gpu`.
  - Server: exact picture token counts in `count_tokens` (today DeepSeek and MiniMax only); pictures inside kept
    conversations, with their fingerprints.
- [ ] Checks and measurements (engine modes, lower priority):
  - `--ppl` and `--kld` on the real model in step 8, against llama.cpp `c1ba741d`. The quantised GPU kernels are not
    bit-equal to the FP32 reference, so distributions are compared, not only greedy tokens.
  - `--multi-check`: `--parallel`'s rows against each request run alone.
  - `--parts-check` and `--marks-check`: how section 5's "chunked = one-shot" and "restore = fresh" rows run.
  - `--spec-eval`, `--pack-info`, `--dump-logits`, `--bench-lane`, and GEN `cold=1` (a prompt read again from token
    0, for timing).

Server side (shared, but needs a Qwen4 branch). Qwen4 behaviour lives in new modules of the clean set
(`serve/qwen4_tokenizer.py`, `serve/qwen4moe_chat.py`; section 4); the legacy files only call into them.
- [ ] `qwen4` tokenizer mode, new code: `serve/qwen4_tokenizer.py`. Pre `qwen4` = the qwen35 regex + `ignore_merges`
      (spaces not cleaned), with the `tokenizer-compat/` fallback. It offers what the server reads from a tokenizer:
      `encode(text, parse_special, plain)`, `token_bytes`, `special_ids`, `special_tokens`, `_special_re` and
      `_encode_segment` (`PromptMemo`, serve/server.py:2843-2901), `token_types` and aliases.
- [ ] One loader, `load_tokenizer(dir)`, in that module. It returns the new tokenizer when tokenizer.json's pre is
      `qwen4`, and None otherwise. It never imports the legacy tokenizer module, so no clean-set file imports legacy
      code or names that module.
  - Each place that loads a qwen4moe config's tokenizer calls it first and keeps its existing call as the else branch:
    serve/server.py:8452 (every start), maya.py:8057 (`--bench`) and tools/ci/t1.py:189. These files already import
    the legacy module; no new import of it is added anywhere. The qwen4moe tests call `load_tokenizer` alone.
  - Other families' helpers stay as they are (the hy4/ik2 draft ids, Qwen3.8's draft calibration).
- [ ] `set_up_qwen4moe` always writes `tokenizer/tokenizer.json` with pre `qwen4` beside `vocab.json`. A missed load
      site then fails loudly (the existing module refuses an unknown pre) instead of tokenizing silently as qwen35.
- [ ] Template branch:
  - The one Jinja environment (`ChatTemplate`, serve/frontend.py:52) registers a no-op `generation`/`endgeneration`
    tag that renders its body, as llama.cpp's parser does. Without it the template does not compile, so every Qwen4
    start, the bench and `tools/ci/t1.py` stop with TemplateSyntaxError.
  - Qwen4 is detected before the Qwen3.x heuristics, which would otherwise claim it: `self.qwen4`, tested first (the
    source contains "Reasoning effort is set to " and `<|im_start|>tool\n`). `self.qwen` stays false for it, since
    the server's `<think>\n` assumptions (server.py:4770, 4813) do not hold.
  - Effort map: none/off/minimal → `enable_thinking` false (effort off); low → low; medium/high → high; max/xhigh →
    xhigh; auto/default → no `reasoning_effort` (the template's default, high). `medium` is never passed: the
    template raises on it, and the Qwen3.8 map turns high into medium. `reasoning_effort: "off"` is accepted like
    `"none"`.
  - When the template raises (conflicting settings such as `enable_thinking` true with effort off, a non-boolean
    `enable_thinking`, non-dict tool arguments), the server answers 400 with the template's message.
  - `keeps_thinking` is true (the template defaults `preserve_thinking` to true) unless the request sets
    `preserve_thinking=false`. Thinking levels none/low/high/max, default high; `effort_shown` wired.
  - Otherwise the rendering is the template's: the effort system turn comes first and holds the tools block; a user
    system or developer message becomes a separate system turn after it; tool results go in `<|im_start|>tool` turns;
    thinking is compact.
- [ ] Output parser: `<think>…</think>` with no separators; reasoning ends at `</think>` or `<tool_call>`; the thinking
      budget's forced end is a bare `</think>`; a prefilled assistant message renders as `<think>R</think>C`;
      Qwen3-Coder XML tool calls, including parallel calls and JSON-schema output
- [ ] Stop ids (5.1c): the FIM pad, repo and file-separator ids join the stop ids, and `eos_ids` come from
      `INFO eos`, so finish reasons, ignore_eos and stops inside the reasoning agree with the engine.
- [ ] OpenAI, Anthropic, Responses and Maya model APIs, with streaming, tool calls, stop and the loop guard

### B. Maya integration (from the checklist of existing engines)
- [ ] CMake target `maya-qwen4moe` in `cmake/qwen4moe.cmake`, written fresh (section 4): CUDA, HIP + hipBLASLt
      (optional), SYCL and a CPU-only mode; Windows and Linux; tests. `MAYA_QWEN4MOE_ONLY=ON` builds it alone.
- [ ] docker (Dockerfile, build.sh)
- [ ] maya.py: EXE, backends, `exe_for_target`, `ENGINE_TARGETS`, refresh, `ENGINE_PROCESSES`, bench exe, families,
      `choose_family` (2.3), dispatch, `check_pc`, parallel, constants, `set_up_qwen4moe`, `write_config_qwen4moe`
      (both calling `tools/qwen4moe_setup.py`; the setup writes `installer.family` `qwen4moe`), calibration reset,
      `--calibrate` and `--speed-calibration`, bench chat/name/config/REPORT_LINES, `--qwen4moe-quant`, `--model`
      ids, `--drafting`. Also the places where a new family falls through today:
  - `server_command`'s model flag and missing-file check (7417-7445): qwen4moe reads its GGUF in place with `--model`
    (5.2). Today every other family gets `--pack` and fails "the pack is missing".
  - `set_vram_reserve` (5737): `--reserve-gb`. Without it, a start warns that the engine has no reserve setting.
  - `ABLATE_DIRECTIONS` (5019).
  - The `--check` preview (13785-13795), which today checks a qwen4moe request as GLM or DeepSeek.
  - The start's loading lines (7533-7548).
- [ ] maya.py, Intel (today only Inkling 2 Mini, and GLM-5.3-Flash as an experiment, pass the Intel gates):
      `INTEL_MODELS_ONLY` and `choose_intel_model` (a qwen4moe row); the Intel gates in `check_pc` (2327-2331) and in
      the setup (8384-8387); `compile_engine_intel` with target `maya-qwen4moe`, and `maya-qwen4moe` in the build
      stamp's kept targets (2042-2044), so that rebuilding another engine does not drop it; the `--check` preview
      (13787); `INTEL_RUNTIME_ENV` applied to its start; `serve/model_pull.py` (61-62) and the `serve/models.py`
      options (509-510) for backend intel; `docs/INTEL_ARC.md` and `WINDOWS.md`.
- [ ] Mixed AMD + NVIDIA (3A): `serve/mixed_gpus.py` accepts a maya-qwen4moe HIP config in `auto_found`, `why_not`
      and `config_of` (today maya-ds4 only, 84-121), and `maya.py`'s `mixed_builds` builds maya-qwen4moe's CUDA twin
      (3994; today maya and maya-ds4 only). Linux only, as for DeepSeek.
- [ ] tools/maya_quants.py: FAMILIES/MODEL/SHOWN, MODEL_DEFAULTS (with the source), QUANTS, resolve, family_of,
      config_key, `config_stem` → `maya-qwen4-<key>` (320-331: every `write_config` builds
      `f"{Q.config_stem(family, key)}.json"`, so `config_key` alone writes `None.json`), thinking budget
- [ ] tools/qwen4/: download.json (8.1), chat_template.jinja, pack/convert scripts, `spec_manifest.json` (8.0),
      `parity_inventory.py` (3C), `hw_validate.py` (Step 9); tools/qwen4moe_fit.py; tools/qwen4moe_detect.py (2.3);
      tools/qwen4moe_setup.py; tools/calibrate_qwen4moe.py (3A); data expert profile
- [ ] tools/ci/t1.py: `chat_format`'s template fallback uses `tools/qwen4/` (55); `family_of`'s exe map gains
      `maya-qwen4moe` for a config without `installer.family`; the tokenizer through `load_tokenizer` (189).
- [ ] tools/maya_changed.py: `ENGINES` gains `"maya-qwen4moe": (("src/qwen4moe",), ("Qwen4",))`. Words starting with
      `qwen4moe` or `qwen4` count as Qwen4, not Qwen (today `NAME_TOKENS` files every qwen4moe file under Qwen3.8's
      engine, and `cmake/qwen4moe.cmake` rebuilds the five other engines but not maya-qwen4moe), except `qwen4exp`,
      which stays Qwen3.8's. `tools/test_changed.py` gains cases for `src/qwen4moe/x.cpp`,
      `serve/qwen4moe_vision.py`, `cmake/qwen4moe.cmake`, `tools/qwen4/pack.py`, `data/expert-profile-qwen4moe.bin`
      and a `qwen4exp`-named file.
- [ ] maya_golden.py, maya_nightly.py, setup_dash.py, setup_bridge.py, maya_bench.py; `setup_dash.py` and
      `maya_bench.py` branch on engine_kind `qwen4moe`
- [ ] serve/frontend.py: the `generation` tag and the calls into `serve/qwen4moe_chat.py` (3A, template branch)
- [ ] serve/server.py: args, child_env (the measured files of 3A's calibration), speculation, restore points, vision,
      thinking, ctx, token counts, gguf; the tokenizer through `load_tokenizer` (8452); `"maya-qwen4moe-pictures-"` in
      `PICTURE_DIR_PREFIXES` (2146), the only list `clean_stale_picture_dirs` sweeps, with the folder made by
      `picture_dir()` (Ling's bare `mkdtemp` is the miss to avoid); the Qwen4 conditions for the think-stop tables,
      the restore positions, the stop ids and video; `_context_cost`'s device regex if needed (5.1)
- [ ] serve/models.py: `pack_of` (169-178: an in-place GGUF, like ik2 and ling), `trained_context_of` (290-305),
      `ABLATE_FAMILIES` (437), `CONTEXT_TESTED` (55) under engine_kind `qwen4moe`, the Intel options;
      serve/model_pull.py
- [ ] serve/web: models.js, settings.js, monitor.js, server.js, lib.js (+ logo), state.js, turbo.js. `state.js`: a
      `qwen4` family, matched before the `/cyber-frost|qwen/i` rule (today a Qwen4 model id gets CYBER-FROST's levels,
      default, titles and `sampling_qwen` slot, and its Medium sends a `medium` the template refuses), with levels
      none/low/high/max, default high, its own titles and a `sampling_qwen4` key. `monitor.js`, `settings.js` and
      `server.js` handle engine_kind `qwen4moe`.
- [ ] Tests (serve/): `serve/test_qwen4moe_{frontend,vision,contract,shared,think_budget}.py` and fixture updates
      (`test_qwen4moe_frontend.py` renders byte-identically to the 1.5 goldens for the effort, tools, tool-result and
      preserve_thinking cases); `serve/qwen4moe_fake_engine.py` (5.1d); `serve/test_qwen_template.py`'s
      `test_which_templates_are_qwens` gains Qwen4 (qwen False, qwen4 True); a `state.js` check, run as
      `serve/test_dashboard.py` runs its node checks, that `familyOf` gives `qwen4` for the Qwen4 model id and still
      `qwen` for CYBER-FROST. `serve/test_render_other_models.py` stays green as the Qwen3.8 regression check.
- [ ] Tests (tools/ and tests/): `tools/test_setup_qwen4moe.py` (on a fake install: the config name, the args, the
      start command, the reserve flag), `test_qwen4moe_fit.py`, `test_tokenizer_qwen4.py` (ids against
      `llama-tokenize` `c1ba741d` on a fixed corpus, through the server's encode path with `MAYA_PROMPT_MEMO` on and
      off), the `tools/test_changed.py` cases, and list updates; `tests/qwen4moe/` (the CPU unit tests, in CI, and
      the kernel parity tests)
- [ ] CI: `.github/workflows/tests.yml` gains, as steps or as a job of its own (the python job has 20 minutes): the
      clean-code guard (`python tools/check_qwen4moe_clean.py`); a CPU-only configure of `cmake/qwen4moe.cmake` with
      `MAYA_QWEN4MOE_ONLY=ON` (the guard's configure-time check runs here; no CI workflow configures CMake for it
      today) and its build; the CPU unit tests, the decoder test (2.4) and the kernel parity tests under the CPU
      emulation (4.6); the contract test on the CPU engine and the fake engine (5.1d). The GPU and Windows compile
      workflows are 4.8. `.github/scripts/hf_badges.py` gets a row for the Qwen4 repo.
- [ ] Docs: docs/QWEN4.md (with 9.3's "Tested on" table and section 8's untested list), MODELS.md, SETTINGS.md
      (QWEN4MOE_* rows), MEMORY.md, AMD_MAYA.md, SETUP.md, WINDOWS.md, INTEL_ARC.md, DOCKER.md, RELEASE-CHECKS.md row;
      README.md + ja / zh-CN / pt-BR (table, intro, badge, speed, credits); CHANGELOG.md; licence file if needed;
      docs/qwen4moe/PARITY.md (3C)

### C. Parity inventory (the full checklist behind A)

Section A lists features. The six engines take 264 distinct flags between them (ds4 54, ling 63, ik2 24, hy4 48,
mm3 57, maya 129), and `docs/SETTINGS.md` has about 600 engine-setting rows. This inventory proves the mapping.
- [ ] `tools/qwen4/parity_inventory.py` (new) builds `docs/qwen4moe/PARITY.md` from the sources:
  - each engine's flags (from its argument parser);
  - its INFO and STAT keys and the GEN keys it parses;
  - its `docs/SETTINGS.md` rows;
  - every branch on family or engine_kind in `maya.py`, `serve/server.py` and `serve/models.py`.
- [ ] One row per feature (several flags may share a row). Each row gives the engines that have it; the qwen4moe flag,
      key or setting that provides it; its test; its CUDA, HIP, SYCL and Windows/Linux status; and the PC that tested
      it. Or the row says `n/a: <reason>`, for example another model's own weights or tokens, or one engine's debug
      switch.
- [ ] CI fails while a row has no entry, so a flag that another engine gains later shows up too.
- Rows the audit found missing from A, now in A: `--profile-run` / `--profile-out` (making
  `data/expert-profile-qwen4moe.bin`), `--dump-logits`, `--encode-image` / `--dump-image` / `--images`,
  `--bench-lane` and `--eos`.

## 4. Clean-room rules: what qwen4moe may use

Maya's existing Qwen-shaped code is legacy code, and qwen4moe reuses none of it. That covers the qwen4exp kernels
(QSA, GDN, HC, PLE/n-gram, router, M-RoPE), the GGUF reader, the CPU expert pool, the drafters, the pack tools and
the tokenizer, and also the OS layer, the late VRAM reserve, the ablation capture and the shared CMake targets. The
table says what is off-limits and what replaces it.

| Component | qwen4moe |
| --- | --- |
| Maya's libraries `maya_kernels`, `maya_core`, `maya_engine`, `maya_prefill`, `maya_spec`, `maya_kernels_cpu`, `maya_mmq`, `maya_artifact`, `maya_plan` | **not linked**: our own GGUF reader, kernels, CPU lane, drafters, sampler and planner |
| `include/maya/**` | **not included**: `include/` is not on the target's include path |
| `include/maya/hip_compat` (force-included by `maya_hip_runtime`) | **not used**: the HIP build links plain `hip::host`, with our own `src/qwen4moe/gpu/q4_gpu.h` (4.0) |
| `include/maya/sycl_compat` and `tools/intel_src_pass.py` (the SYCL source rewriter) | **not used**: kernels are written once for every backend (4.0), with our own SYCL layer |
| `maya_hip_runtime`, `maya_sycl_runtime`, `cmake/hip_backend.cmake`, `MAYA_PREFILL_MMQ` | **not used**: `cmake/qwen4moe.cmake` restates the build settings it needs (below) |
| `src/ds4/ds4_os.hpp` | **not used**: `src/qwen4moe/q4_os.*` (2.5) |
| `src/core/vram_late.hpp`, `src/core/ablate_capture.hpp` | **not used**: our own late reserve and residual capture (3A), writing the files and records Maya's tools read |
| The server's existing tokenizer module | **new** `serve/qwen4_tokenizer.py`, written fresh from the tokenizer spec and checked against llama.cpp `c1ba741d` |
| The existing vision helper (`maya-vision`) | **not used**: our own Qwen3-VL tower inside the engine |
| The existing pack tools (`iq_pack.py`, `mtp_pack.py`, `gguf_writer.py`, `gguf_reader.py`, the pack builder) | **not used**: the engine reads upstream GGUFs directly, MTP included |
| The engine stdio protocol (`serve/server.py`) | **reimplemented** from `docs/qwen4moe/PROTOCOL.md`, which is written from what `serve/server.py` reads and writes and from the contract tests; no engine's serve loop is read |
| `third_party/ggml` (MIT, the ggml authors) | `ggml-common.h` only: the quant-block layouts and the IQ tables, the only source of those tables (the legacy literal copy in `include/maya/artifact/dequant.hpp` is not used) |
| `CMakeLists.txt` | one `include()` line for `cmake/qwen4moe.cmake`, and the option `MAYA_QWEN4MOE_ONLY=ON`, which includes it and returns before any legacy check or target |

**The clean set** is every file this PR adds, wherever it lives (`git diff --name-only --diff-filter=A main...HEAD`),
except `docs/`, `data/`, `ref/` and generated goldens. Besides `src/qwen4moe/`, `cmake/qwen4moe.cmake`,
`tests/qwen4moe/`, `tools/qwen4/`, `serve/qwen4_tokenizer.py` and `serve/qwen4moe_vision.py`, that includes
`tools/qwen4moe_fit.py`, `tools/qwen4moe_detect.py`, `tools/qwen4moe_setup.py`, `tools/calibrate_qwen4moe.py`,
`serve/qwen4moe_chat.py`, `serve/qwen4moe_fake_engine.py`, `serve/test_qwen4moe_*.py`, `tools/test_*qwen4*.py` and
the new workflows. The guard's include and copy checks run over all of them.

**What stays shared:** wiring the engine into Maya means editing Maya's own launcher and server files (`maya.py`,
`serve/server.py`, `serve/frontend.py`, `serve/models.py`, `serve/web/*`, `tools/maya_quants.py`). Those edits only
wire the engine in: imports, registrations, table entries and calls into the clean set. Qwen4 behaviour lives in new
modules of the clean set, for example `serve/qwen4moe_chat.py` (template detection, render options, the effort map,
parser hooks, restore positions, stop ids) and `tools/qwen4moe_setup.py` (setup, config, download). The engine binary
and the clean set contain no legacy code. "Modelled on" a legacy file (a contract test, a fake engine, restore
positions, draft ids) means the same checks or behaviour, written fresh; nothing is copied.

**Build.** `cmake/qwen4moe.cmake` is written fresh with its own settings, because the settings that make Maya's GPU
builds correct live in the shared targets:
- CUDA: the arch list filtered to sm_70 and above (sm_60/61 only for the experimental Pascal build, as Maya's own
  filter keeps Pascal only on a Pascal-only PC); CUDA 12.x when 70 or a Pascal arch is in the list (CUDA 13 cannot
  target them); `CUDA::cudart_static` on Windows.
- HIP: `hip::host`; `LANGUAGE HIP` set on its own `.cu` files; the wave64 define for gfx9; `-ffp-contract=on` for
  gfx942/950; hipBLASLt optional.
- SYCL: IntelLLVM and `-fsycl`; precise FP (`/fp:precise` or `-fp-model=precise`), `-ffp-contract=off` and `-mf16c`;
  the correctly rounded divide/sqrt link option (without it, 27% of B580 quotients were off).
- A CPU-only mode.
- No `maya_` or `_maya_` variable or target, no `include/maya` and no `-include`. With `MAYA_QWEN4MOE_ONLY=ON` there is
  no `MAYA_PREFILL_MMQ` (which a HIP configure otherwise requires, and which fetches ggml), no `hip_backend.cmake` and
  no `maya_sycl_runtime`. A normal configure includes the file with its one line.

**The guard**, `tools/check_qwen4moe_clean.py` (1.4), fails the build if any of these is true:
- (a) Text rules, over `cmake/qwen4moe.cmake` and the clean set: a file includes `maya/…`; the CMake file names a
  `maya_` or `_maya_` variable or target, `include/maya` or `-include`.
- (b) The configure-time self-check in `cmake/qwen4moe.cmake` (`cmake_language(DEFER)` plus `get_target_property`,
  walked recursively over `LINK_LIBRARIES`, `INTERFACE_LINK_LIBRARIES`, `INCLUDE_DIRECTORIES` and `COMPILE_OPTIONS`)
  finds `maya_*` (`maya_hip_runtime` included), `include/maya` or `-include`. It runs in the CPU-only configure in
  CI, in the compile gates (4.8) and in every PC build. The text rules alone miss a legacy layer that comes in
  through a shared target.
- (c) A copy check on normalised tokens: a clean-set file shares a block of 8 or more lines with the legacy tree.
  `third_party/` and `ref/` are excluded.
- The guard also prints the number of lines added to each legacy file. The PR description lists each legacy-file
  change with its reason, for the owner's review.

**Wording.** Where a legacy file or class name falls under the owner's wording rules, anything pushed names it by its
role instead (the legacy tokenizer module, the server's engine client, the per-request tuning keys). Before every
push, the added lines and the PR text are checked against those rules.

## 5. How it is tested without the model

| Layer | Oracle | Bar |
| --- | --- | --- |
| Chat template | `llama-server` `c1ba741d` `/apply-template`, and the PR's generation-prompt and chat-session strings (1.5) | byte-identical |
| Output parser | the PR's Qwen4 peg cases in `test-chat.cpp` | same reasoning, content and tool calls |
| Tokenizer | `llama-tokenize` `c1ba741d` on the Qwen3.5 vocab relabelled `qwen4` (1.5); the real vocab in 8.2 | identical ids |
| End-of-generation set | `llama_vocab_is_eog` over every id (5.1c) | identical set |
| Weight decoders | ggml at `c1ba741d` (`quant_goldens.bin`, 2.4) | bit-exact |
| CPU reference | llama.cpp `c1ba741d` on the tiny GGUFs (1.3) | the bars below |
| QSA selection | the oracle's `indexer_sel`, per layer and step | equal sets, except near-ties at the cut |
| MTP head | a llama.cpp `LLAMA_CONTEXT_TYPE_MTP` context; the `--spec-type draft-mtp` dumps | logits within the bar |
| Pictures in the LLM | the libllama harness with mtmd's positions (1.3) | logits within the bar |
| Vision tower | libmtmd `c1ba741d` (1.3b) | nx, ny exact; embeddings within the manifest's bar |
| GPU kernels | the CPU reference (CPU emulation in CI; GPUs in Step 9) | per-kernel tolerance per dtype |
| Engine end to end | llama.cpp on the tiny GGUFs, teacher-forced | logits within the bar; greedy agreement only where the margin is above 1e-3 |
| Chunked = one-shot, MTP on = off, restore = fresh, rollback = a fresh run | itself | teacher-forced logits within the bar |
| FP8 KV | our own FP16-KV run on the same file | tolerance and top-1 agreement rate written down in advance |
| Server | contract tests on the CPU engine and the fake engine, golden JSON | pass |

**Oracle settings**, written into the oracle script and the test manifest. llama.cpp's defaults (an F16 cache, which
the indexer cache shares, and flash attention `auto`, which changes the QSA mask type and kernel path) cannot meet
these bars, so every run pins:
- `-ctk f32 -ctv f32 -fa off`, plus one `-fa on` run and one run with an F16 cache; a fixed thread count and seed.
- `LLAMA_ATTN_ROT_DISABLE=1` except in quantised-KV runs. A quantised K cache is Hadamard-rotated per head, in blocks
  of the largest power of two of at least 64 that divides the head size. Q8/Q4 KV checks either implement the same
  rotation or run both sides with it off.
- Dumps through the eval-callback names: `hc_combine`, `l_last`, `indexer_score`, `indexer_sel`, `result_output`,
  plus the per-op names of 3.1.
- End tokens: both sides use the end set of 5.1c, or both ignore end tokens. A random-weight model emits FIM tokens,
  and llama.cpp stops at them.

**Bars** (the test manifest holds every number):
- Logits are compared by NMSE, with a fixed bar per weight type and KV type. F32 or F16 weights with an F32 cache must
  also meet 3.2's rel. err ≤ 1e-4 against the plain FP32 reference.
- BF16 and quantised weights: llama.cpp's CPU backend rounds activations to each weight's dot-product type, its
  `vec_dot_type` in `ggml-cpu.c` (BF16 → BF16; Q8_0, IQ4_NL, MXFP4 and NVFP4 → Q8_0; Q2_K to Q6_K, IQ1_S/M, IQ2_*,
  IQ3_* and IQ4_XS → Q8_K; F16 and F8_E4M3 keep F32 activations). The reference either has a mode that does the
  same, or the type has its own bar, written down before the run.
- Each bar is justified once by a measured run and recorded. None is taken from llama.cpp against itself: its CPU
  results barely depend on the thread count.
- Every comparison is teacher-forced: the oracle's tokens are fed in. Random weights give tiny margins, so top-1 must
  agree only where the oracle's top-1/top-2 margin is above 1e-3.
- QSA: the selected pool sets match, except for pools whose score is within a relative tolerance of the k-th score
  (set per KV type). Such a step is flagged, and the reference continues with the oracle's selection (a
  forced-selection mode), so one near-tie does not fail the logits that follow. Scores are sums of ReLUs and
  llama.cpp's top-k is an unstable partial sort, so logit-oracle files use at least 4 indexer heads; 1-head files are
  for selection checks only.
- MTP: the head's logits are compared with a llama.cpp `LLAMA_CONTEXT_TYPE_MTP` context. "MTP on = off" stays, as the
  test of the verify step only: a wrong draft head still passes it.

## 6. Decisions (answered 2026-12-03 and 2026-12-04)

1. **Clean-room scope:** the engine and its own files hold no legacy code. Maya's launcher and server files are
   edited only where the engine has to be wired in.
2. **Day-one platforms:** NVIDIA, AMD and Intel, each on **Windows and Linux** (CUDA, HIP, SYCL). Apple Metal is not in
   scope.
3. **MoE only.** The dense Qwen4 (`Qwen4ForCausalLM`, `expert_count == 0`) is not supported; the engine refuses such a
   file with a one-line error.
4. **"qwen4next"** is the legacy engine that runs Qwen3.8-Flash-Next today (the `maya` binary's qwen4exp path,
   `src/program/generate.cpp` + `src/core`). qwen4moe does not touch it, link it or copy from it.

### Answers of 4 Dec

The audit of 4 Dec raised four questions and the real model's arrival five more. The owner's answer to all nine
recommendations, on 4 Dec: "all as recommended".

1. **D1 This revision: go.** Its changes of scope and order stand. The two workflows of 4.8 are approved with a minutes
   policy: the Linux GPU compile workflow runs on milestone pushes and by hand; the Windows workflow runs by hand
   only, about 3 times before the merge.
2. **D2 Fixture generator:** keep `tools/qwen4/make_tiny_gguf.py`. Every file it writes is checked by running it in
   llama.cpp.
3. **D3 What may follow the merge.** The PR may merge with only these rows open, each listed as "not yet" in
   `docs/QWEN4.md`: the networked part server, the mixed-vendor helper GPU (AMD + NVIDIA), the aarch64 and ppc64le CPU
   lanes, the check modes of 3A, and drafting and pictures on Intel. Every other row blocks the merge, in particular:
   every one of the 23 real quants loads and answers; CUDA, HIP and SYCL each build and pass on Windows and Linux;
   chat, tools and thinking; MTP drafting; pictures; the setup and the dashboard.
4. **D4 Test PCs: the permissions are given.** On sun our files may go above 10 GB, and the dashboard may be stopped by
   PID (it is always restarted). On uranus `.wslconfig` may be changed (restored afterwards). The facts stay open and
   are checked at 9.0: uranus's address (.55 as given, or .77 as the release scripts used), whether the RTX 3050 is
   back in uranus, whether the V100 eGPU is attached to sun, and whether sun will be booted into Windows.
5. **D5 Early kernel tests: yes.** Row a (kernel parity on the tiny GGUFs) starts on jupiter as soon as the kernels
   compile, ahead of the rest of 9.0, once venus is shared with the session through Remote Control (ssh and scp only)
   and jupiter is free.
6. **D6 The real vocabulary in the repo: yes,** if its vocabulary-only GGUF is at most 5 MB compressed (Apache-2.0),
   so that CI tests the real tokenizer offline.
7. **D7 The quant the setup suggests:** the largest quant whose main file fits the GPUs with room for the context.
   The n-gram table stays in RAM: only 16 of its rows are read per token. Starting points until Step 9 measures them:
   one V100 32 GB: UD-Q4_K_XL (main file 24.7 GB); two or three V100s, or a 192 GB unified-memory PC like sun:
   UD-Q8_K_XL (40.5 GB); a 12 GB Arc B580 with 64 GB of RAM: UD-Q4_K_XL with part of the experts in RAM.
8. **D8 MTP drafting:** the MTP block inside every main file is the default. The 2 GB Q8_0 MTP file is an option, and
   becomes the default for some quants only if Step 9 shows that it drafts better.
9. **D9 Pictures:** `mmproj-F16.gguf` by default (Volta has no BF16, and F32 doubles the size for no gain).

## 7. Risks

- **Size.** The other engines are 13k to 56k lines each, and they take 264 distinct flags between them (3C). Parity
  with all of them is weeks of work, not a day. The order is in section 2: the model runs on the CPU path as soon as
  it arrives, if it fits; every GPU run waits for Step 9; steps 6 and 7 follow feature by feature.
- **Three GPU backends × two OSes on day one.** The workspace where the code is written has no GPU, so kernels are proved
  there against the CPU reference (under the CPU emulation) and compile-checked for every architecture, in the
  workspace and in CI on Linux and Windows (4.8). Before merge, each backend is built and run in Step 9 on the
  NVIDIA, AMD and Intel cards the test machines have; what no machine has stays compile-checked only (below).
- **Speed tuning needs the real model.** Kernel speed can be measured on tiny GGUFs only roughly; the numbers come in step 8.
- **The download format is unknown** (official GGUF? unsloth? FP8 PLE table? separate trunk, MTP and PLE files?).
  Step 8.0 checks it against the `c1ba741d` format; a change of specification is the owner's decision.
- **The specification can move.** `c1ba741d` exists only on the PR branch, which may be force-pushed or changed before
  it merges. 1.1b keeps the files and a script that rebuilds the tree from `b12957` and the diff.
- **The workspace is small:** 4 vCPUs, 15 GB of RAM and a small disk (free space checked with `df` at 8.2a). A
  quantised 35B file may fit for a slow CPU check (8.2a); an FP32 copy (about 140 GB) never does, so the CPU reference
  decodes row by row (2.4).
- **Hardware coverage.** The test machines cover NVIDIA Volta on Linux, one AMD APU on Linux and one Intel Arc card on Windows and
  WSL2 (section 8). Everything else is compile-checked only and is marked untested until someone runs it.

## 8. Test machines and hardware validation

The workspace that writes the code has no GPU and no route to the local network. Every GPU run therefore happens on the
owner's PCs, which are reached over SSH from venus. On the night of 3 Dec they run the v1.1.94 release checks: sun until about
23:45 UTC, jupiter until about 01:30 and uranus until about 01:45 on 4 Dec. **Nothing touches them until the owner says they are
free.** Until then the GPU code is compile-checked here for every architecture: CUDA with the PyPI `nvcc`, HIP with Ubuntu's
`hipcc`, and SYCL with the toolchain in `tools/qwen4/sycl_toolchain.sh` (4.8).

| Machine | Hardware | OS | Covers |
| --- | --- | --- | --- |
| jupiter (.85) | 3× Tesla V100-PCIE-32GB (sm_70, PCIe Gen3, no NVLink); 2× Xeon Gold 6138 (AVX-512), 183 GB RAM | Ubuntu 26.04 | NVIDIA on Linux: 1, 2 and 3 GPUs |
| sun (.76) | Radeon 8065S iGPU (gfx1151, RDNA 3.5), 192 GB unified LPDDR5X (Ryzen AI Max+ PRO 495) | Linux, ROCm 7.14 | AMD on Linux, one GPU |
| uranus (.55 as given; the release scripts use .77, to be confirmed) | Intel Arc B580 12 GB (Xe2); i5-12600T, 64 GB RAM | Windows 11 + WSL2 (Ubuntu) | Intel on Windows (icx) and WSL2 (icpx) |
| venus | the owner's PC | Windows 11 | **nothing heavy**: only ssh, scp and git archive |

**Not covered by any machine.** These are built and compile-checked (4.8) but untested, and `docs/QWEN4.md`,
`RELEASE-CHECKS.md`, the release notes and the setup's notice say so:
- NVIDIA newer than Volta (sm_75, sm_80, sm_86, sm_89 with hardware FP8 KV, sm_90, sm_100/120), the CUDA 13 builds,
  Pascal (experimental), and NVIDIA on Windows. Uranus gains an RTX 3050 (sm_86, Windows) once the owner puts it
  back. Also NVLink, more than 3 GPUs, unified-memory NVIDIA (DGX Spark) and the aarch64 and ppc64le CPU lanes.
- AMD discrete cards (gfx1030, gfx1100 to gfx1102, gfx1200/1201: RDNA2/3/4, with PCIe expert streaming and hipBLASLt;
  gfx9 wave64), gfx1103 and AMD multi-GPU. AMD on Windows too, unless the owner boots sun into Windows again: sun ran
  Windows 11 with the HIP SDK until mid-November, and Step 9 then runs those rows there.
- Intel on native Linux, the Arc A-series (its 4 GiB allocation split) and Intel multi-GPU.
- The AMD + NVIDIA mixed mode. It needs a V100 in a USB4 dock on sun, and whether that is still attached is unverified.
  The networked part server across machines.
- The real model on AMD if sun's disk rule excludes it, contexts larger than each machine can hold, quants other than
  the ones run, and a real GPU fault.

**Rules per machine** (from the owner's working rules):
- **jupiter:**
  - Hold the lane lock of each GPU used, and only while running. Select GPUs with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
    `CUDA_VISIBLE_DEVICES=0`, `0,1` or `0,1,2`.
  - **Never use GPU index 3**, a 2 GB Quadro P400.
  - Stop at once if a V100 reaches 80 °C.
  - Keep 40 to 60 GB of disk free. Build in our own folder and delete it afterwards.
  - Kill by PID only. No reboots. CUDA stays 12.x, which sm_70 needs.
- **sun:**
  - The owner's dashboard (port 8080) holds about 136 GB of the unified memory. Stop it only by PID and only when allowed, and
    always restart it.
  - Our files may go above 10 GB for the real-model rows (section 6, D4). Check the free space first (about 26 GB on
    3 Dec) and delete them afterwards.
  - One task at a time. The hardware is expensive, so run nothing risky.
- **uranus:**
  - Take the GPU lock on uranus before any GPU run.
  - Check the dashboard for clients before stopping it, and restore it afterwards.
  - Restore `.wslconfig` and run `wsl --shutdown` at the end.
  - The first start after a build compiles kernels for about 10 minutes.
  - It can drop offline.

**The validation run is Step 9** (section 2). It starts only when everything else is ready and the owner says the
machines are free; the rules above apply to every item of it.

**How the workspace reaches the PCs.** The owner shares a Remote Control folder on venus, used only for the light commands above.
Otherwise the owner runs the steps.
