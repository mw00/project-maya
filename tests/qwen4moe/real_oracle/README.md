<!-- Project Maya - qwen4moe -->
# Real-file goldens: llama.cpp on Qwen4-35B-A3B UD-IQ1_S

Specification: llama.cpp PR #33626 (commit c1ba741d), MIT

These files hold llama.cpp's answers on the real Qwen4 MoE model (plan step 8.2a): teacher-forced logits on three
prompts, the end set and the tokenizer cases of the real vocabulary. With them the CPU reference
(`src/qwen4moe/q4_ref`) can be checked on the real weights without llama.cpp, and later the GPU paths (8.2b). The
model file is not in the repository and is never copied: every script reads it where it is.

## The model file

unsloth/Qwen4-35B-A3B-GGUF at revision `85a51187d937d87d799be9a10fa30732ee31432c` (Apache-2.0), quant UD-IQ1_S,
two parts. `run` checks both sizes and sha256 values (`--skip-sha` skips the hashing).

| Part | Bytes | sha256 | Holds |
| --- | --- | --- | --- |
| `UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf` | 9,752,076,384 | `83f6df72874c45d9340bb44a4de493a20484422035cb1c9b25cbf36d807a9a96` | 911 tensors: everything but the PLE table |
| `UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | 1 tensor: `per_layer_token_embd.weight`, the PLE n-gram table, IQ4_NL [128, 160003584], 11,520,258,048 bytes |

Every tool is given part 1; llama.cpp and `q4::gguf_model_file` open part 2 by its `-00002-of-00002` name.
llama.cpp's load log (summarized in `manifest.json`, `load_log`): "additional 1 GGUFs metadata loaded", arch
`qwen4exp`, model type 35B.A3B, 56.38 B parameters (the PLE table included), 19.80 GiB, 40 layers + 1 MTP layer,
n_embd 2048, n_embd_out 8192, 256 experts with 8 used, n_vocab 248320 (BPE, pre-tokenizer `qwen4`); tensor types
f32 335, f16 1, bf16 24, q8_0 112, q4_K 158, q5_K 160, iq2_xxs 48, iq2_xs 8, iq1_s 48, iq1_m 16, iq4_nl 2. The PLE
table is mapped lazily with prefetch; the MTP tensors are reported unused (the oracle does not load the MTP head).
`maya-qwen4moe --info` reads the same file as 2 parts, 19.811 GiB, 912 tensors, 40 layers (30 linear, 10 full
attention, all 10 with QSA), MTP 1.

## Files

| File | What it is |
| --- | --- |
| `chat.q4o`, `code.q4o`, `multilingual.q4o` | per prompt: the token ids, llama.cpp's greedy continuation and, at every position of both runs below, the top-64 ids and logits, the logsumexp, max and min of the full row (records below) |
| `manifest.json` | how it was made: the model parts and their sha256, the llama.cpp commit, the settings, every command, the chat template's sha256 and how it was rendered, the load-log summary, the timings; per prompt the text, ids, continuation and its text, and per row the sha256 of the full vector, logsumexp, max, min, top-1 and top-1/top-2 margin; `llama_cpp_batching` (below) |
| `eog.json` | the end set: `llama_vocab_is_eog` over all 248,320 ids, the special ids llama.cpp reports, and every token whose attribute is not "normal" (33 control tokens, 243 unused ids) with its text, attribute and end flag |
| `tokenize.json` | `q4_oracle --tokenize --free` on the real vocabulary: llama.cpp's ids, pieces and detokenization for the oracle's 102 tokenizer cases (the texts it also runs on the tiny vocabulary), special-token parsing on and off |
| `tiled_off/NAME.q4o` | the same records for llama.cpp with ggml-cpu's tiled matmul off, on the same tokens, made on a second machine ("Two golden sets"); `manifest.json` `tiled_off` says how |
| `make_real_oracle.py` | makes all of the above |
| `compare.py`, `q4_real_forced.cpp` | the engine against these goldens (the CTest `q4_real_oracle`) |
| `trace.py` | layer-by-layer comparison of named activations at chosen positions ("Tracing a position") |

## The prompts

| Name | Text | Tokens |
| --- | --- | --- |
| `chat` | `[{"role": "user", "content": "Why is the sky blue? Answer in two sentences."}]` rendered with the file's own `tokenizer.chat_template` (sha256 `50383841...72dd4e78`, the same as `tools/qwen4/chat_template.jinja`), `enable_thinking=True`, `add_generation_prompt=True`. The template adds the system line "Reasoning effort is set to high." and ends the prompt with `<think>`. | 33, special tokens parsed |
| `code` | a Python Dijkstra stub ending in `    while queue:\n` | 76, plain text |
| `multilingual` | a translation prompt with accents (English, Spanish), Chinese and emoji, ending in `日本語：`; the continuation is Japanese (kana and kanji) and is part of the forced run | 82, plain text |

The ids come from `llama-tokenize` of c1ba741d (`--no-bos`: the file sets `add_bos_token` false). The chat template
is rendered as transformers renders it (jinja2 3.1.6 sandbox, `trim_blocks`, `lstrip_blocks`, loop controls, a
pass-through `{% generation %}` block), like `tools/qwen4/make_chat_goldens.py`.

The greedy continuations (32 tokens, no end token among them):

- chat: `The user wants a two-sentence answer about why the sky is blue.\n\nLet me craft a concise, accurate answer: sunlight passes through the atmosphere and air`
- code: `        d, u = heapq.heappop(queue)\n        if d > dist.get(u, float("inf")):\n            continue\n        for v`
- multilingual: `カフェは8時に開店し、クレーム・ブリュレは美味しいです！🎉☕\nFrançais: Le café ouvre à `

## How they were made

The numbers come from the program that made the tiny goldens, `tools/qwen4/oracle/q4_oracle.cpp`, linked against
libllama of c1ba741d, in its `--prompt-ids NAME=FILE` mode (added for this step, with `--greedy N` and `--free`; the
tiny dumps it writes are unchanged). Settings, recorded in `manifest.json` and in each file's `cfg.*` records: CPU
only, 2 threads, n_ctx 256, F32 K and V, flash attention off, no repacked weights (`use_extra_bufts` off, so the
AMX and repack kernels of this CPU are not used), `check_tensors` on, the MTP head not loaded,
`LLAMA_ATTN_ROT_DISABLE=1` (set by the oracle; it only matters for a quantized cache). For each prompt of P tokens:

1. Greedy, as `llama-simple` does it: the prompt in one call with logits at its last token, then 31 calls of one
   token. Each token is the argmax of the row before it (the first index of the maximum); end tokens are not treated
   specially. The rows are those of positions P-1 to P+30.
2. Forced: the prompt and the continuation, T = P + 32 tokens, in one call (n_batch = n_ubatch = T, so one ubatch),
   with logits at every position 0 to T-1.

Row p holds the logits after token p, that is the prediction of token p+1. At every continuation position the
forced argmax is the greedy token (32 of 32 for each prompt), and the smallest top-1/top-2 margin there is 0.187
(chat), 0.174 (code) and 0.418 (multilingual), so no position is below the 1e-3 margin of plan section 5.

`make_real_oracle.py` renders and tokenizes the prompts, runs the oracle and condenses the full rows into the files
here (top-64 ids by falling logit, then rising id; logsumexp in float64). The committed part is about 0.5 MB.

### NAME.q4o

Q4O1 files (`tools/qwen4/q4oracle.py`, `tests/qwen4moe/q4o.h`), dims in C order:

| Record | Type | Dims | Meaning |
| --- | --- | --- | --- |
| `prompt_tokens` | i32 | [P] | the prompt ids |
| `continuation` | i32 | [32] | llama.cpp's greedy tokens |
| `tokens` | i32 | [T] | prompt + continuation: what the forced run processed |
| `positions` | i32 | [T] | 0 to T-1 |
| `process_sizes` | i32 | [1] | {T}: the forced run is one call |
| `logit_positions` | i32 | [T] | the positions of the rows of `topk_*` |
| `greedy_process_sizes` | i32 | [32] | {P, 1, ..., 1}: the calls of the greedy run |
| `greedy_logit_positions` | i32 | [32] | P-1 to P+30: the positions of the rows of `greedy_*` |
| `n_vocab` | i32 | [] | 248320 |
| `topk_ids`, `topk_logits` | i32, f32 | [T, 64] | the 64 largest logits of each forced row |
| `logsumexp`, `logit_max`, `logit_min` | f32 | [T] | of each full forced row |
| `greedy_topk_ids`, `greedy_topk_logits` | i32, f32 | [32, 64] | the same for the greedy rows |
| `greedy_logsumexp`, `greedy_logit_max`, `greedy_logit_min` | f32 | [32] | |
| `cfg.*` | i32 | [] | the context settings, as in the tiny dumps |

### The full rows (never in the repository)

`$FULL/NAME/forced_PPPP.f32` and `$FULL/NAME/greedy_PPPP.f32`: raw little-endian float32, 248,320 values
(993,280 bytes) per row; 383 rows, 380 MB for the three prompts. `$FULL/manifest.json` maps each file to its
prompt, position and sha256; `manifest.json` here has the same sha256 per row, and `make_real_oracle.py verify`
checks a `$FULL` against it. `$FULL/batching/` holds the rows of the next section (100 MB).

## llama.cpp against itself

How far llama.cpp moves when only the batching changes decides what a comparison can expect. `make_real_oracle.py
batching` runs the chat prompt again, alone (33 tokens) and with its continuation (65 tokens), one greedy token
each, so that the same positions exist at ubatch sizes 33, 34, 65 and 66; `pack` writes the result to
`manifest.json` (`llama_cpp_batching`). rms rel is sqrt(sum d^2 / sum l^2) over the full row, KL is over the full
softmax.

- Deterministic: the same ubatch in two processes gives bit-identical rows (row 32 at ubatch 33).
- Asking for logits at every position instead of only the last one changes row 64 (ubatch 65) by 2.9e-6 at most.
- The rows depend on which other tokens share the ubatch, not on its size as such. The cause, traced after these
  goldens were made: ggml-cpu's tiled K-quant matmul (`GGML_CPU_TILED_MM`, on by default at `c1ba741d`,
  `ggml/src/ggml-cpu/tiled/tiled.cpp:572-581`) covers Q2_K to Q6_K, IQ1_S/M, IQ2_*, IQ3_* and IQ4_XS (every expert
  type of this file) and is taken for an expert when 8 or more tokens of the ubatch are routed to it
  (`tiled.cpp:1202-1205`), and for a dense K-quant matmul with 8 or more tokens (`tiled.cpp:1209-1219`). A trace of
  token 0 finds the first difference at `blk.0` `ffn_moe_gate` (op 72 of 4060, max |d| 1.8e-7); all earlier ops,
  the router included, are bit-identical, so this is kernel rounding amplified through 40 layers of top-8-of-256
  routing, not a causal leak. With `GGML_CPU_TILED_MM=0` the rows are bit-identical for any batching of 2 or more
  tokens (a 1-token ubatch still differs: llamafile's sgemm skips n < 2). Measured with it on: row 32 at ubatch 33,
  34, 65 and 66 differs pairwise by an rms rel of 0.106 to 0.158 and a max |d| of 1.14 to 1.54 (same top-1); rows 0
  to 64 at ubatch 65 against 66: rms rel median 0.079, max 0.152, KL mean 0.017, max 0.112, top-1 the same at 61 of
  65 positions (flips at margins 0.30 to 0.57). The goldens against the same 65 tokens with it off: rms rel median
  0.082, max 0.153, KL mean 0.016, max 0.115, top-1 60 of 65. `q4_oracle` now pins `GGML_CPU_TILED_MM=1` (the value
  these goldens were made with) unless the caller sets it, and `manifest.json` records it under `settings`.
- The greedy rows (one token per call) against the forced rows (one ubatch) at the 32 continuation positions: max
  |d| 1.88 (chat), 1.46 (code), 2.83 (multilingual); rms rel mean 0.077 to 0.081; same top-1 everywhere.

So the goldens are exact for one batching only: compare the forced rows with an engine that runs `tokens` in one
call (`process_sizes`), the greedy rows with one that follows `greedy_process_sizes`, and expect even then no
closer agreement than this spread. A bar for the engine has to be set against these numbers (plan section 5);
`compare.py` fails only on what they cannot explain.

## The engine against these goldens

`compare.py` runs the driver `q4_real_forced.cpp` (the build's target `q4_real_forced`, `--driver`; or, with
`--build`, compiled with `c++` against `libq4_core.a`), which runs `q4_ref` on each golden's `tokens` in one
call (2 threads), and compares at every position and at the 32 continuation positions. Metrics: top-1 (counted
where llama.cpp's margin is above 1e-3), rel64 (max |d| over the golden's 64 ids / max |l|), rms rel and rel over
the full row (with `--full`), kl64 (KL of the distributions coarsened to the 64 ids plus one bucket), dlse. With
`--full` it also prints the same metrics for llama.cpp's own greedy rows against its forced rows
(`llama_greedy_rows`), the spread of the previous section. It fails on a top-1 disagreement where llama.cpp's
margin is above `--hard-margin` (1.0), a non-finite value, or an engine that cannot load or run the file.

First run, on the snapshot this directory was made on (2026-12-04): the engine loads the split file (part 1
given, 2 parts, 912 tensors, mapped in under 0.1 s) and runs 65, 108 and 114 tokens in 31, 34 and 27 s on 2
threads.

| Prompt | Positions | top-1 | rms rel max / mean | kl64 max / mean | Top-1 differs at (llama.cpp margin) |
| --- | --- | --- | --- | --- | --- |
| chat | all 65 | 61/65 | 0.254 / 0.091 | 0.328 / 0.028 | 3 (0.34), 12 (0.45), 48 (0.25), 58 (0.43) |
| chat | continuation 32 | 30/32 | 0.167 / 0.082 | 0.072 / 0.011 | 48, 58 |
| chat | llama.cpp greedy rows | 32/32 | 0.134 / 0.077 | 0.076 / 0.010 | |
| code | all 108 | 107/108 | 0.151 / 0.083 | 0.041 / 0.003 | 38 (0.08) |
| code | continuation 32 | 32/32 | 0.151 / 0.087 | 0.010 / 0.001 | |
| code | llama.cpp greedy rows | 32/32 | 0.145 / 0.080 | 0.013 / 0.001 | |
| multilingual | all 114 | 112/114 | 0.185 / 0.092 | 0.111 / 0.008 | 7 (0.30), 70 (0.44) |
| multilingual | continuation 32 | 32/32 | 0.146 / 0.081 | 0.018 / 0.002 | |
| multilingual | llama.cpp greedy rows | 32/32 | 0.138 / 0.081 | 0.046 / 0.003 | |

On average the engine is as far from llama.cpp's one-ubatch rows as llama.cpp's own token-by-token rows are (rms
rel median 0.080 and KL mean 0.033, against 0.082 and 0.016 for llama.cpp with the tiled matmul off), and every
top-1 difference is at a margin below 0.5, where llama.cpp itself flips between batchings. Not at every position: The largest single
outliers are chat positions 5, 6 and 12 (prompt positions): rms rel 0.157, 0.105 and 0.254 and full KL 0.195,
0.283 and 0.392, against 0.065, 0.056 and 0.120 and 0.024, 0.081 and 0.112 for llama.cpp's ubatch 65 against 66
at the same positions; at position 5 the logsumexp differs by 2.96 (llama.cpp against itself: 0.78). The trace
below explains them and every top-1 difference: none is an engine error. They come from the FP32 activations
(llama.cpp rounds the inputs of every quantized product to Q8_K, Q8_0 or BF16; `ref_options::act_round` does the
same) and from near-ties in the expert routing, which any rounding flips and 40 layers amplify. With llama.cpp's
routing forced and the activations rounded, the engine is 4 to 17 times closer to llama.cpp than llama.cpp with
the tiled matmul on is to itself with it off (full KL, mean and max per prompt, "Tracing a position").

`compare.py` is the CTest `q4_real_oracle` (`tests/qwen4moe/CMakeLists.txt`): set `MAYA_TEST_Q4_REAL` to part 1 of
the file and it runs the engine (FP32, one call, 2 threads, the build's `q4_real_forced`) against the tiled-on set,
about 8 minutes; a file of another size than the one the goldens came from (`manifest.json` `model.parts[0]`, for
example another quant) fails it; without the file CTest reports it skipped (compare.py prints "skipped (set
MAYA_TEST_Q4_REAL=...)" and exits 77). It passes on the second machine of the next section.

## Two golden sets

ggml-cpu's tiled matmul makes llama.cpp's rows depend on which tokens share a ubatch (previous sections). The
`tiled_off` step of `make_real_oracle.py` runs the committed tokens again with `GGML_CPU_TILED_MM=0`, forced runs
only, and writes `tiled_off/NAME.q4o` and `manifest.json` `tiled_off`. With the tiled path off the rows do not
depend on the batching: the chat tokens in calls of 16 give rows bit-identical to one call at all 64 positions
computed in calls of 2 or more tokens (the 65th is a 1-token call, which llamafile's sgemm skips), so this set is
the one to compare an engine with that runs in calls of any size (`compare.py --ubatch N` picks it).

The rows also depend on the CPU's kernels. The tiled-off set was made on a second machine (80 threads, AVX-512
without VNNI or AMX; `manifest.json` `tiled_off.system`), where llama.cpp's tiled-on rows reproduce none of the
committed ones (0 of 287) and the multilingual greedy continuation differs from the committed one. So the step
also runs the tiled-on forced runs there (`FULL/tiled_off/on/`), and `against_tiled_on` compares the two kernels on
one machine: KL(tiled on || tiled off) max 0.405, 0.029 and 0.122 (mean 0.033, 0.003, 0.007), rms rel max 0.20,
0.19 and 0.21, top-1 the same at 60/65, 108/108 and 110/114 positions (flips at margins 0.045 to 0.347). This is
llama.cpp's own spread, the yardstick of the next section.

## Tracing a position

Both programs can keep the named activations of chosen positions of the forced run: the oracle with `--dump-pos
LIST` (`make_real_oracle.py tiled_off --dump-pos LIST` passes it on; the eval callback leaves the logits
bit-identical), the engine driver with `--dump-pos LIST --dump FILE`, in the same layout (`dump_positions`,
`tokens`, `process_sizes`, then one record per tensor name, dims [positions, ...]). `trace.py REF --spread ...
--engine ...` takes llama.cpp's tiled-off dump as the reference and its other runs (tiled on, one token per call)
as its spread, and prints per engine and position the first tensor further from the reference than 10 times the
spread, then per layer the block output and the routing: the experts that left and came into the top 8, with the
router logits of both, the reference's and the engine's (`--detail L` lists every tensor of layer L). `q4_real_forced --force-routing
DUMP` makes the engine take llama.cpp's experts from an oracle dump at every (layer, position) it holds
(`ref_engine::set_moe_select`; with `--dump-pos` 0 to T-1 that is every token), so the routing and the arithmetic
can be told apart.

Full-softmax KL(tiled off || row), the tiled-off rows of the second machine as the reference (compare.py's
direction; the other direction gives the 0.405, 0.029 and 0.122 of the previous section for the llama column's
0.35, 0.029 and 0.13), at the positions where the top-1 differed or the KL stood out (fp32: the CTest's engine; act:
`--act-round`; F: with llama.cpp's routing forced; llama: tiled on):

| Prompt, position | fp32 | act | fp32 F | act F | llama |
| --- | --- | --- | --- | --- | --- |
| chat 5 | 0.014 | 0.022 | 0.0015 | 0.0004 | 0.098 |
| chat 6 | 0.323 | 0.0075 | 0.011 | 0.0054 | 0.022 |
| chat 7 | 0.330 | 2.84 | 0.637 | 0.021 | 0.235 |
| chat 12 | 0.380 | 0.070 | 0.023 | 0.031 | 0.088 |
| chat 13 | 0.225 | 0.161 | 0.052 | 0.055 | 0.349 |
| chat 58 | 0.093 | 0.046 | 0.0071 | 0.0062 | 0.240 |
| code 38 | 0.019 | 0.0040 | 0.0074 | 0.0006 | 0.012 |
| multilingual 7 | 0.028 | 0.020 | 0.0028 | 0.0020 | 0.024 |
| all chat, max / mean | 0.38 / 0.035 | 2.84 / 0.063 | 0.64 / 0.015 | 0.055 / 0.0038 | 0.35 / 0.029 |
| all code, max / mean | 0.034 / 0.0030 | 0.024 / 0.0024 | 0.011 / 0.0011 | 0.0053 / 0.0006 | 0.029 / 0.0026 |
| all multilingual, max / mean | 0.16 / 0.0092 | 0.074 / 0.0063 | 0.014 / 0.0019 | 0.0073 / 0.0012 | 0.13 / 0.0075 |

- Act F, the engine with llama.cpp's activations rounding and routing: top-1 the same at 64/65, 107/108 and
  113/114 positions. The three flips are at llama.cpp gaps (its top-1 over the engine's pick, here its top-2) of
  0.114 (chat 11), 0.226 (code 12) and 0.078 (multilingual 68), which the engine has at -0.004, -0.006 and -0.063:
  errors of 0.12, 0.23 and 0.14 on that gap, against 0.42, 0.061 and 0.29 for llama.cpp tiled on at the same
  positions (it flips chat 11 too), with KL 0.0024, 0.0051 and 0.0027 against llama.cpp's 0.018, 0.0034 and 0.018
  there. Code 12 is the one where the engine is further than llama.cpp, and its error there is an ordinary one: over
  all positions the engine's error on llama.cpp's top-1/top-2 gap averages 0.14, 0.085 and 0.098 per prompt (max
  0.87, 0.31 and 0.37), llama.cpp tiled on's 0.34, 0.18 and 0.20 (max 2.8, 0.94 and 1.0). Each flip is a gap below
  0.23 crossed by an error of the size the engine makes everywhere and llama.cpp makes more often.
- The routing: this file's routers are flat (where a swap happens, the reference's 8th and 9th router logits are
  0.001 to 0.1 apart, around -4.3). Even with llama.cpp's routing forced in every earlier layer and token, the
  engine's own pick differs in 381 of the 2,600 (layer, token) selections of the chat prompt with `--act-round`
  (639 in FP32); llama.cpp tiled on against tiled off swaps at the same kind of near-ties (at chat position 7 in
  16 of 40 layers). The first swap at chat 7 with `--act-round` is in layer 2, where the reference has the expert
  that left 0.005 above the one that came in and the engine has it 0.005 below: an error of 0.010 on logits near
  -4.5, with the engine's router logits at a relative L2 distance of 0.0021 from the reference's, against 0.0018
  for llama.cpp's own other runs (which keep the reference's experts there). Past that swap, in layers 3 and 4, the
  reference gaps of 0.023 and 0.033 are -0.035 and -0.036 in the engine (errors 0.058 and 0.069; router logits at
  0.0064 and 0.0085, llama.cpp's 0.0019 and 0.0070), and llama.cpp tiled on swaps one expert in each of these two
  layers as well. `trace.py` prints the engine's router logits of each swap next to the reference's. Such a cascade
  can move one row far: chat 7 with
  `--act-round` (llama.cpp margin 4.1 for " to" after "Reasoning effort is set") has KL 2.84 while its block
  outputs stay within 1.4 times llama.cpp's spread from layer 3 to 38 and the last MoE output is at 2.1 times;
  with the routing forced, 0.021.
- The FP32 activations: positions 6 and 12, the outliers above, go from KL 0.32 and 0.38 to 0.0075 and 0.070 with
  `--act-round` alone. FP32 with the routing forced still differs at chat 7 by 0.64 (0.021 rounded): that position
  is sensitive to rounding, as llama.cpp's own 0.235 there shows.
- Every top-1 difference of the FP32 engine against the committed goldens (chat 3, 12, 48, 58; code 38;
  multilingual 7, 70; margins 0.08 to 0.45) and against the tiled-off set (chat 12, 13, 27, 48, 58, 63;
  multilingual 48, 63; margins 0.09 to 0.59) is such a near-tie: forced routing removes all of them but chat 63
  (margin 0.09). It brings three flips of its own, chat 15 and 22 and multilingual 68 (margins 0.20, 0.18 and
  0.078); at these and chat 63 the KL (0.015, 0.0064, 0.0029 and 0.014) is within llama.cpp's own tiled-on KL at the
  same positions (0.015, 0.026, 0.018 and 0.015). With `--act-round` as well, the three flips of the first point
  remain, all at margins below 0.23.
- The hard margin of 1.0 is a guard against gross errors, not a proof: a routing cascade can flip a confident
  position, as `--act-round` does at chat 7. A bar that cannot be tripped that way needs llama.cpp's routing in the
  repository (the `ffn_moe_topk` records of every position, about 0.4 MB) and the engine run with it, rounded.

## The end set

`llama_vocab_is_eog` is true for 5 ids: 248044 `<|endoftext|>`, 248046 `<|im_end|>`, 248063 `<|fim_pad|>`, 248064
`<|repo_name|>`, 248065 `<|file_sep|>`. llama.cpp's special ids: eos = eot = 248046, pad 248044, nl 198, bos 11
(`,`, a default; the file does not add it). Plan 5.1c asks for exactly this set. `maya-qwen4moe --info` printed
`end ids 248044,248046` on the snapshot above: the three FIM ids were missing.

## What these goldens do not cover

- QSA pool dropping: with top_k 2048 and pools of 4 no pool is dropped below 2052 tokens; the longest run here has
  114.
- The PLE window cut at the PLE end token 248044: no prompt contains it.
- The MTP head (not loaded), several sequences, a quantized cache, flash attention, long contexts, pictures.
- Other quant types: only the UD-IQ1_S mix of this one file. llama.cpp rounds the activations of IQ1/IQ2/K-quant
  products to Q8_K (Q8_0 for Q8_0 and IQ4_NL weights) and the FP32 reference does not, which is part of the spread
  above; each type needs its own measured bar (plan section 5).
- The rows depend on the CPU kernels llama.cpp picks (`manifest.json`, `system`: AVX-512, VNNI, AMX present but
  unused); a CPU with other kernels may give other rows.

## Re-running

Needs the two parts (about 21 GB, mapped, not copied: the 15 GB workspace runs it), a llama.cpp checkout at
c1ba741d with its CPU build in `build-cpu`, Python 3 with numpy and jinja2, and about 1 GB free for `$FULL` and
the engine rows.

```
export MAYA_TEST_Q4_REAL=/path/to/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf   # $MODEL
export LLAMA_DIR=/path/to/llama.cpp                                                     # at c1ba741d
FULL=/tmp/q4real-full                                                                   # outside the repository
ORACLE=/tmp/q4-oracle/q4_oracle

tools/qwen4/oracle/build.sh $LLAMA_DIR $LLAMA_DIR/build-cpu /tmp/q4-oracle
python3 tests/qwen4moe/real_oracle/make_real_oracle.py all --oracle $ORACLE --full $FULL
python3 tests/qwen4moe/real_oracle/make_real_oracle.py verify --full $FULL

cmake -S tests/qwen4moe -B build-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-q4 --target q4_real_forced
python3 tests/qwen4moe/real_oracle/compare.py --driver build-q4/q4_real_forced --full $FULL --work /tmp/q4real-compare
ctest --test-dir build-q4 -R q4_real_oracle            # the same as a test (after cmake --build build-q4)

# the tiled-off set, with activations kept at some positions, and a trace of the engine there
python3 tests/qwen4moe/real_oracle/make_real_oracle.py tiled_off --oracle $ORACLE --full $FULL --dump-pos 5,6,7,12
python3 tests/qwen4moe/real_oracle/make_real_oracle.py pack_tiled_off --oracle $ORACLE --full $FULL
python3 tests/qwen4moe/real_oracle/compare.py --driver build-q4/q4_real_forced --full $FULL --golden tiled_off --act-round
build-q4/q4_real_forced $MAYA_TEST_Q4_REAL tests/qwen4moe/real_oracle/chat.q4o /tmp/rows 8 --act-round     --dump-pos 5,6,7,12 --dump /tmp/chat.act.dump.q4o
python3 tests/qwen4moe/real_oracle/trace.py $FULL/tiled_off/chat.dump.q4o --spread on=$FULL/tiled_off/on/chat.dump.q4o     --spread u1=$FULL/tiled_off/chat_u1.dump.q4o --engine act=/tmp/chat.act.dump.q4o --detail 39

# llama.cpp's routing at every position (tiled off), then the engine with it
GGML_CPU_TILED_MM=0 $ORACLE --model $MAYA_TEST_Q4_REAL --out /tmp/allpos --greedy 0 --threads 2 --n-ctx 256     --prompt-ids chat=$FULL/tiled_off/ids/chat.ids --dump-pos $(seq -s, 0 64)
build-q4/q4_real_forced $MAYA_TEST_Q4_REAL tests/qwen4moe/real_oracle/chat.q4o /tmp/forced/chat 8     --act-round --force-routing /tmp/allpos/chat.dump.q4o
python3 tests/qwen4moe/real_oracle/compare.py --no-run --work /tmp/forced --prompts chat --golden tiled_off --full $FULL
```

`all` runs `prompts`, `tokenize`, `run`, `batching`, `eog`, `tiled_off` and `pack`; each can be run alone
(`tokenize` needs `llama-tokenize` in `$LLAMA_DIR/build-cpu`, which `build.sh` does not build; `tiled_off` alone takes
the committed tokens and needs neither; in `all` it takes the tokens of this run's `run`, which `pack` then commits). The `tiled_off` step takes about 4 minutes on 2 threads with dumps at 15
positions (16 MB per position and prompt). On the 4-CPU
workspace with 2 threads: `run` about 4.5 minutes after hashing the parts (the load with `check_tensors` reads all
21 GB in 160 to 175 s; greedy 11 to 44 s and forced 4 to 10 s per prompt), `batching` about 3 minutes, `pack`
15 s, `compare.py` about 1.5 minutes. llama.cpp gave bit-identical rows for the same ubatch in two processes, so on
the same kind of CPU a new run should reproduce the `.q4o` files, `eog.json` and `tokenize.json` byte for byte
(`pack` run twice on the same rows does); `manifest.json` also records the date. Without the model
(`MAYA_TEST_Q4_REAL` unset and no `--model`) `compare.py` prints "skipped" and exits 0 (77 with `--skip-code
77`, as the CTest runs it).
