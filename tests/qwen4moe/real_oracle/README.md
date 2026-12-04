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
| `make_real_oracle.py` | makes all of the above |
| `compare.py`, `q4_real_forced.cpp` | the engine against these goldens |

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

`compare.py` builds `q4_real_forced.cpp` against `libq4_core.a`, runs `q4_ref` on each golden's `tokens` in one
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
at the same positions; at position 5 the logsumexp differs by 2.96 (llama.cpp against itself: 0.78). Telling a
real difference from amplified rounding there needs per-layer dumps (the expert choices first), which the
real-file mode of the oracle does not write yet. llama.cpp's own tiled-on against tiled-off spread at positions 6
and 12 is only KL 0.004 and 0.041 (rms rel 0.048 and 0.103), and at position 5 KL 0.022: the engine is 10 to 70
times further away there, so these positions point to a real difference, which is being traced (plan 8.2).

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
cmake --build build-q4 --target q4_core
python3 tests/qwen4moe/real_oracle/compare.py --build build-q4 --full $FULL --work /tmp/q4real-compare
```

`all` runs `prompts`, `tokenize`, `run`, `batching`, `eog` and `pack`; each can be run alone. On the 4-CPU
workspace with 2 threads: `run` about 4.5 minutes after hashing the parts (the load with `check_tensors` reads all
21 GB in 160 to 175 s; greedy 11 to 44 s and forced 4 to 10 s per prompt), `batching` about 3 minutes, `pack`
15 s, `compare.py` about 1.5 minutes. llama.cpp gave bit-identical rows for the same ubatch in two processes, so on
the same kind of CPU a new run should reproduce the `.q4o` files, `eog.json` and `tokenize.json` byte for byte
(`pack` run twice on the same rows does); `manifest.json` also records the date. Without the model
(`MAYA_TEST_Q4_REAL` unset and no `--model`) `compare.py` prints "skipped" and exits 0.
