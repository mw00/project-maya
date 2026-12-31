# llama.cpp oracle dumps of the qwen4moe tests

Project Maya - qwen4moe

Specification: llama.cpp PR #33626 (commit c1ba741d), MIT

Every qwen4moe test that checks numbers compares Maya with the files in this directory. They are written by
`tools/qwen4/oracle/q4_oracle.cpp`, a small program linked against libllama of llama.cpp commit
c1ba741d4b2f9f4a05b3689f21ccfd74c59e3b06 (the head of PR #33626, CPU build), from the tiny GGUFs pinned by
`tests/maya-core/tiny_manifest.json`. Nothing here is computed by Maya. `tools/qwen4/q4oracle.py generate`
rewrites the whole directory (section "Regenerating") and `tools/qwen4/q4oracle.py check` repeats the checks of
section "Checks".

## Contents

| directory | files (bytes) | total |
| --- | --- | ---: |
| `q4tiny-full/` | batch 294839, batch_probe 272256, decode 103389, chunked 103321, seq2 77581, mtp 155026, state 21120, batch_fa 8425, batch_kvf16 8425, batch_kvq8_0 8425 | 1052807 |
| `q4tiny-sparse/` | batch 230437, batch_probe 391026, decode 103389, chunked 103321, seq2 77581, mtp 199058, state 21120, batch_fa, batch_kvf16, batch_kvbf16, batch_kvq8_0 135569 each, long 367813, cut 168141 | 2204162 |
| `q4tiny-split/` | batch 103293, decode 103389, chunked 103321, seq2 77581, state 21120, batch_kvf16 8425 (no MTP block, so no mtp) | 417129 |
| `q4tiny-wide/` and the 15 `q4tiny-wide-<TYPE>/` | batch 8425 each (logits at the 3 probe positions) | 134800 |
| `q4tiny-conv/` | batch 368732, batch_probe 539201, decode 103389, chunked 103321, seq2 77581, mtp 287122, state 21120, batch_fa, batch_kvf16, batch_kvbf16, batch_kvq8_0 273864 each, long 589244, cut 166471 | 3351637 |
| the 5 `q4tiny-conv-<CTYPE>/` | batch 8425 each (logits at the 3 probe positions) | 42125 |
| `q4tiny-fp8/` | batch 215132, batch_probe 146369, decode 103389, chunked 103321, seq2 77581, mtp 155026, state 21120, batch_kvf16, batch_kvq8_0 120264 each | 1062466 |
| `tokenize.json` | tokenizer cases of q4tiny-full.gguf | 57209 |

72 dumps of 8,265,126 bytes plus tokenize.json: 8,322,335 bytes. `<TYPE>` is one of BF16, F16, IQ4_NL, IQ4_XS,
MXFP4_MOE, Q2_K, Q3_K_M, Q4_0, Q4_1, Q4_K_M, Q5_0, Q5_1, Q5_K_M, Q6_K, Q8_0; `<CTYPE>` one of Q8_0, Q4_K_M, Q6_K,
IQ4_XS, Q4_K_M-mix.

## File format (Q4O1)

All integers little endian, no padding: `char[4] "Q4O1"`, `u32` record count, then per record `u32` name length,
the name (UTF-8, unique in the file), `u32` dtype (0 f32, 1 i32, 2 i64), `u32` ndim (0..8, 0 is a scalar), `u64`
dims (C order, the last one contiguous), then the elements. A ggml tensor with `ne = {ne0, ne1, ne2}` is stored with
dims `[ne2, ne1, ne0]`, so the token axis comes first. Readers and writers: `tests/maya-core/q4o.h` (header-only
C++17) and `tools/qwen4/q4oracle.py` (Python; numpy is needed only for the checks).

```
q4o::file f = q4o::read("tests/maya-core/oracle/q4tiny-full/batch.q4o");
std::vector<float> logits = f.at("logits").f32();      // dims {40, 640}
```

Notation below: T = 40 prompt tokens, V = 640 (n_vocab), E = n_embd_out = hc * n_embd (the width of the
hyper-connection residual: hc streams of n_embd), L = layer index.

## Models

The GGUFs live in `bench/qwen4moe/` (git-ignored) and are made by
`python3 tools/qwen4/make_tiny_gguf.py --out bench/qwen4moe --variant all --quantize`. `generate` refuses to run
when a file's sha256 differs from the manifest. full, split, sparse, wide and dense hold F32 tensors only. conv and
fp8 hold what `conversion/` writes with its default `--outtype auto` for a BF16 checkpoint (MOSTLY_BF16): F32 for
1-D tensors, `*_norm.weight`, `ffn_gate_inp`, `ffn_gate_inp_shexp`, `ssm_conv1d` and names not ending in `.weight`,
BF16 for the rest; fp8 keeps an F8_E4M3 n-gram table with its F32 `per_layer_token_embd.scale`, as the converter
preserves an FP8 checkpoint's table (file type MOSTLY_F8_E4M3, 42). The 15 `q4tiny-wide-<TYPE>` files are
llama-quantize copies of q4tiny-wide, the 5 `q4tiny-conv-<CTYPE>` files copies of q4tiny-conv (`Q4_K_M-mix` is
Q4_K_M with the `--tensor-type` overrides of `CONV_QUANT_RECIPES` in make_tiny_gguf.py, which follow the per-class
types of the published UD-Q4_K_M file). These dumps were made from:

| file | sha256 |
| --- | --- |
| q4tiny-full.gguf | f500cde749faf0360ef8a0cdd72ead75999988b4f708dbbd848a276e94bb34eb |
| q4tiny-split.gguf | b9d4b2da91048edc40f40f67f74fb0d0849be28f958d80da079cd214bd39f6fd |
| q4tiny-sparse.gguf | f0d91c9a006a19f3fa093be9135c2a06e7b957eb609ca9383e6190cc8ff0ef97 |
| q4tiny-wide.gguf | 88756342cabc99ff00941e24614b97d174d0f2c4aee7ac520e203385283d99a7 |
| q4tiny-dense.gguf | 93eed1713a3abf50f990fd37ed36ab3a382dcf62c902f793714d5a1e7ddebb43 |
| q4tiny-conv.gguf | 67ac1c9c23db731f112418ed1374b616ea53a9855c79ab716e307d4fe0df26c0 |
| q4tiny-fp8.gguf | dadb411ff1d98b9dc7f050b86240947b81eafc4b0e5fd9fea08b3da575fdb22b |
| q4tiny-wide-BF16.gguf | ea9f134f7bed46e43e10363756e40f5d4899b96c96f90c8f8c9359eee3d4cbab |
| q4tiny-wide-F16.gguf | 54392f845dd62325fe96d1704aedc1fae55efaef00c7ec2ecbae2b2cb6aedb78 |
| q4tiny-wide-IQ4_NL.gguf | b0c8a820660d1d6b59cb4fd443d2f41c560a2153a21ff311718212b74ac06fd2 |
| q4tiny-wide-IQ4_XS.gguf | 37fa78ff6c14e6e9ad2fb68d75444dfead068bffc7aeaa33794b8c0fdf231dd1 |
| q4tiny-wide-MXFP4_MOE.gguf | 85d73d0f140ae7b163790cd037cacea14ca7fd772ce777e56b884e9b0a0594de |
| q4tiny-wide-Q2_K.gguf | 85afbfbc831641965f38e097789c330199a33f37381d259c7f3414d239178ae7 |
| q4tiny-wide-Q3_K_M.gguf | 1243e3cc0425b66ae8045d47c5741e991a02809a1f4c2248b8533c208412b23a |
| q4tiny-wide-Q4_0.gguf | a17c1ef4060107ac31c9849959bd8b51e72bb951b582c761b0cbd843114c1f0a |
| q4tiny-wide-Q4_1.gguf | 75b1f023b131a5eda1ef5599062841200803142f53afe4b89eff5a8ca65d3466 |
| q4tiny-wide-Q4_K_M.gguf | c8085de2966006a02204d2c7cdbc6f7f391ec319d955357d71e49d1eb551c29e |
| q4tiny-wide-Q5_0.gguf | 943434d0b3ebd356faef922536abba00355cbb3998aaf85018c9723cf9f682b4 |
| q4tiny-wide-Q5_1.gguf | 050c3a1e4750fa477cbb476eec5b0bf5e05365c71057b710cfc9b4d5acf33a45 |
| q4tiny-wide-Q5_K_M.gguf | 489dc6be7abe84a4149fc6a6bf7b8373d30fa3c133a440e03a590d35556569d1 |
| q4tiny-wide-Q6_K.gguf | 71becae8c00c80fb2be7cf0f7f5bbc02ed2bfea8b3dfe74b8a3f0297b03ff896 |
| q4tiny-wide-Q8_0.gguf | cf9446eedee0a1e2af990e7ab94abec0185077343924158f95bbdba477fb194b |
| q4tiny-conv-IQ4_XS.gguf | 41aef7ffc4b916bcc608c9cf34d0aed4d403a9b5698ee360397f361b03922f62 |
| q4tiny-conv-Q4_K_M.gguf | f3dd4f186454d5d9112c0348548122fa4d1d5b465ed850c8d60acaed20a87a45 |
| q4tiny-conv-Q4_K_M-mix.gguf | 54237c4304ef29032d2c1936535e183d1ebba96bf2dee51ed9f7b8596efa75ac |
| q4tiny-conv-Q6_K.gguf | a4dc9eab34c8488645c6c6e96bd0cdf94b69e041c622f6944afc6df47261715a |
| q4tiny-conv-Q8_0.gguf | ad42e5e4961b9549b484783a6727b59b5db6ee89a2cd05fe174d49f2fc6b500a |

Geometry (from the manifest; every trunk layer not listed as full attention is a gated delta-net layer, and the
MTP block is one more full-attention layer):

| variant | trunk layers + MTP | n_embd, hc, E | heads q/kv x dim | experts (used) | full attention | QSA ratio, top_k | PLE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full | 8 + 1 | 64, 4, 256 | 4/2 x 32 | 8 (2) | 3, 7 | 4, 131072 (all 64 pools: drops nothing) | layer 0, image id written |
| split | 6 + 0 | 96, 2, 192 | 6/2 x 16 | 4 (2) | 1, 4 | 8, 131072 | none; tied output, unmerged tensors |
| sparse | 6 + 1 | 128, 4, 512 | 4/2 x 32 | 16 (4) | 2, 5 | 4, 8 (2 pools) | none |
| wide | 4 + 1 | 256, 2, 512 | 4/2 x 64 | 4 (2) | 3 | 4, 131072 | layer 1, no image id |
| dense | 4 + 0 | 64, 2, 128 | 2/1 x 32 | none (dense FFN) | 3 | 4, 131072 | none |
| conv | 4 + 1 | 256, 4, 1024 | 8/1 x 64 | 8 (2) | 3 | 4, 8 (2 pools) | layer 1, image id written, BF16 table |
| fp8 | 4 + 1 | 64, 4, 256 | 4/1 x 32 | 8 (2) | 3 | 4, 8 (2 pools) | layer 1, image id written, F8_E4M3 table and scale |

conv and fp8 also carry the header layout of the published files: sampling keys after `general.type`, license and
tags after `general.size_label`, no `feed_forward_length`, no `tokenizer.ggml.bos_token_id` and no
`tokenizer.ggml.normalizer.nfc`; fp8 has no merged tensors, as an FP8 checkpoint is converted (manifest
`converter_output` and `departures_from_real` list what each file shares with the real headers and where it
departs).

q4tiny-dense is only loaded once, by the smoke run (llama.cpp accepts it; Maya must refuse it, manifest
`maya_expect`). It has no dump. It has no `expert_count` / `expert_used_count` keys, as the converter writes a
dense model.

## Fixed inputs

### The prompt

```
<|im_start|>user
The quick brown fox jumps.<|im_end|>
<|im_start|>assistant
I see <|vision_start|><|image_pad|><|vision_end|> in 2026, ok!
```

(three newlines, none at the end), tokenized with parse_special = true and add_special = false. The oracle checks
at start-up that the file's tokenizer turns the text into exactly these ids, which every run stores as the i32
record `tokens`:

```
pos   id  piece                pos   id  piece
  0  557  "<|im_start|>"        20  395  "sist"
  1   84  "u"                   21  443  "ant"
  2  326  "ser"                 22  198  "\n"
  3  198  "\n"                  23   40  "I"
  4  319  "The"                 24  339  " se"
  5  336  " qu"                 25   68  "e"
  6  466  "ick"                 26  220  " "
  7  300  " b"                  27  565  "<|vision_start|>"
  8   81  "r"                   28  568  "<|image_pad|>"
  9  390  "ow"                  29  566  "<|vision_end|>"
 10   77  "n"                   30  368  " in"
 11  287  " f"                  31  220  " "
 12  391  "ox"                  32   17  "2"
 13  554  " jump"               33   15  "0"
 14   82  "s"                   34   17  "2"
 15   13  "."                   35   21  "6"
 16  558  "<|im_end|>"          36   11  ","
 17  198  "\n"                  37  416  " o"
 18  557  "<|im_start|>"        38   74  "k"
 19  289  "as"                  39    0  "!"
```

- Position 16 holds 558 `<|im_end|>`, the PLE EOS (`qwen4exp.ple.eos_token_id`) of every tiny file except
  q4tiny-conv, and it is the only EOS. The PLE n-gram windows of the tokens after it (17, and 18 for 3-grams) stop
  at it: predecessors at or before an EOS read as EOS, as do those before the sequence start. Its own window is not
  cut. q4tiny-conv has the real files' PLE EOS, the padding id 556 `<|endoftext|>`, which the prompt does not
  hold: there 558 cuts no window, so an engine that cuts at the tokenizer EOS fails it. The oracle accepts only
  558 or the file's padding id.
- Position 28 holds 568 `<|image_pad|>`, the image token, once. It is fed as a plain token id, not as an image
  embedding, so PLE hashes it as id 568 like any other token; llama.cpp substitutes `ple.image_token_id` (or the
  EOS when the file has none) only for embedding batches.

### Other fixed inputs

- seq2, sequence 1: `def add(a, b):\n    return a+` = 448 259 67 67 7 64 11 300 432 284 316 397 259 10 (14 ids).
- state tail: 558 198 557 84 (`<|im_end|>`, `\n`, `<|im_start|>`, `u`) at positions 40..43.
- long prompt (64 ids = `n_batch`): the prompt, then a second turn `<|im_end|>\n<|im_start|>user\nWhy?<|im_end|>\n`
  `<|im_start|>assistant\nBecause` (no newline at the end) = 558 198 557 84 326 198 54 71 88 30 558 198 557 289 395 443
  198 33 68 66 64 84 82 68 at positions 40..63. Its first 40 ids are the prompt, so its rows 0..39 are the batch
  run's (causal attention). The oracle checks the ids against the file's tokenizer like the prompt's.
- cut tail: `Yes!<|im_end|>\n<|im_start|>user` = 56 344 0 558 198 557 84 326 (8 ids), at positions 42..49 after the
  cut: its first two ids differ from the draft's 557 84 at 42, 43.
- Probe positions 0, 17 and 39: the first token; the token after the EOS (its PLE window is cut, and in
  q4tiny-sparse QSA already drops cells there); the last token (40 is a multiple of the pool size, 4 or 8, so its
  own pool is complete and competes with the others).

## Settings

| setting | value |
| --- | --- |
| backend | CPU only (`n_gpu_layers` 0); libllama as a shared library, GGML_NATIVE, OpenMP |
| threads | 2 (`n_threads` = `n_threads_batch`) |
| `n_ctx` | 256 cells; QSA pools: 64 of 4 cells (32 of 8 in split) |
| `n_batch` = `n_ubatch` | 64; the chunked run 5 |
| sequences | `n_seq_max` 1 (seq2: 2), `kv_unified` false, `n_rs_seq` 0 (the cut run: 8), `n_outputs_max` 0 (= n_batch), `n_outputs_max_per_seq` 0 |
| K and V cache | F32 (`type_k` = `type_v` = 0). The QSA indexer cache is a second llama_kv_cache built with the same `type_k`/`type_v`, so it is F32 too; it has no setting of its own. Recurrent states (delta-net, PLE convolution) are always F32. Other cache types: section "Other settings". |
| flash attention | off. With it on, llama.cpp casts F32 K and V to F16 before the kernel (see "Other settings") |
| weights | `use_extra_bufts` false (no repacking), `check_tensors` true, `load_mtp` only for the mtp run |
| `LLAMA_ATTN_ROT_DISABLE` | 1 (`q4oracle.py` sets it in every run's environment; it only matters for a quantised cache) |
| fused ops | as llama.cpp resolves them on the CPU: dsv4_hc_pre, dsv4_hc_post, the top-k mask, RMS_NORM+MUL |
| sampling | none; where a token has to be chosen (MTP draft chain) it is the argmax |

Every dump except batch_probe.q4o ends with i32 scalars `cfg.n_ctx`, `cfg.n_batch`, `cfg.n_ubatch`,
`cfg.n_seq_max`, `cfg.threads`, `cfg.type_k`, `cfg.type_v` (ggml type ids: 0 F32, 1 F16, 8 Q8_0, 30 BF16),
`cfg.flash_attn` and `cfg.repack` (0 or 1).

## Runs and records

Unless said otherwise there is one sequence (id 0), positions equal the token index, and `process_sizes` lists the
number of tokens of each `llama_process` call in order. `logits[i]` belongs to `logit_positions[i]`.

### batch.q4o

The prompt in one call: `tokens [T]`, `positions [T]`, `process_sizes [1]` = {40}, `logit_positions [R]`,
`logits [R, V]`. R = 40 for full, split, sparse, conv and fp8. q4tiny-wide and its 15 quantised copies, and the 5
quantised copies of q4tiny-conv, keep the final logits only: no intermediates, and only the rows at the probe
positions (R = 3: 0, 17, 39), which keeps those 21 files at 8,425 bytes each. In full, sparse, conv and fp8 the file
also holds the intermediates kept at every position (section "Intermediates").

### batch_probe.q4o (full, sparse, conv, fp8)

`tokens [T]`, `probe_positions [3]` = {0, 17, 39}, then the per-op activations of the batch run at those rows
(203 records in full, 153 in sparse, 105 in conv and in fp8; section "Intermediates").

### decode.q4o

16 tokens in one call, then one token per call: `process_sizes [25]` = {16, 1 x 24}; `logits [T, V]` at every
position.

### chunked.q4o

A context with `n_batch` = `n_ubatch` = 5: `process_sizes [8]` = {5 x 8}; `logits [T, V]`.

### seq2.q4o

Two sequences in one context (`n_seq_max` 2). The first call has 22 tokens: sequence 0 with prompt[0..11] at
positions 0..11, then sequence 1 with its ids[0..9] at positions 0..9. Then 4 calls of 2 tokens: (sequence 0,
prompt[12+s], position 12+s) and (sequence 1, ids[10+s], position 10+s). Records `tokens [30]`, `seq_ids [30]`,
`positions [30]` in that order, `process_sizes [5]` = {22, 2, 2, 2, 2}, `logits [30, V]`. The 16 rows of sequence 0
equal batch rows 0..15 bit for bit.

### state.q4o

The prompt in one call (logits only at 39), then `llama_state_seq_get_data` of sequence 0. The tail is decoded one
token per call twice: in the same context (`logits_continue [4, V]`) and in a fresh context after
`llama_state_seq_set_data` (`logits [4, V]`). Also `prompt_tokens [T]`, `tokens [4]`, `positions [4]` = 40..43 and
the i64 scalar `state_bytes`, the size of llama.cpp's blob (full 106,668, sparse 140,948, split 62,100, conv 294,976,
fp8 48,704); the blob
itself is llama.cpp's format and is not stored.

### long.q4o (sparse, conv)

The long prompt (64 tokens) in one call, as batch.q4o: `tokens [64]`, `positions [64]`, `process_sizes [1]` = {64},
`logit_positions [64]`, `logits [64, V]`, and the records kept at every position (`ffn_moe_*`, `indexer_*`, `ple_*`;
section "Intermediates": the oracle asks the eval callback for these names only, and the logits with it on are
the same bits). Only the two files whose QSA drops pools have it (r 4, n_top 2): a token sees up to 16 complete
pools and keeps 2, fewer cells than it sees at 53 of 64 positions (8 of 64 at position 63). Rows 0..39 follow
batch.q4o's (section "Checks"; bit for bit when both come from the same host).

### cut.q4o (sparse, conv)

A cut inside a QSA pool with `llama_memory_seq_rm`, in a context with `n_rs_seq` 8 (`cfg.n_rs_seq`): long[0..39] in
one call, then long[40..47] in one call (a draft of 8 tokens), then `llama_memory_seq_rm(mem, 0, 42, -1)`, which
keeps cells 40 and 41 of the pool of cells 40..43, then the cut tail at positions 42..49 in calls of 6, 1 and 1
tokens. The tail completes pool 10 with other tokens (56 344 at 42, 43, where the draft had 557 84), so its pooled
key must be the mean over 40, 41 (kept) and 42, 43 (new); pool 11 (44..47) is new as a whole. Records: `tokens [56]`
and `positions [56]` (0..47, then 42..49) in feeding order, `process_sizes [5]` = {40, 8, 6, 1, 1}, the i32 scalars
`cut_calls` = 2 (the calls before the cut) and `cut_pos` = 42, `logits [56, V]` (every fed token, the rows dropped by
the cut included), `logits_straight [8, V]`: the tail's rows when the same tokens are fed without the cut in a fresh
context (long[0..39], long[40..41], then the tail in the same calls), and the QSA records of the tail's first call
(positions 42..47), `indexer_score-<il> [6, P]` and `indexer_top_k-<il> [6, K]` for each QSA layer (sparse: 2, 5;
conv: 3), taken by the eval callback, which is on for that call only, in both contexts. Rows 43..47 see pool 10 and
row 47 also pool 11, so a pooled key the cut left stale shows in their scores even where it changes no pick.

llama.cpp c1ba741d does accept this partial `seq_rm` on the hybrid memory of qwen4exp (attention K/V, the indexer
cache and the recurrent states), so the run uses it rather than the state save/restore pattern of state.q4o. The
recurrent part allows it only through `n_rs_seq` (`llama_memory_recurrent::seq_rm`, src/llama-memory-recurrent.cpp
lines 234-259): it takes back at most n-1 tokens of a last ubatch of n <= `n_rs_seq` + 1 tokens (the speculative
decoding rollback; with the default `n_rs_seq` 0 every partial cut is refused), and `rs_replay` then re-runs the
kept tokens of that ubatch before the next ones. The indexer cache drops the raw keys from 42 on and marks the
pooled keys from 42 on stale (`llama_memory_hybrid_idx::seq_rm`, src/llama-memory-hybrid-idx.cpp lines 183-196).
The 8 tail rows equal `logits_straight` bit for bit, the tail's QSA records equal the ones without the cut bit for
bit (the oracle checks it), and the 48 rows before the cut equal long.q4o's.

### mtp.q4o (full, sparse, conv, fp8)

The model is loaded with its MTP block. A target context (default type, `llama_set_embeddings_nextn(true)`,
unmasked: an `h_nextn` row for every token) and a draft context of type `LLAMA_CONTEXT_TYPE_MTP`
(`embeddings_nextn` masked; `ctx_other` = the target, which qwen4exp ignores) are fed the way
`common/speculative.cpp` feeds draft-mtp:

1. Target prefill: the prompt in one call. Its logits equal batch.q4o exactly; `h_nextn` (E wide) is the
   hyper-connection residual after the last trunk layer, before the head mixer.
2. Catch-up: the draft context decodes token x_k at position k paired with the target's `h_nextn` of position k-1;
   row 0 is zeros. One call of 40 tokens, every output on (the driver asks for none; that does not change what the
   draft context computes or caches). Records `mtp_h_in [T, E]` (the rows fed) and `mtp_logits [T, V]`.
3. Draft: 3 calls of one token. Step 0 feeds the argmax of the target's logits at 39, at position 40, with the
   target's `h_nextn` of 39; step s feeds `draft_argmax[s-1]` at position 40+s with the draft context's own
   `h_nextn` of step s-1. Records `draft_tokens [3]`, `draft_positions [3]`, `draft_h_in [3, E]` (the rows fed),
   `draft_logits [3, V]`, `draft_argmax [3]`.

Chains: full 405 -> 237 -> 126 -> 525, sparse 410 -> 82 -> 424 -> 548, conv 221 -> 61 -> 82 -> 255, fp8 296 -> 524 ->
460 -> 443 (the first token is the target's argmax).

### Other settings: batch_fa, batch_kvf16, batch_kvbf16, batch_kvq8_0

The batch run with flash attention on (`batch_fa`), and with an F16, BF16 or Q8_0 K/V cache (`batch_kvf16`,
`batch_kvbf16`, `batch_kvq8_0`). The cache type is llama.cpp's `--kv-type`: K, V and the indexer cache follow it
(`type_k` = `type_v`). The F16 runs keep flash attention off (the plan pins it), so llama.cpp's non-flash-attention
path rounds q and the softmax probabilities to F16 as well; the Q8_0 runs turn it on, because llama.cpp refuses a
quantised V cache with flash attention off (`quantized V cache requires flash_attn to be enabled`, its non-FA V cache
is written one element at a time). The generator sets `LLAMA_ATTN_ROT_DISABLE=1` in every run's environment (the
oracle itself sets it only for a non-quantised cache): llama.cpp would otherwise rotate q/k/v of a quantised cache
with a Hadamard matrix, which the engine does not do. Of the runs with a quantised cache only q4tiny-conv has 64-wide
heads, the width llama.cpp builds the rotation for, so its Q8_0 dump is the one the variable changes; the other Q8_0
dumps are byte-identical with and without it. q4tiny-split has 16-wide heads, so
llama.cpp refuses a Q8_0 cache there and it has no `batch_kvq8_0`. Logits at the probe positions; full has
`batch_fa`, `batch_kvf16` and `batch_kvq8_0`, split `batch_kvf16`, and sparse, conv and fp8 (the files whose QSA
drops pools) have the F16/Q8_0 runs with the QSA records of every position (`--intermediates compact`), for the
near-tie tolerance per setting. They show how far each setting moves llama.cpp; for the reference they are targets
only through `ref_options.kv_type`, which rounds K, V and the indexer keys through the same type. The columns are
llama.cpp against its own `batch.q4o`:

| file, setting | logits vs batch: max \|diff\| (rel.) | QSA `indexer_score` vs batch: max \|diff\| (rel.), per QSA layer | kept cells differ |
| --- | --- | --- | --- |
| full, fa | 1.44e-4 (4.38e-5) | - (no pool dropped) | - |
| full, kvf16 | 1.44e-4 (4.38e-5) | - | - |
| full, kvq8_0 | 7.94e-3 (2.41e-3) | - (no pool dropped) | - |
| split, kvf16 | 8.93e-4 (2.27e-4) | - | - |
| sparse, fa | 1.75e-4 (4.13e-5) | 0; 3.3e-4 (5.1e-5) | 0/40 |
| sparse, kvf16 | 1.75e-4 (4.13e-5) | 1.48e-3 (2.3e-4); 1.42e-3 (2.2e-4) | 0/40 |
| sparse, kvbf16 | 1.49e-3 (3.51e-4) | 1.12e-2 (1.7e-3); 1.36e-2 (2.1e-3) | 0/40 |
| sparse, kvq8_0 | 4.95e-3 (1.17e-3) | 4.36e-2 (6.6e-3); 3.49e-2 (5.4e-3) | 0/40 |
| conv, fa | 2.8e-3 (7.5e-4) | 0 | 0/40 |
| conv, kvf16 | 2.8e-3 (7.5e-4) | 1.51e-3 (2.5e-4) | 0/40 |
| conv, kvbf16 | 6.31e-3 (1.69e-3) | 1.05e-2 (1.74e-3) | 0/40 |
| conv, kvq8_0 | 9.4e-3 (2.51e-3) | 2.52e-2 (4.19e-3) | 0/40 |
| fp8, kvf16 | 7.62e-3 (2.04e-3) | 1.12e-2 (2.39e-3) | 0/40 |
| fp8, kvq8_0 | 7.36e-3 (1.97e-3) | 2.85e-2 (6.11e-3) | 0/40 |

Relative values are against the largest |logit| of the compared rows (the three probe positions) or the largest
|score| of the batch run's visible pools. The smallest gap between the last kept and the first
dropped pool score over all positions is 1.75e-3 in sparse layer 2 and 7.84e-4 in layer 5, smaller than the largest
score shift of kvbf16 and kvq8_0 in both layers and of kvf16 in layer 5, and still no selection changed; in conv
layer 3 it is 3.58e-2 (fp8 has an exact tie, section "QSA selection"). So under these settings a Maya comparison has to
accept a different selection where the gap is within twice the score shift (the near-tie rule of `q4oracle.py
check`, which fails a setting only for a change at a larger gap) and compare the logits with the tolerance of its
row. conv moves more than full and sparse under every setting; its own batch and one-token paths already differ by
5.9e-3 (BF16 weights, section "Determinism and portability").

## Intermediates

The batch run is repeated in a second context with identical settings and llama.cpp's eval callback (`cb_eval`)
on; the oracle stops if the callback changes the logits (it does not: 0 in every run). Names are the graph
names of `src/models/qwen4exp.cpp` and `src/llama-graph.cpp` (listed with line numbers in docs/maya-core/SPEC.md,
appendix B) with llama.cpp's `-<layer>` suffix; model-level tensors (`model.input_embed`, `hc_init`, `ple_embd`,
`h_nextn`, the head mixer's `hc_norm` and `hc_gate`, `result_norm`, `result_output`) have none. A name evaluated
more than once in a graph gets `#k` in evaluation order:

- `hc_norm-L#0`, `hc_gate-L#0`, `hc_mixed-L#0`, `hc_inject-L#0` belong to the mixer before the attention block,
  `#1` to the mixer before the FFN.
- `Vcur-L#0` is the wv product [T, H_kv*D] and `Vcur-L#1` its reshape [T, H_kv, D] (same values); `Kcur-L#0` is the
  wk product and `Kcur-L#1` the keys after the K norm and RoPE. V is evaluated before K. `Qcur-L` (once) is the
  queries after the Q norm and RoPE [T, H, D].

A later name on the same tensor replaces the earlier one:

- `kqv_out` becomes `attn_pregate` (attention output before the sigmoid gate, [T, H*D]); there is no `kqv_out`.
- The FFN-side `hc_combine` becomes `l_last` (the layer output, [T, hc, n_embd]); `hc_combine-L` is the residual
  after the attention block. `ffn_out` is named twice on one tensor and appears once per layer.
- The head mixer's `hc_mixed` becomes `result_norm` [T, n_embd].

`attn_output-L` is the output after wo [T, n_embd] in full-attention layers. In delta-net layers the name comes
from `src/models/delta-net-base.cpp`: the recurrent core output [T, H_v, D_v] before the gated norm
(`final_output` is after it, `linear_attn_out` after ssm_out).

Kept at every position, in batch.q4o (and in long.q4o):

| records | shape | meaning |
| --- | --- | --- |
| `ffn_moe_probs-L` | [T, n_expert] | router softmax |
| `ffn_moe_topk-L` (i32) | [T, n_used] | chosen experts, by falling probability |
| `ffn_moe_weights_norm-L` | [T, n_used] | their probabilities divided by their sum |
| `indexer_score-L` | [T, 64] | pool scores; -inf for pools the token cannot see |
| `indexer_top_k-L` (i32) | [T, min(top_k/ratio, 64)] | chosen pools, unordered; entries past the visible pools name invisible ones and select nothing |
| `indexer_sel-L` | [T, 256] | per cache cell (cell c holds position c here): 0 selected, -inf not |
| `ple_embd` | [T, heads*head_dim] | PLE table rows (full, conv, fp8; in fp8 the F8_E4M3 values times the scale) |
| `ple_gate-L` | [T, hc, 1] | PLE gate |
| `ple_conv_out-L` | [T, hc, n_embd] | PLE causal convolution after SiLU |

Kept at the probe positions, in batch_probe.q4o: `model.input_embed`, `hc_init`; per layer `hc_norm`, `hc_gate`,
`hc_mixed`, `hc_inject` (#0 and #1), `hc_combine`, `l_last`; full-attention layers `indexer_k_raw`, `indexer_q`,
`Qcur`, `Kcur#0/#1`, `Vcur#0/#1`, `attn_pregate`, `attn_output`; delta-net layers `linear_attn_qkv_mixed`, `z`,
`alpha`, `beta`, `conv_output_silu`, `q_conv_predelta`, `k_conv_predelta`, `v_conv_predelta`, `attn_output`,
`final_output`, `linear_attn_out`; FFN `ffn_moe_out`, `ffn_shexp`, `shared_expert_gate_sigmoid`, `ffn_out`; head
`h_nextn`, `hc_norm`, `hc_gate`, `result_norm`, `result_output`.

Not recorded: outputs of RMS_NORM itself (asking for one splits the RMS_NORM+MUL pair the CPU backend fuses, which
rounds differently; the MUL result carries the name, e.g. `hc_norm`), `ple_gated_value` (W_value * ple_embd times
`ple_gate`; left out for size), views of the caches, ggml's automatic names, and any name outside the two lists in
`q4_oracle.cpp` (`k_compact_rows`, `k_compact_probe`). `generate` also writes every named tensor at every position
for full, sparse, conv and fp8 (`--intermediates all`; about 15 MB for full and sparse, 12.6 MB for conv, 3.2 MB
for fp8) to `bench/qwen4moe/oracle/`, outside git.

### QSA selection

With ratio r (cells per pool), a token at position p sees c = (p+1) div r complete pools and a tail of
(p+1) mod r cells (its own unfinished pool). It keeps the min(c, n_top) complete pools with the highest
`indexer_score` plus the whole tail and nothing after p, where n_top = top_k / r: exactly min(c, n_top)*r + tail
cells. When p+1 is a multiple of r the token's own pool is complete and competes: at p = 39 in q4tiny-sparse it
loses in both QSA layers, and the token does not see its own cell (layer 2 keeps cells 4..7 and 12..15, layer 5
cells 4..7 and 20..23). In q4tiny-sparse (r 4, n_top 2) the selection is smaller than the visible range at 29 of 40
positions, from position 11 on; q4tiny-full keeps every visible cell. conv and fp8 (r 4, n_top 2, one QSA layer,
3) select 8/12, 10/18 and 8/40 cells at positions 11, 17 and 39, like sparse. In long.q4o (64 positions) sparse and
conv select fewer cells than they see at 53 of 64 positions, 8/64 at position 63.

The indexer sums the rectified head scores (ReLU of each head's q.k, times 1/sqrt(head_dim)), so a pool score is
exactly 0 whenever no head scores above 0: 9 and 13 visible pool scores in sparse layers 2 and 5, 16 in conv and 10
in fp8. One of them falls on the cut: fp8 position 11 (scores 0, 0, 0.238) keeps pool 0 over pool 1 (conv had one at
position 13 while its PLE EOS was 558). An exact tie at the cut goes to the lower pool index, which is
what ggml's top-k over llama.cpp's index layout gives with this standard library; the checks accept either pool
there.

## tokenize.json

From q4tiny-full.gguf loaded with `vocab_only`. Top level: `format` "q4oracle-tokenize-1", `specification`,
`model`, `n_vocab` 640, `bos` 556, `eos` 558, `eot` 558, `nl` 198, `pad` 556, `add_bos` false, `add_eos` false,
`eog_ids` [556, 558, 575, 576, 577], `special_tokens` (84 entries `{id, text, attr, control, eog}`), `cases`.

The 102 cases: 49 texts with add_special false, each with parse_special false and true; 3 texts with add_special
true (their ids do not change: the vocab adds neither BOS nor EOS); and the prompt. Each case holds `text`,
`add_special`, `parse_special`, `ids`, `pieces_hex` (`llama_token_to_piece` with special = true, hex), `detok`
(`llama_detokenize` with remove_special false and unparse_special true; null when not valid UTF-8) and
`detok_hex`, and `detok_no_special` / `detok_no_special_hex` (unparse_special false).

## Checks

From `python3 tools/qwen4/q4oracle.py generate --twice` (which ends with `check`) on these files:

| check | result |
| --- | --- |
| models | 27 GGUFs match the manifest sha256 values |
| determinism | everything generated twice: 73 files (72 dumps, tokenize.json) identical byte for byte |
| no NaN | none |
| no Inf outside the QSA masks | none; 303,642 -inf entries, all in `indexer_sel` / `indexer_score` |
| batch vs decode vs chunked, full | max \|diff\| batch-decode 4.11e-6, batch-chunked 0, decode-chunked 4.11e-6 (max \|logit\| 3.88) |
| batch vs decode vs chunked, sparse | 3.58e-6, 0, 3.58e-6 (max \|logit\| 4.24) |
| batch vs decode vs chunked, split | 6.3e-5, 0, 6.3e-5 (max \|logit\| 4.54; 1.4e-5 relative) |
| batch vs decode vs chunked, conv | 7.39e-3, 0, 7.39e-3 (max \|logit\| 4.03; BF16 weights, tolerance 1e-2 x max \|logit\|, section "Determinism and portability") |
| batch vs decode vs chunked, fp8 | 4.77e-7, 0, 4.77e-7 (max \|logit\| 4.41; same BF16 tolerance) |
| seq2, sequence 0 vs batch | 16 rows, max \|diff\| 0 (full, sparse, split, conv, fp8) |
| state, restored vs continued | max \|diff\| 0 over 4 steps (full, sparse, split, conv, fp8) |
| eval callback on vs off | max \|logit diff\| 0 (full, sparse, conv and fp8, compact and all; the 10 compact runs of the other settings; long of sparse and conv) |
| mtp, target with the MTP block loaded vs batch | max \|logit diff\| 0 (full, sparse, conv, fp8) |
| mtp inputs | row 0 zero; rows fed vs batch_probe `h_nextn` at the 3 probe positions: max \|diff\| 0 (full, sparse, conv, fp8) |
| QSA selection, full layers 3 and 7 | every visible cell selected: 12/12, 18/18, 40/40 at positions 11, 17, 39 |
| QSA selection, sparse layers 2 and 5, conv and fp8 layer 3 | exact counts, tail, whole pools and score order at every position; 8/12, 10/18, 8/40 at 11, 17, 39 |
| QSA selection, the other settings of sparse, conv and fp8 vs batch | same kept cells at 40/40 positions in every setting and layer; score shifts in section "Other settings" |
| long, rows 0..39 vs batch | 64 tokens in one call; sparse max \|diff\| 2.03e-6 (long.q4o and batch.q4o come from different hosts, section "Determinism and portability"; 0 from the same host), conv 0 |
| QSA selection, long, sparse layers 2 and 5, conv layer 3 | exact counts, tail, whole pools and score order at every position; 8/12, 10/18, 8/64 at 11, 17, 63 |
| cut, tail vs the run without the cut | 8 rows, max \|diff\| 0; the 48 rows before the cut vs long.q4o: 0 (sparse, conv) |
| other settings, logits vs batch | full 1.44e-4 to 7.94e-3 (fa, kvf16, kvq8_0); split 8.93e-4; sparse 1.75e-4 to 4.95e-3; conv 2.8e-3 to 9.4e-3; fp8 7.36e-3 to 7.62e-3; top-1 equal 3/3 everywhere (information) |
| dense file | loads in llama.cpp: 4 layers + 0 MTP, n_embd_out 128; 40 tokens in one ubatch, finite logits |

q4tiny-wide quantised files against q4tiny-wide (information, 3 rows): NMSE BF16 7.1e-5, F16 2.19e-7, Q8_0 3.09e-4,
Q6_K 2.31e-3, MXFP4_MOE 1.47e-3, Q5_K_M 7.08e-3, Q5_1 8.08e-3, Q5_0 1.31e-2, Q4_K_M 2.72e-2, Q4_1 2.73e-2,
Q4_0 3.13e-2, IQ4_XS 6.77e-2, IQ4_NL 8.05e-2, Q3_K_M 0.14, Q2_K 0.303. q4tiny-conv quantised files against
q4tiny-conv: Q8_0 1.93e-4, Q6_K 1.1e-3, Q4_K_M-mix 5.88e-3, Q4_K_M 1.45e-2, IQ4_XS 1.79e-2. `check` reports 93
checks.

Done once, not repeated by `generate`:

- MTP against llama.cpp's own driver: `llama-speculative-simple --spec-type draft-mtp` on the same files (`-c 256`,
  F32 caches for target and draft, `-fa off`, `--temp 0`, `--spec-draft-n-max 3`, 2 threads). For full and sparse,
  the catch-up row 39 and the 3 draft steps have the same top-3 tokens as mtp.q4o, with probabilities within
  0.0005 (the tool prints 3 decimals).
- tokenize.json against `tools/qwen4/tiny_bpe.py` (the BPE the tiny GGUFs were built from): all 102 cases give the
  same ids; the detok fields agree with `pieces_hex`.
- Q4O1: files written by Python read back by q4o.h byte for byte and the other way round; truncated files, trailing
  bytes, duplicate names and size mismatches are rejected by both.
- conv, fp8, the 5 conv quantised files and dense in llama.cpp's own tools: `llama-simple -n 4` loads and generates
  with each (fp8 stops after one token at an end-of-generation id); `llama-eval-callback` (`-c 256 -ctk f32 -ctv f32
  -fa off -t 2`) on conv and fp8 prints no NaN, and its printed values agree with the dumps. `--intermediates all`
  on conv and fp8: no NaN, every -inf in `indexer_sel` / `indexer_score`.

## Regenerating

```
tools/qwen4/oracle/build.sh LLAMA_DIR
python3 tools/qwen4/make_tiny_gguf.py --out bench/qwen4moe --variant all --quantize   # when the GGUFs are missing
python3 tools/qwen4/q4oracle.py generate --oracle build/qwen4-oracle/q4_oracle --twice
python3 tools/qwen4/q4oracle.py check
```

`build.sh` clones llama.cpp at c1ba741d into LLAMA_DIR when it is missing or empty; an existing checkout must be at
that commit (`Q4O_ALLOW_OTHER_COMMIT=1` overrides) and is never modified. It builds libllama (CPU, shared, GGML_NATIVE) in LLAMA_DIR/build-cpu unless a
build is there, then the oracle in `build/qwen4-oracle/`, both with 2 jobs. `generate` checks the GGUF hashes, runs
the oracle once per file (full, split, sparse, conv, fp8: every run, long and cut for sparse and conv only; all but
split with `--intermediates compact`;
the other settings of full, split, sparse, conv and fp8; the 16 wide files and the 5 conv quantised files with
`--runs batch --logit-rows probe`; `--tokenize`; the dense `--smoke`), writes
the full dumps to `bench/qwen4moe/oracle/` (`--full-out ''` skips them), with `--twice` runs everything again into a
temporary directory and requires identical bytes, and ends with the checks. The whole run takes a few seconds.

## Determinism and portability

The same build on the same host gives identical bytes. The dumps were made on an Intel Xeon @ 2.30GHz (4 CPUs) with
GCC 13.3.0 and glibc 2.39, ggml CPU features AVX512, AVX512_VBMI, AVX512_VNNI, AVX512_BF16, AMX_INT8, AVX_VNNI,
AVX2, F16C, FMA, LLAMAFILE, OPENMP, REPACK. GGML_NATIVE picks the SIMD paths of the build host, so another CPU or
compiler may move the last bits; regenerate only with a note here. Within llama.cpp, the same logits through
different call patterns differ by up to 6.3e-5 (split, decode vs batch; positions 0..15 are identical, the larger
differences come from the one-token matrix-vector path), so a Maya comparison tighter than that has to follow the
recorded `process_sizes`.

long.q4o and cut.q4o of sparse and conv were made later on another host: an Intel Xeon Gold 6138 @ 2.00GHz with GCC
15.2 and glibc 2.43, ggml CPU features AVX512, AVX2, F16C, FMA, LLAMAFILE, OPENMP, REPACK (the conv dumps were
regenerated there too). There long's rows 0..39 equal its own batch run bit for bit; against the committed sparse
batch.q4o of the first host they differ by 2.03e-6. The added `batch_kvf16` of split and `batch_kvq8_0` of full were
made on that host too; the added `batch_kvf16` and `batch_kvq8_0` of fp8 were made there, with the compact records.

BF16 weights (conv, fp8, and the BF16 tensors that quantised files keep): ggml rounds the input of every BF16 matrix
product to BF16 (the vec_dot type of BF16), so llama.cpp computes these files with BF16 activations. Two
consequences. Its own call patterns differ more: conv's one-token path (decode.q4o from position 16 on) moves the
logits by up to 5.9e-3 (1.4e-3 of max |logit|) against batch.q4o, where an F32 copy of the same file moves them by
1.3e-6; `check` therefore allows 1e-2 x max |logit| for conv and fp8 (`BATCH_DECODE_TOL` in q4oracle.py). And an
engine that keeps FP32 activations differs from these dumps by that rounding: Maya's FP32 reference engine
(`maya-core/q4_ref.h`), measured once on batch.q4o, gives max |logit diff| 1.4e-2 on conv (3.4e-3 of max
|logit|) and 0.113 on fp8 (2.6e-2), the same argmax at 40/40 positions and the same QSA cells at every position in
both, including fp8's exact tie; the PLE rows (`ple_embd`) of fp8 are identical. With every tensor F32 except
fp8's F8_E4M3 table the difference falls to 4.0e-6 (conv as F32: 1.6e-6; full: 5.4e-6), so the table and its scale
decode exactly and the rest is the BF16 rounding. A comparison of an FP32 path with conv or fp8 needs a tolerance
of that size, or BF16 rounding of the matrix inputs.
