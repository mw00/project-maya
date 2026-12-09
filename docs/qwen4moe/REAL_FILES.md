<!-- Project Maya - qwen4moe -->
<!-- Specification: llama.cpp PR #33626 (commit c1ba741d), MIT -->

# qwen4moe: the real files (unsloth/Qwen4-35B-A3B-GGUF)

The Qwen4 MoE release the engine has to run is Hugging Face `unsloth/Qwen4-35B-A3B-GGUF` at revision
`85a51187d937d87d799be9a10fa30732ee31432c`: 61 files, 992,164,357,096 bytes. This page gives:

- the facts, with numbers (sections 1 to 9);
- what the engine must do with each fact, with llama.cpp at `c1ba741d` as the rule (section 10);
- every gap between these files and `docs/QWEN4MOE_PLAN.md` or the engine, each with a proposed fix (section 11).

The plan itself is not changed here.

## 0. How the facts were read

Only the headers were read, with HTTP range requests: about 264 MB for 992 GB of files, and no tensor data.

- `tools/qwen4/real_headers.py` (standard library only; Linux, macOS, Windows):
  - lists the repository at a revision and reads the header of every GGUF-format file, `.gguf_file` names included;
  - checks that the tensors tile each file;
  - writes a compact summary and, with `--stubs DIR`, a sparse stub tree.
- `tests/qwen4moe/real/unsloth-Qwen4-35B-A3B-GGUF.json` (304,738 bytes) is that summary. Per file it records:
  - path, size, sha256 and split keys;
  - every key with its GGUF type (an array as length + sha256);
  - the tensors grouped by role (the block number replaced by N), with the shape and type of each block.
- `tools/test_qwen4moe_real_layout.py` checks the summary against the specification and the engine, with no network
  and no weights (the a-e list in its header).
- The stub tree has the repository's folder layout. Every GGUF-format file is its real header followed by zeros up
  to its real size: 992,164,357,096 bytes apparent, 264,687,616 bytes on disk. Two loaders were run on it:
  - llama.cpp at `c1ba741d` (`llama_model_load_from_splits`, no_alloc), for the scenarios in 10.2;
  - `maya-qwen4moe --info` at this snapshot (10.1).

Citations:

- File:line citations without a folder are in the llama.cpp tree at `c1ba741d`:
  - `loader.cpp` is `src/llama-model-loader.cpp`;
  - `qwen4exp.cpp` is `src/models/qwen4exp.cpp` (vendored under `ref/llama.cpp-qwen4/`);
  - `arg.cpp`, `common.cpp`, `common.h`, `download.cpp` and `speculative.cpp` are under `common/`.
- Engine citations are `src/qwen4moe/...`; plan citations are `docs/QWEN4MOE_PLAN.md:line`.
- GB is 10^9 bytes and GiB is 2^30.

## 1. The repository

| Path | Files | Bytes | What it is |
|---|---|---|---|
| `BF16/Qwen4-35B-A3B-BF16-0000{1,2,3}-of-00003.gguf` | 3 | 112,810,988,000 | BF16 model, 3 parts; part 3 is the PLE table |
| `Q8_0/…-Q8_0-0000{1,2}-of-00002.gguf` | 2 | 59,993,231,392 | Q8_0 model; part 2 is the PLE table |
| `UD-<quant>/…-UD-<quant>-0000{1,2}-of-00002.gguf` | 42 | see 3 | 21 "UD" mixes; part 2 is the PLE table |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | 1 | 2,006,805,984 | MTP-only file (blk.40 and its own embedding and output) |
| `engram/Qwen4-35B-A3B-engram-{BF16,Q8_0,Q5_1,IQ4_NL}.gguf_file` | 4 | 40,960,917,696 / 21,760,487,616 / 15,360,344,256 / 11,520,258,240 | PLE tables alone |
| `engram/README.md`, `engram/set_split.py` | 2 | 5,020 / 350 | third-party text and script (data; see 8) |
| `mmproj-{BF16,F16,F32}.gguf` | 3 | 902,822,144 / 899,283,200 / 1,786,304,768 | vision tower (Qwen3-VL merger) |
| `imatrix_unsloth.gguf_file` | 1 | 389,173,984 | importance matrix (not a model) |
| `README.md`, `LICENSE`, `.gitattributes` | 3 | 16,223 / 11,544 / 9,239 | |

56 files are GGUF format: 47 quant parts, the MTP file, 4 tables, 3 mmproj files and the imatrix.

- All are GGUF v3, and none has `general.alignment`, so the alignment is the default 32.
- In every one the tensors tile the data section in header order, with alignment padding only, as the reader
  requires (`ggml/src/gguf.cpp:776-797`).
- Every file ends exactly at data offset + data size, because the writer pads every tensor, the last one included
  (`ggml/src/gguf.cpp:1605`, `1662`).

The 23 quants are: BF16, Q8_0, UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_XS, UD-IQ2_S, UD-IQ2_M, UD-IQ3_XXS, UD-IQ3_S,
UD-Q2_K_XL, UD-Q3_K_XL, UD-IQ4_XS, UD-IQ4_NL, UD-Q4_K_S, UD-Q4_K_M, UD-Q4_K_XL, UD-Q5_K_S, UD-Q5_K_M, UD-Q5_K_XL,
UD-Q6_K, UD-Q6_K_XL and UD-Q8_K_XL.

## 2. Headers

| File | Count | Keys | Tensors | Header bytes | Data offset |
|---|---|---|---|---|---|
| UD first part | 21 | 70 | 911 | 11,006,548 (UD-Q8_K_XL: 11,006,556) | 11,006,560 |
| Q8_0 first part | 1 | 66 | 911 | 11,006,296 | 11,006,304 |
| BF16 part 1 (token_embd, output, output_hc_*, blocks 0-19) | 1 | 66 | 446 | 10,976,477 | 10,976,480 |
| BF16 part 2 (blocks 20-40) | 1 | 3 | 465 | 30,253 | 30,272 |
| last part of a quant (the table) | 23 | 3 | 1 | 173 | 192 |
| engram table | 4 | 3 | 1 | 173 | 192 |
| MTP file | 1 | 53 | 32 | 10,949,082 | 10,949,088 |
| mmproj | 3 | 28 | 334 | 19,759 | 19,776 |
| imatrix | 1 | 5 | 2,528 | 169,180 | 169,184 |

The split keys:

- Every quant part has `split.no` (u16), `split.count` (u16) and `split.tensors.count` (i32 912), as
  `llama-quantize` writes them (`src/llama-quant.cpp:3464-3469`).
- All metadata is in part 1 only; later parts carry only the 3 split keys, as `llama-gguf-split` writes them
  (`tools/gguf-split/gguf-split.cpp:239-245`).
- The UD parts add 4 `quantize.imatrix.*` keys to the 66 of Q8_0 and BF16 (dataset
  `unsloth_calibration_Qwen4-35B-A3B.txt`, 632 entries, 93 chunks).

## 3. Sizes per quant

"Model bytes" is llama.cpp's `llama_model_size` at `c1ba741d` (the same with and without `load_mtp`).

- "Without the table" subtracts the PLE table's tensor bytes, so it is what can be resident in RAM or VRAM; for the
  2-part quants it equals part 1's tensor bytes.
- "blk.40" is the built-in MTP block.
- llama.cpp reports for every quant: `n_layer` 40, 1 NextN layer, 248,320 tokens and 56,376,690,560 parameters.

| Quant | Parts | Part sizes (GB) | Table type | Model bytes (llama.cpp) | Without the table | blk.40 (MTP) |
|---|---|---|---|---|---|---|
| BF16 | 3 | 36.11 + 35.74 + 40.96 | BF16 | 112,799,981,056 | 71,839,063,552 | 1,718,373,376 |
| Q8_0 | 2 | 38.23 + 21.76 | Q8_0 | 59,982,224,896 | 38,221,737,472 | 915,168,256 |
| UD-IQ1_S | 2 | 9.75 + 11.52 | IQ4_NL | 21,261,327,872 | 9,741,069,824 | 486,792,192 |
| UD-IQ1_M | 2 | 10.83 + 11.52 | IQ4_NL | 22,335,069,696 | 10,814,811,648 | 486,792,192 |
| UD-IQ2_XXS | 2 | 11.88 + 11.52 | IQ4_NL | 23,385,775,616 | 11,865,517,568 | 486,792,192 |
| UD-IQ2_XS | 2 | 12.95 + 11.52 | IQ4_NL | 24,463,359,488 | 12,943,101,440 | 486,792,192 |
| UD-IQ2_S | 2 | 14.02 + 11.52 | IQ4_NL | 25,529,327,104 | 14,009,069,056 | 486,792,192 |
| UD-IQ2_M | 2 | 15.09 + 11.52 | IQ4_NL | 26,601,987,584 | 15,081,729,536 | 486,792,192 |
| UD-IQ3_XXS | 2 | 17.21 + 11.52 | IQ4_NL | 28,724,215,296 | 17,203,957,248 | 486,792,192 |
| UD-IQ3_S | 2 | 18.29 + 11.52 | IQ4_NL | 29,798,186,496 | 18,277,928,448 | 486,792,192 |
| UD-Q2_K_XL | 2 | 16.16 + 11.52 | IQ4_NL | 27,670,789,632 | 16,150,531,584 | 486,792,192 |
| UD-Q3_K_XL | 2 | 19.36 + 11.52 | IQ4_NL | 30,869,995,008 | 19,349,736,960 | 486,792,192 |
| UD-IQ4_XS | 2 | 20.52 + 11.52 | IQ4_NL | 32,025,533,952 | 20,505,275,904 | 593,886,208 |
| UD-IQ4_NL | 2 | 21.58 + 11.52 | IQ4_NL | 33,091,018,240 | 21,570,760,192 | 593,886,208 |
| UD-Q4_K_S | 2 | 22.66 + 11.52 | IQ4_NL | 34,164,760,064 | 22,644,502,016 | 593,886,208 |
| UD-Q4_K_M | 2 | 23.66 + 11.52 | IQ4_NL | 35,173,580,288 | 23,653,322,240 | 593,886,208 |
| UD-Q4_K_XL | 2 | 24.72 + 11.52 | IQ4_NL | 36,228,357,632 | 24,708,099,584 | 593,886,208 |
| UD-Q5_K_S | 2 | 25.90 + 15.36 | Q5_1 | 41,247,543,296 | 25,887,199,232 | 707,673,600 |
| UD-Q5_K_M | 2 | 27.02 + 15.36 | Q5_1 | 42,367,160,320 | 27,006,816,256 | 707,673,600 |
| UD-Q5_K_XL | 2 | 27.84 + 15.36 | Q5_1 | 43,187,974,144 | 27,827,630,080 | 707,673,600 |
| UD-Q6_K | 2 | 29.19 + 21.76 | Q8_0 | 50,936,462,848 | 29,175,975,424 | 915,168,256 |
| UD-Q6_K_XL | 2 | 30.45 + 21.76 | Q8_0 | 52,200,480,256 | 30,439,992,832 | 915,168,256 |
| UD-Q8_K_XL | 2 | 40.53 + 21.76 | Q8_0 | 62,279,650,816 | 40,519,163,392 | 1,718,373,376 |

## 4. Types per quant

Notes on the table below:

- Experts and blocks are given by block number; a single type means all blocks 0-39.
- "Attention" covers the 10 full-attention blocks of the trunk; "linear" covers the 30 linear-attention blocks.
- "blk.40" gives the type of the MTP block's 17 matrices: attention q/k/v/o, experts, shared experts, hc up and
  down_inject, `nextn.eh_proj` and `nextn.hc_head_down/up`.

| Quant | token_embd | output | gate, up exps | down exps | shared experts | attention q/k/v/o | linear: qkv_gate / ssm_out / beta_alpha | hc up | hc down_inject, output_hc | PLE layer: key/value, conv1d | table | blk.40 matrices |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | BF16 | BF16 | BF16 | BF16 | BF16 | BF16 | BF16 (all 3) | BF16 | BF16 | BF16, BF16 | BF16 | BF16 |
| Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 (all 3) | Q8_0 | Q8_0 | Q8_0, F16 | Q8_0 | Q8_0 |
| UD-IQ1_S | IQ4_NL | Q4_K | IQ1_S 0-23 IQ1_M 24-31 IQ2_XXS 32-39 | IQ2_XXS 0-31 IQ2_XS 32-39 | Q5_K | Q5_K | Q4_K / Q4_K / Q8_0 | Q4_K | Q8_0 | BF16, F16 | IQ4_NL | Q4_K |
| UD-IQ1_M | IQ4_NL | Q4_K | IQ1_M 0-7 IQ2_XXS 8-39 | IQ2_XXS 0-7 IQ2_S 8-15 IQ2_XS 16-39 | Q5_K | Q5_K | Q4_K / Q4_K / Q8_0 | Q4_K | Q8_0 | BF16, F16 | IQ4_NL | Q4_K |
| UD-IQ2_XXS | IQ4_NL | Q5_K | IQ2_XXS 0-23 IQ2_XS 24-31 IQ2_S 32-39 | IQ2_XS 0-23 IQ2_S 24-31 IQ3_XXS 32-39 | Q8_0 | Q6_K | Q4_K / Q6_K / Q8_0 | Q4_K | Q8_0 | BF16, F16 | IQ4_NL | Q4_K |
| UD-IQ2_XS | IQ4_NL | Q6_K | IQ2_XS 0-23 IQ2_S 24-39 | IQ2_S 0-23 IQ3_XXS 24-39 | Q8_0 | Q6_K | Q5_K / Q6_K / Q8_0 | Q6_K | Q8_0 | BF16, F16 | IQ4_NL | Q4_K |
| UD-IQ2_S | IQ4_NL | Q5_K | IQ2_S 0-31 IQ3_XXS 32-39 | IQ3_XXS 0-23 IQ3_S 24-39 | Q5_K | Q6_K | Q4_K / Q6_K / Q8_0 | Q6_K | Q8_0 | BF16, F16 | IQ4_NL | Q4_K |
| UD-IQ2_M | IQ4_NL | Q5_K | IQ2_S 0-7 IQ3_XXS 8-39 | IQ3_XXS 0-7 IQ3_S 8-39 | Q5_K | Q8_0 | Q4_K / Q6_K / Q8_0 | Q6_K | Q8_0 | BF16, F16 | IQ4_NL | Q4_K |
| UD-IQ3_XXS | IQ4_NL | Q6_K | IQ3_XXS 0-23 IQ4_XS 24-31 IQ3_S 32-39 | IQ3_S 0-23 Q4_K 24-31 IQ4_XS 32-39 | Q8_0 | Q8_0 | Q6_K / Q8_0 / Q8_0 | Q8_0 | Q8_0 | BF16, F16 | IQ4_NL | Q4_K |
| UD-IQ3_S | Q5_K | Q6_K | IQ3_XXS 0-7 IQ3_S 8-15,32-39 IQ4_XS 16-31 | IQ3_S 0-7 IQ4_XS 8-15,32-39 Q4_K 16-31 | Q6_K | Q6_K | Q5_K / Q5_K / Q8_0 | Q6_K | Q8_0 | BF16, F16 | IQ4_NL | Q4_K |
| UD-Q2_K_XL | IQ4_NL | Q6_K | IQ3_XXS | IQ3_S 0-15,24-31 IQ4_XS 16-23,32-39 | Q5_K | Q8_0 | Q5_K / Q8_0 / Q8_0 | Q8_0 | Q8_0 | BF16, F16 | IQ4_NL | Q4_K |
| UD-Q3_K_XL | IQ4_NL | Q6_K | IQ3_S 0-23 IQ4_XS 24-39 | Q4_K | Q8_0 | Q8_0 | Q8_0 (all 3) | Q8_0 | Q8_0 | BF16, F16 | IQ4_NL | Q4_K |
| UD-IQ4_XS | Q5_K | Q6_K | IQ4_XS | Q4_K | Q8_0 | Q8_0 | Q5_K / Q8_0 / Q8_0 | Q6_K | Q8_0 | BF16, F16 | IQ4_NL | Q5_K |
| UD-IQ4_NL | IQ4_NL | Q6_K | IQ4_XS 0-23 Q4_K 24-39 | Q4_K 0-23 Q5_K 24-39 | Q8_0 | Q8_0 | Q8_0 (all 3) | Q8_0 | Q8_0 | BF16, F16 | IQ4_NL | Q5_K |
| UD-Q4_K_S | IQ4_NL | Q6_K | IQ4_XS 0-7 Q4_K 8-39 | Q5_K | Q8_0 | Q8_0 | Q8_0 (all 3) | Q8_0 | Q8_0 | BF16, F16 | IQ4_NL | Q5_K |
| UD-Q4_K_M | Q5_K | Q8_0 | IQ4_XS 0-7 Q4_K 8-31 Q5_K 32-39 | Q5_K 0-31 Q6_K 32-39 | Q8_0 | Q8_0 | Q8_0 (all 3) | Q8_0 | Q8_0 | BF16, F16 | IQ4_NL | Q5_K |
| UD-Q4_K_XL | IQ4_NL | Q6_K | Q4_K 0-23 Q5_K 24-39 | Q5_K 0-15 Q6_K 16-39 | Q8_0 | Q8_0 | Q8_0 (all 3) | Q8_0 | Q8_0 | BF16, F16 | IQ4_NL | Q5_K |
| UD-Q5_K_S | Q8_0 | Q8_0 | IQ4_XS 0-7 Q4_K 8-15 Q5_K 16-39 | Q5_K 0-7 Q6_K 8-39 | Q8_0 | Q8_0 | Q8_0 (all 3) | Q8_0 | Q8_0 | BF16, F16 | Q5_1 | Q6_K |
| UD-Q5_K_M | Q5_K | Q8_0 | Q5_K | Q6_K | Q8_0 | Q8_0 | Q6_K / Q8_0 / Q8_0 | Q8_0 | Q8_0 | BF16, F16 | Q5_1 | Q6_K |
| UD-Q5_K_XL | Q6_K | Q8_0 | Q5_K 0-31 Q6_K 32-39 | Q6_K | Q8_0 | Q8_0 | Q8_0 (all 3) | Q8_0 | Q8_0 | BF16, F16 | Q5_1 | Q6_K |
| UD-Q6_K | Q6_K | Q8_0 | Q5_K 0-15 Q6_K 16-39 | Q6_K | Q8_0 | Q8_0 | Q8_0 (all 3) | Q8_0 | Q8_0 | BF16, F16 | Q8_0 | Q8_0 |
| UD-Q6_K_XL | Q8_0 | Q8_0 | Q6_K | Q6_K | Q8_0 | Q8_0 | Q8_0 (all 3) | Q8_0 | Q8_0 | BF16, F16 | Q8_0 | Q8_0 |
| UD-Q8_K_XL | Q8_0 | Q8_0 | Q8_0 | Q8_0 | BF16 | BF16 | BF16 / BF16 / Q8_0 | BF16 | Q8_0 | BF16, F16 | Q8_0 | BF16 |

The same in every quant:

- F32: the routers (`ffn_gate_inp`, `ffn_gate_inp_shexp`), every norm, `ssm_a`, `ssm_dt.bias` and `ssm_conv1d`.
- BF16: the indexer projections (`indexer.q_proj`, `indexer.k_proj`).
- blk.40 holds 30 tensors: the 17 matrices of the last column, 11 F32 tensors and the 2 BF16 indexer projections
  (19 BF16 tensors in BF16 and UD-Q8_K_XL).

The model files use 17 types: F32, F16, BF16, Q8_0, Q5_1, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS, IQ3_S, IQ4_XS and IQ4_NL.

- There is no Q2_K or Q3_K, whatever the names UD-Q2_K_XL and UD-Q3_K_XL suggest.
- IQ1_S and IQ1_M occur only in the experts of UD-IQ1_S and UD-IQ1_M.
- Q5_1 occurs only in the Q5 tables.
- IQ4_NL is the table of the 15 quants from UD-IQ1_S to UD-Q4_K_XL. It is also the token embedding of 12 of them;
  UD-IQ3_S, UD-IQ4_XS and UD-Q4_K_M use Q5_K for the embedding.

The engine has a decoder for every one of the 17 (`src/qwen4moe/q4_quant.cpp:883-918`). Test (a) parses that switch,
so a decoder removed there fails the test.

## 5. Tensors, shapes and storage forms

Every quant holds 912 tensors:

- 6 global: `token_embd`, `output`, `output_hc_norm/down/up` and `per_layer_token_embd`;
- 30 linear-attention blocks of 21, plus 6 PLE tensors in blk.1;
- 10 full-attention blocks of 24 (blocks 3, 7, …, 39);
- the MTP block blk.40 with 30.

`split.tensors.count` is 912 in every quant part. It is 882 (912 − 30, the count without the MTP block) in the 4
engram files.

The stored shapes (ggml order, ne0 first) of the main tensors, which `qwen4exp.cpp:175-335` creates:

| Shape | Tensors |
|---|---|
| [2048, 248320] | `token_embd`, `output` |
| [2048, 8192] | `attn_q` (16 heads × 256 × 2, with the gate) |
| [2048, 512] | `attn_k`, `attn_v` |
| [4096, 2048] | `attn_output`, `ssm_out`, `nextn.eh_proj` |
| [2048, 12288] | `attn_qkv_gate` |
| [4, 8192] | `ssm_conv1d`, `ple_conv1d` |
| [2048, 64] | `ssm_beta_alpha` |
| [32] | `ssm_a`, `ssm_dt.bias` |
| [128] | `ssm_norm` |
| [2048, 512, 256] | `ffn_gate_exps`, `ffn_up_exps` |
| [512, 2048, 256] | `ffn_down_exps` |
| [2048, 256] | `ffn_gate_inp` |
| [2048] | `ffn_gate_inp_shexp`, `nextn.enorm` |
| [2048, 512] / [512, 2048] | shared expert gate, up / down |
| [256, 8192] | `hc_*_up`, `output_hc_up`, `nextn.hc_head_up` |
| [8192, 260] | `hc_*_down_inject` |
| [8192, 256] | `output_hc_down`, `nextn.hc_head_down` |
| [8192] | `hc_*_norm`, `output_hc_norm`, `nextn.hnorm`, `nextn.hc_head_norm`, `ple_norm_*` (stored flat, see below) |
| [256] / [128] | `attn_q_norm`, `attn_k_norm` / `indexer.q_norm`, `indexer.k_norm` |
| [2048, 512] / [2048, 128] | indexer q / k projections |
| [2048, 8192] / [2048, 2048] | `ple_key` / `ple_value` |
| [128, 160003584] | the table |

Storage forms, all accepted by the engine (`src/qwen4moe/q4_model.cpp`):

- `hc_attn_down_inject` and `hc_ffn_down_inject` are merged in all 41 blocks (`qwen4exp.cpp:240-265`; the engine at
  `q4_model.cpp:446-463`).
- `attn_qkv_gate` and `ssm_beta_alpha` are merged on the 30 linear blocks (`q4_model.cpp:484-490`).
- The 11 full-attention blocks (3, 7, …, 39 and 40) store separate `attn_q`/`attn_k`/`attn_v` (`q4_model.cpp:465-475`).
- Every block stores separate `ffn_gate_exps`/`ffn_up_exps`; no real file uses the merged `ffn_gate_up_exps`
  (`q4_model.cpp:508-512`). Test (c) notes that the tiny fixture q4tiny-full stores the merged form, and q4tiny-wide
  the real one.
- The roles that `qwen4exp.cpp` creates with `TENSOR_ALLOW_RESHAPE` are stored flat:
  - `hc_*_norm`, `output_hc_norm`, `nextn.hnorm`, `nextn.hc_head_norm` and the three `ple_norm_*` as [8192]
    (created as [2048, 4]);
  - `ple_conv1d` as [4, 8192] (created as [4, 1, 8192], `qwen4exp.cpp:292-299`).

  llama.cpp compares only element counts for these (`loader.cpp:984-993`), as does the engine
  (`q4_model.cpp:343-363`, `flat_ok`).
- One odd shape: UD-Q8_K_XL stores `blk.40.ffn_gate_inp_shexp.weight` as [2048, 1]; every other block and file stores
  [2048]. Both llama.cpp (`loader.cpp:995-1000`, further dims must be 1) and the engine (`q4_model.cpp:357-362`)
  accept it.

## 6. Geometry and metadata

The `qwen4exp.*` keys (`general.architecture` "qwen4exp") are the same in all 23 quants. `maya-qwen4moe --info`
prints the same values:

- **Model shape:** `block_count` 41, with `nextn_predict_layers` 1, so 40 trunk layers. Embedding 2048; context
  1,048,576.
- **Attention:** 16 heads and 2 KV heads of 256. RoPE: 64 dimensions, base 1e7, sections [11, 11, 10, 0].
- **Experts:** 256, of which 8 are used; expert and shared FF 512.
- **Linear attention:** `ssm` conv 4, state 128, groups 16, inner 4096, dt rank 32.
- **Hyper-connections:** 4, low rank 256.
- **Indexer:** 4 heads × 128, top_k 2048. Compress ratio 4 on the full-attention blocks and blk.40, 0 elsewhere.
- **Recurrent layers:** `attention.recurrent_layers` is true except on 3, 7, …, 39 and 40.
- **PLE:**
  - `ple.layers` [1]; n-gram size 3 with 8 heads per n-gram (16 heads); conv 4; head dim 128.
  - `ple.eos_token_id` 248044; `ple.image_token_id` 248056.
  - Multipliers [23703573157769, 20109073645365, 8052911324071].
  - 16 head offsets from 0 to 150,002,747, with head sizes 10,000,019 to 10,000,339.
- **Tokenizer:** `gpt2` with pre `qwen4`. 248,320 tokens (sha256 `b7f4906b…`) and 247,587 merges (sha256 `a03ec8e1…`).
  - eos 248046 `<|im_end|>`; padding 248044 `<|endoftext|>`, which is also the PLE eos.
  - `add_bos_token` false.
  - `maya-qwen4moe --info` reports end ids 248044 and 248046.
- **Chat template:** 11,373 characters, sha256 `50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78`,
  identical to `tools/qwen4/chat_template.jinja` and `ref/llama.cpp-qwen4/models/templates/Qwen4-35B-A3B.jinja`
  (test b).
- **Other metadata:**
  - `general.sampling.top_k` 20, `top_p` 0.95, `temp` 1.0;
  - `general.size_label` "256x23B"; `general.license` "apache-2.0";
  - `general.file_type` varies with the quant: 15 in UD-Q4_K_XL, 7 in Q8_0.

Detection signals (test e):

- `tokenizer.ggml.pre` is "qwen4" in every model file (the converter sets it, `conversion/qwen4exp.py:73-81`).
- The trunk has 40 layers, against 48 for Qwen3.8 (pre "qwen35").

## 7. The PLE table

- **Shape and rows.** One tensor `per_layer_token_embd.weight`, [128, 160,003,584]. The 16 head ranges end at row
  160,003,086 (offset + size, maximum over the heads). The table has 498 spare rows, and its row count is a multiple
  of 512. The specification requires rows ≥ the head-range end and then uses the file's row count
  (`qwen4exp.cpp:199-215`).
- **Scale.** No real file has `per_layer_token_embd.scale`; it is optional and F32 (`qwen4exp.cpp:219-223`).
- **Bytes per type.**

  | Type | Tensor bytes | Bytes per row | Bytes per token |
  |---|---|---|---|
  | IQ4_NL | 11,520,258,048 | 72 | 1,152 |
  | Q5_1 | 15,360,344,064 | 96 | 1,536 |
  | Q8_0 | 21,760,487,424 | 136 | 2,176 |
  | BF16 | 40,960,917,504 | 256 | 4,096 |

  Each token gathers 16 rows, one per head.
- **Lazy reading.** The table is created with `TENSOR_READ_LAZY` (`qwen4exp.cpp:216-217`). llama.cpp's default
  `--lazy-mode auto` reads tensors over 4 GiB row by row from the mapping instead of loading them
  (`loader.cpp:1185-1211`, `arg.cpp:2696-2708`). Every table type is over 4 GiB, so llama.cpp never holds a table
  in memory.
- **Identical parts.** The table parts are byte-identical across quants with the same table type (equal sha256 in
  the summary):
  - one file for the 15 IQ4_NL quants (sha256 `419b9385…`);
  - one for the 3 Q5_1 quants (`93667399…`);
  - one for Q8_0, UD-Q6_K, UD-Q6_K_XL and UD-Q8_K_XL (`537fac73…`).
- **The engram copies.** Each engram file holds the same bytes as the matching parts except 3 header bytes, at
  offsets 44, 69 and 102 (the values of `split.no`, `split.count` and `split.tensors.count`). This was checked for
  engram-IQ4_NL against UD-Q4_K_XL part 2, Q5_1 against UD-Q5_K_M, Q8_0 against UD-Q8_K_XL and BF16 against BF16
  part 3:
  - equal tensor info;
  - 8 of 8 sampled 64 KiB data ranges equal, the first and last included.

## 8. The engram folder and its README

The 4 tables are in `engram/`. Each has 3 keys: `split.no` u16 0, `split.count` u16 1 and `split.tensors.count`
i32 882. Their names end in `.gguf_file`. `engram/README.md` and `engram/set_split.py` are third-party text, treated
as data. The script was not run.

The README's claims, checked against llama.cpp's code and the files:

| Claim | Result |
|---|---|
| sizes 40.96 / 21.76 / 15.36 / 11.52 GB, "same table as" the quants listed | true (section 7) |
| same bytes "except for three split-numbering header integers" | true (3 bytes differ) |
| `--ple` uses the given table and the quant's own table file may be missing; with `-v` the log says "GGUF split ... not found, assuming it only holds the per-layer embedding table"; if present, it is skipped | true (10.2, cases A and B) |
| without `--ple` the quant fails when its table file is gone | true (case E) |
| `.gguf_file` keeps model scanners from picking the tables up | true for llama.cpp's `-hf` search, which takes only `.gguf` names (`download.cpp:659-661`), and for `scan()` in `tools/qwen4moe_detect.py` |
| "llama.cpp checks that each file's `split.no` / `split.count` match its place" | half: only `split.no` is checked, as u16 equal to the part's index (`loader.cpp:685-697`); a later part's `split.count` is never read. Stamping both is harmless. |
| "Every quant in this repo is two files" | not for BF16, which has 3 parts with the table in part 3; the README's table lists neither BF16 nor Q8_0 |
| a stamped table in part 2's place works without `--ple` | true (case G). `set_split.py` leaves `split.tensors.count` at 882, which is harmless: only part 1's count is read (`loader.cpp:744`, `749-757`). |
| relative RMSE 0, 0.0053, 0.0377, 0.0758 | not checked (would need the weights) |

## 9. The MTP file, the mmproj files and the imatrix

**MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf** (2,006,805,984 bytes) is an MTP-only file.

- It holds 32 tensors and no `blk.0.hc_attn_norm`, the trunk probe of `qwen4exp.cpp:182` and
  `src/llama-model.cpp:4248-4267`:
  - the 30 tensors of blk.40: 17 Q8_0 matrices, 11 F32 and 2 BF16;
  - its own Q8_0 `token_embd` and `output` (1,080,688,640 bytes).
- Its blk.40 is 915,168,256 bytes. That is larger than the built-in block of every UD quant up to UD-Q5_K_XL, whose
  matrices are Q4_K, Q5_K or Q6_K (section 4).
- Its 53 keys are the trunk's minus the 10 PLE keys (the converter writes none for an MTP-only file,
  `conversion/qwen4exp.py:137-140`) and minus the split keys.
- `block_count` is 41 and `nextn_predict_layers` 1. The tokenizer arrays have the same sha256 as the trunk's. Only
  `general.size_label` differs ("256x1.1B"; `general.file_type` 7, as in Q8_0).
- llama.cpp loads it as a model: 1,875,743,488 parameters, 1,995,856,896 bytes.

**mmproj-BF16/F16/F32.gguf** are three encodings of one vision tower.

- Keys:
  - architecture `clip`, `general.type` "mmproj", projector `qwen3vl_merger`;
  - `projection_dim` 2048, equal to the text model's `n_embd`;
  - image 768, patch 16, width 1152, FF 4304, 27 blocks, 16 heads, spatial merge 2;
  - mean and std 0.5; eps 1e-6; `use_gelu`;
  - `is_deepstack_layers` all false (27).
- Tensors: 334 = 27 blocks × 12 + 10.
  - `mm.0` [4608, 4608] and `mm.2` [4608, 2048], with F32 biases;
  - `v.patch_embd.weight` and `v.patch_embd.weight.1` [16, 16, 3, 1152];
  - `v.position_embd.weight` [1152, 2304], F32.
- The 28 keys are equal except `general.file_type` (32, 1, 0).
- Types:

  | File | Bytes | Matrices | patch_embd (both) | Everything else |
  |---|---|---|---|---|
  | BF16 | 902,822,144 | BF16 | F32 | F32 |
  | F16 | 899,283,200 | F16 | F16 | F32 |
  | F32 | 1,786,304,768 | F32 | F32 | F32 |

**imatrix_unsloth.gguf_file** (389,173,984 bytes) has `general.type` "imatrix" and no `general.architecture`.

- 5 keys: dataset `unsloth_calibration_Qwen4-35B-A3B.txt`, 93 chunks of 4096, and a 12-entry `stats_schema`.
- 2,528 F32 tensors in 92 roles.
- It is calibration data for quantizing, not something inference reads.

## 10. What the engine must do

### 10.1 Split discovery: 2 parts and the 3-part BF16 set

The rules, as llama.cpp at `c1ba741d` applies them, and the engine at this snapshot:

| Rule | llama.cpp | Engine |
|---|---|---|
| open the model through part 1 (`split.no` 0); a later part given as the model is an error | `loader.cpp:604-611` | `src/qwen4moe/q4_gguf.cpp:396-404` ("is part N of a split model: open part 1") |
| the other parts are `<prefix>-%05d-of-%05d.gguf` beside part 1, from part 1's `split.count` | `src/llama.cpp:545`, `loader.cpp:613-631` | `q4_gguf.cpp:406-413` |
| each later part's `split.no` equals its index | must be u16 (`loader.cpp:685-697`) | any integer type (`q4_gguf.cpp:523-532`); see gap 7 |
| a later part's `split.count` and `split.tensors.count` | never read | never read |
| part 1's `split.tensors.count` equals the tensors found | `loader.cpp:749-757` | `q4_gguf.cpp:414-422` |
| all metadata comes from part 1; later parts carry only the split keys | `gguf-split.cpp:239-245` | `q4_gguf.cpp:523` |
| the data section tiles exactly | `ggml/src/gguf.cpp:791-792` | alignment and bounds only (`q4_gguf.cpp:570-583`); see gap 8 |

The BF16 set has 3 parts:

- part 1: the global tensors except the table, and blocks 0-19;
- part 2: blocks 20-40, the MTP block included (only the 3 split keys);
- part 3: the table.

All 3 must be found unless another table is given (10.2), and then only part 3 may be missing.

At this snapshot, `maya-qwen4moe --info` loads all 23 real quants from the stub tree: 2 or 3 parts, 912 tensors,
"mtp usable", the hparams of section 6. Each run takes at most 0.17 s, because only headers are read. For every
quant, the set of types it reports is exactly the set in the summary.

### 10.2 Another table: the last part becomes optional (llama.cpp `--ple`)

How llama.cpp does it:

1. **The option.** `--ple FNAME,...` (an alias of `--shard`, `arg.cpp:3051-3060`) appends files to `model.shards`.
   `get_paths()` puts them after `-m` (`common.h:317-327`), and `common_model_load` hands the list to
   `llama_model_load_from_splits` (`common.cpp:1732-1743`).
2. **Backbone and extras.** The backbone is the numbered parts named from part 1. A given path whose file name equals
   a backbone part's replaces that part, so parts can live in other folders. Every other given path is an extra
   (`loader.cpp:613-631`).
3. **The PLE-only test.** A file is "PLE-only" when it holds exactly one tensor named `per_layer_token_embd.weight`
   (`loader.cpp:645-649`); its keys do not matter. One PLE-only extra sets `skip_shard_order_validation`
   (`loader.cpp:650-658`).
4. **A missing part.** With that flag, a backbone part that cannot be opened is skipped with "GGUF split %s not
   found, assuming it only holds the per-layer embedding table" (`loader.cpp:664-671`).
5. **The own table.** A backbone part that is itself PLE-only is skipped with "skipping GGUF split %s, per-layer
   embedding table given separately" (`loader.cpp:698-702`), so the given table wins even when the quant's own
   table file is present.
6. **Extras' keys.** An extra's split keys are ignored ("appended extra GGUF shard %s (declared split numbering
   ignored)", `loader.cpp:705-711`).
7. **Duplicates.** A PLE-only extra may replace a tensor of the model; any other repeated name is "tensor '%s' is
   duplicated", and so are two tables (`loader.cpp:726-733`).
8. **The count check.** When parts were skipped, exactly one may be skipped, and the backbone's tensors + 1 must
   equal part 1's `split.tensors.count`. Otherwise the error is "incomplete model: %zu split(s) skipped, %d of %d
   tensors found in the split files" (`loader.cpp:741-747`). With extras, a remaining count mismatch is only logged
   (`loader.cpp:749-757`).

The scenarios below were run on the stub tree with llama.cpp at `c1ba741d` and with `maya-qwen4moe --info` at this
snapshot. In the files column, the first file is the model given as `-m` and later ones are `--ple` files.

| Case | Files | llama.cpp | Engine |
|---|---|---|---|
| A | UD-Q4_K_XL part 1 (part 2 present) + `engram/…-Q8_0.gguf_file` | loads; part 2 "skipping GGUF split …, per-layer embedding table given separately", the table "appended extra GGUF shard … (declared split numbering ignored)"; 46,468,587,008 bytes | no option for an extra file |
| B | as A, part 2 absent | loads; "GGUF split …-00002-of-00002.gguf not found, assuming it only holds the per-layer embedding table"; 46,468,587,008 | no option |
| E | UD-Q4_K_XL part 1 alone, part 2 absent | fails: "failed to load GGUF split" | fails: "cannot open …-00002-of-00002.gguf" |
| C | BF16 parts 1 and 2, part 3 absent, + `engram/…-BF16.gguf_file` | loads; 112,799,981,056 | no option |
| D | BF16 parts 1 and 3, part 2 absent, + the BF16 table | fails: "incomplete model: 2 split(s) skipped, 446 of 912 tensors found in the split files" | no option |
| H | UD-Q4_K_XL + `engram/…-BF16.gguf_file` | loads; 65,669,017,088 | no option |
| K | UD-Q4_K_XL + the Q8_0 and the BF16 tables | fails: "tensor 'per_layer_token_embd.weight' is duplicated" | no option |
| J | UD-Q4_K_XL part 1 + its own part 2 again, by path | loads; 36,228,357,632 | no option |
| G | UD-Q6_K_XL part 1 + the BF16 table stamped as part 2 (`split.no` 1, `split.count` 2; `split.tensors.count` left at 882) | loads; 71,400,910,336 | loads (912 tensors) |
| G2 | as G, not stamped (`split.no` 0) | fails: "invalid split file idx: 0 (…), expected 1" | fails: "… says it is part 1, expected part 2" |
| I | UD-Q4_K_XL + the MTP file as an extra | fails: "tensor 'output.weight' is duplicated" | no option |
| L | an engram table as the model | fails: "unknown model architecture: ''" | refused (exit 2): "not a model GGUF (no general.architecture)" |

What the engine must do:

- Take extra files by content, whatever their names, and apply rules 2 to 8 as they stand. The acceptance tests are
  cases A to L, with these outcomes.
- At this snapshot the engine has no extra-file option (gap 1).

### 10.3 The `.gguf_file` names

The 4 engram tables and the imatrix end in `.gguf_file`, so that scanners looking for `*.gguf` skip them:

- llama.cpp's `-hf` sidecar search (`download.cpp:659-661`);
- `scan()` in `tools/qwen4moe_detect.py`. That module is in progress elsewhere; test (e) checks its decisions on
  these headers when it is in the tree.

The engine must:

- accept such a file when it is given explicitly as the table: llama.cpp decides by content (rule 3 above), never by
  name;
- refuse it as a model with a clear line (case L; the engine already does);
- never treat the imatrix as a model (it has no `general.architecture`; the engine refuses it with exit 2).

Maya's setup must offer the engram tables as table choices by path, not discover them.

### 10.4 MTP: the built-in blk.40 or the MTP file

Every quant has the MTP block built in (blk.40, 30 tensors). The separate MTP file is optional.

How llama.cpp selects between them:

- **Turning drafting on.** `--spec-type draft-mtp` turns MTP drafting on:
  - the draft context gets `LLAMA_CONTEXT_TYPE_MTP` (`speculative.cpp:3246-3248`);
  - the target model loads its NextN tensors because `load_mtp` follows the spec type (`common.cpp:1727`).
    Without it they are skipped ("model has unused tensor … -- ignoring";
    `src/llama-model.cpp:4262-4264`).
- **The separate file.** With `-md FILE` (`--spec-draft-model`, `arg.cpp:4349-4355`; `has_dft()`,
  `common.h:410-412`), the draft is that file, loaded as a model of its own (`speculative.cpp:3259-3277`). This is
  how `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` is used, with its own `token_embd` and `output`. The target still loads its
  own blk.40, since `load_mtp` follows the spec type.
- **The built-in block.** Without `-md`, the draft context is created "against the target model"
  (`speculative.cpp:3278-3290`); that uses the built-in blk.40.
- **With `-hf`.** A discovered `mtp-` sidecar becomes the draft only when no draft was given (`arg.cpp:661-669`).
  The search only looks in the model's folder and its parents (`download.cpp:664-671`), so `-hf` never finds
  `MTP/…` for these quants: llama.cpp with `-hf` drafts from the built-in block. `--mtp` (`arg.cpp:3101-3107`) is
  a download-only flag.
- **Not as an extra.** Given as an extra shard, the MTP file fails (case I).

What the engine must do:

- Draft from the built-in blk.40 by default; `--info` reports "mtp usable" for all 23 quants.
- Take an MTP-only file as a separate draft weight set, given by path. It has its own `token_embd`, `output` and
  blk.40 and is never merged into the model's tensors. It must be checked against the trunk: tokenizer arrays (equal
  here) and every `qwen4exp.*` key except the PLE keys (equal here).
- When that file is in use, the model's own blk.40 need not be mapped for drafting; that saves 0.49 to 1.72 GB of
  resident weights.
- At this snapshot the engine refuses the MTP-only file (`q4_model.cpp:377-381`) and has no draft-file option
  (gap 2).
- Whether the Q8_0 file drafts better than a UD quant's own Q4_K to Q6_K block is a measurement for step 8.

### 10.5 The mmproj variants

The three root files differ only in encoding (section 9).

The checks:

- llama.cpp checks the width: text `n_embd` must equal the mmproj width (`tools/mtmd/mtmd.cpp:1020-1028`).
- For `qwen3vl_merger`, the width is `mm.2.bias` × (1 + deepstack layers) (`tools/mtmd/mtmd-model.cpp:5234-5236`,
  with `mm_1_b` = `mm.2.bias` at `2066-2067`).
- Here the width is 2048 × (1 + 0) = 2048, which equals `n_embd`. A layer counts as deepstack only when it has
  `v.deepstack.N.*` tensors (`mtmd-model.cpp:1718-1727`); these files have none.

What the engine must do:

- Accept all three variants:
  - the BF16 file with F32 patch kernels;
  - the F16 file with F16 patch kernels;
  - F32.
- Apply the width check as plan 2.2c says.
- Use both patch kernels, `v.patch_embd.weight` and `v.patch_embd.weight.1` (`TN_PATCH_EMBD_1`,
  `tools/mtmd/mtmd-impl.h:130`).

Finding the files:

- llama.cpp's `-hf` finds the root mmproj files: a sidecar in a parent folder qualifies (`download.cpp:664-671`).
  The choice among the three goes by an exact tag match, then by the number in the name (`download.cpp:601-610`,
  `673-691`).
- The files live at the repository root, outside the quant folders, so Maya's setup must fetch or offer one from
  there.

At this snapshot `src/qwen4moe` has no mmproj loader; the picture work is in progress (gap 11).

### 10.6 The table at run time

The table is 11.52 to 40.96 GB. Each token reads 16 rows of 72 to 256 bytes (section 7).

- The engine must map it and never copy or prefetch it.
- On the GPU path it is read on the host (`docs/qwen4moe/GPU_DESIGN.md:328-329`).
- The engine maps whole files read-only on both systems, so nothing of the table is resident until a row is read:
  - POSIX: `mmap(PROT_READ, MAP_SHARED)` (`q4_gguf.cpp:326`);
  - Windows: `CreateFileMappingW(PAGE_READONLY)` and `MapViewOfFile(FILE_MAP_READ)` (`q4_gguf.cpp:300-305`).
- `model::load` reads only the optional `.scale` of the table (`q4_model.cpp:427`). `--info` on the stub tree
  confirms that loading reads nothing but headers.

### 10.7 Types

The CPU decodes all 17 types (`q4_quant.cpp:883-918`), and Q5_1 is tested (`tests/qwen4moe/test_quant.cpp:439`,
`605`).

On the GPU, `docs/qwen4moe/GPU_DESIGN.md` D4 (line 25) and 3.4 (lines 333-342) list no IQ1_S or IQ1_M, and refuse
any type they do not list. Plan 4.1 allows that refusal (`docs/QWEN4MOE_PLAN.md:343-347`). Two quants are affected
(gap 4).

The table needs only a host row gather for its 4 types: IQ4_NL, Q5_1, Q8_0 and BF16.

### 10.8 Metadata the server uses

- **Chat template.** The embedded template equals the vendored one, so plan 8.0's comparison
  (`docs/QWEN4MOE_PLAN.md:459-461`) finds no difference.
- **End ids.** 248046 (eos) and 248044, as `maya-qwen4moe --info` reports them.
- **PLE eos.** The PLE hashing uses `ple.eos_token_id` 248044 (`<|endoftext|>`), not the tokenizer's eos 248046. The
  converter takes the last id of the checkpoint's eos list (`conversion/qwen4exp.py:165-172`). The engine reads the
  key (`q4_model.cpp:288-289`).
- **Sampling.** `general.sampling.*` gives top_k 20, top_p 0.95 and temp 1.0. llama.cpp makes them the defaults
  unless the user sets them (`common.cpp:1079-1135`; top_k 1126, top_p 1127, temp 1131). The repository README
  adds a non-thinking set: temp 0.7, top_p 0.8, top_k 20, presence penalty 1.5.

## 11. Gaps and proposed fixes

1. **No extra table file in the engine** (`--ple`). The engram README tells users to download a quant without its
   table part and pass an engram table. At this snapshot such a set fails (case E). Cases A, B, C and H, which
   llama.cpp loads, cannot be expressed at all.
   *Fix:* take extra files by content and apply 10.2's rules 2 to 8. Cases A to L are the acceptance tests: on a
   stub tree made by `tools/qwen4/real_headers.py --stubs`, with the outcomes in 10.2. This is plan 2.1b, in
   progress.
2. **The MTP file is refused and there is no draft-file option** (`q4_model.cpp:377-381`).
   *Fix:* a separate draft weight set given by path, as `-md` with draft-mtp (10.4):
   - checked against the trunk's vocab hashes and `qwen4exp.*` keys (all but PLE);
   - never an extra shard;
   - default: the built-in blk.40;
   - when the file is used, the model's own blk.40 is left unmapped for drafting.
3. **Plan 2.1b's discovery names do not match this release** (`docs/QWEN4MOE_PLAN.md:241-249`). The plan says
   "`mtp-*.gguf` beside it" and "`ple-*.gguf` beside a `no-ple-*.gguf`". In this release:
   - the MTP file is in a sibling folder `MTP/`;
   - the tables are the numbered last part or `engram/*.gguf_file`;
   - nothing is named `ple-*` or `no-ple-*`;
   - llama.cpp's `-hf` does not find `MTP/` either (`download.cpp:664-671`).

   *Fix:*
   - The engine takes the MTP file and the table by explicit path and identifies them by content; name-based
     discovery stays a convenience for converter outputs.
   - Maya's setup and download, which know this layout from the committed summary, pass the paths.
   - Never pick an engram table automatically.
   - Amend 2.1b's wording.
4. **IQ1_S and IQ1_M have no GPU tier.** They are missing from `GPU_DESIGN.md` D4 (line 25) and 3.4 (lines 333-342),
   and plan 4.1 lets them be refused. They are the experts of UD-IQ1_S (IQ1_S in 0-23, IQ1_M in 24-31) and of
   UD-IQ1_M (IQ1_M in 0-7). These are the two smallest quants (9.74 and 10.81 GB without the table), the natural
   choice for a 12 GB card. Both would be refused on every GPU.
   *Fix:* add IQ1_S and IQ1_M to tier 4. The CPU decoders exist (`q4_quant.cpp:911-912`) and are tested
   (`test_quant.cpp:606`).
5. **IQ4_NL is tier 7** (`GPU_DESIGN.md:341`), but it is the token embedding of 12 quants and the table of 15.
   *Fix:* say in 3.4 that an IQ4_NL token embedding is gathered on the host until tier 7 exists. 3.3 already allows
   the embedding on the host, and the table is always there. Alternatively, move IQ4_NL `get_rows` to an earlier
   tier.
6. **Plan 2.4's type list omits Q5_1** (`docs/QWEN4MOE_PLAN.md:293-294`). Q5_1 is the table of UD-Q5_K_S/M/XL and
   of `engram/…-Q5_1.gguf_file`, and the engine already decodes and tests it.
   *Fix:* add Q5_1 to the list; this is text only.
7. **`split.no` type.** llama.cpp requires u16 in the numbered parts (`loader.cpp:691-693`); the engine accepts any
   integer type (`q4_gguf.cpp:523-532`). No real file is affected, since all are u16.
   *Fix:* require u16 as llama.cpp does, so that the two refuse the same files.
8. **Data-section tiling.** llama.cpp refuses a tensor whose offset is not the running padded size
   (`ggml/src/gguf.cpp:791-792`); the engine checks alignment and bounds only (`q4_gguf.cpp:577-583`). All 56 real
   files tile exactly.
   *Fix:* add the same check. It also rules out overlapping tensors.
9. **Table files carry no metadata.** The real tables have only the 3 split keys. The converter's `--ple-only` file
   (`ple-<name>.gguf`; `conversion/base.py:1998`, `2008-2010`), which the plan's fixtures follow, keeps the
   hyperparameters and drops only the tokenizer. A real table can therefore only be checked by: name
   `per_layer_token_embd.weight`, shape [128, rows ≥ the head-range end], type, and an optional F32 `.scale`.
   *Fix:* in the tiny layouts, add:
   - an engram-like table: the 3 split keys only, a `.gguf_file` name, and a `split.tensors.count` that is not the
     model's;
   - a 3-part split like BF16 (part 2 trunk tensors with only split keys; part 3 the table), where only the last
     part may be missing.
10. **q4tiny-full stores the merged `ffn_gate_up_exps`**, while every real file stores separate gate and up. The
    real form is covered by q4tiny-wide, and test (c) reports it.
    *Fix:* keep both forms covered. Prefer the real (separate) form in the fixture that most tests use.
11. **No mmproj loader yet.**
    *Fix (plan 2.2c and the picture work):* accept all three root variants, check the width (10.5) and load both
    patch kernels. Setup offers the root mmproj files: BF16 or F16 at about 0.9 GB, or F32 at twice that.
    llama.cpp's `-hf` also takes a root file.
12. **Sampling defaults.**
    *Fix:* Maya's Qwen4 defaults take `general.sampling.*` from the file (top_k 20, top_p 0.95, temp 1.0), as
    llama.cpp does. The README's non-thinking set (temp 0.7, top_p 0.8, presence 1.5) is the server's decision to
    make explicitly.
13. **Downloads.**
    *Fix (plan 8.1):* keep one copy per sha256 of the table parts (the 15 IQ4_NL parts are one file, 11.52 GB each).
    Allow "part 1 + an engram table" without the quant's own table part. llama.cpp's `-hf` always fetches every
    part of a split (`download.cpp:612-628`).
14. **Plan 8.0 and 8.1 can start from the summary.** It has every file's size and sha256 at the pinned revision, from
    which `tools/qwen4/download.json` can be generated. The shape table in `tools/test_qwen4moe_real_layout.py` (each
    role with its `qwen4exp.cpp` line) is a base for `tools/qwen4/spec_manifest.json`.
15. **The plan's risk "The download format is unknown"** (`docs/QWEN4MOE_PLAN.md:1062-1063`) is answered.
    - The release is in the `c1ba741d` format: all 23 quants load in llama.cpp at `c1ba741d` and in
      `maya-qwen4moe --info`.
    - The trunk and MTP block are in one file, and the PLE table is in its own numbered last part.
    - The MTP file and the engram tables are optional extras.
    - There is no FP8 table.

## 12. Re-checking

| Task | Command or note |
|---|---|
| summary | `python3 tools/qwen4/real_headers.py --out tests/qwen4moe/real/unsloth-Qwen4-35B-A3B-GGUF.json`. Use the pinned revision by default; a CA bundle goes in `--ca-bundle` or `SSL_CERT_FILE`. The output is byte-identical for the same revision. |
| stub tree | `python3 tools/qwen4/real_headers.py --stubs DIR` (264,687,616 bytes on disk) |
| the test | `python -m unittest tools/test_qwen4moe_real_layout.py`. It needs no network; part c needs numpy when `bench/qwen4moe` lacks the tiny files. |
| detection on real stubs | set `QWEN4MOE_REAL_STUBS=DIR` before the test |
| the engine | `maya-qwen4moe --info --model DIR/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` |
