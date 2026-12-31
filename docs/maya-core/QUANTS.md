<!-- Project Maya - qwen4moe -->
<!-- Specification: llama.cpp PR #33626 (commit c1ba741d), MIT -->

# qwen4moe: unsloth's quants of Qwen4-35B-A3B, their memory and the PCs they fit

maya-core runs the release on Hugging Face `unsloth/Qwen4-35B-A3B-GGUF` at revision
`85a51187d937d87d799be9a10fa30732ee31432c` (Apache 2.0, `LICENSE.qwen4`). The release has:
- 23 quants;
- an MTP file;
- four n-gram ("engram") tables;
- three mmproj files: the vision tower at three precisions.

**Where the setup's files come from.** The weights come from `unsloth/Qwen4-35B-A3B-GGUF`. The side files come from
Maya's own public copy of them, `peasantsmith/Qwen4-35B-A3B-Maya-GGUF` at revision
`19701451adf39f4bdb364b020d4141dd9adc4d33` (the manifest's `"side"`): the three engram tables, the MTP file and
`mmproj-F16.gguf` and `mmproj-BF16.gguf`. They are unchanged copies, so a file has the same path, size and sha256 in
both repos, and `"files"` records each of them once with both sources' repo and revision. Two files stay unsloth's
only: the BF16 engram table and `mmproj-F32.gguf`.

What covers it:
- `tools/qwen4/download.json` (plan 8.1) lists every file with its size and sha256 in `"files"` {path: [size, sha256]},
  the map the setup reads, and by role, with the bytes of each part of the model.
- `tools/test_qwen4moe_download.py` checks that list without the network.
- This page gives the method, the tables, and which quant fits which test PC.
- `docs/maya-core/REAL_FILES.md` covers the files' layout against the specification and the engine's gaps. Its gap
  numbers are quoted here.

Sizes are GB = 10^9 bytes, as on the Hub, unless a figure says GiB.

## 1. Method

- **Sizes and sha256:** the Hub's listing at the revision. It has 61 files:
  - 56 LFS files, which carry `lfs.sha256` and add up to 992,164,314,720 bytes;
  - five texts (`LICENSE`, `README.md`, `engram/README.md`, `engram/set_split.py`, `.gitattributes`), git blobs without
    a sha256.
- **Bytes per part of the model:** the GGUF headers, read with HTTP range requests. These are the headers of the 55
  model files: every quant part, the MTP file, the four engram files and the three mmproj files. The imatrix was not
  read. The headers run from 173 bytes to 11.0 MB.

  Tensor bytes follow from ggml's block sizes:
  - per value: F32 4 B, F16 and BF16 2 B;
  - per 32 values: Q8_0 34 B, Q5_1 24 B, IQ4_NL 18 B;
  - per 256 values: Q4_K 144, Q5_K 176, Q6_K 210, IQ1_S 50, IQ1_M 56, IQ2_XXS 66, IQ2_XS 74, IQ2_S 82, IQ3_XXS 98,
    IQ3_S 110, IQ4_XS 136 B.

  Every file tiles exactly: its data offset (the header rounded up to 32) plus its tensors, with no padding between
  them, is its size. So a quant's `bytes` in the manifest add up to its files.
- **The parts, by tensor name:**
  - routed experts: `ffn_{gate,up,down}_exps` of blocks 0-39;
  - shared expert: `*_shexp`, with its gate `ffn_gate_inp_shexp`;
  - router: `ffn_gate_inp`;
  - attention: `attn_q/k/v/output` and their norms in the 10 QSA layers (3, 7, ..., 39);
  - DeltaNet: `attn_qkv_gate` and `ssm_*` in the 30 linear layers;
  - HC: `hc_*` and `output_hc_*`;
  - indexer: `indexer.*`;
  - PLE weights: block 1's `ple_*`;
  - `token_embd` and `output`;
  - the MTP block, `blk.40`, split into its experts and the rest;
  - the table, `per_layer_token_embd.weight`.
- **Engram tables:**
  - The headers were compared byte by byte.
  - Five 1 MiB windows were then read from each of 10 files: the four engram files and six quants' table parts. The
    windows sit at offset 0, about 1/4, 1/2 and 3/4, and the last MiB. That made 50 MiB (52.4 MB) read.
- **mmproj:** 8 tensors × 524,288 values read from each of the three files: 36 MiB (37.7 MB) read.
- **Cache:** llama.cpp `c1ba741d`'s own allocation, measured with a small program linked against its CPU build:
  - It loads UD-IQ1_S with `no_alloc`, so nothing is read or allocated, from a sparse stub tree (the real headers
    followed by zeros).
  - It makes a context with one sequence and flash attention, and prints `llama_get_memory_breakdown`.
  - It ran at 32k, 128k, 262k and 1M, with F16 and Q8_0 caches. Each time it measured three contexts: the trunk, the
    trunk with MTP rollback, and the MTP draft context.
  - The per-token and fixed costs in section 7 reproduce all 24 measurements to the byte.
- **Fits:** arithmetic on those numbers, with the assumptions of section 9. Nothing ran on a GPU.

## 2. The quants

Smallest first, as in the manifest. Columns:
- `memory_gb`: the weights without the table, MTP block included (RAM + VRAM).
- `vram_gb`: what a GPU holds when it holds everything. That is `memory_gb` less `token_embd`, which stays on the
  host.
- `dense_gb`: what a GPU holds when the routed experts are on the host.
- "Routed-expert bits": bits per weight of the 40 layers' routed experts.
- "Table": the type of the n-gram table in the quant's last part.

The three `*_gb` figures are rounded up to 0.1.

| Quant | Parts | Files, GB | memory_gb | vram_gb | dense_gb | Routed-expert bits | Table | Tier (proposal) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| UD-IQ1_S | 2 | 21.27 | 9.8 | 9.5 | 1.7 | 1.84 | IQ4_NL | XS |
| UD-IQ1_M | 2 | 22.35 | 10.9 | 10.6 | 1.7 | 2.10 | IQ4_NL | S |
| UD-IQ2_XXS | 2 | 23.40 | 11.9 | 11.6 | 1.9 | 2.31 | IQ4_NL | S |
| UD-IQ2_XS | 2 | 24.47 | 13.0 | 12.7 | 2.1 | 2.53 | IQ4_NL | S |
| UD-IQ2_S | 2 | 25.54 | 14.1 | 13.8 | 1.9 | 2.85 | IQ4_NL | M |
| UD-IQ2_M | 2 | 26.61 | 15.1 | 14.8 | 1.9 | 3.10 | IQ4_NL | M |
| UD-Q2_K_XL | 2 | 27.68 | 16.2 | 15.9 | 2.2 | 3.30 | IQ4_NL | M |
| UD-IQ3_XXS | 2 | 28.74 | 17.3 | 17.0 | 2.3 | 3.52 | IQ4_NL | M |
| UD-IQ3_S | 2 | 29.81 | 18.3 | 18.0 | 2.0 | 3.85 | IQ4_NL | L |
| UD-Q3_K_XL | 2 | 30.88 | 19.4 | 19.1 | 2.5 | 4.01 | IQ4_NL | L |
| UD-IQ4_XS | 2 | 32.04 | 20.6 | 20.2 | 2.2 | 4.33 | IQ4_NL | L |
| UD-IQ4_NL | 2 | 33.10 | 21.6 | 21.3 | 2.5 | 4.53 | IQ4_NL | L |
| UD-Q4_K_S | 2 | 34.18 | 22.7 | 22.4 | 2.5 | 4.80 | IQ4_NL | L |
| UD-Q4_K_M | 2 | 35.18 | 23.7 | 23.4 | 2.7 | 5.00 | IQ4_NL | L |
| UD-Q4_K_XL | 2 | 36.24 | 24.8 | 24.5 | 2.5 | 5.31 | IQ4_NL | L |
| UD-Q5_K_S | 2 | 41.26 | 25.9 | 25.4 | 2.7 | 5.48 | Q5_1 | - |
| UD-Q5_K_M | 2 | 42.38 | 27.1 | 26.7 | 2.5 | 5.85 | Q5_1 | - |
| UD-Q5_K_XL | 2 | 43.20 | 27.9 | 27.5 | 2.7 | 6.00 | Q5_1 | - |
| UD-Q6_K | 2 | 50.95 | 29.2 | 28.8 | 2.7 | 6.28 | Q8_0 | - |
| UD-Q6_K_XL | 2 | 52.21 | 30.5 | 29.9 | 2.7 | 6.56 | Q8_0 | - |
| Q8_0 | 2 | 59.99 | 38.3 | 37.7 | 2.7 | 8.50 | Q8_0 | - |
| UD-Q8_K_XL | 2 | 62.29 | 40.6 | 40.0 | 4.2 | 8.50 | Q8_0 | - |
| GSQ-RCO-IQ2_S | 1 + table | 35.15 | 13.4 | 12.4 | 1.9 | 2.50 | Q8_0 (Maya) | - |
| GSQ-RCO-Q2_K_XL | 1 + table | 36.22 | 14.5 | 13.5 | 2.0 | 2.75 | Q8_0 (Maya) | - |
| GSQ-RCO-IQ3_XXS | 1 + table | 37.30 | 15.6 | 14.6 | 2.0 | 3.01 | Q8_0 (Maya) | - |
| GSQ-RCO-IQ3_S | 1 + table | 38.37 | 16.7 | 15.6 | 2.1 | 3.26 | Q8_0 (Maya) | - |
| BF16 | 3 | 112.81 | 71.9 | 70.9 | 4.8 | 16.00 | BF16 | - |

The tier column is a proposal (section 10).

Bytes by part of the model (GB). The routed-expert column also gives bits per weight:

| Quant | Files | Weights without the table | Routed experts (bits) | Shared experts | Attention | DeltaNet | HC | Indexer | PLE weights | Router | token_embd | output | MTP block (experts + rest) | Table |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-IQ1_S | 21.27 | 9.74 | 7.399 (1.84) | 0.087 | 0.187 | 0.574 | 0.283 | 0.026 | 0.042 | 0.084 | 0.286 | 0.286 | 0.487 (0.453 + 0.034) | 11.520 IQ4_NL |
| UD-IQ1_M | 22.35 | 10.81 | 8.472 (2.10) | 0.087 | 0.187 | 0.574 | 0.283 | 0.026 | 0.042 | 0.084 | 0.286 | 0.286 | 0.487 (0.453 + 0.034) | 11.520 IQ4_NL |
| UD-IQ2_XXS | 23.40 | 11.87 | 9.311 (2.31) | 0.134 | 0.224 | 0.639 | 0.283 | 0.026 | 0.042 | 0.084 | 0.286 | 0.350 | 0.487 (0.453 + 0.034) | 11.520 IQ4_NL |
| UD-IQ2_XS | 24.47 | 12.94 | 10.184 (2.53) | 0.134 | 0.224 | 0.734 | 0.326 | 0.026 | 0.042 | 0.084 | 0.286 | 0.417 | 0.487 (0.453 + 0.034) | 11.520 IQ4_NL |
| UD-IQ2_S | 25.54 | 14.01 | 11.459 (2.85) | 0.087 | 0.224 | 0.639 | 0.326 | 0.026 | 0.042 | 0.084 | 0.286 | 0.350 | 0.487 (0.453 + 0.034) | 11.520 IQ4_NL |
| UD-IQ2_M | 26.61 | 15.08 | 12.465 (3.10) | 0.087 | 0.290 | 0.639 | 0.326 | 0.026 | 0.042 | 0.084 | 0.286 | 0.350 | 0.487 (0.453 + 0.034) | 11.520 IQ4_NL |
| UD-Q2_K_XL | 27.68 | 16.15 | 13.271 (3.30) | 0.087 | 0.290 | 0.795 | 0.366 | 0.026 | 0.042 | 0.084 | 0.286 | 0.417 | 0.487 (0.453 + 0.034) | 11.520 IQ4_NL |
| UD-IQ3_XXS | 28.74 | 17.20 | 14.177 (3.52) | 0.134 | 0.290 | 0.895 | 0.366 | 0.026 | 0.042 | 0.084 | 0.286 | 0.417 | 0.487 (0.453 + 0.034) | 11.520 IQ4_NL |
| UD-IQ3_S | 29.81 | 18.28 | 15.519 (3.85) | 0.104 | 0.224 | 0.700 | 0.326 | 0.026 | 0.042 | 0.084 | 0.350 | 0.417 | 0.487 (0.453 + 0.034) | 11.520 IQ4_NL |
| UD-Q3_K_XL | 30.88 | 19.35 | 16.140 (4.01) | 0.134 | 0.290 | 1.078 | 0.366 | 0.026 | 0.042 | 0.084 | 0.286 | 0.417 | 0.487 (0.453 + 0.034) | 11.520 IQ4_NL |
| UD-IQ4_XS | 32.04 | 20.51 | 17.448 (4.33) | 0.134 | 0.290 | 0.795 | 0.326 | 0.026 | 0.042 | 0.084 | 0.350 | 0.417 | 0.594 (0.554 + 0.040) | 11.520 IQ4_NL |
| UD-IQ4_NL | 33.10 | 21.57 | 18.254 (4.53) | 0.134 | 0.290 | 1.078 | 0.366 | 0.026 | 0.042 | 0.084 | 0.286 | 0.417 | 0.594 (0.554 + 0.040) | 11.520 IQ4_NL |
| UD-Q4_K_S | 34.18 | 22.64 | 19.327 (4.80) | 0.134 | 0.290 | 1.078 | 0.366 | 0.026 | 0.042 | 0.084 | 0.286 | 0.417 | 0.594 (0.554 + 0.040) | 11.520 IQ4_NL |
| UD-Q4_K_M | 35.18 | 23.65 | 20.149 (5.00) | 0.134 | 0.290 | 1.078 | 0.366 | 0.026 | 0.042 | 0.084 | 0.350 | 0.540 | 0.594 (0.554 + 0.040) | 11.520 IQ4_NL |
| UD-Q4_K_XL | 36.24 | 24.71 | 21.391 (5.31) | 0.134 | 0.290 | 1.078 | 0.366 | 0.026 | 0.042 | 0.084 | 0.286 | 0.417 | 0.594 (0.554 + 0.040) | 11.520 IQ4_NL |
| UD-Q5_K_S | 41.26 | 25.89 | 22.079 (5.48) | 0.134 | 0.290 | 1.078 | 0.366 | 0.026 | 0.042 | 0.084 | 0.540 | 0.540 | 0.708 (0.661 + 0.047) | 15.360 Q5_1 |
| UD-Q5_K_M | 42.38 | 27.01 | 23.572 (5.85) | 0.134 | 0.290 | 0.895 | 0.366 | 0.026 | 0.042 | 0.084 | 0.350 | 0.540 | 0.708 (0.661 + 0.047) | 15.360 Q5_1 |
| UD-Q5_K_XL | 43.20 | 27.83 | 24.142 (6.00) | 0.134 | 0.290 | 1.078 | 0.366 | 0.026 | 0.042 | 0.084 | 0.417 | 0.540 | 0.708 (0.661 + 0.047) | 15.360 Q5_1 |
| UD-Q6_K | 50.95 | 29.18 | 25.283 (6.28) | 0.134 | 0.290 | 1.078 | 0.366 | 0.026 | 0.042 | 0.084 | 0.417 | 0.540 | 0.915 (0.856 + 0.060) | 21.760 Q8_0 |
| UD-Q6_K_XL | 52.21 | 30.44 | 26.424 (6.56) | 0.134 | 0.290 | 1.078 | 0.366 | 0.026 | 0.042 | 0.084 | 0.540 | 0.540 | 0.915 (0.856 + 0.060) | 21.760 Q8_0 |
| Q8_0 | 59.99 | 38.22 | 34.226 (8.50) | 0.134 | 0.290 | 1.078 | 0.366 | 0.026 | 0.022 | 0.084 | 0.540 | 0.540 | 0.915 (0.856 + 0.060) | 21.760 Q8_0 |
| UD-Q8_K_XL | 62.29 | 40.52 | 34.226 (8.50) | 0.252 | 0.545 | 2.021 | 0.524 | 0.026 | 0.042 | 0.084 | 0.540 | 0.540 | 1.718 (1.611 + 0.108) | 21.760 Q8_0 |
| GSQ-RCO-IQ2_S | 35.15 | 13.38 | 10.079 (2.50) | 0.134 | 0.190 | 0.596 | 0.370 | 0.026 | 0.042 | 0.084 | 1.017 | 0.350 | 0.487 (0.453 + 0.034) | 21.760 Q8_0 (Maya) |
| GSQ-RCO-Q2_K_XL | 36.22 | 14.45 | 11.081 (2.75) | 0.134 | 0.191 | 0.602 | 0.370 | 0.026 | 0.042 | 0.084 | 1.017 | 0.417 | 0.487 (0.453 + 0.034) | 21.760 Q8_0 (Maya) |
| GSQ-RCO-IQ3_XXS | 37.30 | 15.53 | 12.109 (3.01) | 0.134 | 0.195 | 0.645 | 0.370 | 0.026 | 0.042 | 0.084 | 1.017 | 0.417 | 0.487 (0.453 + 0.034) | 21.760 Q8_0 (Maya) |
| GSQ-RCO-IQ3_S | 38.37 | 16.60 | 13.120 (3.26) | 0.134 | 0.216 | 0.689 | 0.370 | 0.026 | 0.042 | 0.084 | 1.017 | 0.417 | 0.487 (0.453 + 0.034) | 21.760 Q8_0 (Maya) |
| BF16 | 112.81 | 71.84 | 64.425 (16.00) | 0.252 | 0.545 | 2.025 | 0.687 | 0.026 | 0.042 | 0.084 | 1.017 | 1.017 | 1.718 (1.611 + 0.108) | 40.961 BF16 |

The same in every quant:
- the router (83.9 MB, F32);
- the indexer (26.2 MB): its projections are BF16, its norms F32;
- the PLE weights of block 1 (42.1 MB): key and value BF16, conv taps F16 (BF16 in BF16). In Q8_0, key and value are
  Q8_0 (22.4 MB);
- the headers: 11.0 MB in part 1 (vocabulary and template) and 173 B in a table part (192 B with the padding).
  BF16's part 2 has 30 kB.

## 3. Type mix

| Quant | Experts gate/up | Experts down | Shared | Attention | DeltaNet qkv_gate / ssm_out / beta_alpha | HC up | token_embd | output | blk.40 | Table |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UD-IQ1_S | IQ1_S 0-23, IQ1_M 24-31, IQ2_XXS 32-39 | IQ2_XXS 0-31, IQ2_XS 32-39 | Q5_K | Q5_K | Q4_K / Q4_K / Q8_0 | Q4_K | IQ4_NL | Q4_K | Q4_K | IQ4_NL |
| UD-IQ1_M | IQ1_M 0-7, IQ2_XXS 8-39 | IQ2_XXS 0-7, IQ2_S 8-15, IQ2_XS 16-39 | Q5_K | Q5_K | Q4_K / Q4_K / Q8_0 | Q4_K | IQ4_NL | Q4_K | Q4_K | IQ4_NL |
| UD-IQ2_XXS | IQ2_XXS 0-23, IQ2_XS 24-31, IQ2_S 32-39 | IQ2_XS 0-23, IQ2_S 24-31, IQ3_XXS 32-39 | Q8_0 | Q6_K | Q4_K / Q6_K / Q8_0 | Q4_K | IQ4_NL | Q5_K | Q4_K | IQ4_NL |
| UD-IQ2_XS | IQ2_XS 0-23, IQ2_S 24-39 | IQ2_S 0-23, IQ3_XXS 24-39 | Q8_0 | Q6_K | Q5_K / Q6_K / Q8_0 | Q6_K | IQ4_NL | Q6_K | Q4_K | IQ4_NL |
| UD-IQ2_S | IQ2_S 0-31, IQ3_XXS 32-39 | IQ3_XXS 0-23, IQ3_S 24-39 | Q5_K | Q6_K | Q4_K / Q6_K / Q8_0 | Q6_K | IQ4_NL | Q5_K | Q4_K | IQ4_NL |
| UD-IQ2_M | IQ2_S 0-7, IQ3_XXS 8-39 | IQ3_XXS 0-7, IQ3_S 8-39 | Q5_K | Q8_0 | Q4_K / Q6_K / Q8_0 | Q6_K | IQ4_NL | Q5_K | Q4_K | IQ4_NL |
| UD-Q2_K_XL | IQ3_XXS | IQ3_S 0-15 and 24-31, IQ4_XS 16-23 and 32-39 | Q5_K | Q8_0 | Q5_K / Q8_0 / Q8_0 | Q8_0 | IQ4_NL | Q6_K | Q4_K | IQ4_NL |
| UD-IQ3_XXS | IQ3_XXS 0-23, IQ4_XS 24-31, IQ3_S 32-39 | IQ3_S 0-23, Q4_K 24-31, IQ4_XS 32-39 | Q8_0 | Q8_0 | Q6_K / Q8_0 / Q8_0 | Q8_0 | IQ4_NL | Q6_K | Q4_K | IQ4_NL |
| UD-IQ3_S | IQ3_XXS 0-7, IQ3_S 8-15 and 32-39, IQ4_XS 16-31 | IQ3_S 0-7, IQ4_XS 8-15 and 32-39, Q4_K 16-31 | Q6_K | Q6_K | Q5_K / Q5_K / Q8_0 | Q6_K | Q5_K | Q6_K | Q4_K | IQ4_NL |
| UD-Q3_K_XL | IQ3_S 0-23, IQ4_XS 24-39 | Q4_K | Q8_0 | Q8_0 | Q8_0 / Q8_0 / Q8_0 | Q8_0 | IQ4_NL | Q6_K | Q4_K | IQ4_NL |
| UD-IQ4_XS | IQ4_XS | Q4_K | Q8_0 | Q8_0 | Q5_K / Q8_0 / Q8_0 | Q6_K | Q5_K | Q6_K | Q5_K | IQ4_NL |
| UD-IQ4_NL | IQ4_XS 0-23, Q4_K 24-39 | Q4_K 0-23, Q5_K 24-39 | Q8_0 | Q8_0 | Q8_0 / Q8_0 / Q8_0 | Q8_0 | IQ4_NL | Q6_K | Q5_K | IQ4_NL |
| UD-Q4_K_S | IQ4_XS 0-7, Q4_K 8-39 | Q5_K | Q8_0 | Q8_0 | Q8_0 / Q8_0 / Q8_0 | Q8_0 | IQ4_NL | Q6_K | Q5_K | IQ4_NL |
| UD-Q4_K_M | IQ4_XS 0-7, Q4_K 8-31, Q5_K 32-39 | Q5_K 0-31, Q6_K 32-39 | Q8_0 | Q8_0 | Q8_0 / Q8_0 / Q8_0 | Q8_0 | Q5_K | Q8_0 | Q5_K | IQ4_NL |
| UD-Q4_K_XL | Q4_K 0-23, Q5_K 24-39 | Q5_K 0-15, Q6_K 16-39 | Q8_0 | Q8_0 | Q8_0 / Q8_0 / Q8_0 | Q8_0 | IQ4_NL | Q6_K | Q5_K | IQ4_NL |
| UD-Q5_K_S | IQ4_XS 0-7, Q4_K 8-15, Q5_K 16-39 | Q5_K 0-7, Q6_K 8-39 | Q8_0 | Q8_0 | Q8_0 / Q8_0 / Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q6_K | Q5_1 |
| UD-Q5_K_M | Q5_K | Q6_K | Q8_0 | Q8_0 | Q6_K / Q8_0 / Q8_0 | Q8_0 | Q5_K | Q8_0 | Q6_K | Q5_1 |
| UD-Q5_K_XL | Q5_K 0-31, Q6_K 32-39 | Q6_K | Q8_0 | Q8_0 | Q8_0 / Q8_0 / Q8_0 | Q8_0 | Q6_K | Q8_0 | Q6_K | Q5_1 |
| UD-Q6_K | Q5_K 0-15, Q6_K 16-39 | Q6_K | Q8_0 | Q8_0 | Q8_0 / Q8_0 / Q8_0 | Q8_0 | Q6_K | Q8_0 | Q8_0 | Q8_0 |
| UD-Q6_K_XL | Q6_K | Q6_K | Q8_0 | Q8_0 | Q8_0 / Q8_0 / Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 |
| Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 / Q8_0 / Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 |
| UD-Q8_K_XL | Q8_0 | Q8_0 | BF16 | BF16 | BF16 / BF16 / Q8_0 | BF16 | Q8_0 | Q8_0 | BF16 | Q8_0 |
| BF16 | BF16 | BF16 | BF16 | BF16 | BF16 / BF16 / BF16 | BF16 | BF16 | BF16 | BF16 | BF16 |

The table above gives the routed experts by layer. Other facts about the types:
- **Same in every UD quant:**
  - the routers, norms and SSM vectors are F32;
  - the indexer projections and the PLE key and value are BF16, and the PLE conv taps F16;
  - the HC down-inject matrices and the output HC are Q8_0. blk.40's are in the MTP block's type.
- **IQ1_S and IQ1_M** appear only in the experts of UD-IQ1_S and UD-IQ1_M. No quant uses Q2_K or Q3_K.
- **IQ4_NL** is the token embedding of 12 quants and the table of 15.
- **Names do not give bits.** UD-Q2_K_XL's experts are 3.30 bits: above UD-IQ2_M (3.10) and below UD-IQ3_XXS (3.52).
  UD-Q3_K_XL's experts are 4.01 bits.
- **Dense weights do not grow with the experts.**
  - UD-IQ2_S's dense part (1.81 GB) is lighter than UD-IQ2_XXS's (1.82) and UD-IQ2_XS's (2.02). It keeps a Q5_K
    shared expert and a 0.64 GB DeltaNet, where UD-IQ2_XS has Q8_0 and 0.73 GB.
  - UD-IQ3_S's dense part (1.96) is lighter than UD-IQ2_XS's too.

## 4. The n-gram table and engram/

**Where the table is.** Every quant holds its table alone in its last part: part 2, or part 3 for BF16. That file has
3 split keys and one tensor, `per_layer_token_embd.weight` [128, 160003584]: 20.5 G values. Its data starts at
byte 192. There are four tables:

| Type | Table bytes | File bytes | Quants that bundle it | engram/ file |
| --- | ---: | ---: | --- | --- |
| IQ4_NL | 11,520,258,048 | 11,520,258,240 | the 15 from UD-IQ1_S to UD-Q4_K_XL | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` |
| Q5_1 | 15,360,344,064 | 15,360,344,256 | UD-Q5_K_S, UD-Q5_K_M, UD-Q5_K_XL | `Qwen4-35B-A3B-engram-Q5_1.gguf_file` |
| Q8_0 | 21,760,487,424 | 21,760,487,616 | UD-Q6_K, UD-Q6_K_XL, Q8_0, UD-Q8_K_XL | `Qwen4-35B-A3B-engram-Q8_0.gguf_file` |
| BF16 | 40,960,917,504 | 40,960,917,696 | BF16 (its part 3) | `Qwen4-35B-A3B-engram-BF16.gguf_file` |

**One file per type.** The listing gives the same sha256 to every quant's table part of a type:
- the 15 IQ4_NL parts: `419b9385...`;
- the three Q5_1 parts: `93667399...`;
- the four Q8_0 parts: `537fac73...`.

A download keeps one copy per sha256.

**Engram files against the parts.** Each engram file has the size of the matching part. They differ in exactly 3
bytes, at offsets 44, 69 and 102. These are the low bytes of `split.no`, `split.count` and `split.tensors.count`:

| | split.no | split.count | split.tensors.count |
| --- | ---: | ---: | ---: |
| engram file | 0 | 1 | 882 |
| a quant's table part | 1 | 2 | 912 |
| BF16's part 3 | 2 | 3 | 912 |

Pairs compared:
- the IQ4_NL engram file against UD-IQ1_S's and UD-Q4_K_XL's part 2;
- Q5_1 against UD-Q5_K_S's;
- Q8_0 against Q8_0's and UD-Q8_K_XL's;
- BF16 against BF16's part 3.

In each pair the headers match apart from those 3 bytes, and all five 1 MiB windows are identical. With the listing's
shared sha256, this covers all 23 quants.

**The README's claims.** The README is third-party text, so it was treated as data and checked against the code.
- Correct:
  - the sizes and types;
  - "byte for byte except for three split-numbering header integers";
  - `--ple` exists at `c1ba741d`: `common/arg.cpp:3051-3060`, alias `--shard`;
  - with `--ple`, the quant's own table part may be missing or present. The loader skips it with the log line the
    README quotes (`src/llama-model-loader.cpp:645-676`, `:698-702`);
  - without `--ple`, a missing table part stops the load;
  - Q5_1 and Q8_0 are llama.cpp's fallbacks for Q5_K and Q6_K on rows of 128 (`src/llama-quant.cpp:478-479`).
- Not quite right:
  1. "Every quant in this repo is two files." BF16 has three parts, and its table is part 3.
  2. Its notes column and its "which file is the table" list leave out the Q8_0 and BF16 quants. Q8_0's part 2 is the
     Q8_0 engram table, and BF16's part 3 is the BF16 engram table, byte for byte but for the 3 header bytes.
  3. "llama.cpp checks that each file's `split.no` / `split.count` match its place in the set." It checks a later
     part's `split.no`, which must be u16 (`src/llama-model-loader.cpp:686-697`). It also checks the first part's
     `split.tensors.count` against the tensors found (`:739-756`). A later part's own `split.count` and
     `split.tensors.count` are never read. That is why `set_split.py`'s two writes are enough.
  4. "`-ot per_layer_token_embd=CPU` keeps the table in system RAM." At `c1ba741d` the table goes there anyway:
     - it is an input-layer tensor (`src/llama-arch.cpp:1233`);
     - it is created `TENSOR_READ_LAZY` (`src/models/qwen4exp.cpp:217-218`);
     - with the default `--lazy-mode auto`, any lazy tensor over 4 GiB (every table here) gets the CPU buffer type
       (`src/llama-model-loader.cpp:1177-1211`, `:1362-1367`);
     - its pages are mapped `POSIX_MADV_RANDOM` and never prefetched (`src/llama-mmap.cpp:738-746`).

     So the table costs page cache for the rows read, between nothing and its size, and no VRAM. A larger table
     needs more disk, not more committed RAM. `--lazy-mode off` (`common/arg.cpp:2696-2708`) makes it resident.
  5. Not checked: the relative RMSE figures (0, 0.0053, 0.0377, 0.0758), which need the table's values. The manifest
     quotes them as the README's.

**Swapping a table.**
- llama.cpp: `--ple <engram file>`, and the quant's own table part need not be downloaded. Alternatively,
  `set_split.py` stamps the file as the last part.
- maya-core: `--ple FILE` (`maya-core/q4_main.cpp`), the same file of one tensor, and the quant's own table
  part may be missing (the loader skips it when it is there). The setup takes the table from Maya's copy of the
  engram files (`"side"`): it downloads the quant's parts without the last one and the `<type>.gguf_file` of the
  repo's `engram/` folder, and the config passes it as `--ple <model folder>/engram/<type>.gguf_file`. The type is
  the quant's own unless `--qwen4moe-engram` names another, so nothing about the answers changes.
  - A quant already installed with its own table part keeps it: the setup sees the whole part and downloads nothing
    (`--qwen4moe-engram own` asks for it again on a new install).
  - A quant whose table type has no file in Maya's copy (BF16) keeps its part too, and so does one whose engram file
    is unsloth's own (the same bytes, a second download of them).

## 5. MTP

**Built into every quant.** Every quant has its own MTP block (`blk.40`, 30 tensors). Its experts' type, and the
quants that use it:

| Experts' type | Size | Quants |
| --- | ---: | --- |
| Q4_K | 0.49 GB | UD-IQ1_S to UD-Q3_K_XL |
| Q5_K | 0.59 GB | UD-IQ4_XS to UD-Q4_K_XL |
| Q6_K | 0.71 GB | the three UD-Q5s |
| Q8_0 | 0.92 GB | UD-Q6_K, UD-Q6_K_XL, Q8_0 |
| BF16 | 1.72 GB | UD-Q8_K_XL, BF16 |

How it is loaded:
- llama.cpp loads the block only when drafting with it (`load_mtp`: `common/common.cpp:1727`,
  `src/llama-model.cpp:4262-4264`).
- For UD-IQ1_S, llama.cpp's model buffers are 20,774,535,680 bytes for the trunk alone and 21,261,327,872 with the
  block.
- maya-core drafts with the block under `--drafting auto|mtp`.

**The separate MTP file.** `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2,006,805,984 B) is an MTP-only model:
- 32 tensors;
- blk.40 in Q8_0, with F32 norms and router and BF16 indexer projections: 0.92 GB;
- its own `token_embd` and `output`, Q8_0: 1.08 GB together;
- `general.size_label` 256x1.1B, `file_type` 7, no PLE keys, no table.

How it is used:
- llama.cpp can draft with it as a separate draft model. A file without the first trunk layer loads as MTP-only
  (`src/llama-model.cpp:4248-4266`).
- llama.cpp's `-hf` does not find it: a sidecar must sit in the model's folder or a parent
  (`common/download.cpp:664-671`), and `MTP/` is neither.
- maya-core refuses the file and has no draft-file option (gap 2). The manifest records it in `"side"`, so the
  setup's `--qwen4moe-mtp q8` download is Maya's copy once the engine takes the file.

## 6. mmproj

**The files.** Three files in the repo's top folder, with the same 19,759-byte header and 334 tensors:

| File | Bytes | Types |
| --- | ---: | --- |
| `mmproj-BF16.gguf` | 902,822,144 | 110 BF16, 224 F32 (the two patch kernels F32) |
| `mmproj-F16.gguf` | 899,283,200 | 112 F16, 222 F32 |
| `mmproj-F32.gguf` | 1,786,304,768 | 334 F32 |

**The tower:**
- clip, projector `qwen3vl_merger`;
- 27 blocks of 1152, feed-forward 4304, 16 heads;
- patch 16, merge 2, image 768;
- projection 2048 (`n_embd`), no deepstack layers.

**The sample.** 8 tensors × 524,288 values were checked:
- **F32:** every value has its low 16 bits zero and equals the BF16 file's value. The checkpoint is BF16.
- **F16:** equal in F16's normal range, where every BF16 value is exact. It differs on 0.03-0.13% of the values: those
  below 6.1e-5, which become subnormal. The error is at most 2.98e-8.
- **`v.position_embd`:** F32 in all three files.

**Default `mmproj-BF16.gguf`:**
- It is lossless.
- It is about half F32's size and 3.5 MB above F16.
- It is the file llama.cpp's `-hf` picks (`common/download.cpp:630-694`). The ranking goes by the bits in the name
  against the quant's: BF16 and F16 tie at 16, and BF16, first in the listing, wins.

F16 is the alternative for a backend without BF16. On a V100 (sm_70, no BF16 arithmetic), the tower has to widen BF16
to F32, which is exact. The engine has no mmproj loader yet (gap 11). The setup's default and its F16 alternative come
from Maya's copy (`"side"`); F32 is unsloth's only.

Pictures in a `--serve` config are off until then: the engine takes `--mmproj` with `--encode-image` (the tower alone)
and refuses it with `--serve`, so a config carrying the file would exit 2 - and its `--help` lists the flag either way,
which is why the help line cannot be the setup's gate. `tools/qwen4moe_setup.py`'s `SERVE_VISION` is where the setup
starts fetching the projector and writing `--mmproj`; until it is on, the setup says "text only" and the config has no
`--mmproj`. A quant's table part left half downloaded by an earlier setup is removed when the engram file replaces it
(the engine would open the truncated part beside part 1 and fail on it).

## 7. Cache per token and per sequence

From llama.cpp `c1ba741d` for one sequence. Each figure has its citation and was checked against the measurement. The
measured trunk context is exactly these three parts:
- the K and V cache;
- the indexer cache;
- the recurrent state.

For Q8_0, the Hadamard matrices are added.

**Which layers.**
- The trunk context caches K, V and the indexer keys of the 10 QSA layers (`il < n_layer`, not recurrent).
- It keeps recurrent state for the 30 DeltaNet layers (`src/llama-model.cpp:3444-3458`).
- The MTP draft context holds blk.40 alone: its K, V and indexer keys, and no recurrent state (`:3460-3466`).

**K and V.** 2 KV heads × 256 per layer and token, each in the cache type (F16: 2 B a value; Q8_0: 34 B per 32
values):
- F16: 2,048 B per layer;
- Q8_0: 1,088 B per layer.

**Indexer keys** (`src/llama-memory-hybrid-idx.cpp:44-73`).
- One key head of `indexer_head_size` 128 × `indexer_kpool_row` 2 ("raw key | pooled key",
  `src/models/qwen4exp.cpp:81`).
- Stored in `type_k`, with no V.
- F16: 512 B per layer; Q8_0: 272 B per layer.

**Per token.**
- Trunk: F16 10 × 2,560 = **25,600 B**; Q8_0 10 × 1,360 = **13,600 B**.
- MTP context: 2,560 B and 1,360 B. Its type comes from `-ctkd`/`-ctvd`, F16 by default (`common/common.h:366-367`).

**Fixed per sequence.** All of it is F32, whatever the cache type (`src/llama-model.cpp:3481-3483`, with
`rs_size = max(1, n_seq_max)`):
- conv rows: `n_embd_r` = (4 − 1) × (4096 + 2 × 16 × 128) = 24,576 values (`src/llama-hparams.cpp:208-244`);
- state: `n_embd_s` = 128 × 4096 = 524,288 values (`:246-273`);
- over the 30 DeltaNet layers: 65,863,680 B;
- the PLE conv history: (4 − 1) × 3 × 4 × 2048 = 73,728 values (`:283-290`), 294,912 B;
- total: **66,158,592 B** (63.09 MiB).

**With MTP drafting.**
- `n_rs_seq` is the draft's `n_max`: 3 by default (`common/common.h:346`; `need_n_rs_seq`, `:418-429`).
- Replay is on for this architecture (`src/llama-context.cpp:193-196`).
- With `n_pend` = `n_rs_seq` + 1 = 4 (`src/llama-memory-recurrent.cpp:105-145`), each DeltaNet layer changes:
  - its conv rows gain 4 pending columns: 8,192 × (3 + 4) values;
  - it keeps the k, v, gate and beta of up to 4 pending tokens: 2,048 × 4 + 4,096 × 4 + 32 × 2 × 4 values
    (`ssm.time_step_rank` 32).
- The PLE history gains 4 columns: 8,192 × (9 + 4) values.
- Total: **73,201,664 B** (69.81 MiB).

**A quantized cache** adds F32 Hadamard matrices per layer (`src/llama-kv-cache.cpp:311-345`, `:376-410`):
- K 256², V 64² and the indexer's K 256²;
- 540,672 B per QSA layer, 5.4 MB for the trunk.

**Context padding.** The context is padded to 256 (`src/llama-context.cpp:395`).

The table below is per sequence, in GB. Its columns:
- The trunk includes the fixed state.
- "+ MTP rollback" is what drafting adds to it.
- Working memory is the measured compute buffer at ubatch 512 on the CPU backend. Most of it is the 512 × 248,320 F32
  logits.

| Context | Trunk F16 | Trunk Q8_0 | + MTP rollback | MTP context F16 | MTP context Q8_0 | Working memory trunk / MTP (F16) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32k (32768) | 0.905 | 0.517 | +0.0070 | 0.084 | 0.045 | 0.563 / 0.547 |
| 128k (131072) | 3.422 | 1.854 | +0.0070 | 0.336 | 0.179 | 0.575 / 0.567 |
| 262k (262144) | 6.777 | 3.637 | +0.0070 | 0.671 | 0.357 | 0.613 / 0.588 |
| 1M (1048576) | 26.910 | 14.332 | +0.0070 | 2.684 | 1.427 | 2.116 / 2.066 |

The compute buffers were measured on the CPU backend only. The GPU backends' buffers were not measured; the fits below
use the CPU figures for them.

**maya-core's own layout** (`docs/maya-core/GPU_DESIGN.md` 2.5):
- It keeps only the pooled indexer key, in F32 and one per 4 inputs: 128 B per layer and input instead of 512.
- That makes 21,760 B per input at F16, 15% below llama.cpp's 25,600.

The fits use llama.cpp's figures, as an upper bound.

## 8. Memory per quant

GB. Columns:
- **GPU, all in:** the routed experts (the MTP block's included) and the dense part. The dense part is the shared
  experts, router, attention, DeltaNet, HC, indexer, PLE weights, `output` and the MTP block's other tensors.
- **Host:** always `token_embd` and the table. The engine gathers `token_embd`'s rows on the host (GPU_DESIGN 3.3);
  for IQ4_NL embeddings it must (gap 5).
- **RAM, experts on the host:** the experts and `token_embd`, without and with the table resident.

| Quant | GPU, all in (experts + dense) | Dense part (experts elsewhere) | Host: token_embd + table | RAM, experts on the host (without / with the table resident) |
| --- | ---: | ---: | ---: | ---: |
| UD-IQ1_S | 9.46 (7.85 + 1.60) | 1.60 | 0.29 + 11.52 | 8.1 / 19.7 |
| UD-IQ1_M | 10.53 (8.93 + 1.60) | 1.60 | 0.29 + 11.52 | 9.2 / 20.7 |
| UD-IQ2_XXS | 11.58 (9.76 + 1.82) | 1.82 | 0.29 + 11.52 | 10.1 / 21.6 |
| UD-IQ2_XS | 12.66 (10.64 + 2.02) | 2.02 | 0.29 + 11.52 | 10.9 / 22.4 |
| UD-IQ2_S | 13.72 (11.91 + 1.81) | 1.81 | 0.29 + 11.52 | 12.2 / 23.7 |
| UD-IQ2_M | 14.80 (12.92 + 1.88) | 1.88 | 0.29 + 11.52 | 13.2 / 24.7 |
| UD-Q2_K_XL | 15.86 (13.72 + 2.14) | 2.14 | 0.29 + 11.52 | 14.0 / 25.5 |
| UD-IQ3_XXS | 16.92 (14.63 + 2.29) | 2.29 | 0.29 + 11.52 | 14.9 / 26.4 |
| UD-IQ3_S | 17.93 (15.97 + 1.96) | 1.96 | 0.35 + 11.52 | 16.3 / 27.8 |
| UD-Q3_K_XL | 19.06 (16.59 + 2.47) | 2.47 | 0.29 + 11.52 | 16.9 / 28.4 |
| UD-IQ4_XS | 20.16 (18.00 + 2.15) | 2.15 | 0.35 + 11.52 | 18.4 / 29.9 |
| UD-IQ4_NL | 21.28 (18.81 + 2.48) | 2.48 | 0.29 + 11.52 | 19.1 / 30.6 |
| UD-Q4_K_S | 22.36 (19.88 + 2.48) | 2.48 | 0.29 + 11.52 | 20.2 / 31.7 |
| UD-Q4_K_M | 23.30 (20.70 + 2.60) | 2.60 | 0.35 + 11.52 | 21.1 / 32.6 |
| UD-Q4_K_XL | 24.42 (21.94 + 2.48) | 2.48 | 0.29 + 11.52 | 22.2 / 33.8 |
| UD-Q5_K_S | 25.35 (22.74 + 2.61) | 2.61 | 0.54 + 15.36 | 23.3 / 38.6 |
| UD-Q5_K_M | 26.66 (24.23 + 2.42) | 2.42 | 0.35 + 15.36 | 24.6 / 39.9 |
| UD-Q5_K_XL | 27.41 (24.80 + 2.61) | 2.61 | 0.42 + 15.36 | 25.2 / 40.6 |
| UD-Q6_K | 28.76 (26.14 + 2.62) | 2.62 | 0.42 + 21.76 | 26.6 / 48.3 |
| UD-Q6_K_XL | 29.90 (27.28 + 2.62) | 2.62 | 0.54 + 21.76 | 27.8 / 49.6 |
| Q8_0 | 37.68 (35.08 + 2.60) | 2.60 | 0.54 + 21.76 | 35.6 / 57.4 |
| UD-Q8_K_XL | 39.98 (35.84 + 4.14) | 4.14 | 0.54 + 21.76 | 36.4 / 58.1 |
| BF16 | 70.82 (66.04 + 4.79) | 4.79 | 1.02 + 40.96 | 67.1 / 108.0 |

## 9. Which quant fits which PC

**Assumptions:**
- One sequence, with MTP drafting on. The MTP context's cache is in the same type as the trunk's.
- The working memory is the measured one (section 7).
- `token_embd` and the table stay on the host.
- **3x Tesla V100 CUDA host** (3 × Tesla V100-PCIE-32GB, 183 GB RAM):
  - 30 GiB (32.2 GB) per V100 for weights, caches and working memory;
  - the other 2 GiB of each card go to the CUDA context, the cuBLAS workspace and the layer-split rounding;
  - layers split over 2 or 3 cards, with the sum of the needs against the sum of the budgets;
  - the disk keeps 40 to 60 GB free (plan section 8), and its free space is not known here.
- **Intel Arc B580 Windows/WSL2 host** (Arc B580 12 GB, Windows 11 + WSL2):
  - 11 GiB (11.8 GB) for the engine;
  - its RAM is not known. The plan's table says 64 GB, which no other source confirms. WSL2 gives Linux half of the
    RAM by default (plan 2.5).
- **AMD Radeon 8065S APU host** (Radeon 8065S, gfx1151, 192 GB unified):
  - about 50 GB is free beside the owner's dashboard: 192 GB less its ~136 GB and ~6 GB for the system;
  - our own files stay under 10 GB, of about 26 GB free (plan section 8);
  - assumed, not checked: the GPU can address that memory (carve-out and GTT).

**Not on any GPU yet:**
- IQ1_S and IQ1_M have no GPU tier yet (gap 4). UD-IQ1_S's and UD-IQ1_M's experts run on the CPU lane until they do,
  even where the tables below say they fit.
- IQ4_NL `token_embd` stays on the host (gap 5).

### 3x Tesla V100 (CUDA sm_70)

The GPU need is the "GPU, all in" figure, plus the trunk and MTP caches and the working memory, at F16. The V100
columns give the largest of 32k, 128k, 262k and 1M that fits. "no" means not even 32k: those quants run with their
experts on the host, which 183 GB of RAM allows for every quant.

| Quant | GPU need at 32k / 128k / 262k / 1M, F16 KV | 1 V100: F16 / Q8_0 | 2 V100: F16 / Q8_0 | 3 V100: F16 / Q8_0 |
| --- | --- | --- | --- | --- |
| UD-IQ1_S | 11.6 / 14.4 / 18.1 / 43.2 | 262k / 1M | 1M / 1M | 1M / 1M |
| UD-IQ1_M | 12.6 / 15.4 / 19.2 / 44.3 | 262k / 1M | 1M / 1M | 1M / 1M |
| UD-IQ2_XXS | 13.7 / 16.5 / 20.2 / 45.4 | 262k / 1M | 1M / 1M | 1M / 1M |
| UD-IQ2_XS | 14.8 / 17.6 / 21.3 / 46.4 | 262k / 262k | 1M / 1M | 1M / 1M |
| UD-IQ2_S | 15.8 / 18.6 / 22.4 / 47.5 | 262k / 262k | 1M / 1M | 1M / 1M |
| UD-IQ2_M | 16.9 / 19.7 / 23.5 / 48.6 | 262k / 262k | 1M / 1M | 1M / 1M |
| UD-Q2_K_XL | 18.0 / 20.8 / 24.5 / 49.6 | 262k / 262k | 1M / 1M | 1M / 1M |
| UD-IQ3_XXS | 19.0 / 21.8 / 25.6 / 50.7 | 262k / 262k | 1M / 1M | 1M / 1M |
| UD-IQ3_S | 20.0 / 22.8 / 26.6 / 51.7 | 262k / 262k | 1M / 1M | 1M / 1M |
| UD-Q3_K_XL | 21.2 / 24.0 / 27.7 / 52.8 | 262k / 262k | 1M / 1M | 1M / 1M |
| UD-IQ4_XS | 22.3 / 25.1 / 28.8 / 53.9 | 262k / 262k | 1M / 1M | 1M / 1M |
| UD-IQ4_NL | 23.4 / 26.2 / 29.9 / 55.1 | 262k / 262k | 1M / 1M | 1M / 1M |
| UD-Q4_K_S | 24.5 / 27.3 / 31.0 / 56.1 | 262k / 262k | 1M / 1M | 1M / 1M |
| UD-Q4_K_M | 25.4 / 28.2 / 32.0 / 57.1 | 262k / 262k | 1M / 1M | 1M / 1M |
| UD-Q4_K_XL | 26.5 / 29.3 / 33.1 / 58.2 | 128k / 262k | 1M / 1M | 1M / 1M |
| UD-Q5_K_S | 27.5 / 30.3 / 34.0 / 59.1 | 128k / 262k | 1M / 1M | 1M / 1M |
| UD-Q5_K_M | 28.8 / 31.6 / 35.3 / 60.4 | 128k / 262k | 1M / 1M | 1M / 1M |
| UD-Q5_K_XL | 29.5 / 32.3 / 36.1 / 61.2 | 32k / 128k | 1M / 1M | 1M / 1M |
| UD-Q6_K | 30.9 / 33.7 / 37.4 / 62.5 | 32k / 128k | 1M / 1M | 1M / 1M |
| UD-Q6_K_XL | 32.0 / 34.8 / 38.6 / 63.7 | 32k / 32k | 1M / 1M | 1M / 1M |
| Q8_0 | 39.8 / 42.6 / 46.3 / 71.5 | no / no | 262k / 1M | 1M / 1M |
| UD-Q8_K_XL | 42.1 / 44.9 / 48.6 / 73.8 | no / no | 262k / 1M | 1M / 1M |
| BF16 | 72.9 / 75.7 / 79.5 / 104.6 | no / no | no / no | 262k / 1M |

### Intel Arc B580 (Windows 11 / WSL2 SYCL)

All in, with MTP on, only UD-IQ1_S fits, and only at 32k. With MTP off, UD-IQ1_S reaches 128k with a Q8_0 cache and
UD-IQ1_M fits at 32k. Both are IQ1 quants, with no GPU tier yet (gap 4).

Every other quant runs with its experts split (GPU_DESIGN 6.2's expert tiers):
- The GPU holds the dense part, the cache and the working memory, and as many experts as fit in the rest of the
  11 GiB.
- The host holds the other experts, `token_embd` and the table's page cache.

Here at 128k with a Q8_0 cache:

| Quant | B580 all in: F16 / Q8_0 (MTP on) | Same, MTP off | GPU: dense + 128k Q8_0 cache + work | Experts in the rest of the 11 GiB | Host RAM: the other experts + token_embd (+ table resident) |
| --- | --- | --- | ---: | ---: | ---: |
| UD-IQ1_S | 32k / 32k | 32k / 128k | 4.79 | 7.03 | 1.1 (12.6) |
| UD-IQ1_M | no / no | 32k / 32k | 4.79 | 7.03 | 2.2 (13.7) |
| UD-IQ2_XXS | no / no | no / no | 5.00 | 6.81 | 3.2 (14.8) |
| UD-IQ2_XS | no / no | no / no | 5.20 | 6.61 | 4.3 (15.8) |
| UD-IQ2_S | no / no | no / no | 4.99 | 6.82 | 5.4 (16.9) |
| UD-IQ2_M | no / no | no / no | 5.06 | 6.75 | 6.5 (18.0) |
| UD-Q2_K_XL | no / no | no / no | 5.32 | 6.49 | 7.5 (19.0) |
| UD-IQ3_XXS | no / no | no / no | 5.47 | 6.34 | 8.6 (20.1) |
| UD-IQ3_S | no / no | no / no | 5.14 | 6.67 | 9.6 (21.2) |
| UD-Q3_K_XL | no / no | no / no | 5.65 | 6.16 | 10.7 (22.2) |
| UD-IQ4_XS | no / no | no / no | 5.34 | 6.48 | 11.9 (23.4) |
| UD-IQ4_NL | no / no | no / no | 5.66 | 6.15 | 12.9 (24.5) |
| UD-Q4_K_S | no / no | no / no | 5.66 | 6.15 | 14.0 (25.5) |
| UD-Q4_K_M | no / no | no / no | 5.78 | 6.03 | 15.0 (26.5) |
| UD-Q4_K_XL | no / no | no / no | 5.66 | 6.15 | 16.1 (27.6) |
| UD-Q5_K_S | no / no | no / no | 5.79 | 6.02 | 17.3 (32.6) |
| UD-Q5_K_M | no / no | no / no | 5.61 | 6.20 | 18.4 (33.7) |
| UD-Q5_K_XL | no / no | no / no | 5.79 | 6.02 | 19.2 (34.6) |
| UD-Q6_K | no / no | no / no | 5.80 | 6.01 | 20.5 (42.3) |
| UD-Q6_K_XL | no / no | no / no | 5.80 | 6.01 | 21.8 (43.6) |
| Q8_0 | no / no | no / no | 5.78 | 6.03 | 29.6 (51.4) |
| UD-Q8_K_XL | no / no | no / no | 7.32 | 4.49 | 31.9 (53.7) |
| BF16 | no / no | no / no | 7.97 | 3.84 | 63.2 (104.2) |

### AMD Radeon 8065S (HIP gfx1151, 192 GB unified)

Every quant needs at least 21.27 GB on disk (UD-IQ1_S: part 1 and the IQ4_NL table), so **none fits the 10 GB rule**.
The memory below is everything resident: weights, table, 128k F16 cache and working memory.

| Quant | Disk (part 1 + table) | Unified memory at 128k F16, MTP on (table resident) | Fits ~50 GB beside the dashboard |
| --- | ---: | ---: | --- |
| UD-IQ1_S | 21.27 | 26.2 | yes |
| UD-IQ1_M | 22.35 | 27.2 | yes |
| UD-IQ2_XXS | 23.40 | 28.3 | yes |
| UD-IQ2_XS | 24.47 | 29.4 | yes |
| UD-IQ2_S | 25.54 | 30.4 | yes |
| UD-IQ2_M | 26.61 | 31.5 | yes |
| UD-Q2_K_XL | 27.68 | 32.6 | yes |
| UD-IQ3_XXS | 28.74 | 33.6 | yes |
| UD-IQ3_S | 29.81 | 34.7 | yes |
| UD-Q3_K_XL | 30.88 | 35.8 | yes |
| UD-IQ4_XS | 32.04 | 36.9 | yes |
| UD-IQ4_NL | 33.10 | 38.0 | yes |
| UD-Q4_K_S | 34.18 | 39.1 | yes |
| UD-Q4_K_M | 35.18 | 40.1 | yes |
| UD-Q4_K_XL | 36.24 | 41.1 | yes |
| UD-Q5_K_S | 41.26 | 46.2 | yes |
| UD-Q5_K_M | 42.38 | 47.3 | yes |
| UD-Q5_K_XL | 43.20 | 48.1 | yes |
| UD-Q6_K | 50.95 | 55.8 | no |
| UD-Q6_K_XL | 52.21 | 57.1 | no |
| Q8_0 | 59.99 | 64.9 | no |
| UD-Q8_K_XL | 62.29 | 67.2 | no |
| BF16 | 112.81 | 117.7 | no |

### Default quant per PC (proposal)

The rule:
- **All in:** the largest quant, BF16 aside, whose need at 128k with an F16 cache and MTP on leaves at least 2 GB of
  the budget free. The 2 GB is for the GPU backends' own work buffers, which were not measured.
- **Otherwise the experts are split:** UD-Q4_K_XL, the L-tier quant, when its host part fits the free RAM.
- **Disk:** the download must fit the PC's disk rule too.
- **BF16** is the reference for golden runs, never a default.

| PC | Default | Need at 128k F16, MTP on | Other choices |
| --- | --- | --- | --- |
| 3x V100 host, 1 × V100 | UD-Q4_K_XL | 29.3 of 32.2 GB (2.9 free); 262k needs a Q8_0 cache (29.6) | UD-Q5_K_S leaves 1.96 GB and UD-Q5_K_M 0.65 GB; UD-Q4_K_M and smaller hold 262k with an F16 cache |
| 3x V100 host, 2 × V100 | UD-Q8_K_XL | 44.9 of 64.4 GB; 48.6 at 262k F16, 59.9 at 1M Q8_0 | Q8_0, the same experts with Q8_0 dense weights: 46.3 at 262k F16, 57.6 at 1M Q8_0. UD-Q6_K_XL holds 1M F16 (63.7) |
| 3x V100 host, 3 × V100 | UD-Q8_K_XL | 44.9 of 96.6 GB; 73.8 at 1M F16, the file's `context_length` | BF16, for golden runs: 75.7 at 128k F16, 79.5 at 262k F16, 90.8 at 1M Q8_0 |
| AMD Radeon 8065S APU | none while the disk rule holds | - | With the owner's OK to use most of the ~26 GB free: UD-IQ2_XXS (23.40 GB on disk, 28.3 GB of memory). Without the disk limit: UD-Q5_K_M (47.3 GB beside the dashboard). With the dashboard stopped as well: up to BF16 (117.7 GB) |
| Intel Arc B580 host | UD-Q4_K_XL, experts split | GPU 5.66 GB with 6.15 GB of experts (28% of them); host 16.1 GB, plus up to 11.5 GB of table page cache | Faster, with more experts in VRAM: UD-IQ3_XXS (43%, host 8.6 GB) or UD-IQ2_XXS (70%, host 3.2 GB). Step 9's bench decides |

The disk sizes behind these choices:
- UD-Q8_K_XL is a 62.29 GB download, and UD-Q4_K_XL 36.24 GB.
- The 3x V100 host keeps 40 to 60 GB free, so the setup checks `df` before choosing.
- On the AMD Radeon 8065S APU host, UD-IQ2_XXS would leave about 2.6 GB free.
- UD-IQ1_S and UD-IQ1_M are smaller still, but run their experts on the CPU (gap 4).

## 10. Tiers (proposal)

Maya's tiers go by the routed experts' bits: XS about 1.6-1.7, S about 2-2.5, M about 3-3.5, L about 4 and more
(`tools/maya_quants.py`). Each quant goes to the nearest range, so the boundaries are the midpoints 1.85, 2.75 and
3.75:

| Tier | Quants (routed-expert bits) | One per tier, if the setup shows one |
| --- | --- | --- |
| XS | UD-IQ1_S (1.84) | UD-IQ1_S |
| S | UD-IQ1_M (2.10), UD-IQ2_XXS (2.31), UD-IQ2_XS (2.53) | UD-IQ2_XXS |
| M | UD-IQ2_S (2.85), UD-IQ2_M (3.10), UD-Q2_K_XL (3.30), UD-IQ3_XXS (3.52) | UD-Q2_K_XL |
| L | UD-IQ3_S (3.85), UD-Q3_K_XL (4.01), UD-IQ4_XS (4.33), UD-IQ4_NL (4.53), UD-Q4_K_S (4.80), UD-Q4_K_M (5.00), UD-Q4_K_XL (5.31) | UD-Q4_K_XL |
| none | UD-Q5_K_S (5.48), UD-Q5_K_M (5.85), UD-Q5_K_XL (6.00), UD-Q6_K (6.28), UD-Q6_K_XL (6.56), Q8_0 (8.50), UD-Q8_K_XL (8.50), BF16 (16.00) | shown by unsloth's name |

How the representatives were chosen:
- S and M: the quant nearest the middle of the range (2.25 and 3.25).
- L: UD-Q4_K_XL, the 1 × V100 default.

Three quants sit close to a boundary:
- UD-IQ1_S (1.84) is 0.01 under XS/S.
- UD-IQ2_S (2.85) is 0.10 past S/M.
- UD-IQ3_S (3.85) is 0.10 past M/L; by name it is a 3-bit quant.

L is open above. The proposal keeps it for the 4-bit family up to UD-Q4_K_XL.
- The 5-, 6-, 8- and 16-bit quants have no tier and are shown by unsloth's names. `tools/maya_quants.py`'s `OTHERS`
  shows DeepSeek's UD-Q8_K_XL the same way.
- These are unsloth's files, not Maya quants, so none of them is named "Maya-<tier>".

## 11. What Step 7 needs

1. **Ids.**
   - The key of a quant is its folder in lower case: `ud-iq1_s` ... `ud-q8_k_xl`, `q8_0`, `bf16`. These are the
     manifest's `key` values.
   - Setup ids: `qwen4-35b-a3b-<key>`, with `qwen4-<key>` as an alias. The model alone (`qwen4-35b-a3b`, `qwen4`)
     means the PC's default.
   - `--qwen4moe-quant <key>` also takes the folder's name in any case.
   - Configs `maya-qwen4-<key>.json` (plan 3B), with `installer.family` `qwen4moe`.
   - On screen: "Qwen4-35B-A3B · unsloth UD-Q4_K_XL", in the style of `OTHERS`.
2. **The default per PC.**
   - The rule of section 9, computed by the setup from the manifest's `vram_gb`, `dense_gb`, `bytes` and `cache`.
   - The free disk and RAM come from the PC.
3. **The table and the engram swap.**
   - Default: the quant's own last part.
   - Alternatives: the four engram files. A more precise table for the IQ4_NL quants costs disk and page cache, not
     VRAM.
   - Download the trunk parts and one table, never two.
   - Keep one copy per sha256 and hard-link it into the other folders (gap 13). The 15 IQ4_NL quants share one
     11.52 GB part.
   - Offering the swap needs an extra-table option in the engine first (gap 1), like llama.cpp's `--ple`.
   - Until then, the setup can stamp an engram file as the last part, as `set_split.py` does:
     - check the engram file's sha256 before stamping;
     - its two u16 writes leave `split.tensors.count` at 882, a field llama.cpp ignores in a later part.
   - Never pick a table automatically (gap 3).
4. **MTP.**
   - Default: the quant's own blk.40, with `--drafting auto`.
   - The `MTP/` file is not offered until the engine takes a draft file (gap 2). It is then worth offering for the
     quants whose block is below Q8_0: UD-IQ1_S to UD-Q5_K_XL.
   - Its cost:
     - 2.01 GB of disk;
     - its blk.40 and `output` (1.46 GB) need VRAM in place of the quant's own block: 0.75 to 0.97 GB more;
     - its `token_embd` (0.54 GB) stays on the host.
   - llama.cpp with `-md` still loads the target's own block as well (REAL_FILES.md 10.4).
5. **mmproj.**
   - The `vision` entry: `mmproj-BF16.gguf` by default (0.90 GB), with F16 as the alternative.
   - One file serves all quants.
   - It waits for the engine's mmproj loader (gap 11).
6. **Licence.**
   - Apache 2.0, in `LICENSE.qwen4`: the repo's `LICENSE`, unchanged but for line endings.
   - The README's model table and credits name it, as for the other models.
   - A setup test checks that the file is there, as `tools/test_setup_qwen.py` does for `LICENSE.qwen-community-1.0`.
7. **Where the manifest lives.**
   - `tools/qwen4/download.json`, as plan 8.1 names it, with the setup's `"files"` {path: [size, sha256]} map
     (paths with their folder); the per-quant sections are extra keys.
