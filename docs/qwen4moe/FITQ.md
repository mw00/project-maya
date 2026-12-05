# Project Maya - qwen4moe

**FITQ.md - FITQ models in maya-qwen4moe.** A FITQ quant of Qwen4-35B-A3B (a folder with one `.fitq` file) is read as
the qwen4exp GGUF it stands for, and its trellis and 8-bit matrices are multiplied on the CPU and the GPU in place,
without being converted. The format is Morrowmake's [FITQ](https://github.com/Morrowmake/fitq), snapshot 1.0
(FORMAT.md, CC BY 4.0; its reference decoder Apache-2.0). This page states what the engine does with it in our words;
the code under `src/qwen4moe` is written for this engine, its decode loop follows the reference decoder (FORMAT.md
6.6), and the format's test vectors are in `tests/qwen4moe/fitq_vectors.txt` (CC BY 4.0, Morrowmake).

Code: `src/qwen4moe/q4_fitq.h`, `q4_fitq.cpp` (the format on the CPU), `q4_fitq_load.cpp` (the folder as a GGUF),
`gpu/q4k_fitq.h` and `gpu/q4g_fitq.cu` (the GPU products). Tests: `tests/qwen4moe/test_fitq.cpp`,
`tests/qwen4moe/gpu/test_fitq.cpp`. The quant this was built and measured with:
[needmorevramog/Qwen4-35B-A3B-FITQ-4.0bpw](https://huggingface.co/needmorevramog/Qwen4-35B-A3B-FITQ-4.0bpw) (30.2 GB:
17.5 GB of matrices, the 10.6 GB n-gram table at 4 bits, 1.1 GB of BF16 tensors kept exact).

## 1. The folder

`--model <folder>` (or its `.fitq` file, or its `config.json`) is a FITQ model when the folder holds exactly one
`*.fitq` file; two are refused as ambiguous (FORMAT.md 2). The engine reads the `.fitq` file, `config.json` (the model's
hyperparameters, as for an EXL3 folder), `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`. A folder
takes no `--ple` (the n-gram table is in the `.fitq` file) and no MTP file (the MTP block is in it too); `--mmproj`
still gives the picture tower, as with a GGUF.

The container is checked as the format says a reader must (FORMAT.md 3, 11.1): the magic and version, the header's
padding, the header's sha256 signature (the header with the signature's digits zeroed), every part inside the file and
the parts ending at its end, every record's code constants, a unit exact in fp32, part sizes that match the record's
shape and code, and sign records of the right length. The header (15.6 MB for the 4.0 bpw quant) parses in 0.2 s; the
data is mapped, not read.

## 2. What a record becomes

Every matrix is stored rotated, `W~ = V W U^T`, so `W x = R_out^-1(W~ . R_in(x))` with `R(x) = had_b(sigma . x)`: an
orthonormal Walsh-Hadamard transform of each block of `b` values (Sylvester order) after the stored signs, `R^-1(y) =
sigma . had_b(y)` (FORMAT.md 7). The engine keeps `W~` as stored and applies the two transforms around the product.

| Kind (FORMAT.md 5) | In the GGUF view | Product |
| --- | --- | --- |
| `packed` (t2 .. t6) | type `T_FITQ` (`0x120`): `ne[0]` inputs, `ne[1]` outputs, `ne[2]` slices; the tensor's side data (`gguf_tensor::fq`) holds the records | decoded on the fly, 16 x 16 tiles, value `(q - c) * unit * s_row` |
| `plain8` | `T_FITQ` | bytes `u`, value `(u - 128) * s_row` |
| `int8row` (the token embedding) | Q8_0, converted once at load: each 32 values one block, the row's fp16 scale as the block's | exact: the same values |
| `packedrow` (the n-gram table) | `T_FITQ_TABLE` (`0x121`) named `per_layer_token_embd.weight`, its 128 shards numbered in index order | one row decoded when the PLE step asks for it |
| `exact` | its own type (BF16, F32, I64), as stored | the engine's own kernels |
| `signs` | kept beside the matrix they belong to | |

Routed experts are one record each (`ne[2]` = 256 slices), each with its own code (the 4.0 bpw quant mixes t3 to t6
per expert); `gate_up` shares one input sign vector across the layer's experts, `down` has one per expert. A record's
parts lie in one span of the file (`fitq_mat::span`), which is what the expert tiers place: a VRAM slot, the RAM tier
or the drive ring take the span whole.

The map from the checkpoint's names to the qwen4exp GGUF's follows the same rules as the EXL3 reader's (the value-head
order of the linear-attention layers: `in_proj_qkv`'s V rows, `in_proj_z`, `in_proj_a` / `in_proj_b`, `A_log`,
`dt_bias` and the conv taps reordered, `out_proj` read through an input permutation; the indexer's `index_qk_proj` as
two row blocks; norms `+1`; `ssm_a = -exp(A_log)` in fp32). FITQ adds two things:

- **Row blocks instead of copies.** A GGUF tensor that is a reordering of a FITQ matrix's rows stays the stored matrix
  with a map: view row block `b` (128 rows: whole output rotation blocks) is stored block `rows_map[b]`. A reordering
  of the inputs is an input permutation `in_perm` applied before the input transform. Nothing is rewritten.
- **The MTP block's `eh_proj` in two halves.** The checkpoint stores `fc_embedding` and `fc_hidden` as two matrices;
  they become `nextn.eh_proj_embd` and `nextn.eh_proj_hidden`, whose outputs add (as the EXL3 reader's).

The PLE layer's constants (`layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`) come from the
exact I64 records of the same names.

## 3. The CPU product

`fitq_matmul_parts`: the input transform once per column (permutation, signs, Hadamard of `rot_in`), then each band of
16 stored rows decodes its tiles and accumulates `(q - c) . x~` in FP32 (the bands in parallel on the pool), then
`unit * s_row`, the output Hadamard of `rot_out` and the output signs, then the view's row map. `fitq_decode_ring`
reproduces every vector of FORMAT.md 6.8 bit for bit; `fitq_matmul` matches the format's arithmetic computed in double
to 7.4e-7 of max |y| (`tests/qwen4moe/test_fitq.cpp`).

## 4. The GPU products (`gpu/q4k_fitq.h`)

- **Input transform** (`q4k_fitq_in`): each column's segment of `max(rot_in, 256)` inputs permuted, signed and
  transformed in group memory (`rot_in` up to 4096: `out_proj` and `o_proj` take 4096).
- **GEMV, T <= 8** (`q4k_fitq_mm`): a work-group of 256 lanes owns 128 stored rows; 16 groups of 16 lanes, a lane one
  stored row of a band, decoding its four steps of each tile (FORMAT.md 6.1: step `t` gives row `t >> 2`, columns
  `4 (t & 3) .. + 3`). Each 256-input chunk's tiles (plain8: rows) are first read into group memory with consecutive
  loads, so an expert in pinned RAM crosses PCIe in whole runs. Large inputs are split over `ks` slices whose sums are
  added in slice order (`q4k_fitq_out`). The finish: `unit * s_row`, the output Hadamard, the signs, then the GEMV's
  epilogue at the view row (`q4k_mm_store`).
- **GEMM, T > 8** (`q4k_fitq_gemm`): tiles of 64 view rows x 64 columns on the matrix units (WMMA 16x16x16, sm_70
  and later; an FP32 body elsewhere and in the emulation). `q - ci` (`ci` the integer part of the code's centre) is
  exact in F16; each column is scaled by a power of two (its largest value to at most 2^14) and staged as two F16
  parts, `hi` and what F16 left of it; the two products add, the centre's fraction comes off with the column's sum.
  The result matches FP32 to 7e-7 of max |y| (`tests/qwen4moe/gpu/test_fitq.cpp`). Staging `q` and one F16 part was
  measurably worse (KLD against BF16 0.0630 instead of 0.0618 on the check below) and was replaced.
- **Grouped expert product**: a layer's routed experts run as one launch per projection over tiles of one expert's
  columns, each with its expert's code and unit from the descriptor's device arrays. Tiles of up to 64 columns on the
  matrix units (`q4k_fitq_ggemm`, `q4k_fitq_gout`) when the experts average 16 columns or more; otherwise tiles of up
  to 8 through the GEMV above (`q4k_fitq_item`: grid z picks the tile, its code chosen at run time), as in decode.

Not built yet: FITQ on the SYCL backend (the kernels are CUDA / HIP's), and a CUDA graph of the decode step (the
engine has none for any format yet).

## 5. Tiers, KV and several GPUs

FITQ experts always take per-expert slots and a table (their records have their own sizes); everything the GGUF
experts have works with them, with the same tokens (checked greedy on a 606-token prompt):

- **VRAM, RAM, drive.** Experts that do not fit VRAM go to the RAM tier (pinned, read in place by the GPU) and past it
  to the drive (the ring, read when picked): `MAYA_Q4_GPU_EXPERTS_RAM=0` or `50` give the same tokens as the default.
- **KV streaming** (`--kv-streaming auto|on|off`, `--kv-resident N` cells, default 16384; any weight format): the KV
  pages in pinned RAM, read in place by the GPU, and every sequence's newest N cells in VRAM - as a sequence grows its
  older pages move out (q4_kv_pages' two pools and window). A prompt step stages each attention layer's part of the
  sequence's pages in VRAM once (score and attention read it there, not every row across PCIe for every query); a
  decode step too while that part is 64 MiB or less. `auto` streams where the memory plan would put every page in
  RAM (a long context VRAM is short for: a 256K context on one 16 GB card keeps an 863 MiB window). The same tokens
  with and without it, prefix reuse and MTP drafting included; a 512-cell window at a 4K context costs the prompt
  nothing and decode about 10 %. INFO `kv_streaming`, `kv_resident`, `kv_host_gb`.
- **Expert parallel** (`--gpus 0,1`, two GPUs or more; any weight format). The layers stay on the first GPU; every
  routed expert takes a VRAM slot on one of the GPUs, each in hot order to the GPU with the fewest of its layer's experts
  that has room, so a token's experts split evenly. At an MoE layer the step gathers the input rows of the columns
  routed to the other GPU's experts, copies them over, runs that GPU's products while the first computes its own, and
  scatters the results back into the rows the combine reads: the same kernels on the same rows, the same bits as one
  GPU. INFO's description says how many experts each further GPU holds.
- **Tensor parallel** (`--tp N` with `--gpus`; GGUF and FITQ, EXL3 by rows only). The heads split: of every
  attention layer GPU d takes query heads [d nh/N, (d+1) nh/N) and the kv heads they read; of every gated DeltaNet
  layer the key heads [d Hk/N, (d+1) Hk/N) and the value heads that read them (value head h reads key head h % Hk),
  so each GPU's part is an attention or a gated DeltaNet of 1/N of the heads with its own projections (the heads' rows
  of q / k / v, qkv / z, beta / alpha; the conv weights, dt and A of its channels and heads), its own K/V pages and its
  own recurrent state (conv window and S x S state per head). A step copies the layer's input to every GPU, each
  runs its heads, and the first gathers the heads' outputs in head order before o_proj / ssm_out: every head computed
  as on one GPU, so the same bits. The first GPU keeps the rest of the step (the QSA indexer, whose picked pools go to
  every GPU; the MTP layer; the norms and the routed experts' routing), and the output head is split by rows. KV
  streaming works the same on every GPU's pages (one window, the same page numbers, the same moves); state
  save / load, prefix reuse, restore points and copies read and write each GPU's heads in place (a record is the same
  bytes as one GPU's). A FITQ matrix's part is a record of its own: its view blocks' scales, output signs and tiles
  packed in the part's order (heads come in whole blocks of 128 rows), the input signs and permutation copied. Where
  the heads cannot split (they do not divide, an EXL3 matrix among the projections) `--tp` splits the large dense
  matrices by rows instead (the description says why); `MAYA_Q4_TP_SPLIT=rows` or `both` measures the row split
  alone or with the heads.
  On two RTX 5060 Ti without peer access (GPUs 4 and 5, the 4K-token prompt, 64 greedy tokens, the same tokens in
  every case):

  | | prompt | decode |
  | --- | --- | --- |
  | expert parallel alone (`--gpus 0,1`) | 14.3 s | 28.5 tokens/s |
  | `--tp 2`, heads (+ the output head's rows) | 12.9 s | 21.5 tokens/s |
  | `--tp 2`, heads and every large matrix's rows | 13.9 s | 19.3 tokens/s |
  | `--tp 2`, rows only (`MAYA_Q4_TP_SPLIT=rows`) | 16.4 s | 19.4 tokens/s |

  The heads split gives the fastest prompt; a decode step crosses PCIe twice per layer without peer access, so expert
  parallel alone decodes faster there. With the UD-Q4_K_XL GGUF `--tp 2` is faster both ways (a 606-token prompt 2.45
  s against 2.76 s, decode 28.9 against 26.9 tokens/s). KLD with `--tp 2`: 0.0615 (top-1 90.1 %).
- **Drafting and several conversations.** `--drafting mtp`, `mtp+lookup` (the MTP block is FITQ too) and
  `--parallel N` work as with a GGUF, with the same greedy tokens.

## 6. Checks and speed

Quality: the engine's `--kld` over 4 chunks of 1,024 WikiText-2 test tokens (2,044 scored positions) against logits
of the BF16 model (`fitq eval` capture of the original checkpoint):

| | KLD mean | top-1 same | PPL |
| --- | --- | --- | --- |
| maya-qwen4moe, FITQ 4.0 bpw, CUDA (one GPU or two) | 0.0617 | 90.3 % | 7.007 |
| fitq's own reference (A8 route) on the same positions | 0.0638 | 90.3 % | |
| BF16 | 0 | 100 % | 7.054 |

Speed, RTX 5060 Ti 16 GB cards (PCIe 3.0 x8, no peer access), greedy, a 4,022-token prompt then 128 tokens, and 128
tokens after a 64-token prompt:

| Setup | 4K prompt | Decode at 4K | Decode, short |
| --- | --- | --- | --- |
| FITQ 4.0 bpw, one GPU (2,937 experts in pinned RAM) | 18.2 s | 16.0 tokens/s | |
| FITQ 4.0 bpw, `--gpus 0,1` (every expert in VRAM) | 14.3 s | 28.5 tokens/s | 36.9 tokens/s |
| unsloth UD-Q4_K_XL GGUF, `--gpus 0,1`, `MAYA_Q4_GPU_VRAM_MIB=13000` | 28.2 s | 23.9 tokens/s | 31.5 tokens/s |

(The GGUF needs the VRAM cap: without it the backend's memory plan runs out of device memory at the start, on one GPU
or two; the FITQ quant does not.) What holds the rest is the engine's, not FITQ's: in a prompt, the canonical GEMM of
the BF16 tensors FITQ keeps exact (the router, the shared experts) and the fallback attention kernel take about 2.5 of
the first GPU's 4.3 busy seconds for 2K tokens; a decode step is bound by the host (about 3,500 launches and a routing
round trip per MoE layer; no CUDA graph yet).
