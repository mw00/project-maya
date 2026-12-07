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
[peasantsmith/Qwen4-35B-A3B-FITQ](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ) (`Qwen4-35B-A3B-FITQ-4.0bpw/`,
quantized by needmorevram; 30.2 GB: 17.5 GB of matrices, the 10.6 GB n-gram table at 4 bits, 1.1 GB of BF16 tensors kept exact).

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
- **Fast mode (`sm_80+`, default on unless `--repeatable` or `MAYA_Q4_GPU_EXACT=1`)**:
  - **FITQ IMMA A8 (`gpu/q4k_fitq_imma.h`, `q4g_fitq.cu`)**: at load time, FITQ packed/plain8 tiles are repacked once on
    GPU into `m16n8k32` `s8` tensor-core layout; inputs are fused-Hadamard-rotated and per-column/per-row `int8`
    quantized (`q4k_fitq_rot_a8_*`), then multiplied via `mma.sync.aligned.m16n8k32.s32.s8.s8.s32` for both single
    matrices (`T <= 8` GEMV and `T > 8` GEMM) and dynamically planned grouped MoE experts.
  - **Attention, dense BF16/F32, norms, GDN (`gpu/q4k_attn_fast.h`, `q4k_fast_mm.h`, `q4k_gdn_fast.h`)**: Ampere+ F16
    TC FlashAttention / FlashDecoding with coarse split-KV buckets (`ns_bkt = 32` for `<= 2048`, `64` above), dual
    `cp.async16` BF16 TC GEMM + fused `hc_up_mix`, multi-warp vectorized RMSNorm/GEMV, and BF16 TC GDN WY chunk prefill.
  - **On-device MoE & symmetric full-duplex 2-GPU TP2 (`gpu/q4k_moe_fast.h`, `q4k_tp_mailbox.h`)**: routing, tile
    planning, dynamic SwiGLU, and local partial sums run entirely on GPU with zero host round-trips; a zero-copy mapped
    pinned host mailbox with wave-pipelined full-duplex BF16 exchanges (`q4k_tp_xchg`) mirrors trunk HC/PLE/output/router
    state across both GPUs (`sym_tp2`) so only 2 full-duplex exchanges per layer run with whole-step concurrent 2-GPU
    CUDA graphs (`wg_cache_`, invalidated automatically via `scratch_gen()` on any scratch growth).
  - **MTP drafting (`seq_cut` + GPU top-10 `draft_pick`)**: speculative verify steps (`T = 2..8`) capture per-token
    intermediate GDN/PLE/`last_h` states in-pass so rejected rounds roll directly back to `len0 + keep` on device in
    ~0.14 ms without `rp_take()` or `flush_carry()` replay; `draft_p()` runs 2-stage GPU top-10 across both cards
    (80 B exchange, 160 B D2H) with bit-exact full-vocabulary tie-breaking.

Not built yet: FITQ on the SYCL backend (the kernels are CUDA / HIP's). `--repeatable` (or `MAYA_Q4_GPU_EXACT=1`)
disables all fast-mode kernels and preserves the canonical bit-exact path untouched across 1-GPU, EP, TP2, and MTP.

## 5. Tiers, KV and several GPUs

FITQ experts always take per-expert slots and a table (their records have their own sizes); everything the GGUF
experts have works with them, with the same tokens (checked greedy on a 606-token prompt):

- **VRAM, RAM, drive.** Experts that do not fit VRAM go to the RAM tier (pinned, read in place by the GPU) and past it
  to the drive (the ring, read when picked): `MAYA_Q4_GPU_EXPERTS_RAM=0` or `50` give the same tokens as the default.
  The tiers start from the expert profile (`--profile`, the one the setup names; a profile of another shape is left
  out with a note) and, with a calibration store, write what the run's routing learned beside it
  (`expert-profile[-<quant>].bin`, tools/qwen4moe_cal.py `profile_path`) for the next start.
- **The hot cache (expert streaming).** Every `--adapt-every` inputs (default 16) up to `--adapt-swaps` experts
  (default 256) move up a tier as the routing shows them hot (`q4_expert_tiers::adapt`): each expert's heat is its
  routing since the last call plus half the heat before, and per layer the lower tier's hottest swap with the upper
  tier's coldest while the gain is above one routed input, the largest gains first. RAM to VRAM: the two experts'
  bytes exchange through a device scratch, three copies queued on the compute queue (the step before reads the old
  places, the step after the new); a FITQ expert moves only into a VRAM slot it fits (its record's own size). The
  drive to RAM: after the queue drains, read from the mapped file into the colder expert's pinned place. The kernels
  read the same bytes elsewhere: the same tokens. One RTX 5060 Ti with 2,937 experts in RAM, a 4K prompt then 190
  tokens: decode 13.5 tokens/s without it, 18.0 with it (UD-Q4_K_XL GGUF, 5,242 in RAM: 6.8 to 8.9). `--no-promote`
  or `--adapt-every 0` turns it off; INFO `hot_cache`, STAT `promo` (experts moved a token).
- **KV streaming** (`--kv-streaming auto|on|off`, `--kv-resident N` cells, default 16384; any weight format): the KV
  pages in pinned RAM, read in place by the GPU, and every sequence's newest N cells in VRAM - as a sequence grows its
  older pages move out (q4_kv_pages' two pools and window). A prompt step stages each attention layer's part of the
  sequence's pages in VRAM once (score and attention read it there, not every row across PCIe for every query); a
  decode step too while that part is 64 MiB or less. `auto` streams where the memory plan would put every page in
  RAM (a long context VRAM is short for: a 256K context on one 16 GB card keeps an 863 MiB window). The same tokens
  with and without it, prefix reuse and MTP drafting included; a 512-cell window at a 4K context costs the prompt
  nothing and decode about 10 %. INFO `kv_streaming`, `kv_resident`, `kv_host_gb`. `--kv-streaming more`
  (`MAYA_Q4_KV_MORE=1`, Hy4's `HY4_KV_MORE`) streams also where the pages fit but not every routed expert does: the
  room the pages leave goes to experts. Hy4's `HY4_KV_GROW` has no counterpart: it changes the answers' last bits.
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
  every case; measured when the split was chosen, before the host-side changes below):

  | | prompt | decode |
  | --- | --- | --- |
  | expert parallel alone (`--gpus 0,1`) | 14.7 s | 22.0 tokens/s |
  | `--tp 2`, heads (+ the output head's rows) | 12.9 s | 21.5 tokens/s |
  | `--tp 2`, heads and every large matrix's rows | 13.9 s | 19.3 tokens/s |
  | `--tp 2`, rows only (`MAYA_Q4_TP_SPLIT=rows`) | 16.4 s | 19.4 tokens/s |

  With the host-side changes the heads split is the fastest both ways (section 7: 12.7 s, 23.2 tokens/s at 4K,
  41.0 short), and with the UD-Q4_K_XL GGUF too (17.4 s against 20.6 s, 21.6 against 20.5 tokens/s). A 256K context
  keeps all its K/V in VRAM over the two cards (expert parallel alone, the K/V on the first card, streams it). KLD with `--tp 2`: one GPU's, 0.061596.
- **Several GPUs sum like one.** A FITQ (and EXL3) product splits each row's sum over K in slices chosen from the
  whole matrix and the whole step, never from a device's share: a part of a split matrix chooses them for its whole
  matrix's rows (`q4_wdesc::ks_rows`), a device's grouped experts for the step's tiles over every device
  (`q4a_mm::ks_tiles`, the tile width from the step's columns and experts), and all from the first GPU's compute
  units. So one GPU, `--gpus 0,1`, `--tp 2` and KV streaming give the same bits: the same greedy tokens on the 4K
  prompt (64 tokens), the same KLD to the last digit (0.061596), and on a served conversation with MTP drafts and
  prefix reuse.
- **Decode graphs** (`--graph`; off by default). A decode step (or a draft, or a check of drafts: 8 inputs at most)
  runs in segments between the host's round trips: while a segment is open its launches (and its copies and fills
  between device memory) are recorded with their argument bytes (`q4g_seg_rec`); at the cut the segment's CUDA / HIP
  graph of an earlier step replays when the record is that step's byte for byte, is captured (and updated in place,
  `cudaGraphExecUpdate`) when the same record came twice in a row, and the work runs as recorded otherwise. The same
  kernels with the same arguments in the same order: the same tokens (checked on both GPU paths and the emulation).
  The fallback ops take the step's first cell and slot only where they read them, so 71 % of one GPU's segments
  replay. It is off by default because on two RTX 5060 Ti it is not faster (2.84 s against 2.83 s for 64 tokens at
  4K): the host keeps ahead of these GPUs, and a decode step waits on its routing round trips, not on launches.
- **The host's side of a step.** Measured on the profile of a decode step and changed, the same tokens: the step
  record goes up only where the builder wrote (`q4_step_builder::last_ranges`: a few KiB of its 8.5 MiB, 1.6 ms a
  step before), the MoE routing's tables go through pinned memory (async), copies between GPUs without peer access
  go as two async copies through pinned slots (the host no longer waits on each), and the shared expert runs before
  the further GPUs' results are waited for. Decode after a 100-token prompt on two GPUs: 33.9 to 40.5 tokens/s.
  Then, the same tokens again: the router and the shared expert's three products of the layer's input go in one
  launch, as do a stream mixer's down projection and its inject (`q4_dev_ops::mm_multi`, `q4a_mm_multi`: each
  work-group the single product's, so the same sums; checked against separate launches for every weight type), and
  the shared expert runs while the host waits for the router's rows: 40.5 to 43.5 tokens/s (`--gpus 0,1`), 44.4
  (`--tp 2`).
- **Drafting.** A draft round takes a restore point before its check and restores it when a draft is refused; the
  state block (the gated DeltaNet states, about 63 MB) went to host memory and back each round, which cost more
  than the drafts saved (MTP drafts decoded at half the plain speed). Restore points now take device slots (two a
  sequence, each head device its heads' share; the oldest moves to the host when all are held), and a draft's top
  ten come from one pass over the row instead of a sort of the vocabulary. A 256-token coding answer with `--tp 2`:
  40.2 tokens/s plain, 41.5 with MTP drafts (142 of 198 kept), the same tokens. A check step of four inputs still
  costs twice a decode step: the canonical GEMV's per-column order makes its time grow with the columns.
- **Drafting and several conversations.** `--drafting mtp`, `mtp+lookup` (the MTP block is FITQ too) and
  `--parallel N` work as with a GGUF, with the same greedy tokens.

## 6. Against the other engines

The feature table drawn up on 5 Dec 2026 from main's maya-qwen4moe (v1.2.0) against the other engines (GLM, DeepSeek,
MiniMax, Hy4, Inkling 2, Ling) - its Qwen4 column, and where the engine stands on this branch (GPU features checked on
two RTX 5060 Ti with the FITQ quant; "same tokens" means greedy tokens equal to one GPU's, or to the feature off):

| Feature (the table's row) | main's maya-qwen4moe | this branch |
| --- | --- | --- |
| Runs with no GPU at all | yes | yes (FITQ too: the CPU product, section 3) |
| Several GPUs | one card; `--gpus` ignored | `--gpus 0,1` (expert parallel) and `--tp N`, for GGUF, EXL3 and FITQ; same tokens; INFO `gpus` |
| Tensor parallel | no | `--tp N`: the heads split, each GPU its heads' K/V and state (section 5), EXL3 too (whole 128-row blocks of tiles); same bits |
| Expert parallel | no | `--gpus 0,1`: each GPU computes the routed experts it holds, prompt and decode; same bits |
| Experts over VRAM / RAM / SSD | yes, fixed at the start | yes, from the expert profile (`--profile`), the learned one written back |
| Busy experts moved into VRAM while running | no | the hot cache (`--adapt-every`, on by default): +33 % decode on one GPU, same tokens |
| Fast GPU kernels | partial | FITQ's own GEMV / GEMM / grouped kernels (section 4); the rest as main |
| CUDA graphs | no | decode graphs (`--graph`): built and exact, off by default (not faster here, section 5) |
| KV streaming (long context) | no (KV in RAM from 64K) | `--kv-streaming auto|more|on|off`, on every GPU's heads with `--tp`; same tokens |
| MTP drafting | yes; `--drafting auto` off on a GPU (the backend named "cpu") | yes; auto drafts on a GPU (the real name) |
| Prompt-lookup drafting | yes | yes |
| Trained drafter | no, by design | no (the owner's decision stands) |
| Pictures | CPU only | on the GPU backend too: `--mmproj`, the tower's rows read as embedding inputs with their M-RoPE positions (a red and a green picture named right with FITQ on one GPU and with `--tp 2`); the tower itself runs on the CPU |
| Several chats at once | yes | yes, on the GPU too (`--parallel 2`: same tokens) |
| Saved conversations, restore points | yes | yes, the heads split included (state records byte for byte one GPU's) |
| Control vectors, refusal ablation | CPU only | on the GPU too (`q4fb_steer`, the CPU's arithmetic; rows within the F32 bar of the CPU's) |
| Per-PC calibration | drafting only | drafting, and the learned expert profile beside the store |
| Mixed AMD + NVIDIA | no | no: not buildable on this PC (NVIDIA only, no ROCm); the GPU library is one vendor's a process |
| Tool calls, thinking, the three APIs | yes | yes |
| Setup and picker | GGUF quants | GGUF, EXL3 4.0 bpw and FITQ 4.0 bpw (section 1) |

`tools/qwen4/parity_map.json` (and `docs/qwen4moe/PARITY.md` made from it) carries the same rows against every
engine's flags and keys: tensor-parallel, expert-split-gpus, gpus, kv-streaming, expert-parallel, parallel,
mtp-drafting and the hot cache are done there; cuda-graphs done (off by default, the reason given); the expert tiers'
other engines' knobs and calibration stay partial or planned.

## 7. Checks and speed

Quality: the engine's `--kld` over 4 chunks of 1,024 WikiText-2 test tokens (2,044 scored positions) against logits
of the BF16 model (`fitq eval` capture of the original checkpoint):

| | KLD mean | top-1 same | PPL |
| --- | --- | --- | --- |
| maya-qwen4moe, FITQ 4.0 bpw, CUDA `--repeatable` (1-GPU, EP, TP2: identical bits) | 0.0616 | 90.07 % | 7.008 |
| maya-qwen4moe, FITQ 4.0 bpw, CUDA fast mode (`--gpus 0,1 --tp 2`) | 0.0619 | 90.31 % | 6.995 |
| maya-qwen4moe, FITQ 4.0 bpw, CUDA fast mode (1-GPU / `--gpus 0,1` EP) | 0.0625 / 0.0631 | 90.26 % / 89.92 % | 7.018 / 6.983 |
| fitq's own reference (A8 route) on the same positions | 0.0638 | 90.3 % | |
| BF16 | 0 | 100 % | 7.054 |

Speed on RTX 5060 Ti 16 GB cards (GPUs 4 & 5, PCIe 3.0 x8, no peer access), FITQ 4.0 bpw:
- One-shot (`--prompt-ids`, `-n 256 --no-stop`, cold graph capture included): 4,022-token prompt and 100-token prompt.
- Served (`--serve`, warm graph): 256-token answers (`--drafting off` and `--drafting mtp`).

| Setup | 4K prompt | Decode at 4K | Short decode (1-shot) | `--serve` warm decode |
| --- | --- | --- | --- | --- |
| FITQ 4.0 bpw, one GPU (`--gpus 0`, 2,937 experts in RAM + hot cache) | 12.54 s | 38.8 tok/s | 33.5 tok/s | |
| FITQ 4.0 bpw, `--gpus 0,1` (EP, all experts in VRAM) | 1.33 s | 83.9 tok/s | 89.4 tok/s | |
| FITQ 4.0 bpw, `--gpus 0,1 --tp 2` (symmetric TP2, `--drafting off`) | **1.157 s** (`3,475 tok/s`) | **97.5 tok/s** | **98.1 tok/s** | **106.3–107.6 tok/s** |
| FITQ 4.0 bpw, `--gpus 0,1 --tp 2` + `--drafting mtp` (default / `spec=4`) | **1.16 s** | | | **140–147 / 159.2 tok/s** |
| FITQ 4.0 bpw, `--gpus 0,1 --tp 2 --repeatable` (canonical exact) | 12.7 s | 23.2 tok/s | 45.2 tok/s | |

Under `--repeatable`, one GPU, `--gpus 0,1` EP, `--gpus 0,1 --tp 2`, and `--drafting mtp` (`spec=4` / `spec=8` with
zero-replay `seq_cut`) all produce bit-for-bit identical greedy tokens and identical KLD (`0.061596`).
