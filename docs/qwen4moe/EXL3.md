# Project Maya - qwen4moe

**EXL3.md - EXL3 models in maya-qwen4moe.** An EXL3 quant of Qwen4-35B-A3B (exllamav3's format: a folder of
safetensors) is read as the qwen4exp GGUF it stands for, and its trellis matrices are multiplied on the CPU and the
GPU without being converted. The format is [exllamav3](https://github.com/turboderp-org/exllamav3)'s (MIT, Copyright
(c) 2025 turboderp); this page states it in our words, and the code under `src/qwen4moe` is written for this engine.
The oracle is exllamav3 itself: `ref/exllamav3-qwen4/make_exl3_goldens.py` writes the goldens
`tests/qwen4moe/test_exl3.cpp` checks.

Code: `src/qwen4moe/q4_exl3.h` (the format on the CPU), `q4_exl3_load.cpp` (the folder as a GGUF),
`gpu/q4k_exl3.h` and `gpu/q4g_exl3.cu` (the GPU product). Tests: `tests/qwen4moe/test_exl3.cpp`,
`tests/qwen4moe/gpu/test_exl3.cpp`.

## 1. The folder

`--model <folder>` (or its `config.json`) is an EXL3 model when `config.json` has `quantization_config.quant_method`
`"exl3"`. The engine reads `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` when there is
one, and every `*.safetensors` file of the folder: the model's shards and the n-gram table's own file
(`ngram_embedding.safetensors`). A folder takes no other files: no `--ple`, no MTP file (its MTP block is in the
shards); `--mmproj` still gives the picture tower, as with a GGUF.

An EXL3 linear layer of `n_in` inputs and `n_out` outputs (both multiples of 128) is four tensors under its prefix:

| Tensor | Type | Shape | |
| --- | --- | --- | --- |
| `.trellis` | I16 | `[n_in/16, n_out/16, 16K]` | the tiles, `K` bits a weight (1 to 8) |
| `.suh` | F16 | `[n_in]` | the input side's signs and scales |
| `.svh` | F16 | `[n_out]` | the output side's |
| `.mul1` or `.mcg` | I32 | `[]` | the codebook's marker (none: 3INST) |

Half-integer bitrates (a trellis of `16K + 8` words) and packed sign vectors (`.su` / `.sv`) are exllamav3's too; this
reader refuses them with a message (the Qwen4 quants use neither).

## 2. A tile

Tile `(ki, ni)` holds the 256 weights of inputs `16 ki .. 16 ki + 15` and outputs `16 ni .. 16 ni + 15`, as `16K`
16-bit words. Read them as `8K` 32-bit words, each the little-endian pair of two file words (word `2i` low, `2i + 1`
high); the tile is then a circular stream of `256K` bits, read most significant bit first, word 0 first.

- **Position `t`** (0 .. 255) of the stream has a 16-bit state: the 16 bits that end, exclusive, at bit `(t + 1) K`
  of the circular stream (so a state shares `16 - K` bits with the one before).
- **The value** of position `t` is the codebook's entry for its state (3).
- **Where it goes**: position `t` is element `perm[t]` of the tile, row-major (`row = input, column = output`). With
  `l = t / 8` and `r0 = 2 (l mod 4)`, `c = l / 4`, the eight positions `8 l .. 8 l + 7` are rows
  `r0, r0 + 1, r0 + 8, r0 + 9` of column `c`, then the same rows of column `c + 8`.

The matrix of decoded values is `Wq [n_in][n_out]`. Tile `(ki, ni)` starts at word `(ki * n_out/16 + ni) * 16K`.

## 3. The codebooks

A state `s` (16 bits) gives an FP16 value. All arithmetic on `uint32` wraps.

- **MUL1** (`.mul1`): `x = s * 0x83DCD12D`; `b` = the sum of the four bytes of `x` (0 .. 1020); the value is
  `(1024 + b) * h(0x1EEE) + h(0xC931)` rounded once to FP16 (`h` reads an FP16 bit pattern: 0.006771... and
  -10.39...). The product and the sum are exact in FP32, so FP32 arithmetic then one rounding gives the device's FP16
  fused multiply-add. Values lie in about [-10.4, 3.5].
- **MCG** (`.mcg`): `x = s * 0xCBAC1FED`, then `x = (x & 0x8FFF8FFF) ^ 0x3B603B60`; the value is the FP16 sum of the
  two FP16 halves of `x` (low and high 16 bits).
- **3INST** (no marker): as MCG with `x = s * 89226354 + 64248484`.

## 4. A linear layer

    y = H( H(x * suh) . Wq ) * svh

`H` is the orthonormal Walsh-Hadamard transform of 128 points in Sylvester's order (`H[i][j] = (-1)^popcount(i & j) /
sqrt(128)`), applied to each block of 128 values: on the input after the `suh` scaling, on the output before `svh`.
In GGUF terms the weight row `o`, input `i` is `W[i][o]` of `W = diag(suh) H Wq H diag(svh)`.

The engine's order: `x * suh` in FP32, the transform's butterflies (strides 1, 2, .. 64) then the scale; the products
`Wq . xh` in FP32; the output transform; `* svh` last. The CPU and the GPU add the products in different orders (the
GPU's is fixed: any lane width gives the same bits, and a run gives the same bits as the one before).

## 5. The n-gram table

`ngram_embedding.safetensors` (`__metadata__.format` `exl3_ngram_trellis`, version 1) holds the PLE layer's table as
rings of `dim` values (`dim = (words - 1) * 16 / K`, 128 for Qwen4) with K 4 and the MUL1 codebook, in shards
`shard_0 .. shard_N` of `shard_rows` rows each, and the hash constants (`layer_multipliers`, `head_offsets`,
`head_vocab_sizes`, I64) and `head_bias` (F16 `[heads][dim]`).

A row is `1 + dim * K / 16` words: word 0 is the row's FP16 scale; the others are a `dim * K`-bit ring, read as
little-endian 16-bit words: bits `[i K, (i + 1) K)` are the symbol of position `i`. The state of position `i` is the
symbols of positions `i, i - 1, i - 2, ..` (modulo `dim`) stacked from bit 0 up, its low 16 bits. The value is
`codebook(state) * scale + head_bias[head][i]`, with `head` the head whose rows (`head_offsets`) hold the row. The
reader takes the table in place when the shards lie back to back in index order (the real file's do).

## 6. The folder as a GGUF

`gguf_model_file::open_exl3` builds the metadata llama.cpp's converter writes for the same model
(`ref/llama.cpp-qwen4/conversion/qwen4exp.py`, `qwen.py`), from `config.json` (its `text_config`): the qwen4exp
keys (block count = layers + MTP layers, the recurrent layers from `layer_types`, rope dimensions = head_dim *
partial_rotary_factor, compress ratios, indexer, hyper-connections, PLE layers from the 1-based `ple_layer_ids`, the
PLE end-of-sequence id = the last of `eos_token_id`, the image token, the hash constants from the table's own
tensors) and the tokenizer's (`tokenizer.json`'s vocabulary and added tokens, `[PADn]` for the ids it lacks, control
for added tokens that are special or look special, the end and padding ids from `tokenizer_config.json`, the chat
template). The tensors keep the GGUF's names and layouts:

| GGUF | From the folder | |
| --- | --- | --- |
| `token_embd` | `embed_tokens` | in place (BF16) |
| `output` | `lm_head` | EXL3 (K 8 in the Qwen4 quant) |
| `output_hc_norm`, `_down`, `_up` | `hyper_connection_mixer.*` | norm + 1 (F32); the others in place |
| `blk.N.hc_{attn,ffn}_norm` | `{attn,mlp}_hyper_connection.hc_norm` | + 1 (F32) |
| `blk.N.hc_{attn,ffn}_up`, `_down`, `_inject` | `input_mix_weight_up`, `_down`, `block_inject_weight` | in place (the separate form, not `down_inject`) |
| `blk.N.attn_q`, `_k`, `_v`, `_output` | `self_attn.{q,k,v,o}_proj` | EXL3 |
| `blk.N.attn_{q,k}_norm` | `self_attn.{q,k}_norm` | + 1 |
| `blk.N.indexer.q_proj`, `.k_proj` | `indexer.index_qk_proj` outputs 0 .. 511, 512 .. 639 | EXL3, split by output blocks |
| `blk.N.indexer.{q,k}_norm` | `indexer.{q,k}_layernorm` | + 1 |
| `blk.N.attn_qkv` | `linear_attn.in_proj_qkv` | EXL3, the value heads reordered |
| `blk.N.attn_gate` | `linear_attn.in_proj_z` | EXL3, reordered |
| `blk.N.ssm_beta`, `ssm_alpha` | `in_proj_b`, `in_proj_a` | rows reordered (F32) |
| `blk.N.ssm_a` | `A_log` | `-exp(A_log)` in FP32, reordered |
| `blk.N.ssm_dt.bias` | `dt_bias` | reordered |
| `blk.N.ssm_conv1d` | `conv1d` | squeezed, value channels reordered |
| `blk.N.ssm_norm` | `linear_attn.norm` | (no + 1) |
| `blk.N.ssm_out` | `linear_attn.out_proj` | EXL3, inputs reordered |
| `blk.N.ffn_gate_inp`, `_inp_shexp` | `mlp.gate`, `mlp.shared_expert_gate` | in place |
| `blk.N.ffn_{gate,up,down}_shexp` | `mlp.shared_expert.*` | EXL3 |
| `blk.N.ffn_{gate,up,down}_exps` | `mlp.experts.E.*` | EXL3, the experts stacked in RAM |
| `blk.N.ple_key`, `ple_value`, `ple_conv1d` | `ple.key_proj`, `.value_proj`, `.conv1d` | in place |
| `blk.N.ple_norm_{key,query,conv}` | `ple.norm_*` | + 1 |
| `per_layer_token_embd` | `ngram_embedding` shards | the rings (5), in place |
| `blk.40.*` (the MTP block) | `mtp.layers.0.*` | as a full-attention layer |
| `blk.40.nextn.enorm`, `.hnorm` | `mtp.pre_fc_norm_embedding`, `_hidden` | + 1 |
| `blk.40.nextn.hc_head_*` | `mtp.hyper_connection_mixer.*` | as `output_hc_*` |
| `blk.40.nextn.eh_proj_embd`, `_hidden` | `mtp.fc_embedding`, `mtp.fc_hidden` | EXL3: `eh_proj([e ; h]) = fc_embedding(e) + fc_hidden(h)` |

**Reorders of EXL3 matrices.** The converter reorders the gated DeltaNet's value heads from grouped by key head to
tiled (`new head j * n_k + k = old head k * r + j`, `r = n_v / n_k`): rows of `in_proj_qkv`'s value part and of
`in_proj_z`, inputs of `out_proj`. A value head is 128 values, one Hadamard block, and so is each half of the
indexer's split: the reader moves whole 128-blocks (8 tiles each way, with their `suh` / `svh` segments), and the
moved matrix computes exactly what the reordered one would.

**`eh_proj`** cannot be one EXL3 matrix (its halves have different `svh`), so the MTP block carries two:
`q4_model.h` `nextn_eh_proj_embd` / `_hidden`, used when `nextn_eh_proj` is absent (the CPU reference and the GPU:
two products and an add).

## 7. On the GPU

- **The product** (`gpu/q4k_exl3.h`): the input transform of up to 8 columns into a scratch buffer, then a work-group
  of 256 per 128 outputs and slice of the inputs. Each step the work-group reads two tile rows of its 8 tile columns
  (contiguous in the trellis) into group memory with coalesced loads, and its 16-lane groups decode whole tiles (lane L the runs of positions
  `8 L ..` and `8 (L + 16) ..`, four rows and four columns), sum each column over its four lanes, and the work-group
  adds its two groups per tile column. One slice: the output transform, `svh` and the epilogue in group memory. More
  slices (about four work-groups a compute unit, at least 8 tiles a slice): each slice's sums to a buffer, then
  `q4k_exl3_out` adds them in slice order and finishes. A kernel per bitrate; a lane works out its runs' bit
  positions once. The epilogues and the column gather are the GEMV's (`q4k_mm_store`).
- **Weights**: the trellis is the tensor the expert tiers place (VRAM, RAM, drive), one expert's trellis an expert's
  bytes; `suh` / `svh` are small device tensors of the plan, always resident, stepped per expert.
- **The n-gram table** stays on the host as for a GGUF; its rows are decoded there (`exl3_ring_row`).

## 8. Checks

- Tiles bit for bit exllamav3's reconstruct (real K 4 and K 8 MUL1 tiles; random MCG and 3INST); ring rows float
  for float `ngram_codec.dequant_rows`; a whole matrix within exllamav3's own FP16 roundings (test_exl3).
- The map: every unquantized tensor equal to unsloth's UD-Q4_K_M GGUF's (the converter's F32 values), every EXL3
  matrix within its 4-bit noise of the GGUF's Q8_0 copy (7-8 % relative RMS; without the reorders 107-137 %).
- The real quant, a 53-token coding prompt, first token: the CPU reference has exllamav3's top two (a near tie,
  swapped), KL 0.049 against exllamav3's FP16 run; the GPU (RTX 5060 Ti, Q8 KV) against the CPU reference KL 0.0012.
- `--kld` over 1,020 positions (4 chunks of 512 tokens of code and prose) against exllamav3's logits of the same
  quant: the CPU reference mean KL 0.0210 (median 0.0053), perplexity 5.496 to exllamav3's 5.497; the GPU with F16 KV
  0.0212 (5.484). The GPU against the CPU reference: F16 KV mean KL 0.0046 (median 0.0007, top token 97.4 % the
  same); Q8 KV 0.012.
- Speed, a 53-token coding prompt and 32 tokens (Q8 KV): on one RTX 5060 Ti 16 GB (8367 routed experts in VRAM, 1873
  in RAM) decode 32 tokens/s, the prompt in 0.55 s; on two (`--gpus 0,1`) the layers split (design 6.1: layers 0-19
  on the first card, 20-39 and the head on the second, 8.5 and 8.9 GB, every expert in VRAM) 61 tokens/s and 0.31 s,
  the same logits as one card. unsloth's UD-Q4_K_M on one card: 8.9 tokens/s, 2.1 s (its larger files leave 3750
  experts in RAM). The CPU reference (AVX-512 lane): about 4.8 tokens/s, the prompt in 4.8 s, the GGUF path's speed.
- Serve, 256 tokens on the two cards: code 58.2 tokens/s, 70.2 with MTP drafting (`--drafting mtp`, the same
  tokens); prose 58.2 and 60.6. exllamav3 (v1.7.0, its layer split; tensor parallel is slower on these cards without
  peer access, 94.1): 104.9 and 123.8 on code (one draft), 101.2 and 105.2 on prose. The head drafts while its drafts
  pay for their cost (`spec_adapt`, PROTOCOL.md): mostly one or two a round here, as a rejected draft costs a replay
  of the round's kept inputs.
- Several GPUs: the layer split when every weight fits the cards' VRAM together (`MAYA_Q4_NO_SPLIT=1`: off); else the
  first card holds every layer and the others the routed experts it has no room for (helper GPUs,
  `MAYA_Q4_NO_HELPER=1`: off).
