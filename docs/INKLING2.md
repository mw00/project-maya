# Running Inkling-2-Small - phase 1, the specification

What an Inkling 2 engine in Maya starts from: the model exactly, the file format it reads, a reference forward
pass every kernel is parity-tested against, and how each op maps onto what Maya's engines already have. Written
2026-11-13 against `main` c5842c5 (v1.1.57); the request is issue #974.

## 1. The model, exactly

[thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) (Apache 2.0, released
2026-11-12), `Inkling2ForConditionalGeneration`, transformers' `inkling2` (in its main from 109a7d19bf, no release
yet):

| | |
| --- | --- |
| Total / active | 594 B / ~17 B a token (dense ~4.7 B, experts ~12.2 B) |
| Layers | 48, every one MoE; 40 sliding (window 1,024) and 8 full (5, 11, .., 47) |
| Attention | GQA 48 / 8 heads of 128; **no RoPE**: a relative bias (each head's 16 states mixed into a bias by distance, out to 1,024); a sink logit a head a token; a sigmoid gate on the output; q's scaled L2 clip and k's (22.6), v's weightless RMS norm; the full layers' log scaling of q and the relative states past 128K positions |
| Short convs | 4 taps on k and v (a full layer's dynamic: static taps + per-token taps from the input), after the attention and after the MoE |
| Attention residuals | blocks of 6 layers: a learned query (a full layer's 3: q, k, v) attends over the block states and the stream |
| MoE | 384 experts, 8 a token, no shared expert, width 2,304; sigmoid router with a selection bias, the weights normalized x 8; SwiGLU with softcaps (gate 4, up 25) |
| Head | logits softcapped at 30, the first 200,058 of 201,024 rows real |
| Weights shipped | experts NVFP4 (layers 0-39: e2m1 x e4m3 per 16 x amax / 2688 per expert) and MXFP8 (40-47); the rest BF16 |
| Extras | a DSpark-style drafter (`mtp.safetensors`, or a GGUF of it; 5 layers: drafting, set up by default); a vision tower |

## 2. The file: llama.cpp's `inkling2` GGUF

The format is llama.cpp's Inkling 2 conversion (ggml-org/llama.cpp PR #32187, draft, stacked on Inkling 1's
#25731), which is what [unsloth/Inkling-2-Small-GGUF](https://huggingface.co/unsloth/Inkling-2-Small-GGUF) ships
(UD-IQ1_S 172 GB to UD-Q8_K_XL 387 GB). An engine that reads it runs unsloth's files and any of Maya's own.

`tools/inkling2_gguf.py` writes that layout from the checkpoint (its docstring has the layout in full). It was written
from the PR's conversion and checked against unsloth's files:

- `--plan --against`: its 1,260 tensors are unsloth's UD-IQ1_S's, name for name and dim for dim; every tensor it
  writes as F32 is F32 there, and the reverse; its `inkling2.*` keys are theirs, value for value.
- Every F32 tensor unsloth keeps unquantized and the shards here hold - the folded convs (sliding and full, static
  and dynamic), norms, clips' scales, relative projections, residual queries, the router and its bias, the NVFP4
  experts' scales - compared bit for bit with unsloth's bytes (fetched by range): 653 tensors, all equal.

The conventions a kernel must follow (the conversion folds them in):

- **A short conv is a plain dot product.** `w [C, taps]`, tap taps-1 the current token, the residual and the output
  scale inside: `y[t] = sum_j w[c, j] x[t - 3 + j]`. A full layer's k / v add `sum_lag dyn[t, h(c) * 4 + lag]
  x[t - lag]` with `dyn = shortconv_{k,v}_dyn @ x_in` (lag 0 the current token, already scaled).
- **An NVFP4 expert tensor has a scale beside it.** `ffn_{gate,up,down}_exps.scale` (F32, one per expert), applied
  after the dot product - to gate and up before the activation. unsloth's requantized experts (IQ1_S, IQ2_XXS,
  IQ3_XXS) keep it for layers 0-39; layers 40-47 have none (the BF16 conversion folded MXFP8's exactly).
- **An absent `.scale` is 1.0, except beside NVFP4.** The scale only carries information beside NVFP4 experts, whose
  blocks have a fixed range. A requantized expert (IQ\*, Q\*_K) can fold the amax into its blocks, and some quants do:
  `peasantsmith/Inkling-2-Small-GGUF` (IQ2_XXS-mix) has 1,140 tensors and no `.scale`, where unsloth's have 1,260
  (3 x 40 layers more). A reader takes a missing `.scale` beside a non-NVFP4 expert as 1.0 - exact for such a file -
  and refuses an NVFP4 expert without one (its values would be wrong by its amax).
- `attn_res_score` (layer l's: the query before layer l's attention; a full layer's three), `ffn_res_score`,
  `output_res_score`: the attention residuals' queries. `exp_probs_b.bias`: the router's selection bias (for the
  pick only, not the weights).
- Not in the file: the drafter and the vision tower (the PR leaves them out; unsloth ships the tower as `mmproj`).

## 3. The reference: `ref/inkling2.py`

The forward pass over any `inkling2` GGUF, op by op in float64, in ref/glm.py's conventions (weights `(out, in)` from
`ref/load.py`, which now reads NVFP4 and unsloth's IQ types through gguf-py). Each intermediate a kernel produces is
recorded under a seam name (`blk.L.k_conv`, `.q`, `.k`, `.v`, `.r`, `.attn_gated`, `.attn_out`, `.picks`,
`.ffn_out`, `.out`, `logprobs`; `--dump-dir`), so a kernel is compared a seam at a time. Its docstring states the
forward in full.

`tests/inkling2_ref_test.py` holds it to transformers end to end: a small random Inkling 2 (12 layers, 2 full,
NVFP4 and MXFP8 experts as the checkpoint stores them, BF16 dense) written as the checkpoint, converted by
`tools/inkling2_gguf.py`, read back by the reference. Over 300 tokens against a window, a relative extent of 64 and
a log-scaling floor of 100: **max |dlogp| 6.4e-6, max KL 1.6e-12, top-1 100%** - fp32's rounding in the transformers
side. Each of these breaks fails it: the dynamic conv's taps by tap instead of lag, the sink dropped, the log
scaling dropped, an expert's scale dropped, the stream not restarted at a block boundary, the residual norm's eps,
the window off by one, the selection bias in the weights.

Needs transformers' main with `inkling2` (skipped without it) and gguf-py with NVFP4 (llama.cpp's).

### 3.1 On the real model

`tests/inkling2_real_check.py`: the real Inkling-2-Small, converted by `tools/inkling2_gguf.py` (11 files, 484 GB -
unsloth's BF16 is 484.4 GB; layers 40-47's MXFP8 experts doubled into BF16), through the reference, against
transformers' own decoder layers over the original checkpoint (fp32 on one RTX 5090, a layer at a time; every
expert decoded from the checkpoint's NVFP4 / MXFP8 bits). 256 tokens of text written for the test, all 48 layers:

| | transformers, the checkpoint | ref/inkling2.py, the GGUF |
| --- | --- | --- |
| perplexity (the next token right: 61.2%) | 3.597 | 3.597 |
| max \|dlogp\| against transformers | | 4.7e-5 |
| KL against transformers, mean / max | | 2.6e-12 / 1.4e-11 |
| the same top-1 token | | 100% of positions |
| time | 230 s (GPU) | 1,899 s (CPU, float64) |

And transformers' greedy answer, the same weights, to "In two sentences: why does a short convolution before
attention help a language model?" at thinking effort `none` (32 tokens, cut by the budget):

> <|message_model|><|content_text|>A short convolution before attention helps a language model by capturing local
> patterns and nearby token relationships that attention might otherwise miss. This gives the model a stronger

## 4. What maps onto Maya's engines

| Op | In Maya | New |
| --- | --- | --- |
| Dense matrices (Q6_K / Q8_0 / BF16 in unsloth's) | every engine's mat-vec / GEMM | - |
| Experts (IQ1_S / IQ2_XXS / IQ3_XXS / IQ4_XS; NVFP4 in the BF16 file) | the expert cache and its tiers (VRAM / RAM / SSD), the IQ kernels | the per-expert scale on gate / up / down; an NVFP4 decode for the BF16 / Q8 files |
| Router: sigmoid + selection bias, normalized x 8 | GLM / DeepSeek's `exp_probs_b` routers | - |
| SwiGLU with softcaps | the expert activation | 4 tanh(g / 4) sigmoid(g) 25 tanh(u / 25) |
| Attention: GQA 6:1, sliding window, sigmoid output gate | MiniMax-M3.1's GQA + window (mm3) | the relative bias (a head's 16 states . rel_proj[:, d]), a sink logit a head a token, the L2 clips, log scaling on full layers; no RoPE |
| Short convs | - | a 4-tap causal conv (state: 3 rows a conv a layer); the full layers' dynamic taps |
| Attention residuals | - | a softmax over <= 9 normed states a token (block states kept per token: 8 x 4,608) |
| Head | softcapped logits (GLM) | the 200,058-row slice |
| Drafter | DSpark (mm3_dspark, DeepSeek's) | Inkling's own weights (`mtp.safetensors`, not in the GGUF) |

The KV cache is small: the 40 sliding layers keep 1,024 positions (~170 MB at FP16 for all of them, any context);
the 8 full layers ~32 KB a token at FP16 - 1M context is 32 GB FP16, 16 GB INT8. A sequence's other state: four
convs' last 3 inputs a layer, and each position's block states (8 x 4,608) while it is in a prompt.

## 5. Memory

unsloth's smallest (UD-IQ1_S, 172 GB) is over 128 GB of VRAM + RAM, so as Maya does for DeepSeek the experts not
in memory are read from the SSD. A ~150 GB pack in the shape of Maya's DeepSeek XS (friendly expert types, the
dense weights GPTQ'd at 5-6 bits) is the target for a 160 GB pool; unsloth's KLD (0.092 against their BF16 file,
which keeps the experts' original bits) is the bar.

## 6. Phase 2: the engine, `maya-ik2`

`src/ik2/` runs unsloth's GGUFs in place (UD-Q4_K_XL: NVFP4 experts in layers 0-39; UD-Q3_K_XL: IQ3_XXS / IQ4_XS),
CUDA on Linux, Volta (sm_70) on. Built by CMake beside the other engines (`maya-ik2`, and `ik2_kernels_test` with
`MAYA_BUILD_TESTS`); a 90 in `CMAKE_CUDA_ARCHITECTURES` builds sm_90a for the Hopper attention; `all` / `all-major`
take the compiler's list from sm_70 on. CUDA 12.x for a V100 (CUDA 13 has no sm_70).

**Kernels per architecture** (`k::arch_class()`; a fix for one class leaves the others' code as it is):

| GPU class | One token's attention | NVFP4 experts (one token) | Prompt attention | Verify window (drafting) |
| --- | --- | --- | --- | --- |
| Ampere and newer (sm_80+) | `mma.sync` m16n8k16 | `mma.sync` m16n8k16 | fused (`mma.sync`, `cp.async`; sm_90a: wgmma) | block path |
| Turing (sm_75) | Ampere's, m16n8k16 as two m16n8k8 | Ampere's, the same | cuBLAS (the fused kernel needs `cp.async` and more shared memory) | Ampere's window kernels on its `mma16816` (two `m16n8k8`): the token path's values to the bit (checked with Turing's code on an Ampere card); drafts, `--drafting auto` measures |
| Volta (sm_70) | its own: `mma.m8n8k4`, 32 keys a warp step | its own: `mma.m8n8k4` | cuBLAS; full layers from 64K keys deep its own `mma.m8n8k4` kernel (keys through shared memory, 8 queries a block; `IK2_PA70=0`: cuBLAS) | its own: the window's NVFP4 experts on `mma.m8n8k4` (`experts_block_*`'s Volta kernels - the one-token kernel's rows, steps and sums, a group's members the B columns, an expert read once), the attention a token at a time through the one-token kernel; drafts, `--drafting auto` measures (a V100: the drafter's own step costs more than a token there, so auto may keep plain decoding) |

Each class is exact within itself (the same greedy answers start after start); the classes differ from each other in
their sums' order, as different kernels do. `IK2_ARCH=70` / `75` takes an older class's kernels on a newer GPU (tests;
Turing's code only where the build has it - a `75-virtual` build).

**Where the weights sit.** The dense weights (attention, router, head: ~4.7 B) are decoded once to FP16 in VRAM. The
routed experts stay as the GGUF holds them, all of them in pinned host memory (the files are read and registered
in place, a layer at a time: 48 s from NVMe for UD-Q4_K_XL), and the GPU keeps a cache of them in what VRAM is left
(`--cache-gb`). The host needs the experts' size in RAM: ~323 GiB for UD-Q4_K_XL, ~260 GiB for UD-Q3_K_XL.

**Prompts** go through layer by layer in passes, so a pass copies each expert it misses once. The pass size comes
from GPU 0's measured room at load: 4,096 tokens, doubled to 8,192 or 16,384 while the bigger pass's scratch stays within
a ninth of that room (a 32 GB card at 256K context: 8,192, so an 8K prompt is one sweep of the experts), never past the context
(`prompt passes: N tokens` in the log; `IK2_SUP` sets it). Prompts longer than 4,096 tokens can give other last bits
in another pass size; drafting on and off, and one to three GPUs, take the same one; the next layer's likely experts are copied while this one runs, and a pass evicts its own experts first
(scan resistance) instead of flushing the cache. `IK2_WARM` fills the cache at load with the experts tokens pick
most (a profile written with `IK2_POP_OUT`). The attention is one fused kernel (relative bias, sinks, sliding window
and clips; FP16 MMA, and wgmma on Hopper).

**Decode** is bound by the PCIe link (~47 expert misses a token on the H200). `IK2_CPU=1` computes a missing
expert on the CPU when that is sooner than its copy (NVFP4 experts, AVX-512 or AVX2).

**Two GPUs** (`--gpus 2`, outside the hardware section 8 lists: with `IK2_UNSUPPORTED=1`): `IK2_EP=1` deals each layer's experts to both by how often they are picked
(`IK2_EP_SPLIT`, GPU 1's share), each GPU with its own cache and link; attention and the KV cache stay on GPU 0.
Without it the layers are split between the GPUs.

**Serving.** `--serve` speaks Maya's engine protocol (`serve/server.py`'s `StrataEngine`: `INFO`, `READY <ctx> stop`,
`GEN`, `PP`, `T`, `DONE`, `STOP`), keeps the conversation's cache for its next turn, and ends a request at
`<|content_model_end_sampling|>` and `<|endoftext|>` (`--eos` to change). The server side:

- `tools/ik2/chat_template.jinja` is thinkingmachines' own template (the GGUF carries the conversion's, which
  differs). `ChatTemplate` recognizes it (`.inkling`): the thinking level by its names (`none` .. `max`; thinking off
  is `none`, Auto its default 0.9), a past call's arguments given as a JSON string (OpenAI's form; the template
  refuses one) parsed into an object, `None` content as "". A tool result goes back under its tool's name (the template
  writes `<|message_tool|>NAME`): the adapters pass a call's `id`, a result's `tool_call_id` (Anthropic's
  `tool_use_id`) and a tool message's `name` to it, which looks the name up by the id.
- The model writes typed segments rather than tags - `<|content_thinking|>`, `<|content_text|>`, a call as
  `<|message_model|>NAME<|content_invoke_tool_json|>{"name": .., "args": {..}}<|end_message|>`.
  `InklingRewriter` turns them, as they stream, into what `OutputParser` reads (DeepSeek's and MiniMax's path).
- A required tool call (`tool_choice`) opens in its own form: a named one as
  `<|message_model|>NAME<|content_invoke_tool_json|>`. `required` (any tool) can open only `<|message_model|>`, since
  the name comes first, and the model may go on from there in words; `maya-ik2` reads `GEN ... starts=<ids>;<ids>`
  (and says so in its `INFO` line), each tool's name and the call's segment, and opens the answer with one of them:
  a token among the ones the matching names go on with, the model's pick from its logits, no drafts until one is
  whole. A later engine call of the same answer (a fair slice) goes on after it. A picture is refused in plain words
  when the config has no image encoder (section 8: pictures).
- `tools/strata_tokenizer.py` reads the tokenizer under both names unsloth's files give its pre-tokenizer (`gpt-4o`,
  `inkling`): 442 strings against the model's own `tokenizer.json`, all equal, with both files.

To run it (no setup in `maya.py` yet):

    python tools/strata_tokenizer.py --gguf Inkling-2-Small-UD-Q4_K_XL-00001-of-00009.gguf --out ik2 \
        --chat-template tools/ik2/chat_template.jinja --check
    cat > ik2.json <<EOF
    {"exe": "build/maya-ik2", "args": ["--model", "Inkling-2-Small-UD-Q4_K_XL-00001-of-00009.gguf",
     "--max-context", "65536", "--cache-gb", "200"], "tokenizer": "ik2/tokenizer", "model_name": "inkling-2-small"}
    EOF
    python serve/server.py --engine maya --config ik2.json

### Reloading CUDA kernels during development

On Linux with CUDA, build `maya-ik2` and `maya-ik2-cuda-backend`. Start the engine once with
`--kernel-watch /absolute/path/to/libmaya-ik2-cuda-backend.so`. In a server config, put the flag
and module path in `args`. The engine checks for a replacement at the next request boundary
when all slots are idle. It drains outstanding launches and rebuilds captured CUDA graphs as
needed. Weights and the KV cache stay loaded. Failed loads leave the working backend active
and the engine logs the error.

After editing a kernel, rebuild the module target and publish the new file by an atomic rename
in the directory the server watches. ABI v1 covers block projections, FP16 and FP8 attention,
IQ expert gate/up and down projections, expert fetch copies, and the decode combine and
convolution. Engine changes, persistent buffer layout changes, and a new ABI require an engine
restart. Use an uncached prompt when comparing implementations that change arithmetic.

### 6.1 Measured

UD-Q4_K_XL, KV in FP16, the experts in pinned host memory, PCIe 5:

| | H200 (141 GB) | RTX PRO 6000 (96 GB) | 2x RTX PRO 6000, `IK2_EP=1` |
| --- | --- | --- | --- |
| Expert cache | ~114 GiB | ~67 GiB | one on each GPU |
| Decode | 35-36 tok/s (`IK2_CPU=1`: 36.2) | 22 tok/s | 42 tok/s |
| A 21.8k-token prompt, fresh | 5.9 s | 7.7-8.0 s | 7.25-7.8 s |
| A 105k-token prompt | 19.3 s | | |

(Two GPUs read a prompt hardly faster: nsys shows each idle over a third of the time, waiting on its copies - the
link is busy only 61% - with the host's per-layer work between them. Decode nearly doubles.)

UD-Q3_K_XL on the H200: decode 44.6 tok/s (its experts are smaller: fewer misses, more of them cached).

Against `ref/inkling2.py` (float64) over the same GGUF, 48 tokens: layers 0-5 within 3e-4 relative, every top-1
token the same, KL mean 8.5e-4 (max 7.2e-3). With `IK2_KV=fp8` 5 of the 48 top-1 tokens differ (KL mean 8.3e-3):
Inkling's router is full of near-ties, and FP8's 1.5% in layer 0's attention output already changes 7 tokens'
experts there - so FP16 is the default.

`ik2_kernels_test` holds each kernel (attention in its forms, the convs, the attention residual, routing, the
expert decodes and their softcapped SwiGLU) to a double-precision reference on the CPU; no model needed.

What did not help (kept out): prefetching two or three layers ahead, or before the routing round trip (both crowd
the cache: a 21.8k prompt on an RTX PRO 6000 went 8.05 -> 9.7 s); predicting the next layer's experts from this
layer's input (46% precise); tensor parallel experts (`IK2_TP=1`: 42.8 vs EP's 41.3 tok/s but slower prompts; kept
as an option); the drafter (`--draft`: 2.4-2.7 tokens a step, but verifying 8 costs ~260 ms).

## 7. Next

1. Setup in `maya.py` (download, the RAM / VRAM check, the run config), as Hy4-Flash has - done for Inkling-2-Mini as
   supported (`maya.py --setup --model inkling-2-mini`: docs/MODELS.md), and for Inkling-2-Small (section 10).
2. Several requests at once; the vision tower inside the engine (pictures work through `maya-vision`: section 8).
3. A Maya quant of the experts in the shape of DeepSeek XS (section 5), for 160 GB of host memory.

## 8. Inkling-2-Mini: the looped model, whole on one 24 GB card (smaller NVIDIA cards: the rest of the experts in RAM)

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26 B, Apache 2.0) is the family's small
model with a loop in it: 24 layers of weights, of which layers 6..17 run three times - 48 layer visits a token.
Width 2304, 24 heads on 8 K / V heads (D 128), 128 experts a layer (8 a token, F 1152), a window of 1024 keys in all
layers but 5, 11, 17 and 23, the same relative bias, sinks, clips, short convs and attention residuals (block 6).

**The loop** (transformers PR #51050, llama.cpp PR #32695). Each pass of the core starts again from the stream and
the block states the core was first given. A pass after the first reads the pass before it through four messages a
layer - for q, k, v and the MoE - each an attention residual over the earlier pass's block states and its final
stream (`loop_res_query`, `loop_kv_res_query`), let into the layer's input by a gate of rank 64:
`(1 - tanh(F g)) x + tanh(G g) m`, `g = D [rms(x); rms(m)]`. The weights are a layer's; the KV cache and the conv
histories are a visit's. `ref/inkling2.py` and `maya-ik2` keep a list of visits; with `num_loops` 1 it is the layers.

**The file.** unsloth's Mini GGUFs are in the layout llama.cpp master reads (other tensor and key names, the convs
not folded, gate and up merged into `ffn_gate_up_exps`); the reference and the engine read both layouts.
Since 2026-11-23 the repo writes its Mini files as llama.cpp master does (`general.architecture inkling2_loop`:
24 layers and `loop.count` where PR #32187's layout counts a token's 48 layer visits, the core's controllers
`loop_{q,k,v,ffn}_ctrl_*`, a layer's `loop_msg_query`; the earlier files are in its `Old_Support` folder). The
weights are the same under other names - checked value for value against UD-Q4_K_XL - and the engine reads these
too: UD-IQ3_XXS gives the same tokens from both files, at the same speed.
UD-Q4_K_XL (17.6 GB) holds the experts of layers 0-19 in NVFP4 - their original bits - and those of layers 20-23
and the dense weights in Q8_0. Maya's Maya-L (17.6 GB, the setup's file from v1.1.82) has the same layout and types,
written from the original model's files. (UD-Q8_K_XL keeps layers 20-23's experts in BF16: not read here.)
UD-IQ3_XXS (11.7 GB) holds gate and up in IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS, down in NVFP4 (IQ4_NL in layers 20-23),
its embedding and three `attn_q` in Q4_K: read since the IQ2 / IQ3_S / IQ4_NL / Q4_K blocks joined the decoded ones
(their 32-value sub-blocks against the inputs, as IQ3_XXS's and IQ4_XS's). On an RTX 5080 (16 GB, Windows, FP8 cache,
32,768 context) every expert stays in VRAM (9.6 GiB) and a token goes at 63 tok/s: its dense weights are of mixed
types, so the fused projections are not kept as blocks and the token takes the cache path (the resident one stays
off, #1173). Its head in Q5_K gives the drafter's fold no rows to read, so `--drafting auto` leaves the drafter out
with a NOTE and keeps the prompt lookup.
Against llama.cpp (b12590 with the Inkling 2 PRs) the reference agrees on 47 of 47 top-1 tokens, KL 2.5e-3; the
engine against the reference on 45-46 of 47, KL 6e-3..7e-3 - near ties of the router, as section 6.1 found; with
the messages left out the KL is 0.56.

**Everything in VRAM: the resident token path.** The experts are 14.7 GiB, the dense weights 1.1 GiB as the GGUF's
Q8_0 blocks (taken apart: the values and the scales each on their own, `mv_q8p`), so on a 24 GB card every expert
stays in VRAM and a token needs nothing from the host between its embedding and its logits: an expert's blocks are
found on the device (a table of pointers, `route_token`), the position is read on the device, no cuBLAS, no
synchronisation - and a token's launches replay as one CUDA graph (`IK2_FAST`, `IK2_GRAPH`). The experts are copied
to VRAM straight from the mapped files (a reload takes 3 s). What a token costs then is its weights' bytes (3.7 GB:
half the experts', half the dense) and its launches - each 2 us and more whatever it does - so:

- the short convs ride the products before them (`mv_q8p_conv`), the MoE's conv the experts' combine, the sinks
  the clips' launch; a looped layer's q, k and v products are one launch (`MvAlt`), its three norms one, its four
  messages one; the router's picks and their tables one (`route_token`): 1404 -> 781 launches a token;
- the attention of a token runs on the tensor cores, a warp at a time straight from the cache into the registers
  (`attn_decode_mma`: no shared memory, so sixteen and more warps an SM hide the memory's latency). It reads the
  cache at the memory's speed - 846 GB/s FP16, 776 GB/s FP8 on an RTX 3090 - and an FP8 cache, half the bytes, is
  the faster one deep in a context. Its bytes are made FP16 in the registers without a branch (`e4m3x4_h4`);
- sampling takes its candidates from the device (`cand_topk`): a thousand logits and a few more instead of the
  vocabulary's 200,058 every token.
- the NVFP4 experts of a token run on the tensor cores straight from their blocks (`experts_gate_up_swiglu_mma`,
  `experts_down_mma`, `IK2_EXPERT_MMA`): a code times its sub-block's scale is exact in FP16, the sums are FP32, and
  the gate / up input goes in as two FP16 limbs in two of the eight columns, which is the FP32 input's product. A
  warp alone on 16 rows was slower than the scalar kernel (100 against 118 tok/s): it waits for a block's bytes
  before it asks for the next ones. Eight warps on the same 16 rows, each a stride of the row, read 745 GB/s;
- the attention residuals ask for four states at once, and a pass's messages for all twelve core layers are one
  launch (the bank does not change within a pass): 781 -> 757 launches a token, the same sums bit for bit.

With these three, same card and file, FP8 cache: 124.8 tok/s 47 tokens deep (was 111.9), 120.7 at 4,096 (108.6),
103.2 after a 63,981-token document (94.1), 89.1 after 127,910 (81.4). The scalar expert path
(`IK2_EXPERT_MMA=0`) gives the logits of before bit for bit; over 399 forced tokens the tensor-core experts are a
median KL of 5.7e-5 from it with 394 of the top tokens the same (the tensor-core attention against its scalar
kernel on that text: 1.7e-4 and 393), and on 96 GSM8K questions they solve 74 where the scalar ones solve 73.

A prompt goes the cache path's way with every expert a hit; the attention's flash kernel reads an FP8 cache too
(the tile's bytes by `cp.async`, FP16 of them in shared memory), and a looped layer's gates are cuBLAS products
over a chunk. A short prompt - a chat turn, up to 96 tokens (`IK2_RG_SLOTS`) - has its experts read by groups, an
expert's blocks once for up to 8 of its tokens, instead of decoded to FP16 for a GEMM: 12 new tokens take 56 ms
(were 118).

**Measured**, one RTX 3090 (24 GB, 300 W), UD-Q4_K_XL, tok/s:

| | llama.cpp b12590 | `maya-ik2`, FP16 cache | FP8 cache |
| --- | --- | --- | --- |
| A token, 47 tokens deep | 57 | 112 | 110 |
| 4,096 deep | | 106 | 107 |
| 65,536 deep | | 84 | 91 |
| 131,072 deep (context 262,144) | | | 81 |
| A prompt of 4,096 / 65,536 tokens | 1052 / - | 2526 / 2499 | 2504 / 2387 |
| Sampling at temperature 1 | | 110 | |

**Context.** The eight visits of the layers without a window keep 32 KB a token in FP16, 16 KB in FP8. With an FP8
cache every expert stays in VRAM up to `--max-context 352256` (text only; 22.3 GiB at 262,144), and 262,144 fits
beside the image encoder. Past that, up to the trained 1,048,576, the experts leave the card before the cache does:
a token reads the whole cache but only about eight experts a layer, so the engine takes the offload path (below:
a tier of the most-used experts in VRAM, the others in RAM) and keeps the whole cache in VRAM. On a 24 GB card at
1M (FP8) that is a 2.9 GiB tier, 12 GiB of experts pinned in RAM and 16 GiB of cache on the card. Measured on a V100
(PCIe 3) as a 24 GB card at `--max-context 1048576`, decode at 2K / 256K / 512K / 1M deep: 32.7 / 26.0 / 23.8 /
19.1 tok/s (KV streaming before: 79.7 / 3.71 / 1.87 / 0.94); as a 32 GB card at 1M (10.6 GiB tier) 25.9. The
part of the cache no position has reached yet is lent to more experts (most picked first, at the top of the cache;
copied in batches from an answer's first token, given back as the context grows - the answers stay the same;
`IK2_LEND=0`: off): 67.7 / 64.1 / 57.1 / 49.9 / 32.1 / 19.2 tok/s at 2K / 32K / 128K / 256K / 512K / 1M. The
slope deep in a context is the attention reading the cache: about 16 KB a token of context at ~790 GB/s on the V100
(87% of its 900 GB/s; every expert in VRAM at 600K: 86.0 / 80.1 / 58.8 / 44.2 tok/s at 2K / 32K / 256K / 512K).
KV streaming (`--kv-streaming auto`, the default; `on` / `off`, `--kv-resident N`) is the last resort, where the
cache alone does not fit beside the dense weights and half a GiB of tier (an 8 / 12 GB card past 256K, a 16 GB one
at 1M), and on AMD (no offload path yet: every expert stays): the cache of all but N (at least 1) of the eight full
visits sits in pinned RAM. A token copies those rows by DMA into a small VRAM ring, a few of the attention kernel's
blocks a slot, the copies running ahead of the kernels (their partials those of the whole launch); a prompt chunk
copies a visit's rows into one VRAM staging pair first - the VRAM of one of the N visits (the swing visit: its rows
go to RAM while a prompt runs, back to VRAM for the tokens). The same kernels on the same bytes: the same answers as
with the cache in VRAM. It takes it only where the RAM holds the rows (plus 4 GiB) and says so at the start; each
token copies the RAM part over the bus (~1 tok/s at 1M with 12 GiB of it), so the link's speed sets it. An FP8 cache is as far
from the FP16 logits whichever kernels read it (KL 1.9e-3 on the tensor cores, 2.0e-3 scalar, over 199 forced
tokens; FP16 on the tensor cores 2.2e-5) - but any two FP8 runs part within a few tokens: a difference of 1e-5
flips codes of a 3-bit mantissa.

**Pictures** go through `tools/vision`'s `maya-vision` built against a llama.cpp that has the Inkling 2 tower
(`PROJECTOR_TYPE_INKLING2V`; Maya's own build adds it to the pinned llama.cpp: `tools/vision/inkling2v_patch.py`,
and needs no text model for it - the config's "vision" entry names none) and the model's `mmproj-Inkling-2-Mini-BF16.gguf` (Maya's repo; unsloth's `mmproj-BF16.gguf`, the same bytes, works too). The
setup sets them up; the encoder starts when a picture arrives (on the GPU while its free VRAM holds it, else on the
CPU) and ends after the request's pictures, so it keeps no VRAM. The server sends the encoder's rows with the request
(`GENI`), the engine puts them in place of the image tokens (`--image-token`, 200054) without the embedding's norm.
640 x 448 is 192 tokens and 22 ms.

**The drafter** (`--draft mtp.safetensors`, the official DSpark checkpoint: 5 layers; its taps the stream at
visits 5, 23 and 41 and the final hidden, `mtp_config.target_layer_ids`; or a GGUF of it - llama.cpp's `dflash`
architecture, e.g. unsloth's `dspark-Inkling-2-Mini-Q8_0.gguf`, whose metadata is checked against this drafter and
whose Q8_0 matrices are read on the tensor cores straight from their blocks) drafts after the last chosen token, and the
model checks the window - the anchor and the drafts - in one go on the **block path** (`fast_block`): the resident
token path for 2 .. 8 tokens, every position read from the device, the picks grouped by expert on the device (an
expert's blocks read once for the tokens that picked it: 5 tokens need 2.7 times one token's experts, not 5), the
convs' histories and inputs recorded and taken back in one launch for the rejected tokens - one CUDA graph a window
size. Greedy keeps the agreeing drafts and the model's next token. A sampled request draws each position's token
from the model's distribution with noise that depends on the request, the position and the token only (the
Gumbel-max draw: the token with the largest log probability plus its noise, `k::gumbel_noise`) - the model's
distribution exactly, whatever was drafted - and a draft is kept where it is that token; the drafter draws its drafts
with the same noise, so the two agree far more often than a draft's probability (new code at temperature 1: 58 ->
68% of the drafts kept). `--check-sampling` tests the draw. `IK2_DRAFT_COUPLE=0`: the drafter's best tokens, each
kept with the model's probability of it (also the model's distribution exactly).

**Drafting on = drafting off.** The window gives every token the one-token path's values to the bit (the **exact
window**, the default): its dense products are `mv_q8p`'s sums for each token with the weights read once
(`k::mv_q8p_cols`: the tokens a template parameter, an input asked for a step ahead and the weights four, the
one-token expression's own order of multiply-adds; a visit's q, k, v, r and gate rows one launch), its attention
each token's own blocks of the one-token kernel in one launch - and on a layer without a sliding window the tokens'
queries side by side on a key's rows, read once (`attn_decode_mma_win`: a column's steps, warps and sums are the
one-token kernel's wherever the window's tokens have the same steps a warp, which the kernel decides on the device;
the other windows, one in 16 x the warps positions, take the tokens' own blocks) - its experts the token kernels' sums (the
tensor cores' NVFP4 blocks with the same warp split and order; the row dots - the Q8_0 layers, and every layer
where the tensor-core kernels are off - a member at a time, an expert read once for its tokens). So greedy answers
are the same with drafting and without it, and sampled ones follow the same distribution. `IK2_WINDOW_CHECK=n`
compares the first n windows with the one-token path row for row. `IK2_BLOCK_EXACT=0` takes the tensor cores' FP16
tiles and the window's own attention instead (a few 1e-5 off: greedy answers then differ with drafting on; the
contributor's figures below were measured that way).

**The prompt lookup** (`src/spec/suffix_drafter`) drafts the tokens that followed the latest earlier copy of the
text's end - edits, quoted code, repeated lines - with no weights; the same window checks them. `--drafting`: **auto**
(the setup's default) measures once on the PC, before the first answer, which of no drafting, the prompt lookup, the
drafter and both answers fastest (a chat, a code and a tool-call request, `IK2_DRAFT_IDS`), and keeps it in
`data/ik2-drafting.txt` (per engine build, GPU, driver, model files, context and cache - a choice an older build measured is measured
again once; `maya --speed-calibration` measures again);
**on** drafts with the drafter and the prompt lookup, the controller choosing each step; **off** loads neither. A
request's `spec=1` asks for no drafting. The drafter takes room only where the start plan stays as it is without it
(every expert in VRAM, the same context and cache), else it is left out with a NOTE. Pictures take nothing from it:
the plan is the same with images on or off, and the image encoder runs on the CPU whenever the VRAM free beside the
model and the drafter does not hold it. It is loaded last before the expert cache and
what is left is measured: where the context rows of its layer without a window do not fit in FP16 (4 KiB a
position) they are kept in FP8 (2 KiB; `IK2_DRAFT_KV=f16|fp8` decides instead), so a 24 GB card keeps the drafter at
262,144 tokens with the FP8 cache (1.0 GiB; `tools/ik2_fit.py` `draft_gib`: 0.86 GiB + 4 KiB a token for FP16
rows). The Monitor's Speculation shows the drafts kept (STAT `draft_acc` / `draft_off`, `draft_ms`, `verify_ms`).

Past what a card holds with every expert (524,288 and 1,048,576 tokens on a 24 GB card, any context on a smaller
one) the experts have already left VRAM for the cache (the offload path), and the drafter's room comes from their
tier: at most half of the tier's room, with the verify window's own staging (64 slots a slot size, 0.7 GiB) - the
context, the cache and the pictures' room stay as without it. Its context rows are planned with the context: FP16,
else FP8, else FP8 rows of the last positions only (half the context, a quarter .. 65,536: the drafts read less far
back, the model checks every token as ever; the start line says it). The window there is the token path's mode A
(the resident kernels over the tier's, a lent or a staged expert's bytes - `off_fetch_plan_win` copies a window's
missing experts once for all its tokens), so drafting on = off to the token there too. It runs with the
whole cache in VRAM: where part of the cache streams from RAM and under lane parity (`IK2_LANE` by hand) drafting
stays off with a NOTE. On two GPUs (the split) GPU 1 runs its share of a window as it does a token's: the window's
inputs and picks go over, are grouped there against GPU 1's table and run with the same window kernels, and its rows
come back (`two_send_win` / `two_take_rows_g`) - every row the token path's wherever its expert sits, so drafting
there gives the split's plain answers (the split decodes in mode A anyway). `--drafting auto` measures it once on the
PC as everywhere. On one NVIDIA card, where plain
decoding on the offload path is lane parity wherever that is the faster mode, the measurement times plain decoding in
that mode against drafting in mode A and keeps the faster; the choice is remembered with the drafting calibration, so
every start decodes in the same mode (the start line says which, and the figures), and `--drafting on` / `off` still
decide by hand (mode A with drafting / plain decoding). Because the drafter's room is the tier's, the two are two
layouts, and the first start times each on its own: two short runs of the engine before the start itself (the
drafting layout's sources, then plain decoding on the full tier - their start lines in
`data/ik2-drafting.txt.measure.log`), the faster one remembered, and the start then loads like every later one - so
the first session has the chosen layout, and "no drafting" is timed at its real speed (`IK2_DRAFT_SPLIT=0`: one load
measures them all on the drafting layout, as before; on AMD that is still the default, `IK2_DRAFT_SPLIT=1` there).

Deep in a long context a window can cost more than the plain tokens it gives. The controller times an answer's
drafting rounds against its plain tokens at the depth the answer is at, and where the rounds give fewer tokens a
second the answer goes on in plain tokens, with a rare look again (`IK2_DRAFT_GATE=0`: without). Only the speed
changes: the tokens are the same with drafting or without.

Whether a window pays depends on the text: the drafts are taken 1.8 tokens a step in prose, 3 in new code, 4.3 in a
document's edit. A controller decides each step (`SpecCtl`): a window of B's expected tokens - the recent share of
the drafts kept at each draft position, each given the one before it (`IK2_DRAFT_POLICY=geo`: one acceptance a,
(1 - a^B) / (1 - a)) - over that width's measured time, against a plain token's, up to 8 wide; after 4 plain tokens
it drafts once to look again. One RTX 3090, greedy, against plain decode: prose 131 / 127 tok/s, new code 162 / 126,
an edit 213 / 124; through the server new code 207 tok/s, at temperature 0.7 209. The drafter's context: its
windowed layers a ring of 2048 rows, the layer without a window the whole context in FP16 or FP8 (`IK2_DRAFT_CTX`
caps it: a 64K document continues at 3.07 tokens a step with the whole context, 2.24 with the last 16K).

**A step's time** (one RTX 3090 held at 300 W, Inkling-2-Mini UD-Q4_K_XL, 262,144 context, FP8 cache, the Q8_0
GGUF drafter, a window of 5): 25.5 ms (the drafts 2.5, the window 22.2, the rest 0.8) became 17.6 ms (1.7, 15.7,
0.15), every token's logits still the one-token path's to the bit. The drafter is one recorded CUDA graph (its
position and a sampled request's noise read on the device, `IK2_DRAFT_GRAPH=0`: launch by launch), its Markov
head's fold through the output head kept as int8 rows (`IK2_DRAFT_FOLD=f16`), its attention on the tensor cores over
FP8 or FP16 context rows (`IK2_DRAFT_ATTN=scalar`: the F32 kernels). Greedy, with drafting / without, tok/s, the
same tokens: new code 201 / 124, a tool call 201 / 124, an edit 210 / 124, a 900-token tool call 237 / 124, prose
135 / 124. After a 65K-token document the window's attention and the drafter's own were most of a step: new code
there 114 -> 154 tok/s (plain 102) with the tokens' queries on a key's rows read once and the drafter's attention on
the tensor cores (a draft there 6.1 -> 2.0 ms, a window of 5 23.2 -> 17.4 ms).

To run it (one GPU):

    python tools/strata_tokenizer.py --gguf Inkling-2-Mini-UD-Q4_K_XL.gguf --out ik2 \
        --chat-template tools/ik2/chat_template.jinja --check
    cat > ik2-mini.json <<EOF
    {"exe": "build/maya-ik2", "args": ["--model", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "--max-context", "262144"],
     "env": {"IK2_KV": "fp8"}, "tokenizer": "ik2/tokenizer", "model_name": "inkling-2-mini",
     "vision": {"exe": "build-vision/bin/maya-vision", "mmproj": "mmproj-Inkling-2-Mini-BF16.gguf", "gpu": true}}
    EOF
    python serve/server.py --engine maya --config ik2-mini.json

Thinking budget: the config's `"thinking_budget"` (none by default: Inkling thinks as long as it needs unless you set one; Settings > Chat defaults > Thinking budget, 256 to 262144, or 0 for none, changes it without a restart) caps the reasoning segment like it does for the other models. Inkling has no `</think>`, so maya-ik2 does it in its own decode (GEN's `think_open= think_end= think_soft= think_hard= think_stop= think_after=`): past the budget the first token that ends a sentence or line (at most 512 tokens later, whatever the token) is followed by `<|end_message|><|message_model|>` and the model's pick between its text segment and a call to one of the request's tools (no tools: the text segment), so the answer starts in the same decode with the state kept and the next turn continues from the cache. Drafting windows stop short of the budget and single steps close it; the forced tokens are never drafted. A request whose `max_tokens` is 1024 or less lowers the budget (a quarter or more of the limit is kept for the answer); a larger limit leaves it alone.

Thinking off (`reasoning_effort` `none`, `enable_thinking` false) has the prompt open the answer's text segment:
the model has no switch for its thinking, only the effort level, and at the lowest it still thinks a little.

**Several conversations: the session cache.** One conversation stays on the GPU. Without the session cache, a request
that does not continue it (and shares none of its snapshots) drops it and reads its own prompt from the start, so two
conversations taking turns each read their whole prompt every turn. With `IK2_SESSION_CACHE_GB=N`, the conversation
being dropped is first put aside in up to N GiB of host RAM: its latest snapshot's short-convolution states and
sliding windows, the full layers' K / V rows before its position, and the drafter's context. A later request whose
tokens start with an entry's tokens (and the same picture signatures) is taken up from there and reads only what is
new. Entries are evicted least recently used first; conversations shorter than `IK2_SESSION_CACHE_MIN` tokens (1024)
are not kept. The cache is off with `--parallel`, where each conversation keeps its own slot, and where the K / V
cache is streamed from RAM. Measured on an RTX 3090 under Windows (FP8 K / V, the drafter): three conversations of
30K, 12K and 20K tokens taking turns read 12.5, 5.2 and 8.1 s on their first turn and 0.4-0.8 s on each turn after it.
Putting a conversation aside or taking it up takes 0.03-0.5 s, and a 20K-token conversation holds 0.4-0.5 GiB of RAM.
A conversation taken up gives the same tokens as one that never left: 200 greedy tokens compared with the drafter on
the 24 GB card, and without it on `IK2_VRAM_GB=8`'s offload path, where the K / V rows lent to experts are given back
first.

**Several conversations at once: `--parallel N`** (1-8; Inkling 2 Mini). `./maya.sh --setup --model inkling-2-mini
--parallel 4`, or `./maya.sh --parallel 4` on a start (Windows: `START-MAYA.bat`), writes it into the config's `"args"`,
and a setup again keeps it (the dashboard's Models page: Answers at once). The engine then decodes up to N
conversations together, each in a slot of its own: the context is shared out between them (256K with `--parallel 4`:
64K each), a sliding window and short-convolution states each, the dense weights read once for all of them, and every
conversation gets the tokens it would get alone. It runs where every expert stays in VRAM on one GPU and each slot
has at least 4,096 positions; elsewhere (the offload path, two GPUs, a streamed cache) the engine says so with a NOTE
and answers one at a time, and the setup says which before it writes the config. Each conversation after the first
takes one allocation for its sliding windows' rings and short-convolution states (0.24 GiB with FP8 K / V), made
after every expert is in VRAM: the engine starts as many as the VRAM left then holds with 128 MiB to spare, and says
so with a NOTE where that is fewer than N (an RTX 3090 at 256K, FP8: 7). Drafting and the session cache are off while
N is above 1. Inkling 2 Small answers one request at a time.

Measured on an RTX 3090 (300 W cap, 256K, FP8 K / V, unsloth UD-Q4_K_XL, greedy, the same eight chats - code, prose,
a tool call, thinking): every answer the same tokens as alone on `--parallel 1` (drafting off and on), at 2, 4, 6 and
7 at once. One chat alone 124 tok/s on `--parallel 1` without drafting (about 155 with DSpark), 110 on `--parallel 4`;
2 at once 137 tok/s in all, 4 at once 154, 7 at once 160 (each 25-31). More chats than slots wait their turn; a
conversation's next turn takes its slot's cache up; a client that goes away mid-answer frees its slot. A long prompt
read in one slot holds the others to one token a prompt pass (a 30K-token prompt: two short chats at 10-13 tok/s for
16 s); `IK2_PAR_DECODE_PCT=50` gives them half of that time (the same short chats done in 5 s at 44-49 tok/s, the long
prompt's first token 17.4 s instead of 16.1; the same tokens).

**Smaller cards: the offload path.** Where the experts do not all fit (an 8, 12 or 16 GB card, or a 24 GB one past
its context), tokens still take the resident path's launches, one CUDA graph a token, with a tier of the experts in
VRAM - the ones Maya's profile (`data/expert-profile-ik2mini.bin`, prompts and answers over code, docs and a tool
chat) says are picked most a byte, the looped core's counted three times - and every other expert pinned in RAM: a
pick the tier does not hold is copied by the GPU itself into a staging slot (a small cache of its own) right after the
router, with no host step, and the same expert kernels read the same bytes, so the answers are the ones every expert
in VRAM gives. With `IK2_LANE=1` (lane parity) the CPU lane takes a share of the misses beside the copies, split by
measured costs; every expert then runs one exact arithmetic on either side (`src/ik2/ik2_exact.h`, held bit for bit
by `tests/ik2_off_test.cu`), so an answer does not depend on where an expert ran. Only the experts the tier does not
hold are pinned (Linux and Windows - Windows maps each pinned run at a device address of its own, so the GPU
finds an expert through a table of them): the tier is planned on the card's free VRAM first, copied in from the mapped files, then
the rest read and pinned - an 8 GB card's tier is 2.6 GiB of RAM the PC does not need (12.1 GiB pinned; 12 GB card
~8 GiB, 16 GB ~4 GiB). `IK2_PIN_ALL=1` pins every expert. Where the system will not lock that much (Windows locks
only part of the RAM for the GPU) the runs are pinned in pieces as far as it allows, and the engine starts on the cache
path with the rest in plain RAM - slower, a NOTE says so (`IK2_PIN_CAP_GB`, docs/SETTINGS.md). The PC needs the model in RAM and VRAM together (about
13 GB of RAM with an 8 GB card at its default 32K context, more at longer ones; no SSD tier): the setup refuses less in one line. Drafting stays off on
the offload path (its window runs only where every expert is in VRAM; a NOTE says so).

**Which experts the tier holds (v1.1.83).** Layers 6 .. 17 run three times a token on the same weights, so one VRAM
copy of their experts serves 36 of the 48 layer visits. Filling the tier by picks a byte (v1.1.82) left a few experts
of almost every layer in RAM, and each visit with one miss waits for the CPU lane or a copy before it can sum: the
cost is a visit that waits, not the bytes. Where the decode is lane parity the tier is now filled with whole layers,
the most layer visits a byte first - the looped layers, then the other NVFP4 layers, then the Q8_0 ones (20 .. 23) -
inside a layer by picks (`src/ik2/ik2_tier.hpp`, `tests/ik2_tier_test.cpp`); the KV lending and GPU 1's share take
the next experts in the same order. Mode A (two GPUs, AMD, drafting on the offload path, a PC whose CPU lane is not
the faster) keeps v1.1.82's order until it is measured per PC. The decode mode is chosen as before, from the share
of the profile's picks v1.1.82's tier holds, and the prompts' prefetch keeps the profile's counts. Only where the
experts sit changes, so the answers are those of the same decode mode. `IK2_TIER_ORDER=layers` / `picks` forces one
(tests). Measured on a V100 (PCIe 3, 40-core Xeon CPU lane) set to act as an 8 / 12 / 16 GB card, `--bench`
against v1.1.82 at 32K (FP8 cache, lane parity chosen by both, the same greedy tokens): decode 24.1 -> 37.0 /
28.8 -> 51.2 / 41.0 -> 60.9 tok/s, and the speed no longer swings with the question (12 GB: 50.8 - 52.0 against
22.9 - 40.2). Prompts read 6-10% slower (2K: 975 -> 874 / 1208 -> 1131 / 1393 -> 1293 tok/s), most likely because a
prompt pass uses nearly every expert, and with whole layers the ones not in VRAM sit together in a few layers whose
copies have little of that layer's work to hide behind (not yet measured apart). The lane carries more of a token's misses this way, so a CPU busy with
other work costs this order more than the old one.

**What it runs on.** Inkling-2-Mini is a supported model: Linux or Windows, one NVIDIA GPU of 8 GB or more, sm_70
(Volta: V100) or newer; tested on RTX 3090s (sm_86) and V100s (sm_70); Turing (sm_75) kernel-tested only, Blackwell
(sm_100 / sm_120) compile-checked only; Windows run on an RTX 3050 8 GB (@cobra91's MSVC port, its VRAM as CUDA gets it
measured by the setup). Elsewhere `maya-ik2` stops at the start with one line saying why (under
`--serve` also as a `NOTE` the server prints): no NVIDIA GPU, a GPU older than sm_70 (Pascal and before: none of the
tensor-core instructions its kernels use), a build with no kernels for the GPU's arch, less than 7 GiB of VRAM,
`--gpus 3` or more. `IK2_UNSUPPORTED=1` runs it anyway where it can run at all: the older two-GPU modes (`IK2_EP=1`
or `IK2_TP=1`, section 6) - untested here.

**Two NVIDIA GPUs** (`--gpus 2`, Linux; the setup offers it where two cards can be used, the larger first): where the
first card holds every expert it runs alone (the resident path - faster there than the split: 2x V100 32 GB, one card
86.7 tok/s against ~74 with the experts split). Else the split: the first card runs the offload path (the dense
weights, the K / V cache, every prompt, its tier of the experts), the second holds the next experts by the profile's
picks a byte, the rest stay in pinned RAM. A token's MoE: the input and the router's logits go to the second card, it
routes them with its own table and runs the picks it holds with the token path's kernels, its rows come back and take
those picks' places before the sum - so every row and the sum's order are one card's, and the answers do not depend
on which card holds an expert (two cards of one kind: the one-card offload path's answers, checked on the CLI and the
server's answers, tool calls, pictures and loop guard). Copies between the cards: peer to peer only where the driver
offers it, the IOMMU translates neither card and a test copy at load arrives intact, else the shorter wait of the
driver's copy and pinned host memory, timed at load (`IK2_HOST_STAGE=1` forces the latter, `MAYA_LINK_PICK=driver` the
former; the same answers). `IK2_PEER_DIRECT_SIGNAL=1` takes the copies out of a visit altogether: a ring of four slots in host memory both cards map -
GPU 0 writes x and the router's logits into one, GPU 1 (woken by an event) copies them in and writes its rows back with
the visit's number, and GPU 0 takes the rows only where it has a pick of GPU 1's, which most visits do not. With the
copies the first card is busy 55 percent of a token (it waits for the round trip of each of the 48 visits); with the ring
77: 67.4 -> 84.4 tok/s (Q4_K_XL, a 302-token prompt, the same tokens; a verify window of drafting keeps the copies). Drafting runs on two cards too (GPU 1's share of a verify window is computed there and its
rows sent back - the split's plain answers; `--drafting auto` measures it). Measured on 2x V100 (FP16 cache, 32K context, a 2K prompt): two 12 GB cards (emulated) 78.7
tok/s answers / 1186 tok/s prompts, two 8 GB cards 46.3 / 935 (one 8 GB card: 15.0 / 927). The prompts stream the
second card's experts from RAM, so they run at the offload path's speed. On Windows the setup offers one card (two
are untested there). CMake skips `maya-ik2` without a CUDA arch of 70 or more in the list (`-DMAYA_IK2_WINDOWS=OFF`:
not on Windows).

**Three or more NVIDIA GPUs** (`--gpus N`, N up to 8, Linux): the same split with more cards beside the first. Each of
GPUs 1 .. N-1 in turn takes the next experts of the same order (the profile's picks a byte), as many as its own free
memory holds (no sizes fixed in the engine; `IK2_VRAM_GB2`, `IK2_VRAM_GB3`, ... cap one card for tests as
`IK2_VRAM_GB1` does GPU 1); GPU 1's share is the two-card split's, and a later card that gets none is left out (GPU 1
with none: GPU 0 alone, as with two cards). Where one card is of another kind than GPU 0, every card's room counts in
whole GiB, so the split does not move between starts. A token's
MoE goes to every card at once: each routes the input with its own table, runs the picks it holds and sends their rows
back; GPU 0's table marks all of them as held elsewhere, and a small map (which card holds which expert) lets each
card's rows fill only its own picks' places before the sum. Every row is still the token path's kernels' and the sum's
order one card's, so `--gpus 3` gives the greedy tokens of `--gpus 2` and of one card (cards of one kind). Drafting's
verify windows go to every card the same way and `IK2_PEER_DIRECT_SIGNAL=1` gives each card its own ring. A long prompt
of Inkling 2 Small (the layer-major passes) is read on every card: GPU 0 runs its tier's experts, each other card the ones
it holds, and each expert in RAM goes to the card whose link and work would end the layer soonest (each link's speed with
all cards copying at once and an expert's time are measured at load); the other cards send each pick's row back and GPU 0
adds every expert's rows in index order, as one card does - the same bits as GPU 0 alone, so the same answers on 1, 2 and 3
cards (cards of one kind; a card of another kind leaves its share to GPU 0). On two CUDA GPUs, `IK2_PFX_PEER_SUM=1`
can return one weighted FP32 subtotal per token on layers where the second GPU runs at least two picks per token on
average. This reduces PCIe traffic and changes the FP32 addition order. It reserves about 72 MiB extra on the second
GPU for a 4096-token pass. `IK2_PFX=0` uses GPU 0 alone. `IK2_PFX_LOG=1` reports what each GPU ran per pass.
Each other card keeps ~0.3 GB for its prefill scratch (a few dozen fewer experts there). Inkling 2
Mini's prompts are not layer-major passes and stay on GPU 0. Where the first card alone holds every expert it still runs
alone. `IK2_PF_GPU1=1` and `IK2_DRAFT_GPU=1` use GPU 1 only; `IK2_EP=1` / `IK2_TP=1` stay two-card modes. Not on AMD or
Windows yet (the same refusals as two cards).

**The split's misses on every card's link** (two cards or more, cards of one kind): the experts no card holds stay in
pinned RAM, and each of them now has one card that fetches it when a token picks it - GPU 0 or another card, over that
card's own PCIe link into its own small staging - and runs it there with the same kernels on the same bytes, so the
rows and the answers are the ones GPU 0 alone would give. At load each layer's experts in RAM are dealt out by the
profile's picks against every card's fetch time, measured with all cards copying at once (the host's own bus, memory and
sockets, nothing fixed in the engine); the staging comes out of a card's room only where the split leaves experts in RAM.
`IK2_SPLIT_FETCH=0`: GPU 0 fetches them all, as before. Verify windows fetch on GPU 0 as before (prompts: the paragraph
above).
Where the experts are the plain kind (Inkling 2 Small's IQ types, not the NVFP4 tensor cores') every card fetches its
share of each such miss instead (`IK2_PART`, on by default): the gate and up rows of its part of h and the down rows of
its part of the output, a third of the expert on three cards, all links at once; the parts of h are read across the
cards (peer access) and each card makes its down rows on the whole h, so every row is still the one GPU 0 would make.
Its slots are a part's size (three times as many in the same staging), and the token runs as one CUDA graph over the
cards (`IK2_TWO_GRAPH=0`: one by one).
Lane parity on the split is the engine's choice, as on one card (`IK2_LANE` unset; `0`: mode A, `1`: lane parity by
hand): at load it works out a token's expert time both ways from the PC's calibration and then from the links' and the
lane's times measured while every card copies (the lane shares the RAM's bandwidth with them), and takes lane parity
only where it is the faster (the `decode mode (the split)` line). Every card's rows are then the exact sums, GPU 0's
share of the misses goes to its bus or the CPU lane, and the answers are one card's lane-parity answers; where mode A
stays, the split's answers are mode A's as before. Drafting on the offload path keeps mode A.

**Long prompts on Turing and two cards (opt-in settings; the defaults and their answers are unchanged).** On an RTX 20 card the fused
prompt attention was off (it wants `cp.async` and more shared memory than a Turing SM has) and the prompt's attention ran through cuBLAS with the
whole logits matrix in memory, so a 100K prompt was attention-bound (79% of the time). `IK2_FLASH_TURING=1` runs the Ampere flash kernel on sm_75
with a Turing layout (32-key tiles, K then V in one 19 KB tile, three blocks an SM; `IK2_FLASH_TV=0`: 64-key tiles, one block an SM); FP16 cache
only (an FP8 cache keeps the old path). Same FP32 accumulation, a different order: most answers are the same tokens, some differ in their wording
after the first lines. `IK2_PF_GPU1=1` (two-card split): the prompt's experts that GPU 0's tier lacks run on GPU 1, which holds them, instead of
streaming from RAM (`IK2_PF_PEER=1`: the rows between the cards by peer copies when the pair has NVLink - checked at load both ways - else through
pinned host memory; `IK2_PF_HOST=1` forces that). `--chunk 8192` reads prompts faster than the default 2048 on these cards (the experts' weights are
decoded once a chunk). `IK2_DRAFT_GPU=1` runs the drafter on GPU 1 (frees GPU 0's expert tier of the drafter's VRAM). **A peer copy between two
RTX 2080 Ti on NVLink that is issued on the DESTINATION card's stream arrives partly wrong for sizes from about 256 KB to 3 MB (measured; one on the
SOURCE card's stream is right at every size, 47 GB/s), so the load-time test above, which issues them on the destination's stream, refuses peer copies there
and the engine stays on host staging; the settings above issue theirs on the source's stream.** `IK2_PROF=1` prints a request's time by phase.
Measured on RTX 2080 Ti 22 GB cards (modded, turing-unlock active, 250 W, PCIe 3.0 x16 each; two NVLink links on the pair), Xeon E5-2699 v4,
52 GB RAM, driver 615.71, CUDA 13.4: unsloth's UD-Q4_K_XL (17.6 GB: the experts of layers 0-19 NVFP4, layers 20-23 and the dense weights Q8_0;
other quants not measured), 262,144 context, drafting off, greedy, one request, prompts of 3,887 / 33,707 / 115,237 tokens; the "no bridge"
row is the same cards with the peer copies switched off (`IK2_PF_HOST=1 IK2_HOST_STAGE=1`):

| Cards | Cache | Settings | Prompts 4K / 32K / 100K (tok/s) | Answers short / 32K / 100K (tok/s) |
| --- | --- | --- | ---: | ---: |
| 1 | FP16 | none (defaults) | 1407 / 986 / 342 | 62 / 54 / 38 |
| 1 | FP16 | `IK2_FLASH_TURING=1 --chunk 8192` | 1900 / 2286 / 1994 | 62 / 53 / 39 |
| 2, `--gpus 2` | FP16 | none (defaults) | 1399 / 980 / 342 | 82 / 69 / 52 |
| 2, no bridge | FP16 | + `IK2_PF_GPU1=1` | 2206 / 2372 / 2012 | 82 / 70 / 52 |
| 2, NVLink | FP16 | + `IK2_PF_PEER=1` | 2403 / 2744 / 2289 | 82 / 69 / 52 |
| 1 | FP8 | none (the setup's default `IK2_KV=fp8`) | 1643 / 1052 / 313 | 90 / 80 / 64 |
| 2, `--gpus 2` | FP8 | none | 1647 / 1051 / 313 | 82 / 73 / 59 |
| 2, NVLink | FP8 | `IK2_PF_GPU1=1 IK2_PF_PEER=1 --chunk 8192` | 2018 / 1226 / 343 | 83 / 75 / 61 |

An FP8 cache keeps the old prompt attention (the flash kernel is FP16's), so its 32K and 100K prompts gain little; it keeps one card's
experts resident (decode 90 against 62). A second card helps decode only where the cache and the experts do not fit one (82 against 62, FP16).
The same pair of cards without a bridge on another PC (Xeon E5-2680 v4, 125 GB RAM) read 4K / 32K / 100K at 2190 / 2284 / 1901 with the
no-bridge row's settings and the first kernel layout (`IK2_FLASH_TV=0`). `--drafting auto` on top: code 123 tok/s against 82 (+50%), prose about equal, 32K +8%.

To reproduce the table and to check that the settings do not change what the model says: `python tools/ik2_check.py run one one-tuned two
two-nobridge two-nvlink` (stdlib only; it writes your config's rows over a copy of it, one engine start a row, and prints each row's speed,
7 greedy answers' hashes and 3 long-prompt retrievals; `compare A.json B.json` says which answers are the same tokens and where the others
part, `table` prints the rows as the markdown above, `list` the rows' settings). `tests/ik2_p2p_stream.cu` (one `nvcc` line in its header)
shows which way a pair of cards' peer copies behave; `tests/ik2_kernels_test.cu` covers the flash kernel's layouts against a double reference.

**AMD (HIP, Linux and Windows).** A HIP build has `maya-ik2` for every arch of its list. The kernels
written for `mma.sync` / `ldmatrix` / `cp.async` run through AMD versions that keep their fragment layouts; the prompt's
hot paths have kernels of their own on RDNA 3 / 3.5 / 4's matrix cores (`src/ik2/ik2_rdna.inc`): a layer's routed
experts in three launches straight from their blocks (`IK2_RDNA_MOE=0`: off) and the fused attention in 24 KB of shared
memory (`IK2_RDNA_FLASH=0`: off); the other FP16 GEMMs take hipBLASLt's kernel measured once per shape, kept in
`lt-picks.txt` beside the GGUF (`IK2_LT_STORE` names another file). A token's and a drafting window's IQ1_S,
IQ2_XXS and NVFP4 experts take row kernels of AMD's own on RDNA 3 and newer (`IK2_RDNA_IQ_ROWS=0`: off;
`IK2_RDNA_NV=0`: NVFP4 off; `IK2_RDNA_RG=0`: the short prompt's expert groups off), the prompt's experts take tiles of
up to 64 rows (`IK2_RDNA_PF=0`: off) and its attention a block several heads share (`IK2_RDNA_AT=0`: off); the
drafter's Q8_0 products have a kernel of their own (`IK2_DRAFT_Q8COLS=0`: off). All of them give the generic kernels'
bits; `tests/ik2_rdna_iq_test.cu`, `ik2_rdna_pf_test.cu` and `ik2_rdna_at_test.cu` check that. Other expert types take
the scalar expert kernels (`IK2_EXPERT_MMA=1`: the mma layout). Answers repeat on a GPU (every sum in a fixed order) but are not CUDA's bits.
The engine accepts RDNA 2 (`gfx1030` / `gfx1031`, portable non-WMMA kernels, not validated yet) and RDNA 3 / 3.5 / 4 (`gfx11` / `gfx12`; `gfx1200` not validated yet), and refuses older AMD GPUs at its start; on an APU (Strix / Gorgon Halo) it counts the RAM the
system has available, less max(8 GiB, 10%), as the GPU's room, and keeps every expert there. A discrete AMD card from
12 GB (from 8 GB for Inkling 2 Mini on `gfx1200` / `gfx1031`, not validated yet; fails cleanly if free VRAM cannot hold dense weights, cache and work buffers) takes the offload path below 24 GB as on NVIDIA (a tier in VRAM from the profile, the rest pinned in RAM through
`hipHostRegister`, the whole cache in VRAM, the prompt's experts on the matrix cores a batch of the staging ring at a
time): mode A only by default - the resident path's expert kernels, so the same greedy answers as with every expert in
VRAM; lane parity (`IK2_LANE=1`) sums in other bits there and is a test option. Run on a Radeon 8065S (Ubuntu, ROCm
7.1), also set as a 12 and a 16 GB card (`IK2_VRAM_GB`: on an APU the free figures are capped, no ballast).
Under Windows a user ran it on a Radeon AI PRO R9700 (`gfx1201`, 32 GB, Windows 10, AMD's ROCm 7.14.1 SDK wheels):
`ik2_kernels_test` passes, and greedy decode after a 4,025-token prompt ran at 86 tok/s, after 65,450 tokens at 70 (FP8
cache, the CLI). On Windows the engine is built with ROCm's clang as the other HIP engines there;
`tools\hip\build_ik2_windows.bat` builds it alone (and copies the SDK's HIP runtime next to it - Windows would otherwise
load the driver's from System32 first). The setup does not offer Inkling 2 on AMD under Windows yet (tools/ik2_fit.py):
a config of one's own runs it, with `"lib_dirs"` naming the SDK's `bin`.

**Intel Arc (SYCL): a token's attention.** The decode attention takes the cache's keys 16 at a time
(`xe::attn_tile_heads`, `IK2_XE_ATTN`): a sub-group of 16 threads a tile, a thread a key, which reads the key's whole
K row and takes the dot products of its K / V group's 3 heads by itself, the query broadcast from the threads holding
it; then one maximum and one rescale a head a tile, and P V with each thread owning 8 of the 128 values, the tile's V
rows read whole. The kernel before it summed every key's products across the lanes and rescaled at every key, and
waited on that: 72 GB/s of the B580's 456 on a real 62K-token cache (the tiled kernel: 317). FP8 bytes are read as
FP16 times 2^-8 (exact, the 2^8 in the logit scale and the output). Its sums run in another order, so its outputs are
the old kernel's within float rounding (3.4e-6 of the largest value) and greedy answers part after some tokens. Arc
B580, FP8 cache, 256 tokens after a real 62K-token prompt: 18.8 -> 24.5 tok/s; after a prompt placed deep
(`IK2_DEPTH`): 31.2 -> 33.8 tok/s at 2K, 25.5 -> 32.0 at 30K, 22.5 -> 29.7 at 60K, 17.9 -> 26.9 at 95K.

**Defaults.** Thinking Machines' `generation_config.json`: temperature 1.0 (no top_p, no top_k: 1.0 and off).
Thinking is the template's `reasoning_effort`, a name or a number in [0.0, 0.99]: `none` 0.0, `minimal` 0.1, `low`
0.2, `medium` 0.7, `high` 0.9 (the template's default), `xhigh` and `max` 0.99.

**Refusal ablation** (`--ablate FILE --ablate-default off`, a request's `"ablate": true`; docs/SETTINGS.md "Refusal
ablation per request"). The setup downloads `Inkling-2-Mini-refusal-direction.gguf` (a few KB, a control vector of the
model's hidden size, `refusal-directions/` of Maya's repo) and loads it off by default; the Models page's **Refusal
ablation** switch and each request's `ablate` field turn it on, as on every other model. The engine projects the unit
direction r out of every residual write of every layer visit, y <- y - s r (r . y): the short conv's output after the
attention and the one after the MoE, before either joins the stream (a block's first write starts the stream again).
The looped core's three passes each project their own writes (48 visits, 96 writes a token). The same `project_res`
launch does it on every path (the token path and its graph, the verify windows, the prompt chunks, `--parallel`'s
rows, two GPUs, the offload path); a conversation that does not ask runs the launches it always did, so the answers
and the speed with the option off are the release's. The drafter only proposes and the main layers check every draft,
so drafting stays exact with the direction on. A conversation's kept state was read with one setting: a request with
the other one starts it over. `IK2_EP` / `IK2_TP` (the experts split over two cards, the residual summed on the other
one) do not project: the engine says so and loads no direction there. Fitting a direction: `MAYA_ABLATE_CAPTURE=<file>`
makes the engine read out each visit's two writes (the last prompt token's row, as on the other engines) instead of
projecting, and `tools/ablate_fit.py` takes it from there; the visit index plays the layer's part.

The direction in Maya's repo was fitted on UD-Q4_K_XL at visit 38 (the third pass of layer 14; hidden size 2,304,
strength 1): `tools/ablate_fit.py eval` on 50 held-out harmful prompts (thinking off, 96 tokens, greedy): 49 refused with
ablation off, 5 with it on (0.98 -> 0.10); of 50 harmless prompts none refused in either mode; the 16 everyday prompts
(384 tokens) had no loop and no empty answer either way, and the loop test (5 answers, 1,024 tokens) found 0 loops.
Cost, Radeon 8065S (gfx1151), plain decoding, the engine's own CLI, 192 tokens, three alternated pairs: 39.6 tokens/s
with the direction loaded and a request not asking, 38.4 with it projecting (about 3%: 96 small launches a token);
`--bench` with the direction loaded and off: the same as without one (decode +0.0%, prompts +0.2% / +0.0%, exact).

**Files** (Apache 2.0, the model, Maya's GGUF and unsloth's alike):

| File | Repository | sha256 |
|---|---|---|
| `Inkling-2-Mini-Maya-L-NVFP4.gguf` (17.6 GB, the model: what the setup fetches) | [peasantsmith/Inkling-2-Mini-Maya-GGUF](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) (`Maya-L/`) | `1945d7b212601f429ef9dc4f6b8208062f3b9f22a1ebbdc1665373f412ebf54a` |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` (17.6 GB, the setup's file before v1.1.82: an install of it is kept) | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | `e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15` |
| `mmproj-Inkling-2-Mini-BF16.gguf` (0.6 GB, pictures; unsloth's `mmproj-BF16.gguf` byte for byte, an existing copy is kept) | [peasantsmith/Inkling-2-Mini-Maya-GGUF](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) (`vision/`) | `2c165c78790e78a3f45a2d1e9e931083e52ee69d45ff2a0dc9c281fdf1a666e7` |
| `dspark-Inkling-2-Mini-Q8_0.gguf` (0.4 GB, the drafter as a GGUF, Q8_0: the setup fetches it, on NVIDIA and on AMD, not with `--drafting off`; unsloth's file byte for byte) | [peasantsmith/Inkling-2-Mini-Maya-GGUF](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) (`drafter/`) | `2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773` |
| `mtp.safetensors` (0.6 GB, the same drafter as published, BF16: what earlier setups fetched, still read where it is; thinkingmachines' file byte for byte) | [peasantsmith/Inkling-2-Mini-Maya-GGUF](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) (`drafter/`) | `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2` |

Outside the hardware section 8 lists, the older two-GPU mode with a loop runs as expert parallel (`IK2_EP=1`, its caches filled at the
start: checked on Windows, an RTX 5080 with an RTX 4060 Ti; refused where the copies between the cards would have to go
through host memory); the drafter is one GPU's.  Not done: the loop in the layer-major prompt passes (`IK2_SUP`: off
for a looped model), a second card for the KV cache (a million tokens is 16 GiB of it), the drafter's own launches
as a graph (2-3 ms a step now).

**An EXL3 quant of Inkling-2-Mini** (exllamav3's trellis format, mul1 codebook; `tools/ik2/pack_exl3.py` packs one -
the routed experts, the attention linears and the head as EXL3 blobs - into the inkling2 GGUF the engine reads; the
setup takes such a pack with `--model inkling-2-mini-exl3 --model-dir <its folder>`, nothing downloaded).  Every path
above takes it: the resident path and its windows (drafting, the same tokens with it and without), `--parallel`, KV
streaming and lending, the session cache, pictures, the offload path with drafting (mode A), lane parity
(`IK2_LANE`: `src/ik2/ik2_exact_x3.h` - the codebook's FP16 weights, fused multiply-adds in four chains over the tile
rows, the 128-point transforms in a fixed stage order - on the GPU, `off_gate_up_x3` / `off_down_x3`, and on the CPU
lane's AVX-512 rows, the same bits: `IK2_X3_CHECK=1` compares them at the start), the split over 2 .. 8 cards (a
token's and a verify window's experts on every card, the misses fetched over every card's link, lane parity there too),
`IK2_PF_GPU1`, `IK2_DRAFT_GPU` (the drafter reads the EXL3 head as planar Q8_0).  `IK2_EP` / `IK2_TP` are refused as
with a GGUF; `IK2_PART` stays off as with Mini's GGUF (whole experts); `IK2_CPU`'s cache-path lane has no EXL3 rows
(a note).  NVIDIA only (the EXL3 kernels are not in the AMD / Intel builds).  A prompt's experts run as one grouped
launch a visit (the set kernels over every expert's rows, each row rotated once, `IK2_EXL3_GROUP=0`: an expert at a
time) - on the offload path in batches as AMD's path does.  Measured, our own 4.0 bpw quant (11.4 GiB of experts, 8-bit
head) against the UD-Q4_K_XL GGUF on the same build: an RTX 3090, a 16K prompt 2,920 against 2,180 tok/s (`--chunk 8192`:
3,190 / 2,911), DSpark code / edit / tool / prose 239 / 245 / 240 / 145 tok/s at a 262,144 context with an FP8 cache
(the GGUF 206 on code); one RTX 5060 Ti at a 262,144 context (the offload path, lane parity): 80 against 49 tok/s,
prompts 1,456 against 1,149; wikitext-2 against exllamav3's own forward KL 0.0030, the same top token 97.6%.

**The drafter's vocabulary** (NVIDIA, Inkling-2-Mini's GGUFs and EXL3 packs alike): the setup points `IK2_DRAFT_VOCAB`
at `data/draft-vocab-ik2mini.bin` - the 32,768 tokens most used in source code, docs and wikitext
(`IK2_DRAFT_VOCAB_N`) - and, on a planar Q8_0 head (Maya-L's, an EXL3 pack's), 4,096 rows more for the conversation's
own other tokens as they come (`IK2_DRAFT_VOCAB_DYN`, 0: none): a draft step reads those rows of the head instead of
all 200,058.  The answers are the model's own either way (the target checks every draft); on a 3090, code 223 -> 232
tok/s on the EXL3 pack, 198 -> 206 on the GGUF.

## 9. A checkpoint of the same family as an inkling2 GGUF (a converter, not a model we ship)

`tools/ik2/checkpoint_gguf.py` converts a checkpoint in the original vendor format (the
`Inkling2LoopForConditionalGeneration` safetensors, modelopt NVFP4 / MXFP8 experts) - Inkling-2-Mini itself, or a
modified checkpoint of the same family - into the looped `inkling2` GGUF `maya-ik2` reads: the layout unsloth's
`Inkling-2-Mini-GGUF` UD-Q4_K_XL ships. Maya's setup and model list do not offer such conversions; answers from a
modified checkpoint are its makers', not the model's.

    python tools/ik2/checkpoint_gguf.py --src <checkpoint folder> --out <out.gguf> \
        --vocab-from <unsloth Inkling-2-Mini-UD-Q4_K_XL.gguf> [--name NAME]

The checkpoint's per-physical-layer tensors map straight onto the GGUF's (24 layers, the loop's
48 visits scheduled by `inkling2.num_loops` / `loop.core_start` / `loop.core_end`): the attention and
router matrices requantized Q8_0, the sink projection and the full layers' dynamic tap projections
BF16, the norms, clips, residual queries, short convs, loop gates and router F32, the experts of
layers 0-19 NVFP4 (the original bits; the checkpoint's interleaved gate/up rows de-interleaved into
master's gate-rows-first under one per-expert `.scale` = amax / outer-scale-denominator), the experts
of layers 20-23 MXFP8 (exact in BF16) requantized Q8_0, unsloth's choice. The vision tower and the
drafter are not written - unsloth's `mmproj` covers pictures, the engine takes `mtp.safetensors` by
`--draft`. `--name` sets the GGUF's `general.name` (default: the checkpoint folder's name).

`tools/ik2/checkpoint_gguf_validate.py` checks a conversion against the checkpoint and unsloth's file:
the tensor plan (names, dims, types - 734/734 for Inkling-2-Mini), the NVFP4 experts bit-exact against
unsloth's (which keeps the checkpoint's original bits), every F32 tensor bit-exact against the
checkpoint, every requantized tensor within the Q8_0 bound (amax / 254 per block; a few values on
rounding boundaries - torch rounds half to even, ggml's `roundf` half away - are harmless).

Needs a python with torch, numpy and safetensors (the ref's venv) and the project's gguf-py on
`PYTHONPATH` (`build/_deps/strata_llamacpp-src/gguf-py`); the tokenizer export is `tools/strata_tokenizer.py`
with `tools/ik2/chat_template.jinja` (see section 8's run instructions).

## 10. Inkling-2-Small through the setup

The same engine and the same setup steps as Inkling-2-Mini (section 8); what differs is data - the files, the fit
figures and the defaults are Small's own:

- **Files** (`tools/ik2/download.json`, its `"small"` table): `peasantsmith/Inkling-2-Small-GGUF` at a pinned revision,
  four shards of the IQ2_XXS-mix GGUF (150 GB, every shard checked by size and sha256), its drafter
  `Inkling-2-Small-MTP-BF16.gguf` (the model's MTP block, BF16, arch `inkling2-mtp`: maya-ik2 reads it verbatim) and its
  vision tower `mmproj-Inkling-2-Small-F16.gguf` (F16; read by maya-vision only while a request's pictures are
  encoded - vision on demand, as Mini's; pictures on by default, `--no-vision` leaves them out).
- **Its smaller file** (the table's `"small"` `"sizes"`): the IQ1_S-mix GGUF (three shards, 129.7 GB, the same repo,
  pinned the same way; the same drafter and vision tower), fit figures `tools/ik2_fit.py` `"small-iq1s"`. The model by
  its name takes the IQ2_XXS-mix where it fits in the PC's VRAM and RAM together, else the IQ1_S-mix; a setup again
  keeps the file set up before, and a file whole in the folder is used (nothing downloaded again).
- **Ids:** `--model inkling-2-small` (`inkling2-small`, `ik2-small`; one file by name: `inkling-2-small-iq2_xxs-mix`,
  `inkling-2-small-iq1_s-mix` or `inkling-2-small-iq1s`); the setup's
  model list has its own row after Inkling-2-Mini's. Its folder `<models>/Inkling-2-Small` (or `--model-dir`), its
  config `maya-inkling-2-small.json` beside Inkling-2-Mini's.
- **Fit** (`tools/ik2_fit.py`, `model="small"`): experts 133.8 GiB and dense weights 5.4 GiB (read from the GGUF's
  header), 142 GiB in all with every expert resident (Sun's APU run: 142.7 GiB allocated); the cache 16 KiB a token in
  FP8 as Mini's (8 full layers of 8 K/V heads); the attention's scratch a token past 256K twice Mini's (48 heads). One
  GPU: the dense weights, the cache and ~1.2 GiB of room on it, a tier of the experts in the rest, the others pinned in
  RAM (~3.5 GiB of the engine's own beside them). Two: the second card takes the next experts. A Ryzen AI Max needs
  ~143 GiB of its memory free (a 192 GB one). The setup refuses before any download where RAM + VRAM cannot hold it.
- **Drafting:** `--drafting auto` - the engine measures once on the PC whether the MTP block, the prompt lookup or
  neither is fastest (the same answers each way). The drafter's room: its 3.19 GiB, an FP16 copy of the Q6_K head
  (1.73 GiB) and its rings - ~5.2 GiB; on the offload path the setup turns it off where the tier cannot spare it.
- **Template and levels:** `tools/ik2/chat_template.jinja`, thinkingmachines' own - the Small and Mini releases ship
  the same file (their current revision adds only Hugging Face's `{% generation %}` markers, which render nothing);
  the levels none / low / medium / high / max, High the default (0.9). Sampling temperature 1.0, top-p 1.0.
- **Profile:** `data/expert-profile-ik2small.bin` seeds the offload path's tier (`IK2_WARM`) where it exists; until
  then the tier starts cold and fills from the first prompts.
