# Qwen4-35B-A3B

**[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Qwen; 35 B parameters, about 3 B active for a token,
Apache-2.0) runs on its own engine, `maya-qwen4moe` (`src/qwen4moe/`), written from scratch for this model:
llama.cpp's PR #33626 at commit `c1ba741d` is its specification, and [qwen4moe/SPEC.md](qwen4moe/SPEC.md) gives the
maths in our words. It reads unsloth's GGUF quants in place - the files are not converted and no pack is built -
and an EXL3 quant ([below](#the-exl3-quant)) and a FITQ quant ([below](#the-fitq-quant)) of the model the same way.
The engine's own plan and feature list are in [QWEN4MOE_PLAN.md](QWEN4MOE_PLAN.md). Back to the
[models](MODELS.md).

**Licence:** the engine is under the Project Maya Attribution License 1.0 (SPDX identifier
`LicenseRef-Maya-Attribution-1.0`), not MIT; its text is in [qwen4moe/LICENSE](qwen4moe/LICENSE), and
[LICENSES.md](../LICENSES.md) lists every path and its licence.

## The model

| | |
| --- | --- |
| Total / active | 35 B / about 3 B a token |
| Layers | 40 trunk layers, and the MTP block as block 40 |
| Attention | 30 Gated DeltaNet layers; 10 full-attention layers (3, 7, ..., 39) with the QSA indexer |
| Experts | 256 a layer, 8 used a token, beside one shared expert |
| Engram table (PLE) | one layer, 16 rows read a token from a table of 11.5 to 41 GB |
| Draft block | the model's MTP block, in every main file |
| Pictures | a Qwen3-VL tower, a separate `mmproj` file |
| Vocabulary / context | 248,320 tokens / 1,048,576 positions |

The 40 trunk layers carry their attention in one of two forms. Thirty are Gated DeltaNet: a fixed-size recurrent state
instead of a cache that grows with the context - a short convolution with SiLU over the merged q/k/v, the delta
rule, and a gated RMSNorm whose output gate is a sigmoid. Ten (layers 3, 7, ..., 39) are full attention behind
a QSA indexer: the query and its gate are interleaved per head, queries and keys are normed, and a lightning-style
indexer pools the raw keys in groups of four, scores the pools and keeps the best 512 of them (2,048 cells) plus the
incomplete tail, so a token attends only over the cells it keeps. The residual is carried in four parallel streams
(hyper-connections) with a low-rank down/up mix and a 2·sigmoid scatter. Every layer's feed-forward is a softmax
router over 256 experts, top 8, renormalised, beside one shared expert with a scalar gate. Layer 1 also carries PLE:
a hash of the last two and three tokens into a shared n-gram table of about 160 million rows, read as 16 rows a token
and mixed into the residual through a gated convolution whose history sits in the recurrent state. Block 40 is the
MTP block, the model's own drafting layer. Pictures come from a Qwen3-VL tower in a separate `mmproj` GGUF.

## Where it runs

Today the engine computes on the **CPU**, and nowhere else: its NVIDIA (CUDA), AMD (HIP) and Intel (SYCL) backends
are being finished. The setup itself still needs one of Maya's GPUs: it checks the PC before any Qwen4 step and stops
on a PC with no card of the backend it was given ("no NVIDIA GPU found (nvidia-smi did not answer)" by default), and
`--backend` takes no CPU value. On a PC it accepts, the setup says in one line that the engine computes on the CPU,
and the config it writes has no `--backend`, so the engine starts there: slow. The engine is run end to end on the
tiny test GGUFs; on a real quant it has gone as far as reading the header, and no answer has come from one yet (plan
step 9, below).

| | |
| --- | --- |
| Linux, x86-64 CPU | today: the engine's FP32 reference (the setup still checks for a GPU first) |
| Windows | the engine's Windows layer and the setup's `START-MAYA.bat` are in the tree; the Windows CI job builds the CPU path and compile-checks the GPU backends, by hand |
| NVIDIA from the V100 on (CUDA, sm_70), AMD (HIP), Intel Arc (SYCL) | being finished: the kernels are written and compile-checked, and plan step 9 runs them on the test PCs |
| macOS | not supported: the setup says so and stops |

## The files

Unsloth's 23 GGUF quants, all of the same model, at one pinned revision of
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`85a51187`). A quant's last part is
its engram table; the sizes below are the files' sizes in GB (the setup rounds the total to whole GB): the main
file(s) (what goes to the GPUs, or to RAM), the engram table (kept in RAM), and the whole download.

The setup downloads the weights from that repo and the side files - the engram table each quant reads, the MTP file
and the vision files - from Maya's own copy of them,
[peasantsmith/Qwen4-35B-A3B-Maya-GGUF](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-Maya-GGUF)
(`19701451`): the same files, byte for byte, so the sizes and sha256 are the same. The table arrives as a file of its
own (`engram/<type>.gguf_file`), which the engine reads with `--ple`, so the quant's last part is not downloaded; a
quant already installed with that part keeps it and downloads nothing more. The drafter and the projector are
recorded there from the same revision for the flags that take them: the Q8_0 MTP file once the engine has `--mtp`,
the projector once `--serve` reads pictures (it takes `--mmproj` with `--encode-image` today, so the setup fetches
neither and the model reads text).

| Quant | Setup id (`--model`) | Main file(s) | Engram table | Download |
| --- | --- | ---: | ---: | ---: |
| **UD-IQ1_S** | `qwen4-ud-iq1_s` | 9.8 GB | 11.5 GB | 21.3 GB |
| **UD-IQ1_M** | `qwen4-ud-iq1_m` | 10.8 GB | 11.5 GB | 22.3 GB |
| **UD-IQ2_XXS** | `qwen4-ud-iq2_xxs` | 11.9 GB | 11.5 GB | 23.4 GB |
| **UD-IQ2_XS** | `qwen4-ud-iq2_xs` | 13.0 GB | 11.5 GB | 24.5 GB |
| **UD-IQ2_S** | `qwen4-ud-iq2_s` | 14.0 GB | 11.5 GB | 25.5 GB |
| **UD-IQ2_M** | `qwen4-ud-iq2_m` | 15.1 GB | 11.5 GB | 26.6 GB |
| **UD-Q2_K_XL** | `qwen4-ud-q2_k_xl` | 16.2 GB | 11.5 GB | 27.7 GB |
| **UD-IQ3_XXS** | `qwen4-ud-iq3_xxs` | 17.2 GB | 11.5 GB | 28.7 GB |
| **UD-IQ3_S** | `qwen4-ud-iq3_s` | 18.3 GB | 11.5 GB | 29.8 GB |
| **UD-Q3_K_XL** | `qwen4-ud-q3_k_xl` | 19.4 GB | 11.5 GB | 30.9 GB |
| **UD-IQ4_XS** | `qwen4-ud-iq4_xs` | 20.5 GB | 11.5 GB | 32.0 GB |
| **UD-IQ4_NL** | `qwen4-ud-iq4_nl` | 21.6 GB | 11.5 GB | 33.1 GB |
| **UD-Q4_K_S** | `qwen4-ud-q4_k_s` | 22.7 GB | 11.5 GB | 34.2 GB |
| **UD-Q4_K_M** | `qwen4-ud-q4_k_m` | 23.7 GB | 11.5 GB | 35.2 GB |
| **UD-Q4_K_XL** | `qwen4-ud-q4_k_xl` | 24.7 GB | 11.5 GB | 36.2 GB |
| **UD-Q5_K_S** | `qwen4-ud-q5_k_s` | 25.9 GB | 15.4 GB | 41.3 GB |
| **UD-Q5_K_M** | `qwen4-ud-q5_k_m` | 27.0 GB | 15.4 GB | 42.4 GB |
| **UD-Q5_K_XL** | `qwen4-ud-q5_k_xl` | 27.8 GB | 15.4 GB | 43.2 GB |
| **UD-Q6_K** | `qwen4-ud-q6_k` | 29.2 GB | 21.8 GB | 50.9 GB |
| **UD-Q6_K_XL** | `qwen4-ud-q6_k_xl` | 30.5 GB | 21.8 GB | 52.2 GB |
| **Q8_0** | `qwen4-q8_0` | 38.2 GB | 21.8 GB | 60.0 GB |
| **UD-Q8_K_XL** | `qwen4-ud-q8_k_xl` | 40.5 GB | 21.8 GB | 62.3 GB |
| **BF16** | `qwen4-bf16` | 71.9 GB | 41.0 GB | 112.8 GB |
| **EXL3-4.0bpw** (needmorevramog's EXL3, [below](#the-exl3-quant)) | `qwen4-exl3-4.0bpw` | 20.3 GB | 10.6 GB | 30.9 GB |
| **FITQ-4.0bpw** (peasantsmith's FITQ, [below](#the-fitq-quant)) | `qwen4-fitq-4.0bpw` | 19.6 GB | 10.6 GB | 30.2 GB |

The engram table is IQ4_NL up to UD-Q4_K_XL (11.5 GB), Q5_1 in the UD-Q5_K ones (15.4 GB), Q8_0 from UD-Q6_K up
(21.8 GB) and BF16 in the BF16 quant (41.0 GB). Every file is pinned by size and sha256 in
`tools/qwen4/download.json`; the setup checks each one after the download and when a copy is already in the folder.
The folder mirrors the repo - `<quant>/` with the parts, `engram/` and `MTP/` when those options are downloaded,
`mmproj-*.gguf`, and `maya-qwen4moe/` for the tokenizer and the calibration file - so a folder that
`hf download --local-dir` filled is used in place.

### The EXL3 quant

needmorevramog's [EXL3 4.0 bpw quant](https://huggingface.co/needmorevramog/Qwen4-35B-A3B-exl3-4.0bpw) (`7ac74e66`,
Apache-2.0) is an option beside the GGUFs: `--model qwen4-exl3-4.0bpw` (or `--qwen4moe-quant EXL3-4.0bpw`), or its
row on the Models page. EXL3 is exllamav3's format: 4.0 bits a weight, the head at 8 bits. The setup mirrors its repo
into `<model folder>/EXL3-4.0bpw/` (every file but the model card, each pinned by size and sha256 in
`tools/qwen4/download.json`, under `exl3`), and the config gives the engine that folder: `--model <folder>`. The engine
reads its three model files (20.3 GB, what goes to the GPUs), its own n-gram table `ngram_embedding.safetensors`
(10.6 GB, kept in RAM like a GGUF's table) and the MTP block from the same folder, so the engram-table and MTP-file
options do not apply to it. Pictures use the same `mmproj-F16.gguf` as the GGUFs. It runs where the GGUFs run: NVIDIA
from V100, and AMD, or the CPU without a supported GPU. The setup never suggests it; pick it by name.
`--model-dir` also takes a copy of that folder you already have (the folder itself, or the model folder holding it).
The tokenizer is read from the folder's `tokenizer.json`; the chat template is the one the GGUFs carry
(`tools/qwen4/chat_template.jinja`) unless you put one beside the model, because the folder's own
`chat_template.jinja` is a different version of it.

How the engine reads EXL3 (the tile format, the codebooks, the map to the GGUF's tensors, the GPU kernels) and what
it was checked against is in [qwen4moe/EXL3.md](qwen4moe/EXL3.md). Against exllamav3's own run of the same quant
(1,020 positions of code and prose): mean KL 0.021, the same top token 94 %, perplexity 5.48 to exllamav3's 5.50. On
one RTX 5060 Ti 16 GB (about 18 % of the routed experts in RAM) it decodes at about 16 tokens/s, faster than
UD-Q4_K_M on the same card (8.7), whose larger files leave twice as many experts in RAM.

### The FITQ quant

The [FITQ 4.0 bpw quant](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ) (`8f084fb1`, subfolder
`Qwen4-35B-A3B-FITQ-4.0bpw/`, quantized by needmorevram, Apache-2.0) is an option beside the GGUFs and the EXL3 quant:
`--model qwen4-fitq-4.0bpw` (or `--qwen4moe-quant FITQ-4.0bpw`), or its row on the Models page. FITQ is Morrowmake's
format: the routed experts at 4.0 bits a weight (each expert its own code, 3 to 6 bits), the attention and
linear-attention projections packed, the head and the attention output at 8 bits, the router and the shared experts kept
exact, all in one file, `model.fitq`. The setup downloads the quant's folder into `<model folder>/FITQ-4.0bpw/` (each
file pinned by size and sha256 in `tools/qwen4/download.json`, under `fitq`), and the config gives the engine that
folder: `--model <folder>`. Of the file's 30.2 GB, 19.6 GB are what goes to the GPUs; its n-gram table (10.6 GB) and its
MTP block are in the same file, so the engram-table and MTP-file options do not apply to it. Pictures use the same
`mmproj-F16.gguf` as the GGUFs; the tokenizer and template are taken as for the EXL3 quant. It runs on NVIDIA and AMD
(the CUDA and HIP kernels), or the CPU; not on Intel GPUs yet. The setup never suggests it; pick it by name.
`--model-dir` also takes a copy of that folder you already have.

How the engine reads FITQ and what it was checked against is in [qwen4moe/FITQ.md](qwen4moe/FITQ.md): against the BF16
model (2,044 WikiText-2 positions) mean KL 0.062 and the same top token 90 %, as good as FITQ's own reference. On two
RTX 5060 Ti 16 GB (`--gpus 0,1 --tp 2`: the heads split, every expert in VRAM) it reads a 4K-token prompt in 12.7 s
and writes 23-41 tokens/s; on one of them (experts in RAM, the hot cache moving the busy ones into VRAM) 18.6 s and
17.5-24.7 tokens/s.

## Setting it up

```sh
./maya.sh --setup --model qwen4-ud-q4_k_xl                       # UD-Q4_K_XL, 36 GB to download
./maya.sh --setup --model qwen4                                  # asks which quant and the context
./maya.sh --setup --model qwen4 --qwen4moe-quant UD-Q6_K         # a quant by name
./maya.sh --setup --model qwen4 --model-dir /path/to/Qwen4-35B-A3B   # GGUF files you already have
./maya.sh --setup --model qwen4-exl3-4.0bpw                      # the EXL3 4.0 bpw quant, 31 GB to download
./maya.sh --setup --model qwen4-fitq-4.0bpw                      # the FITQ 4.0 bpw quant, 30 GB to download
```

On Windows: `START-MAYA.bat --setup --model ...`, the same way. The setup checks the PC first, and it needs one of
Maya's GPUs even though the engine [computes on the CPU](#where-it-runs) today: on a PC with no such card it stops at
that check. `--model qwen4-ud-q4_k_xl` and
`--qwen4moe-quant UD-Q4_K_XL` name the same quant, in any case; `--model qwen4` alone leaves it to the question.
`--model-dir` takes the folder with the files (a split quant's part 1 is what the engine is given: `--model` in its
config), and a dense Qwen4 file there is refused.

The setup runs the steps every Maya model's does: it checks the PC, asks the choices, builds the engine
(`build/maya-qwen4moe`), downloads what is missing (the disk is checked first, every file's sha256 after), writes the
tokenizer and the chat template from the GGUF into `<model folder>/maya-qwen4moe/tokenizer` (a
`chat_template.jinja` you put beside the model wins), writes the config `maya-qwen4-ud-q4_k_xl.json` and its start
script `run-maya-qwen4-ud-q4_k_xl.sh`, and starts the dashboard. Downloaded models go to
`Maya-data/models/Qwen4-35B-A3B/` beside the Maya folder unless `--models-dir` says where.

Later runs start it again: `./maya.sh` (or the start script), on the port the config has, 8080 by default. The
dashboard shows the model as "Qwen4-35B-A3B · UD-Q4_K_XL", and the API calls it `qwen4-35b-a3b`. `--yes` takes every
suggested answer, `--context` the context, `--calibrate` clears what the engine measured on this PC, `--bench` runs
its standard speed test, and `--check --model qwen4` only checks the PC and prints which quant it would suggest.

## What it suggests for a PC

With no quant named, the setup suggests the largest of the 23 (up to UD-Q8_K_XL; BF16 is chosen by name only) whose
main file fits the GPUs with room kept for the context - 6.5 GB beside a 32K context, half a GB more for every
further 32K. The engram table never goes to a GPU: it stays in RAM, where only 16 of its rows are read per token.
If no main file fits the GPUs, it suggests UD-Q4_K_XL with part of its experts in RAM where VRAM and RAM hold it,
else the largest one that fits (plan section 6, D7). The EXL3 quant is never suggested. The starting points until
plan step 9 measures them:

| PC | The quant the setup suggests |
| --- | --- |
| one V100 32 GB | UD-Q4_K_XL, main file 24.7 GB |
| two or three V100s, or a 192 GB unified-memory PC | UD-Q8_K_XL, 40.5 GB |
| a 12 GB Arc B580 with 64 GB of RAM | UD-Q4_K_XL, part of the experts in RAM |

Today the engine is on the CPU, where the question is RAM instead: the setup says how many GB of files there are
against this PC's RAM, and what does not fit is read from the drive - the setup asks for a fast NVMe SSD there.

## Drafting

Every main file carries the model's MTP block, and that block is the default drafter (plan section 6, D8). The 2.0 GB
Q8_0 MTP file of the repo is the option (`--qwen4moe-mtp q8`); it becomes the default for some quants only if
measurements show that it drafts better, which they have not. The setup takes `--drafting off`, `on` or `mtp`
(otherwise `auto`, so `--drafting off` skips it) and writes the choice into the config: `auto` is meant to measure once
on this PC whether drafting pays and keep the answer in
`<model folder>/maya-qwen4moe/qwen4moe-calibration-<quant>.txt`.

Nothing drafts on this branch yet: the CPU backend drafts nothing, so whatever the flag, the start logs
`drafting: off - the CPU backend drafts nothing (--drafting auto)`, `--cal-file` says "nothing to measure on the CPU
backend", and INFO reports `spec=off mtp=0`.

## Pictures

`mmproj-F16.gguf` (0.9 GB) is the default vision file: Volta has no BF16, and F32 (1.8 GB) doubles the size for no
gain (plan section 6, D9). BF16, F32 and off are offered too (`--qwen4moe-vision`, `--no-vision`). The Qwen3-VL tower
and the mmproj loader are in the engine and checked against llama.cpp's own outputs on tiny pictures, but the engine
cannot be given an mmproj yet, so the setup's picture step writes "pictures: off - this engine reads no pictures
yet: the model reads text only", and a picture sent to the server is refused.

## Context and memory

The default context is 32K - the engine starts at `min(32768, the trained context)`. The setup and the Models page
offer 8K to 1M, and past 32K the page says untested: no longer context has been run end to end yet.

The CPU reference keeps the whole conversation state in FP32: about 47 KB a token (the K and V of the ten attention
layers, their raw indexer keys and the pooled keys) plus a fixed 63 MiB a conversation (the thirty DeltaNet states,
the PLE history and the last hidden row). 32K is about 1.5 GiB of RAM, 128K about 5.8 GiB, 1M about 46 GiB. The start
line's `kv_cap` gives the figure for the context this PC was set up with. `--kv q8` is written into the config by the
Models page, but the reference stores FP32 whatever the flag says; the 8-bit cache belongs to the GPU backends.

## The APIs

The same server as every Maya model: OpenAI's Chat Completions and Responses, Anthropic's Messages, streamed or not,
at `/v1/chat/completions`, `/v1/responses` and `/v1/messages` (the model's id is `qwen4-35b-a3b`), plus `/v1/models`
and `/health`.

- **Tool calls** in the model's own form (`<tool_call>` blocks of `<function=...>` and `<parameter=...>`), read back
  into each API's tool-call form. Parallel calls keep their ids, and their results go back to the model in the order
  of the calls, whatever order the client sends them in; a parameter's value is typed by the tool's schema, so a
  string stays a string. `tool_choice` `required`, or a named function, is written into the prompt and turns thinking
  off for that turn.
- **Thinking** comes out of the compact `<think>...</think>` block as `reasoning_content`, Responses' reasoning items
  and Anthropic's thinking blocks. Four levels: off (also `none`, `minimal`, `no_think`), low, high (the model's own
  default) and max (`xhigh`); `medium` is read as high. The level is the system turn's "Reasoning effort is set to X."
  line. A thinking budget is closed at the end of a sentence or a line, not mid-word, and the answer goes on from
  there; on this branch the server does the closing (the engine's own soft close, `think_soft`, is a later key -
  [PROTOCOL.md](qwen4moe/PROTOCOL.md) 6.4).
- **Sampling and stops**: temperature, top-p, top-k, min-p, the three penalties with `penalty_last_n`, `seed`,
  `logit_bias`, stop sequences and logprobs. Where an answer ends is llama.cpp's end set for the Qwen4 vocabulary
  (five ids by default: 248044 `<|endoftext|>`, 248046 `<|im_end|>`, and the FIM pad, repo and file-separator
  specials 248063 to 248065); the server's stop ids and its finish reasons (`stop`, `length`) are built from
  that same set, which the engine reports in `INFO eos=`.
- **The conversation cache**: restore points at the prompt's turn boundaries, so a repeated prompt reuses what the
  engine holds (the `qwen4moe serve:` log line's `reused`), and the kept conversations are written when the engine
  quits (`MAYA_Q4_SLOT_KEEP=1`).
- **Refusal ablation** (`"ablate": true` on a request, or the Models page's switch): the setup downloads the model's
  direction file (`Qwen4-35B-A3B-refusal-direction.gguf`, a few KB, from Maya's repo's `refusal-directions/`;
  `--ablation off` skips it), loaded and off by default, projected on the CPU, CUDA, HIP and SYCL backends
  ([SETTINGS.md](SETTINGS.md#refusal-ablation-per-request-ablate)). A request without it gets the same tokens as
  with no direction file loaded.
- The **loop guard** is on by default, as for every model; one answer at a time; audio is refused with a 400 ("audio
  is not supported for Qwen4"), and pictures until the vision file reaches the engine.

## Not yet

**Being finished** - in progress, and they come before this engine merges:

- **The GPU backends**: NVIDIA (CUDA) runs here - one GPU or several (`--gpus 0,1`: expert parallel; `--tp N`: the
  heads split), KV streaming, the hot cache, decode graphs ([qwen4moe/FITQ.md](qwen4moe/FITQ.md) 5); AMD (HIP)
  shares its code and is not run on hardware yet; Intel Arc (SYCL) runs text, not the FITQ quant.
- **The real files**: the FITQ 4.0 bpw quant, the EXL3 4.0 bpw quant and unsloth's UD-Q4_K_XL answer on this
  branch (FITQ: KL 0.062 against BF16); every one of the 23 GGUF quants must load and answer before the merge (plan
  step 9, D3).
- **Drafting**: MTP and prompt-lookup drafting work on the CPU and the GPU (the same greedy tokens as without);
  `--drafting auto` drafts on a GPU and measures each choice when the server sends draft ids.
- **Pictures**: `--mmproj mmproj-BF16.gguf` reads pictures on the CPU and the GPU backends (the tower runs on the
  CPU; its rows go to whichever backend reads the text); the tower on the GPU and video are not built.

**These may follow the merge** (plan section 6, D3):

- the networked part server;
- the mixed AMD + NVIDIA helper GPU;
- the aarch64 and ppc64le CPU lanes;
- the check modes of plan 3A that are not here yet: `--multi-check`, `--marks-check` and `--spec-eval`, `--pack-info`;
- drafting and pictures on Intel GPUs.

**Also not on this branch:**

- control vectors (`cvec`);
- prompt-lookup (suffix n-gram) drafting;
- another engram table, or the Q8_0 MTP file: `--qwen4moe-engram` and `--qwen4moe-mtp q8` need `--ple` and `--mtp` in
  the engine's `--help`, and it has neither, so it reads the table in the quant's own last part and the MTP block of
  the main file (the setup says so when one of them is asked for).
