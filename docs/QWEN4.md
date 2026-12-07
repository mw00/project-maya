# Qwen4-35B-A3B

**[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Qwen; 35 B parameters, about 3 B active for a token,
Apache-2.0) runs on its own engine, `maya-qwen4moe` (`src/qwen4moe/`), written from scratch for this model:
llama.cpp's PR #33626 at commit `c1ba741d` is its specification, and [qwen4moe/SPEC.md](qwen4moe/SPEC.md) gives the
maths in our words. It reads unsloth's GGUF quants in place - the files are not converted and no pack is built.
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

The engine has a CPU reference and native CUDA, HIP and SYCL backends. Which GPU backend is available depends on
the build: `maya-qwen4moe --backends` reports its compiled backends, and the engine's `--backend` selects one.
The setup maps Maya's selected hardware backend to one the engine carries, otherwise to the CPU; inspect the
generated config and startup log when diagnosing a slow start. The setup's PC checks and the engine's backend
selection are separate steps.

Real GGUF inference is available: v1.2.5 has been exercised on an SM80 CMP170HX with UD-Q4_K_XL, GPU experts and Q8 KV,
the n-gram table in RAM, and native API answers. This is one hardware/quant qualification, not evidence that every
quant or backend has been tested. Source-build settings and per-backend capabilities still matter.

| | |
| --- | --- |
| Linux, x86-64 CPU | the FP32 reference, with the CPU lanes this build and processor support |
| Windows | the engine's Windows layer and the setup's `START-MAYA.bat` are in the tree; the Windows CI job builds the CPU path and compile-checks the GPU backends, by hand |
| NVIDIA (CUDA), AMD (HIP), Intel Arc (SYCL) | native backends selected from those compiled into the engine; hardware and feature coverage are backend-specific |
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

The engram table is IQ4_NL up to UD-Q4_K_XL (11.5 GB), Q5_1 in the UD-Q5_K ones (15.4 GB), Q8_0 from UD-Q6_K up
(21.8 GB) and BF16 in the BF16 quant (41.0 GB). Every file is pinned by size and sha256 in
`tools/qwen4/download.json`; the setup checks each one after the download and when a copy is already in the folder.
The folder mirrors the repo - `<quant>/` with the parts, `engram/` and `MTP/` when those options are downloaded,
`mmproj-*.gguf`, and `maya-qwen4moe/` for the tokenizer and the calibration file - so a folder that
`hf download --local-dir` filled is used in place.

## Setting it up

```sh
./maya.sh --setup --model qwen4-ud-q4_k_xl                       # UD-Q4_K_XL, 36 GB to download
./maya.sh --setup --model qwen4                                  # asks which quant and the context
./maya.sh --setup --model qwen4 --qwen4moe-quant UD-Q6_K         # a quant by name
./maya.sh --setup --model qwen4 --model-dir /path/to/Qwen4-35B-A3B   # GGUF files you already have
```

On Windows: `START-MAYA.bat --setup --model ...`, the same way. The setup checks the PC first; the engine's compiled
backends then determine its compute path ([where it runs](#where-it-runs)). `--model qwen4-ud-q4_k_xl` and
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

With no quant named, the setup uses its fit planner to suggest a quant up to UD-Q8_K_XL; BF16 is chosen by name.
The estimate accounts for the compute card, KV format, context, working memory and RAM headroom. It keeps at least
a 256K context in the suggestion's fit calculation. The engram table remains on the host, with 16 rows read per token.

In v1.2.5 the GPU backend computes on the first selected card: do not add several discrete cards' VRAM to predict
which quant fits. The setup's `engine_cards()` follows that single-card scope. Experts that do not fit can use the
host tiers; inspect actual expert placement and memory at startup rather than treating a download size as VRAM use.
CPU fallback has a different RAM and throughput budget.

## Drafting

Every main file carries the model's MTP block, used by native MTP drafting (plan section 6, D8). The separately
catalogued Q8_0 MTP file needs an engine with an external `--mtp` option; the v1.2.5 CLI does not advertise that
option, so it must not be confused with the working in-model MTP block. The setup takes `--drafting off`, `on` or `mtp`
(otherwise `auto`, so `--drafting off` skips it) and writes the choice into the config: `auto` is meant to measure once
on this PC whether drafting pays and keep the answer in
`<model folder>/maya-qwen4moe/qwen4moe-calibration-<quant>.txt`.

Native MTP drafting and prompt lookup are implemented. The engine accepts `--drafting off|mtp|lookup|mtp+lookup`
as well as `auto` and `on`; a backend must expose the required draft capability. The CPU reference can also expose
the loaded MTP block. Read the actual offered/accepted draft counters when comparing settings.

The v1.2.5 multi-slot serving path is a separate limitation: `--parallel` above one does not instantiate the
single-slot speculative decoder, even when INFO reports MTP enabled. An MTP capability flag alone therefore does
not prove that a concurrent run drafted tokens. Qualify output parity and actual drafting for the chosen path.

## Pictures

`mmproj-F16.gguf` (0.9 GB) is the default vision file: Volta has no BF16, and F32 (1.8 GB) doubles the size for no
gain (plan section 6, D9). BF16, F32 and off are offered too (`--qwen4moe-vision`, `--no-vision`). The Qwen3-VL tower
and the mmproj loader are in the engine; `--mmproj` and `--encode-image` are accepted options. The setup can write
the projector into the config. Image generation additionally requires a backend that accepts embedding inputs:
the CPU reference exposes that capability, while the v1.2.5 device backend rejects embedding rows. A text-only
config or an unsupported backend should not be presented as a qualified vision run.

## Context and memory

The setup defaults to 128K context and Q8 KV, with choices from 8K to the model's native 1M. The standalone engine's
fallback context is separate from the setup's explicit `--ctx` argument. A configured limit is not a measured
quality result at that length. With several slots, distinguish the per-sequence limit from a shared token pool.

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
  there. The engine's native budget and soft-close keys are documented in
  [PROTOCOL.md](qwen4moe/PROTOCOL.md).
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
- The **loop guard** is on by default, as for every model; audio is refused with a 400 ("audio is not supported for
  Qwen4"). Multiple conversation slots are available through `--parallel`; that does not itself guarantee batched
  GPU computation. Picture support depends on the projector and the backend's embedding-input capability.

## Current limits

- **Multi-GPU:** the released v1.2.5 Qwen4 device backend uses one card. Layer splitting, tensor parallelism and
  expert parallelism from separate author branches must not be described as released capabilities.
- **Parallel drafting:** the multi-slot limitation described above is distinct from single-slot MTP and lookup.
- **Vision and other backends:** compiled options are not evidence of an end-to-end hardware qualification;
  check the backend's capabilities and the matching tests.
- **Coverage:** a run with one quant or one context does not validate all 23 quants or a full 1M conversation.

Alternative PLE tables are accepted through `--ple`. A separate Q8_0 MTP file remains gated by the built engine's
options: v1.2.5 has in-model MTP drafting but no external `--mtp` flag. [QWEN4MOE_PLAN.md](QWEN4MOE_PLAN.md) retains
the development plan; its pre-merge checklist is not a current feature matrix.
