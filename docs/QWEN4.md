# Qwen4-35B-A3B

**[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Qwen; 35 B parameters, about 3 B active for a token,
Apache-2.0) runs on its own engine, `maya-qwen4moe` (`src/qwen4moe/`), written from scratch for this model:
llama.cpp's PR #33626 at commit `c1ba741d` is its specification, and [qwen4moe/SPEC.md](qwen4moe/SPEC.md) gives the
maths in our words. It reads Maya's recommended FITQ 4.0 bpw quant ([qwen4moe/FITQ.md](qwen4moe/FITQ.md)) as well as unsloth's and ISTA-DASLab's GGUF quants in place - the files are not converted and no pack is built.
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

The engine runs on **NVIDIA GPUs (CUDA, from the V100 / `sm_70` on)**, **AMD Radeon GPUs on Linux (HIP)**, **Intel Arc discrete GPUs (SYCL, preview)**, and **x86-64 CPUs** (Linux and Windows). On NVIDIA and AMD, several cards can share a model through automatic layer splitting (`--gpus`, `--layer-split auto`).

| | |
| --- | --- |
| NVIDIA (`sm_70` and newer, CUDA) | one GPU, or several cards sharing the model via layer split; Linux and Windows |
| AMD Radeon / Ryzen AI Max (HIP) | Linux; one or several GPUs via layer split |
| Intel Arc discrete GPUs (SYCL, preview) | Battlemage (`bmg_g21`) and Alchemist (`acm_g10`), Windows and Linux (WSL2); Level Zero by default |
| Linux / Windows x86-64 CPU | runs without a GPU, or holds overflow experts in RAM when a quant does not fit VRAM |
| macOS | not supported: the setup says so and stops |

For a source build, `maya-qwen4moe --backends` lists the compiled backends and `--backend` selects one. Check the
generated config and startup log when diagnosing unexpected CPU execution: the setup's hardware detection and
the engine's compiled backend selection are separate steps. One hardware/quant qualification does not validate
every listed backend, quant or full 1M conversation.

## The files

**Recommended:** [peasantsmith/Qwen4-35B-A3B-FITQ](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ) (`FITQ-4.0bpw`, setup id `qwen4-fitq-4.0bpw`, 30.2 GB in one `model.fitq` file including its 10.6 GB 4-bit n-gram table and built-in MTP draft layer; see [qwen4moe/FITQ.md](qwen4moe/FITQ.md)).

Unsloth's 23 GGUF quants at one pinned revision of
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`85a51187`), plus four GSQ-RCO quants from
[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (`59927ab1`). A quant's last part is
its engram table (unsloth) or the standalone table from Maya's repo (ISTA-DASLab); the sizes below are the files' sizes in GB (the setup rounds the total to whole GB): the main
file(s) (what goes to the GPUs, or to RAM), the engram table (kept in RAM), and the whole download.

The setup downloads the weights from unsloth's or ISTA-DASLab's repo and the side files - the engram table each quant reads, the updated Q8_0 MTP drafter (`MTP/mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf`; for a FITQ quant by default when the whole model fits in VRAM with it, or when asked for) and the vision projector (`mmproj-*.gguf`) - from Maya's own repo,
[peasantsmith/Qwen4-35B-A3B-Maya-GGUF](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-Maya-GGUF). The engram table arrives as a file of its
own (`engram/<type>.gguf_file`), which the engine reads with `--ple`, so unsloth's quant's last part is not downloaded; a
quant already installed with that part keeps it and downloads nothing more. ISTA-DASLab's four GSQ-RCO quants pair with Maya's Q8_0 engram table (`engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`).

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

And ISTA-DASLab's four GSQ-RCO quants (paired with Maya's Q8_0 engram table):

| Quant | Setup id (`--model`) | Main file | Engram table | Download |
| --- | --- | ---: | ---: | ---: |
| **GSQ-RCO-IQ2_S** | `qwen4-gsq-rco-iq2_s` | 13.4 GB | 21.8 GB | 35.2 GB |
| **GSQ-RCO-Q2_K_XL** | `qwen4-gsq-rco-q2_k_xl` | 14.5 GB | 21.8 GB | 36.2 GB |
| **GSQ-RCO-IQ3_XXS** | `qwen4-gsq-rco-iq3_xxs` | 15.5 GB | 21.8 GB | 37.3 GB |
| **GSQ-RCO-IQ3_S** | `qwen4-gsq-rco-iq3_s` | 16.6 GB | 21.8 GB | 38.4 GB |

The engram table is IQ4_NL up to UD-Q4_K_XL (11.5 GB), Q5_1 in the UD-Q5_K ones (15.4 GB), Q8_0 from UD-Q6_K up
(21.8 GB) and BF16 in the BF16 quant (41.0 GB). Every file is pinned by size and sha256 in
`tools/qwen4/download.json`; the setup checks each one after the download and when a copy is already in the folder.
The folder mirrors the repo - `<quant>/` with the parts, `engram/` and `MTP/` when those options are downloaded,
`mmproj-*.gguf`, and `maya-qwen4moe/` for the tokenizer and the calibration file - so a folder that
`hf download --local-dir` filled is used in place.

## Setting it up

```sh
./maya.sh --setup --model qwen4-fitq-4.0bpw                      # FITQ 4.0 bpw (recommended), 30.2 GB to download
./maya.sh --setup --model qwen4-ud-q4_k_xl                       # UD-Q4_K_XL GGUF, 36 GB to download
./maya.sh --setup --model qwen4                                  # asks which quant and the context
./maya.sh --setup --model qwen4 --qwen4moe-quant UD-Q6_K         # a quant by name
./maya.sh --setup --model qwen4 --model-dir /path/to/Qwen4-35B-A3B   # GGUF files you already have
```

On Windows: `START-MAYA.bat --setup --model ...`, the same way. `--model qwen4-ud-q4_k_xl` and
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

## Drafting

Every main file carries the model's MTP block (`blk.40`), and Maya also hosts the updated 2.0 GB Q8_0 MTP drafter (`MTP/mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf`, passed via `--mtp`). For the GGUF quants the setup defaults to the updated Q8_0 drafter (`--qwen4moe-mtp q8`), sharing matching embedding and output weights with the trunk to keep extra VRAM low; `--qwen4moe-mtp builtin` keeps the main file's built-in MTP block. For a FITQ quant the setup defaults to the Q8_0 drafter file where the whole model fits in VRAM with it, and to the MTP layer inside `model.fitq` otherwise (downloading no drafter file); `--qwen4moe-mtp q8` and `--qwen4moe-mtp builtin` choose either one by hand ([qwen4moe/FITQ.md](qwen4moe/FITQ.md)). The default draft window is `4` (up to 3 drafted tokens per step), and `--drafting auto` measures the best drafting mode and window on your PC and saves it to `<model folder>/maya-qwen4moe/qwen4moe-calibration-<quant>.txt` (`--drafting off` disables drafting; on 12 GB Intel Arc cards drafting defaults to off).

## Pictures

`mmproj-F16.gguf` (0.9 GB) is the default vision file: Volta has no BF16 arithmetic, and F32 (1.8 GB) doubles the size for no
gain (plan section 6, D9). `BF16`, `F32` and `off` are offered too (`--qwen4moe-vision`, `--no-vision`). All backends accept pictures with `--mmproj`.

With the CUDA or HIP backend, `MAYA_Q4_VISION_GPU=on` (or the engine option `--vision-gpu on`; off by default) runs the patch embedding, transformer blocks and merger on
the first selected GPU. In serving, this is the text backend's effective selection (including automatic selection
when `--gpus` is omitted), not necessarily device 0; explicit `--gpus` order is preserved. Standalone
`--encode-image`, which does not load a text backend, uses the first `--gpus` device or device 0 if omitted.
Resizing and input preparation stay on the CPU. The tower streams the weights in
chunks and releases its working buffers after each picture, reusing a device stream. Every matmul uses the
engine's own GEMM. CUDA defaults to FP22 where supported; HIP defaults to the canonical GEMM.
`MAYA_Q4_VISION_GEMM=fp22` explicitly opts into FP22 on supported HIP WMMA hardware.
For serving with GPU vision enabled, `MAYA_Q4_VISION_GPU_REQUIRED=1` rejects an image if the tower cannot run on the GPU
instead of silently encoding it on the CPU. The Monitor reports the last image's actual encoding device.
Resizing and input preparation still run on the CPU.
The engine sizes the attention tile from free VRAM after allowing for `--reserve-gb` (default 512 MiB).
If even the smallest tile will not fit, the same picture is encoded on the CPU. The next picture can use the GPU.
The engine log gives the device for each new picture and the reason for a fallback. Check that line for the
actual device; the startup message only describes the configured preference.

For CPU, SYCL, Metal and `--repeatable`, the tower stays on the CPU. CUDA and HIP also use CPU vision unless explicitly enabled.
FP32 products are accumulated in a different order on the GPU and rounding can change the rows and generated text.
Real-projector numerical parity, before/after timing and peak-VRAM measurements still need hardware validation for this branch.
For a standalone check, use `--encode-image` with the same projector, image and size twice, once with each setting.
See [picture switches](qwen4moe/SWITCHES.md#pictures) and `q4_test_vision` for the CPU/GPU comparison.

## Experts placed by use

The model has 256 routed experts in each layer and uses 8 of them for a token. When your GPUs cannot hold all of them,
maya-qwen4moe keeps the ones the model picks most in VRAM and the rest in RAM, and moves them as the subject of the
conversation changes, so the experts the model needs now are the ones on the card. The answers are the same as with any
other placement. This applies to the GGUF quants and to FITQ alike, on NVIDIA, AMD and Intel GPUs. It does nothing when
every expert fits in VRAM, and the CPU-only path has no VRAM to place them in.

**What it keeps.** The counts of which experts were picked are the expert profile, one file a quant beside the
calibration file: `<model folder>/maya-qwen4moe/expert-profile-<quant>.bin` (`expert-profile.bin` for a GGUF of your
own). It is written while the model runs (after the first stretch of use, then each time the counted steps have
doubled) and when the engine stops, and read at the next start. Older use fades, so the profile follows what you do now.
Deleting the file starts it again from nothing (the next start places by position).

**What the start line says** (the engine's `maya-qwen4moe: backend ...` line in the log, after the count of routed
experts in VRAM and in RAM):

| When | The start line says |
|---|---|
| First start (no profile yet) | `experts placed by position for this first start, then by use, and moved between VRAM and RAM as use shifts` |
| A profile from earlier starts | `experts placed by the use this PC has seen and moved between VRAM and RAM as use shifts` |
| No calibration file in the config | `experts placed by position and moved between VRAM and RAM as use shifts; no calibration file is set, so the use is not kept and the next start places by position again` |
| The profile cannot be written | the line above it, then `; the use cannot be kept for the next start (<why>)` |
| Exact mode (`--repeatable`) | `experts placed by position and not moved (exact mode has no placement by use)` |
| Switched off | `experts placed by position and not moved (placement by use is switched off)` |
| Every expert fits in VRAM | nothing about placement: no expert is in RAM |

With FITQ the line usually goes on with `idle prompt scratch and unused attention cache lent to experts`: VRAM that is
idle most of the time holds extra experts too (`MAYA_Q4_GPU_EXPERT_LEND`).

**Several cards.** The line starts with the cards (`2 GPUs: [0] ... [1] ...`) and then reads the same way. Each card
holds the layers the split gave it, and keeps the most used experts of those layers in its VRAM; an expert moves between
its card and RAM, never from one card to another.

**Turning it off.** `MAYA_Q4_GPU_EXPERT_SWAP=off` in the environment (or in the config's `env` entries): the experts
are placed by their position in the file and stay there, and no profile is read or written. Exact mode never places by
use. Every other switch of the engine: [qwen4moe/SWITCHES.md](qwen4moe/SWITCHES.md).

**Small cards.** On an 8, 12 or 16 GB card the recommended FITQ quant runs with the experts that do not fit in RAM,
placed this way; no smaller quant is needed. What to expect, and which switches matter:
[qwen4moe/FITQ.md](qwen4moe/FITQ.md), "Small cards".

## Large GPUs

On a GPU of more than 80 compute units (SMs on NVIDIA, CUs on AMD, Xe-cores on Intel), the engine sizes its prompt,
decode and attention launches from the card's unit count, so a large card is kept busy. This is on by default
(`MAYA_Q4_GPU_SCALE=auto`); a GPU of 80 units or fewer runs exactly as before. `MAYA_Q4_GPU_SCALE=off` keeps the fixed
sizes on every card. The start line shows the state: `scale auto:on` or `scale auto:off`.

## Context and memory

The setup defaults to **128K context and Q8 KV** (`DEFAULT_CONTEXT` and `DEFAULT_KV` in
`tools/qwen4moe_setup.py`), with choices from 8K to the model's native 1M. The standalone engine's fallback context
is separate from the setup's explicit `--ctx` argument. A configured limit is not a measured quality result at that
length; qualify the chosen quant, backend and drafting mode. With several slots, distinguish the per-sequence
limit from the aggregate cache allocation.

The CPU reference keeps the whole conversation state in FP32: about 47 KB a token (the K and V of the ten attention
layers, their raw indexer keys and the pooled keys) plus a fixed 63 MiB a conversation (the thirty DeltaNet states,
the PLE history and the last hidden row). 32K is about 1.5 GiB of RAM, 128K about 5.8 GiB, 1M about 46 GiB. The start
line's `kv_cap` gives the figure for the context this PC was set up with. `--kv q8` is written into the config by the
Models page, but the reference stores FP32 whatever the flag says; the 8-bit cache belongs to the GPU backends.

### Choosing the GPU cache

See the [RTX 3090 measurements](qwen4moe/KV_BENCHMARKS.md) for cache sizes, prompt and generation speeds,
draft acceptance and divergence from FP16 KV.

Setup offers `q8` and `f16`. The following options go directly to `maya-qwen4moe`. Run
`maya-qwen4moe --kv-capabilities` without a model for the build's JSON list of key/value pairs.
Check `packed_backend` first. A null value means the build has no packed GPU backend.
CUDA and HIP builds list formats, parallel slots, layer splitting, MTP cache formats and DFlash2
restrictions under `packed_routes`. Only CUDA reports `streaming`. These fields describe build
support. The model and hardware must also meet the requirements below.

```sh
maya-qwen4moe --backend cuda --model MODEL.gguf --serve --ctx 131072 --k kvarn6 --v kvarn4 --kv-tail 256 --kv-streaming on --parallel 2 --drafting mtp
```

`--kv` sets both sides. The standalone default is `f16` (alias `fp16`). Other choices are `f32`, `q8` (alias
`int8`), `q4_0` (alias `q4`), `k8v4` (equivalent to `--k int8 --v q4`) and `kvarn2` through `kvarn8`. A side set by `--k` or
`--v` (also `-k`, `-v`) overrides the base in either argument order. Outside KVarN the only asymmetric pair is
Q8/Q4_0. Q4_0, KVarN and nonzero precision tails require CUDA or HIP and 256-wide heads.

KVarN packs keys and values separately in tiles of 128 tokens by 128 channels. Both sides must use KVarN.
`--kv-kvarn-iters` sets the fitting passes to 8 or 16 (default 16). The default build includes equal bit widths,
keys one bit wider than values, and K/V widths 8/5, 8/6, 7/5 and 6/4. To expand the list, configure CMake with
`-DQ4_KVARN_K_GE_V=ON` for all 28 pairs with K ≥ V or `-DQ4_KVARN_ALL_PAIRS=ON` for all 49 ordered pairs
(takes precedence), then rebuild `maya-qwen4moe`.

`--kv-tail N` (also `--kv-tail-tokens`) keeps recent K and V in FP16. N must be a nonnegative multiple
of 128 within the context. For KVarN the default is 128 **plus the open group**. At zero-based query 300,
the open group begins at 256, so the default keeps positions 128 through 300 in FP16. With N = 0 it still
keeps 256 through 300. Other quantized formats keep the most recent N tokens including the query (default 0).
MTP can rewrite individual speculative rows. With a KVarN trunk, its own cache uses Q4_0 on both sides
for 2–4 key bits and Q8 for 5–8 key bits, with the same N and no open group.

CUDA can use FlashAttention-2 (FA2) for packed prefill with KVarN or standard quantized formats
(`q8`, `q4_0`, `k8v4`), including their FP16 tails. With fast prompt kernels and a batch capacity
of at least 64, it can unpack selected four-token pools into up to 32 MiB of FP16 scratch, processing
long contexts in windows. HIP and CUDA batches that lack the required kernels or scratch use direct
packed attention.

### Streaming KV on CUDA

Streaming keeps quantized QSA pages in host RAM and caches selected four-token pools in VRAM per attention
layer and conversation slot. Selections exceeding capacity can still read the backing pages. The resident
count limits this cache only. Budget separately for the FP16 ring, indexer, recurrent state and scratch space.

| Engine option | Effect |
| --- | --- |
| `--kv-streaming on` | Request 4096 resident cells per layer per slot. Requires CUDA with Q8, Q4_0, k8v4 or KVarN and 256-wide QSA heads. |
| `--kv-streaming auto` | Request 32768 cells for quantized CUDA with explicit context above 32768. Otherwise use normal placement. |
| `--kv-resident N` | Overrides on/auto. Positive N enables streaming even without a mode, rounds up to a multiple of four with minimum 4096 and caps at the context's pool count. Zero disables it. |
| `--kv-streaming off` | Disable streaming even with a positive resident count. Omitting both flags also leaves streaming disabled. |
| `--kv-prefetch on\|off` | Cache selected pools before they leave the precision tail (default on). |
| `--kv-host-register on\|off` | Register host backing memory (default off). |
| `--kv-host-dma on\|off` | Use DMA for streamed writes in eager execution (default off). |

### Parallel requests and drafting

`--serve --parallel N` allocates N sequence slots (default 1). For N > 1, `--drafting auto` leaves drafting
off. Choose `mtp`, `lookup`, `mtp+lookup` or `on` (both) explicitly. Plain decode steps can batch across
slots. With multiple GPUs and a verification window per slot, the engine can verify drafts from several
slots together. Each slot proposes tokens and handles acceptance and rollback independently. With a shared
window, slots take turns completing the whole drafting step.

Models → Engine settings offers Auto, On, MTP, Lookup, MTP + lookup and Off. Lookup needs no MTP
layer; On requests lookup plus MTP when available. MTP-only choices require a detected built-in or external
MTP drafter (an unreadable model leaves the final check to the engine). Intel configurations continue to offer
Off only. Saving an unchanged drafting selection preserves the existing command, including repeated flags;
changing it writes one `--drafting` value. The last existing `--drafting` flag is the effective selection.
This changes the editor, not the engine's default or drafting implementation; no performance gain is implied.

The editor reads the last context flag across `--ctx` and `--max-context`, and the last prompt-chunk flag
across `--prefill-chunk` and `--prefill`. Saving unchanged fields preserves these aliases and repeated flags;
an explicit edit writes one canonical `--max-context` or `--prefill-chunk`. Prompt chunks accept the CLI's
whole-number range, 1–2,147,483,647. `--prefill auto` appears as empty (the engine-selected default) and is kept
on an unchanged save; clearing a numeric chunk removes both aliases to restore the engine default.
Context reload and persistence likewise replace both context aliases when the size is changed.

To split layers across two GPUs, add `--gpus 0,1 --layer-split auto`. Each device holds the cache
for its layers across all slots. See the [stdio protocol](qwen4moe/PROTOCOL.md) for request IDs and counters.

**DFlash2** runs as a greedy, single-slot `--ids` or `--tokens` experiment on CUDA or HIP.

```sh
maya-qwen4moe --backend cuda --gpus 0 --model MODEL.gguf --ids 1,2,3 -n 64 --greedy --draft dflash2 --draft-model DRAFT.gguf --spec 8
```

The CPU drafter uses the target embedding and output head and mixed features from layers 20, 24, 28, 32
and 36. The GPU target verifies the proposals. The loader requires the Qwen4 35B five-layer `dflash` GGUF
layout with `hc_mixed` features, Q4_K or Q6_K matrices and FP32 vectors. `--spec` sets the verification
window (2–8 including the pending token, default 8). `--dflash-tree` selects linear proposals (0, default)
or 1–4 alternatives per level on one GPU. Leave `--drafting` at auto and omit `--mtp`, `--dump-logits`,
`--parts-check` and `--serve`. The legacy GLM option `--dflash` does not activate DFlash2.

### Measuring cache error

Freeze a UTF-8 corpus with the target GGUF's tokenizer (first shard), then save an FP16 reference and score
the same token IDs under the candidate cache. Use fresh output paths on a filesystem supporting hard links.
Keep weights, backend, device placement, context and chunks fixed across runs.

```sh
python tools/qwen4/kld_tokens.py --model MODEL.gguf --text corpus.txt --ctx 8192 --chunks 2 --out ids.bin
maya-qwen4moe --backend cuda --model MODEL.gguf --ctx 8192 --kv f16 --kld-tokens ids.bin --kld-save base.kld
maya-qwen4moe --backend cuda --model MODEL.gguf --ctx 8192 --k kvarn6 --v kvarn4 --kld base.kld
```

This example requires 16384 tokens. Each chunk scores next-token predictions at rows 4096 through 8190
inclusive, for 8190 predictions total. The reference includes IDs and full-vocabulary log probabilities.
Record the token file hash, build, flags, mean/median/p99/max KL divergence, top-1 agreement and both
perplexities. To isolate streaming, repeat the candidate with `--kv-streaming on`. These teacher-forced
measurements cover the supplied corpus and context only.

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
  is not supported for Qwen4").

## Not yet

- the networked part server;
- the mixed AMD + NVIDIA helper GPU;
- the aarch64 and ppc64le CPU targets;
- tensor parallel and expert parallel (`--tp`, `--ep`);
- control vectors (`cvec`).
