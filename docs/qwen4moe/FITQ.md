<!-- Project Maya - qwen4moe -->

# qwen4moe: Qwen4-35B-A3B in FITQ

FITQ is a quant format of its own kind, not a GGUF. maya-qwen4moe reads it in place, beside the GGUF quants, with the
same engine, the same server and the same settings page. **FITQ-4.0bpw is Maya's recommended Qwen4 quant:** the setup's
model list and the Models page show it first, and it is pre-selected wherever your PC's memory and disk hold it.

## What it is

- **One file holds the whole model.** A FITQ model is a folder with exactly one `model.fitq` and the model's small text
  files beside it (`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `config.json`). The `.fitq` file
  holds the trunk, the MTP drafting layer and the n-gram table. So a FITQ quant needs no separate table file (`--ple`)
  and no separate MTP file (`--mtp`): drafting uses the layer inside the file.
- **How the weights are stored.** Each weight matrix is kept in a rotated basis (a fast Walsh-Hadamard transform with
  sign flips), and its values are packed with a trellis code of 2 to 6 bits a weight that decodes to 8-bit integers
  with a few integer operations and no lookup table. Rows carry their own scale. Small or sensitive matrices are kept
  as plain 8-bit rows or in BF16.
- **How it computes.** The engine rotates and rounds the activations to 8-bit integers once per projection and then
  runs the products in 8-bit integer arithmetic on every backend: the CPU (AVX2, AVX-512, VNNI where the CPU has it),
  NVIDIA from the V100 on, AMD (HIP) and Intel Arc (SYCL). `--repeatable` keeps the exact path: the same tokens on
  every backend and machine.
- **The quant Maya offers:** `FITQ-4.0bpw` (Qwen4-35B-A3B, about 4 bits a weight on average: the routed experts in
  codes of 3 to 6 bits, 3.89 bits a weight with their scales and signs). The n-gram table inside it is a 4-bit packed
  table.

| | |
|---|---|
| Download | 30.2 GB (`model.fitq` 30.17 GB and its small files) |
| Weights the engine places | 19.2 GB (the n-gram table apart) |
| On the GPU when it all fits | 18.7 GB (the token embedding stays in RAM) |
| Without the routed experts | 2.6 GB (what a small card keeps; the experts then sit in RAM) |
| n-gram table | 10.6 GB, read in place from the file on the host, never copied to a GPU |

## How to get it

`./maya.sh --setup` (Windows: `maya.cmd --setup`) lists Qwen4-35B-A3B first and, inside it, FITQ-4.0bpw first. It is
pre-selected when the fit planner places it in your VRAM and RAM (or unified memory, or the CPU's RAM) with nothing read
from the drive, and the disk has room for what is still to download. On a PC with less, it stays first in the list and
the GGUF quant that fits is pre-selected instead, so the recommendation always loads. The decision uses only what your
PC reports (each GPU's memory, the RAM, the free disk); `--check` prints it.

The setup downloads it from Maya's own Hugging Face repo, `peasantsmith/Qwen4-35B-A3B-FITQ`, pinned by revision,
size and sha256 (`tools/qwen4/download.json`, section `"fitq"`). Only the files the engine reads are downloaded; the
Python files of the repo are not (the engine runs no code from a model folder).

```
./maya.sh --setup --model qwen4-fitq-4.0bpw          # Windows: maya.cmd
```

Other names work too: `--model qwen4 --qwen4moe-quant FITQ-4.0bpw`, or `peasantsmith/Qwen4-35B-A3B-FITQ:FITQ-4.0bpw`.
The files go to `<models folder>/Qwen4-35B-A3B/Qwen4-35B-A3B-FITQ-4.0bpw/`; the vision file (`mmproj-F16.gguf`) goes beside
that folder and is shared with the GGUF quants.

A FITQ folder you already have, from any source: `./maya.sh --setup --model qwen4 --model-dir <folder>`. The setup
reads its header, checks it is a Qwen4 MoE model with its tokenizer files beside it, and runs it in place. A folder
with two `.fitq` files is refused (the engine cannot tell which one to read), and so is an incomplete file.

## What hardware

The fit planner places it like any Qwen4 quant (`tools/qwen4moe_fit.py --quant FITQ-4.0bpw`):

| Memory | How it runs |
|---|---|
| 24 GB or 32 GB card | every weight on the GPU, with room for long contexts |
| 8 GB, 12 GB or 16 GB card | the trunk on the GPU, the routed experts that do not fit in RAM (slower) |
| Two or more cards | layers split across the cards |
| 192 GB unified memory (Ryzen AI Max) | one pool, one copy of the weights |
| No usable GPU | on the CPU |

Plan on about 32 GB of RAM beside the card for the n-gram table, the token embedding and the experts a small card
cannot hold. NVIDIA from the V100 (Linux and Windows), AMD Radeon (HIP), Intel Arc (SYCL, text only for now, as for
the GGUF quants) and the CPU.

## What works as for the GGUF quants

- the chat and tool-calling API, reasoning efforts, the model's own sampling defaults and chat template;
- pictures, with the same `mmproj` file as the GGUF quants;
- drafting (`--drafting auto|mtp|off`): with the GGUF quants' Q8_0 drafter file (`mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf`,
  2.0 GB, from Maya's repo) where your GPU holds it as well - it drafts better than the layer inside `model.fitq`, with
  the same answers - else with the layer inside the file (`--qwen4moe-mtp builtin` picks that by hand);
- refusal ablation (the same direction file as the GGUF quants: the model's hidden size is the same);
- the Monitor page's counters, the Models page's memory figures and context menu.

## Switches

| Switch | What it does |
|---|---|
| `--repeatable` | the exact FP32 path: bit-identical tokens on every backend |
| `MAYA_Q4_GPU_FITQ_FAST=0` | GPU: the exact path without `--repeatable` (the 8-bit fast path is the default) |
| `--drafting off` | no drafting (plain decoding) |
| `--qwen4moe-mtp q8` / `builtin` | draft with the Q8_0 drafter file / with the MTP layer inside `model.fitq` |
| `MAYA_Q4_GPU_RAM_EXPERTS=auto` (default) / `cpu` / `gpu` | where the routed experts kept in RAM (a card too small for all of them) are computed: `auto` measures both once on your PC, keeps the faster in the calibration file and says it at the start; `cpu` and `gpu` force one side. Same answers either way |
| `--qwen4moe-quant <name>` | another quant than the recommended one |

## Not offered

Other FITQ files of Qwen4-35B-A3B (other bit rates or publishers) are not in the picker; they run through
`--model-dir` as a model of your own. The separate drafter file in the same repo is not used: the MTP layer inside
`model.fitq` drafts.
