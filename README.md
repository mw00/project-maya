<p align="center"><a href="README.md">English</a> | <a href="README.pt-BR.md">Português (Brasil)</a> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.ja.md">日本語</a> | <a href="README.es.md">Español</a> | <a href="README.de.md">Deutsch</a></p>

<p align="center"><img src="assets/maya-logo.png" width="128" alt="Maya logo"></p>

<h1 align="center">Project Maya</h1>

<p align="center"><b>GLM-5.3-Flash (321 B), DeepSeek-V4.1-Flash-1214 and -1017 (748 B), Hy4.1-Flash / Hy4-Flash (220 B), Mistral 5 Nano (95 B), Qwen4-35B-A3B (35 B) and Inkling 2 Mini (26 B) on your own GPU</b><br>
private and fast · one NVIDIA GPU or up to 16 · AMD, Intel Arc and Windows · chat, pictures, OpenAI- and
Anthropic-compatible API · several requests at once</p>

<p align="center">
<a href="https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/deepseek1214.svg" alt="DeepSeek-V4.1-Flash-1214 Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/deepseek.svg" alt="DeepSeek-V4.1-Flash-1017 Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/glm.svg" alt="GLM-5.3-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/hy41.svg" alt="Hy4.1-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/hy4.svg" alt="Hy4-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/nemochonk.svg" alt="Mistral 5 Nano Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/qwen4.svg" alt="Qwen4-35B-A3B Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/inkling.svg" alt="Inkling 2 Mini Maya downloads"></a>
</p>

<p align="center">Created and led by <b>Peasant Smith</b> (<a href="https://github.com/mw00">@mw00</a>), co-maintained
with <b><a href="https://github.com/needmorevram">@needmorevram</a></b></p>

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a><br>
<sub>Project Maya is free. If it runs well on your PC, sponsoring it pays for the test hardware and the work on it.</sub></p>

Models this size usually need a datacenter. Maya runs six of them on the hardware you already have:
**GLM-5.3-Flash**, **DeepSeek-V4.1-Flash-1214** and **-1017**, **Hy4.1-Flash / Hy4-Flash**, **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)**, **Qwen4-35B-A3B**, and **Inkling 2 Mini**. Powered by the unified `maya-core` engine, it
keeps the experts your conversation uses most on the GPU, the next ones in RAM and the rest on your NVMe SSD, and moves
them as you chat. It measures your GPUs, CPU, RAM and SSD and tunes itself to them. Nothing leaves your machine.

- **Fast:** up to 149 tokens/s on two RTX 5090s and an RTX 4090, 124 on two H100s, 118 on four RTX 4090s, 81 on one
  RTX PRO 6000, 30+ on a single RTX 5090. [Real numbers from real users](#how-fast-is-it).
- **Close to the original:** Maya's own quants of GLM-5.3-Flash keep 97.7-99.2% of the FP8 model's zero-shot
  accuracy; DeepSeek V4.1 (1017) · Maya-S picks the same next token as the original 92.6% of the time, and Hy4-Flash
  Maya quants match it 88.5-96.6% of the time.
- **Plugs into your tools:** OpenAI- and Anthropic-compatible API with tool calls, ready for coding agents.
- **Several requests at once:** up to 8 answered together with GLM-5.3-Flash, DeepSeek-V4.1-Flash (1214 and 1017),
  Qwen4-35B-A3B, Mistral 5 Nano, and Inkling 2 Mini - for agents that run several sessions, or several people on one PC.
- **Everything in the box:** a chat and a live monitor in the browser, pictures on the models that read them, thinking
  levels, a Models page that downloads, loads and deletes models, and a one-command setup.

The unified **MayaEngine (`maya-core/`)** engine and built-in model modules (`models/`) are open source under the **Apache License, Version 2.0** ([maya-core/LICENSE](maya-core/LICENSE), [NOTICE](NOTICE), [TRADEMARKS.md](TRADEMARKS.md)). The application (`maya_app/`), the 16 public C ABI SDK headers, web UI, and packaging scripts are under the **MIT License** ([LICENSE](LICENSE); full split in [LICENSES.md](LICENSES.md)).

*MayaEngine (maya-core) by Peasant Smith / Project Maya - https://github.com/mw00/MayaEngine (Apache-2.0; see NOTICE)*

*Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

## <a name="retired-engines"></a>Looking for a retired model or legacy engine?

Starting with `maya-core` (`v2.0.0`), Project Maya natively supports the six models above. For retired models and legacy engines (including the legacy macOS Metal build), **`v1.2.48`** is the latest release before `v2.0.0` - see **[docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)** for the full list, download links, and rollback commands.

## Quick start

**Standalone per-user installer (`v2.0.0`, recommended):** download `maya-engine-2.0.0-linux-x86_64.sh` (Linux) or
`MayaEngine-Setup-2.0.0-win-x64.exe` (Windows) from [GitHub Releases](https://github.com/mw00/MayaEngine/releases),
run it, then follow the setup wizard and launch MayaEngine.

**From a source checkout (`v2.0.0`):**

```sh
git clone https://github.com/mw00/MayaEngine.git && cd MayaEngine
# 1a. Clean start from a downloaded release bundle with a signed index + local model folder:
./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
# 1b. Or online clean start via the interactive wizard (`./setup.sh`) or a verified signed index URL:
#     ./setup.sh --index <signed-release-index-url> --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
# 2. Launch the engine and web dashboard (separate step):
./maya.sh launch
```

Then open `http://127.0.0.1:8080`. On a clean data directory, source setup requires `--from "$BUNDLE"`,
`--index <signed-release-index-url>`, or the interactive `./setup.sh` wizard (once a signed runtime is installed,
`./setup.sh --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"` links another local model folder directly).
Windows: use `START-MAYA.bat setup ...` then `START-MAYA.bat launch`. More in [Install](#install).

All documentation: [docs/README.md](docs/README.md)

## <a name="the-models"></a><a name="deepseek-v41-flash-1017-new"></a><a name="minimax-m31-flash-new"></a>Pick your model

Every Maya quant is named after its model, then its tier - XS, S, M or L, by how many bits its experts keep.
In `v2.0.0`, pass the canonical **family** (`--model`) and **quant** (`--quant`) separately alongside a local
`--model-dir` downloaded from Hugging Face:

- `glm53` (`Maya-S`, `Maya-M`), `ds4` (`Maya-XS`, `Maya-S`), `hy4` (`Maya-XS-8GB`, `Maya-S`, `Maya-M`),
  `ik2` (`Maya-L`, `UD-Q4_K_XL`), `qwen4moe` (`FITQ`, `UD-IQ4_XS`, `Q8_0`), and
  `nemochonk` (`Maya-XS`, `Maya-S`, `Maya-M`, `Maya-L`).
- Example (clean start): `./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"` (or pass `--index <signed-release-index-url>` for online setup, then `./maya.sh launch`).
- The combined setup IDs in the table below (such as `glm-maya-s24` or `nemochonk-maya-xs`) apply only to legacy
  `v1.2.48` (`--engine legacy`).

| Model | Maya quant · v1.2.48 setup id | Size | Made for |
| --- | --- | ---: | --- |
| **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)**<br><sub>zai-org · MIT · 321 B, 18 B active · up to 1M context</sub> | **Maya-S** (default) · `glm-maya-s` | 96.5 GB | PCs with a smaller memory pool (RAM and VRAM together) |
| | Maya-S24 · `glm-maya-s24` | 94.7 GB | cards of 24 GB or less: ~1.5 GB more of the card for experts, decode +14% |
| | Maya-XS · `glm-maya-xs` | 73.4 GB | PCs with 64 GB of RAM and a 24 GB card, at 128K context |
| | Maya-M · `glm-maya-m` | 116 GB | a bigger memory pool; aimed at tool calls and front-end code |
| | Maya-M-Derisked · `glm-maya-m-derisked` | 116 GB | Maya-M with a weight edit by [Blackfrost_AI](https://x.com/Blackfrost_AI) that reduces blanket refusals; experimental |
| | Maya-L · `glm-maya-l` | 156.3 GB | the biggest memory pools; the closest to the original |
| **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**<br><sub>DeepSeek · MIT · 748 B · up to 1M context · reads pictures</sub> | **[Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** (recommended) · `deepseek-1214-maya-xs` | 283 GB | the model, drafter and vision tower in about 121 GB of memory (the n-gram tables stay on the SSD); Intel Arc too (experimental) |
| | **[Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-s` | 316 GB | closer to the original: about 149 GB of weights plus the drafter and vision tower (~154 GB of memory; the n-gram tables stay on the SSD); Intel Arc too (experimental) |
| | **[Maya-M](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-m` | 338 GB | closest to full precision of the three: about 172 GB of weights plus the drafter and vision tower (~177 GB of memory; the n-gram tables stay on the SSD) |
| | unsloth's two GGUFs, UD-Q4_K_XL and UD-Q8_K_XL · `deepseek-1214-ud-q4_k_xl` ... | 459-467 GB with the tables | Maya's n-gram tables, drafter and vision tower with each |
| **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**<br><sub>DeepSeek · MIT · 748 B</sub> | **Maya-S** (default) · `deepseek-maya-s` | 340 GB | any amount of memory: what VRAM and RAM don't hold is read from the SSD |
| | Maya-XS (v2) · `deepseek-maya-xs` | 277 GB | the whole model in a 128 GB PC's memory (the Engram tables stay on the SSD); v2 is about 12% closer to the original and about 20% faster at writing than v1 - running the setup again offers the update |
| **[Hy4.1-Flash](https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF) / [Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)**<br><sub>Tencent · [Tencent Hy License](LICENSE.hy4-flash) · 220 B · up to 1M context · reads pictures · NVIDIA, AMD on Linux</sub> | Maya-XS · `hy4-flash-maya-xs`<br>Maya-S · `hy4-flash-maya-s`<br>Maya-M · `hy4-flash-maya-m`<br>Maya-L · `hy4-flash-maya-l` | 44.8 GB<br>53.0 GB<br>68.4 GB<br>89.5 GB<br>each + one 63.4 GB n-gram table | PCs with about 56-64 GB (Maya-XS; cards from 8 GB), 68-80 GB (Maya-S), 80-96 GB (Maya-M) or 104-128 GB (Maya-L) of RAM + VRAM; Maya-S, Maya-M and Maya-L on cards from 12 GB; the n-gram table stays on the SSD |
| **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**<br><sub>Thinking Machines · Apache 2.0 · 26 B · up to 1M context · reads pictures · NVIDIA, AMD on Linux</sub> | [Maya-L](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) GGUF · `inkling-2-mini` | 17.6 GB | cards from 8 GB: the experts that don't fit stay in RAM; the whole model in VRAM from 24 GB |
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**<br><sub>Qwen · [Apache 2.0](LICENSE.qwen4) · 35 B, 3 B active · reads pictures on CPU and GPU · NVIDIA, AMD on Linux, Intel Arc, CPU</sub> | **Recommended:** [FITQ 4.0 bpw](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ) · `qwen4-fitq-4.0bpw` (the setup lists it first) - [docs/maya-core/FITQ.md](docs/maya-core/FITQ.md) | 30.2 GB, incl. 10.6 GB n-gram table | one file with its MTP drafter and n-gram table; every weight on one 24 GB GPU, experts that don't fit in RAM on smaller cards; pre-selected wherever your VRAM and RAM hold it |
| | [unsloth's GGUF quants](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), all 23 · `qwen4` (the setup suggests one) or e.g. `qwen4-ud-q4_k_xl` | 21.3 GB (UD-IQ1_S)<br>36.2 GB (UD-Q4_K_XL)<br>60.0 GB (Q8_0) | the largest quant that fits your GPUs with room for a 256K context; several GPUs split layers automatically; experts that don't fit stay in RAM or on the SSD; on the CPU without a supported GPU; MTP and n-gram drafting |
| | [ISTA-DASLab's GSQ-RCO GGUFs](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF): `GSQ-RCO-IQ2_S`, `GSQ-RCO-Q2_K_XL`, `GSQ-RCO-IQ3_XXS`, `GSQ-RCO-IQ3_S` · e.g. `qwen4-gsq-rco-iq2_s` | 35.2 GB (`IQ2_S`) to 38.4 GB (`IQ3_S`), incl. 21.8 GB n-gram table | paired with Maya's Q8_0 n-gram table; MTP drafting and GPU pictures |
| **[Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)**<br><sub>Mistral AI · Mistral 5 Ecosystem Open-Weight License · 95 B, 7 B active · up to 1M context · reads pictures · NVIDIA, AMD, Intel Arc (prebuilt on Windows, source build on Linux)</sub> | [Maya-L](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-l` (lossless) | 60.0 GB (+ 3.3 GB vision) | original weights; two or three 32 GB GPUs (TP=2/3), a 96-192 GB Strix/Gorgon Halo, Halo + discrete Radeon, a 24 GB Radeon + RAM, or Intel Arc (12 GB + RAM/SSD); built-in MTP drafter, on-demand pictures and opt-in refusal ablation |
| | [Maya-M](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-m` (IQ3_S) | 45.9 GB (+ 3.3 GB vision) | PCs with ~56-64 GB RAM + VRAM, two 24-32 GB GPUs, or a 64-96 GB APU (Maya-L stays the default where it fits; KL 0.0197 vs Maya-L); same built-in MTP drafter, pictures and opt-in refusal ablation |
| | [Maya-S](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-s` (IQ2_M) | 38.6 GB (+ 3.3 GB vision) | single-file quant for PCs with ~48-56 GB RAM + VRAM (Maya-L stays the default where it fits; KL 0.0444 vs Maya-L); same built-in MTP drafter, pictures and opt-in refusal ablation |
| | [Maya-XS](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-xs` (IQ2_XXS) | 28.44 GB (+ 3.3 GB vision) | single-file quant for 8 GB GPU + 24-32 GB RAM PCs (KL 0.1172 vs Maya-L); same built-in MTP drafter, pictures and opt-in refusal ablation |

**Which model fits your PC?** See [docs/MEMORY.md](docs/MEMORY.md) for each model's recommended memory (VRAM + RAM together).

All six models run on NVIDIA GPUs (V100, RTX 20 or newer) on Linux and Windows, and on AMD GPUs on Linux (see
[What you need](#what-you-need)). Hy4.1-Flash / Hy4-Flash runs on NVIDIA (Linux and Windows) and on AMD on Linux (Strix Halo / Gorgon Halo, Radeon cards) and reads pictures on every card that runs it (8 GB cards included). DeepSeek's sizes include its Engram (n-gram) tables. Additional community quants (unsloth's GGUFs of DeepSeek-V4.1-Flash-1214 and Qwen4-35B-A3B, LibertAIDAI's and turboderp's EXL3 quants, Tencent's AngelSlim Q4_K_M of Hy4-flash, and unsloth's UD-Q4_K_XL of Inkling 2 Mini) can be loaded by downloading the weights locally and pointing `--model-dir` at them in `v2.0.0` (legacy `v1.2.48` `--engine legacy` selectors: `--setup --model hy4-flash-q4_k_m`, `--setup --model inkling-2-mini`; see [docs/SETTINGS.md#hy4-flash](docs/SETTINGS.md#hy4-flash) and [docs/INKLING2.md](docs/INKLING2.md)). Retired legacy models remain available on `v1.2.48` ([docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)). **Each model's files, drafters, pictures and options:
[docs/MODELS.md](docs/MODELS.md).**

## Quality

Maya's quants are made from each model's released weights and measured against the original:

- **GLM-5.3-Flash · Maya quants** keep 97.7-99.2% of the FP8 model's zero-shot accuracy and pick its next token 83-90% of
  the time (Maya-L: 99.2%, 90%). How they're made and measured: [MAYA-S](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-S.md),
  [MAYA-S24](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-S24.md), [MAYA-M](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-M.md), [MAYA-L](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-L.md).
- **DeepSeek V4.1 (1017) · Maya-S** picks the same next token as the original 92.6% of the time.
- **Hy4-Flash · Maya quants** pick it 88.5% (Maya-XS) to 96.6% (Maya-L) of the time, with a KL divergence of 0.16
  down to 0.012 - charts against Tencent's own GGUFs on the [model card](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF).
- **Mistral 5 Nano · Maya quants:** Maya-L keeps the original released weights; closeness to Maya-L on held-out text
  (KL divergence, lower is closer) is 0.0197 for Maya-M, 0.0444 for Maya-S, and 0.1172 for Maya-XS - details on the
  [model card](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF).
- **Historical `v1.2.48` models (retired in `v2.0.0`, see [docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)):**
  **MiniMax M3.1 · Maya-S** picks the original's next token 87.6% of the time (category average);
  **Ling-3.2-air · Maya quants** pick it 88.1% (Maya-S), 91.1% (Maya-M) and 93.8% (Maya-L) of the time.

More on each model's card on [Hugging Face](https://huggingface.co/peasantsmith).

## How fast is it?

Historical `v1.x` community measurements on real machines, most measured with legacy `v1.2.x` `./maya.sh --bench`
(decode: three greedy 256-token answers; prefill: an 8K-token prompt unless the row says otherwise). Every row names the
exact Maya release measured; tables for `MiniMax-M3.1-Flash`, `Qwen-3.8-Flash-Next (CYBER-FROST)`, and `Ling-3.2-air`
cover retired `v1.2.48` engines preserved for reference. On `v2.0.0`, export a sanitized hardware/plan snapshot with
`./maya.sh --bench-export report.json` (legacy `v1.2.48`: `--bench`, then `--report`) to share in a
[GitHub issue](https://github.com/mw00/MayaEngine/issues).

<details><summary><b>GLM-5.3-Flash speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **2x RTX 5090 32 GB + RTX 4090 48 GB** (PCIe 5.0 x8, 5.0 x8, 4.0 x4), Core i7-13700K, 188 GB RAM | Maya-S / Maya-M-Derisked (DFlash2), 32K context | **148.6 / 123.4 tokens/s** | 2605 / 2341 tokens/s | v1.1.26 | @prismaillya17 (#498) |
| **2x H100 80 GB** (PCIe 5.0), Xeon Platinum 8488C, 504 GB RAM | Maya-L / Maya-M-Derisked, 1M context | **122.4 / 123.7 tokens/s** | 2099 / 1986 tokens/s | v1.1.11 | @Molyleaf (#258, #259) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), Xeon w7-3445, 62 GB RAM | Maya-S24 | **118 tokens/s** | 4129 tokens/s | v1.0.31 | @0xPreDa (#89) |
| **8x RTX 3090 24 GB** (PCIe 4.0, six x16 and two x8), EPYC 7402P, 126 GB RAM | EXL3-4.05bpw (DFlash2), 1M context | **117.4 tokens/s** | 1470 tokens/s | v1.1.15 | @MarkMakers (#414) |
| **4x RTX 3090 24 GB** | Maya-S24 / Maya-M (DFlash2), 256K context | **100.8 / 86.5 tokens/s** | 979 / 907 tokens/s | v1.1.19 | @Whamp (#349) |
| **2x A100 80 GB** (PCIe 4.0 x16), EPYC 7742 (a VM, 25 threads), 161 GB RAM | Maya-M, 128K context | **91.9 tokens/s** | - | v1.1.19 | @driona-will-fluff (#326) |
| **RTX PRO 6000 Blackwell 96 GB**, Ryzen 7 9800X3D, 61 GB RAM | Maya-M, 256K context | **81.0 tokens/s** | 3102 tokens/s | v1.1.7 | @yundddd (#172) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2630 v4, 126-504 GB RAM, SATA SSD | Maya-S / Maya-M / Maya-L, 32K context | **69.7 / 67.2 / 43.3 tokens/s** | 730 / 713 / 627 tokens/s | v1.1.36 | @HansStrupat (#327, #340, #653) |
| **6x Tesla V100-SXM2 16 GB** (IBM AC922: 2x POWER9, 183 GB RAM, PCIe 3.0 x2 each), RHEL 8 | Maya-S24, 1M context | 69.6 tokens/s | 692 tokens/s (464 at 2K) | v1.1.46 + #753 | @jefflaichunyin (#754) |
| **4x Tesla V100-SXM2 32 GB** (NVLink 2.0) | Maya-S, 32K context | 68.4 tokens/s | 549 tokens/s | v1.1.18 | @jeremiahlangner (#333) |
| **4x Tesla V100-SXM2 16 GB**, Xeon E5-2643 v4, 63 GB RAM | Maya-XS, 128K context | 64.0 tokens/s (after `--calibrate`) | 596 tokens/s | v1.1.63 | @atollerus-tm (#997) |
| **1x H100 80 GB** (PCIe 5.0 x16), Xeon Platinum 8488C, 504 GB RAM | Maya-M-Derisked, 1M context | 61.4 tokens/s | 2014 tokens/s | v1.1.15 | @Molyleaf (#260) |
| **2x NVIDIA CMP 170HX 64 GB** (PCIe Gen2 x4 each), 2x Xeon E5-2690 v4, 91 GB RAM | Maya-M, every expert in VRAM | 61.3 tokens/s | 514 tokens/s | v1.0.6 | @ZackO2o (#22) |
| **2x RTX A6000 48 GB** (PCIe 4.0 x8), Core i9-13900K, 128 GB RAM, SATA SSD | Maya-S / Maya-M / Maya-L, 131K-token prompts | 60.7 / 50.9 / 32.1 tokens/s | 1726 / 1629 / 1298 tokens/s (131K) | v1.1.20 | @everson (#371) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), Xeon Platinum 8380, 251 GB RAM, SATA SSD | Maya-L, 1M context | **60.6 tokens/s** | 1458 tokens/s (654 at 2K) | v1.1.57 | @oscarlius (#938) |
| **4x AMD Instinct MI100 32 GB** (gfx908, PCIe 4.0 x16 each), EPYC 7402, 252 GB RAM | Maya-S24, 256K context | 58.5 tokens/s | 493 tokens/s (455 at 2K) | v1.1.12 | @nsaxploit (#229) |
| **2x RX 7900 XTX 24 GB** (PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB) | Maya-M, up to 512K context | 56.0 tokens/s (50.1 after a 456K-token prompt) | 907 tokens/s (114K) | v1.1.25 + #454-#457 | @pepuscz (#458) |
| **2x RTX 5880 Ada 45 GB** (PCIe 4.0 x16), Xeon Gold 5420+, 393 GB RAM | Maya-L, 256K context | 54.5 tokens/s | 1401 tokens/s | v1.1.4 | @vjsyong (#149) |
| **2x NVIDIA CMP 170HX 40 GB** (PCIe Gen2 x16 each), Xeon w3-2423, 128 GB DDR5 | Maya-S, 128K context | 54.3 tokens/s | 831 tokens/s | v1.1.15 | @nvsofts (#263) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, NVLink, power-capped at 252 W), Threadripper PRO 3975WX, 512 GB RAM | Maya-M / Maya-L, 128K context | 54.1 / 40.3 tokens/s | 936 / 850 tokens/s | v1.1.23 | @ksim63-gif (#404) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, power-capped at 225 W), Threadripper 3970X, 128 GB RAM | Maya-S24 | 53.0 tokens/s | 885 tokens/s | v1.1.2 | @briepala (#135) |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v3, 128 GB DDR3L, Windows 10 | Maya-S, 128K context | 52.9 tokens/s | 616 tokens/s | v1.1.20 | @noahark (#346) |
| **RTX 3090 24 GB + RTX 3060 12 GB** (PCIe 4.0 x16, layer split), Threadripper PRO 3975WX, 247 GB RAM, Ubuntu 26.04.1 | Maya-S24, 1M context, MTP, tuned | 51.7 tokens/s | 843 tokens/s (553 at 2K) | v1.2.22 | @zeljkokalezic (#1820) |
| **2x NVIDIA A30 24 GB** (PCIe 4.0 x16 each, 165 W), Xeon Gold 6338 (128 threads), 377 GB RAM, Ubuntu 24.04 | Maya-S24, 32K context, MTP | 50.8 tokens/s | 843 tokens/s (585 at 2K) | v1.1.93 | @privat (#1517) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-L, 512K context | 48.8 tokens/s | 3810 tokens/s | v1.1.43 | @Andrey0710 (#730) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 24 CPU cores, a 100 GiB RAM limit | Maya-L, 32K context | 48.3 tokens/s (after `--calibrate`) | 499 tokens/s | v1.1.3 | @areslp ([#130](https://github.com/mw00/MayaEngine/issues/130)) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201), Core i5-13500, 96 GB DDR5 | Maya-S, 128K context | 45.2 tokens/s | 848 tokens/s | v1.1.57 | @rim-jaynor (#942) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 4.0 x16 each, 240 W), EPYC 7313, 256 GB RAM | Maya-M-Derisked, 256K context | 44.4 tokens/s | 703 tokens/s | v1.1.28 | @knoodrake (#509) |
| **4x RTX 3090 24 GB** (PCIe 4.0 x8 behind one switch), Xeon Platinum 8260M, 376 GB RAM | Maya-L, 1M context | 44.2 tokens/s (tuned) | 698 tokens/s | v1.1.17 | @foureight84 (#302) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 4.0 x8 each), Ryzen 5 3600, 64 GB RAM | Maya-S24 / Maya-M-Derisked, 256K context | 44.1 / 24.9 tokens/s | 704 / 617 tokens/s | v1.1.20 | @gegnep (#395) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, power-capped at 250 W), EPYC 7452, 256 GB RAM | Maya-M / Maya-L, 128K context | 44.0 / 30.2 tokens/s | 860 / 801 tokens/s | v1.1.4 | @orochifj (#165) |
| **8x AMD Instinct MI50 32 GB** (gfx906, PCIe), EPYC 7K62, 112 GB RAM | Maya-L, 128K context | 43.3 tokens/s | 288 tokens/s | v1.1.52 | @abluesheep (#830) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x8 each), Ryzen 7 5800X3D, 126 GB RAM, NVMe | Maya-S24, 256K context | 42.9 tokens/s | 879 tokens/s (411 at 2K) | v1.1.25 | @drrck82 (#169) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-L, a coding-agent session grown from 265K to 482K tokens | 42.4 tokens/s (median of 51 answers) | - | v1.1.53 | @Andrey0710 (#873) |
| **2x RTX 4090 24 GB** (PCIe 3.0 + 4.0 x16), 2x Xeon Silver 4309Y, 188 GB RAM | Maya-S24 | 40.5 tokens/s | 1271 tokens/s | v1.1.0 | @fuad00 (#122) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 4.0 x16), Ryzen 5 5600, 92 GB DDR4 | Maya-L, 1M context | 39.6 tokens/s | 2708 tokens/s (3246 warm) | v1.1.28 | @QueTensors (#532) |
| **4x Tesla T10 15 GB** (PCIe 3.0 x16), Xeon E5-2680 v4, 63 GB RAM | Maya-S24, 100K context | 38.4 tokens/s | 393 tokens/s | v1.1.16 | @zeallag (#291) |
| **RTX 5090 32 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 96 GB DDR5, Windows 11 | Maya-XS, 64K context, tuned | 36.8 tokens/s | 2884 tokens/s (1608 at 2K) | v1.1.74 | @ahostbr (#1177) |
| **4x Tesla V100-SXM2 16 GB + RTX 3060 12 GB** (the V100s in a full NVLink 2.0 mesh, PCIe 3.0 x4 each to the host; the 3060 on PCIe only), Ryzen 9 9950X, 123 GB RAM | Maya-M, 256K context, MTP | 35.9 tokens/s | 497 tokens/s (292 at 2K) | v1.1.90 | @pavelrzn (#1484) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16 each, power-capped at 150 W), EPYC 7V12, 256 GB DDR4-3200 | Maya-L, 128K context | 34.9 tokens/s (after `--calibrate`) | 589 tokens/s | v1.1.52 | @scranst (#939) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x8 each), Ryzen 9 7945HX3D, 96 GB RAM | Maya-M / Maya-L | 33.8 / 13.3 tokens/s | 490 / 372 tokens/s | v1.1.11 | @nkhaooat (#208) |
| **RTX 3090 24 GB + RTX 3060 12 GB** (PCIe 4.0 x16), EPYC 7702P (8-channel DDR4), 141 GB RAM (a VM) | Maya-M, 128K context | 33.7 tokens/s | 682 tokens/s | v1.1.4 | @erikash (#157) |
| **2x RX 9070 16 GB** (gfx1201, PCIe x8 each), Ryzen 9 9950X, 89 GB RAM | Maya-S24, 128K context, tuned | 33.0 tokens/s | 562 tokens/s | v1.1.56 | @bob-u (#934) |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB, 160 GB of it for the GPU), Windows 11 | Maya-S, 32K context | 31.5 tokens/s | 342 tokens/s | v1.1.37 | @tobitege (#663) |
| **RTX 5090 32 GB**, Ryzen 9 7950X, 96 GB DDR5 | Maya-M | 30+ tokens/s | ~2000 tokens/s | before v1.0.30 | @siganos (#43) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, NVLink), Threadripper PRO 3955WX, 247 GB RAM | EXL3-3.05bpw, 128K context | 29.2 tokens/s | - | v1.1.9 | @catonooka (#187) |
| **2x Tesla P40 24 GB** (Pascal, PCIe 3.0 x16), EPYC 7302P (a VM), 184 GB RAM | Maya-S24 / Maya-L | 28.0 / 16.9 tokens/s | 202 / 194 tokens/s | v1.1.11 + #214 | @Jw88888 (#212) |
| **RX 7900 XTX 24 GB + Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB) | Maya-S24, 114K-token prompts | 27.5 tokens/s | 836 tokens/s (114K) | v1.1.17 | @pepuscz (#311) |
| **1x RTX 3090 24 GB** (PCIe 4.0 x16), EPYC 7702P (8-channel DDR4), 141 GB RAM (a VM) | Maya-M, 128K context | 27.0 tokens/s | 1069 tokens/s | v1.1.4 | @erikash (#157) |
| **RTX 4080 SUPER 32 GB** (a 32 GB modded card), Threadripper 3970X, 157 GB RAM, SATA SSD | Maya-S24, 262K context | 26.7 tokens/s | 1552 tokens/s | v1.1.11 | @Micro-ATP (#200) |
| **3x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2690 v4, 62 GB RAM | Maya-S, 128K context | 26.6 tokens/s | 497 tokens/s | v1.1.11 | @saatvik-viniak (#211) |
| **4x RTX 3080 20 GB**, 64 GB DDR4 | Maya-M, 512K context | 26.3 tokens/s (a day of use) | - | v1.0.33 | @CoolJohn-lab (#104) |
| **1x RTX 3090 24 GB** (power-capped at 225 W), Threadripper 3970X, 128 GB RAM | Maya-S24 | 26.0 tokens/s | 913 tokens/s | v1.1.2 | @briepala (#135) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (a VM, 32 vCPUs), 504 GB RAM | UD-Q4_K_XL / UD-Q5_K_XL / Q8_0, 512K context | 26.0 / 22.3 / 17.8 tokens/s | 1987 / 1877 / 1750 tokens/s (185K) | v1.1.32 | @talisp (#577) |
| **RTX 4090 24 GB** (PCIe 4.0 x16), 2x Xeon Silver 4310, 251 GB RAM | Maya-S24, 32K context | 25.7 tokens/s | 1963 tokens/s | v1.1.24 | @oscarlius (#420) |
| **RTX PRO 4000 Blackwell 24 GB**, Core i9-13900K, 128 GB DDR5 | Maya-S24 | 24.7 tokens/s | 1146 tokens/s | v1.1.7 | @morrisfamily (#174) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-M, 256K context | 24.6 tokens/s (normal sampling) | 1092 tokens/s (12K) | v1.1.49 | @c200762620-max (#790) |
| **RTX 5090 32 GB** (PCIe 5.0 x16), Core i9-13900K, 64 GB RAM, Windows 11 | Maya-S, 128K context | 23.0 tokens/s | 2173 tokens/s | v1.1.3 | @gianbing (#139) |
| **4x Tesla T4 16 GB**, Xeon E5-2660 v2, 220 GB RAM | Maya-S | 22.6 tokens/s | 416 tokens/s | v1.0.16 | @ksanislo (#36) |
| **2x RTX 2080 Ti 22 GB** (modded, NVLink, PCIe 3.0 x16, 250 W), Xeon E5-2686 v4, 247 GB RAM, SATA SSD | Maya-M, 1M context | 22.0 tokens/s | 533 tokens/s | v1.1.36 | @blackxwhite88 (#675) |
| **Radeon AI PRO R9700 32 GB** (gfx1201), Core i5-14400F, 128 GB RAM | Maya-S | 21.4 tokens/s | - | v1.1.12 | @potatopote-debug (#213) |
| **1x NVIDIA CMP 170HX 64 GB** (PCIe Gen2 x16), Core i7-9700K, 32 GB RAM | Maya-S24, 32K context | 20.6 tokens/s | 797 tokens/s | v1.1.8 | @Kanorin-chan (#281) |
| **2x Quadro RTX 5000 16 GB** (Turing, PCIe 3.0 x16 each, 200 W), Xeon W-2133, 94 GB RAM | Maya-S, 128K context | 18.8 tokens/s | 494 tokens/s | v1.1.39 | @arpleasa (#707) |
| **AMD Radeon 8060S** (Ryzen AI Max+ 395, 128 GB, 96 GB of it for the GPU), Windows 11 | Maya-S | 18.3 tokens/s | 320 tokens/s | v1.0.30 | @LIN-LAB-AI (#102) |
| **2x Tesla V100-SXM2 16 GB** (PCIe 3.0 x16, power-capped at 225 W), EPYC 7302, 123 GB DDR4, Ubuntu 22.04 | Maya-M, 32K context, MTP drafting | 18.3 tokens/s (after `--calibrate`) | 630 tokens/s (244 at 2K) | v1.1.84 | @PurPotato (#1383) |
| **RTX 3090 Ti 24 GB** (PCIe 3.0 x16, a VM), EPYC 7302P, 240 GB RAM | Maya-L, 32K context | 18.2 tokens/s (tuned, #177) | 791 tokens/s | v1.1.7 | @Jw88888 (#177) |
| **3x Tesla P100 16 GB** (Pascal; PCIe 3.0 x8, 3.0 x8, 2.0 x4), Ryzen 5 2600, 64 GB RAM | Maya-S24, 64K context | 17.9 tokens/s | 105 tokens/s | v1.1.28 + #479 | @maxlawrie (#504) |
| **2x RX 6800 16 GB** (gfx1030, PCIe 3.0 x16 each), Core i9-7980XE, 256 GB DDR4-2666 | Maya-L, 1M context | 16.7 tokens/s | 195 tokens/s | v1.1.56 | @digitalhomesteader (#895) |
| **RTX 4090 24 GB**, Ryzen 7 9700X, 64 GB RAM | Maya-S24, 32K context | 16.6 tokens/s | 1320 tokens/s | before v1.1.17 | @MagikEh (#274) |
| **RTX 5070 12 GB** (PCIe 4.0 x16), EPYC 7302 (4-channel DDR4), 126 GB RAM | Maya-S24, 64K context | 16.6 tokens/s | 323 tokens/s | v1.1.45 | @hugou74130 (#755) |
| **NVIDIA DGX Spark** (GB10, 121 GB unified memory) | Maya-S, 128K context | 16.5 tokens/s | ~730 tokens/s (6K prompt) | v1.1.15 | @ericoh88 (#282) |
| **RTX 4090 24 GB**, Ryzen 9 9950X3D, 192 GB DDR5, Windows 11 | Maya-L, 128K context | 16.4 tokens/s | 1371 tokens/s | v1.0.24 | @npc97 (#63) |
| **Radeon AI PRO R9700 32 GB** (gfx1201, in a KVM VM), Ryzen 9 7900 (20 vCPU), 128 GB RAM | Maya-M, 256K context | 15.6 tokens/s | 404 tokens/s (369 at 2K) | v1.1.70 | @paq85 (#1093) |
| **RTX A4000 16 GB** (power-capped at 110 W), Core i7-14700, 64 GB DDR5-5600 | Maya-XS, 256K context, a real coding session | 15.2 tokens/s (15.6 at 32K) | 573 tokens/s (21K-token prompt) | v1.1.64 | @kai-r (#999) |
| **RTX 5090 Laptop 24 GB**, Core Ultra 9 275HX, 64 GB RAM, Windows 11 (a laptop) | Maya-S24 | 14.5 tokens/s | 994 tokens/s | v1.0.30 | @klvnblst (#67) |
| **RTX 3090 24 GB** (PCIe 4.0 x16, power limit 262.5 W), Ryzen 5 5600X, 64 GB DDR4, Windows 11 | Maya-XS, 128K context, drafting off | 13.3 tokens/s (after `--calibrate`) | 1049 tokens/s (574 at 2K) | v1.1.86 | @ByteJuggler (#1429) |
| **2x RTX 4060 Ti 16 GB** (PCIe 3.0 x8 each), Core i7-10700K, 128 GB DDR4, SATA SSD | UD-IQ3_XXS, 128K context | 13.0 tokens/s | 385 tokens/s | v1.1.42 | @oisee (#723) |
| **RTX 4090 24 GB**, Core i9-13900K, 64 GB DDR5-6000, Windows 11, dual NVMe | Maya-S24, 256K context, 4 GB RAM reserve, drafting off | 12.15 tokens/s | 1,118.5 tokens/s (298 at 2K) | v1.2.22 | @Vyviel (#1825) |
| **Quadro P5200 16 GB** (Pascal, a laptop: HP ZBook 17 G5, PCIe 3.0 x16), Core i7-8850H, 64 GB DDR4-2667, Windows 11 | Maya-XS, 32K context, drafting off | 5.5 tokens/s | 95 tokens/s (92 at 2K) | v1.1.88 + #1431 | @Haukr777 (#1440) |

</details>

<details><summary><b>DeepSeek-V4.1-Flash speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **8x RTX 5090 32 GB**, Xeon Gold 6530, 1 TB RAM | Maya-S, 512K context, `--parallel 4` | **184.2 tokens/s** | 2510 tokens/s | v1.1.34 | @etevrfed34-commits (#585) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16, BAR1 P2P, 300 W each, `--tp 2`), 2x Xeon Platinum 8380, 251 GB RAM, SSD | Maya-S of 1214 (IQ4_NL Engram in RAM), 1M context, `--parallel 4`, DSpark (API bench) | **130-211 tokens/s** (code; 108-132 prose; 170-187 at 362K, 172 at 728K) | **6,168-6,845 tokens/s** (128K-362K cold; 5,890 at 728K) | v1.2.35 + #1845, #2007, #2012, #2044, #2045, #2096 + local patches | @oscarlius |
| **2x H100 80 GB** (PCIe 5.0 x8 and x16), Xeon Platinum 8488C, 504 GB RAM, Debian 13 | Maya-M, 1M context, FP4 KV, DSpark, `--tp 2 --parallel 4` | **179.2 tokens/s** | 3852 tokens/s (1965 at 2K) | v1.2.35 | @Molyleaf (#2047) |
| **1x RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Core i9-14900K, 192 GB RAM, Windows 11 | Maya-S of 1214, 256K context, DSpark (API bench) | **102.5 tokens/s** (short; 101.4 at 80K; 107.7 warm) | **5,915 tokens/s** (80K cold; 6,126 warm) | v1.2.39 | @DikiyLifter (#2182) |
| **10x RTX 3090 24 GB** (tensor parallel 2, PCIe 4.0 x4 each, 200 W), Xeon (24 threads), 64 GB RAM | EXL3 2.9 bpw, 1M context | **97.0 tokens/s** | 2390 tokens/s (128K) | v1.1.28 | @DoktorMincs (#494) |
| **2x RTX 3090 24 GB + 1x RTX PRO 5000 Blackwell 48 GB**, EPYC 7302P, 224 GB DDR4-2666, Arch Linux | Maya-XS, 1M context, DSpark | **91.3 tokens/s** | 1344 tokens/s (716 at 2K) | v1.1.93 | @apriori (#1552) |
| **4x RTX 4090 24 GB** (350 W each), EPYC 7702, 252 GB RAM | Maya-S, 256K context, DSpark | 89.8 tokens/s | 1101 tokens/s (523 at 2K) | v1.1.74 | @morlz (#1096) |
| **RTX 6000D 85 GB** (PCIe 5.0 x16), Threadripper PRO 9965WX, 251 GB RAM | EXL3 2.9 bpw, 512K context | **89.3 tokens/s** | 1687 tokens/s (2836 at 33K) | v1.1.25 | @Ross-Yang-94 (#423) |
| **1x RTX 4090 48 GB** (PCIe 4.0 x16), EPYC 9B14, 283 GB RAM | Maya-S, 256K context | 87.9 tokens/s | 1414 tokens/s (450 at 2K) | v1.1.65 | @wangminle (#1021) |
| **2x A100-SXM4 80 GB**, Xeon Platinum 8360Y, 1 TB RAM | Maya-S, 1M context | **87.4 tokens/s** | 2084 tokens/s | v1.1.34 | @SunYong0821 (#445, #594) |
| **5x RTX 4090 24 GB** (300 W each), EPYC 7763, 504 GB RAM | Maya-S, 256K context, DSpark | 84.1 tokens/s | 1013 tokens/s (446 at 2K) | v1.1.74 | @morlz (#1096) |
| **2x RX 7900 XTX 24 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | Maya-XS (v2), 512K context, `DS4_INDEX_TC=1` | **82.5 tokens/s** | 1587 tokens/s (130K; 663 at 8K) | v1.1.50 + #801 | @pepuscz (#797) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-S, 256K context | 72.3 tokens/s | 1757 tokens/s | v1.1.43 | @Andrey0710 (#737) |
| **2x RX 7900 XTX 24 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | turboderp EXL3 2.25 bpw, 1M context, DSpark | 69.4 tokens/s | 1801 tokens/s (120K; 932 at 8K) | v1.1.56 + #867, #904, #945, #967, #968 | @pepuscz (#969) |
| **2x RTX PRO 5000 Blackwell 72 GB**, Ryzen 9 9950X3D, 249 GB DDR5 | Maya-S, 512K context | 68-71 tokens/s (prose), up to 162 (code), tuned | ~3700 tokens/s (42K) | v1.1.28 | @realsquall1980-art (#424) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), 2x Xeon Platinum 8380, 251 GB RAM, SATA SSD | Maya-S, 256K context | **67.5 tokens/s** | 1087 tokens/s (400 at 2K) | v1.1.51 | @oscarlius |
| **2x RX 7900 XT 20 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), internal NVMe | Mia-AiLab EXL3 2.5 bpw (1214), 512K context, DSpark, lossless | 63.9 tokens/s (settled; 44.1 cold, 43.4 `--bench`) | 1,653 tokens/s (120K; 1,605 at 160K; 739 at 8K `--bench`) | v1.2.21 + #1901, #1936, #2078, #2081 | @zyYuc (#2083) |
| **1x A100-SXM4 80 GB**, Xeon Platinum 8360Y, 1 TB RAM | Maya-S, 1M context | 60.2 tokens/s | 241 tokens/s | v1.1.34 | @SunYong0821 (#594) |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-XS of 1214, 256K context, DSpark | 58.3 tokens/s | 842 tokens/s (475 at 2K) | v1.2.17 | maintainer |
| **2x NVIDIA CMP 170HX 80 GB** (unlocked, 225 W each, TP=2, PCIe 3.0 x16), 2x Xeon E5-2673 v4, 188 GB RAM | Maya-S (IQ2_XXS experts, Q8_0 dense), 65K context, DSpark + suffix lookup (API bench, 32K prompt, 512 tokens) | 58-169 tokens/s (60 prose, 133 Python, 169 repeating) | 2,147-3,559 tokens/s (32K; 2,182 prose, 2,875 Python, 3,559 repeating) | v1.2.22 | @weicj (#1824) |
| **2x NVIDIA CMP 170HX 64 GB**, EPYC 7R13, 512 GB RAM | Maya-S, 1M context | 57.4 tokens/s | 360 tokens/s (117 at 2K) | v1.1.58 | @uris-code1 (#961) |
| **1x RTX 4080 SUPER 32 GB** (a 32 GB modded card, PCIe 4.0 x16), EPYC 7713P, 256 GB DDR4-2666, Ubuntu 24.04 | Maya-M of 1214, 1M context, DSpark | 54.3 tokens/s | 1,031 tokens/s (359 at 2K) | v1.2.25 | @Vrownie (#2295) |
| **RTX 3090 24 GB + RTX 3060 12 GB** helper (PCIe 4.0 x16), Threadripper PRO 3975WX, 247 GB RAM, Ubuntu 26.04.1 | Maya-S of 1214, 1M context, DSpark | 53.7 tokens/s | 1,136 tokens/s (401 at 2K) | v1.2.19 | @zeljkokalezic (#1809) |
| **4x AMD Instinct MI100 32 GB** (gfx908, PCIe 4.0 x16 each), EPYC 7402, 252 GB RAM | Maya-XS, 32K context | 51.8 tokens/s | 172 tokens/s | v1.1.22 | @nsaxploit (#396) |
| **4x RTX 3090 24 GB** (PCIe 3.0, SM clocks capped at 1500 MHz), Threadripper 1950X, 126 GB RAM | Maya-S, 256K context | 50-53 tokens/s (code), 40-43 (prose) | 947 tokens/s (10K), 1954 (90K) | v1.1.26 | @mgabor3141 (#448) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe x16), EPYC 74F3, 512 GB DDR4 ECC, Linux, ROCm 7.2.1 | Maya-S, 512K context, FP4 KV, DSpark, `--parallel 4 --tp 2`, DMA + DSpark VRAM cap | 49.1 tokens/s (57.4 across 4 streams) | 845 tokens/s (6.7K) | v1.2.13 | @eiknarf88 (#1708) |
| **2x NVIDIA A40 48 GB** (PCIe 4.0 x16), 2x Xeon Gold 6330, 256 GB RAM, Windows Server 2022 | Maya-S, 256K context | 48.9 tokens/s (tuned) | ~660 tokens/s (3K) | v1.1.28 | @yjyz1011 (#508) |
| **2x RX 7900 XTX 24 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | turboderp EXL3 2.25 bpw, 1M context, DSpark | 48.6 tokens/s | 650 tokens/s (8K) | v1.1.56 | @pepuscz (#905) |
| **2x RTX PRO 6000 Blackwell 96 GB** (tensor parallel 2, PCIe 5.0), Core Ultra 7 270K Plus, 188 GB DDR5 | UD-Q8_K_XL, 1M context, DSpark | 48.3 tokens/s | 1245 tokens/s (3360 at 48K) | v1.1.51 | @markrussi (#819) |
| **2x RTX 3090 24 GB**, EPYC 7413, 256 GB RAM, Debian testing | Maya-M of 1214, 256K context | 48.1 tokens/s | 953 tokens/s (8K `--bench`) | v1.2.43 | @FidoWue (#2280) |
| **RTX 5090 32 GB** (600 W, PCIe 5.0 x16) + **2x RTX 3090 24 GB** (about 297 W each, flat 787 mV curve), Threadripper PRO 9965WX (overclocked, 5.4 GHz on all cores), 255 GB DDR5-6400, Windows 11 | UD-Q3_K_XL, 384K context, DSpark | 47.2 tokens/s | 566 tokens/s (8K) | v1.1.76 | @kyle-see (#1242) |
| **RTX 5090 32 GB** (PCIe 5.0 x16) + **2x Quadro RTX 8000 48 GB** (OCuLink / USB4, Gen3 x2), Ryzen 9 9950X3D, 64 GB DDR5-6000, Linux | UD-IQ1_M of 1214 (hand-made pack), 64K context | 45.7 tokens/s | 712 tokens/s (433 at 2K) | v1.2.19 | @KCrawford100 (#1776) |
| **RTX 4090 24 GB** (PCIe 4.0 x8), Ryzen 9 9950X3D, 192 GB DDR5 | Maya-XS, 64K context | 44.1 tokens/s | 539 tokens/s | v1.1.27 | @naeq (#503) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2630 v4, 504 GB RAM | Maya-S / UD-Q4_K_XL / UD-Q8_K_XL, 64K context | 44.0 / 28.6 / 29.7 tokens/s | 592 / 236 / 233 tokens/s | v1.1.49 | @HansStrupat (#785) |
| **2x RTX 4090 D 48 GB** (300 W each, PCIe 4.0 x16), EPYC 7452, 512 GB RAM | EXL3 2.9 bpw, 256K context, DSpark | 43.7 tokens/s | 1236 tokens/s (669 at 2K) | v1.1.76 | @handmade0octopus (#1006) |
| **RX 7900 XTX 24 GB** (PCIe 4.0 x4) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | turboderp EXL3 2.25 bpw, 1M context, DSpark | 43.3 tokens/s | 371 tokens/s (8K) | v1.1.56 | @pepuscz (#908) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (a VM, 32 vCPUs), 504 GB RAM | UD-Q8_K_XL, 256K context | 43.2 tokens/s | 1862 tokens/s (174K) | v1.1.32 | @talisp (#577) |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB, 160 GB of it for the GPU), Windows 11 | orcarouter abliterated Mix-128G, 256K context, DSpark | 43.2 tokens/s | 453 tokens/s | v1.1.37 | @tobitege (#663) |
| **2x RX 7900 XTX 24 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | Maya-S, 512K context, `DS4_INDEX_TC=1` | 41.7 tokens/s (49.4 after a 130K-token prompt, cached) | 1378 tokens/s (130K; 478 at 8K) | v1.1.48 + #801 | @pepuscz (#797) |
| **RTX 3090 24 GB + RTX 3060 12 GB** helper (PCIe 4.0 x16), Threadripper PRO 3975WX, 247 GB RAM, Ubuntu 26.04.1 | Maya-XS of 1017, 1M context, DSpark (512-token answers) | 40.5 tokens/s | 1,115 tokens/s (1,630 at 32K, 1,782 at 64K) | v1.2.19 | @zeljkokalezic (#1791) |
| **1x L40S 48 GB** (vGPU), 32 vCPUs, 503 GB RAM, Ubuntu 22.04 | UD-Q8_K_XL of 1214 (hand-built pack), 1M context, DSpark, `--parallel 2` | 40.0 tokens/s | 1,303 tokens/s (2,148 at 32K, 2,353 at 128K) | v1.2.18 | @talisp (#1753) |
| **4x RTX 3090 24 GB** (PCIe 4.0 x16), Threadripper PRO 3975WX, 502 GB RAM | UD-Q8_K_XL, 256K context | 37.1 tokens/s | 596 tokens/s | v1.1.50 | @bandito1 (#766) |
| **2x AMD Radeon 8060S** (Strix Halo, 128 GB unified memory each, two nodes over USB4), Ryzen AI Max+ 395 | Maya-XS, 1M context, DSpark, local abliteration vector | 36.5 tokens/s | 672 tokens/s (495 at 2K) | v1.2.27 + local USB4 patch | @rjnevins (#2102) |
| **4x RX 7900 XT 20 GB** (gfx1100, `--tp 4`, tuned), 2x Xeon E5-2699C v4 (a Dell T7910), 1 TB DDR4-2400 | UD-Q4_K_XL | 35.0 tokens/s | - | v1.1.32 | @Cass67 (#566) |
| **1x GTX 1080 Ti 11 GB + 1x RTX 2060 6 GB**, EPYC 9654, 256 GB RAM, Ubuntu | Maya-S of 1214, 128K context, DSpark + suffix lookup, `--parallel 2`, tuned (`DS4_SPLIT=36,4`) | 34.4 tokens/s | 108 tokens/s (8K) | v1.2.39 | @tannerln7 (#2254) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 3.0 x16 each), Xeon E5-2690 v4, 126 GB RAM | Maya-XS, 256K context | 34.0 tokens/s | 444 tokens/s | v1.1.55 | @imaginitivename (#890) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x8, 270 W), Core Ultra 7 265K, 192 GB DDR5 | Maya-S, 1M context, tuned | 33.3 tokens/s | 467 tokens/s | v1.1.35 | @Jellepepe (#614) |
| **2x RX 7900 XTX 24 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on the internal NVMe | LibertAIDAI EXL3 2.9 bpw, 1M context, DSpark | 32.6 tokens/s | 1455 tokens/s (160K; 376 at 8K) | v1.1.56 + #867, #904, #945, #967, #968 | @pepuscz (#987) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-XS (v2), 256K context, DSpark | 32.0 tokens/s | 420 tokens/s | v1.1.51 | @c200762620-max (#815) |
| **RTX 5070 12 GB** (PCIe 4.0 x16), EPYC 7302 (4-channel DDR4-2666), 126 GB RAM, Ubuntu 24.04 | Maya-XS of 1214, 128K context, DSpark | 32.0 tokens/s | 1094 tokens/s (459 at 2K) | v1.2.21 | @hugou74130 (#1812) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, tensor parallel 2), 2x Xeon E5-2696 v3, 252 GB DDR4, Ubuntu 26.04.1, ROCm 7.14.1 | Maya-M of 1214, 256K context, DSpark, `MAYA_DS4_TP_GGUF_UNEVEN=1` (tuned) | 30.7 tokens/s (27-55 warm) | 690 tokens/s (210 at 2K) | v1.2.44 | @acmebiella-spec (#2309) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, tensor parallel 2), 2x Xeon E5-2696 v3, 252 GB RAM, Ubuntu 26.04.1 | LibertAIDAI EXL3 2.9 bpw (1214), 262K context, DSpark | 25.7 tokens/s (cold `--bench`; ~40 warm) | 725 tokens/s (8K; 232 at 2K) | v1.2.35 + local server patch | @acmebiella-spec (#2036) |
| **Tesla V100 32 GB** (PCIe 3.0 x16, power-capped at 150 W), Xeon E5-2680 v4, 128 GB DDR4-2400 | Maya-XS (v2) | 24.5 tokens/s | 510 tokens/s after `--calibrate` (355 before) | v1.1.61 | @wairentiun (#978) |
| **Radeon AI PRO R9700 32 GB** (gfx1201, in a Proxmox VM), Ryzen 9 7900 (20 vCPU), 126 GB RAM | Maya-XS (v2), 256K context | 23.9 tokens/s | 686 tokens/s (255 at 2K) | v1.1.65 | @paq85 (#1010) |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v3, 128 GB DDR3L, Windows 10 | Maya-S, 64K context | 23-26 tokens/s (long answers) | 377 tokens/s | v1.1.26 | @noahark (#450) |
| **2x RTX 2080 Ti 22 GB** (modded, PCIe 3.0 x16, power-capped at 250 W), 2x Xeon E5-2696 v4, 94 GB RAM | Maya-XS, 128K context | 23.1 tokens/s | 317 tokens/s | v1.1.36 | @NorwinYu (#659) |
| **2x RTX 4090 24 GB** (PCIe 3.0 + 4.0 x16), 2x Xeon Silver 4309Y, 188 GB RAM | Maya-XS, 64K context | 21.5 tokens/s | 573 tokens/s | v1.1.22 | @fuad00 (#393) |
| **RTX 4000 Ada 20 GB**, Xeon w7-3455, 255 GB DDR5, Windows 11 | Maya-XS, 256K context | 21.1 tokens/s | 518 tokens/s (20K) | v1.1.29 | @pietroMastro92 (#534) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x8 each), Ryzen 9 5900XT, 128 GB DDR4-3200 | Maya-S, 64K context | 20.8 tokens/s | 344 tokens/s | v1.1.34 | @pirosap (#586) |
| **2x Tesla P40 24 GB** (Pascal, TP=2), 2x Xeon E5-2680 v2, 256 GB DDR3, Linux | Maya-XS of 1214, 128K context, DSpark, tuned | 19.6-33.2 tokens/s | 263-308 tokens/s (24K-98K) | v1.2.19 | @ghbench (#1892) |
| **RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16), Core i7-14700KF, 63 GB RAM, ROCm 10.2 | Maya-XS, 64K context, DSpark | 18.4 tokens/s | 395 tokens/s (146 at 2K) | v1.1.46 | @Cayaf89 ([#757](https://github.com/mw00/MayaEngine/issues/757)) |
| **2x RTX 5060 Ti 16 GB** (PCIe 4.0 x8 each, 180 W), Threadripper 3970X, 126 GB RAM, Ubuntu Linux | turboderp EXL3 2.25 bpw, 262K context, DSpark | 18.2 tokens/s | 344 tokens/s (122 at 2K) | v1.2.10 | @dWacing (#1676) |
| **4x Tesla P100 16 GB** (Pascal), Xeon E5-2660 v4, 160 GB RAM, Ubuntu | Maya-XS of 1214, 256K context, DSpark | 18.0 tokens/s | 108 tokens/s (92 at 2K) | v1.2.19 + #1818 | @itsskin (#1850) |
| **RTX 4060 Ti 16 GB**, Core i7-14700K, 128 GB RAM, Windows 11 | Maya-XS of 1214, 256K context, drafting off | 14.4 tokens/s | 88 tokens/s (2.7K) | v1.2.19 | @Artur400tr (#1783) |
| **2x Quadro RTX 5000 16 GB** (PCIe 3.0 x16) + **Quadro P4000 8 GB** helper (PCIe 3.0 x8), Xeon W-2133, 94 GB DDR4, Ubuntu 24.04 | Maya-XS of 1214, 128K context, DSpark | 13.8 tokens/s | 384 tokens/s (203 at 2K) | v1.2.18 + local patches | @arpleasa (#1781) |
| **RTX 3090 24 GB** (PCIe 4.0 x16), Ryzen 9 3900X, 64 GB DDR4-3000, Windows 11 | Maya-XS of 1214, 64K context, `--ssd-cache auto` | 11.7 tokens/s | 427 tokens/s (128 at 2K) | v1.2.22 | @capylab (#1867) |

</details>

<details><summary><b>MiniMax-M3.1-Flash speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-XS, 256K context, DSpark, refusal ablation on | **78.4 tokens/s** | 1186 tokens/s (1332 at 2K) | v1.1.64 | @Andrey0710 (#1005) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-S, 256K context, DSpark | **48.6 tokens/s** | 757 tokens/s | v1.1.43 | @Andrey0710 (#738) |
| **RTX 3090 24 GB + 8x RTX 5060 Ti 16 GB** (PCIe 3.0 x8 each), 183 GB RAM | EXL3 3.5 bpw, tensor parallel 4 + DSpark, 8K context | 38.2 tokens/s (code), 32.4 (prose) | - | v1.1.27 + #477 | @needmorevram (#477) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (a VM, 32 vCPUs), 504 GB RAM | Maya-S / EXL3 3.55 bpw, 256K context | 23.4 / 16.7 tokens/s | 332 / 273 tokens/s (158K) | v1.1.32 | @talisp (#577) |
| **2x RTX 3090 24 GB** (power-capped at 230 W), EPYC 7543 (a VM, 32 vCPUs), 224 GB RAM | Maya-S, 200K context, DSpark | 22.0 tokens/s (code), 18.4 (prose) | 163 tokens/s (10K) | v1.1.30 | @noonghunna (#549) |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB, 160 GB of it for the GPU), Windows 11 | Maya-S, 128K context, DSpark | 21.0 tokens/s | 139 tokens/s | v1.1.37 | @tobitege (#663) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-XS, 256K context, DSpark | 14.5 tokens/s | 254 tokens/s | v1.1.51 | @c200762620-max (#816) |

</details>

<details><summary><b>Hy4.1-Flash speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16, BAR1 P2P, 255 W each, `--tp 4`), 2x Xeon Platinum 8380, 251 GB RAM, Linux | Maya-L, 64K context, Q8 streaming KV, official Q6_K DFly2.1 (CLI/API bench) | **296.1-300.7 tokens/s** (DFly2.1, peak 453.9; 145.1-157.6 plain; 365.6 at 4x parallel) | **5,214 tokens/s** (8K; 4,128 at 32K; 2,118 at 227K) | v1.2.43 + #2250-#2252, #2267, #2288, #2296, #2306 + local patches | @oscarlius (#2318) |

</details>

<details><summary><b>Hy4-Flash speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16 each), 2x Xeon Gold 6138, 183 GB RAM | Maya-XS / Maya-S, 32K context, MTP drafting | **88.7 / 84.2 tokens/s** | 1607 / 1566 tokens/s | v1.1.68 | maintainer |
| **RTX 3090 24 GB** (PCIe 4.0 x16) + **RTX 3080 20 GB** (PCIe 4.0 x4), Ryzen 9 9900X, 128 GB DDR5, Linux | Maya-S, 32K context, MTP drafting | 73.6 tokens/s | 590 tokens/s (473 at 2K) | v1.1.84 | @gappoi001-droid (#1356) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16, 275 W each, `--tp 4`), 2x Xeon Platinum 8380, 251 GB RAM, Linux | Maya-L, 64K context, drafting off (API bench) | **72.9 tokens/s** (98.2 warm multi-turn) | **4,119 tokens/s** (8K; 3,406 at 32K) | v1.1.84 + #1348-#1373, #1727 | @oscarlius |
| **3x RX 7900 XTX 24 GB** (PCIe 3.0 x8/x16/x8), i9-10980XE, 188 GB DDR4, Linux | Maya-S, 32K context, tensor parallel over 3 GPUs | 43.9-48.2 tokens/s | 1053 tokens/s | v1.1.68 | @Antero128 (#1055) |
| **RTX 5090 32 GB** (PCIe 5.0 x16) + **RTX 4090 24 GB** (PCIe 4.0 x4 riser), Core i7-13700K, 153 GB RAM, Linux | Maya-L, 1M context, MTP drafting | 24.2 tokens/s | 376 tokens/s (212 at 2K) | v1.1.71 | @CDC6600 (#1110) |
| **RTX 4090 24 GB** (PCIe 4.0 x16), Ryzen 5 5600X, 128 GB RAM, Linux | Maya-L, 32K context | 23 tokens/s | 420 tokens/s | v1.1.71 | @lodos2005 (#1101) |
| **Tesla V100 32 GB** (PCIe 3.0 x16), Ryzen 9 7950X, 62 GB DDR5, Linux | Maya-S, 32K context, DFly2 drafting | 57.7 tokens/s | 582 tokens/s (402 at 2K) | v1.1.85 | @merbanan (#1297) |

</details>

<details><summary><b>Qwen-3.8-Flash-Next (CYBER-FROST) speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **Radeon AI PRO R9700 32 GB** (gfx1201, in a KVM VM), Ryzen 9 7900 (20 vCPU), 128 GB RAM | Q5_K_M, 256K context | 31.7 tokens/s | 734 tokens/s (526 at 2K) | v1.1.70 | @paq85 (#1093) |

</details>

<details><summary><b>Inkling 2 Mini speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **RTX 4090 24 GB**, Ryzen 9 7950X, 30 GB RAM | unsloth UD-Q4_K_XL, 256K context, FP8 KV | 251.8 tokens/s | 4695 tokens/s | v1.1.87 | @atakann (#1430) |
| **RX 7900 XTX 24 GB** (gfx1100), Ryzen 7 7800X3D, 32 GB RAM | unsloth UD-Q4_K_XL, 128K context | 109.1 tokens/s | 2267 tokens/s | v1.1.74 | @lazm0 (#1116) |
| **RTX 5060 Ti 16 GB** (PCIe 5.0 x8), Core i7-12700, 128 GB RAM, Windows 11 | Maya-L, 32K context, FP8 KV, no drafting | 40.1 tokens/s | 1680 tokens/s (1649 at 2K) | v1.1.85 | @Thymos2027 (#1170) |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, Windows 11 | Maya-L, 32K context, FP8 KV, oneMKL installed | 34.2 tokens/s | 1043 tokens/s (1119 at 2K) | v1.1.90 | maintainer |
| **Intel Arc A770 16 GB**, Ryzen 7 5800X3D, 32 GB RAM, Arch Linux | Maya-L, 64K context, FP8 KV, no drafting, two driver settings set by hand | 17.8 tokens/s | 389 tokens/s (441 at 2K) | v1.1.90 | @danexpo (#1481) |

</details>

<details><summary><b>Ling-3.2-air speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-S, MTP drafting, FP16 cache | 107.8 tokens/s | 1823 tokens/s (1875 at 2K) | v1.1.82 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-S, MTP drafting, FP16 cache | 124.7 tokens/s | 3561 tokens/s (1908 at 2K) | v1.1.82 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-M, MTP drafting, FP16 cache | 125.5 tokens/s | 2834 tokens/s (1888 at 2K) | v1.1.82 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-M, MTP drafting, FP16 cache | 124.1 tokens/s | 3498 tokens/s (1893 at 2K) | v1.1.82 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-L, MTP drafting, FP16 cache | 127.8 tokens/s | 3383 tokens/s (1810 at 2K) | v1.1.82 | maintainer |

On one card part of Maya-S's experts run from RAM.

</details>

<details><summary><b>Qwen4-35B-A3B speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K context, 8-bit KV, drafting off | **94.6 tokens/s** (+4.8% vs v1.2.5) | 1,655 tokens/s (+11.3%; 1,926 at 2K, +13.6%) | v1.2.6 | maintainer |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K context, 8-bit KV, MTP drafting (`--mtp`) | **124.1 tokens/s** (+22.0% vs v1.2.5) | 1,586 tokens/s (+12.4%; 1,860 at 2K, +14.7%) | v1.2.6 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, layer split `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K context, 8-bit KV, drafting off | **94.0 tokens/s** (+4.1% vs v1.2.5 1x) | 2,138 tokens/s (+43.7%; 2,073 at 2K, +22.2%) | v1.2.6 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, layer split `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K context, 8-bit KV, MTP drafting (`--mtp`) | **124.1 tokens/s** (+22.0% vs v1.2.5 1x) | 2,054 tokens/s (+45.6%; 1,979 at 2K, +22.0%) | v1.2.6 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, layer split `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K context, 8-bit KV, drafting off | **92.7 tokens/s** (+2.7% vs v1.2.5 1x) | **2,633 tokens/s** (+76.9%; 2,324 at 2K, +37.0%) | v1.2.6 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, layer split `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K context, 8-bit KV, MTP drafting (`--mtp`) | **123.7 tokens/s** (+21.6% vs v1.2.5 1x) | 2,569 tokens/s (+82.1%; 2,256 at 2K, +39.1%) | v1.2.6 | maintainer |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB unified, 160 GB for the GPU, Gorgon Halo), Linux | unsloth UD-IQ1_S, 32K context, 8-bit KV, drafting off | 70.7 tokens/s (+25.0% vs v1.2.5) | **1,777 tokens/s** (+92.7%; 1,907 at 2K, +79.3%) | v1.2.6 | maintainer |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB unified, 160 GB for the GPU, Gorgon Halo), Linux | unsloth UD-IQ1_S, 32K context, 8-bit KV, MTP drafting (`--mtp`) | **106.0 tokens/s** (+38.8% vs v1.2.5) | 1,677 tokens/s (+89.8%; 1,809 at 2K, +76.7%) | v1.2.6 | maintainer |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, Windows 11 | unsloth UD-IQ1_S, 32K context, 8-bit KV, drafting off (default) | **74.2 tokens/s** (+38.2% vs v1.2.5) | **1,123 tokens/s** (+118.2%; 1,243 at 2K, +78.0%) | v1.2.6 | maintainer |
| **1x RX 7900 XTX 24 GB** (gfx1100, ROCm 10.1), Ryzen 7 5700X, 31 GB RAM, CachyOS Linux | FITQ 4.0 bpw, 262K context, 8-bit KV, MTP + lookup | **139.0 tokens/s** | **5,519 tokens/s** (3,365 at 2K) | v1.2.14 | @brocasm (#1697) |
| **2x Quadro RTX 5000 16 GB** (Turing, PCIe 3.0 x16 each), Xeon W-2133, 94 GB RAM, Linux | FITQ 4.0 bpw, 128K context, 8-bit KV, MTP + lookup | **101.3 tokens/s** | 2,158 tokens/s (1,952 at 2K) | v1.2.11 + local patches | @arpleasa (#1670) |
| **2x Intel Arc PRO B70 32 GB** (64 GB VRAM), EPYC 7443P, 448 GB DDR, Ubuntu 26.04.1 LTS | FITQ 4.0 bpw, 512K context | **100.9 tokens/s** | 2,258 tokens/s (2,304 at 2K) | v1.2.12 | @vikcious (#1680) |
| **1x A100 80 GB**, Intel Xeon (Sapphire Rapids), 256 GiB RAM, RHEL 10 | FITQ 4.0 bpw, 512K context | **302.0 tokens/s** | 7,694 tokens/s (8,562 at 2K) | v1.2.15 | @rorait (#1714) |
| **3x Tesla P100 16 GB**, 2x Xeon Gold 6240, 256 GB RAM, Ubuntu 24 | FITQ 4.0 bpw, MTP, 128K context, 8-bit KV | 56.3 tokens/s | 219 tokens/s (118 at 2K) | v1.2.22 | @uris-code1 (#1826) |
| **Quadro P5200 16 GB** (Pascal, a laptop: HP ZBook 17 G5, PCIe 3.0 x16), Core i7-8850H, 64 GB DDR4-2667, Windows 11 | FITQ 4.0 bpw, 64K context, 8-bit KV, greedy, thinking off | 31.2 tokens/s | 511 tokens/s (585 at 2K) | v1.2.12 + #1685 | @Haukr777 (#1686) |
| **1x Quadro P4000 8 GB** (Pascal, PCIe 3.0 x8), Xeon W-2133, 94 GB RAM, Linux | FITQ 4.0 bpw, 128K context, 8-bit KV, MTP + lookup | 29.6 tokens/s | 340 tokens/s (387 at 2K) | v1.2.11 + local patches | @arpleasa (#1670) |

MTP drafting rows compare v1.2.6 with the updated Q8_0 `--mtp` drafter (draft window 4) against v1.2.5's built-in MTP drafter (window 8). On 12 GB Intel Arc cards drafting defaults to off.

</details>

<details><summary><b>Mistral 5 Nano speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **6x Tesla V100-SXM2 16 GB** (IBM AC922: 2x POWER9, TP=6, ppc64le), 213 GiB RAM, AlmaLinux 8.10 | unsloth UD-Q4_K_XL + MTP Q8_0, 262K context (HTTP chat / raw ids) | **151.5-176.1 tokens/s** (HTTP chat; 120.8-126.9 raw ids) | ~1,800 tokens/s (7.9K) | v1.2.32 | @penink-WH (#1929) |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, TP=3), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-M, MTP | **149.3 tokens/s** (106.7 plain) | 1,390 tokens/s (1,521 at 2K) | v1.2.28 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, TP=3), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-S, MTP | **148.0 tokens/s** (109.4 plain) | 1,397 tokens/s (1,505 at 2K) | v1.2.28 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, TP=3), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-L, MTP | **140.3 tokens/s** (108.2 plain) | 1,347 tokens/s (1,329 at 2K) | v1.2.24 | maintainer |
| **3x Quadro RTX 6000 24 GB** (TP=3), Core i7-9700K, 128 GB DDR4, Ubuntu 26 | Maya-M, 1M context, 8-bit KV, modified chat template | **121.8 tokens/s** | 3,008 tokens/s (3,049 at 2K) | v1.2.30 | @harment (#1890) |
| **AMD Gorgon Halo + RX 7900 XTX 24 GB** (192 GB unified + USB4 eGPU), Linux | Maya-M, MTP | **114.9 tokens/s** (79.3 plain) | 3,025 tokens/s (3,592 at 2K) | v1.2.28 | maintainer |
| **AMD Gorgon Halo + RX 7900 XTX 24 GB** (192 GB unified + USB4 eGPU), Linux | Maya-S, MTP | **106.9 tokens/s** (78.3 plain) | 2,976 tokens/s (3,511 at 2K) | v1.2.28 | maintainer |
| **2x Quadro GV100 32 GB** (PCIe 3.0 x16, TP=2), 2x Xeon Gold 6130, 376 GB RAM, Linux | Maya-L, MTP, 64K context | **105.2 tokens/s** | 661 tokens/s (608 at 2K) | v1.2.24 | @josejavierlizano-wq (#1844) |
| **AMD Gorgon Halo + RX 7900 XTX 24 GB** (192 GB unified + USB4 eGPU), Linux | Maya-L, MTP | **101.2 tokens/s** (79.5 plain) | **3,233 tokens/s** (3,672 at 2K) | v1.2.24 | maintainer |
| **3x Quadro RTX 6000 24 GB** (TP=3), Core i7-9700K, 128 GB DDR4, Ubuntu 26 | Maya-L, 256K context, f16 KV, modified chat template | **100.5 tokens/s** | 2,773 tokens/s (2,797 at 2K) | v1.2.30 | @harment (#1890) |
| **RX 7900 XTX 24 GB** (gfx1100, USB4 eGPU), Ryzen AI Max+ PRO 495, 192 GB RAM, Linux | Maya-M, MTP | **96.7 tokens/s** (57.5 plain) | 2,133 tokens/s (2,266 at 2K) | v1.2.28 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, PP=2), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-S, MTP | **93.8 tokens/s** (71.2 plain) | 1,308 tokens/s (1,484 at 2K) | v1.2.28 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, PP=2), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-L, MTP | **91.2 tokens/s** (64.7 plain) | 1,398 tokens/s (1,521 at 2K) | v1.2.24 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, PP=2), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-M, MTP | **91.1 tokens/s** (69.6 plain) | 1,318 tokens/s (1,497 at 2K) | v1.2.28 | maintainer |
| **RX 7900 XTX 24 GB** (gfx1100, USB4 eGPU), Ryzen AI Max+ PRO 495, 192 GB RAM, Linux | Maya-S, MTP | **89.4 tokens/s** (57.5 plain) | 2,186 tokens/s (2,389 at 2K) | v1.2.28 | maintainer |
| **RX 7900 XTX 24 GB** (gfx1100, USB4 eGPU), Ryzen AI Max+ PRO 495, 192 GB RAM, Linux | Maya-L, MTP | **84.1 tokens/s** (57.2 plain) | 1,816 tokens/s (1,899 at 2K) | v1.2.24 | maintainer |
| **3x Tesla P100 16 GB** (Pascal), 2x Xeon Gold 6240, 256 GB RAM, Ubuntu 24 | Maya-S, 32K context, KV auto, drafting auto | 80.4 tokens/s | 297 tokens/s (352 at 2K) | v1.2.35 | @uris-code1 (#2107) |
| **1x RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16), Ryzen 9 5950X, 64 GB RAM, Ubuntu 26.04.1 | Maya-M, 256K context, KV auto, drafting auto, saved expert profile | 75.0 tokens/s (71 plain) | 1,528 tokens/s (1,459 at 2K) | v1.2.35 | @nicohofdtz (#2123) |
| **2x Tesla V100-SXM2 32 GB** (PCIe 3.0 x16, layer split, `MAYA_NC_PIPE_P2P=0`), Core i9-7940X, 125 GB RAM, Ubuntu 24.04 | Maya-L, MTP, 256K context, 8-bit KV | 74.5 tokens/s | 1,010 tokens/s (1,513 at 2K) | v1.2.27 | @dailygeek (#1852) |
| **2x Quadro GV100 32 GB** (PCIe 3.0 x16, layer split), 2x Xeon Gold 6130, 376 GB RAM, Linux | Maya-L, MTP, 256K context | 71.1 tokens/s | 1,220 tokens/s (1,529 at 2K) | v1.2.24 | @josejavierlizano-wq (#1844) |
| **3x Quadro RTX 6000 24 GB** (layer split), Core i7-9700K, 128 GB DDR4, Ubuntu 26 | Maya-M, 1M context, KV auto, modified chat template | 70.5 tokens/s | 1,841 tokens/s (1,692 at 2K) | v1.2.30 | @harment (#1890) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, layer split), Ryzen 5 3600, 64 GB RAM, NixOS (Ubuntu 24.04 container) | Maya-L, MTP, 256K context | 70.5 tokens/s | 2,267 tokens/s (2,723 at 2K) | v1.2.32 | @gegnep (#1838) |
| **1x RX 9070 16 GB** (gfx1201, PCIe 5.0 x16, ROCm 10.2), Ryzen 7 9800X3D, 58 GB DDR5-6000, CachyOS Linux | Maya-M, MTP, 180K context, 8-bit KV | 67.7 tokens/s | 642 tokens/s (865 at 2K) | v1.2.32 | @KB-hmm (#1918) |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-S, MTP | 66.8 tokens/s (52.0 plain) | 1,037 tokens/s (1,180 at 2K) | v1.2.28 | maintainer |
| **2x RTX 3090 24 GB** (PCIe 4.0 x8 each, layer split), Ryzen 7 5800X3D, 128 GB DDR4-3200, Ubuntu 26.04.1 | Maya-L, MTP, 256K context, f16 KV | 64.6 tokens/s | 1,456 tokens/s (1,781 at 2K) | v1.2.29 | @drrck82 (#1861) |
| **1x RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16, ROCm 10.2), Xeon E5-2686 v4, 128 GB DDR3-1866, CachyOS Linux | Maya-L, MTP, 256K context | 61.6 tokens/s | 496 tokens/s (649 at 2K) | v1.2.32 | @phuai007 (#1937) |
| **1x RTX 3090 24 GB** (PCIe 3.0 x16), EPYC 7302P (12 vCPUs in a VM), 64 GB RAM, Proxmox VM | Maya-L, MTP + lookup, 128K context, F16 KV | 61.4 tokens/s | 1,746 tokens/s (992 at 2K) | v1.2.35 | @Tradov (#2111) |
| **1x RX 7900 XTX 24 GB** (gfx1100, ROCm 7.2), Ryzen 7 5800X3D, 64 GB DDR4-3000, Windows 11 | Maya-S / Maya-M (MTP) / Maya-L (plain), 64K context | 59.0 / 41.4 / 25.1 tokens/s | 829 / 896 / 984 tokens/s (797 / 878 / 896 at 2K) | v1.2.29 + #1864, #1865 | @ppkrol (#1866) |
| **3x Quadro RTX 6000 24 GB** (layer split), Core i7-9700K, 128 GB DDR4, Ubuntu 26 | Maya-L, 1M context, 8-bit KV, modified chat template | 58.7 tokens/s | 1,699 tokens/s (1,712 at 2K) | v1.2.30 | @harment (#1890) |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-M, MTP | 57.4 tokens/s (46.3 plain) | 784 tokens/s (825 at 2K) | v1.2.28 | maintainer |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB unified), Linux | Maya-M, MTP | 46.2 tokens/s (30.7 plain) | 1,288 tokens/s (1,383 at 2K) | v1.2.28 | maintainer |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB unified), Linux | Maya-S, MTP | 45.7 tokens/s (30.6 plain) | 1,259 tokens/s (1,344 at 2K) | v1.2.28 | maintainer |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-L | 41.4 tokens/s (plain) | 898 tokens/s (978 at 2K) | v1.2.24 | maintainer |
| **RTX 3090 24 GB + RTX 4070 12 GB** (PCIe 4.0 x8 each), Ryzen 9 5900X, 128 GB RAM, Windows 11 | Maya-L, MTP, 64K context | 32.5 tokens/s | 643 tokens/s (625 at 2K) | v1.2.29 | @gafferino-maker (#1882) |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, Windows 11 | Maya-L, MTP | 31.6 tokens/s (28.6 plain) | 309 tokens/s (310 at 2K) | v1.2.24 | maintainer |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, WSL2 (56 GB memory, ext4) | Maya-L, MTP | 31.3 tokens/s (28.1 plain) | 392 tokens/s (2K) | v1.2.27 | maintainer |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB unified), Linux | Maya-L, MTP | 30.9 tokens/s (22.4 plain) | 1,400 tokens/s (1,449 at 2K) | v1.2.24 | maintainer |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, WSL2 (56 GB memory) | Maya-M, MTP | 27.3 tokens/s (22.9 plain) | 311 tokens/s (365 at 2K) | v1.2.28 | maintainer |

Built-in MTP drafting is on by default; plain numbers are with drafting off. On single-GPU setups (RX 7900 XTX, 1x V100, Intel Arc), experts beyond VRAM run from RAM.

</details>

A token is about ¾ of a word. The speed holds as a conversation grows, and the first answers after a start are the
slowest while the caches fill with what you use.

## Using it

- **In the browser:** chat (kept in your browser, with search, pins and folders, per-chat instructions and thinking
  level, edit and regenerate, HTML previews), a live **Monitor** of the model and your hardware (down to what fills
  each GPU's memory), a context size and port you can change in Settings, and **Models**: every model set up on this
  machine, switching to another (Maya starts again with it) and each one's engine settings (context, GPUs, drafting,
  images, memory), saved into its `maya-<model>.json`.
- **Models page:** the catalog lists every Maya model with its size. Download one with a progress bar, load it, unload
  the running one or delete one - no command line needed.
- **Saved:** the sidebar's Saved line adds up what the model's own API (DeepSeek, Z.ai, Mistral AI, Alibaba Cloud,
  Thinking Machines, or Tencent; MiniMax in `v1.2.48`) would have charged for the same tokens - the prompt Maya reuses
  from its cache at the API's cached price, DeepSeek's peak hours at its peak price - kept per model in
  `token-savings.json`; its prices can be changed in **Settings › Savings**.
- **Your apps and coding agents:** an OpenAI-compatible API at `http://127.0.0.1:8080/v1`, and Anthropic's at
  `http://127.0.0.1:8080/v1/messages` (Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`). Tool calls are
  streamed as the model writes them, and a long prompt's reading progress too when a request asks for it
  (`"return_progress": true`). A web page served from another address can call it too once you allow its address
  (`"cors_origins"`, [docs/SETUP.md](docs/SETUP.md#web-pages-on-another-address)).
- **Responses API:** `/v1/responses` supports text/image conversations, streaming, function tool calls,
  schema-validated output, background tasks with cancellation/replay, and optional shared in-memory history
  (`store:true`, `previous_response_id`). Responses are not stored by default. Options and limits:
  [docs/RESPONSES.md](docs/RESPONSES.md).
- **Model API:** `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/pull` and `/api/delete` list,
  load, download and delete models from any app or script. A request for a model that is not loaded swaps to it, and
  `keep_alive` unloads it when idle. `/models/load`, `/models/unload` and `/models/sse` are on by default too
  (`"model_management": false` turns them off).
- **Thinking:** Off, Low, High (the default) or Max, in Settings or per request, and a **thinking budget** field that
  sets how many tokens the model may think before it answers.
- **Loop guard:** on by default - an agent that repeats the same tool call with the same result is steered off it.
- **Pictures:** attach one in the chat, or send image parts through either API. Every model reads them except
  GLM-5.3, which is text only - and Hy4-Flash on 8 GB cards (setup details per model: [docs/MODELS.md](docs/MODELS.md)). Videos too,
  for the models that read them.
- **Files:** attach any file in the chat. Text and code go in as they are; **PDFs** as their text, or a scanned one's
  first pages as pictures; Word, Excel, PowerPoint, OpenDocument, EPUB and RTF files as their text. Anything Maya can't
  read says why. The same works through the APIs: OpenAI `file` / `input_file` parts and Anthropic `document` blocks
  (sent inline). poppler, when installed (`sudo apt install poppler-utils`), reads PDFs a little better; it is optional.
- **MCP tools:** list MCP servers in your local config (`"mcp_servers"` or Claude Desktop's `mcpServers` block) or pass
  `--mcp-config <path>` to `maya serve` / `maya launch` and the web chat's model can call their tools. A toggle in
  **Settings** turns them on and off. What it does: [maya_app/serve/mcp.py](maya_app/serve/mcp.py).
- **Docker:** there is no official image. [docs/DOCKER.md](docs/DOCKER.md) is a recipe to build one from a release.
- **From another device:** `./maya.sh serve --host 0.0.0.0 --port 8080 --api-key <secret>` (legacy `v1.2.48`
  `--engine legacy`: `./maya.sh --setup --host 0.0.0.0 --api-key <secret>`). Always set a key.
- **Tuning:** engine settings and environment controls are documented in [docs/SETTINGS.md](docs/SETTINGS.md) (legacy
  `v1.2.48` `--engine legacy` hardware calibration: `./maya.sh --calibrate`).
- <a name="deepseek-engram-prompt-read-ahead"></a><a name="deepseek-conversations-kept"></a><a name="deepseek-loading-the-experts"></a>**Each model's own options** - GLM-5.3-Flash's several requests at once (`--parallel`), long contexts and DFlash2
  drafter; DeepSeek's kept conversations, expert loading and Engram read-ahead (and legacy `v1.2.48` MiniMax thinking
  levels): [docs/MODELS.md](docs/MODELS.md).

## CLI Flags & Settings Reference

Primary `v2.0.0` `./maya.sh` commands (Windows: `START-MAYA.bat`; `./setup.sh` is a shortcut for `./maya.sh setup`):

| Command / Flag (`v2.0.0`) | What it does |
| --- | --- |
| `./setup.sh --from "$BUNDLE" --model <family> --quant <quant> --model-dir <dir>` | Clean-start offline setup from a signed `v2.0.0` release bundle `.zip` and link a local model folder (`glm53`, `ds4`, `hy4`, `ik2`, `qwen4moe`, `nemochonk`). |
| `./setup.sh --index <url> --model <family> --quant <quant> --model-dir <dir>` | Clean-start online setup from a verified signed release index URL (or run `./setup.sh` with no arguments for the wizard; once installed, omit `--index` to link another local folder). |
| `./maya.sh launch` | Start the configured `v2.0.0` engine and open the Web UI at `http://127.0.0.1:8080`. |
| `./maya.sh serve --model <family> --model-path <path> --host 0.0.0.0 --port <N> --api-key <secret>` | Run the HTTP/1.1 API + Web UI directly (with optional `--mcp-config <path>`). |
| `./maya.sh update --index <url\|file>` / `--rollback` | Apply a signed `v2.0.0` CLI update or roll back atomically to the previous release. |
| `./maya.sh --probe` / `--plan` | Inspect detected hardware, binary, and 6-model registry (`--probe`) or preview launch command (`--plan`). |

Legacy `v1.2.48`-only flags (require a separate `v1.2.48` checkout):

| Legacy Flag (`v1.2.48` / `--engine legacy`) | What it does |
| --- | --- |
| `--setup --model <legacy-id>` | Legacy `v1.2.48` combined setup selector (e.g. `glm-maya-s24`, `deepseek-1214-maya-xs`, `nemochonk-maya-l`). |
| `--context <N>` / `--gpu <id>` / `--gpus <0,1,...>` | Context length and GPU pinning / multi-GPU split (up to 16 GPUs). |
| `--parallel <1-8>` | Answer up to N concurrent requests together (GLM-5.3-Flash, DeepSeek, Inkling 2 Mini, Qwen4, Mistral 5 Nano). |
| `--kv <auto\|f16\|q8>` / `--vram-reserve-mib <N>` | KV cache precision and per-GPU VRAM reserve (e.g. `2048` on Windows). |
| `--drafting <measure\|on\|off\|mtp\|dfly2>` / `--env KEY=VALUE` | Speculative drafting override and saved engine environment variables. |
| `--calibrate` / `--bench` / `--report` / `--import-model FOLDER` | Legacy `v1.2.48` calibration, benchmark, diagnostic report, and folder import. |

- **Complete CLI flag & cross-engine support reference:** [docs/FLAGS.md](docs/FLAGS.md) (every launcher, server, and per-engine flag plus key environment variables).
- **Exhaustive environment variables & config tuning:** [docs/SETTINGS.md](docs/SETTINGS.md).

## What you need

| | |
| --- | --- |
| **GPU** | NVIDIA, compute capability 7.0 or newer (V100, RTX 20 and newer): one, or up to 16 that share the model. More VRAM is faster. Pascal (Tesla P40 / P100, GTX 10) is experimental, not validated yet. **AMD:** RX 7900 XT / XTX, Radeon AI PRO R9700 / RX 9070, Strix Halo and Gorgon Halo (Radeon 8060S / 8065S); RX 9060 XT, RX 6700 XT, RX 6800 / 6900 and Radeon PRO V620 / W6800 not validated yet; GLM-5.3-Flash, DeepSeek-V4.1-Flash-1017 and Qwen4-35B-A3B read pictures there too - [docs/AMD_MAYA.md](docs/AMD_MAYA.md) |
| **RAM** | 32 GB runs it. More RAM keeps more experts close and is faster |
| **Disk** | **A fast NVMe SSD** with room for the model (~75 GB for GLM-5.3-Flash · Maya-XS, ~100 GB for GLM-5.3-Flash · Maya-S, ~160 GB for GLM-5.3-Flash · Maya-L, ~283 GB for DeepSeek V4.1 1214 · Maya-XS, ~350 GB for DeepSeek V4.1 1017 · Maya-S, ~470 GB for unsloth's Q8 GGUF of 1214, ~110 GB for Hy4-Flash · Maya-XS, ~28-60 GB for Mistral 5 Nano, ~18-36 GB for Inkling 2 Mini / Qwen4-35B-A3B) and optional vision / drafter files. Not a hard disk |
| **System** | Linux (x86-64; a CPU with AVX2 is best) or Windows 10/11 ([docs/WINDOWS.md](docs/WINDOWS.md)), 64-bit Python 3.10+, and your GPU driver (NVIDIA CUDA 12.x/13.x driver, AMD ROCm 7, or Intel Arc runtime). Building from source or running legacy `v1.2.48` (`--engine legacy`) additionally needs g++ and CUDA 12.x (CUDA 13 for RTX 20+, not V100/Pascal) or ROCm 7 / oneAPI. WSL2 is supported for Intel Arc source builds only. |

The setup checks your environment and installs nothing system-wide.

## Install

In `v2.0.0`, setup and launch are separate steps. The installer verifies the signed release index and checks each archive against its recorded hash.

**Prebuilt GPU packs for x86-64**

- **Linux** includes NVIDIA `cuda12` and `cuda13` and AMD `hip-rocm7`. Build Intel Arc SYCL from source on Linux or WSL2.
- **Windows** includes NVIDIA `cuda12` and `cuda13` and Intel Arc `sycl`. AMD HIP requires an experimental source build. We had no Windows PC with an AMD GPU to test it.

You can still run `./maya.sh setup` on Linux or `START-MAYA.bat setup` on Windows from a source checkout. These commands can install the prebuilt packs without a local compiler.

1. **Standalone per-user installer:** download `maya-engine-2.0.0-linux-x86_64.sh` (Linux) or
   `MayaEngine-Setup-2.0.0-win-x64.exe` (Windows) from [GitHub Releases](https://github.com/mw00/MayaEngine/releases)
   and run it. The standalone installer stages its own per-user bundle and launches the setup wizard directly.
2. **From a source checkout:** download your chosen model weights from Hugging Face to a local directory (`$MODEL_DIR`),
   then run one of the clean-start commands:
   - Offline bundle with a signed index: `./setup.sh --from "$BUNDLE" --model <family> --quant <quant> --model-dir "$MODEL_DIR"`.
   - Online signed setup: `./setup.sh` (interactive wizard) or `./setup.sh --index <signed-release-index-url> --model <family> --quant <quant> --model-dir "$MODEL_DIR"`.
   When setup finishes and exits, start the server and dashboard with `./maya.sh launch`, then open
   `http://127.0.0.1:8080`. Ctrl+C stops it, and `./maya.sh launch` starts it again. (Once a signed runtime is
   installed, `./setup.sh --model <family> --quant <quant> --model-dir "$MODEL_DIR"` links additional local model folders.)

- **Windows:** use `START-MAYA.bat setup ...` then `START-MAYA.bat launch` (or the standalone `MayaEngine-Setup-2.0.0-win-x64.exe` installer) - see [docs/WINDOWS.md](docs/WINDOWS.md).
- **AMD:** [docs/AMD_MAYA.md](docs/AMD_MAYA.md).
- **Mac with Apple Silicon (legacy `v1.2.48`-only, retired in `v2.0.0`):** macOS Metal is not included in `v2.0.0`.
  To use the legacy experimental GLM-5.3-Flash Metal build, check out `v1.2.48` (`git checkout v1.2.48`) and run
  `./maya.sh --backend metal` - see [docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md) and [docs/METAL.md](docs/METAL.md).
- **Intel Arc (preview):** Inkling 2 Mini, Qwen4-35B-A3B and Mistral 5 Nano, and as experimental GLM-5.3-Flash · Maya-XS, Hy4-Flash · Maya-XS and DeepSeek V4.1 1214 · Maya-XS / Maya-S, on a discrete Arc card (A-series or B-series, 8 GB of VRAM or more; Qwen4-35B-A3B and Mistral 5 Nano also split across several Arc cards) on Windows or on Linux through WSL2. The prebuilt `sycl` pack is available on Windows only (`--backend sycl` or automatic detection). On Linux and WSL2, build from source. Building from source or running legacy `v1.2.48` (`--engine legacy --backend intel`) requires Intel's oneAPI DPC++/C++ compiler and optional oneMKL. Integrated Intel graphics are not supported. Tested on Arc B580 - see [docs/INTEL_ARC.md](docs/INTEL_ARC.md).
- **Updating (`v2.0.0` signed CLI updater):** updates in `v2.0.0` are performed from the CLI (the browser **Settings › Server Updates** control is disabled / CLI-only in `v2.0.0`):
  - Online signed update: `./maya.sh update --index <signed-index-url-or-path>` (Windows: `START-MAYA.bat update --index <signed-index-url-or-path>`).
  - Restore the previous v2 release if still installed: `./maya.sh update --rollback` (Windows: `START-MAYA.bat update --rollback`).
  - Offline bundle with a signed index: `./setup.sh --from <bundle.zip>` (Windows: `START-MAYA.bat setup --from <bundle.zip>`).
  - Setup can reuse complete, supported local models. (On legacy `v1.2.48` / `--engine legacy` checkouts only: **Settings › About and updates**, or `git pull` then `./setup.sh`.)
- **Existing local model files:** pass `--model-dir /path/to/folder` to `./setup.sh` or `./maya.sh install` in `v2.0.0` to link verified weights without copying or re-downloading. (Legacy `v1.2.48` `--engine legacy` only: `./maya.sh --import-model FOLDER`, or `--copy` across drives.)
- **Every option** (GPUs, context, local model folders, remote access, ...): [docs/SETUP.md](docs/SETUP.md).

> **The start takes a few minutes:** the engine pins most of the free RAM (all but about 6 GB) for its expert tier,
> so other programs get little RAM while Maya runs.

## Something went wrong?

On `v2.0.0`, run **`./maya.sh --probe`** or **`./maya.sh --bench-export maya-report.json`** (Windows: `START-MAYA.bat --probe` / `--bench-export maya-report.json`) to capture a sanitized hardware and configuration snapshot. On legacy `v1.2.48` (`--engine legacy`), run `./maya.sh --report` (`START-MAYA.bat --report`) right after a slow answer or error to write `maya-report.txt`. Attach the output to a [GitHub issue](https://github.com/mw00/MayaEngine/issues); nothing is sent anywhere by itself. The engine's own log is `maya-<model>.log` in the Maya folder.

- **The build stops** (when compiling from source or running legacy `v1.2.48`; "nvcc ... cannot build for these GPUs", "unsupported GNU version", or `cuda_profiler_api.h` /
  `nvtx3/nvToolsExt.h` missing): [docs/SETUP.md](docs/SETUP.md#if-the-build-fails) has the fix for each.
- **Slow, with the SSD busy all the time:** not enough free RAM for the experts. Close programs or add RAM.
- **Windows: answers suddenly several times slower:** the card is too full and Windows moves GPU memory to RAM. Leave
  more VRAM free in **Models** settings (legacy `v1.2.48` `--engine legacy`: `START-MAYA.bat --setup --vram-reserve-mib 2048`;
  [the expert pool's size](docs/SETTINGS.md#the-expert-pools-size)).
- **Windows on a Strix Halo / Gorgon Halo: other programs run out of memory, or the setup warns about the page
  file:** set the page file to the size the setup prints ([docs/AMD_MAYA.md](docs/AMD_MAYA.md)).
- **Port 8080 is in use:** Maya is already running, or pass `--port 8081` (`./maya.sh serve --port 8081` / `./maya.sh launch --port 8081`). Settings > Port moves Maya to another port for good.

## Your Support ❤️

Maya is free and open source, and it always will be. It exists so that anyone can run the biggest open models at home,
on hardware they already own. Sponsors make that possible:

- **More hardware runs well.** Every release is tested on our own NVIDIA and AMD machines before it ships. Macs are so
  far tested only on GitHub's virtual Macs. The current goal is 50 monthly sponsors, enough for a real Mac and newer
  GPUs.
- **New models sooner.** Every new model and quant takes many hours of GPU time to build and check.
- **Faster fixes** when something breaks on your setup.

If you enjoy running big models on your own machine, a small monthly sponsorship is the best way to keep Maya growing.
Thank you!

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a></p>
<p align="center">
<img src="https://cdn.simpleicons.org/dash/008DE4" alt="Dash" title="Dash" height="20" align="top"> <code>Xqp3JtJhCoRvGt8TXpyvS9qvukFGp5EPqd</code><br>
<img src="https://cdn.simpleicons.org/bitcoin/F7931A" alt="Bitcoin" title="Bitcoin" height="20" align="top"> <code>3BCPYKcCSm4VdjUiRPbxGatqCP9h3bo61f</code><br>
<img src="https://cdn.simpleicons.org/ethereum/627EEA" alt="Ethereum" title="Ethereum" height="20" align="top"> <code>0xE083E8e8eAb2E899F84c4488A0B6a8e522841Cc2</code>
</p>

Need custom quantisation or dedicated deployment work? Optional paid services (including **On-Demand Quantisation** and **Custom MayaEngine Builds**) are available at [mayaengine.dev/services](https://mayaengine.dev/services).

Speed reports, bug reports and pull requests are welcome: [CONTRIBUTING.md](CONTRIBUTING.md) says what helps most.

## Credits and license

- **People:** Project Maya is created and led by Peasant Smith ([@mw00](https://github.com/mw00),
  [X](https://x.com/PeasantSmith)), who owns the project, its name and the Maya models.
  [@needmorevram](https://github.com/needmorevram) ([X](https://x.com/needmorevram)) is a co-maintainer and
  contributed major features: DFlash2 drafting, EXL3 support, KV streaming,
  conversation checkpoints, the layer-split search, the expert profile and the CPU expert kernels, and for
  DeepSeek the 3.5-bit EXL3 option, tensor parallel over 4 / 8 GPUs and the threaded expert-cache swaps (#276). Thanks also to everyone who sent code and speed reports
  ([contributors](https://github.com/mw00/MayaEngine/graphs/contributors)).
- **Built on [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT License, Copyright (c) 2023-2026 The ggml
  authors): the quantization formats, the CPU dot products and the prompt path's MMQ kernels, built from a pinned
  commit (`third_party/ggml/LICENSE`).
- **EXL3 support** follows [exllamav3](https://github.com/turboderp-org/exllamav3)'s format, codebooks, CPU expert
  kernel and tensor-core decoding of a tile (MIT License, Copyright (c) 2025 Turboderp; `third_party/exllamav3/LICENSE`). **The DFlash2 drafter's
  forward** follows [beellama.cpp](https://github.com/Anbeeld/beellama.cpp)'s (MIT License, Copyright (c) 2023-2026
  The ggml authors, Anbeeld; `third_party/beellama.cpp/LICENSE`).
- The models: [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) by zai-org (MIT); Maya's quants and the
  image encoder file are made from zai-org's released weights and keep its license.
  [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) by zai-org (its own license); its GGUF is
  [unsloth's](https://huggingface.co/unsloth/GLM-5.3-GGUF).
  [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines (Apache 2.0); Maya's
  quant is made from Thinking Machines' released weights and keeps its license; the vision file and drafter GGUF are
  [unsloth's](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).
  [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) by Thinking Machines (Apache 2.0); its GGUF, drafter and vision files are
  [peasantsmith's](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF), made from Thinking Machines' released weights, and keep its license.
  [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Qwen (Apache 2.0); its GGUF quants are
  [unsloth's](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and
  [ISTA-DASLab's](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF); its FITQ quant is
  [peasantsmith's](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ); the drafter, n-gram table and vision files are
  [peasantsmith's](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-Maya-GGUF) and keep its license.
  [Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) by inclusionAI (MIT); Maya's quants and the vision
  file are made from inclusionAI's released weights and keep its license.
  [Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  by Mistral AI (Mistral 5 Ecosystem Open-Weight License); Maya's quants and the vision file are made from Mistral AI's
  released weights and keep its license.
  [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) by DeepSeek (MIT); Maya's
  quant, its n-gram tables, the drafter and the vision tower are made from DeepSeek's released weights and keep its
  license; the other 1214 options are [unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)
  and LibertAIDAI's EXL3 quants ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw) and
  [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw)).
  [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) by DeepSeek (MIT); Maya's
  quant, its Engram tables and the drafter are made from DeepSeek's released weights and keep its license; the vision
  tower comes from DeepSeek's checkpoint, the GGUF option from
  [unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF), the EXL3 options are
  turboderp's ([2.25 bpw](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/tree/2.25bpw)) and
  LibertAIDAI's earlier 1017 quants ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) and
  [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw)). The optional DFlash2 drafter
  ([GLM-5.3-Flash-DFlash2-GGUF](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF) by Anbeeld) is CC BY-NC-ND
  4.0, non-commercial use only, and is downloaded only when you choose it.
- The dashboard's font: Outfit (SIL Open Font License 1.1, `maya_app/web/fonts/OFL.txt`); its icons:
  [Lucide](https://lucide.dev) (ISC License, `maya_app/web/LICENSE.lucide.txt`); its UI library:
  [Preact](https://preactjs.com) (MIT License) with [htm](https://github.com/developit/htm) (Apache License 2.0),
  bundled in `maya_app/web/preact.js` with their notices.
- **Licensing split:** **MayaEngine (`maya-core/`, `models/`)** is licensed under the **[Apache License, Version 2.0](maya-core/LICENSE)** (`Apache-2.0`) with [NOTICE](NOTICE) and [TRADEMARKS.md](TRADEMARKS.md). The application (`maya_app/`), the 16 public C ABI SDK headers under `maya-core/include/maya/` (excluding `maya_gpu.h`), web UI (`maya_app/web/`), packaging scripts (`packaging/`), and top-level tooling are under the **[MIT License](LICENSE)**. Full path breakdown and third-party notices: [LICENSES.md](LICENSES.md).
