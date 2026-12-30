# Which model fits your PC?

Add up your **GPU memory (VRAM) and system RAM**. That total is what counts: Maya keeps the most-used parts of the
model on the GPU, the rest in RAM, and reads anything that doesn't fit from your NVMe SSD while it answers.

- **Recommended** = the whole model stays in memory with room to spare: the speeds people report in the README.
- **Below that it still runs**, just slower, because part of the model is read from the SSD (see [the floor](#the-floor)).
- More of the total on the GPU is faster than the same total in RAM.
- On a **Strix Halo, Gorgon Halo or a Mac**, the memory is shared: count it once, and keep about 16 GB for the system.

## The table

Sizes in GB. "Whole model" is the memory the setup counts to keep every part of the model in VRAM + RAM; "Recommended"
adds room for the system and the default context. "AMD" in the table means the AMD GPUs Maya's HIP build supports:
RX 7900 XT / XTX (`gfx1100`), RX 9070 / AI PRO R9700 (`gfx1201`), Strix Halo / Gorgon Halo (`gfx1151`), plus
experimental RX 9060 XT (`gfx1200`), RX 6700 XT (`gfx1031`), RX 6800 / 6900 (`gfx1030`) (not validated yet) and Instinct / Vega 20 - see [What you need](../README.md#what-you-need) and
[docs/AMD_MAYA.md](AMD_MAYA.md).

| Model | Quant | Download | Whole model | **Recommended (VRAM + RAM)** | Runs on |
|---|---|---|---|---|---|
| **GLM-5.3-Flash** | Maya-XS | 73 | ~80 | **88** (a 24 GB GPU + 64 GB RAM, at 128K context) | NVIDIA, AMD, Mac*, Intel Arc (experimental) |
| | Maya-S24 (for GPUs of 24 GB or less) | 95 | ~102 | **128** | NVIDIA, AMD, Mac* |
| | Maya-S (default) | 97 | ~104 | **128** | NVIDIA, AMD, Mac* |
| | Maya-M | 116 | ~124 | **160** | NVIDIA, AMD, Mac*, Intel Arc (experimental) |
| | Maya-M-Derisked (experimental) | 116 | ~124 | **160** | NVIDIA, AMD, Mac* |
| | Maya-L | 156 | ~164 | **192** | NVIDIA, AMD, Mac*, Intel Arc (experimental) |
| | EXL3 3.05 bpw (turboderp) | 125 | ~133 | **160** | NVIDIA, AMD |
| | EXL3 4.05 bpw (turboderp) | 165 | ~173 | **192** | NVIDIA, AMD |
| **GLM-5.3 (744B)**, text only | Maya-XS | 170 | ~176 | **192** | NVIDIA (V100 and newer), AMD |
| | UD-IQ2_M (unsloth) | 239 | ~245 | **256** | NVIDIA (V100 and newer), AMD |
| **DeepSeek-V4.1-Flash-1017** | Maya-XS | 277 ¹ | 121 | **128** | NVIDIA, AMD |
| | Maya-S (default) | 340 ¹ | 186 | **224** | NVIDIA, AMD |
| | EXL3 2.25 bpw (turboderp) | 362 ¹ | 160 | **192** | NVIDIA, AMD (x86-64) |
| | EXL3 2.9 bpw (LibertAIDAI) | 414 ¹ | 230 | **256** | NVIDIA, AMD (x86-64) |
| | EXL3 3.5 bpw (LibertAIDAI) | 461 ¹ | 280 | **320** | NVIDIA, AMD (x86-64) |
| **DeepSeek-V4.1-Flash-1214** | Maya-XS | 283 ¹ | 121 | **128** | NVIDIA, AMD, Intel Arc (experimental) |
|  | Maya-S | 316 ¹ | 154 | **192** | NVIDIA, AMD, Intel Arc (experimental) |
|  | Maya-M | 338 ¹ | 177 | **224** | NVIDIA, AMD |
|  | UD-Q4_K_XL (unsloth) | 459 ¹ | 298 | **320** | NVIDIA, AMD |
|  | UD-Q8_K_XL (unsloth) | 467 ¹ | 306 | **384** | NVIDIA, AMD |
| **MiniMax-M3.1-Flash** | Maya-XS | 93 | 100 | **128** | NVIDIA, AMD |
| | Maya-S | 122 | 130 | **160** | NVIDIA, AMD |
| | EXL3 3.5 bpw (Mia-AiLab) | 197 | 250 | **256** | NVIDIA, AMD |
| **Hy4-Flash** | Maya-XS | 108 ³ | 45, plus 4-8 for the context | **56-64** | NVIDIA (V100 and newer), AMD on Linux ⁴ |
| | Maya-S | 116 ³ | 53, plus 4-8 for the context | **68-80** | NVIDIA (V100 and newer; cards from 12 GB), AMD on Linux ⁴ |
| | Maya-M | 132 ³ | 68, plus 4-8 for the context | **80-96** | NVIDIA (V100 and newer; cards from 12 GB), AMD on Linux ⁴ |
| | Maya-L | 153 ³ | 90, plus 4-8 for the context | **104-128** | NVIDIA (V100 and newer; cards from 12 GB), AMD on Linux ⁴ |
| | Q4_K_M (Tencent's own, AngelSlim) | 168 ³ | ~108 | **192** | NVIDIA; run on RTX 30 / A100 and newer, Linux |
| **Qwen-3.8-Flash-Next** | UD-IQ2_XS (unsloth) | 80 ² | 47 | **64** | NVIDIA, AMD |
| | CYBER-FROST Q5_K_M | 113 ² | 84 | **96** | NVIDIA, AMD |
| **Ling-3.2-air** | Maya-S | 36.9 | ~38 | **48** (an 8 GB GPU + 40 GB RAM, at its full 262K context) | NVIDIA (V100 and newer; cards from 8 GB), AMD on Linux ⁵ |
| | Maya-M | 46.0 | ~47 | **56** (an 8 GB GPU + 48 GB RAM, at 262K) | NVIDIA (V100 and newer; cards from 8 GB), AMD on Linux ⁵ |
| | Maya-L | 59.2 | ~59 | **68** (an 8 GB GPU + 60 GB RAM, at 262K) | NVIDIA (V100 and newer; cards from 8 GB), AMD on Linux ⁵ |
| **Inkling 2 Mini** | Maya-L | 17.6 | ~24 (at 262K, FP8 cache) | **32** (a 24 GB GPU holds it whole; or an 8 GB GPU + 24 GB RAM) | NVIDIA (V100 / RTX 20 and newer; cards from 8 GB), Linux and Windows; AMD on Linux (cards from 12 GB; RX 9060 XT / RX 6700 XT from 8 GB, not validated yet) |
| **Inkling 2 Small** | IQ2_XXS-mix | 150 (+ 3.4 drafter) | ~143 (at 32K, FP8 cache) | **160** (a 12 GB GPU + ~140 GB RAM at 32K; two 32 GB GPUs + ~116 GB RAM; a 192 GB Ryzen AI Max holds it whole) | NVIDIA (V100 / RTX 20 and newer; cards from 12 GB, one or more), Linux, one GPU on Windows; AMD on Linux (cards from 12 GB, a 192 GB Ryzen AI Max) |
| | IQ1_S-mix | 129.7 (+ 3.4 drafter) | ~124 (at 32K, FP8 cache) | **140** (its experts 19 GiB fewer than the IQ2_XXS-mix's; the same cards; the setup picks it where the IQ2_XXS-mix does not fit) | as the IQ2_XXS-mix |
| **Mistral 5 Nano** (`NemoChonk-Nano-95B-A7B-Preview`), text & pictures | Maya-L (lossless) | 60.0 (+ 3.34 vision) | ~60 (55.8 GiB weights + MTP & context; vision on demand, 0 GiB resident) | **72-80** (two or three 32 GB GPUs in VRAM; a 24 GB GPU + 64 GB RAM; a 96-192 GB Strix/Gorgon Halo; or Halo + RX 7900 XTX; also runs on 12 GB Intel Arc + 64 GB RAM with SSD spill) | NVIDIA (CUDA `sm_70+`; tested on Tesla V100 1/2/3 cards, and by `@needmorevram` on RTX 3090 + RTX 5060 Ti), AMD (tested on Gorgon Halo, Halo + RX 7900 XTX, RX 7900 XTX), Intel Arc (tested on Arc B580 Windows 11 and Linux / WSL2) |
| | Maya-M (`IQ3_S`, KL `0.0197` vs Maya-L) | 45.9 (+ 3.34 vision) | ~46 (42.8 GiB weights + MTP & context; vision on demand, 0 GiB resident) | **56-64** (two 24-32 GB GPUs in VRAM; a 64-96 GB Strix/Gorgon Halo; a 24 GB GPU + 32-48 GB RAM; or a 12 GB GPU + 64 GB RAM with no SSD spill) | NVIDIA (CUDA `sm_70+`; tested on Tesla V100 1/2/3 cards and NVIDIA L4 `sm_89`), AMD (tested on Gorgon Halo, Halo + RX 7900 XTX, RX 7900 XTX), Intel Arc (SYCL; tested on Arc B580 Windows 11) |
| | Maya-S (`IQ2_M`, KL `0.0444` vs Maya-L) | 38.6 (+ 3.34 vision) | ~39 (36.0 GiB weights + MTP & context; vision on demand, 0 GiB resident) | **48-56** (a 48-64 GB APU; two 24 GB GPUs in VRAM; a 24 GB GPU + 32 GB RAM; or a 12-16 GB GPU + 48 GB RAM) | NVIDIA (CUDA `sm_70+`; tested on Tesla V100 1/2/3 cards), AMD (tested on Gorgon Halo, Halo + RX 7900 XTX, RX 7900 XTX), Intel Arc (SYCL) |
| | Maya-XS (`IQ2_XXS`, KL `0.1172` vs Maya-L) | 28.4 (+ 3.34 vision) | ~29 (26.5 GiB weights + MTP & context; vision on demand, 0 GiB resident) | **40** (recommended: an 8 GB GPU + 32 GB RAM; on 8 GB GPU + 24 GB RAM it is the smallest fallback tier and may read experts from NVMe unless tuned with explicit `--ram-gb`, Q8 KV, and context; unified-memory/APU in-memory range starts around 48 GB) | NVIDIA (CUDA `sm_70+` and Pascal `sm_6x`), AMD (HIP), Intel Arc (SYCL) |

\* Mac (Apple Silicon) support is experimental, GLM-5.3-Flash's GGUF quants only.
¹ DeepSeek's download includes its n-gram (Engram) tables, which always stay on the SSD and never count toward memory.
² Qwen's n-gram table also stays on the SSD.
⁴ Hy4-Flash on AMD: Linux - a Strix Halo / Gorgon Halo (below), or supported Radeon cards ([What you need](../README.md#what-you-need)); with an AMD GPU on Windows it is experimental (the setup offers it, not tested by us: [AMD_MAYA.md](AMD_MAYA.md#hy4-flash-under-windows-experimental)).
³ Hy4-Flash's download is the model file (44.8 GB for Maya-XS, 68.4 GB for Maya-M, 89.5 GB for Maya-L) and one n-gram table (63.4 GB) that every size shares; the table
stays on the SSD, is read page by page and never counts toward memory. About 110 GB of disk in all for Maya-XS. Tencent's own
Q4_K_M (AngelSlim) is a 105 GB model file with the same table; all of its experts fit in about 108 GB of VRAM.
⁵ Ling-3.2-air on AMD: Linux, RDNA 2 (`gfx1030`/`gfx1031`, not validated yet), 3, 3.5 or 4 (Radeon RX 6700 XT / 6800 / 6900 / 7000 / 9060 XT / 9070, Ryzen AI Max; RX 9060 XT not validated yet); on Windows it runs on NVIDIA only.

### Ling-3.2-air

- **RAM:** about 39 / 48 / 60 GB for Maya-S / M / L, whatever the GPU: the setup counts every expert in RAM as well,
  plus 8 GB for the system, unless all of them fit in VRAM. With less RAM, the experts that do not fit are read from the SSD.
- **VRAM:** 8 GB at least (the model's own parts and the cache); more VRAM keeps more experts on the GPU.
- **The cache:** 8,064 bytes a token in FP16 (about 2 GB at the full 262K context), 4,704 in 8-bit rows (opt-in).

### Inkling 2 Mini

- **VRAM:** about 22.3 GiB for the whole model at a 262K context with its FP8 cache (16 KiB a token), so a 24 GB card
  keeps every expert in VRAM. Smaller cards (NVIDIA from 8 GB, AMD from 12 GB) keep the most-used experts in VRAM
  and the others in RAM: about 13 GB of RAM with an 8 GB card at its default 32K context.
- **Total:** about 32 GB of VRAM + RAM at 262K; no part is read from the SSD.

### Inkling 2 Small

- **The model:** 133.8 GiB of experts and 5.4 GiB of other weights on the GPU (the embedding, 0.5 GiB, stays in RAM);
  its cache 16 KiB a token in FP8 (the default; 32 KiB in F16): 0.5 GiB at 32K, 4 GiB at 256K, 16 GiB at 1M.
- **VRAM:** 12 GB at least. The first GPU holds the other weights, the cache and the prompts' room (about 9 GiB at
  32K) and as many experts as fit; a second GPU takes more of them. Everything else stays in pinned RAM: about
  116 GB of RAM with two 32 GB GPUs, about 137 GB with one 12 GB GPU (32K context).
- **A Ryzen AI Max (Gorgon Halo, 192 GB):** every expert in its memory (about 143 GiB at 32K, 146 GiB at 256K); a
  128 GB one cannot hold it.
- **Total:** about 150-160 GB of VRAM + RAM; no part is read from the SSD (the setup says so before it downloads).
- **Its IQ1_S-mix (129.7 GB):** 114.9 GiB of experts, the rest as above - about 19 GiB less of RAM (or VRAM) for
  the same context; about 130-140 GB of VRAM + RAM. The setup picks it where the IQ2_XXS-mix does not fit.
- **The drafter:** its MTP block (3.4 GB) and an FP16 copy of the head (1.7 GB) on the first GPU, where they fit
  beside the model's plan; else drafting is off, said by the setup.

### Hy4-Flash · Maya-XS

- **RAM + VRAM:** about 56-64 GB (a rule of thumb: the model file plus 4-8 GB for the context). With less it still
  runs, slower.
- **VRAM:** everything but the routed experts has to fit on the card; the experts that do not fit are computed on the
  CPU from RAM. About 8.7 / 9.0 / 9.8 GiB of free VRAM at 4K / 8K / 32K context. More VRAM puts more experts on the
  GPU, which is faster.
- **Cards under about 10 GB:** the setup picks the "8 GB" layout by itself (a second model file with smaller
  attention weights, 43.6 GB; slightly lower quality): about 6.5 / 6.8 GiB of free VRAM at 4K / 8K context, and about
  7.0 / 7.1 GiB at 16K / 32K, where the engine keeps the context's cache in 8 bits by itself. A card with less than
  about 7 GB cannot run it.
- **The n-gram table:** on an SSD / NVMe, never a hard disk. It does not need to fit in memory.
- **Pictures:** the vision tower's file (0.8 GB) stays on the SSD (RAM as the page cache); a picture takes up to
  0.8 GB of VRAM while it is read, lent by the engine's prompt buffers (idle then): no VRAM is kept for pictures, so
  they are on, at full size, on every card that runs the model - 8 GB cards included.
- **Drafting:** the draft block's file (7.5 GB on the SSD, one for every size) takes about 4 GB of VRAM on the main
  GPU, rounded to 8 bits when the engine starts. The setup turns drafting on where that fits beside the parts above
  (Maya-XS at a 32K context: about 13.8 GB in all), and leaves it off on smaller cards.

## Examples

| Your PC | Total | Fits fully | Also runs (slower) |
|---|---|---|---|
| 16 GB GPU + 48 GB RAM | 64 | Qwen UD-IQ2_XS, Hy4-Flash Maya-XS | GLM Maya-XS / Maya-S24 |
| 24 GB GPU + 64 GB RAM | 88 | GLM Maya-XS, Qwen UD-IQ2_XS | GLM Maya-S24 / Maya-S, Qwen CYBER-FROST |
| 32 GB GPU + 96 GB RAM, or a 128 GB Strix/Gorgon Halo | 128 | GLM Maya-S / S24, DeepSeek Maya-XS, MiniMax Maya-XS, DeepSeek Mix-128G, Qwen CYBER-FROST | GLM Maya-M |
| 48 GB of GPUs + 128 GB RAM | 176 | the above + GLM Maya-M and EXL3 3.05, MiniMax Maya-S, DeepSeek UD-IQ1_M | GLM Maya-L, DeepSeek Maya-S |
| 64 GB of GPUs + 128 GB RAM, or a 192 GB Gorgon Halo | 192 | the above + GLM Maya-L and EXL3 4.05, GLM-5.3 (744B) Maya-XS, DeepSeek EXL3 2.25 | DeepSeek Maya-S |
| 64+ GB of GPUs + 192 GB RAM | 256+ | the above + DeepSeek Maya-S, EXL3 2.9, Mix-256G, MiniMax EXL3, GLM-5.3 (744B) UD-IQ2_M | DeepSeek UD-IQ3_S, EXL3 3.5 |
| a large-RAM server (384 GB or more) | 384+ | every model, DeepSeek UD-Q8_K_XL included | - |

## Context length

- **GLM-5.3-Flash** keeps its context in RAM and it is small (about 0.2 GB at the default 32K): longer contexts barely
  change the numbers above.
- **DeepSeek, MiniMax and Qwen** default to 64K. Longer contexts need more memory; the setup only offers the ones your PC
  can hold.
- **Hy4-Flash** needs more VRAM the longer the context: the setup picks the context that fits the card (4K to 1M).
- **Hy4-Flash on a Strix Halo / Gorgon Halo (Linux):** the memory is one, so a size that fits it sits in the GPU's memory whole and no expert is computed on the CPU. The engine keeps 8 GB (or a tenth of the memory, if that is more) free for the system: a **64 GB** Halo holds **Maya-XS** whole, a **96 GB** one **Maya-M**, a **128 GB** one **Maya-L** (each up to a 256K context; the 128 GB one holds Maya-L to 1M), a 192 GB one every size at every context. A larger size still runs: the experts the memory does not hold are computed on the CPU or read from the SSD, slower. Linux must let the GPU take that much of the memory: see [AMD_MAYA.md](AMD_MAYA.md#hy4-flash-on-a-strix-halo--gorgon-halo).

Each model's options are in [docs/MODELS.md](MODELS.md) and [docs/SETTINGS.md](SETTINGS.md).

## The floor

Every model still runs below its recommended size, as long as you have:
- a supported GPU (NVIDIA from the V100 / RTX 20 on; AMD as listed in the README's [What you need](../README.md#what-you-need)),
- **32 GB of RAM**,
- a fast **NVMe SSD** with room for the download (never a hard disk).

What doesn't fit in VRAM + RAM is read from the SSD while the model answers: it works, but the further below the
recommended size, the slower it gets. The setup tells you how much of the model it can keep in memory on your PC.
