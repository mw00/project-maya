# Which model fits your PC?

Add up your **GPU memory (VRAM) and system RAM**. That total is what counts: Maya keeps the most-used parts of the
model on the GPU, the rest in RAM, and reads anything that doesn't fit from your NVMe SSD while it answers.

- **Recommended** = the whole model stays in memory with room to spare: the speeds people report in the README.
- **Below that it still runs**, just slower, because part of the model is read from the SSD (see [the floor](#the-floor)).
- More of the total on the GPU is faster than the same total in RAM.
- On a **Strix Halo, Gorgon Halo or another unified-memory machine**, the memory is shared: count it once, and keep about 16 GB for the system.

## The table

Sizes in GB. "Whole model" is the memory the setup counts to keep every part of the model in VRAM + RAM; "Recommended"
adds room for the system and the default context. "AMD" in the table means the AMD GPUs Maya's HIP build supports:
RX 7900 XT / XTX (`gfx1100`), RX 9070 / AI PRO R9700 (`gfx1201`), Strix Halo / Gorgon Halo (`gfx1151`), plus
experimental RX 9060 XT (`gfx1200`), RX 6700 XT (`gfx1031`), RX 6800 / 6900 (`gfx1030`) (not validated yet) and Instinct / Vega 20 - see [What you need](../README.md#what-you-need) and
[docs/AMD_MAYA.md](AMD_MAYA.md).

| Model | Quant | Download | Whole model | **Recommended (VRAM + RAM)** | Runs on |
|---|---|---|---|---|---|
| **GLM-5.3-Flash** | Maya-XS | 73 | ~80 | **88** (a 24 GB GPU + 64 GB RAM, at 128K context) | NVIDIA, AMD |
| | Maya-S24 (for GPUs of 24 GB or less) | 95 | ~102 | **128** | NVIDIA, AMD |
| | Maya-S (default) | 97 | ~104 | **128** | NVIDIA, AMD |
| | Maya-M | 116 | ~124 | **160** | NVIDIA, AMD |
| | Maya-M-Derisked (experimental) | 116 | ~124 | **160** | NVIDIA, AMD |
| | Maya-L | 156 | ~164 | **192** | NVIDIA, AMD |
| | EXL3 3.05 bpw (turboderp) | 125 | ~133 | **160** | NVIDIA, AMD |
| | EXL3 4.05 bpw (turboderp) | 165 | ~173 | **192** | NVIDIA, AMD |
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
| **Hy4-Flash** | Maya-XS | 108 ³ | 45, plus 4-8 for the context | **56-64** | NVIDIA (V100 and newer), AMD on Linux ⁴ |
| | Maya-S | 116 ³ | 53, plus 4-8 for the context | **68-80** | NVIDIA (V100 and newer; cards from 12 GB), AMD on Linux ⁴ |
| | Maya-M | 132 ³ | 68, plus 4-8 for the context | **80-96** | NVIDIA (V100 and newer; cards from 12 GB), AMD on Linux ⁴ |
| | Maya-L | 153 ³ | 90, plus 4-8 for the context | **104-128** | NVIDIA (V100 and newer; cards from 12 GB), AMD on Linux ⁴ |
| | Q4_K_M (Tencent's own, AngelSlim) | 168 ³ | ~108 | **192** | NVIDIA; run on RTX 30 / A100 and newer, Linux |
| **Inkling 2 Mini** | Maya-L | 17.6 | ~24 (at 262K, FP8 cache) | **32** (a 24 GB GPU holds it whole; or an 8 GB GPU + 24 GB RAM) | NVIDIA (V100 / RTX 20 and newer; cards from 8 GB), Linux and Windows; AMD on Linux (cards from 12 GB; RX 9060 XT / RX 6700 XT from 8 GB, not validated yet) |
| **Mistral 5 Nano** (`NemoChonk-Nano-95B-A7B-Preview`), text & pictures | Maya-L (lossless) | 60.0 (+ 3.34 vision) | ~60 (55.8 GiB weights + MTP & context; vision on demand, 0 GiB resident) | **72-80** (two or three 32 GB GPUs in VRAM; a 24 GB GPU + 64 GB RAM; a 96-192 GB Strix/Gorgon Halo; or Halo + RX 7900 XTX; also runs on 12 GB Intel Arc + 64 GB RAM with SSD spill) | NVIDIA (CUDA `sm_70+`; tested on Tesla V100 1/2/3 cards, and by `@needmorevram` on RTX 3090 + RTX 5060 Ti), AMD (tested on Gorgon Halo, Halo + RX 7900 XTX, RX 7900 XTX), Intel Arc (tested on Arc B580 Windows 11 and Linux / WSL2) |
| | Maya-M (`IQ3_S`, KL `0.0197` vs Maya-L) | 45.9 (+ 3.34 vision) | ~46 (42.8 GiB weights + MTP & context; vision on demand, 0 GiB resident) | **56-64** (two 24-32 GB GPUs in VRAM; a 64-96 GB Strix/Gorgon Halo; a 24 GB GPU + 32-48 GB RAM; or a 12 GB GPU + 64 GB RAM with no SSD spill) | NVIDIA (CUDA `sm_70+`; tested on Tesla V100 1/2/3 cards and NVIDIA L4 `sm_89`), AMD (tested on Gorgon Halo, Halo + RX 7900 XTX, RX 7900 XTX), Intel Arc (SYCL; tested on Arc B580 Windows 11) |
| | Maya-S (`IQ2_M`, KL `0.0444` vs Maya-L) | 38.6 (+ 3.34 vision) | ~39 (36.0 GiB weights + MTP & context; vision on demand, 0 GiB resident) | **48-56** (a 48-64 GB APU; two 24 GB GPUs in VRAM; a 24 GB GPU + 32 GB RAM; or a 12-16 GB GPU + 48 GB RAM) | NVIDIA (CUDA `sm_70+`; tested on Tesla V100 1/2/3 cards), AMD (tested on Gorgon Halo, Halo + RX 7900 XTX, RX 7900 XTX), Intel Arc (SYCL) |

¹ DeepSeek's download includes its n-gram (Engram) tables, which always stay on the SSD and never count toward memory.
⁴ Hy4-Flash on AMD: Linux - a Strix Halo / Gorgon Halo (below), or supported Radeon cards ([What you need](../README.md#what-you-need)); with an AMD GPU on Windows it is experimental (the setup offers it, not tested by us: [AMD_MAYA.md](AMD_MAYA.md)).
³ Hy4-Flash's download is the model file (44.8 GB for Maya-XS, 68.4 GB for Maya-M, 89.5 GB for Maya-L) and one n-gram table (63.4 GB) that every size shares; the table
stays on the SSD, is read page by page and never counts toward memory. About 110 GB of disk in all for Maya-XS. Tencent's own
Q4_K_M (AngelSlim) is a 105 GB model file with the same table; all of its experts fit in about 108 GB of VRAM.

### Inkling 2 Mini

- **VRAM:** about 22.3 GiB for the whole model at a 262K context with its FP8 cache (16 KiB a token), so a 24 GB card
  keeps every expert in VRAM. Smaller cards (NVIDIA from 8 GB, AMD from 12 GB) keep the most-used experts in VRAM
  and the others in RAM: about 13 GB of RAM with an 8 GB card at its default 32K context.
- **Total:** about 32 GB of VRAM + RAM at 262K; no part is read from the SSD.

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


## Context length

Longer contexts and simultaneous requests increase cache memory. Check the configured
model and backend with the [setup guide](SETUP.md) before increasing either limit.

## The floor

Leave memory for the operating system, the display and temporary buffers. Use a fast
local SSD for large weight files and tables. See the [model catalogue](MODELS.md) and
the [v1.2.48 memory tables](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/MEMORY.md)
for historical configurations.
