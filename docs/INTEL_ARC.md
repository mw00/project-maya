# Intel Arc: native setup and external llama.cpp notes

> **Looking for Maya's built-in Intel Arc support?** Run `START-MAYA.bat --backend intel` on Windows or
> `./maya.sh --backend intel` on Linux through WSL2 (setup picks `--backend intel` automatically on a PC with a
> discrete Arc A/B-series card and no NVIDIA or supported AMD GPU). Built-in Intel Arc support currently covers
> **Qwen4-35B-A3B**, **Inkling 2 Mini**, and (experimental) **GLM-5.3-Flash · Maya-XS, Maya-M and Maya-L**, **Hy4-Flash · Maya-XS** and
> **DeepSeek V4.1 · Maya-XS / Maya-S**. Integrated Intel graphics are not supported. Qwen4-35B-A3B,
> NemoChonk Nano and GLM-5.3-Flash · Maya-XS split across several discrete Arc cards (the setup picks every usable
> card; `--gpu` / `--gpus` choose): the layers run on one card each, activations passing between them through
> pinned host memory, with tensor parallel not used there (a SYCL kernel cannot see another card's writes while it
> runs, which its all-reduce needs). See [README.md](../README.md#install) and [docs/SETUP.md](SETUP.md).
>
> Measured on two Arc Pro B70 32 GB cards (Linux, 436 GB RAM), GLM-5.3-Flash · Maya-XS at 128K context with the
> int8 cache and no drafting: one card read a 4,013-token prompt at 152.5 tok/s and decoded at 7.2 tok/s (68% of
> the routed experts in VRAM); two cards, layers [0, 24) on the first and [24, 45) on the second, read it at
> 144.0 tok/s and decoded at 10.6 tok/s (96% in VRAM). The two-card prompt reads in 8,192-token chunks where one
> card takes 32,768-token chunks (`--prefill auto`), which is why the prompt speed is a little lower. Greedy answers
> can differ between one and two cards, and between two starts when the free VRAM leaves the expert pool a different
> number of slots (the engine's stable expert products cover the prompt; decode arithmetic follows where the RAM-tier
> experts are computed).

## DeepSeek-V4.1-Flash on Intel Arc (experimental)

Maya's own DeepSeek engine (`maya-ds4`) runs on a discrete Intel Arc card, under Windows and under Linux through WSL2:

    START-MAYA.bat --backend intel --model deepseek-1214-maya-xs        (Windows)
    START-MAYA.bat --backend intel --model deepseek-1214-maya-s         (Windows)
    ./maya.sh --backend intel --model deepseek-1214-maya-xs             (WSL2)
    ./maya.sh --backend intel --model deepseek-1214-maya-s              (WSL2)

- **Files:** DeepSeek-V4.1-Flash-1214 Maya-XS (routed experts in ~1.6 bits, dense weights Q6_K / Q8_0, ~283 GB on an
  NVMe SSD) and Maya-S (routed experts in ~2.2 bits IQ2_XXS, dense weights Q8_0, ~316 GB on an NVMe SSD), each with the
  Q6_K n-gram (Engram) tables (shared if both are installed), the DSpark drafter and the vision tower.
  Other quants of DeepSeek (the 1017 Maya sizes and unsloth's included) need an NVIDIA or AMD GPU for now.
- **Tested:** by us on one Arc B580 12 GB with 64 GB of RAM, with Maya's own 1214 Maya-XS (Windows 11 and WSL2 Ubuntu
  24.04, Intel's GPU runtime 26.40) and 1214 Maya-S (Windows 11): answers, pictures, tool calls and thinking through
  Maya's server. Not yet on other Arc cards.
- **What it needs:** a discrete Arc card (A- or B-series), Intel's oneAPI DPC++
  compiler (oneMKL from the same installer is optional), and RAM: the dense weights and the cache sit on the card, the
  experts in RAM as far as it holds them and on the SSD for the rest, so it starts with 64 GB of RAM - slower with less.
  A processor's integrated Intel GPU is refused with a message.
- **Under WSL2 (and Linux):** Intel's GPU runtime 26.x or newer (`sudo add-apt-repository ppa:kobuk-team/intel-graphics`,
  then `sudo apt-get install libze-intel-gpu1 libze1 intel-opencl-icd intel-ocloc`); the setup refuses an older one in
  words (with Intel's 25.18 runtime the card reset in our tests). There the engine is compiled ahead of time for your
  card with `intel-ocloc` (a longer build, about 20 minutes on our PC, and no compile at the first answer): the driver's
  own compile at run time gave wrong results under WSL2 in our tests. The model's files can stay on a Windows drive
  (`/mnt/c/...`); WSL reads them through its file sharing, which is slower than the Linux disk.
- **What runs:** text, pictures, tool calls, thinking; DeepSeek's own 8-bit cache format (tested end to end; the 4-bit
  one kernel-tested); one conversation at a time.
- **Drafting:** as on other GPUs, the setup measures on your PC whether the DSpark drafter makes answers faster (the
  model loaded twice, 20-45 minutes on Intel with the first compile) and keeps the faster; `--drafting on` / `off`
  chooses without measuring, and `--speed-calibration` measures again later. If the measurement cannot run, Maya
  decodes without drafting and says so. The prompt lookup is off on Intel (`--suffix-draft 3` in the config turns it
  on). On Intel a drafting window's sums are not yet the one-token path's bit for bit, so drafting or the lookup can
  change a greedy answer.
- **First answer (Windows):** after an install the driver compiles the engine's GPU programs once, during the first
  answer (10-15 minutes on a B580; the setup says so); later starts take seconds.
- **Speed:** with 64 GB of RAM most experts come from the SSD while the model answers, so the SSD sets the speed; with more
  RAM fewer experts are read from the SSD.
- **Several Arc cards:** the setup picks every usable card and the engine splits the layers across them (`--tp 1`); the
  hand-offs between cards are synchronized on the host, where a kernel polling another card's flag is not reliable on
  Intel's driver. Tensor parallel across Intel cards is not available. Measured on two Arc PRO B70 32 GB cards on Linux;
  Windows multi-Arc is untested.
- **Not yet:** tensor parallel across Intel cards, and EXL3 quants (their kernels pass their tests on the B580; a
  whole EXL3 model has not been run on Intel yet).

## Maya-XS DeepSeek GGUFs on llama.cpp's SYCL backend (external)

**This section is outside Maya.** Maya's own Intel Arc backend runs DeepSeek Maya-XS and Maya-S (above); what follows is
another route, which we have not tested: it is what
@Jumbomuffin777 reported in [#401](https://github.com/mw00/project-maya/issues/401), written down so others with an
Intel Arc card can find it. The setup, the dashboard, DSpark drafting and the other Maya features do not run on this
path.

## What was reported

The Maya-XS DeepSeek-V4.1 GGUFs run on Intel Arc through llama.cpp's SYCL backend and the `deepseek41` pull request
[ggml-org/llama.cpp#30817](https://github.com/ggml-org/llama.cpp/pull/30817) (closed unmerged on October 27, 2026), after
a small patch to that pull request's model loader:

- Maya's GGUFs store the Engram metadata as `deepseek41.engram.*` with u32 offsets and primes, one Engram table per
  layer (`blk.1/14.engram_embd`, with local offsets) and no `hash_layer_count`.
- That pull request's loader expects `ple.*` keys and one global `per_layer_token_embd`.
- The patch accepts both layouts; files from the pull request's own converter load as before.
- llama.cpp's own DeepSeek-V4.1 support, [ggml-org/llama.cpp#31086](https://github.com/ggml-org/llama.cpp/pull/31086)
  (in releases since b11870), expects its converter's layout (`deepseek41.ple.*`, one `per_layer_token_embd`, an
  `engram.token_map`), so the Maya-XS GGUFs do not load on a llama.cpp release; the #30817 head with the patch is
  still needed. Re-checked on October 29, 2026.

The reporter's branch with the patch and a longer write-up (build steps, flags, known limits) is here:
[Jumbomuffin777:docs/intel-arc-llamacpp-sycl](https://github.com/mw00/project-maya/compare/main...Jumbomuffin777:project-maya:docs/intel-arc-llamacpp-sycl).
We have not reviewed or built it; read the patch before you run it.

## What was measured

Their PC: Intel Arc Pro B70 32 GB + B65 32 GB + B60 24 GB, Ryzen 9 9950X, 64 GB DDR5, Linux. Model: Maya-XS IQ1_S,
64K context.

| Run | Prefill | Decode |
| --- | --- | --- |
| 1,934-token prompt | 45.6 tok/s | 10.9 tok/s |
| 2,470 tokens through an OpenAI-compatible gateway | 41.0 tok/s | 10.8 tok/s |

Tool calls, streaming and an 11K-token recall check passed.

## GLM-5.3-Flash Maya-S v2

Reported later in [#401](https://github.com/mw00/project-maya/issues/401): the Maya-S v2 IQ2_XXS GLM GGUFs
(architecture `glm5-next`) load on stock llama.cpp [v0.8.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.8.0)
with the SYCL backend and no patch. On the same PC, with the routed experts of six layers (about 11.4 GiB) in host RAM
and the rest on the three cards, a 2,377-token prompt with 128 generated tokens read at 68.3 tok/s and generated at
13.6 tok/s. Other GLM quants were not measured. The command is in the reporter's write-up linked above.

## Limits

- Text only.
- No DSpark drafting and no Engram streaming: the model is placed by llama.cpp's own rules.
- DeepSeek depends on a llama.cpp pull request that was closed unmerged, plus the loader patch above.
- The numbers are one person's, on three Arc cards, with the two quants above.

The patch, the measurements and the write-up were prepared by the reporter with an AI coding agent on their own hardware;
they reviewed them. Questions about this setup belong in [#401](https://github.com/mw00/project-maya/issues/401).
