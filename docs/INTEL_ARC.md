# Intel Arc: native setup and external llama.cpp notes

> **Looking for Maya's built-in Intel Arc support?** Run `START-MAYA.bat --backend intel` on Windows or
> `./maya.sh --backend intel` on Linux through WSL2 (setup picks `--backend intel` automatically on a PC with a
> discrete Arc A/B-series card and no NVIDIA or supported AMD GPU). Built-in Intel Arc support currently covers
> **Qwen4-35B-A3B**, **Inkling 2 Mini**, and (experimental) **GLM-5.3-Flash · Maya-XS** and **Hy4-Flash · Maya-XS**.
> Integrated Intel graphics are not supported. See [README.md](../README.md#install) and [docs/SETUP.md](SETUP.md).

## DeepSeek-V4.1-Flash on Arc Pro B-series cards (`maya-ds4`, built from source; experimental)

`maya-ds4` runs on Intel Arc through Maya's own SYCL layer, on one card or several. It is not in the setup yet
(`--backend intel` does not offer DeepSeek): build it with CMake and start the engine or `serve/server.py` on it.

Measured on **4x Intel Arc Pro B70 32 GB** (128 GB VRAM), EPYC 7532, 256 GB DDR4, Ubuntu 24.04, kernel 7.0 (`xe`),
compute runtime 26.40.40196, oneAPI DPC++ 2026.1.1; **Maya-XS**, the whole model, its DSpark drafter and every expert
in VRAM, **131,072 context**, ten layers a card (`DS4_SPLIT=10,10,10,10`, `DS4_DRAFT_GPU=1,2,3`):

| What | Speed |
|---|---|
| A short prompt, drafted, greedy, 256 tokens (`maya-ds4 --ids`) | 54.4 tokens/s |
| Served, temperature 1.0, a code agent's turn: thinking / answer | 43-45 / 55-57 tokens/s |
| Served, a full-file edit (prompt lookup) | 113 tokens/s |
| Served, two requests at once, total | 49.5-55.4 tokens/s |
| A cold prompt read, 30K / 100K | 805 / 755 tokens/s |

The first row is this tree; the served rows were measured on the same port at v1.2.12, whose 256 greedy ids this tree
repeats id for id. As a code agent (Pi through an OpenAI endpoint) it wrote for 4 h 24 min over six sessions, 650K
tokens, with no engine, driver or server error.

Build and start:

```
cmake -G Ninja -S . -B build-intel -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_SYCL=ON \
      -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx
cmake --build build-intel --target maya-ds4
DS4_SPLIT=10,10,10,10 DS4_DRAFT_GPU=1,2,3 build-intel/maya-ds4 --serve --pack <Maya-XS>/maya-ds4 \
      --gpus 0,1,2,3 --max-context 131072 --dspark on --parallel 2 --prefill-chunk 512
```

Cards are numbered by PCI address. A build as above compiles a kernel's device code at its first launch; a build with
`-fsycl-targets=spir64_gen` for the card (`bmg-g31` for a B70) compiles it at link time and a start compiles nothing.
The settings: [docs/SETTINGS.md](SETTINGS.md#deepseek-on-intel-gpus-sycl-several-cards-experimental).

Known limits: tested on B70s on native Linux only (not Windows, not WSL2, not A-series, not mixed cards); tensor
parallel (`--tp 2`) runs and is slower than the layer split here except on a plain undrafted step; `MAYA_DS4_GRAPHS`
does nothing; driver faults worked around in the layer: a device copy above about 8 GiB hangs the copy engine
(intel/compute-runtime#948: copies go in 1 GiB pieces), IGC 2.42's BranchToSelect pass crashes on these kernels (the
layer sets `IGC_EnableBranchToSelect=0` before the first program is built).

## Maya-XS DeepSeek GGUFs on llama.cpp's SYCL backend (external)

**This section is outside Maya** (it was written before `maya-ds4` ran on Intel,
[#37](https://github.com/mw00/project-maya/issues/37); see the section above), and we have not tested anything below: it is what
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
