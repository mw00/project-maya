# Intel Arc: Maya's engine on Intel GPUs, with its SYCL backend

Maya's engine has a backend for the Intel Arc Pro B60: `--backend sycl`. It is the CUDA engine's sources migrated
to SYCL with Intel's SYCLomatic and corrected by a tool of the port's own, built on what Strata's SYCL port (Strata is
the project Maya forked from) found out about these cards under Linux's `xe` driver. The port is the `sycl` folder of
Maya's source, and `sycl/README.md` is its documentation for developers: the layout, how the twin of a CUDA source is
made and corrected, what is ported and what is not. This page is for running it. Everything measured here is from
one PC, described below.

## What runs (December 2026)

- **GLM-5.3-Flash Maya-XS on one Arc Pro B60**, and on two with the model's layers split over them (`--gpus 0,1`).
  Checked against Maya's own HIP build on an AMD MI50 with the same weights, four prompts read token by token
  (`sycl/tests/glm_agreement.py --floor`): on every prompt the port's distance from the HIP build is within what one
  build's distance from itself allows (on the 882-position passage a mean KL of 0.226, against the port's own 0.245
  and the reference's own 0.217 from one run to the next); one real expert computed through the card agrees with a
  double-precision reference as the HIP build's does; the first two layers' seams agree to 1e-6. A set of known-answer
  patterns with programmatic checks (`sycl/tests/known_patterns.py`) holds beside the HIP build's with the prompt
  read token by token (`--prefill 0`): in every run no answer the reference gets right is lost. With the prompt read
  in batches (`--prefill auto`, the CUDA build's default, which the port takes as well) the rule held in three of six
  runs and not in the other three: each time on one or two of three patterns whose first token this model holds
  weakly (`remainder-2027-by-7`, `count-primes-10-to-30`, once `change-word-problem`), with 11 to 13 of 15 passing
  where the reference itself passes 11 to 13. Real requests over Maya's server passed in every run with either path.
  On two cards against one, the next token is the same at 100 % of 599 positions and the loss is the same to four
  decimals on four prompts.
- **DeepSeek-V4.1-Flash-1017 Maya-XS on one Arc Pro B60.** The port repeats a prompt byte for byte from one start to
  the next, with every expert on the processor and with the experts placed in the card. The known-answer patterns and
  the real requests hold under the same rule as GLM's: nothing the HIP build gets right is lost.

No two implementations of either model agree token for token: the engine requantises its activations to 8-bit blocks
between its products and routes the top 10 of each layer's experts, so two builds that are not bit for bit the same
part from the first rounding step (for GLM, the same next token at 80 to 90 % of the positions and 0.5 to 0.7 nats
between the port and the HIP build, measured on 2026-11-27). The port repeats itself. For GLM it is as close to the
HIP build as that build is to itself. For DeepSeek the port is 0.23 nats (mean KL) from the HIP build at an equal
placement of the experts, on a 45-token prompt, and the HIP build is 0.18 nats from itself once its placement differs.

## The PC everything was measured on

| | |
| --- | --- |
| Cards | 2 x Intel Arc Pro B60 (24 GB each), under the `xe` driver of the kernel |
| Bus links | one B60 on PCIe 3.0 x4, the other on PCIe 3.0 x8; each MI50 on PCIe 3.0 x16. A run's numbers depend on which B60 it uses: a prompt's experts move over that link |
| Other cards | 2 x AMD Radeon Instinct MI50 32 GB (gfx906): Maya's HIP build, the reference the port was compared with |
| Processor, memory | 1 x Intel Xeon E5-2680 v4 (14 cores, 28 threads), 62 GB of RAM |
| System | Arch Linux, kernel 7.3.6 |
| Intel software | oneAPI 2026.2 (DPC++/C++ compiler 2026.2.1, oneMKL); compute runtime 26.40.40196, Level Zero loader 1.34.0 |
| AMD software | ROCm 10.1 (for the HIP build) |

## Build from source

The setup needs Linux with the `xe` driver, an Arc Pro B60 (the port's device code is compiled ahead of time for it),
Intel oneAPI with its DPC++ compiler and oneMKL (at `/opt/intel/oneapi`, or where `MAYA_ONEAPI_ROOT` or `ONEAPI_ROOT`
points), CMake 3.24 or newer and Ninja (the setup puts Ninja into Maya's own `.venv`), and Python 3.10 or newer as for
every backend. It installs nothing system-wide.

```
./setup.sh --backend sycl
```

The setup lists the cards as the SYCL runtime numbers them (each with its PCI address), asks the usual questions, and
compiles the engine into `build-sycl-aot/` with oneAPI's compiler, ahead of time for the card (`-DMAYA_SYCL_AOT=bmg-g21`).
With two cards, `--gpus 0,1` splits the model's layers over them; `--gpu 0` is one card. The link of the engine is the
long step of the build, every kernel handed to the compiler's offline tool one after another: 904 s for the GLM engine
with 14 jobs on the PC above, 24 to 28 minutes for DeepSeek's. Afterwards `./setup.sh` starts Maya as for the other
backends, and `python3 maya.py --check` checks a PC, `python3 maya.py --bench` measures it.

How the port's own tests are built and run is in `sycl/README.md`, "Build and test".

Two pieces are optional:

- **Held memory** (`MAYA_HOST_HELD`, on by default) needs the kernel's memory-file exporter, `/dev/udmabuf`, and the
  account must be allowed to open it: a desktop session is, by its seat. Without it the RAM tier is the runtime's own
  memory, as it was before, and the engine says so once.
- **The Level Zero headers at build time** give a running kernel host memory it can poll for the processor's stores.
  Without them it is `sycl::malloc_host`, which did not work on an Arc A750 under `i915`, where a kernel never saw
  such a store.

## Settings

The port reads Maya's settings as the CUDA build does, and a few of its own; each has its row in
[SETTINGS.md](SETTINGS.md): `MAYA_HOST_HELD`, `MAYA_ARENA_ALIAS_CHECK`, `MAYA_CHUNKED_FILL`, `MAYA_HOST_UNCACHED`,
`MAYA_SPIN_MAX`, `MAYA_GLM_PIN_PIECE_MB`, `MAYA_SYCL_MMQ_SIMD`, `MAYA_GLM_KDA_GRAPH` (off on this port),
`ONEAPI_DEVICE_SELECTOR` and `STRATA_KPROF`.

## An AMD card as the expert helper

Maya's GLM engine can give the experts its card lacks to a card of another maker through the helper link
(`MAYA_GLM_EXPERT_HELPER=link`: `maya-glm-helper`, the HIP build's helper program, started by the lead; its row in
[SETTINGS.md](SETTINGS.md)). Beside this port it works with **one trunk B60 and one MI50**, and on the PC above it
takes three things, none of them a change to the engine:

- **The helper alone runs under the port's aligning allocator.** With this C library (glibc 2.44) the AMD runtime's
  (ROCm 10.1) first stream took a general-protection fault, and the lead ended with "the helper program ended". A
  shell script that exports `LD_PRELOAD=` the library built from `sycl/tests/hip_heap_align.c` and then `exec`s the
  helper, named as the configuration's `helper_exe`, gives the preload to the helper alone (in the lead's own
  environment it would wrap the lead's allocator too).
- **`MAYA_GLM_HELPER_REG_GB=0`.** The lead's RAM-tier blocks are handed to the helper whole. In pieces of 1 GiB the
  MI50 refused an expert that ended 192 KiB past a piece's end (the fifth copy of a cache upload, `invalid
  argument`), and the lead ended with "invalid cache insertion".
- **A RAM tier the helper's card holds**, here `MAYA_GLM_RAM_HEADROOM_GB=30`, which leaves about 26 GiB of tier
  against the 40 GB the engine would otherwise take. The lead hands a linked helper every expert of its tier and
  never learns how much the helper's card holds (an MI50 keeps 512 MiB free and takes the rest, 30.8 GiB); a larger
  tier ends the start with "invalid cache insertion".

With those, a start says `glm helper link: started ... over 25.91 GB of shared RAM tier`, the helper names its card
(`GPU 0 (AMD Instinct MI60 / MI50) mapped 25.91 GB of the lead's RAM tier in 0.2 s`) and at the end of a run
`glm helper: CUDA99 computed 98420 experts in 25084 routes, 5850.8 ms`: 392 experts a token in 23 ms, a route in
0.23 ms, and the processor lane with nothing to do (`cpu lane 0.00/tok`).

**On this PC the helper makes the decode slower, not faster, and changes some answers.**

- Slower: a B60 holds 14.1 GiB of experts and an MI50 30.8, 45.8 against the model's 57.3 GB. The tier that fits the
  MI50 leaves about a quarter of the experts the B60 lacks on disk, read when they are routed: 60 to 93 disk reads
  and 190 to 410 ms of a token. A direct run (2,048 prompt tokens, 48 answer tokens) decoded at 1.8 tokens/s
  against 5.9 to 6.1 without the helper; the prompt read at 53 tokens/s, as before.
- Answers: of the 15 known-answer patterns, three that the HIP build gets right came out differently with the
  helper in the pattern run (`remainder-2027-by-7`: 1, `count-primes-10-to-30`: 11, `csv-two-lines`: a code fence
  first), ten passed and the two the reference itself fails failed the same way. The three are decisions of the first
  token, and there this model holds its answers weakly. The engine's own single-token computation on the helper
  configuration puts the right token first on all three ("4" at 58 %, "6" at 40 %, "name" at 97 %); a served
  request decides its first token inside a speculative decoder's verify window instead, and there the answers
  follow where the experts sit and which kernel computes them. With the same tier of 26 GiB and no helper the two
  arithmetic patterns come out as the reference has them on a fresh start and "2" and "11" after twelve other
  requests; with the helper they are "2" and "11" from the first request. With the engine's window run token by
  token (`MAYA_GLM_WIN_BATCH=0`, `MAYA_GLM_WIN_MULTI=0`) the primes pattern passes again and the window's
  fallback (below) is not needed. The link itself carries experts and results: the needle, the code and tool-call
  patterns pass with the helper. Measured: the engine with the helper against the same engine without it, on the
  same tier and placement, teacher-forced on four prompts of 128 positions (the measures of
  `sycl/tests/glm_agreement.py`): a mean KL of 0.223 (0.155 to 0.292 by prompt), the same next token at 86.6 % of
  the positions, and the loss on the true next token the same within its error on all four; the engine beside
  itself: 0 and 100 %. That is the distance between the port and the HIP build (0.16 to 0.28 nats, 80 to 90 % of
  the positions): with the helper the experts it owns are computed in the HIP build's numerics, on its card.
- The verify window's fallback: with the helper's tier a window's tokens take more scratch slots than a layer has
  (`glm window: ... that window runs again token by token`), in every server run with the helper and in none
  without. The batched window is on for this port because the engine switches it off for AMD builds only.

The link takes one trunk card: the engine refuses it beside a layer split ("GLM expert helper link: one trunk GPU
only"), so two B60s have no configuration with a helper, and the server starts such a configuration without one and
says why. A HIP card cannot be the other kind of helper (`MAYA_GLM_EXPERT_HELPER=<device>`), which runs inside the
lead's own process. The helper is opt-in (`"mixed_gpus": true` in a configuration, or `--mixed-gpus on`), as it is in
Maya's own builds, and off by default.

**A helper program that ends is not started again.** The request in flight fails with a clear message ("GLM expert
helper link: the helper program ended"), the lead stays up and its `/health` answers, and every later request fails
the same way until the engine is started again. That is the engine's own design, the lead starting the program once
(`src/core/remote_experts.cpp`), as in Maya's other builds. Measured on the PC above: `SIGKILL` to the helper while
it computed - that request failed after 9 s, `/health` answered 0.8 s later, the next request failed the same way,
and the kernel's log had nothing on a reset or a fault.

## Limits

- Linux only, on the `xe` driver; compiled for the Arc Pro B60.
- GLM-5.3-Flash and DeepSeek-V4.1-Flash-1017 only.
- One conversation at a time: `--parallel` is refused.
- Not ported yet: the grouped gate-and-up product of the expert MMQ kernels, EXL3's multi-token expert kernels, and the
  tensor-core paths (`sycl/README.md`, "Ported so far").

## The earlier route: Maya's GGUFs on llama.cpp's SYCL backend

Before Maya had a backend of its own, the way to run Maya's GGUFs on an Intel Arc card was outside Maya, through
llama.cpp's SYCL backend ([#37](https://github.com/mw00/project-maya/issues/37)). What follows is what
@Jumbomuffin777 reported in [#401](https://github.com/mw00/project-maya/issues/401), on other Arc cards (an Arc Pro
B70, a B65 and a B60); we have not tested it. The setup, the dashboard, DSpark drafting and the other Maya features do
not run on this path.

The Maya-XS DeepSeek-V4.1 GGUFs run there after a small patch to a pull request's model loader
([ggml-org/llama.cpp#30817](https://github.com/ggml-org/llama.cpp/pull/30817), closed unmerged on October 27, 2026):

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

Their PC: Intel Arc Pro B70 32 GB + B65 32 GB + B60 24 GB, Ryzen 9 9950X, 64 GB DDR5, Linux. Model: Maya-XS IQ1_S,
64K context.

| Run | Prefill | Decode |
| --- | --- | --- |
| 1,934-token prompt | 45.6 tok/s | 10.9 tok/s |
| 2,470 tokens through an OpenAI-compatible gateway | 41.0 tok/s | 10.8 tok/s |

Tool calls, streaming and an 11K-token recall check passed.

The Maya-S v2 IQ2_XXS GLM GGUFs (architecture `glm5-next`) load on stock llama.cpp
[v0.8.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.8.0) with the SYCL backend and no patch. On the same PC,
with the routed experts of six layers (about 11.4 GiB) in host RAM and the rest on the three cards, a 2,377-token prompt
with 128 generated tokens read at 68.3 tok/s and generated at 13.6 tok/s. Other GLM quants were not measured.

This path is text only, without DSpark drafting or Engram streaming. The numbers are one person's, on three Arc cards,
with the two quants above. The patch, the measurements and the write-up were prepared by the reporter with an AI coding
agent on their own hardware; they reviewed them. Questions about that setup belong in
[#401](https://github.com/mw00/project-maya/issues/401).
