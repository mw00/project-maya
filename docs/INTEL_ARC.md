# Intel Arc: Maya's engine on Intel GPUs, with its SYCL backend

> **Looking for Maya's built-in Intel Arc support?** Run `START-MAYA.bat --backend intel` on Windows or
> `./maya.sh --backend intel` on Linux through WSL2 (setup picks `--backend intel` automatically on a PC with a
> discrete Arc A/B-series card and no NVIDIA or supported AMD GPU). Built-in Intel Arc support currently covers
> **Qwen4-35B-A3B**, **Inkling 2 Mini**, and (experimental) **GLM-5.3-Flash · Maya-XS** and **Hy4-Flash · Maya-XS**.
> Integrated Intel graphics are not supported. See [README.md](../README.md#install) and [docs/SETUP.md](SETUP.md).

Maya's engine has a backend for the Intel Arc Pro B60: `--backend sycl`. It is the CUDA engine's sources migrated
to SYCL with Intel's SYCLomatic and corrected by a tool of the port's own, built on what Strata's SYCL port (Strata is
the project Maya forked from) found out about these cards under Linux's `xe` driver. The port is the `sycl` folder of
Maya's source, and `sycl/README.md` is its documentation for developers: the layout, how the twin of a CUDA source is
made and corrected, what is ported and what is not. This page is for running it. Everything measured here is from
one PC, described below.

Maya has two backends for Intel cards in this tree. `--backend sycl` is this page's: the engine's sources migrated to
SYCL whole, built ahead of time for the B60 on Linux's `xe` driver. `--backend intel` is Maya's own, a preview from
v1.1.90 for Inkling 2 Mini and from v1.1.93 for GLM-5.3-Flash Maya-XS on one card as an experiment (text only, no
drafting; Windows, and Linux through WSL2). By each one's own numbers on different machines the `intel` backend reads
a prompt faster than the `sycl` backend: 236 tokens/s on a 2K prompt and 391 on an 8K one on an Arc B580 with oneMKL
installed (v1.1.93's notes), against 60 to 62 and 100 to 107 on a B60 on PCIe x4 and 89 to 99 and 127 to 147 on x8
below. The `sycl` backend is the one that runs DeepSeek-V4.1-Flash, two cards by a layer split, drafting, and an AMD
card as the expert helper.

## What runs (December 2026)

- **GLM-5.3-Flash Maya-XS on one Arc Pro B60**, and on two with the model's layers split over them (`--gpus 0,1`).
  Checked against Maya's own HIP build on an AMD MI50 with the same weights, four prompts read token by token
  (`sycl/tests/glm_agreement.py --floor`): on every prompt the port's distance from the HIP build is within what one
  build's distance from itself allows (on the 882-position passage a mean KL of 0.226, against the port's own 0.245
  and the reference's own 0.217 from one run to the next); one real expert computed through the card agrees with a
  double-precision reference as the HIP build's does; the first two layers' seams agree to 1e-6. A set of known-answer
  patterns with programmatic checks (`sycl/tests/known_patterns.py`) holds beside the HIP build's with the prompt
  read token by token (`--prefill 0`): in every run no answer the reference gets right is lost. With the prompt read
  in batches (`--prefill auto`, the CUDA build's default, which the port takes as well) the rule held in four of
  ten runs and not in the other six - the last three on the frozen tree's own build: each time on one or two of three
  patterns whose first token this model holds weakly (`remainder-2027-by-7`, `count-primes-10-to-30`,
  `change-word-problem`), which the token-by-token reference itself fails in some of the same runs, with 11 to 13 of
  15 passing where the reference itself passes 11 to 13. On two B60s alone the rule held in three of six runs. Real
  requests over Maya's server pass under their rule with either path.
  On two cards against one, the next token is the same at 100 % of 599 positions and the loss is the same to four
  decimals on four prompts.
- **DeepSeek-V4.1-Flash-1017 Maya-XS on one Arc Pro B60.** The port repeats a prompt byte for byte from one start to
  the next, with every expert on the processor and with the experts placed in the card. The known-answer patterns and
  the real requests hold under the same rule as GLM's: nothing the HIP build gets right is lost.
- **The MI50 cards as expert helpers of the two B60s**, one beside each (`"mixed_gpus": true`, opt-in): GLM-5.3-Flash's
  decode doubles - 32 to 34 tokens/s against 15 to 16 for the two cards alone by the bench method - nothing is read
  from the disk, and a prompt of 8K tokens is read at 141 to 147 tokens/s against 127 to 137. It changes some answers: of the fifteen
  known-answer patterns twelve hold in every one of eight runs, and `change-word-problem`, a first-token near-tie that the
  HIP build gets right, comes out differently in each (with the verify window batched or token by token). "An AMD card
  as the expert helper" below has the measurements, and the rules of the port that make it work beside a layer split.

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
`MAYA_SPIN_MAX`, `MAYA_GLM_PIN_PIECE_MB`, `MAYA_SYCL_MMQ_SIMD`, `MAYA_SYCL_MMQ_F16` (the dequantizer to FP16 in its fast shape), `MAYA_SYCL_ATTN_XMX` (the prompt's
attention on the matrix units, off by default), `MAYA_SYCL_COPY_LANE` (the prompt's expert copies beside the kernels on
the card's copy engine, off by default), `MAYA_SYCL_KDA_CHUNK` (the linear-attention layers' recurrence over a chunk of
tokens at a time on the prompt path, off by default), `MAYA_SYCL_MV_Q6` (the decode path's one-column Q6_K mat-vecs, the type of
Maya-M's dense weights, in the port's kernel, on by default: `0` keeps the twin's kernel),
`MAYA_SYCL_MOE` (the decode path's experts that sit in the card's own pool: IQ2_S gate and up rows, IQ3_XXS and IQ3_S
down rows, in the port's kernels, on by default: `0` keeps the twin's kernels),
`MAYA_GLM_SPEC_ENQUEUE_PAR` (a decode on two cards: each card's pass handed to it from a thread of its own, off by default),
`MAYA_GLM_KDA_GRAPH` (off on this port),
`MAYA_GLM_PREFILL_BLAS` (128 on this port), `ONEAPI_DEVICE_SELECTOR` and `STRATA_KPROF`.

## Measured against the targets

The targets this port was measured against, set when the work began: a prompt read at 400 tokens/s on one B60, a
decode of 20 tokens/s on one B60 and of 45 tokens/s on two. The rows are the bench method's on the PC above,
GLM-5.3-Flash Maya-XS-IQ1_S, the setup's own settings, main's own build, six runs at most and two at least a row;
every figure is the range over the row's runs.

The rows, with how they were measured, are in the record of the work:
[bench/results/2026-12-02-arc-pro-b60-sycl](../bench/results/2026-12-02-arc-pro-b60-sycl/README.md).

| configuration | decode (tokens/s) | against 20, or 45 | prompt of 2K tokens (tokens/s) | prompt of 8K tokens (tokens/s) | against 400 | reads from the disk (a token) |
|---|---|---|---|---|---|---|
| one B60, PCIe x4 - the card the setup takes | 8.5 to 9.2 | missed: 43 to 46 % of 20 | 60 to 62 | 100 to 107 | missed: 25 to 27 % | 0.2 to 0.8 |
| one B60, PCIe x8 | 9.2 to 9.3 | missed: 46 to 47 % of 20 | 89 to 99 | 127 to 147 | missed: 32 to 37 % | 0.5 to 1.3 |
| two B60s, a layer split | 14.6 to 16.0 | missed: 32 to 36 % of 45 | 85 to 87 | 127 to 137 | - | 0.0 |
| two B60s, an MI50 beside each (opt-in) | 32 to 34 | missed: 71 to 74 % of 45 | 98 | 141 to 147 | - | 0.0 |

On main of 2026-12-03 (4c85ea5b), with the port's migrated sources regenerated against it (96fb9a4c), one start each
on that day: decode 8.3, 11.7, 17.1 and 29.6 tokens/s in the four rows, and prompts of 8K tokens at 107, 145, 135 and
146 tokens/s - against the ranges above two decodes higher than any figure of their row (the x8 card's and the two
cards') and two lower (the x4 card's and the helper row's), the prompts within them or at their top but the helper
row's 2K (97 against 98). One start each, on a port whose spread between starts is not explained. The known-answer
patterns on that tree, in two starts: twelve of fifteen each, as in most
starts before (one B60 on x8: `count-primes-10-to-30` "11"; two B60s: `remainder-2027-by-7` "1"), and the other
fourteen answers those of the engine the rows above were measured on.

On the tree of the request of 2026-12-05 (the attention kernel and the copy lane on, the staging ring the port's
default), by the same method: prompts of 8K tokens on the x8 card at 546 tokens/s, 555 with the recurrence, 558 with
maya's BF16 route, 561 with both; on the x4 card at 321, and at 327 with both; prompts of 2K tokens at 236 to 237 on
the x8 card and 92 to 93 on the x4 card; the decodes at 9.9 to 11.8 tokens/s. The prompt's 400 tokens/s is passed for
8K prompts on the x8 card, not for 2K prompts and not on the x4 card.

On the tree of this request with `main` of 2026-12-03 as of v1.1.94 merged in (2026-12-05), by the same method and
the same settings, one start each unless said (decode; prompts of 2K and 8K tokens, tokens/s): the x8 card 11.6 (11.0
to 12.5); 236; 547, against 11.7; 236; 546 on the engine of the day before; the x4 card 8.4 (8.3 to 9.1); 93; 325 and
9.4 (8.4 to 9.8); 93; 321, against 8.7 (8.6 to 9.3); 93; 326; two B60s with an MI50 beside each 33.8 (31.1 to 34.8);
167; 404. On two B60s by a layer split with drafting the merged engine read 15.4 to 17.8 tokens/s over five starts of
a day, its prompts 164 to 165 at 2K and 391 to 401 at 8K in four of them. Paired the same afternoon by the bench
record's method (three starts a side, interleaved, each start's engine read from the process that ran it) against the
engine of the tree before the merges: 16.7 to 17.2 tokens/s on the merged engine (a start 17.0; prompts 163 and 397)
against 15.2 to 17.3 on the old one (a start 16.0; 158 and 385), so the merges cost the two-card decode nothing that
three starts a side can see. `main` at v1.2.0 is merged in since (f82df99d): none of the port's 186 sources changed,
and this engine's binary is the one these rows measured.

None of the three is reached by the port's defaults. What bounds each, by measurement:

- **The prompt on one B60.** The profile of an 8K prompt on the x8 card (`MAYA_GLM_PROF`): 72.5 s of stream time, of which the experts'
  phases take 41 s - 30.5 s in the experts staged from the RAM tier for their product, 5.8 s prestaged, 4.7 s
  resident in the card - the prompt's attention 26 s (2.9 ms a token) and the rest 5 s; the pure copies of the
  same weights are 2.5 s at 6.3 GB/s.
  On the x4 card the bus is not the limit: of an 8K prompt's 94 s with the experts on MMQ (82 s with BLAS) the
  engine's own accounting puts 85 s (65 s) in the experts' products - the mixer's windows - against 2 to 5 s for the
  pure copies of the same weights. The prompt waits for the card to multiply its experts into 8192 rows.
- **The prompt's attention on the matrix units** (opt-in: `MAYA_SYCL_ATTN_XMX=1`). The prompt path's own profile of an
  8K prompt on the x8 card with the experts on FP16 and the processor lane off (`MAYA_GLM_PREFILL_PROF`): 44.0 s of
  stream time - the attention 24.9 s (57 %), the experts' phases 13.5 s, the rest 5.7 s. The same prompt with the
  port's kernel for it (`sycl/native/prompt_attn.cpp`, held to the plain kernel's arithmetic by `prompt_attn_parity`):
  the attention 4.1 s and the stream time 22.5 s; the bench's row that day, one start each, on the x8 card prompts of 2K
  tokens at 153 against 130 tokens/s and of 8K tokens at 365 against 196, on the x4 card at 76 against 65 and at 224
  against 133 (the same settings on both sides), the decodes as before. With it the experts are the larger part of an
  8K prompt on the x8 card (57 %), then the attention (18 %) and the linear attention's layers (13 %); on the x4 card
  the bus is: 34.5 s of its 36 s chunk is the copy lane.
- **Two B60s by a layer split, the same settings and the kernel on** (2026-12-03, one start each): an 8K prompt at
  325 against 126 tokens/s with the kernel off, 2K at 119 against 110 - both below the x8 card alone (365 and 153).
  The split is layers 0 to 23 on the x4 card and 24 to 44 on the x8, and its parts run one after the other: an 8K
  prompt takes 15.1 s on the first and 9.4 s on the second, 0.63 s a layer against 0.45. A split prestages no
  experts (`MAYA_GLM_PRESTAGE` is 160 on one card and 0 on a multi-card GLM-5.3-Flash split): on the x4 card's part
  3023 experts were staged and none prestaged, and 7.1 s of its 15.1 s is its bus carrying 15 GB at 2.1 GB/s. The
  bench's two-card setup drafts with MTP, so its decode (14.8 tokens/s with the kernel on, 16.4 with it off, in one
  start each) is not like for like with the one-card rows; the kernel takes a batch of any size, and which kernel is
  the faster at a decode step's small batch is not yet measured.
- **The prompt's expert copies beside the kernels** (opt-in: `MAYA_SYCL_COPY_LANE=1`). Every SYCL queue of a card on this
  stack (oneAPI 2026.2, the `xe` driver, an Arc Pro B60) runs its commands one after another: 160 copies on one queue
  beside 160 products on another, nothing ordering the two, left 0.0 ms of the products' time inside the copies'. A
  stream left waiting holds that one queue as well: nothing submitted after the wait runs, on any stream, until it is
  over (a short kernel on a second queue began 63.6 ms late, when the waiting queue passed the event it waited for). So
  the port's copy stream never gave the overlap the CUDA streams do, and an 8K prompt on the x8 card was a third
  copying: 160 prestaged experts and 43 to 99 staged ones a layer, 5.44 MB each at 6.9 GB/s. The driver gives a B60 a
  second queue group, copy-only, and a command list of it runs beside the kernels: the port's copy lane
  (`sycl/include/maya/sycl_copy_lane.hpp`) is such a list. The lane alone made 6 % (22.3 s against 20.9 s an 8K prompt):
  the prestaging stayed in the card's way by two faults of the port that it exposed. The layer's end read the
  prestaging's time through `get_profiling_info`, which returns when the event has (`cudaEventElapsedTime`, where the
  read came from, does not wait): it stood there for every copy, 126 ms a layer, then failed, the port's streams having
  no profiling. And the copy stream was left waiting for the lane after every few copies, a gate the next layer's
  attention stood behind. With the reader reading only events that have completed (`elapsed_ms`) and the compute stream
  waiting for the lane's mark at the batches that read the prestaged experts (2026-12-04, two prompts each): an 8K prompt
  on the x8 card 16.2 s against 20.9 s with the lane as it first was and 22.3 to 23.0 s with it off (526 against 413 and
  372 to 387 tokens/s); a warm MoE layer 288 ms against 402. By the bench's method, the attention kernel on both sides, one
  start each: 8K prompts 365 tokens/s with the lane off and 513 with it on on the x8 card (2K: 153 and 204), 224 and
  297 on the x4 card (2K: 76 and 87), two B60s by a layer split 325 and 345 (2K: 119 and 150). The known-answer patterns
  with the lane on are those with it off: twelve of fifteen, the same twelve and the same three wrong answers; on two
  B60s by a layer split thirteen of fifteen, none lost from the reference. A prompt waits as well for the host's disk
  tier, 2.0 to 2.8 GB of one of 8K tokens that the reader thread lands: in thirteen of twenty starts that day the wait
  was under 0.1 s in two prompts, in six 0.4 to 2.5 s and in one 4.7 s (20.8 s instead of 16.1), with the lane on or off
  alike. The chunk line says it under `disk wait` (until 2026-12-04 that field was never fed and read 0). The first
  prompt of a process cost 4.9 to 6.9 s more than a warm one in three starts that day (and 3.5 s in one with the lane
  off) and 0.1 to 0.9 s in the others: all of it before the copy lane's first mark (the chunk's lead, 6.0 to 8.1 s
  against 1.1 to 2.3) and in the process's first-time work before the chunk (a 31 s request against 17). In the trace
  of one such start the first MoE layer's prestaging landed 4.5 s after the plan (15 to 45 ms in every other layer),
  the prompt thread generating code meanwhile; the disk tier's wait was under 50 ms there, and what makes that first
  prestaging slow in some starts is not found. What bounds a warm prompt after the lane: the 11 sparse-attention layers'
  attention (503 ms from a layer's start to its plan, against 117 in the 30 linear-attention ones), the expert kernels'
  fixed cost a call (0.30 ms, 266 calls a layer), and about 10 ms a layer the compute stream waited for the last prestaged
  copies, until the staging ring below.
- **The FP16 expert call, one launch fewer.** An expert that a chunk routes by 128 rows or more
  (`MAYA_GLM_PREFILL_BLAS`) goes through FP16 and oneMKL in seven launches; the activation was written in place as F32
  rows and packed to FP16 in a call of its own. The port's `swiglu_rows_h16` writes the FP16 rows where the packing call stood (the rule
  `EXPERT_H16`), and the down product's bits are the same. A small cut: 4 to 8 us a call at 128 to 256 rows of 0.33 to
  0.37 ms; an 8K prompt's wall is the same within what one start shows (16129 against 16141 ms on the x8 card). The
  route's row threshold (128 by default: maya's for a 7.0 device) was measured at 32, 64, 128, 256 and 640 rows, one
  start each (the second 8K prompt's chunk wall on the x8 card: 16393, 17106, 16141, 22895 and 27882 ms): 128 is the
  best of the five for the kernels as they are, and experts of 128 to 255 rows cost 6.7 s a prompt more on the integer
  route.
- **The staging ring of the prompt path, a layer's staged experts deep.** (the port's default; the rule `RING_DEPTH`.)
  Maya stages the experts a layer routes and does not hold in VRAM through a ring of three groups of four slots, a
  group's slot free again only after its kernels. On this stack those kernels stand behind the prestaged experts'
  kernels, 79 ms after each plan while the bus idles: the copy lane ran out of slots ten milliseconds after every plan,
  each layer's staged experts waited for their own copies, and the prestaging of the layer after (870 MB on PCIe 3.0
  at eight lanes, 146 ms) began only when they were done, so a linear-attention layer ended 275 ms after its start
  whatever its attention cost. The port's ring holds 24 groups, 96 experts: the whole of a layer's staged experts (43
  to 99) in flight at the plan, their copies in that window; the largest depth that keeps maya's landing ring whole
  (96 slots at its ceiling, held to at least NG x GE). The buffer is borrowed from the expert pool while a prompt runs:
  596 MB against 74, and 82 fewer resident experts on a 24 GB card. Measured on the x8 card with maya's BF16 route and
  the recurrence (below) on, two 8K prompts, the second: three groups 15747 ms (550 tokens/s), eight 15233 (569),
  25 (the depth first tried) 14567 (595); a linear-attention layer 274.9, 262.1 and 240.3 ms, a sparse-attention one
  624.6, 612.9 and 611.9. By the bench's method, the ring alone beside the attention kernel and the copy lane:
  on the x8 card 11.7 / 236 / 546 against 11.5 / 204 / 513 with the ring of three, on the x4 card 10.1 / 92 / 321
  against 10.2 / 87 / 297 (decode; 2K; 8K, tokens/s); the three 8K prompts of a row within 0.3 % of each other on
  the x8 card (14704 to 14748 ms) and 0.7 % on the x4 card (25044 to 25242 ms).
- **Maya's BF16 route for the prompt, measured.** (opt-in: `MAYA_GLM_PREFILL_BF16_TC=1`, maya's own setting; compiled
  on the port and first run on a card on 2026-12-05.) The small products of the projections and the sparse layers' index
  products go to the matrix units instead of weights widened to F32 and an FP32 product. With the ring of three the
  second 8K prompt went 16091 to 15747 ms on the x8 card (538 to 550 tokens/s): the gain whole in the 11
  sparse-attention layers (653 to 625 ms each), lost to the pin in the 30 others. The known-answer patterns against
  the same engine with the route off: 12 of 15, none lost, the same three counting patterns wrong; 13 answers alike in
  what they say and two worded differently, both right. Maya's document says the route can change greedy answers: it
  does, in wording. By the bench beside the ring of 24, the route alone on the x8 card, in two clean rows:
  11.6 / 237 / 558 and 11.5 / 237 / 562 (decode; 2K; 8K, tokens/s; their 8K prompts at 14276 to 14334 and
  14300 to 14304 ms) against 11.7 / 236 / 546 with it off. A first row of it alone read 11.6 / 214 / 469: four of its six
  prompts took 0.5 to 3.2 s longer than the quickest of their row. Over the bench's rows on this card 6 of 24 prompts with
  the route on stalled so and 0 of 18 without it; a start stalls at times without the route too (the first prompt of some
  starts).
- **The linear-attention layers' recurrence, a chunk at a time** (opt-in: `MAYA_SYCL_KDA_CHUNK=1`). The batched prompt
  path's recurrent split (`kda_rec_split`) runs its recurrence in the port's kernel (`sycl/native/kda_chunk.cpp`): the
  recurrence a chunk of 8 tokens at a time, three barriers a chunk against the twin's token at a time with three a token;
  the kernel 4.9 ms on 2048 tokens against the twin's whole call's 16.5, exact to 1.1e-07 against the recurrence in double
  on the host at 16 lengths on each card (`kda_chunk_parity`). With the ring of three it gave the prompt nothing
  (16066 against 16002 ms, the same engine): the pin held every such layer at 275 ms. With the ring 25 groups deep, the
  recurrence off against on: the second 8K prompt 15443 against 14567 ms (561 against 595 tokens/s), a linear-attention
  layer 251.3 against 240.3 ms. The known-answer patterns against the same engine with the kernel off: 12 of 15, none
  lost; 13 answers alike, the two generated-code answers worded differently and longer, both right. By the bench beside
  the ring of 24, on the x8 card 11.7 / 237 / 555 (decode; 2K; 8K, tokens/s; its three 8K prompts at 14421 to 14472 ms)
  against 11.7 / 236 / 546. With maya's BF16 route too: on the x8 card 11.8 / 227 / 561 (one of its three 8K prompts
  stalled at 16301 ms, the others at 14070 and 14090), on the x4 card 9.9 / 93 / 327, against 10.1 / 92 / 321 with the
  ring alone.
- **The decode token's dense products: the one-column Q6_K mat-vec read in coalesced loads** (on by default;
  `MAYA_SYCL_MV_Q6=0` keeps the twin's kernel). The fast decode path's dense mat-vecs (`kda_proj_mv`, `kda_out_mv`,
  `dsa_proj_mv`, `dsa_q_mv`, `dsa_out_mv`, `dense_gu_mv`, `dense_down_mv`, `router_shexp_mv`) are Q6_K on Maya-M and read
  at 226 GB/s in the twin's kernel: each of a lane's eleven loads a block touches nine 32-byte sectors for a few bytes.
  The port's kernel (`sycl/native/mv_q6.cpp`) reads each row coalesced, 378 GB/s, and gives the same bits (`mv_q6_parity`). In the engine on two B60s with an MI50 beside each, the dense mat-vecs'
  kernel time a token 26.2 against 19.0 ms (the engine's own profile); the linear-attention projections 434 against
  299 us a layer on the first card; a decode 28.2 against 25.2 tokens/s.
- **The decode token's own experts: the signs read from tables** (on by default; `MAYA_SYCL_MOE=0` keeps the twin's
  kernels). The routed experts of a layer that stay in the lead card's pool (IQ2_S gate and up rows, IQ3_XXS and IQ3_S
  down rows) are read by the twin's kernels at 86 GB/s at three resident experts (timed alone with the engine's shapes):
  each codebook byte is given its sign through a byte-wise compare and subtract, several instructions for four weights,
  and a warp of the down kernel serves one expert slot, so with three of eight resident five warps in eight wait. The
  port's kernels (`sycl/native/moe_experts.cpp`) keep the twin's sums and read the signs from tables in local memory,
  and give the same bits (`moe_parity`). In the engine on two B60s with an MI50 beside each: the lead card's own expert
  marks 3.37 against 6.47 ms a token by the engine's own profile, and a decode 29.4 against 28.2 tokens/s.
- **The two cards' decode passes handed to each card from a thread of its own** (off by default;
  `MAYA_GLM_SPEC_ENQUEUE_PAR=1`; Maya's engine, measured on the port). With the two kernels above on, a decode on two
  B60s with an MI50 beside each was bound by the host: by the engine's own phase profile of a speculative step
  (`MAYA_GLM_SPEC_PROF=1`), one thread spent 26.9 of 32.75 ms a token handing the launches of the two passes to the two
  cards one after the other (16.57 ms for the tail's, 10.29 for the lead's; the thread's state read running in 97 of 100
  samples), while a pass is 23.0 and 20.3 ms on the cards. The setting hands the lead's next speculative pass to its
  card from a thread of its own while the main thread hands the tail's: each card receives the same launches in the
  same order, so the answers are the same - the fifteen known-answer patterns word for word (`sycl/tests/enqueue_par.py`,
  given the two-card configuration, the pack and an output directory), and three 420-token answers with their drafts.
  A token 27.26 against 32.86 ms by the engine's clock (36.7 against 30.4 tokens/s; three interleaved runs a side,
  every run with the setting below every run without). With the setting the host's own work in a round is 18.2 ms and
  it waits 9.9 ms for the tail's token: the round is bound by the tail card's chain then, and the lead's card stands
  idle 3.4 ms between passes (9.7 before).
- **The decode on one B60.** The profile of a token on the x4 card (`MAYA_GLM_PROF`): 103 ms, of which 48 ms the
  stream waits for the processor lane - the experts the card does not hold, computed on fourteen threads - 13 ms the
  fetch of the RAM tier over the bus, and 42 ms the card's own layers. The card holds 48 % of what a token routes
  (57 % on the x8 card): on the x4 card the processor's share of the experts is the limit, then the card's own layers.
  On the x8 card a token is 88 ms of stream time: 33 ms (37 %) the fetch of the RAM tier's experts over the
  bus, 12 ms (13 %) the wait for the processor lane, and 43 ms (49 %) the card's own kernels - 16 ms the
  experts' products, 13 ms the attention, 11 ms the linear attention's projections. There the bus and the
  card's kernels are the limit.
- **The decode on two B60s.** The profile of a token, in four profiled starts (87 to 93 ms a token with
  profiling, against 62 to 65 without): the first card's stream is busy 45 to 48 ms, 20 to 21 of them waiting for
  its processor lane and the rest in its kernels; the second card's 41 to 44, of which 7.4 the fetch of the RAM
  tier over its bus and 9 to 11 a wait that sits in the first mark of its full-attention layers - the same kernels
  take 0.2 to 0.4 ms there on the first card. The wait follows the card, not the number of those layers (8.2 ms
  with seven layers more on the second part, 66 ms with the PCIe x4 card as the second part): it is the second
  card waiting on work of the first, and what it waits for there is not identified. The parts run mostly one
  after the other: the engine prices this split for a pipelined token of 41 ms, and the token measured is 62 to
  65.
- **With an MI50 beside each.** The lane has nothing left to wait for (1 to 3 ms): the cards' kernels are 22 to
  23 ms a token each and the token is 29 to 32 ms. The second card's wait is still there, 14.5 ms in the
  profiled start - about a fifth of the token, and the largest single loss known in the two-card decode.

One thing seen while measuring, for whoever goes on from here: two of the nine profiled starts of the two-B60
configuration came up without a processor lane (the host's memory measured 24 GB/s at the start, against 58 to 66
at the others; each began seconds after another engine had released its memory). Every expert the cards lack was
then fetched over the buses, and a token cost 126 and 206 ms. None of the 37 bench rows of the two cards did.

What moving the settings gave, in the order it was tried (the
[optimization ledger](../bench/results/2026-12-02-arc-pro-b60-sycl/optimization-ledger.md), every attempt with its
measurement and its decision, is beside that record):

- The RAM tier's headroom at 8 GB with one card instead of 16 (the setup's default since): the decode 5.5 to 6.0
  before, 8.3 to 8.5 tokens/s after, on the x4 card.
- The busy experts of a prompt through FP16 and BLAS (the port's default): the prompt of 8K tokens at 87 before, 100
  to 107 after on the x4 card, and at 124 before, 143 after on the x8 card (two of three runs).
- A prompt on a layer split cut into four chunks: kept for a day and reverted. Beside BLAS it cost a tenth of the
  prompt of 8K tokens (119 to 124 against 127 to 137 tokens/s), and two chunks gave nothing over one.
- The split balanced for prompts instead of for the decode (`MAYA_GLM_SPLIT=17`, the x4 card first): the prompt of
  8K tokens at 168 to 171 tokens/s against 127 to 137, the decode at 12.8 against 15 to 16 tokens/s. The engine's
  automatic split is priced for the decode and stays the default; the setting is there for work where the prompts
  matter more than the answers' length.
- The verify window token by token (`MAYA_GLM_WIN_BATCH=0`, `MAYA_GLM_WIN_MULTI=0`): the decode is the same, and on
  the landed tree the patterns come out as they do with the window batched. Not kept.

**Exact answers, or speed.** A prompt read token by token (`--prefill 0`) follows the reference's first token on
every pattern and reads at 8 to 10 tokens/s on one B60, against 100 to 147 in batches. The default reads in batches;
on a first token this model holds weakly the two paths part in some starts ("What runs" above).

## An AMD card as the expert helper

Maya's GLM engine can give the experts its card lacks to a card of another maker through the helper link
(`MAYA_GLM_EXPERT_HELPER=link`: `maya-glm-helper`, the HIP build's helper program, started by the lead; its row in
[SETTINGS.md](SETTINGS.md)). Beside this port it works in two arrangements, **two B60s with an MI50 beside each** and
**one B60 with one MI50**, both opt-in and both changing some answers. Measured with the bench method on the PC above,
main's own build and the setup's own settings for the two-card rows (six runs and two runs); the rows of the one-helper
arrangement are from before the two prompt defaults and the 8 GB headroom, both sides of that comparison on the same
settings:

| configuration | decode | prompt, 2K tokens | prompt, 8K tokens | disk reads a token |
|---|---|---|---|---|
| two B60s, no helper | 14.6 to 16.0 tokens/s | 85 to 87 tokens/s | 127 to 137 tokens/s | 0 |
| **two B60s, an MI50 beside each** | **32 to 34 tokens/s** | 98 | 141 to 147 | 0 |
| one B60 (PCIe x4), no helper - before the prompt defaults and the 8 GB headroom | 5.9 tokens/s | 53 | 79 to 87 | 8.5 |
| one B60 (PCIe x4) + one MI50 - the same settings | 3.1 tokens/s | 53 | 87 | 54 |
| one B60 (PCIe x8), no helper - before them | 6.7 tokens/s | 90 | 120 | 9 |
| one B60 (PCIe x8) + one MI50 - the same settings | 3.1 tokens/s | 83 | 113 | 51 |

**Two B60s with an MI50 beside each is the arrangement that pays.** Decode is twice what the two cards do alone and
nothing is read from the disk: 32 to 34 against 15 to 16 tokens/s (in three interleaved pairs of the afternoon every
run with the helpers was above every run without, 30.3 to 33.4 against 15.4 to 17.0). The prompt of 8K tokens reads
3 to 16 % faster (141 to 147 against 127 to 137 tokens/s) and the prompt of 2K tokens an eighth (98 against 85 to
87). Without a helper
a two-B60 token of 62 to 65 ms waits 39 to 41 ms for the processor to compute the experts of the RAM tier; a helper
takes that work on its own card, and the token is 29 to 32 ms. One B60 with one MI50 decodes at half the B60's rate, for
the reason under that heading below.

On the PC above a start takes three things, none of them a change to Maya's own sources:

- **The helper alone runs under the port's aligning allocator.** With this C library (glibc 2.44) the AMD runtime's
  (ROCm 10.1) first stream took a general-protection fault, and the lead ended with "the helper program ended". A
  shell script that exports `LD_PRELOAD=` the library built from `sycl/tests/hip_heap_align.c` and then `exec`s the
  helper, named as the configuration's `helper_exe`, gives the preload to the helper alone (in the lead's own
  environment it would wrap the lead's allocator too).
- **`MAYA_GLM_HELPER_REG_GB=0`.** The lead's RAM-tier blocks are handed to the helper whole. In pieces of 1 GiB the
  MI50 refused an expert that ended 192 KiB past a piece's end (the fifth copy of a cache upload, `invalid
  argument`), and the lead ended with "invalid cache insertion". The server sets it for a SYCL lead itself; a value
  in the configuration's `env` is kept.
- **A RAM tier the helper's card holds.** The lead hands a linked helper every expert of its tier and never learns
  how much the helper's card holds (an MI50 keeps 512 MiB free and takes the rest, 30.8 GiB); a larger tier ends the
  start with "invalid cache insertion". With two B60s each part's tier is its helper's - 16.0 and 17.7 GB at the
  default headroom of 16 GB, both under an MI50's. With one B60 the whole tier is the one helper's and must be cut to
  fit: `MAYA_GLM_RAM_HEADROOM_GB=30`, which leaves about 26 GiB against the 48 GB the engine takes with one card at
  the setup's headroom of 8 GB (40 GB at 16).

**Two B60s, an MI50 beside each.** A start says, for each part in turn:

```
glm helper link: started .../maya-glm-helper-aligned (pid 521988) over 15.97 GB of shared RAM tier, on helper GPU 0
maya-glm-helper: GPU 0 (AMD Instinct MI60 / MI50) mapped 15.97 GB of the lead's RAM tier in 0.1 s
glm helper: CUDA99 owns 2700 complementary experts in 13.52 GiB of mapped RAM (no extra weight copy) for part 0's layers [0, 24); CUDA0 keeps that part's trunk layers; prefill unchanged
glm helper link: started .../maya-glm-helper-aligned (pid 522002) over 17.73 GB of shared RAM tier, on helper GPU 1
maya-glm-helper: GPU 1 (AMD Instinct MI60 / MI50) mapped 17.73 GB of the lead's RAM tier in 0.1 s
glm helper: CUDA99 owns 2996 complementary experts in 15.30 GiB of mapped RAM (no extra weight copy) for part 1's layers [24, 46); CUDA1 keeps that part's trunk layers; prefill unchanged
glm split: layers [0, 24) on CUDA0, [24, 45) on CUDA1 (one 64 KB host hop per boundary per token)
```

and at the end of a run, once for each: `glm helper: CUDA99 computed 56645 experts in 18096 routes, 2913.4 ms` - 3.1
experts a route, 0.16 ms a route, the processor lane with nothing left to do (`cpu lane 0.00/tok`).

The link is a helper object a part of the engine: each card's part opens one over its own RAM tier. Maya's loader
stops at a layer split ("GLM expert helper link: one trunk GPU only"), and its helper program takes its GPU from one
setting that every started program inherits. Two rules of the port lift both, on the port's twins of those units:
`sycl/tools/fixups.d/src/core/glm_model.dp.py` lets a split through with the link, and
`sycl/tools/fixups.d/src/core/remote_experts.py` has the n-th link of the process hand its program
`MAYA_GLM_HELPER_DEVICE` + n in an environment made for that child. The parts open their links one after the other,
so the first card's part has the first MI50. A configuration that names two cards needs as many AMD GPUs: the server
shows them to the helpers, the configuration's `helper_gpu` first (`serve/glm_link.py`), and with fewer it starts
without the helper and says why.

**The Monitor shows the four cards.** With the helpers on, the dashboard's Monitor lists the two MI50s beside the two
B60s: "What fills the GPUs" has four rows - `GPU 0` and `GPU 1` (Intel Arc Pro B60, the layers each holds) and
`GPU 0's helper` and `GPU 1's helper` (Radeon Instinct MI50 32GB, the memory its expert pool holds), each with its
load, power, temperature and PCIe line - and the Hardware strip's figures are over the four cards ("mean of 4
cards", the power limit of all four). An AMD card's PCIe line is amdgpu's own estimate (`pcie_bw`: the packets the
card received and the posted requests it sent in the last second, each taken at the largest payload a packet
carries), shown in both directions. The Intel cards have no such counter - neither the `xe` driver nor Level Zero's
sysman gives a throughput on this machine - so their line is the share of time their copy engines move data, from
the kernel's per-process engine counters. Measured on 2026-12-05 through the Monitor while two conversations
decoded at 15.4 tokens/s each: the B60s at 97 % with their copy engines at 97 %, the helpers at 29 % and 46 W, in the
busiest second 1.8 MB/s received and 18.3 posted (in a frame of another run 94 received and 8.6 posted: the two
directions follow what the cards move for a prompt or for a token). Without helpers the page is as before, with the cards' names and readings under their
rows; on the HIP backend an AMD card's line has its traffic too.

**The Monitor counts the experts on the helpers where they are.** "Where the experts live" took every expert outside
the lead cards' pools and RAM tier as "on the SSD only", the helpers' among them: with Maya-M and an MI50 beside
each B60 it said 7,411 experts on the SSD while the two helpers held 7,699 in their VRAM and a token read no disk
(2026-12-07, the server's own figures). The server now reads the engine's start lines for what each helper holds
(`glm helper: CUDA99 owns N complementary experts in ... VRAM`, a part's each) and the card has a fourth stretch,
`Helper GPUs`. With `helper_prompt` `ssd`, `p2p` or `helper` no RAM-tier slot keeps a copy of them, so VRAM, the
helpers, pinned RAM and the SSD alone are the model's experts, each once (3,806, 7,699, 879 and 0 on that start,
the drafter's layer included). With `ram` the tier keeps second copies of a share of them that the engine does not
name, so there the experts in no VRAM are one stretch, pinned RAM or the SSD. The installer's dashboard draws the
same tiers.

**On this PC the helper changes some answers, and beside one B60 it makes the decode slower, not faster.**

- Answers: of the 15 known-answer patterns, three that the HIP build gets right came out differently with one
  MI50 beside one B60 in the pattern run (`remainder-2027-by-7`: 1, `count-primes-10-to-30`: 11,
  `csv-two-lines`: a code fence first); ten passed and the two the reference itself fails failed the same way. With
  an MI50 beside each of two B60s, in eight runs, those three came out as the reference has them and twelve passed,
  but one other that the reference gets right came out wrong every time (`change-word-problem`: 4.90 for 2.90). The
  three of the one-helper run are decisions of the first token, and there this model holds its answers weakly. The
  engine's own single-token computation on the helper
  configuration puts the right token first on all three ("4" at 58 %, "6" at 40 %, "name" at 97 %). On two B60s
  with an MI50 beside each the first token of `change-word-problem` is a near-tie turned: by the same computation the
  reference has "2" ahead of "4" by 0.20 logits, the port on one B60 "2" ahead by 0.82, and the port with the
  helpers "4" ahead by 0.29. A served
  request decides its first token inside a speculative decoder's verify window instead, and there the answers
  follow where the experts sit and which kernel computes them. With the same tier of 26 GiB and no helper the two
  arithmetic patterns come out as the reference has them on a fresh start and "2" and "11" after twelve other
  requests; with the helper they are "2" and "11" from the first request. With the engine's window run token by
  token (`MAYA_GLM_WIN_BATCH=0`, `MAYA_GLM_WIN_MULTI=0`) the primes pattern passes again and the window's
  fallback (below) is not needed; on the landed tree the token-by-token window leaves the decode as it is and does
  not save `change-word-problem` with the helpers, and on one B60 the engine starts no drafter, so the setting is not
  the port's default. The link itself carries experts and results: the needle, the code and tool-call
  patterns pass with the helper. Measured: the engine with the helper against the same engine without it, on the
  same tier and placement, teacher-forced on four prompts of 128 positions (the measures of
  `sycl/tests/glm_agreement.py`): a mean KL of 0.223 (0.155 to 0.292 by prompt), the same next token at 86.6 % of
  the positions, and the loss on the true next token the same within its error on all four; the engine beside
  itself: 0 and 100 %. With an MI50 beside each of two B60s, against the same two cards without helpers, on the
  same prompts: a mean KL of 0.167 (0.116 to 0.267 by prompt), the same next token at 87.8 % of the positions, and
  the loss on the true next token the same within its error on all four. That is the distance between the port and
  the HIP build (0.16 to 0.28 nats, 80 to 90 % of the positions): with the helper the experts it owns are computed
  in the HIP build's numerics, on its card.
- The verify window's fallback: with the helper's tier a window's tokens take more scratch slots than a layer has
  (`glm window: ... that window runs again token by token`), in every server run with the helper and in none
  without. The batched window is on for this port because the engine switches it off for AMD builds only.

**One B60 and one MI50: slower on this PC.** A B60 holds 14.1 GiB of experts and an MI50 30.8, 45.8 against the
model's 57.3 GB. The tier that fits the MI50 leaves about a quarter of the experts the B60 lacks on disk, read when
they are routed: by the bench method 51 to 54 disk reads and 230 to 242 ms of a token (seven tenths of it), and 3.1
tokens/s against 5.9 (PCIe x4) and 6.7 (PCIe x8) without the helper - measured before the prompt defaults and the 8 GB
headroom, which took the disk out of a B60's own decode; the prompts read as before. A start says `glm
helper link: started ... over 25.91 GB of shared RAM tier`, the helper names its card (`GPU 0 (AMD Instinct MI60 /
MI50) mapped 25.91 GB of the lead's RAM tier in 0.2 s`).

A HIP card cannot be the other kind of helper (`MAYA_GLM_EXPERT_HELPER=<device>`), which runs inside the
lead's own process. The helper is opt-in (`"mixed_gpus": true` in a configuration, or `--mixed-gpus on`), as it is in
Maya's own builds, and off by default.

**A helper program that ends takes its link with it, and the server starts the engine again.** The request in
flight fails with a clear message ("GLM expert helper link: the helper program ended", HTTP 400) and `/health` keeps
answering. The engine itself starts no replacement: the lead started the program once and keeps the tables of what
it held (`src/core/remote_experts.cpp`), as in Maya's other builds. So the server ends that engine after the
request, and the next request starts it, and with it new helper programs - about 80 seconds on the PC above (the
engine's load and the helpers' registration), which that request waits for, as a first one does. Measured with
`SIGKILL` to the helper while it computed, through the server: two B60s with an MI50 beside each, each helper in
turn, and one B60 with one MI50. In every run the request of the kill failed with that line, `/health` answered
within a second, the next request was answered by the new engine (79 to 87 s), no process of the old engine or of
its helpers was left, and the kernel's log had nothing on a reset or a fault.

**A model too big for the cards together: until 2026-12-06, Maya-M did not start with the helpers.** GLM-5.3-Flash-Maya-M-IQ2_S is
116.0 GB in three files (47.68, 47.82 and 20.50 GB, each with the SHA-256 `maya.py` lists). On the two B60s with an
MI50 beside each, the engine planned its tiers and warmed them - expert pools of 15.85 and 16.25 GB, 40.3 GB of host
tier (19.67 and 20.61 GB: what fits beside the 16 GB headroom), which left about 36 GB of the experts no pool holds on
the disk - and the start ended at the first helper: the server said "the engine exited before it was ready",
the engine's last lines `glm helper link: a discrete helper GPU - its experts go to its VRAM, prompts stream as
before` and `GLM expert helper link: an expert outside the shared RAM tier`. The lead was ready to hand the helper an
expert the host tier did not hold (it reads the file into its stage, `fast_helper_setup` in
`src/core/glm_fast_path.cu`), but the helper program's insert took an expert only from the mapped host tier
(`kInsert` in `src/program/glm_helper_server.cpp`; its replace also took the call's stage). So a linked helper held
no more than its part's host tier, and Maya-M was the first model here with more experts outside the pools (37.5 and
38.8 GB) than that tier held. On XS they all fit: the MI50s own 5862 experts in 29.66 GiB of VRAM, each of them a
second copy of an expert of the host tier. Maya-M on the two B60s alone starts and is slow - 2.0 to 3.7 tokens/s with
50 to 67 % of the routed experts found in the cards' expert cache, and a prompt of about 1450 tokens read in 224 to
265 s token by token, then the only path for it (in batches since 2026-12-06; not measured on the two cards alone). The
numbers and what a change would cost are in the ledger (`bench/results/2026-12-02-arc-pro-b60-sycl/
optimization-ledger.md`, item 28). What changed the next day is the next paragraph, and its measured passage.

**The helper planned first, and four prompt sources (`helper_prompt`).** The helper's planning no longer waits for
the host tier to be pinned. With `helper_prompt` set to `ssd`, `p2p` or `helper` in the configuration (the engine's
`MAYA_GLM_HELPER_PROMPT`; `ram` or nothing is the first behaviour), each lead opens its helper's link with no tier to
map, asks the card for its VRAM (the answer is the free VRAM less 512 MiB), and gives it each layer's next-ranked
experts after the pool's, round-robin over the layers as the tier was filled, until that VRAM is used. The warm
then streams them in through the staging as the pool's experts are, and the host tier is sized for what neither the
pool nor the helper holds - the room a prompt needs when it borrows the pool's tail and for disk reads, about 27
slots a MoE layer, empty after the warm. A prompt takes such an expert as the setting says:

- `ssd`: the pack's bytes, by the reader thread, as any expert no tier holds;
- `p2p`: out of the helper's VRAM, one expert a call - the helper copies into the link's 64 MiB stage, the lead into
  its landing ring (no card-to-card copy exists between the two makers' drivers); the pack's bytes if a fetch fails;
- `helper`: the chunk's rows go to the helper over the prompt exchange and it computes them from its VRAM, each
  expert named by key. On a B60 the exchange is plain memory-file pages the runtime was not told of: the card
  copies to and from them (`pf_out_rows` brings the sum back), at about nine tenths of its rate for pinned memory. A
  chunk is at most `MAYA_GLM_LINK_PF_TOKENS` tokens (32768); a longer one reads those experts from the pack. The
  exchange is 1 GiB of RAM and is made in this mode alone - until now every start with a discrete helper made it and
  nothing read it.

Decode is the same in the four modes: the helper computes its own experts. At an idle boundary a swap that hands a
tier slot's expert to the helper fetches the expert the helper gives up into that slot first, so the tier stays as
large as it was; where the expert going to the helper has no slot of its own, the one leaving it is copied into a
free slot of its layer's tier instead (since 2026-12-06), so that an expert which leaves a helper is not left to
the pack alone - with no free slot the swap is as it was. The helper's line at the stop counts both kinds: "N
outgoing experts kept in RAM, M left to the pack". The three modes refuse an EXL3 pack (its experts are read by other calls than these paths make),
an expert larger than the link's 64 MiB stage (every insert of a planned helper travels through it), and a helper
program built before the change, by name. The prompt exchange needs `MAYA_GLM_LINK_PROMPT` not to be 0.

**Measured: XS with an MI50 beside each B60 (2026-12-06, through the server; a 32K context, two slots).** The
figures are the engine's own lines - the fixed engine's ("The tiers fill in the expert profile's order" below), three
starts of `ram` and `ssd`, five of `p2p`, two of `helper`; under the table the day before's rows (the goal's record
has them all: `facts-table-xs-fix*.txt`, `facts-table-xs-interleave.txt`):

| `helper_prompt` | tier pinned | memory left after the start | decode, 512 tokens | 2K prompt | 8K prompt | needles | known answers |
|---|---|---|---|---|---|---|---|
| `ram` | 35.63 GB (7038 slots) | 17.7 to 18.0 GB | 20.9, 24.9 and 27.8 tok/s | 13 s (12 in the first start) | 20 s (22 in a third) | both | 12 of 15 |
| `ssd` | 5.97 GB (1176 slots) | 47.7 to 47.9 GB | 23.2 and 27.3 tok/s | 27 s | 29 s (30) | both | 12 of 15 |
| `p2p` | 5.97 GB | 47.5 to 47.8 GB | 23.8 to 27.4 tok/s | 13 s | 20 s | both | 12 of 15 in five starts |
| `helper` | 5.97 GB | 45.6 to 45.8 GB | 26.4 and 26.0 tok/s | 7 s | 24 s (25) | both | 12 of 15 in two starts |

The day before's rows, on the engine before the kept expert (with the same warm order as the fix): `ram` 28.0
tokens/s, 13 s, 20 s, 13 of 15; `ssd` 24.4, 27 s, 29 s, 13 of 15; `p2p` 27.9, 13 s, 20 s, 13 of 15; `helper` 26.5,
7 s, 22 s, 13 of 15 (12 in a first start). The prompts and the decodes are level with those rows. The known answers
are not, by one pattern. `count-words` ("14") and `count-fruits` ("6") fail on this batched path in every start on
record; `count-primes-10-to-30` is the third failure in every start of the fixed engine outside `helper` - where the
remainder of 2027 by 7 is instead ("1", in two starts) - and it passed in the day before's four starts and in four
starts of four of the engine from before this line on the same evening, the two engines alternating with the fixed
one (13, 12, 12, 13, 13, 12, 12, 13; the prompts and the decodes level, 23.8 to 27.7 tokens/s on both sides). Its
first token is weakly held, and which experts the processor lane computes in a decode differs with the warm order
("The tiers fill in the expert profile's order" below).

Each helper was asked first and took the experts it took before the change (13.98 and 15.67 GiB of the 31.32 GiB
its card has; 14.00 in `helper`'s second start; 13.99 on the fixed engine), so 29.7 GB of pinned memory is given back. The helper's self-check (`MAYA_GLM_HELPER_CHECK=4`, its limit
`MAYA_GLM_HELPER_CHECK_TOL=1e-2` for this pair of makers' kernels) had every sampled copy sent back over the link
equal to the pack's bytes; the sums within 1.2e-4 and 9.6e-5 of the lead's own. On a 2K prompt the narrow lead's
chunk took 7.8 s in `ram`, 12.9 in `ssd`, 8.0 in `p2p` and 3.3 in `helper` on the fixed engine (7.9, 13.0 - 10.0 of
them waiting on the disk - 8.5 and 3.2 as first measured) - there
the lead streams a tenth of the bytes, its helper's rows being computed on the MI50. Decode is the same work in the
four modes and its rate spreads with the start more than with the mode: thirteen probes from 23.5 to 34.7 tokens/s.

In the day before's starts `ssd` and `p2p` lose none of `ram`'s verdicts and word 12 of its 13 passes alike; on the fixed
engine all four modes pass 12 of 15, the three counting patterns failing outside `helper`. `helper` lost one in a first start
and none in a second - the remainder of 2027 divided by 7, weakly held by this model: 4 in the other modes, 2 in
that start - and words 9 and 10 of the 13 alike; on the fixed engine it lost it in both of its starts ("1"). Sampled twenty times at temperature 1 in that start, 4 came 7 and 8
times in the other modes and not once in `helper`. The cause is measured: the helper program's prompt products are less exact than its decode products -
through the exchange's call the same experts' sums are 1.55 % and 0.47 % from its own decode call's (the decode
call's 1.2e-4 from the lead's) - and that is the integrated helper's prompt call too. The self-check covers that
call now (`MAYA_GLM_HELPER_CHECK_PROMPT_TOL`, 0.1 by default: a fault is a large factor).

**An expert that leaves a helper is kept in RAM (2026-12-06).** The swap named last in the paragraph before the
measurements - the expert going to the helper has no tier slot - is rare by construction: `GlmExpertHelper::swaps`
takes as a candidate an expert of the layer that neither the pool nor the helper holds and that was routed at least
twice, and a tier slot has its tick moved when it is used, so an expert that stays hot keeps its slot and is in the
tier at the boundary: its slot is handed to the expert the helper gives up. Counted in a start with the known-answer
set (the helper's line at the stop): `p2p` 14 + 50 swaps and `helper` 18 + 30, and in each lead 0 outgoing experts
kept by the new path and 0 left to the pack. (Until that count this document said a swap "can leave an expert with
no copy anywhere but the pack (19 to 43 swaps a start)": none of the 112 was of that kind.) To see the path run,
`MAYA_GLM_HELPER_KEEP_TEST=1` (debug, off by default) makes each chosen swap's incoming expert give its tier slot
up before the loop, so every swap takes the new path. With it and `MAYA_GLM_TIER_VERIFY=1`, in a `p2p` start with
the known-answer set: 21 + 49 swaps, 21 + 49 outgoing experts kept in RAM, 0 left to the pack; the device's tables
read back after 1088 and 832 boundaries and held against the host's - no stale entry, no route through one; the
helper's check as before (1.18e-4 and 9.56e-5); 13 of the 15 known answers (the two counting patterns), none lost
from the run before the change, 11 of the 13 word for word its; the 2K prompt in 12.3 s and the 8K prompt in 19.7 s,
the figures of `p2p` without the switch.

**Measured: Maya-M with the same helpers (2026-12-06, through the server).** It starts in every mode now, `ram`
included: an expert the helper takes that has no slot in the tier goes to it through the link's stage, which before
ended the start. Until the afternoon of that day its experts were of types the port's prompt path did not cover
("glm prefill: CUDA0 has no prompt path (not covered: blk.3 experts (types 22/21) ...) - token by token"), so every
mode read a prompt a token at a time, at about the decode's pace: the setting changed what the start pins, not a
prompt's time. The rows are the token path's, kept as what the batched path is measured against ("Maya-M's prompts
read in batches" below).

| `helper_prompt` | tier pinned | memory left after the start | decode, 256 tokens | 2K prompt | 8K prompt | needles |
|---|---|---|---|---|---|---|
| `ram` | 40.33 GB (4956 slots) | 15.2 GB | 17.1 tok/s | 139 s | not run | found |
| `ssd` | 8.59 GB (1045 slots) | 47.3 GB | 17.0 tok/s | 127 s | 522 s | both |
| `p2p` | 8.59 GB | 47.1 GB | 17.2 tok/s | 126 s | 509 s | both |
| `helper` | 8.59 GB | 44.9 GB | 15.1 tok/s | 128 s | 506 s | both |

In the three modes each MI50 holds 3882 and 3817 experts (31.31 GiB of its card's 31.32 GiB), a pool and its helper
cover a whole part of the model, and the tier is the room a prompt needs: every expert is in a pool, on a helper or
in the tier, 31.7 GB less is pinned than in `ram`, and nothing is read from the disk - the engine prints its "disk
misses stream to the GPU behind their reads" line once a process, at the first such read, and the line is in both
`ram` runs' logs (each at its first request) and in none of the six runs of the other modes. In `ram` the helpers take 3878 and 3895 of the
4330 and 4412 experts no main pool slot holds and the tier's 4956 slots cannot hold a copy of those and the rest:
up to 452 and 517 experts stay on the disk there. The self-check passes in each start (the decode call
within 2.44e-4 of the lead's at worst; every copy sent back over the link equal to the pack's bytes), and in `helper`
its prompt call is 0.29 % and 0.59 % from the helper's own decode call. The decode column is one request in each
start (a story, the first); a second start of each mode did not repeat `helper`'s 15.1: a counting text decoded at
24.7 to 25.6 tokens/s in the three modes and at 20.0 in `ram`, a story after it at 17.9 to 18.2 against 12.5. The
numbers are the ledger's, item 29.

**Maya-M's prompts read in batches (2026-12-06).** The port's MMQ kernel decodes IQ3_S since that day - the type
of Maya-M's down matrices; its gate and up matrices are IQ2_S, which it read already - so no mode prints the "has
no prompt path" line, and every prompt is read in chunks. Measured through the server, three requests a mode (the engine's
own lines) - first that afternoon, then again in the evening with the tiers in the expert profile's order ("The
tiers fill in the expert profile's order" below), and these are that engine's; as first measured, with the tiers in
identifier order: `ram` 35.6 s, 42 s, 46 s, 10.9 tokens/s; `ssd` 28.0 s, 74 s, 75 s, 16.0; `p2p` 9.9 s, 24 s, 32 s,
17.6; `helper` 2.3 s, 8 s, 27 s, 17.3:

| `helper_prompt` | 35 tokens | 2K prompt | 8K prompt | decode, 256 tokens | needles | memory left after the start |
|---|---|---|---|---|---|---|
| `ram` | 22 s | 40 s (51 tok/s) | 44 s (185 tok/s) | 13.5 tok/s | both | 14.2 GB |
| `ssd` | 27 s | 74 s (28 tok/s) | 75 s (109 tok/s) | 18.5 tok/s | both | 39.2 GB |
| `p2p` | 10 s | 24 s (85 tok/s) | 33 s (247 tok/s) | 19.1 tok/s | both | 39.1 GB |
| `helper` | 3 s | 9 s (226 tok/s) | 28 s (291 tok/s) | 18.0 tok/s | both | 36.6 GB |

Against the token path's 125 to 139 s for 2K tokens and 505 to 522 s for 8K: 3 to 19 times faster. **A short prompt
is slower in three of the four modes.** A batched prompt is bound by the experts it stages, and a prompt of any
length routes nearly every expert: on one card 31 to 35 GB go over the bus for a 2K or an 8K prompt alike in `ram`,
`ssd` and `p2p` - in `ram` 17 to 18 GB of helper-owned experts out of the tier and 14 to 16 GB of the experts that
fit nowhere, from the disk; in `ssd` 29 to 30 GB of a helper's experts from the pack; the same count in `p2p`, where
the line's bucket counts the link's stage too - and 3 to 4 GB in `helper`, where the helper computes its own
experts' rows. So the 35 tokens the token path read in 3 s take 22 s in `ram` (the default), 27 s in `ssd` and 10 s
in `p2p`, and 3 s in `helper` (36 s, 28 s and 10 s, and 2.3 s before the fix). For Maya-M beside the helpers `helper`
is the setting for every length of prompt; for chat-sized prompts in the other three, `--prefill 0` reads them
token by token as before, at about 16 tokens/s. The `ram` start's one decode read 13.5 tokens/s against 18.0 to
19.1 in the other three (one request in each, the first of its start: not told apart from the spread between
starts). The helper's check passes in each start (9.55e-5 and 3.75e-4 in `ram`; 9.72e-5 and 1.16e-5 in the others).
On the fifteen known-answer patterns, in `p2p` on both sides, the fixed engine gives what this tree gave before the
fix in two comparisons: 11 of 15 against the engine from before this line reading token by token, the same eleven word
for word, `count-primes-10-to-30` lost; the other passes 12 and fails three of its own (a remainder, a word problem
and a fruit count).

**Maya-L's prompts read in batches (2026-12-13).** The port's MMQ kernel decodes IQ4_XS and Q5_K since that day - the
types of Maya-L's down matrices, on 34 and 8 layers; its gate and up matrices are IQ3_S, read since 2026-12-06 - so
Maya-L (GLM-5.3-Flash Maya-L, IQ3_S, 156 GB; 12,096 experts of 134 GiB, each with 2.2 times the bytes of one of
Maya-M's) takes the batched path too. Measured through the server on two B60s with an MI50 beside each, `helper`,
and `MAYA_GLM_RAM_HEADROOM_GB=8` (at 16 GB of headroom 250 experts fall outside every tier and four requests decode
at 9.9 tokens/s): a 525-token prompt in 13.6 s, a 2K prompt in 18.4 s (112 tokens/s) and an 8K prompt in 37.7 s
(218 tokens/s), against 55 s and 197 s token by token (an 8K prompt was not read token by token); one request decodes
at 11.0 tokens/s and four together at 21.0 (Maya-M: 25.4 and 40.8). An answer starts slowly after a batched prompt,
2.8 tokens/s over its first 36 tokens. The numbers are the ledger's, item 41.

**The tiers fill in the expert profile's order (a defect of 2026-12-06, found and fixed the same evening).** At a
start the warm-up fills VRAM with the experts a profile ranks first (`--expert-profile`; the setup passes its
shipped one to every model), the pack's `expert_prior.txt` without one, identifier order without either. When that
order moved into a function of its own for the helper's planning, the two lines that put the profile's pairs first
did not come along: for a day every start with a profile warmed its tiers in identifier order - as many experts in
VRAM as before, but not the most-routed ones - and no line said so. The tables above were first measured that way.
What gave it away was the decode on two B60s without helpers, four to seven per cent under the engine of the day
before in Maya's bench (15.7 and 15.4 tokens/s against 16.4 and 16.6, the two engines interleaved in one session):
the engines' own lines showed 71 against 81 per cent of the routed experts found in VRAM on the first decode after a
prompt. With the two lines back the same comparison reads 16.9 and 17.0 against 16.0 and 17.0, and the engine's
counters from token to token - experts found in VRAM, fetched from RAM, promoted, taken by the processor lane - are
the engine from before the defect's, counter for counter - with the order wrong the processor lane took 103 of a
token's experts against 66, in 52.7 against 36.7 ms. The host's products are not the GPU kernel's, so a token's numbers
depend on which experts the warm-up put in VRAM, and an answer the model holds weakly can come out otherwise from one
order to the next: on XS in `p2p` with the two helpers, on the evening of the fix, the engine from before this line
passed `count-primes-10-to-30` in four starts of four and the fixed one in none of four, the two alternating
(`count-words` and `count-fruits` fail on both). Since the fix the engine says at its warm-up which order
its tiers filled in (`glm fast: CUDA0 the tiers fill in the expert profile's order`), and `sycl/tests/cold_starts.py`
fails a start whose engine loaded a profile and filled them in any other order.

## Several conversations at once

`--parallel N` at the setup (`./setup.sh --setup --backend sycl --parallel 2`), or in the installed config's
`"args"`: the engine keeps N sequence states and decodes up to N conversations in one batched step on a card, and
Maya's server gives each request a conversation of its own (`total_slots` is N; a request too many waits for a free
place). The port's engine has had Maya's several-conversation scheduler since its first build; until 2026-12-05 the
setup refused the flag. Measured on 2026-12-05 through Maya's server with GLM-5.3-Flash Maya-XS-IQ1_S, the port's
settings for a prompt on and a context of 32768 tokens; the method and every row are in the bench record
([bench/results/2026-12-02-arc-pro-b60-sycl](../bench/results/2026-12-02-arc-pro-b60-sycl/README.md), "Several
conversations at once").

**How fast** on the B60 on PCIe x8 (256 tokens for each conversation, the same prompt; tokens/s):

| conversations answering | a conversation | in all |
|---|---|---|
| 1 | 13.5 to 17.3 | 13.5 to 17.3 |
| 2 | 8.7 to 9.8 | 17.5 to 19.5 |
| 4 | 4.8 to 5.4 | 19.1 to 21.6 |

One conversation at a time on the engine without the flag: 14.0 and 17.0 by the server's own lines, the same prompt.

**What a conversation costs.** Its state's room, taken from the expert cache: 2897 expert slots on the card with one
state, 2749 with two and 2513 with four (the pool 14.70, 13.95 and 12.76 GB), that is about 0.3 to 0.5 GB a
conversation at 32768 tokens. The 2 GiB of the reserve stay free as with one conversation.

**Checked.** Four and six concurrent requests on `--parallel 2` and four on `--parallel 4` answer right, with the
engine's process the same before and after; a stream left after its first chunks does not disturb the conversation
beside it; Maya's own isolation check over the server (`tools/ds4/concurrent_check.py`, four clients, two rounds, two
turns) exits 0: "8 of 8 ok, 0 leaked another client's code, 0 missed their own, 0 failed".

**Answers**, the processor lane on. Arithmetic is answered right and no conversation sees another's. An answer the
model holds weakly can differ from the one-conversation engine's: of six prompts that ask for text, three (a list of
primes, a word count, a product) were answered identically in four runs - the one-conversation engine, the same
engine in a second run (`MAYA_GLM_NO_MTP=1`, which changes nothing on one card: both engines' own lines say they
load no drafter's block, `mtp=0`), the several-conversation engine with each prompt alone, and the six in pairs on
it - and three (a Python function, why the sky is blue, three translations) by no two alike. That is the behaviour
Maya's other builds show too ([SETTINGS.md](SETTINGS.md), "Repeatable answers"): with the lane on an expert of the
RAM tier is computed on the processor or fetched over the link to the card by where it sits, and the two round
differently; the several-conversation engine's expert pool is the smaller (2749 slots against 2897), and which
experts sit where moves with what has run before.

**With the processor lane off** (`MAYA_GLM_CPU_LANE=0`) both engines answered all six alike: the one-conversation
engine, the several-conversation engine with each prompt alone, and the six in pairs on it. So a step of several
conversations moves no answer by itself; what moved them is the lane. The price is the lane's share of the decode: on
the three long answers 11.4 to 11.9 tokens/s with the lane on against 5.2 to 6.2 with it off (the one-conversation
engine's own lines; every expert of the RAM tier then comes over the link, 149 against 22 fetches a token).

**A prompt being read stops the other conversations** until it is read: 10 s for a prompt of 4045 tokens, 19 s for
11,593 on the x8 card, and the long prompt's answer is the same beside two conversations as alone.
`MAYA_GLM_PREFILL_INTERLEAVE` runs on the port but does not shorten the pause as the port is. In its default form a
piece is a whole chunk of the uncut read, and on the port the uncut read is one chunk, so nothing changes. With
`,cut` every piece is a call of its own, and every call of the port's prompt path moves about 22 GB of experts over
the link whatever it reads: the prompt of 11,593 tokens took 19 s read whole, 27 s in two pieces of at most 8192
tokens (the longest pause 17.7 s) and 172 s in 46 pieces of 256 (the longest pause 11.6 s, the other conversations
decoding at about half their speed the while).

**DeepSeek** takes the flag as well. On the B60 on PCIe x4 with `--parallel 2`, four concurrent requests answer
right and Maya's isolation check (two clients, two rounds, two turns) exits 0: "4 of 4 ok, 0 leaked another
client's code, 0 missed their own, 0 failed". One conversation decodes at 7.85 tokens/s and two at 13.4 in all
(8.3 and 6.7); the engine's line: "2 conversations at once, each its own rings and KV (0.07 GB more VRAM for the
other 1, from the experts' room)".

**Two B60s** by a layer split (`--gpus 0,1`) take the flag too: with `--parallel 2` four concurrent requests answer
right, and a conversation decodes at 8.7 to 11.4 tokens/s while two run (17.1 and 22.4 tokens/s in all) against
14.5 and 19.1 for one alone. On a split a token of each conversation goes through the two cards one behind the
other, as in Maya's other builds without `MAYA_GLM_SPLIT_ROWS` (the engine's line: "the pipelined decode: a token
costs the slower part"), so the two share what the pair gives rather than adding to it; the rows of several
conversations through a split (`MAYA_GLM_SPLIT_ROWS`) gain little over it (2026-12-10, Maya-M with an MI50 helper
beside each card). On the engine's own bench at two, three and four sequences, `4` with `MAYA_GLM_EVEN_GROUPS=1`
(two groups in flight) gives 33.3, 34.7 and 34.1 tokens/s against 31.7, 33.8 and 32.7 token by token, and `4`
alone, one group of all, 24.3, 27.3 and 26.7. Through the server, four requests answer 6 % faster together after
2K prompts (28.7 against 27.0 tokens/s in two pipelined runs), three requests 1.4 to 6.0 %, and two requests and a
lone one gain nothing clear. Each row keeps its own experts and its wait for them: its experts still go to the
helper in one call a MoE layer (the engine's one call for several tokens, `MAYA_GLM_LINK_MULTI`, is for a verify
window of one conversation and needs an integrated helper), and the rows take an expert slot on each card. With the same experts in video memory the step and the token-by-token decode gave the
same tokens on three of the engine's four bench prompts for 256 tokens, and on the fourth to its 47th token: one
near-tie in 1,024. Both several-sequence paths part from the single-sequence path at one pool of the experts (eight
of 33 starts at four sequences, four on each path), and the token-by-token decode once more at two sequences. Each
state is 0.25 to 0.26 GB on a card
at 32768 tokens.

**A group's rows go to the helper in one call a MoE layer** (`MAYA_GLM_GROUP_EXPERTS=1 MAYA_GLM_ROWS_MULTI=1`,
both off by default, and `MAYA_GLM_HELPER_WIN=1` set for a discrete helper; 2026-12-11): each row keeps its own
plan, so its answer is the call a row's bit for bit. On the engine's bench at four requests (two groups of two
rows) 35.7 tokens/s against 34.0 with the group call off, 35.1 with the MI50s not kept busy between calls, and at
three requests 34.7 against 33.1; a lone request is unchanged, one row having nothing to batch. Through the server
after 2K prompts, with `MAYA_GLM_PROMOTE` at its default 8, one to four requests answer at 19.7, 25.0, 27.5 and
29.6 tokens/s in all; with `MAYA_GLM_PROMOTE=0`, at 20.9, 26.1, 28.5 and 30.2 (and 21.6, 25.9, 28.1 and 29.4
after 8K prompts), against 20.2, 24.9, 27.0 and 28.7 at 2K (21.5, 24.9, 26.4 and 27.7 at 8K) on 2026-12-10. The
difference between `MAYA_GLM_PROMOTE=8` and `0` on repeated short-answer 2K rounds is the borrowed tail's churn:
each prompt borrows ~2.77 GB of the expert pool per card, `MAYA_GLM_PROMOTE_FILL` refills those slots during decode
and the next round's `lend_tail` parks them back to RAM over card 0's PCIe x4 link (~0.8 to 1.1 s on the first
prompt of a round and 2 to 5 % on short decode), whereas on uninterrupted decode adaptation on is 3 to 5 % faster
(32.4 against 30.7 tokens/s at 512x2 and 30.0 against 29.0 at 2048x2 on the engine's bench). What the group call
cannot give: the MI50 reads its experts no faster with two rows in flight (221 GB/s against 233 to 241 for a call a
row), the limit being the dequantising kernel itself; and with two groups in flight a stage takes 56 ms for 41 ms
of a card's work, the rest the host thread's handing of both groups.

**Each part's layers handed from a thread of its own** (`MAYA_GLM_ROWS_ENQUEUE_PAR=1`, off by default as the rows
are; Maya's engine, measured on the port; 2026-12-11): with two groups of rows in flight the host thread handed
the first part of group A, then A's later part, then B's first and B's later: a stage took 56 ms for 41 ms of a
card's work, and the ceiling with the 15 ms of handing removed was two rows per 41 ms, 48.8 tokens/s. A worker
thread now hands every later part, starting when the first part's handing is over. Each card still gets its
launches from one thread in one order, a token is read only once the last part has handed its layers and
written it, and the tokens are the same: the four streams and the solo run of the bench, 256 of 256 each. The
engine's bench (512-token prompts, tokens/s over all requests): four requests in two groups of two rows 35.8 ->
48.6, two in two of one row 30.7 -> 42.5, three 34.7 -> 37.6 as two groups and -> 45.9 as three of one row
(`MAYA_GLM_EVEN_GROUPS=2`). Through the server, `MAYA_GLM_PROMOTE` at its default: after 2K prompts one to four
requests answer at 21.0, 31.8, 33.5 and 38.1 tokens/s in all (25.0, 27.5 and 29.6 at two to four with the group call
alone), after 8K at 21.1, 29.6, 33.6 and 36.2 (G022 with `MAYA_GLM_PROMOTE=0`: 21.6, 25.9, 28.1 and
29.4). What the step is now: the time G022's profile gave a card's own work on the rows - one row per 23 to
24 ms of a card at two requests and at four in four groups of one row, two rows per 41 ms at four in two groups
- so the host's handing no longer adds to it. Measured and left out on this split: the NextN windows with
drafting (`MAYA_GLM_MULTI_MTP`: 39.7 against 48.8 tokens/s at four requests on the parallel enqueue, 36.9
against 36.0 without it; through the server 25.4, 28.3, 31.9 against 31.5, 31.0, 36.8 at two to four requests),
`MAYA_GLM_GU22_TUNED` on the MI50 (48.8, 48.7, 46.9 against 45.6, 48.3, 46.7: no difference the bench
resolves), `MAYA_GLM_WIN_ONCE` (0.47 to 0.94 of the production window call's speed in the expert bench), the CPU
lane at 2 threads a part instead of 7 (40.5 against 46.9 to 48.8), four requests in four groups of one row
(41.3 against 46.9 to 48.8), and - before the parallel enqueue - `MAYA_GLM_ROWS_ATTN`, `MAYA_GLM_ROWS_SMALL` and
`MAYA_GLM_ROWS_BATCH` together (25.0 against 35.7).

**The MI50's expert kernels are bound by their arithmetic, not by its memory** (2026-12-11,
`hip_expert_kernel_bench --sweep` on gfx906): each of the five production shapes the bench times dequantises
1.0 to 1.2 T weights a second whatever its bits a weight - IQ2_XXS gate/up (2.06 bits) 134M weights in 
112.6 us, IQ3_S gate/up (3.44 bits) 134M in 133.2 us, IQ2_S down (2.56 bits) 67M in 65.0 us, IQ2_XS
down (2.38 bits) 67M in 61.8 us, IQ3_XXS down (3.25 bits) 67M in 60.8 us - at 307 to
433 GB/s of the card's 1 TB/s. A faster helper needs fewer instructions a weight, not more
bandwidth. Of the bench's variants one is faster on this card: IQ3_XXS down with the grid in local memory and
direct loads, 64.6 -> 60.0 us in the first run of the bench and 64.7 -> 60.8 us in its
last for eight experts (the time down 6 to 7 percent), bit-identical, now what the HIP build
dispatches for those rows on gfx906 (the down rows of 34 of Maya-M's 42 MoE layers; `MAYA_HIP_EXPERTS_LEGACY=1`
turns every tuned dispatch off). The other side of the link got faster the same day: a batched group's routed
experts on the card run the port's own kernels (`native/moe_experts.cpp`'s `win_*`), 1.56 to 2.24 against
the twin's time at 2 to 8 rows and the same bits (`moe_parity`).
**The setup's list of contexts** does not change with `--parallel` for GLM-5.3-Flash Maya-XS: 8K, 32K (recommended),
64K and 128K tokens, as for one conversation. (The list that narrows with the number of conversations is Maya's rule
for the GLM-5.3 (744B) quants, which count a conversation's cache at 1.96 GB for 32768 tokens: on one 24 GB card up
to 64K for one conversation, 32K for two, 8K for four.) The port's engine takes each state's room out of the expert
pool itself, 0.49 GB for the first conversation at 32768 tokens and 0.3 to 0.5 GB for each more, and ran four
conversations at 32768 tokens; no longer context with several conversations was measured.

**Not with `--parallel`:** an AMD card as the expert helper and mixed GPUs, as in Maya's other builds (the server
refuses them together).

## Limits

- Linux only, on the `xe` driver; compiled for the Arc Pro B60.
- GLM-5.3-Flash and DeepSeek-V4.1-Flash-1017 only.
- With several conversations at once (`--parallel`, "Several conversations at once" above): with the processor lane
  on, an answer the model holds weakly can differ from the one-conversation engine's, as between two starts of one
  engine (with the lane off, `MAYA_GLM_CPU_LANE=0`, both engines answered six such prompts alike, at about half the
  decode speed); and a prompt being read stops the other conversations until it is read (10 s for 4045 tokens, 19 s
  for 11,593 on the x8 card) - `MAYA_GLM_PREFILL_INTERLEAVE` does not shorten that on this port as it is.
- The targets of the work are not reached on this PC: a prompt at 23 to 137 % of 400 tokens/s on one B60 (with the
  attention on the matrix units, `MAYA_SYCL_ATTN_XMX=1`, and the staging ring of this tree: on the x8 card 59 % of 2K
  tokens and 137 % of 8K, on the x4 card 23 % and 80 %; with the copy lane, maya's BF16 route and the recurrence too: 57 %
  and 140 %, 23 % and 82 %), a
  decode at 45 % of 20 tokens/s on one B60 and at a third of 45 on two, three quarters of 45 with an MI50 beside each
  ("Measured against the targets" above). On the x4 card the prompt is its bytes over the link: measured apart, the
  copy lane carries 2.18 GB/s there (6.98 on the x8 card), and a warm 8K prompt copies about 9,470 experts, so the
  link is busy nine tenths of that card's prompt and its 327 tokens/s is within about a tenth of what the link
  allows.
- With the prompt read in batches a first token that this model holds weakly can come out otherwise than the
  reference's: on one B60 in six of ten starts, on two B60s in three of six, with the MI50 helpers in every start so far. A prompt
  read token by token (`--prefill 0`) follows the reference's first tokens and reads at 8 to 10 tokens/s ("What runs"
  above).
- Maya-M's short prompts beside the helpers are slower read in batches than token by token in three of the four
  prompt sources: 35 tokens take 36 s in `ram` (the default), 28 s in `ssd` and 10 s in `p2p`, against 3 s token by
  token, because a prompt of any length stages nearly every expert's weights; in `helper` 2.3 s. Its long prompts
  are 3 to 19 times faster in batches (a 2K prompt in 8 to 74 s, an 8K prompt in 27 to 75 s: "Maya-M's prompts read
  in batches" above). `ram` still reads at a route, and in its prompts, the experts that fit neither its helpers nor
  its tier; `ssd` reads a helper's experts from the pack in a prompt; `p2p` and `helper` read none. On the two B60s
  alone it decodes at 2.0 to 3.7 tokens/s ("A model too big for the cards together").
- `helper` (`helper_prompt`) computes a prompt's helper-owned rows with the helper program's prompt products, which
  are not its decode products: on XS, where the MI50's prompt call is up to 1.55 % from its own decode call's, an
  answer this model holds weakly moved - one of the fifteen known-answer patterns lost in one start and none in
  another, and sampled twenty times at temperature 1 its right answer came not once in that start against 7 and 8
  times in the other modes. The integrated helper's prompt call is the same code.
- `ssd` (`helper_prompt`) reads a helper's experts from the pack while a prompt runs: on XS a 2K prompt takes 27 s
  against 13 in `ram` and `p2p` (10.0 and 9.6 s of the two leads' time waited on the disk), an 8K prompt 29 s
  against 20.
- Not ported yet: the grouped gate-and-up product of the expert MMQ kernels, EXL3's multi-token expert kernels, and the
  tensor-core paths other than the prompt's attention (`sycl/README.md`, "Ported so far").

## The earlier route: Maya's GGUFs on llama.cpp's SYCL backend

Maya's own Intel backends - `--backend intel` (a preview: Inkling 2 Mini, and GLM-5.3-Flash Maya-XS as an
experiment) and `--backend sycl`, this page (GLM-5.3-Flash and DeepSeek-V4.1-Flash on an Arc Pro B60) - do not
cover every model: Maya's DeepSeek GGUFs run on another Intel Arc card outside Maya, through llama.cpp's SYCL
backend ([#37](https://github.com/mw00/project-maya/issues/37)). What follows is what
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
