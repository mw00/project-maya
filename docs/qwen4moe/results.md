<!-- Project Maya - qwen4moe -->

# qwen4moe decode on NVIDIA: profile, and what each step buys

Lane `cudadec`. Machine: one V100-PCIE-32GB (sm_70), nvcc 12.4, UD-IQ1_S (8,553 MiB of weights), one token a step.
Every number below is a measurement of this tree on that card; the command that made it is given with it.

## 0. Where the lane stands

| step | decode tok/s | ms/token | prompt tok/s | how |
| --- | ---: | ---: | ---: | --- |
| v1.2.0 as released (lead's figure) | 12.6 | 79.4 | 36 | canonical kernels for the MoE, attention, HC, head and the GEMMs |
| this tree, canonical paths (`--repeatable`) | 22.1 - 22.4 | 44.6 - 45.3 | 113 - 120 | every family wired, fast paths off |
| this tree, default paths (`--fast`) | 37.5 - 38.4 | 26.1 - 26.7 | 108 - 118 | the fast GEMV set of `q4_dev_forward.h` |
| this tree, `--fast`, 2,700-token prompt, 500 out, q8 KV | 37.83 | 26.43 | 126.1 | the same, with the context filled |
| the same, measured again in this run, two runs | 38.64 / 38.66 | 25.86 - 25.88 | 125.6 - 125.9 | the baseline of section 7's A/B |
| the same, the Gated DeltaNet on the exact fast GEMV (default) | **42.05 / 42.10** | **23.75 - 23.78** | 125.3 - 125.8 | `gpu/q4k_gemvx.h`: FP32 decode, FP32 x, the fast family's split |
| the same at f32 KV | 36.34 | 27.52 | 124.7 | the page type buys 1.1 ms at 2.7K |
| this tree, `--fast` + the GDN class (`MAYA_Q4_GPU_FAST=1023`) | 46.8 | 21.4 | 138.4 | **rejected**: it fails the multilingual golden (section 3) |

The owner's target is 100 tok/s (10 ms/token). This tree is at 42.1 tok/s with the context filled and q8 KV, so 3.3x
on v1.2.0, with 13.8 ms/token still to find. Section 2 measures where the 26.4 ms were; section 4 says which of them
the Inkling 2 Mini engine already solved and with what gain; section 7 is what changed after section 2 was written and
why it is 2.1 ms of them.

One result of this lane sits outside the speed work and comes first in importance: the goldens pass only with an f32 KV
cache. The engine's default page type is f16 and at f16 the chat golden flips one token above the 0.05 margin (worst
logits row rel 4.1e-2, KL max 9.4e-3); at q8 all three goldens fail (rel 1.1e-1..1.8e-1, KL max up to 2.1e-1) and the
canonical path gives the same numbers to the digit. Section 5 has the table and the three places to look.

## 1. The profiler

`Q4_PROF=1` (`gpu/q4g_backend.cu`) times every launch with a pair of CUDA events and prints the families slowest first
in whole microseconds; the intervals are read where the host waits anyway, and a profiled run turns the CUDA graphs off
(an event inside a replayed graph is a node, not a time; `q4_dev_backend.cpp` clears `graphs_` when `Q4_PROF` is set).
The counters run from the backend's creation, so one run's total is the prompt's and the decoded tokens' together; the
prompt is removed by taking two runs over the same prompt with 100 and with 400 decoded tokens and subtracting:

    Q4_PROF=1 ./build-cu/q4_real_gpu MODEL bench/speed/p3k.q4o --kv q8 --fast --speed-only --decode 100
    Q4_PROF=1 ./build-cu/q4_real_gpu MODEL bench/speed/p3k.q4o --kv q8 --fast --speed-only --decode 400

A profiled run is slower than a clean one (the two events of every launch are on the queue): 31.87 ms/token against
26.43 for the same run without `Q4_PROF`. The intervals themselves are what the kernels took.

## 2. Where the time goes (after the wiring, default paths)

One decoded token, GPU time per family, 2,700-token prompt, q8 KV, the subtraction above:

| family | 3K context ms/token | 65-token context ms/token | launches/token | us/launch |
| --- | ---: | ---: | ---: | ---: |
| mm.gdn (Gated DeltaNet projections, canonical GEMV) | 7.27 | 7.27 | 90 | 81 |
| norm | 2.14 | 2.13 | 83 | 26 |
| hc (hyper-connections, elementwise) | 1.88 | 1.90 | 161 | 12 |
| attn (10 layers) | 1.80 | 1.72 | 10 | 180 |
| moe.up (8 routed experts, gate+up+SwigLU) | 1.67 | 1.66 | 40 | 42 |
| mm.router (router + shared gate) | 1.41 | 1.40 | 80 | 18 |
| mm.shexp (shared expert) | 1.37 | 1.38 | 120 | 11 |
| mm.hc (hyper-connection projections) | 1.30 | 1.31 | 81 | 16 |
| moe.down (8 routed experts) | 1.11 | 1.11 | 40 | 28 |
| mm.attn (q, k, v, o) | 0.91 | 0.91 | 40 | 23 |
| router (softmax, groups, top-k, renormalise) | 0.77 | 0.78 | 40 | 19 |
| gdn.scan | 0.70 | 0.70 | 30 | 23 |
| qsa (indexer pool + select) | 0.63 | 0.53 | 20 | 32 |
| mm.head (248,320-row vocabulary GEMV) | 0.59 | 0.59 | 1 | 590 |
| mm.qsa | 0.36 | 0.36 | 20 | 18 |
| gdn.out / gdn.prep / gdn.conv | 0.89 | 0.90 | 90 | 10 |
| attn_prep | 0.22 | 0.22 | 10 | 22 |
| elem, ple, mm.ple, fb | 0.42 | 0.42 | 46 | - |
| **sum** | **25.44** | **25.31** | **1002** | |

The same procedure against a chat.q4o prompt instead of p3k.q4o gives the second column, and it is the whole point of
the table: 25.44 ms against 25.31 ms, so the 2,700-token context costs 0.13 ms a token, and `attn` is 1.80 against
1.72. Wall clock of the clean run: **26.43 ms/token** (37.83 tok/s) at 3K, prompt 126.1 tok/s. After section 7 (the
Gated DeltaNet on the exact fast GEMV) the `mm.gdn` row of this table is **4.87 ms** at 3K against 7.32 here and the
sum is 23.0 ms a token, which is the 23.78 ms of wall clock.

What the table says:

- The context does not cost anything yet: 25.44 ms at 3K against 25.31 at 65 tokens. `attn` is 1.80 ms against 1.72, so
  the chunked (split-K) attention body is already insensitive to the context length; nothing is left to win there.
- The host round trip is gone: the router and its top-k run on the device, the expert ids stay there, and a decode
  step is one captured graph (the only host selection left is `f_.host_sel`, the profile and the drive tier).
- The routed experts are **not** the first cost any more (2.78 ms of 25.4): the fused two-pass fast GEMV of
  `q4k_gemvf.h` and the device router already carry them.
- The time is in the many small dense GEMVs and in the elementwise/reduction kernels: 1,002 launches per token, 161 of
  them `hc` at 12 us and 83 `norm` at 26 us. The head (508 M of the file's weights, 413 MB read per token) runs at
  700 GB/s in one launch and is 0.59 ms; the Gated DeltaNet's 90 projections read 570 MB and take 7.27 ms, 78 GB/s.
  Same arithmetic, one tenth the efficiency, because every one of those matrices is 2-14 MB and the kernels are
  latency-bound, not bandwidth-bound.

The largest single item, `mm.gdn`, is the one class whose fast GEMV the golden gate refuses, so it is not a kernel
problem that can be solved inside the fast path as it stands (section 3).

## 3. The Gated DeltaNet projections on the fast GEMV: measured, and refused

`q4fast_gdn` (bit 3) is not in the default mask. The per-class A/B, three runs each, 2,700-token prompt, 200 tokens
out, graphs on, no profiler:

| mask | decode ms/token | decode tok/s | prompt tok/s |
| --- | ---: | ---: | ---: |
| 1015 (the default: every class but gdn) | 26.10 / 26.11 / 26.19 | 38.3 | 125.5 |
| 1023 (default + gdn, gdn at prec 2) | 21.37 / 21.35 / 21.42 | 46.8 | 138.4 |

The class is worth 18 % of the decode and 10 % of the prompt, and it is the largest single item of the table. It does
not pass the gate: with every other class fast and the GDN's products on the fast GEMV, the multilingual golden adds
one top-1 flip above the 0.05 margin, a KL max of 7.733e-3 (gate 1e-2, so it passes) and a worst logits row rel of
1.237e-1 against 9.015e-5 with them canonical. A gated delta net carries each step's rounding of its own inputs into
the next step's state, so the error compounds where a plain projection's does not; the leave-one-out over the ten
classes points at bit 3 alone (removing any other class leaves the flip in place). Those figures are the ones the
comment in `q4_dev_forward.h` records for this gate; the timing A/B above is this lane's. `--repeatable` keeps the
canonical path for every class, so the reproducible run is unaffected.

## 4. The Inkling 2 Mini technique table

Read from `docs/INKLING2.md` (its section 8 is the resident token path of the one-card model) and from
`git log --oneline -- src/ik2`. The gains are ik2's own, on its model; the qwen4moe column says only whether the
technique is here.

| ik2 technique | gain on ik2 | qwen4moe has it? |
| --- | --- | --- |
| Launches fused per token (q/k/v one launch, three norms one, the bucket/prefix/count pass one) | 1,404 → 781 → 757 launches a token | **no**: 1,002 launches a token (section 2) |
| Routing on the device, expert blocks found through a device pointer table, no host round trip | needed before a step can be captured at all | yes: `q4g_router`, `q4k_moe.h`; `host_sel` only for the profile and the drive tier |
| One CUDA graph a token | a captured step, no per-launch gap | yes; here 26.43 ms of wall clock against 25.44 ms of GPU time, so the gaps between launches are not the gap |
| Tensor-core attention straight from the cache (`attn_decode_mma`), no shared memory | 111.9 → 124.8 tok/s (RTX 3090, FP8 cache, 47 deep) | **no**: `q4k_attn.h` is a split-K SIMT kernel, 1.78 ms for 10 layers (context-insensitive, so it is not the first item) |
| Tensor-core experts straight from the blocks (`experts_gate_up_swiglu_mma`), 8 warps a row stride | 100 → 118 tok/s; 745 GB/s read | **no**: `q4k_gemvf.h` is a two-pass SIMT fast GEMV, 2.85 ms for the two passes |
| Sampling candidates taken on the device (`cand_topk`) | a thousand logits a token instead of the whole vocabulary | **no**: the head's logits come back whole (`mm.head` 0.59 ms plus the copy) |
| FP8 KV cache | 84 → 91 tok/s at 65,536 deep | yes in kind: q8 KV pages (`--kv q8`), the same effect on the cache's bytes |
| A short prompt's experts read by groups, an expert's blocks once for up to 8 of its tokens | 12 new tokens 56 ms (were 118) | yes in kind: the prompt path's slot kernels (`q4k_moe_up_slots`), not measured separately here |
| Middle layers kept in VRAM | (loop transformer only) | **not to port**: Qwen4 is not a loop transformer; hot experts decide what stays on the card |

## 5. Goldens

`q4_real_gpu` against the CPU reference (the FP32 reference; `MAYA_Q4_CPU_LANE=off` is set by the harness), one token
per step, the three real-file goldens, bars: no next-token flip above a 0.05 logit margin, KL max <= 1e-2.

    ./build-cu/q4_real_gpu MODEL tests/qwen4moe/real_oracle/chat.q4o --threads 32 --kv q8 \
        --ref bench/speed/refq8-chat.bin --decode 64 --fast

| golden | paths | KV | differ above 0.05 | worst row rel | KL mean / max | result |
| --- | --- | --- | ---: | ---: | ---: | --- |
| chat (65 positions) | `--fast` | q8 | 1 | 1.801e-01 | 1.094e-02 / 2.121e-01 | FAIL |
| chat | `--repeatable` | q8 | 1 | 1.801e-01 | 1.094e-02 / 2.121e-01 | FAIL |
| chat | `--fast` | f16 | 1 | 4.126e-02 | 3.086e-04 / 9.425e-03 | FAIL |
| chat | `--fast` | f32 | **0** | 3.952e-05 | 2.504e-12 / 2.286e-11 | PASS |
| chat | `--repeatable` | f32 | **0** | 1.557e-06 | 2.484e-12 / 2.286e-11 | PASS |
| code (108 positions) | `--fast` | q8 | 0 | 1.122e-01 | 3.967e-04 / 1.091e-02 | FAIL (KL) |
| code | `--repeatable` | q8 | 0 | 1.122e-01 | 3.967e-04 / 1.091e-02 | FAIL (KL) |
| code | `--fast` | f16 | 0 | 2.154e-04 | 3.975e-09 / 1.145e-07 | PASS |
| code | `--fast` | f32 | 0 | 1.524e-06 | 8.713e-13 / 1.088e-11 | PASS |
| code | `--repeatable` | f32 | 0 | 1.524e-06 | 8.713e-13 / 1.088e-11 | PASS |
| multilingual (114 positions) | `--fast` | q8 | 1 | 1.312e-01 | 1.251e-03 / 1.108e-02 | FAIL |
| multilingual | `--repeatable` | q8 | 1 | 1.312e-01 | 1.251e-03 / 1.108e-02 | FAIL |
| multilingual | `--fast` | f16 | 0 | 2.981e-02 | 1.492e-05 / 1.616e-03 | PASS |
| multilingual | `--fast` | f32 | 0 | 1.425e-06 | 1.331e-12 / 9.175e-12 | PASS |
| multilingual | `--repeatable` | f32 | 0 | 1.425e-06 | 1.331e-12 / 9.175e-12 | PASS |

Two things this table says, and neither is about a fast kernel: the fast and the canonical paths give **the same**
flip, the same worst row and the same KL at a non-f32 page type to the digit (rows 1-2, 6-7), so the fast GEMV set is
not what moves the logits at q8; and the page type moves them a great deal. f32 is 3.952e-05 on chat, f16 is
4.126e-02, q8 is 1.801e-01. fp16 has an 11-bit mantissa, so the jump from f32 to f16 being a thousand times the whole
GPU's arithmetic error (3.9e-05) is larger than the format's own quantisation of K and V can explain, and both f16 and
q8 flip chat at a position whose margin is above 0.05. The engine's default KV type is f16
(`q4_dev_backend.cpp`), so the default decode is outside this bar today.

Ranked by likelihood, the three things to look at before blaming the format: the QSA indexer's pool selection is a
discrete read of the same cache, so one rounded key can select a different pool and then a materially different
attention; the page write for a head whose dimension is not a multiple of the block (the q8 row check rejects those,
the f16 one does not); and the dequant's scale on the K page against the V page. `Q4_TAPS=N` prints both engines' layer
inputs for the first N tokens, so the first layer whose output moves when only the page type changes names the family.

`--repeatable` is the canonical path for every class; two separate processes of the multilingual golden at
`--repeatable`/f32 (21.79 and 22.01 tok/s) print the same worst-row rel and the same KL max to every digit.

## 6. What is left, in the order the table puts it

1. ~~**The Gated DeltaNet's projections, 7.27 ms**~~ **done**, section 7: the exact fast GEMV reads them at 4.87 ms a
   token (7.32 → 4.87 in the profiler), 25.86 → 23.78 ms a token end to end. What is still on the table there is the rest
   of the gap to the integer body (2.5 ms at mask 1023): the per-value work is the decode plus one FP32 multiply and
   one fma, and only an 8-bit activation code takes the multiply out (section 3 refuses it for this class).
2. **The launch count, 1,002 a token.** `norm` (83 launches, 2.14 ms), `hc` (161 launches, 1.88 ms) and the shared
   expert (120 launches, 1.37 ms) are 364 launches for 5.4 ms of work.
3. **The experts and the attention on tensor cores** (ik2: 100 → 118 tok/s and 111.9 → 124.8 tok/s). Together 4.6 ms
   here; the headroom is in the row kernels, not in the arithmetic.
4. **Sampling on the device**: the head's 0.59 ms is already bandwidth-bound, but the whole 248,320-row logits row
   crosses PCIe every token; a device argmax/top-k with the candidates copied instead would take that copy away.

## 7. What landed: the exact fast GEMV, and the Gated DeltaNet on it

Section 3's gate refuses the integer body for the GDN because a delta net compounds a code's rounding through its
state. The body that does not have that rounding is now here: `gpu/q4k_gemvx.h` and `gpu/q4g_gemvx.cu` take the fast
family's work split, plan, tile staging and epilogues (`q4a_gemvf`, `q4f_plan_of`, `q4f_fetch` / `q4f_put`,
`q4k_mm_store`) and change only the arithmetic: the weight's 32-value unit is decoded by the canonical `q4d<TYPE>`
decoder into FP32 and multiplied against FP32 x, one `q4_fma` per value, four accumulator chains per column per unit.
Weights are read exactly as the canonical path reads them, x is never quantised, and the only difference from
`q4k_gemv` is the order of the FP32 sums (2^-24 of the dot, measured at most 2.3e-7 of `sum|w x|`).

The A/B, one V100, UD-IQ1_S, `bench/speed/p3k.q4o` (2,700 tokens), 500 out, `--kv q8 --fast`, two runs each:

| GDN projections | decode tok/s | ms/token | prompt tok/s |
| --- | ---: | ---: | ---: |
| canonical GEMV (`MAYA_Q4_GPU_GDNX=0`, and `--repeatable`) | 38.67 / 38.66 | 25.86 | 125.9 / 125.6 |
| exact fast GEMV (default) | **42.05 / 42.07** | **23.78** | 125.3 / 125.8 |

`Q4_PROF=1`, the two-run subtraction of section 1 (100 and 400 decoded tokens), puts the family itself at
**7.32 → 4.87 ms a token**: 2.45 ms of the 2.08 ms wall-clock win (the profiled runs carry their event pairs).

The file's three products of the class, which is what the kernel has to have decoders for: `attn_qkv_gate.weight`
Q6_K 2,048 → 12,288, `ssm_out.weight` Q6_K 4,096 → 2,048, `ssm_beta_alpha.weight` Q2_K 2,048 → 64. Q2_K is not in the
new kernel's list (`Q4_XTYPES`), so the 64-row gate stays on the canonical path; at 0.29 MB a layer it is 5 % of the
class. The two big ones are Q6_K, 27.5 MB a layer, 825 MB a token over the 30 layers.

One measurement is worth its ink because it was the whole bug of the first version: with the unit's 32 values of x read
one float at a time the kernel was **1.7 ms slower** than the canonical path (27.62 ms/token), not faster. At 12,288
rows the x loads (32 a unit, from L1) cost more than everything the staging saved. Reading them with `q4f_ld16`
(16 bytes, when `ldr % 4 == 0`, which the launchers' own rows always are) is the 2.4 ms. Same arithmetic, same bits
within the bar: the change is instructions, not results.

Gates, all on this tree:

| gate | result |
| --- | --- |
| `tests/qwen4moe/gpu/test_gemvx.cpp`, emulation widths 16, 32, 64 | 4 cases, 0 failures: 11 types × rows 64..8192 × T 1..8, worst 0.016..0.041 of the bar, max rel 2.3e-7 of `sum|w x|`; every forced plan within the bar; epilogues scale/col; refusals; determinism (a second run, the same bits); CTest `q4_gpu_test_gemvx_w16/w32/w64` all Passed |
| the three goldens at `--kv f32`, `--fast`, before / after | PASS / PASS on all three: chat worst row rel 3.952e-05 → 5.226e-05, KL max 2.286e-11 both; code 1.524e-06 both, KL max 1.088e-11 both; multilingual 1.425e-06 both, KL max 9.175e-12 both |
| the same at `--kv q8`, both paths | the same failure signature to the digit on all three prompts (chat 1.801e-01 / KL max 2.121e-01, code 1.122e-01 / 1.091e-02, multilingual 1.312e-01 / 1.108e-02): the page type, not this body |
| `gpu_compile_check.sh --only cuda12,hip --cuda-arch 70 --hip-arch gfx906` | 6 compiles passed, lint green (nvcc `--fmad=false`, `-Werror`, the kernel rules of design 5) |

At the file's default page type (f16) and at q8 the goldens fail on the page type, not on this kernel: section 5's
first two rows have the same flip and the same digits on the canonical and the fast paths, and this body does not
touch the cache. `MAYA_Q4_GPU_GDNX=0` puts the class back on the canonical GEMV; `--repeatable` does the same on its
own (the backend takes the exact body only in a step where the schedule set a fast class true, which the canonical-only
path never does).

Two operational notes for the next run. `build-cu/q4_real_gpu` is not a CMake target: after a kernel change,
`cmake --build build-cu` rebuilds `libq4_gpu.a` and nothing relinks the driver, so a measurement can silently be of
the previous kernel (this cost an hour here: an A/B that showed 38.5 against 38.5 exactly). Relink by hand:

    g++ -O2 -std=c++17 -Isrc/qwen4moe -Itests/qwen4moe tests/qwen4moe/gpu_real/q4_real_gpu.cpp \
        build-cu/libq4_gpu.a build-cu/libq4_core.a -lcudart -lpthread -ldl -o build-cu/q4_real_gpu

and the kernel test runs on the card the same way (`nvcc -x cu`, `-arch=sm_70`, `--fmad=false`, the test's own
`main`), not through CTest, whose `q4_gpu_test_*` targets are the emulation. The card's own evidence in this section
is the goldens and the speed table, in which the new kernel is what runs for the class.

## 8. Tried and refused: fusing the HC combine with the FFN norm

The first launch-fusion trial replaced the 40 pairs of `hc_combine` and the following grouped FFN RMSNorm with one
kernel. It stored the combined residual, met at a work-group barrier, and called the existing canonical norm body.
This was bit for bit the two existing launchers on emulation widths 16, 32 and 64 and on the V100 (12 shapes, grouped
and absent weights, strides, sentinels and a repeated launch). CUDA 12 / sm_70 and HIP / gfx906 compiled it; the V100
kernel used 32 registers and had no spills.

The end-to-end A/B is the reason it is not in the tree. One V100, UD-IQ1_S, q8 KV, the 2,700-token prompt and 500 out:

| HC combine + FFN norm | decode tok/s | ms/token | prompt tok/s |
| --- | ---: | ---: | ---: |
| two launches (`MAYA_Q4_GPU_HCN=0`) | **42.04** | **23.79** | 125.9 |
| the fused kernel | 39.52 | 25.31 | 125.6 |

The fusion costs 1.52 ms a token despite removing 40 launches. Making the combine part of the norm's one-work-group
shape serialises work that the standalone combine spread over 32 work-groups at this shape; there is no numerical or
register-spill explanation to chase. The kernel, its optional ops interface and the schedule hook were removed. The
bitwise tests ran before the speed gate; real-model goldens were not run because the measured regression already
refused the change. Do not repeat this pairing: the next launch reduction has to combine independent projections,
not squeeze the elementwise combine into the norm's work split.

