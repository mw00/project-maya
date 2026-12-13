# Inkling 2 Small performance on dual Blackwell

**Status** · Proposed for review · December 12, 2026

## Goal

Reduce the time Maya takes to read a cold 10K–128K-token coding prompt and the time between generated tokens on two RTX PRO 6000 Blackwell GPUs. Preserve single-request serving, the 1,048,576-token context, and the FP8 KV cache. Keep kernel-only iterations compatible with backend hot reload so they can be tested without reloading the model weights.

The scope is Maya’s two-GPU CUDA path with the Inkling 2 Small IQ2 XXS mixed GGUF. The live service uses FP32 peer subtotals with `IK2_PFX_PEER_SUM=1`. Use the existing pinned-host transfer path. This system uses IOMMU DMA translation, with GPU 0 on an x8 PCIe link and GPU 1 on an x4 link.

### Residency and transfer budget

Keep all 18,432 experts and the 16.23 GiB FP8 KV cache in VRAM at the configured 1M context. The live startup measured 8,265 resident experts on GPU 0 and 10,167 on GPU 1. For a warmed, fully resident run, target zero host bytes for expert weights and KV. Measure startup uploads separately. During inference, report host bytes for activations, routing metadata, expert results and other copies in each direction, along with the time each handoff exposes.

An Nsight trace of a cold 24,842-token prompt on the loaded model showed 33.14 GiB of inter-GPU payload through host memory. The table counts each payload once at GPU 1's transfer leg. During 3.50 seconds of peer transfers neither GPU was executing a CUDA kernel. Prefill took 10.39 seconds and every expert lookup was resident.

| Direction | Payload | GiB |
|---|---|---:|
| GPU 0 → GPU 1 | Full FP16 activation buffers across 96 layer visits | 10.24 |
| GPU 0 → GPU 1 | Other copied input, mainly routing metadata | 0.14 |
| GPU 1 → GPU 0 | Full FP32 weighted subtotals across 79 layer visits | 16.78 |
| GPU 1 → GPU 0 | Other returns, mainly the individual expert rows | 6.00 |

Compare the existing `IK2_TIER_ORDER=layers` setting first. At the current 60 GiB expert budget on GPU 0, the GGUF sizes and warm profile predict 22 layers with every expert on GPU 0, 25 on GPU 1 and one split layer. The dense weights and KV still live on GPU 0, but those 22 local layers need no peer handoff. The model estimates about 16.6 GiB of activation and subtotal payload at 24.8K tokens, assuming a full subtotal on each peer layer. It also predicts GPU 1's profile share rising from 10% to 52.5%. Measure the resulting prefill, decode, output parity and thermal balance before selecting a placement. [Tier ordering](../src/ik2/ik2_tier.hpp)

For the expert split, measure the fraction of tokens routed to GPU 1 each layer. If coverage is sparse enough, prototype gathering only the distinct peer-token activations and returning their weighted results. Keep original token indices for accumulation. Verify that savings survive gather/scatter overhead and that FP32 results match the reference. Retain the current full-buffer path for dense peer routing.

Evaluate layer-local placement as a separate design candidate. The GGUF headers and 1M FP8 KV allocation put layers 0–23 and 24–47 at approximately 78 GiB per GPU before scratch, repacking and CUDA runtime allocations. A boundary at layer 24 would move the FP32 hidden state, four attention residual buffers and position indices once per prefill pass. That is about 2.13 GiB of boundary payload over the traced prompt. Validate the complete allocation, streamed handoff, prefill passes, and single-request decode against the current split’s parallel expert work. The current Inkling serving CLI selects an expert split, so this comparison requires engine changes. Direct PCIe P2P requires a supported platform configuration and its own correctness test. [CUDA peer access and IOMMU](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html#host-iommu-hardware-pci-access-control-services-and-vms)

## Measured baseline

The reference uses commit `4251f1fe`, which sends one weighted FP32 subtotal per token from GPU 1 on qualifying prefill layers. Commit `2da7d038` shipped CUDA backend hot reload and the fused decode handoff.

### Prefill

| Prompt tokens | Before peer subtotals | Live baseline | Live prefill time |
|---:|---:|---:|---:|
| 2,516 | 1,556 tok/s | 1,682 tok/s | 1.50 s |
| 9,956 | 1,700 tok/s | 2,202 tok/s | 4.52 s |
| 24,836 | 1,663 tok/s | 2,234 tok/s | 11.12 s |

These prompts had zero cached tokens and produced the same `OK` response. The 10K figures are medians of two runs per configuration. The 2.5K baseline uses a warmed server. Its first request after restart ran at 1,131 tok/s, so record first-request latency separately in later tests.

| Isolated, bitwise-identical transfer | One piece | Eight pieces |
|---|---:|---:|
| GPU 1 → GPU 0, 72 MiB FP32 subtotal | 14.10 ms | 11.81 ms |
| GPU 0 → GPU 1, 36 MiB FP16 activations | 7.19 ms | 6.08 ms |

The copy experiment used 4,096-token payloads and measured the host bounce in isolation. A later paired service comparison with a four-piece pipeline increased prefill from 2,186 to 2,373 tok/s at 10K, 2,219 to 2,405 tok/s at 25K, and 2,020 to 2,205 tok/s at 128K. The 10K and 25K figures are medians of five runs each. The 128K comparison used one run per variant. All six sampled native token traces matched and decode remained within 0.3%.

### Decode

| Prompt | Output length | Live decode | Measurement |
|---|---:|---:|---|
| Short numeric-generation prompts | 128 tokens | 85.8 tok/s | API streaming median across three prompts |
| 2,041 tokens | 256 tokens | 85.6 tok/s | One run, engine decode timing |
| 24,857 tokens | 256 tokens | 83.5 tok/s | One run, engine decode timing |

The two 256-token runs produced identical text with zero draft tokens. These are starting measurements. Establish repeated 128K and deeper-context baselines before setting a long-context decode target.

With the prefill pipeline active, the mapped-host ring reduced throughput from 85.4 to 81.8 tok/s at short context, from 83.2 to 81.2 tok/s at 25K, and from 75.7 to 73.7 tok/s at 128K. The comparison used five short and 25K runs per variant and one 128K run per variant. The ring remains disabled.

### Deployed residency and decode follow-up

With layer-major expert placement, all 18,432 experts and the 1M FP8 KV cache stay resident. The 24,842-token prefill trace moved 16.72 GiB of inter-GPU payload through host memory, down from 33.14 GiB in the earlier trace. At 25K the prefill rate stayed within 0.2% of the previous placement. At 2.5K it fell 22.7%. Fresh 128K tests for layer ordering are pending.

With that placement, `IK2_SKIP_LOCAL_PEER=1` bypasses the peer on 22 layers. At 25K context it removed 5,610 of 12,240 peer exchanges, saving 895.74 MiB of logical payload in the decode trace. Median decode increased from 78.8 to 82.0 tok/s at 2K and from 76.7 to 79.8 tok/s at 25K. All 30 matched native token sequences agreed. Prefill, prefix reuse, and cancellation passed.

The live service also enables `IK2_DECODE_PEER_SUM=1` and `IK2_SNAPSHOT_VRAM=1`. On 25 peer-owned layers, decode returns 18 KiB of weighted FP32 output per visit. The mixed layer still returns the per-pick rows. The 256-output-token trace at 25K context saved 784.42 MiB of logical peer payload. Median decode increased from 82.0 to 86.5 tok/s at 2K and from 79.8 to 84.1 tok/s at 25K. All 30 matched native token sequences agreed, and prefill rates stayed within 0.5% of the preceding configuration.

The eight sliding-KV snapshots reserve 640 MiB in VRAM. In the 2K edit-and-replay fixture, saving and restoring a snapshot each moved 80 MiB within the device. The 3,536-token rewind crossed the KV ring boundary, staged both segments in VRAM, and generated the same output as reading the edited prompt cold.

## Prefill priorities

### P0 · Pipeline both legs of the host-memory transfer

In `pfx_begin` and `pfx_end`, split large contiguous payloads into pieces. Start uploading a piece as soon as its download to pinned host memory completes. Queue copies on the existing per-device streams with per-piece events, then keep the existing dependency on the completed input or subtotal before its consumer runs. Reuse the current pinned buffers. Sweep 4, 8, and 16 pieces and choose the smallest configuration near the best observed latency. Keep a single-copy path for payloads below the measured crossover.

Hold the weights, subtotals, and accumulation order fixed. Test both directions, partial final pieces, repeated layers, and back-to-back requests that reuse the buffers. Require bitwise-identical buffers and logits on a fixed prompt fixture. Reproduce at least a 10% median reduction on the 72 MiB and 36 MiB copies. Ship only after the end-to-end tests show a repeatable improvement at 10K or 25K and meet the regression limits below. [Transfer code](../src/ik2/ik2_main.cu#L5594)

### P1 · Price peer subtotals correctly in the expert scheduler

The scheduler currently charges one FP32 row returned to GPU 0 for each peer expert pick. Charge the mode that the layer will actually use. For a qualifying subtotal layer, the return payload is `T * C * sizeof(float)`. For a layer sending individual picks, it scales with the number of peer rows. Use the same threshold and scratch checks in planning and execution, including when candidate assignments cross the threshold. Keep resident experts on their current devices and apply the revised cost to experts fetched from RAM.

Log aggregate picks, host fetches, expected transfer bytes, and elapsed phase time per device. Exercise both sides of the subtotal threshold, all-resident layers, and layers with host fetches. Verify each pick runs exactly once. Compare with P0 alone and require a measurable benefit on workloads with host fetches or a measurable reduction in their layer stalls, with the same end-to-end regression limits. [Current planner](../src/ik2/ik2_main.cu#L5853)

### P2 · Tune the layer-major prefill pass size

Record the pass size the live engine actually selects. Compare it with one smaller and one larger feasible size using `IK2_SUP`. Larger passes can reuse each expert across more rows and reduce how often prefill decodes or fetches its weights. Measure scratch on both GPUs, expert residency, TTFT, and long-prompt throughput since the additional scratch competes with the expert tier.

Keep the setting that improves the 25K and 128K runs while meeting the short-prompt, decode, and context requirements. Retain the current setting if the gains disappear after accounting for additional expert misses or if the larger scratch prevents the 1M configuration from loading. [Pass-size setting](./SETTINGS.md)

### P3 · Reduce launch and weight-expansion overhead in the expert kernels

The prefill expert path expands the gate, up and down weights to FP16 and passes them to cuBLAS with FP32 accumulation. At width 4,608 and expert width 2,304, those expansions write 60.75 MiB of FP16 scratch for an expert that takes this path once. The 24.8K trace recorded about 865 ms of summed time in the packed-to-FP16 expansion kernel on each GPU. Establish how much of that time delays output before forecasting a service gain. [Peer expert pipeline](../src/ik2/ik2_main.cu#L5976)

Mazumder, Calotoiu and Hoefler measure operand preparation, tensor-core products and the output stages separately. Their results show why the cheapest GEMM count can lose once conversion and output costs matter, especially outside large square products. Apply that measurement method to Maya's routed shapes. Ozaki II's residue products and reconstruction address FP64 emulation. Maya's expert reference uses FP16 operands and FP32 accumulation. [Ozaki II paper, §§ V–VIII](https://arxiv.org/html/2609.37693v1)

Benchmark one packed-weight tile decode fused into the GEMM mainloop against the existing expand-to-FP16 plus cuBLAS path. Start with the IQ2_XXS gate/up weights, decode to the same FP16 tile values in registers or shared memory, and retain FP32 accumulation. Test single-token decode separately because it already consumes packed experts. For prefill, select routed row counts from the measured distribution and include the gather, activation and output work in the time. Record DRAM bytes, launches and end-to-end time. Large row counts can amortize the existing single weight expansion and expose repeated decode work in the fused path. Keep the existing path available by shape and format. [EmuGEMM fusion design](https://arxiv.org/abs/2606.25453)

If small launches dominate, compare grouped experts or a down epilogue that applies routing weights with the existing accumulation order. Treat block-scaled FP8 or FP4 operands as separate numerical experiments. Include their conversion and scale costs, retain the packed weight storage budget, and check layer output error, routing stability, logits and fixed greedy sequences before considering a rollout.

## Decode priorities

### D0 · Test the mapped-host handoff and measure per-token stalls

Compare the live copy-based split with the existing opt-in `IK2_PEER_DIRECT_SIGNAL=1` ring. It lets GPU 0 bypass waiting for return rows on visits where it has no peer picks. Measure expert work, transfer or ring wait, and graph launch time separately. Count visits with peer picks and expert misses under each mode so the results explain which workloads benefit.

Run the mapped ring with synthetic routed experts first, then compare it during a coordinated service benchmark. Include all-local and all-peer visits, repeated ring wraparound, cancellation followed by another request, and a sustained run at long context. Require identical greedy token IDs on the fixed fixtures, zero timeouts or stale rows, and at least a 5% median inter-token latency reduction at a tested context to keep it enabled. [Decode send and receive](../src/ik2/ik2_main.cu#L4180) · [Existing setting](./SETTINGS.md)

### D1 · Tune one-token FP8 attention by context length

Profile sliding-window and full-context layers separately at actual KV lengths of about 2K, 25K, and 128K. Measure time in K/V reads, FP8 conversion, partial attention and the final reduction. Start with split scheduling and reduction overhead for short contexts. For long contexts, benchmark K/V load and dequantization changes that preserve the FP8 cache layout and the existing precision of the softmax and accumulator. Test ring-wrap and tail positions.

Start inside the watched `attn_decode_mma_fp8` entry point. Preserve CUDA graph replay, the existing scratch contract, and on-device position handling. Compare a kernel candidate against the baseline at all three context lengths. Report median and p95 inter-token latency, with a repeatable speedup in its target range and the regression limits below elsewhere. [One-token attention dispatch](../src/ik2/ik2_main.cu#L6305) · [FP8 backend entry point](../src/ik2/ik2_kernels.cu#L11040)

### D2 · Optimize the resident IQ2 expert kernels

Measure gate/up and down separately with one token, mixed GGUF block types, and representative local and peer pick counts. Focus first on improving packed-weight loads and reducing dequantization work in the busiest resident kernel. Compare the hot-reloadable `experts_gate_up_swiglu` and `experts_down` paths before changing the expert cache or its profile.

Require matching routing and greedy outputs on the fixed fixtures, a repeatable layer-level improvement, and a full decode gain with the same expert residency. Report misses and the resulting inter-token latency separately on a workload that changes routing enough to exercise the host-fetch path. [Peer expert dispatch](../src/ik2/ik2_main.cu#L4211)

### D3 · Evaluate speculative decoding as a separate experiment

Benchmark Maya’s existing prompt-lookup drafting on repetitive code, tool calls and prose once the plain-token baseline is stable. Keep drafting disabled when measuring D0–D2. Compare effective output tokens per second, accepted tokens per verification window, and time to first token. Preserve greedy tokens and the current 1M context allocation. Evaluate a separate drafter only if its memory budget preserves the expert residency and context targets. [Maya drafting](./INKLING2.md)

## Validation and release

- **Measurement.** Use the same GGUF, expert profile, context, and power settings for A/B. Collect at least five warmed, zero-prefix-reuse runs per variant at 2.5K, 10K, and 25K. Reuse the deterministic Python function review prompts at 80, 320, and 800 lines, varying the leading run identifier to prevent reuse and verifying the token counts. Also run a cold 128K prompt and a coding conversation with a reused prefix. Record actual prompt tokens, cached tokens, median and range of prefill time, time to first token, and sustained decode over at least 128 generated tokens. In a separate trace, collect GPU clocks and memory, expert residency and misses, and phase timings so profiling synchronization stays out of the throughput results.
- **Prefill performance.** Target at least 10% higher median prefill throughput at each of 10K and 25K, or about 2,420 and 2,460 tok/s against the measured baseline. Permit at most a 3% drop in warmed 2.5K prefill, 128K prefill, or sustained decode. Establish the 128K baseline before applying that guardrail. Record first-request latency separately.
- **Decode performance.** Target at least 10% higher sustained plain decode at each of 2K and 25K, or about 94 and 92 tok/s against the starting measurements. Use five runs of 256 generated tokens per variant at each actual context length. Record per-token timing or an engine trace for p95 latency, and keep client-observed streaming latency as a separate measure. Permit at most a 3% regression in warmed prefill or 128K decode. Set a separate deeper-context target after profiling.
- **Residency and thermals.** Record allocated expert slots and KV location at each startup. Report per-direction host transfer bytes by purpose on a representative warmed run. Record both GPUs’ power, graphics clock, temperature, thermal margin and clock-limit reasons through each comparison. Repeat measurements if one variant spent materially more time thermally throttled. [NVIDIA temperature and clock reporting](https://docs.nvidia.com/deploy/nvidia-smi/index.html#temperature)
- **Correctness.** Require bitwise parity for transfer-only changes. For changes that can regroup FP32 sums, compare layer outputs and logits with the current engine, check greedy output on a fixed coding and long-context prompt set, and investigate any token differences before rollout. Verify reuse, cancellation and the following request, and allocation and admission with the 1,048,576-token context configured.
- **Rollout.** Validate the host-side changes in a two-GPU fixture, keep their original paths selectable at startup, and group qualified host changes into one coordinated service restart. The current CUDA module ABI does not expose prefill transfer setup or scheduling. For later kernel candidates, use the watched backend module when the relevant entry point is available. Verify replacement between requests, constant engine PID, and rollback to the prior module on validation failure. [CUDA backend interface](../src/ik2/ik2_cuda_backend.hpp)
