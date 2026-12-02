# Maya DS4 expert-pool benchmarks on 116

Results through 2026-12-02. See [the implementation plan](DS4_MULTI_HELPER_PLAN.md) for the expert-pool design.

## Workload

On the workstation, `~/Code/AI/session_benchmark.py --direct-generate` forked the OpenCode session **lvm interpreter code location (fork #1)**, sent `summarize again` to `llama-duo/testmodel`, parsed Maya's engine timing, and deleted the temporary fork. Every completed long run below processed **157,873 input tokens with zero cache reuse**. The tuned expert-pool runs used one original RX 7900 XTX lead, DeepSeek-V4.1-Flash IQ2_XXS, 524,288 context, DSpark on, one conversation, and vision off. The benchmark used fresh state rather than the service's persistent KV.

For the main expert-pool comparisons, prefill was chunk-major with 3,072-token chunks, FP16 transfers, up to eight on-demand expert swaps per worker per layer chunk, and no output pinning. The layer-split baseline instead assigned model layers to GPUs; it did not use expert-pool settings.

## Main results

Throughput is measured by Maya. Wall time is the OpenCode generation call; output lengths differ, so compare **tok/s**, not total decode or wall time, for speed.

| Setup | Prefill tok/s | Prefill s | Decode tok/s | Output tokens | Decode s | OpenCode wall s |
|---|---:|---:|---:|---:|---:|---:|
| XTX + 7 T10s, layer split | 1,140.6 | 138.407 | 20.36 | 1,086 | 53.335 | 193.619 |
| XTX + 7 T10 helpers, tuned baseline | **1,141.5** | **138.307** | 45.03 | 591 | 13.124 | 153.316 |
| XTX + 4 T10 helpers (then indices 1, 2, 5, 6) | 675.7 | 233.636 | 20.29 | 1,426 | 70.270 | 305.806 |
| XTX + 2 T10 helpers (then indices 1, 6) | 485.7 | 325.039 | 10.50 | 885 | 84.275 | 411.202 |
| XTX + 7 T10 helpers, reduced link (current indices 0–6) | 1,079.7 | 146.220 | **45.39** | 1,220 | 26.878 | 174.970 |
| 2 XTX heads + 7 shared T10 helpers, reduced link | **1,329.5** | **118.749** | 43.25 | 1,504 | 34.772 | 155.305 |
| 2 XTX heads + 7 shared T10 helpers, `--parallel 2` | 1,231.4 | 128.205 | 43.30 | 1,298 | 29.974 | 160.060 |

- The tuned seven-helper pool matched layer-split prefill within run-to-run variation and delivered about **2.2×** the decode throughput.
- Versus the tuned seven-helper baseline, four helpers lost **40.8%** prefill and **54.9%** decode throughput. Two helpers lost **57.5%** and **76.7%**, respectively. The lead's prefill logs showed more local expert work rather than more time waiting on helpers.
- On the reduced-link run, prefill throughput fell **5.41%** (about eight seconds more); decode throughput rose **0.80%**, effectively unchanged in one run. All seven helpers processed prompt work. The six-card cluster's uplink reported **8.0 GT/s ×8 (PCIe 3.0 ×8)** before the request. The second XTX was installed but unused; the run used the original XTX at `0000:06:00.0`. The NVIDIA ordinal change is not evidence that the cards were rewired. This was one before/after comparison, not a controlled link-speed sweep.
- With both XTXs and the shared pool, prefill was **23.14% faster** and took **27.471 seconds less**; decode throughput was **4.71% lower** than the reduced-link single-head baseline. Both heads offloaded prompt work to the same seven T10s, with no helper timeouts logged. This compares the complete two-head build with the prior single-head build, not just the addition of a GPU in isolation.
- With two conversation slots enabled on the production build, one long request had **7.38% lower prefill throughput** and **0.12% higher decode throughput** than the two-head, one-slot run. A separate two-client streaming test at 512K with DSpark on passed all four two-turn conversations, with no cross-conversation leaks or request failures. This does not measure two simultaneous long prefills.

## Earlier tuning runs

These are completed runs of the same long prompt. They span implementation and configuration changes, so they are not all single-variable comparisons. Labels identify the archived runs.

| Artifact directory under `/tmp/opencode/` | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| `maya-pool-dispatch-long` | 611.8 | 34.11 |
| `maya-pool-pinned-long` | 565.2 | 42.38 |
| `maya-pool-stage-profile` | 637.2 | 44.37 |
| `maya-pool-swap-long-v3` | 641.1 | 40.13 |
| `maya-pool-chunk-major-profile` | 1,056.6 | 48.78 |
| `maya-pool-chunk-sweep-2048` | 1,015.5 | 49.33 |
| `maya-pool-chunk-sweep-retry-3072` | 1,135.2 | 44.97 |
| `maya-pool-chunk-sweep-retry-4096` | 1,123.8 | 45.28 |
| `maya-pool-near-target-3584-8` | 1,064.3 | 43.88 |
| `maya-pool-near-target-3072-12` | 1,130.8 | 45.41 |
| `maya-pool-near-target-3072-8` (tuned baseline) | **1,141.5** | 45.03 |

## Other validation

- Earlier one- and two-worker smoke tests passed short text requests. On the 1,250-token smoke prompt, one worker measured **90.3 prefill / 11.0 decode tok/s** and two measured **91.1 / 16.7**. These are not comparable to the long-session runs.
- The single-helper persistent-KV restart check reused **1,299 of 1,300 input tokens**.
- The vision-enabled seven-helper service advertised image input at 512K; no image inference was timed. The two-head smoke test returned the expected answer on 17,044 uncached tokens at **1,125.8 prefill tok/s** with 32K context and DSpark off. The long run used 512K and DSpark on.

## Raw results

Workstation paths, relative to `/tmp/opencode/`:

- Layer split: `maya-expert-pool-validation/hip-split.json`
- Tuned seven-helper baseline: `maya-pool-near-target-3072-8/expert-pool.json`
- Four helpers: `maya-four-t10-20261201-105352/expert-pool.json`
- Two helpers: `maya-two-t10-20261201-110454/expert-pool.json`
- Reduced link: `maya-reduced-link.y5iWcH/expert-pool.json`, `links.txt`, and `helper-check.log`
- Two heads: `maya-two-hip-long.Vbetdk/expert-pool.json` and `maya-two-hip-long.Vbetdk/helper-check.log`; engine log on `116`: `~/code/maya-multi-lead-build.u5hRSD/state/two-hip-long-Vbetdk/engine.log`
- Production `--parallel 2`: `maya-production-parallel2.KRCpeK/expert-pool-recovered.json` and `maya-production-parallel2.KRCpeK/concurrent-check.log`; long timings recovered from the request-tagged engine log on `116`: `~/code/project-maya-multi-helper/state/expert-pool-20261202-115215-83926/engine.log`
- Tuning: `expert-pool.json` in each directory listed above; smoke tests: `maya-expert-pool-validation/{one,two}-smoke.json`
