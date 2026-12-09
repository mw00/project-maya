# Faster mixed text/image conversations on a V100

This patch contains the complete V36 optimization set and the subsequent mixed-prefill improvements, ported onto Project Maya **v1.1.94**, commit `cacbe736262f938ef11fa459d006001da81006f8`.

## The problem

A large cold prompt was read quickly, but short additions to the same conversation were much slower despite a high cache hit rate. The initial V36 run processed 30,875 cold tokens at about 900 tokens/s, while a 1,172-token continuation ran at about 111 tokens/s. Adding an image took about 15.4 seconds even with a retained 32K-token prefix.

Two costs stood out: repeated PCIe transfers of sparsely used expert weights, and vision-tower work for new images. The patch reduces these costs while preserving image resolution, model weights, context capacity and routing rules.

## Test machine and workload

- One Tesla V100 PCIe 32 GB, SM70, PCIe 3.0×16.
- Xeon E5-2696 v3, 18 physical cores / 36 threads, AVX2; 256 GB host RAM.
- Linux x86-64, CUDA 12.8; 24 CPU workers requested, with native thread limits retained.
- Same refined Maya-S-compatible mixed-IQ pack and placement/profile between paired runs.

The fixed sequence starts with 30,875 cold tokens, followed by five cached additions:

| Addition | New tokens | Cached prefix |
|---|---:|---:|
| Text |1,172|30,875|
| New image A |1,966|32,047|
| Repeated image A |1,966|34,013|
| New image B |1,966|35,979|
| Text after images |1,172|37,945|

Images are neutral 1344×1008 fixtures. Fixed assistant inserts keep later inputs independent of generated answers. Each request uses temperature 0, seed 12 and a 32-token output budget. Prompt time includes new-image encoding; decode is reported separately.

## Why we replaced the standard benchmark

We used our fixed cached text/image sequence instead of the author's standard `--bench`. Short independent requests measure a different workload: they do not reproduce the slowdown we observed when continuing a long, already cached conversation. The initial cold read was fast; later small additions were slow even though most input tokens were reused. A cold-prefill or decode average alone would miss that distinction.

Our replacement follows the usage pattern that exposed the problem:

- Keep one conversation and its cache alive across all six requests.
- Start with a long cold prefix, then append short text and image inputs.
- Measure new-image encoding and repeated-image reuse separately.
- Use fixed assistant inserts so different generated answers cannot change subsequent benchmark inputs.
- Repeat the original control near the candidate to check run-to-run variation.

We report cold prefill, cached continuation processing and decode separately. Incremental throughput is **8,242 newly processed input tokens divided by the summed prompt-processing time of the five additions**. Cached prefix tokens are not counted as newly processed work. Prompt time includes new-image encoding; it excludes generation. This measures the cost of continuing the conversation rather than inflating throughput with reused tokens.

We did not run `--bench` or `tools/agent_bench.py`. The latter measures concurrent conversations, while this contribution targets one sequential conversation. Our figures describe the stated workload and are not entries for the standard README benchmark table.

## What changed

1. **V36 / SM70:** retain staged Volta Q8 MMA for eligible multi-row jobs, projection reuse, partial GPU graphs, native DMA and mapped metadata. M=2 keeps DP4A; the measured M=3–6 operator comparison favored staged MMA.
2. **CPU gate/up:** compute raw dot sums for eligible host-resident IQ2_XXS/IQ2_S experts with at most 16 routed rows. GPU quantization, SwiGLU, FP16 hidden rounding, down projection and combination remain in their native paths.
3. **Less transfer and preparation:** omit gate/up transfers supplied by the CPU path, skip eligible speculative transfers for unused experts, and prepare only required activation rows. Wider CPU row calls and a coalesced GPU epilogue retain the original arithmetic ordering.
4. **Vision:** batch attention heads and projection rows using existing scratch storage. The selected automatic query tile was 169 on these images.

For a 1,172-token continuation, scheduled weight payload fell from approximately 113.3 GB to 69.1 GB. All four stages are included in the combined patch.

## Measured results

These are ordinary runs on the recorded V36 branch. The five additions contain 8,242 new tokens; the initial cold read and generation are excluded from this table.

| Configuration | Five-addition prompt time | New input tokens/s |
|---|---:|---:|
| V36 |63.573 s|129.65|
| Vision batching + unused DMA skip |61.476 s|134.07|
| Add CPU gate/up, cutoff 16 |46.641 s|176.71|
| Final combined build |45.636 s|180.60|
| Final combined build, repeat |45.677 s|180.44|

The final runs reduced continuation prompt time by about **28%**, increasing new-input throughput by about **39%**. The repeated V36 control was 63.390 s. Cold prefill was 34.346 s for that control and 32.439 s for the final candidate.

A later complete application merge onto v1.1.93 retained the improvement:

| Build | Five-addition prompt time | Decode, 256 tokens: fresh / repeat |
|---|---:|---:|
| Previous optimized build |46.162 s|16.7 / 18.7 tokens/s|
| Stock v1.1.93 |97.633 s|14.9 / 16.0 tokens/s|
| Merged v1.1.93 |45.830 s|18.6 / 21.0 tokens/s|

The merged application also included separate cache/Direct changes outside this native patch. Decode used the same input and output budget but produced different text and draft acceptance. All GPU measurements above belong to V36 or v1.1.93; the v1.1.94 port has source/static/CPU verification.

## Alternatives evaluated

- Small native windows lost whole-chunk expert grouping and reduced incremental throughput to 35.87 tokens/s; whole-chunk processing was retained.
- An 8-row CPU gate/up cutoff took 50.434 s versus 46.641 s with 16 rows.
- Packed vision heads and explicit query tiles 128/160 were slower than head batching with automatic 169.
- V33/V34 and V37–V40 CPU-pool, expert-handback, transfer-scheduling and cache-fill variants did not replace V36 on the tested workload.

## Correctness and defaults

Reference-owned comparisons on the merged v1.1.93 application checked 565,470,720 gate/up/FP16 positions per role and four complete BF16 vision spans with zero bit differences. All 129,280 cold logits matched stock; warm logits differed. Detailed experiment records are in `BENCHMARK.json` and `PR_DESCRIPTION.md`.

New compute paths are opt-in. V36 also selects direct flow DMA automatically on eligible single Linux SM70 GPUs above 24 GiB; `DS4_FLOW_COPY_DMA=0` restores the previous staging path. Settings and comparison modes are documented in the patched `docs/SETTINGS.md` and in `CONFIGURATION.md`.

For the v1.1.94 port: source preservation, patch apply/reverse, whitespace and HIP mappings passed; 129 existing CPU tests passed and 2 optional-fixture tests skipped. Full CI, CUDA/HIP builds and GPU/token/end-to-end checks remain for that revision.

## Configuration and evidence

Runtime settings and the measurement procedure are in [CONFIGURATION.md](CONFIGURATION.md).
The numerical records are in [BENCHMARK.json](BENCHMARK.json).
The introduced switches are also documented in [SETTINGS.md](../SETTINGS.md#deepseek-v41-v100-mixed-textimage-prefill).

The pull request contains the complete source changes against v1.1.94. Existing MIT and third-party notices are retained.
