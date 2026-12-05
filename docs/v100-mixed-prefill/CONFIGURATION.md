# Configuration and measurement procedure

## Test platform

- One Tesla V100 PCIe 32 GB, compute capability 7.0, PCIe 3.0 x16.
- One Intel Xeon E5-2696 v3, 18 physical cores / 36 logical CPUs, AVX2.
- Approximately 256 GB installed host memory; roughly 162 GB of expert storage
  was held in pinned host memory in the original full-prefill configuration.
- Linux x86-64, CUDA 12.8 compiler.
- 24 CPU workers requested; the engine's native core limits and role allocation
  remain in effect.
- One refined Maya-S-compatible mixed IQ pack was kept identical between arms.

## Base settings used by the V36 comparison

Context capacity 196608, prefill chunk 16384, requested CPU threads 24,
`--mmap-experts off --ssd-cache off`, native speculative decoding retained.
The same initial placement/profile and equivalent isolated calibration namespace
were used for each mixed-workload arm. Benchmark profiles were read-only.
Normal serving retains profile learning.

```sh
export MAYA_DS4_Q8_SM70_UNPACK=1
export MAYA_DS4_ATTN_V7_PACKED=1
export MAYA_DS4_DRAFT_COST=1
export DS4_RECENT=32
export MAYA_DS4_FETCH_PREFETCH=4
export MAYA_DS4_FETCH_META=1
export MAYA_DS4_FETCH_ZC_READY=1
export MAYA_DS4_WIN_GRAPH=1
export MAYA_DS4_PROMPT_DENSE_REUSE=1
export MAYA_DS4_FLOW_BOUNDS_PULL=1
export DS4_FLOW_COPY_DMA=1
export DS4_FLOW_STATS=1
export MAYA_DS4_DEMAND_DMA=1
export MAYA_DS4_DEMAND_DMA_RESIDENT=1
export MAYA_DS4_Q8_SM70_STAGED_MMA=1
```

## Additional mixed-prefill settings

```sh
export MAYA_DS4_FLOW_UNUSED_DMA_SKIP=1
export MAYA_DS4_FLOW_CPU_GU=1
export MAYA_DS4_FLOW_CPU_GU_ROWS=16
export MAYA_DS4_FLOW_CPU_GU_COMPACT=1
export MAYA_DS4_FLOW_CPU_GU_WIDE=1
export MAYA_IQ_CPU_GU_COALESCED=1
export MAYA_DS4_VISION_HEAD_BATCH=2
export MAYA_DS4_VISION_PROJECT_ROWS=1
export MAYA_DS4_VISION_SPEED_CHECK=0
export MAYA_DS4_VISION_PHASES=0
export MAYA_DS4_FETCH_CHECK=0
export MAYA_DS4_FETCH_DIAG=0
export MAYA_DS4_FETCH_META_CHECK=0
```

These explicit settings select the measured single-V100 compute paths. V36 also
selects direct flow DMA automatically on eligible single Linux SM70 GPUs above
24 GiB. Set raw `DS4_FLOW_COPY_DMA=0` to keep previous staging. Other routes
keep their existing dispatch. Upstream docs/SETTINGS.md lists exact names,
aliases, defaults and numerical comparison modes. The 16-row threshold applies to each routed expert.
Vision uses the automatic query tile, which selected 169 on the tested images.

## Workload

1. Process a 30875-token cold public technical-text input.
2. Append a 1172-token text continuation.
3. Append 1966 tokens of text/image input with one new neutral 1344x1008 image.
4. Repeat that image in another 1966-token addition.
5. Append a second neutral image in a 1966-token addition.
6. Append a final 1172-token text continuation.

Use the model's actual rendered input counts, including image/control tokens.
Recorded cached-prefix lengths were 30875, 32047, 34013, 35979 and 37945.
Use fixed assistant inserts between requests, temperature 0, seed 12 and a
32-output-token budget. This keeps later benchmark inputs independent of the
candidate's generated answer. New-image encoding is included in prompt time;
an already cached image is a separate case.

Compare full prompt processing time per case and the sum over the five additions.
Their combined 8242 new input tokens are the numerator of incremental throughput.
Report cold input, prompt processing and decode separately. Repeat the original
control near the candidate to measure run-to-run variation.

## Operator comparison, separately from speed

For raw GU/h16 comparison use the existing path with
`MAYA_DS4_FLOW_CPU_GU=2` and the selected compact/wide/coalesced flags. The native
GPU outputs remain live; the alternative is checked in scratch. For vision,
`MAYA_DS4_VISION_SPEED_CHECK=1` enables the reference-owned BF16 comparison.
Keep these runs out of ordinary speed tables.

The deployment measurements are in [BENCHMARK.json](BENCHMARK.json). To benchmark
the receiving revision, build it and compare its native path and candidate using
the same fixtures, profile and shapes.

## Revision and benchmark scope

The current review patch targets v1.1.94 at
`cacbe736262f938ef11fa459d006001da81006f8`.
The measurements above were already recorded on V36 and the merged v1.1.93
application (`4c85ea5bbf54067dc843367c353196f130d0de7c`). They are not v1.1.94
results. The public native diff excludes the separate cache/Direct application
changes present in the measured merge.

The author's `--bench` was replaced by the fixed sequence above because short
independent requests miss the observed continuation slowdown in a long cached
dialogue. New-image and repeated-image work are separate cases. Neither
`--bench` nor `tools/agent_bench.py` was run; this is one sequential conversation.
The measurements do not populate the README's short-request speed table.

The model pack is identified here only as the recorded refined Maya S-compatible
mixed IQ pack. An exact redistributable pack checksum, the complete engine argv,
and the executable fixture harness were not included in the existing public
records. The settings and rendered token counts above are the preserved protocol;
the exact pack checksum and executable fixture harness remain unspecified.
