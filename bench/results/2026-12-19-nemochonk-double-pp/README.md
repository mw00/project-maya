# NemoChonk prompt-processing optimization

Work is isolated on `nemochonk-double-pp`, based on `nemochonk-upstream-speed` at
`3fb7fee60c36d8ca794bb46e4c835a0b53f9fc39` (upstream v1.2.30 plus the existing speed commits).
The persistent checkout is `/run/media/benjamin/BHOME/projects/maya-nemochonk-double-pp`. The temporary benchmark build has expired. Build from the persistent checkout using the commands below.
Implementation commit: `29fbcdc7b9b9d15717dcdf5fe03fac7fd0bac2e4`.
Nothing is pushed and the user's existing checkouts are unchanged. The tested
executable was built before committing; its INFO version contains the baseline
Git suffix. `build-provenance.json` identifies the optimized binary and records
source hashes verified against the implementation commit.

## Changes

1. HIP dense Q3_K/Q4_K/Q6_K prompt products use a 64x64 WMMA tile, decode weights
   into shared FP16 tiles and accumulate in FP32. This replaces repeated eight-token
   DP4A products for T>=32 on supported RDNA devices. It handles output/token tails,
   input/output strides and fused clamped ReLU2. It allocates no additional VRAM.
   The one-token GPU GEMV path remains the existing implementation.
2. The CPU tier advertised AVX2, but Q3_K/Q4_K expert dot products still used scalar
   loops. Runtime-dispatched AVX2 kernels now share decoded weights across up to
   eight tokens, reuse activation sums across Q4_K weight rows and retain the scalar
   integer sums and FP32 accumulation order. Other formats and non-AVX2 CPUs retain
   their existing dispatch. Larger CPU scratch buffers accommodate the eight-token
   batch, including NUMA activation copies.
3. Staging calibration follows the runtime transfer path: directly registered,
   single-NUMA RAM uses direct H2D copies; other configurations use the existing
   pinned bounce buffers. The old probe charged the bounce-buffer memcpy even
   when runtime skipped it. The WMMA probe now uses up to 32 pairs/expert instead
   of 160 in this model's old probe. The split solver scales compute estimates
   above the probe density and follows FIFO GPU batches, preserving the legacy
   solver for costs without a density measurement.
4. `MAYA_NC_PPROF=1` reports prompt phase timings. Prompt calls without logits now
   finish their timing range before the one-token head call resets it. Profiling
   events are released at backend destruction.

Both compute optimizations are enabled by default where supported. To compare
with the old compute paths independently, set `MAYA_NC_KQUANT_PREFILL=0` or
`MAYA_NC_CPU_KQUANT_AVX2=0`. `MAYA_NC_PIN_RAM=1` uses the existing RAM registration
feature; it is also the engine default. `MAYA_NC_PIN_DIRECT=0` retains bounce-buffer
DMA when investigating transfer behavior. These switches are read once per process.

## Measurement controls

- RX 7900 XTX (`gfx1100`), Ryzen 9 3900X; 12 CPU threads, one GPU.
- `NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q3_K_M.gguf`, 47,567,111,936 bytes.
- 32,768 context, F16 KV, 2.5 GiB reserve, 4096 prefill chunk, drafting off.
- Exactly 1000 input IDs and 256 generated tokens, greedy, no reused prefix.
- Every run starts a fresh process. PP excludes startup; startup time is retained.
- Each process reads a private, read-only copy of `initial-profile.nc_eprof`.
  The supplied expert profile is identical across A/B cases and is not trained
  during the experiment. Source provenance is in `profile-source.json`.
- Three prose pairs run in A/B, B/A, A/B order. The code fixture is a separate
  one-run check for each engine. Scripts reject incomplete 1000+256 cases.
- JSON files include executable, fixture and initial-profile SHA-256 values;
  `.stdout` and `.stderr` retain protocol, memory fit and stage calibration details.
  `host.json` records CPU/compiler/platform details.

`prompt-1000.ids` is the first 1000 tokens of
`project-maya-main/data/glm-dsa/bench-corpus/prompt_4k.txt` (synthetic prose).
`prompt-code-1000.ids` is the first 1000 tokens of
`src/nemochonk/nc_cpu_iq_moe.cpp` at the baseline commit. Both use the local
NemoChonk Tekken tokenizer through `tools/strata_tokenizer.py`, with no chat wrapper.
These are new fixtures, not a reconstruction of the user's earlier 67–72 TG test.

## Results

| Fixture | Baseline PP | Candidate PP | PP gain | Baseline TG | Candidate TG |
|---|---:|---:|---:|---:|---:|
| Prose, median of 3 | 343.5 | 1081.1 | 3.15x | 26.9 | 36.1 |
| Code, 1 pair | 345.7 | 1139.3 | 3.30x | 53.4 | 64.6 |

All rates are tokens/s. Prose PP ranges were 299.2–401.3
for baseline and 1012.6–1134.2 for the candidate.
Even the slowest candidate is 2.52x the fastest baseline.
Every final run generated 256 tokens with 1000 input tokens and zero prefix reuse.

Final repeated measurements are recorded in `summary.json` and `final-*.json`.
The earlier compute-only candidate is preserved in `phase1`: median PP was 650.6
versus baseline 406.2, despite an exploratory pair suggesting a larger ratio.
That prompted the staging investigation instead of treating the first result as
proof of doubling.

The corrected calibration's separate profiling run (`cal-pinned-r1`) measured
1079.9 PP and 35.2 TG. Its prompt phase time was 830 ms, including 556 ms in MoE.
The earlier tiled/initial-AVX2 profiling run spent 1539 ms in MoE. These diagnostic
runs support the bottleneck explanation; final performance claims use the repeated
unprofiled runs, not these individual profiles.

Rejected experiments remain in the research logs in the original workspace:
forcing all prompt experts through GPU, disabling staging or early overlap,
larger K tiles, an FP16 weight-strip buffer, and arbitrary staging cost multipliers.
They are excluded from the delivered implementation.

## Correctness and limits

`nc_test_iq_gpu` checks all existing CPU/GPU quant formats, grouped experts,
embeddings and the new dense kernel against a CPU reference with FP16-rounded
operands and double accumulation. New cases cover Q3_K/Q4_K/Q6_K, T=32/65/129,
N=67 tails, padded strides, both activation epilogues and unsupported-shape fallback.
The new kernel's reference limits are RMS-relative <=2e-5 and absolute error
<=0.001 + 2e-4 times the reference peak.

Twenty CPU result digests compare the new AVX2 path with the previous scalar
Q3_K/Q4_K path using the same activation quantizers. They include mixed formats,
multiple superblocks, residual batches, and one/two NUMA pools. The digests match
bit for bit. `nc_test_cpu_moe` also exercises the density-aware FIFO split with
an analytically calculated expected result and retains the legacy solver tests.

`test_iq_engine.py` checks end-to-end CPU/HIP parity, RAM copying and CPU experts,
SSD offload/promotion and greedy MTP parity. `check_final_logits.py` compares full
real-model next-token distributions at 128/513/1000-token prefixes of both fixtures.
All six prefixes had finite logits and identical top tokens. Maximum baseline-to-candidate KL was 0.00347 or less. Those six points are a numerical sanity check, not a perplexity or task-quality
study. The GPU prompt path uses different arithmetic from the old Q8-activation
DP4A path, so identical generated text is not promised. It does not prune experts
or drop prompt tokens.

Measurements establish performance on this model, hardware and context. Other
GPUs, long contexts and other quant mixes have not been performance-qualified.

## Reproduce

Build the candidate from this branch and the baseline from the commit above,
using the same compiler and CMake options for both:

```sh
cmake -S /run/media/benjamin/BHOME/projects/maya-nemochonk-double-pp/tests/nemochonk -B /tmp/maya-nc-pp-build \
  -DMAYA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/maya-nc-pp-build --target maya-nemochonk nc_test_iq_gpu nc_test_cpu_moe -j3
```

Run the benchmark from the artifact directory's parent checkout (paths may be
changed to the local baseline, candidate and GGUF). Python 3 is sufficient for
benchmarking; distribution checks and the end-to-end test also require NumPy.

```sh
python3 bench/results/2026-12-19-nemochonk-double-pp/bench_final.py \
  --baseline /tmp/maya-nc-baseline \
  --candidate /tmp/maya-nc-pp-build/maya-nemochonk \
  --model /run/media/benjamin/BHOME/projects/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q3_K_M.gguf
```

Validation commands:

```sh
/tmp/maya-nc-pp-build/nc_test_cpu_moe
/tmp/maya-nc-pp-build/nc_test_iq_gpu --threads 12
MAYA_NC_CPU_KQUANT_AVX2=0 /tmp/maya-nc-pp-build/nc_test_iq_gpu --cpu-only --cpu-digest
/tmp/maya-nc-pp-build/nc_test_iq_gpu --cpu-only --cpu-digest
python3 tests/nemochonk/test_iq_engine.py --engine /tmp/maya-nc-pp-build/maya-nemochonk
```

The CPU digest lines from the two commands must match. `--bench-cpu` and
`--bench-prefill` expose the corresponding CPU and GPU microbenchmarks.
