# Mistral 5 Nano 95B — KVarN and FP16 precision tail

Implement opt-in KVarN and Q8 with an FP16 precision tail (PT) for the
eight sparse CUDA trunk layers. Keep index keys and rewritable MTP cache at
Q8, preserve GDP state and leave the plain Q8 control profile unchanged.
See [engine flags and standalone checks](FLAGS.md#nemochonk-cuda-cache-options).

Use **K4V4, K5V5 and K6V6 at PT 0 and 1,024** for short comparisons with
plain Q8 and Q8+PT 1,024. Other valid tails remain supported and covered by
correctness tests. Reserve the full 7×7 model comparison for final validation.
No speed, quality or 512K result follows from implementation alone.

The original plan and historical line numbers refer to `a7df15f4`. The
implementation is based on `48e7fc22`. Open boxes identify checks to verify.

## What carries over from Qwen4

**Coverage.** [PR #1938](https://github.com/mw00/project-maya/pull/1938)
and [Qwen4 cache options](QWEN4.md) distinguish three kinds of evidence.

| Scope | Qwen4 evidence |
| --- | --- |
| Compiled pairs | 17 by default, 28 (K ≥ V) with `Q4_KVARN_K_GE_V`, 49 with `Q4_KVARN_ALL_PAIRS` (takes precedence). These are Qwen4 build flags. |
| CUDA correctness | 49 ordered pairs × four tails × two attention paths, resident vs streamed with prefetch off/on. |
| 64K quality | 19 pairs (17 default plus 5/3 and 4/2) × PT {0, 1024}, plus Q8, K8V4 and Q4_0 at both tails and one F16 reference. Total 45 rows. |

**Equal memory can give different quality.** The PR's Qwen4-35B IQ4_XS
WikiText-2 matrix at requested PT 1,024 shows why each split needs its own row.

| Planned KV MiB | K/V | Mean KL from F16 | Same-cost K/V | Mean KL from F16 |
| ---: | --- | ---: | --- | ---: |
| 576.25 | 6/4 | 0.010322 | 5/5 | 0.009226 |
| 656.25 | 7/5 | 0.008516 | 6/6 | 0.007784 |

Those runs used prefill 512, 131,068 scored positions, no MTP or streaming
and the same data for selection and evaluation. PP included logits transfers,
with concurrent jobs on separate cards. The matrix supplies no TG comparison.
At matched requested PT, KVarN also retains the open group in FP16.

The [paired MTP measurements](qwen4moe/KV_BENCHMARKS.md) showed a reversal
in quality ordering between Q8/Q4_0 and 6/4 at prefill 2,048 when moving
from PT 128 to 1,792. Both tails fit Qwen4's 4,096-cell ring.
NemoChonk uses its own ring sizing and a Q8 control for both K and V.

**Reusable contracts.** See
`src/qwen4moe/q4_kv_config.h:14–33,126–147`, `q4_kvarn.h:18–30`,
`gpu/q4a_common.h:205–215` and `gpu/q4k_attn_packed.h:204–245`. Reuse the
tile layout, fitting, rotations, pair validation and per-query precision rule.
Qwen4's packed prefill assumes four-token QSA pools (`gpu/q4g_attn_pf.cu:125–127`).
NemoChonk instead selects individual rows by index. Port the math into its own
attention paths and verify it against unpacked reference rows.

**Historical Qwen4 settings issue (out of scope).** The engine accepts `q4` as `q4_0`
(`q4_kv_config.h:102`). In `serve/models.py:812–814,1035–1044`, run
`shown_settings(cfg)` then `apply(cfg, {})` with
`cfg = {"exe":"maya-qwen4moe","args":["--max-context","32768","--kv","q4"]}`.
The displayed and saved value becomes `f16`. Bare `q4_0` and explicit KVarN/PT
survive. `tools/qwen4moe_setup.py:590–600` misses the bare alias and
`kv_in_args` refuses it. Track alias recognition and round-trip tests in
`serve/test_qwen4moe_models.py` and `tools/test_setup_qwen4moe.py` separately.
The custom-profile planner's Q8 fallback cannot measure packed allocations.

## Control and memory accounting

- [ ] **A · Runtime** — Reproduce the original Mistral 5 Nano 95B UD-Q8_K_XL
  control in isolation. The historical profile selected CUDA GPUs 0,1, one
  slot, 524,288 positions, Q8, automatic streaming and drafting, a separate
  Q8 MTP sidecar and `--ablate-default off`. Its saved executable revision
  was unverified. Record sanitized arguments, build and model hashes, source
  revision, build options, driver and devices. Verify actual layer placement
  or tensor parallelism (TP), residency, index placement, prefill size and
  active MTP in logs. Compare formats on the same build and resolved settings.

### Shape and memory check

The original GGUF headers reported `nemochonk`, 40 trunk layers, 32 GDP and eight sparse
MQA layers with 16 query heads, one KV head and 256-wide K and V. The indexer uses
four 128-wide heads and top-k 2,048. The MTP sidecar adds one sparse layer.
Derive the mask from `head_count_kv` (`src/nemochonk/nc_model.cpp:289`).

At 524,288 positions, one full copy per layer and one slot, Q8 uses 544 K+V
bytes and 136 index bytes per layer per token (`maya.py:993–996`). Each KVarN
tile holds 128 tokens × 128 channels and costs `768 + 2048 × bits` bytes.
Two slices each for K and V give `24 + 32 × (Kbits + Vbits)` bytes per row.

| Trunk | K+V bytes | Eight trunk layers with index + one Q8 MTP, MiB |
| --- | ---: | ---: |
| Q8 | 544 | 3060 |
| KVarN, sum S = Kbits + Vbits | 24 + 32 × S | 980 + 128 × S |
| Range over S = 4…16 | 152–536 | 1492–3028 |

Use the 13 sums for payload estimates only. Keep all 49 pairs distinct.
PT, open groups, staging, rounding and replication can erase nominal savings.
**Historical TP accounting risk.** In the original
`src/nemochonk/gpu/nc_gpu_backend.cu`, lines 24401 and 24769–24774 counted
MTP once while 26909–26924 and 26953–26958 allocated it per rank alongside
replicated trunk KV. For nonstreaming TP2 with MTP the predicted discrepancy
was 17 vs 18 full Q8 copies, 5,780 vs 6,120 MiB. Check current allocation
counters on that topology before trusting aggregate totals.

## Implementation checks

- [ ] **B · Configuration** — Verify the shared
  [cache descriptor](../src/nemochonk/nc_kv_config.h) against the CLI,
  backend and memory planner. The extended CUDA argument
  templates are `--kv q8 --kv-tail <N>` and
  `--k kvarn<K> --v kvarn<V> --kv-tail <N> --kv-kvarn-iters <I>`.
  Replace the control cache flags as a unit. Require both KVarN sides, each
  2–8 bits, 8 or 16 passes and PT in multiples of 128 within context.
  Use one ordered-pair predicate for validation, kernel dispatch and a
  machine-readable capability list modeled on `maya-qwen4moe --kv-capabilities`.
  Require all 49 entries on the target CUDA build. Record backend, head width,
  fits, tail step and routes. Reject unsupported combinations,
  backends and shapes before allocation. Preserve existing auto F16→Q8 conversion,
  CPU/HIP/SYCL behavior and defaults. Check parser tests, format identity
  and byte counts for each buffer, rank and slot.

- [ ] **C · CUDA** — Verify Q8+PT and dispatch K and V widths
  independently from B's list across all storage and attention paths.
  Preserve order even for equal byte counts. Split trunk,
  index and MTP storage explicitly at `alloc_seq`, `run_sparse_kv` and
  `run_sparse_kv_tp_dev` (26866, 32813, 33968). Keep Q8 index scoring and
  MTP writes independent even where they share helpers. Check `ring_rows` for
  extended formats. Round PT + 8 rollback rows + 127 rows for KVarN
  (zero extra for Q8+PT) up to 128 and cap at context. Plain Q8 has no ring.
  Attention reads the current append directly from the K/V workspace.
  Verify `prepare` → attention → `retain` even for appends larger than the ring.
  Seal complete 128-row groups. For zero-based query `q` and visible absolute
  row `c <= q`, read FP16 for KVarN when `c >= q - q % 128 - PT`, including
  the open group at PT zero. Q8 uses `q - c < PT`. Never choose by batch end
  or by rank in the selected list.

  In `run_sparse_attn_core` (32516–32712), handle contiguous prefill through
  2,048 visible rows, arbitrary top-k gathers thereafter and split-K decode.
  Rotate post-RoPE queries for packed keys only, use one softmax across both
  sources and inverse-transform only the packed value contribution. Avoid full
  cache expansion. Cover TP-local heads, device `d_pos0` and graph keys
  (35707–35722). Compare kernels against a slow unpacked oracle
  with identical selected IDs and causal masks.

- [ ] **D · State** — Verify tile-aware copy and truncation,
  streamed backing and resident storage, host index placement and transfer
  fences. Count both copies and charge the FP16 ring only on the resident side.
  On rejection or rewind, invalidate affected fits and reopen from original
  FP16 rows. Replay from a valid earlier prefix when those rows have expired.
  Never reuse fits influenced by a discarded suffix. Preserve GDP and MTP's
  one-row lag. Check extended `NCRF` v3 restore points and `NCSG` v2
  full state against the cache identity and keep keys. Verify sealed tiles
  and the logical live suffix (PT plus the incomplete group for KVarN),
  including after wrap. Reject incompatible restores and retain v2/v1
  reads for unchanged modes. Compare replay and restart results.

- [ ] **E · Setup** — Verify B's accounting in `maya.py:1001–1023,16228–16230,16461–16469`.
  Preserve the complete custom profile through `serve/models.py:819–822,1075–1079`
  and `serve/web/models.js:730,752`. Test load, unrelated save, setup rerun,
  swapped asymmetric pairs, explicit reset to Q8 and invalid profile errors.
  Compare emitted arguments to B's resolved descriptor. Keep custom options opt-in.

- [ ] **F · Test** — Check `tools/nemochonk/make_tiny_gguf.py`
  with a 256-wide MQA, index 4×128, top-k 2,048 fixture alongside the existing
  128-wide case. Check that the capability list, parser and kernel coverage
  exactly match the 7×7 product. Reject out-of-range bits and mixed formats.
  Check small codec and attention oracles across the ordered pairs and both
  fit counts. Include PT zero, nonzero tails, group boundaries, contiguous
  prefill and selected reads past PT. Reject restores with swapped asymmetric
  widths even when payload sizes match.

  Separately exercise ring wrap, 127/128/129, 2047/2048/2049, boundary appends,
  eight-token verification with partial rejection, deep rewind, slot copy,
  parking, restart and incompatible state. Compare graph on/off, streamed/resident,
  single GPU/TP and MTP/plain against fresh replay for the **same format**.
  Require exact codec bytes and deterministic greedy replay, finite logits and
  numerical agreement with the oracle under tolerances fixed before testing.

  Existing regression commands from the repo root use the built executable
  and standalone test build directories supplied as PowerShell variables.

  ```powershell
  python tests/nemochonk/test_kv_dynamic.py --engine $Engine --backend cpu
  python tests/nemochonk/test_kv_dynamic.py --engine $Engine --backend cuda --gpus 0
  ctest --test-dir $NcBuild -C Release -R 'nc_test_(engine|ablate_engine|slot_keep)$' --output-on-failure
  ctest --test-dir $Q4Build -C Release -R 'q4_test_(kv_config|kv_layout|kv_state|kvarn|kvarn_gpu|packed_attn)$' --output-on-failure
  ```

  Run `nc_test_state_io <tiny_model.gguf> --device 0` on the generated fixture.
  Verify `q4_test_kv_config` reports 49 in the Qwen4 all-pairs build.
  Record missing targets and skips separately.

## Short validation

- [ ] **G · Smoke checks** — After targeted correctness checks, run repeated
  cold 4K input / 64 output requests for the three symmetric pairs and Q8
  at PT 0 and 1,024. Use 16 fitting passes for KVarN. Add 8K / 128 only as
  needed. Compare prompt processing (PP), generation (TG) and allocated bytes
  under matched placement. Check stop reasons, token reuse, repeated output,
  nonfinite scores and errors. Keep failed runs visible. Use identical short
  teacher-forced samples for quality feedback. The optional
  [quick timing helper](../tools/nemochonk/kv_quick.py) requires a specific
  local control manifest and measures serving only.

## Evidence required for claims

- [ ] **H · Final validation** — Once F passes and the build is stable,
  validate the 49 ordered pairs at 16 passes and
  PT 0 and 1,024, plus Q8 at both tails. Distinguish compiled, tested,
  failed, skipped and unmeasured configurations. Keep input hashes, logs
  and raw measurements. Report gaps against plain and matched-PT Q8.

  **Quality and errors.** Compare identical held-out positions against an
  F16-cache reference with drafting off. Report weighted mean KL(F16 ‖ test),
  post-2,048 KL, p99 and maximum errors, nonfinite scores and degenerate
  output. Test retrieval with fixed answers at matched depths.

  **Speed and memory.** Use four paired serving rounds alternating AB/BA
  with fresh processes, warm-up and identical cold 8K prompts within pairs.
  Report PP and TG separately for 128 and 768 outputs. Account for reuse,
  early stops and draft acceptance. Match capacity, slots, residency and
  drafting. Compare total GPU and host cache bytes for scoring and serving
  separately, including replication, staging, padding and metadata. Count
  mapped bytes once. Record peak device and host memory independently.

  **Changing the Q8 profile** requires strictly lower held-out mean KL,
  no higher cache allocation in either workload, PP and TG each at least
  90% of plain Q8 at each output length, and retrieval at least as good at
  every depth. Resolve tail errors and degenerate output before promotion.
  A **512K recommendation** also requires paired near-capacity speed, memory
  and retrieval checks under the actual automatic policies. Report the
  deepest completed prompt with generation and draft headroom. Allocating
  524,288 positions alone cannot establish near-capacity performance.

## Implementation verification

Engine `d367dd4d` and scorer `f3d66169` (SHA-256 prefixes), two RTX 3090s.
NemoChonk passed 13/13 CTests and the Qwen4 regression subset passed 6/6.
**F remains open.** At 2,049 prompt tokens, single-GPU and TP replay diverged
at output index 5 for both K4V3 PT 2,048 (16 passes) and F16.

Serving used a 32,768-token capacity, MTP and two cold 8,192/128 requests
per row after warm-up. PP and TG ratios use plain Q8 PT 0 (1,986.59 and
85.15 tokens/s). Cache sums GPU allocations including index and MTP.
Separate scoring used 8,191 positions and the same build's F16 reference.

| KV (16 passes for KVarN) | PT | Cache MiB | PP × | TG × | Mean KL(F16 ‖ test) |
|---|---:|---:|---:|---:|---:|
| Q8 | 0 | 191.25 | 1.000 | 1.000 | 0.00040602 |
| Q8 | 1,024 | 200.25 | 0.963 | 1.024 | 0.00032019 |
| K4V4 | 0 | 127.25 | 0.955 | 1.006 | 0.00229950 |
| K4V4 | 1,024 | 135.25 | 0.939 | 1.045 | 0.00109421 |
| K5V5 | 0 | 143.25 | 0.936 | 1.035 | 0.00103730 |
| K5V5 | 1,024 | 151.25 | 0.942 | 1.042 | 0.00059979 |
| K6V6 | 0 | 159.25 | 0.953 | 1.024 | 0.00064311 |
| K6V6 | 1,024 | 167.25 | 0.962 | 1.001 | 0.00045220 |

GPU expert slots varied from 9,008 to 9,030 across rows. All six KVarN
rows had higher KL than plain Q8. Only the earlier build ran the full 7×7
model matrix. F16 logits differed across builds, while a same-build replay
matched all 8,192 rows bit for bit. These checks do not justify promotion.

At 524,288 positions, measured GPU cache was 3,060 MiB for plain Q8,
2,006 MiB for K4V4 PT 0, 2,262 MiB for K5V5 PT 0 and 2,526 MiB for
K6V6 PT 1,024. Each served only 512 input and 32 output tokens, leaving
near-capacity speed, memory and retrieval unverified.

### G · Matched placement at 4,096/64

With `--layer-split 18,22` and `MAYA_NC_GPU_EXPERTS_VRAM=55` in
`kv_matrix.ENV`, every run placed 6,820 expert slots in VRAM, 7,516 in RAM
and none on SSD. Each row aggregates two cold prompts after warm-up on
the same engine with MTP and 32,768 positions. All 16 requests reached
64 output tokens with zero reuse.

| KV (16 passes for KVarN) | PT | GPU cache MiB | PP tokens/s | TG tokens/s |
|---|---:|---:|---:|---:|
| Q8 | 0 | 191.25 | 1790.29 | 78.73 |
| Q8 | 1,024 | 200.25 | 1744.02 | 79.59 |
| K4V4 | 0 | 127.25 | 1663.35 | 78.73 |
| K4V4 | 1,024 | 135.25 | 1707.31 | 81.06 |
| K5V5 | 0 | 143.25 | 1709.09 | 79.60 |
| K5V5 | 1,024 | 151.25 | 1716.43 | 80.42 |
| K6V6 | 0 | 159.25 | 1714.81 | 80.59 |
| K6V6 | 1,024 | 167.25 | 1724.20 | 78.75 |

Each profile, including Q8, repeated its most frequent eight-token sequence
four times on the second prompt. None repeated on the first. These timings
cover only short requests with fixed placement. Separately, fresh replay
passed within each topology at all seven prompt lengths. The direct
single-GPU versus TP mismatch at 2,049 tokens remains open.
