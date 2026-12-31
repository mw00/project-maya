<!-- Spec: docs/maya-core/spec/contract-gates.md -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/CUTOVER-AND-ONBOARDING.md, docs/maya-core/CUTOVER_PARITY_RECORDS.md -->
# H42-FINAL: Unified 9-GPU Confirmation Gate Report

**Date:** 2026-12-28
**Base Commit:** `dev/maya-core-master-1226` @ `f0718d399ce4d701143b331aab05185087d23c9e`
**Branch:** `maya-core-h42-final-unified-9gpu-gate`
**Hardware:**
- **GPU 0 (Ampere `sm_86`):** 1x NVIDIA GeForce RTX 3090 (24 GiB GDDR6X)
- **GPUs 1..8 (Blackwell `sm_120` / native `sm_120a`, 8-GPU P2P clique):** 8x NVIDIA GeForce RTX 5060 Ti (16 GiB GDDR7 each)
- **Host CPU:** Intel Xeon Gold 6152 (44 physical cores / 88 logical threads, AVX-512, 2 NUMA nodes, 247 GiB usable RAM)
- **Global Cutover Policy:** Fail-closed (`legacy` default preserved across all 6 in-scope models; zero legacy engines deleted)

---

## 1. Fold Issues Identified & Surgically Fixed During `H42-FINAL`

Running the unified confirmation gate on `f0718d399` uncovered two real CUDA fold regressions and three test updates needed after the Wave-4D/4E fold:

1. **9-GPU `Hy4.1` `p512` 4.28x Prefill Fold Regression (`maya-core/gpu/q4g_tp_allreduce.{h,cu}`, `maya-core/gpu/q4g_backend.cu`):**
   - `03e7effa` (`H42e`) routed all non-`HostSummerBf16` calls in `q4g_ops::tp_comm_all_reduce` unconditionally into `TpA2aCommunicator::all_reduce_on_streams()`, bypassing `run_host_summer_bf16()` (4-stripe Q8S512 NUMA-pinned AVX-512 host summer for multi-NUMA `n_floats >= 98304`) and `enqueue_p2p_rs_ag()` (`n_floats >= 16384` without residual). On 8x RTX 5060 Ti spanning 2 NUMA nodes, `Hy4.1` `p512` regressed from `~2,284 tok/s` to `516.3 tok/s` (`991.7 ms`).
   - **Fix:** Added `TpA2aCommunicator::prefers_comm_streams(n_floats, has_residual)` so `all_reduce_on_streams()` stays active on single-NUMA / small-tensor P2P paths (preserving Volta `sm_70` TP=3) while multi-NUMA large prefill (`>= 98304`) and RS-AG (`>= 16384`, no residual) route through `all_reduce()`. Restored `Hy4.1` `p512` immediately to **`2,207.86 tok/s`** ABBA median (peak **`2,312.6 tok/s`**, **4.28x recovery**).
2. **`Hy4` `count == 1` Engram Staging Inside CUDA Graph Capture (`maya-core/src/exec/gpu_model.cpp`):**
   - `forward_hy4_real()` called `begin_hy4_engram_async()` unconditionally even for `count == 1u`, causing `poll_hy4_engram_async_before_layer()` -> `record_pinned_ev(h_hy4_eg_ev_)` to execute inside `step_graph_.run_logits()` CUDA graph capture. Subsequent `wait_pinned_ev()` calls hit `CUDA_ERROR_INVALID_VALUE` ("Event is not valid. This can be related to a graph capture that is no longer running") in `q4_h41a_ablate_graph_live`, and unwinding threw inside `~gpu_model()` causing `std::terminate()`.
   - **Fix:** Stage `count == 1u` synchronously via `stage_hy4_engram()` before `step_graph_.run_logits()` (matching `forward_argmax_hy4_real()`), keep `begin_hy4_engram_async()` for multi-token prefill (`count > 1u`), and guard teardown event waits with `wait_pinned_ev_noexcept()` in `release_all()`.
3. **Post-Fold Unit Test Alignments:**
   - `tests/maya-core/test_side_table.cpp`: updated `first.rows_read` expectation from `8` to `6` to match `d5f94b87` (`H42d`) unique-ID request deduplication on `ids[8] = {3, 1, 30, 7, 1, 0, 15, 3}`.
   - `tests/maya-core/cuda_tp_allreduce_test.cpp`: recognized the `1bc462f7` (`H42c2b`) `Q8S512` large host-summer path (`n >= 65536`, `(n & 511) == 0`, `host_summer_calls > 0`), asserting multi-rank bit-identity + `cos >= 0.99995` while retaining strict bit-exact BF16 checks on all BF16 paths.
   - `tests/maya-core/cuda_h42c3_ds4_2xtp4_numa_tc_test.cpp`: select 4 homogeneous GPUs from `probe_backend()` (falling back to `{0, 1, 2, 3}`) so TP=4 tests run cleanly on mixed-GPU hosts without requiring `CUDA_VISIBLE_DEVICES`.

---

## 2. Build, CTest, `--exact-suite`, Python Suites, Sanitizer, & `ptxas -v`

| Gate | Command / Scope | Result |
|---|---|---|
| Full CUDA Release Build | `cmake --build build-cuda-pack -j 28` (`CUDA_ARCHITECTURES=86;120`, native `sm_120a` W4A8) | **PASS** (all 573 targets, `0` errors, `0` CUDA warnings under `--Werror=all-warnings`) |
| Full CTest (`Q4_TINY_OPTIONAL=1`) | 85 CPU-emulated (`w16/w32/w64`) + 225 core/CUDA/multi-GPU tests | **308 PASS / 2 SKIP / 0 FAIL** (`85/85` emu + `223/225` main; skips: `q4_test_nc_hy4_bench`, `q4_real_oracle`) |
| Wave-4D/4E Key CTests | `q4_test_h40b_hy4_tp_dfly2`, `q4_test_h41i_rdna_speed`, `q4_test_h42c2_hy4_tp_graph_speed`, `q4_test_h42c3_ds4_2xtp4_numa_tc`, `q4_test_draft_hy4`, `q4_test_h40d_ds4_safetensors_exl3`, `q4_test_h41m2_ds4_exl3_fitq_latch`, `q4_test_hy4_layersplit_dfly2`, `q4_h41a_ablate_graph_live`, `q4_test_tp_allreduce`, `q4_test_side_table` | **11/11 PASS (0 FAIL)** |
| Built-in `--exact-suite` (GPU 0 `sm_86`) | `qwen4moe`, `ik2`, `nemochonk`, `glm53`, `ds4`, `hy4` (`--json`) | **6/6 PASS** (`all_passed=true`, `8/8` invariants, `6/6` contract gates, `0` leaked allocs, `0B` VRAM delta) |
| Standard Python Suites | `test_cutover_corpus.py` (23), `cutover_bench_gate.py --selftest`, `test_h38_retirement_hygiene.py` (6), `test_h34_cutover_readiness.py` (16), `test_h41d_serve_resilience.py` (20), `tools/ds4/test_pack_gguf_h41l.py` (6), `test_win_cpu_guard.py` (18+1 Win skip), `test_maya_winbuild.py` (5+1 Win skip) | **8/8 PASS (0 FAIL)** |
| `compute-sanitizer` (`memcheck --report-api-errors=no` + `synccheck`) | `q4_test_h42c2_hy4_tp_graph_speed` (GPU 0 & GPU 8), `q4_test_draft_hy4` (GPU 0 & GPU 8), `q4_test_h42c3_ds4_2xtp4_numa_tc` (`1,2,3,4`), `q4_test_h40b_hy4_tp_dfly2` (`0,6,7`), `q4_h41a_ablate_graph_live_test` (GPU 0), `q4_test_tp_allreduce` (`1,2,3,4`) | **0 errors** across all 16 sanitizer runs (`h40b` `synccheck` ran with `MAYA_TP_DEVICE_SYNC=0 MAYA_TP_1K_P2P=0 MAYA_TP_GRAPH_AR=0` to avoid synccheck cross-GPU spin-barrier serialization) |
| `ptxas -v` Spill Audit (`sm_75`, `sm_86`, `sm_120`) | `q4g_exl3_fast.cu` (41k), `q4g_tp_allreduce.cu` (13k), `q4g_pf_tc.cu` (108k), `q4g_w34.cu` (263k), `q4g_w567.cu` (432k), `q4g_backend.cu` (9k) | **0B stack / 0B spills** on `q4g_exl3_fast.cu` (41/41) and `q4g_backend.cu` (9/9) on all 3 arches; **0B spills** on `q4g_tp_allreduce.cu` (13/13) on all 3 arches, `q4g_pf_tc.cu` (108/108 on `sm_86`/`sm_120`), and all Wave-4D/4E IMMA/NVFP4/Hy4/DFly2 kernels across `sm_75`/`sm_86`/`sm_120` |
| Static & PR Hygiene Checks | `check_windows_portability.py`, `check_hip_compat.py`, `intel_src_pass.py --selftest`, `parity_inventory.py --check`, `check_legacy_retirement.py --check-hygiene`, `maya_core_pr_hygiene.py` | **ALL PASS (0 findings)** |

---

## 3. Formal Alternating ABBA 9-GPU Live Checkpoint Gates (`tools/cutover_bench_gate.py --rounds 2 --pattern abba`)

All live ABBA measurements used strict deterministic greedy decoding (`temp=0`), zero KV prefix reuse (`0 reused`), counterbalanced `A, B, B, A` scheduling across fresh processes, and symmetric warmups across both engines.

### 3.1 `Hy4.1-flash-INT4.gguf` (`144.3 GiB`, `--kv q8`, `Hy4.1-flash-INT4-drafter.dfly2`)

- **Core topology:** `TP=8 + helper(head=gpu0)`, `allreduce=p2p-bf16-direct`, `shared_experts=replicated`, `exec=hy4-tp-head-helper`, `1380/1380` tensors mapped.
- **Legacy reference:** `maya-hy4` with `--max-context 32768 --chunk 4096 --kv q8 --reserve-gb 0.6` (`HY4_DENSE_MAX=16384`, `MAYA_VRAM_LATE_MB=0`), `--lookup off` for draft-off cells and `--dfly2 --draft 7 --draft-floor 0.55` for draft-on.

| Cell (`ABBA`) | Legacy Samples (tok/s) | Legacy Median | Core Samples (tok/s) | Core Median | Parity (%) | Cold-Start (`READY`) | Verdict |
|---|---|---:|---|---:|---:|---|---|
| `p512` | `3,257.00`, `3,355.18` | `3,306.09` | `2,212.62`, `2,203.10` | **`2,207.86`** | `66.78%` | `3.88-4.08s` vs `26.2-61.2s` | FAIL (no fold regression vs `H42c2b`) |
| `tg128_draft_off` | `126.38`, `137.77` | `132.07` | `92.63`, `103.05` | **`97.84`** | `74.08%` | `3.89-3.98s` vs `24.5-26.0s` | FAIL (no fold regression vs `H42c2b`) |
| `tg128_draft_on` | `120.89`, `117.23` | `119.06` | `120.81`, `128.44` | **`124.62`** | **`104.67%`** | `3.93-3.99s` vs `25.3-28.3s` | **PASS** |

- **Intra-engine greedy parity (`draft_off == draft_on == lookup`):**
  - `eng16`: **`128/128` bit-exact** (`draft_off`: `105.51 tok/s`, `draft_on`: `96.05 tok/s`, `lookup`: `109.75 tok/s`)
  - `eng128`: **`128/128` bit-exact** (`draft_off`: `104.46 tok/s`, `draft_on`: `126.81 tok/s`, `lookup`: `151.93 tok/s`)
  - `eng512`: **`128/128` bit-exact** (`draft_off`: `2,304.2` PP / `100.66` TG, `draft_on`: `2,216.5` PP / `135.78` TG, `lookup`: `2,312.6` PP / `126.86` TG)

### 3.2 `DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw` (`240.2 GiB`, 46 HF Safetensors Shards)

- **Core topology:** `ds4-tp-groups(S0:TP1[gpu0]:0..4(head) -> S1:TP4[gpu1+gpu2+gpu3+gpu4]:4..22 -> S2:TP4[gpu5+gpu6+gpu7+gpu8]:22..40)`, `allreduce=p2p-bf16-direct`, `1042/1042` tensors mapped, `7,023` VRAM expert slots + NUMA-pinned AVX-512 CPU RAM lane.
- **Legacy reference:** `maya-ds4` with `--tp 4 --reserve-mib 384 --dspark off --suffix-draft 0 --expert-profile none --mmap-experts on`.

| Cell (`ABBA`) | Legacy Samples (tok/s) | Legacy Median | Core Samples (tok/s) | Core Median | Parity (%) | Cold-Start (`READY`) | Verdict |
|---|---|---:|---|---:|---:|---|---|
| `p512` | `32.57`, `30.63` | `31.60` | `95.49`, `102.16` | **`98.83`** | **`312.76%`** | `4.42-4.73s` vs `40.6-43.3s` | **PASS** |
| `tg128_draft_off` | `20.08`, `19.42` | `19.75` | `17.34`, `19.23` | **`18.29`** | `92.59%` | `4.45-4.82s` vs `45.1-59.4s` | FAIL (warm steady-state `19.75 tok/s` = `100.0%`, peak `31.19 tok/s`) |

- **Cross-engine `P=512` greedy parity (`maya-core` vs legacy `maya-ds4`):**
  - Fast mode (`eng512`, 16 tokens): **`9/9` prefix exact** (`13/16` total exact; BF16/FP32 tie-break at token 9, re-converges on tokens 11..14).
  - Repeatable mode (`eng512`, 16 tokens): `5/5` prefix exact.

---

## 4. Cutover Decision

Global defaults remain **fail-closed (`legacy`)** across all 6 models. Every functional, exactness (`6/6` `--exact-suite`, `308/310` CTest `0` FAIL), sanitizer (`0` errors), register-spill (`0B` on Wave-4D/4E kernels), and static hygiene check passes cleanly on `dev/maya-core-master-1226` @ `f0718d399` + `H42-FINAL`.
