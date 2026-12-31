<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/contract-gates.md -->
<!-- References: docs/maya-core/CUTOVER-AND-ONBOARDING.md, tools/maya_core_cutover.py -->
# Maya-Core 6-Model Cutover Parity Records

These records describe the pre-retirement comparison runs. For current launch and rollback behavior, see the [source retirement checklist](LEGACY_RETIREMENT_CHECKLIST.md).

**Date:** 2026-12-28
**Unified Baseline:** `dev/maya-core-master-1226` @ `d68073f34` (post-Wave-4D/4E cross-toolchain micro-fold uniting 9-GPU `H42-FINAL`, AMD ROCm 7.14, Volta `sm_70`, and 3-toolchain Windows MSVC/CUDA + Intel Arc B580 SYCL; Phase 5B hardening rooted at `6f038a7f5`; final `v2.0.0` RC gate `[PHASE 6 PENDING]`; see [`docs/maya-core/H42_FINAL_UNIFIED_REPORT.md`](./H42_FINAL_UNIFIED_REPORT.md))
**Cutover Policy Evaluator:** [`tools/maya_core_cutover.py`](../../tools/maya_core_cutover.py) (global defaults remain fail-closed `legacy` until explicit owner `v2.0.0` go; supports both `retain-out-of-scope` and post-retirement `full-1a` modes with versioned archived `v1.2.45` comparison records at `https://github.com/mw00/MayaEngine/releases/tag/v1.2.45`)
**Primary Measurement Rig (9-GPU NVIDIA Ampere + Blackwell):**
- **GPU 0 (Ampere `sm_86`):** NVIDIA GeForce RTX 3090 (24 GiB GDDR6X, measured D2D ceiling **835 GB/s**, spec 936 GB/s)
- **GPUs 1..8 (Blackwell `sm_120` / native `sm_120a`, 8-GPU P2P clique):** 8x NVIDIA GeForce RTX 5060 Ti (16 GiB GDDR7 each, measured D2D ceiling **386-390 GB/s**, spec 448 GB/s)
- **Total Usable VRAM (`maya-core --probe --json`):** `142,201 MiB` across 9 CUDA devices (`23,121 MiB` GPU 0 + `8 x 14,885 MiB` GPUs 1..8)
- **Host CPU:** Intel Xeon Gold 6152 (44 physical cores / 88 logical threads, AVX-512, 2 NUMA nodes, 253 GiB RAM, NVMe `nvme0n1`, measured DRAM `memcpy` ceiling **30.13 GB/s**)
- **Cross-Platform Confirmation Gates (Verified on `d68073f34` and folded source gates):**
  - **AMD ROCm 7.14 (`Gorgon Halo (192 GB unified)` `gfx1151` + `RX 7900 XTX` `gfx1100`, final micro-fold `d68073f34`):** `573/573` `build-q4-hip`, `345/345` `build-hip`, `275/275` `build-cpu` (`0` errors), `217/217` single-GPU CTests on both GPUs, `29/29` dual-GPU CTests, `189/189` CPU + `202/202` CPU-EMU, `17/17` `q4_golden`, `12/12` `--exact-suite` (`6 HIP + 6 CPU`), and `128/128` live NVMe `off == draft` exact parity on `Hy4.1-Flash` 1-GPU (`35.05 tok/s`, `1.65x`), `Hy4.1-Flash` 2-GPU `--layer-split 35,7` (`41.64 tok/s`, `1.88x`), and `GLM-5.3-Flash` 1-GPU (`28.56 tok/s`, `1.71x`).
  - **3-Toolchain Windows MSVC + CUDA 12.9 (`sm_89`) & Intel Arc B580 SYCL (Windows + WSL2, `d68073f34`):**
    - Windows MSVC 19.44 + CUDA 12.9 (`sm_89`): `0` errors (`maya-core.exe`, `packs/cuda12/maya-backend-cuda12.dll`, `q4g_tp_host_sum.cpp.obj`), `q4_test_side_table` PASS, `q4_w32_primitives` PASS, `q4_golden` `17/17` OK, `6/6` `--exact-suite` PASS.
    - Windows Intel oneAPI 2026.2.0 SYCL (`spir64;intel_gpu_bmg_g21;intel_gpu_acm_g10`): `0` errors (`packs/sycl/maya-backend-sycl.dll` `422.86 MiB`), ZeBIN `.ze_info` + SPIR-V `#1647` audit PASS (`3,898` images, `q4s_k_probe` `SG=16`, `q4s_k_xe1_*` `4/4` `SG=8`, `0` non-Xe1 `SG=8`), live Arc B580 `q4_sycl_ext_test` (`8+5`, `leaks=0`), `maya_test_e2e_gpu` (`14/14`, `leaks=0`), `q4_h41h_sycl_arc_test` PASS, live `Hy4.1-Flash-Maya-XS` `128/128` bit-exact `off == dfly2`, and live Goal-3 release dry-run PASS (`16/16` SYCL == CPU bit-exact).
    - WSL2 Intel oneAPI 2026.2.1 SYCL (`spir64;intel_gpu_bmg_g21;intel_gpu_acm_g10`): `0` errors (`packs/sycl/maya-backend-sycl.so` `424.86 MiB`), identical ZeBIN `.ze_info` + SPIR-V `#1647` audit PASS (`3,898` images, `0` non-Xe1 `SG=8`), cold-cache live Arc B580 `q4_sycl_ext_test` / `maya_test_e2e_gpu` / `q4_h41h_sycl_arc_test` PASS, `6/6` `--exact-suite` PASS, and live Goal-3 release dry-run PASS (`16/16` SYCL == CPU bit-exact).
    - Goal-3 HTTP `301`/`302`/`307`/`308` redirect upgrade resilience (renaming to `mw00/MayaEngine`) verified on Windows and WSL2 with Range `206` preservation, cross-origin sensitive header stripping, scheme/downgrade blocking, and loop/hop enforcement.
  - **NVIDIA Volta `sm_70` (3x Tesla V100-PCIE-32GB, CUDA 12.4, folded into `d68073f34`):** `562/562` Release targets, `0` new spills across `2,910` `sm_70` kernels, `307/307` runnable CTests PASS (`0` FAIL), `12/12` `compute-sanitizer` runs PASS (`0` errors, `0B` leaked), `12/12` `--exact-suite` PASS, and 13-cell live NVMe real-weight gate (`13/13` `128/128` `B1 == B2`, `glm53` 3x triple parity `off == mtp == dflash2` `128/128` at `461.18 / 40.50 tok/s`, `nemochonk` Maya-S `3x == 1x` `128/128` at `952.41 / 76.88 tok/s`, `hy4` 3x `auto`/`14,14,14`/`24,16,2` `off == dfly2` `128/128` up to `303.14 / 39.11 tok/s`, `hy4` `3x_auto_off == 1x_dfly2` `128/128`).

---

## Strict Cutover Scope & Staged Flip Order

Default `--engine core` cutover applies **ONLY** to the **6 in-scope models** in strict staged order:

```text
1. qwen4moe  ->  2. ik2 (Mini only)  ->  3. hy4  ->  4. nemochonk  ->  5. glm53 (Flash only)  ->  6. ds4
```

### Mandatory Cutover Gates (Fail-Closed)

A model's default engine flips from `legacy` to `core` **only** when **all 6 gates** pass with real verified evidence (enforced by `tools/maya_core_cutover.py`):

1. **Exact-Suite (8/8 invariants):** `whole_eq_parts`, `window_eq_token`, `solo_eq_parallel`, `repeatable_across_gpus`, `kv_stream_off_eq_on`, `draft_off_eq_on`, `vision_lend_off_eq_on`, `eager_eq_graph` (`--exact-suite <id> --json`, PR `#81` / `#87`, re-verified 6/6 PASS on unified master).
2. **Contract Gates (`G1..G6`, 6/6 + planted-fault detection):** NaN/Inf (`G1`), deterministic reduction (`G2`), odd-tile alignment (`G3`), `Q4RS`/`Q4RF` round-trip (`G4`), cross-slot `STOP` isolation (`G5`), zero VRAM leaks (`G6`).
3. **Sanitizer:** `compute-sanitizer --tool memcheck --error-exitcode=1` (and `synccheck` / `racecheck` on multi-stream/graph paths) **0 errors**, plus `ptxas -v` **0B spills** across `sm_75`/`sm_86`/`sm_120`.
4. **Quality (KLD):** Real-weight teacher-forced KL-divergence delta `<= +0.002` vs `v1.2.43` / FP32 reference across prompts and contexts.
5. **Throughput:** Real-weight decode/prefill throughput `>= 80%` of measured hardware bandwidth/compute ceiling **OR** `>= 1.0x` shipping `v1.2.43` tok/s on target hardware.
6. **Cross-platform checks (7/7)** cover Windows portability, HIP compatibility, release versions, interface parity, cutover documentation, full source retirement and PR hygiene.

### Out-of-Scope Models & Variants (Permanently Routed to Legacy)

These models are **explicitly excluded** from `maya-core` cutover and fail closed to `legacy` in `tools/maya_core_cutover.py`, `tools/maya_core_ab_cutover.py` (PR `#71` / `#91`), `tools/maya_core_release_pack.py` (PR `#72`), `maya_app/registry.py` (PR `#74` / `#86`), and `tools/maya_core_release_dryrun.py` (PR `#92`):

| Excluded ID | Model / Variant | Legacy Engine Retained | Reason |
|---|---|---|---|
| `mm3` | MiniMax-M3.1-Flash | `maya-mm3` (`src/mm3/`) | Out of 6-model cutover scope |
| `ling` | Ling-3.2-Air | `maya-ling` (`src/ling/`) | Out of 6-model cutover scope |
| `qwen38` | Qwen-3.8-Flash-Next | `maya` (`src/program/`, `src/core/`) | Out of 6-model cutover scope |
| `glm53-744b` | GLM-5.3-744B (`glm-dsa`) | `maya` (`src/core/glm_dsa_*`) | Only GLM-5.3-Flash (`glm53`) is in scope |
| `ik2-small` | Inkling-2-Small (594B) | `maya-ik2` (`src/ik2/`) | Only Inkling-2-Small is excluded; Mini (`ik2`) is in scope |

---

## Master 6-Model Readiness Summary (Honest H42-FINAL Status -- 0/6 Ready for Global Default Flip Today)

Wave-3B (`H39a`-`H39d`, `#107`-`#110`), `H39e` (`#111`), and Wave-4D/4E (`H42c2`/`H42c2b`, `H42c3`/`H42c3b`, `H42d`-`H42g`, unified at `f0718d399` + `H42-FINAL`) brought **6/6 exact-suite**, **308/310 CTest PASS (0 FAIL, 2 optional skips)**, **0 sanitizer errors**, **0B spills on all Wave-4D/4E kernels**, live 9-GPU `hy4` intra-layer `TP=8 + helper(head=gpu0)` + 5-layer `DFly2.1` (`p512` `2,207.9 - 2,312.6 tok/s`, `tg128_draft_on` **`124.62 tok/s` = `104.67%` PASS** vs shipping `maya-hy4`, **`128/128` bit-exact** `draft_off == draft_on == lookup`), and live 9-GPU `ds4` direct 46-shard EXL3 safetensors `2x TP4 + Lead GPU 0` (`p512` **`98.83 tok/s` = `312.76%` PASS** vs shipping `maya-ds4`, cold-start `4.4-4.8s`). Remaining honest strict per-cell ABBA gaps (`hy4` `p512` `66.78%` and `tg128_draft_off` `74.08%`, `ds4` `tg128_draft_off` `92.59%`) and unmounted real checkpoints (`qwen4moe`, `ik2`, `nemochonk`, `glm53`) keep global defaults fail-closed (`legacy`).

| Stage | Model ID | Exact-Suite (8 + G1..G6) | `compute-sanitizer` | Real-Weight KLD / Parity | Real-Weight Throughput (`>=100%` ABBA or `>=80%` ceil) | Cross-Platform (`7/7`) | Default Flip Verdict |
|---:|---|---|---|---|---|---|---|
| 1 | `qwen4moe` | **PASS** (re-verified `f0718d399`, 0 leaks) | **PASS** (0 err on `sm_86`/`sm_120`, 0B spills) | **PARTIAL** (ROCm `FITQ+MTP` `64/64` exact; 9-GPU 35B-A3B real checkpoint unmounted on NVIDIA rig) | **PARTIAL** (ROCm `131.17/288.55` XTX & `62.94/137.52` Halo; 35B-A3B NVIDIA A/B unmounted) | **PASS** | **NOT READY** (keep `legacy` default) |
| 2 | `ik2` (Mini only) | **PASS** (re-verified `f0718d399`, 0 leaks) | **PASS** (0 err on `sm_86`/`sm_120`, 0B spills) | **PARTIAL** (ROCm `NVFP4+DSpark` `64/64` exact; real Mini GGUF unmounted on 9-GPU NVIDIA host) | **PARTIAL** (ROCm `p512` `832.4` XTX / `353.4` Halo, `--serve --dspark` `118.08/52.13`; 14 CUDA kernels `105-259%` 5060Ti D2D; full 9-GPU A/B unmounted) | **PASS** | **NOT READY** (keep `legacy` default) |
| 3 | `hy4` | **PASS** (re-verified `f0718d399`, 0 leaks) | **PASS** (0 memcheck/synccheck err on `sm_86`/`sm_120`/`0,6,7`, 0B spills) | **PASS (intra-engine)** (**`128/128` bit-exact** `draft_off == draft_on == lookup` across `eng16`/`eng128`/`eng512`; `P=16` `KL=0.001662`; `mmproj` `cos=0.999966`; ROCm `p512` `64/64` exact) | **PARTIAL (9-GPU ABBA 1/3 PASS)** (`tg128_draft_on` **`124.62` vs `119.06` = `104.67%` PASS**; `p512` `2,207.86` vs `3,306.09` = `66.78%`; `tg128_draft_off` `97.84` vs `132.07` = `74.08%`; cold-start `3.9-4.1s` vs `24.5-61.2s`) | **PASS** | **NOT READY** (keep `legacy` default) |
| 4 | `nemochonk` | **PASS** (re-verified `f0718d399`, 0 leaks) | **PASS** (0 err on `sm_86`/`sm_120`, 0B spills) | **PARTIAL** (ROCm `IQ2_M` & `IQ3_S` `64/64` exact, 0 NaN/crash after `H39c`; 9-GPU host holds `.basalt` container only, no 72L GGUF) | **PARTIAL** (ROCm `31.91` / `31.43 tok/s` = **`1.05-1.06x` `v1.2.43`**; `sm_120a` W4A8 `40.23 TF/s`; 9-GPU 72L GGUF A/B pending) | **PASS** | **NOT READY** (keep `legacy` default) |
| 5 | `glm53` (Flash only) | **PASS** (re-verified `f0718d399`, 0 leaks) | **PASS** (0 memcheck & 0 synccheck err on `sm_86`/`sm_120`, 0B spills) | **PARTIAL** (`H39d` `64/64` exact vs CPU, MTP `17/17`, DFlash2 `11/22`, V100 `32/32` greedy; real 45L formal KLD `<= +0.002` sweep on NVIDIA rig pending unmounted weights) | **BLOCKED** (9-GPU weights unmounted; V100 `H42e2` TP=3 wired; EXL3 kernels `125-145%` 5060Ti D2D) | **PASS** | **NOT READY** (keep `legacy` default) |
| 6 | `ds4` | **PASS** (re-verified `f0718d399`, 0 leaks) | **PASS** (0 memcheck/synccheck err on `1,2,3,4`, 0B spills) | **PARTIAL** (ROCm `IQ1_S` `64/64` exact; 9-GPU 46-shard EXL3 3.5bpw direct loader live: `9/9` prefix / `13/16` exact `P=512` fast vs `maya-ds4`, `5/5` prefix repeatable; formal KLD sweep pending) | **PARTIAL (9-GPU ABBA 1/2 PASS)** (`p512` **`98.83` vs `31.60` = `312.76%` PASS**; `tg128_draft_off` `18.29` vs `19.75` = `92.59%`, `19.75 tok/s` warm steady-state, peak `31.19 tok/s`; cold-start `4.4-4.8s` vs `39.0-59.4s`) | **PASS** | **NOT READY** (keep `legacy` default) |

---

## 1. `qwen4moe` (Stage 1 -- Qwen4-35B-A3B MoE)

- **Legacy Binary / Path:** `maya-qwen4moe` (`maya-core` is the native M0 baseline; legacy launcher branches in `maya.py` / `tools/qwen4moe_setup.py`).
- **GGUF Architecture & Formats:** `qwen4exp` (`gguf`, `fitq`).
- **Relevant PRs:** `#66`, `#67`, `#70`, `#72`/`#92`, `#73`, `#74`-`#77`/`#86`, `#80`/`#87`, `#81`, `#82`, `#83`, `#84`/`#88`, `#85`, `#89`, `#90`, `#91`, `#93`, `#94`, `#96` (`H32`), `#101` (`H29a`), `#105` (`H38`), `#106` (`H37` GPU DFlash2).

### Measured Hardware Benchmarks

| Rig / Config | Artifact | Prompt Prefill | Decode | Parity / Notes |
|---|---|---|---|---|
| AMD RX 7900 XTX (`gfx1100`, ROCm 7.14, `054f09293`) | Real `qwen4moe` `FITQ` + MTP | **131.17 tok/s** (warm) | **288.55 tok/s** | **64/64 exact**, non-regression confirmed |
| AMD Gorgon Halo (`gfx1151`, ROCm 7.14, `054f09293`) | Real `qwen4moe` `FITQ` + MTP | **62.94 tok/s** (warm) | **137.52 tok/s** | **64/64 exact**, non-regression confirmed |
| RTX 3090 (`sm_86`, `--gpus 0`, PR `#91`/`#101`) | `q4tiny-wide.gguf` / `q4tiny-full.gguf` | `5.8 ms` (**88,276 tok/s**, `p512`) | `66.4 ms` (**1,928 tok/s**, `n=128`) | **16/16 bit-exact** CPU == CUDA (`H29a` adaptive EventQuery + 1-pass QSA topk) |
| 1x / 2x / 4x / 8x RTX 5060 Ti (`sm_120`, PR `#91`) | `q4tiny-wide.gguf` | `70,137` / `66,494` / `61,687` / `57,528 tok/s` | `3,176` / `2,956` / `2,718` / `2,420 tok/s` | **16/16 bit-exact** across 1/2/4/8 GPUs |
| RTX 3090 (`sm_86`, `KV_BENCHMARKS.md`) | Real `Qwen4-35B-A3B-UD-IQ4_XS` (32K, MTP) | **4,504.9 tok/s** (`--kv q8`, 8K prompt) | **173.75 tok/s** (`--kv q8`, 97.4% MTP accept) | KVarN6/4 (`tail=1792`): `4,409.5` PP / `147.54` TG, mean KL `0.0099` vs FP16 |
| V100 (`sm_70`, `results.md`) | Real `UD-IQ1_S` (2.7K ctx, `--kv q8`) | `125.8 tok/s` | **42.10 tok/s** (`23.78 ms/tok` w/ `q4k_gemvx.h`) | F32 KV goldens PASS (`KL <= 2.3e-11`); `f16`/`q8` goldens had 1 flip above 0.05 |

### Gate & Subsystem Wiring Status

| Subsystem / Gate | Status | Evidence |
|---|---|---|
| Exact-Suite (8 invariants + G1..G6) | **PASS** | Live `maya-core --exact-suite qwen4moe --json` -> `all_passed=True`, 0 leaks (unified master) |
| `compute-sanitizer` | **PASS** | 0 memcheck/racecheck errors on `q4_test_h13_stepgraph_audit`, `q4_test_h28_live_wiring`, `q4_test_h31_v1244`, `q4_test_h37_dflash2_gpu` |
| Vision (`mmproj`) | **WIRED** | `q4_vision.h` + `VisionRuntime` lender (`0` idle VRAM); live 35B-A3B mmproj parity pending real weights on NVIDIA rig |
| Drafter (MTP / GPU DFlash2 / lookup) | **WIRED** | Live MTP + lookup + `#1935` + `#2238/#2240` + `H37` GPU-resident graph-captured DFlash2 (`#106`) |
| Multi-GPU TP / Lead+Helper | **WIRED** | `TpA2aCommunicator` TP=2/4/8 (PR `#67`, `#93`) + bandwidth-weighted split (PR `#89`, `#111`) |
| Batched `--parallel N` | **WIRED** | `decode_batch` + Phase 3 `PrefixBlockPool` + batched graph capture (`3.48x` CPU `--parallel 4` scaling, PR `#94`) |
| Long-Context (Unified Cache) | **WIRED** | Phase 1 O_DIRECT L4 + Phase 2/2.5 GPU `BoxIndex` (`0.937 ms` @ 1M on 5060 Ti, PR `#66`, `#73`) + Phase 3 `Q4RF` |

### Remaining Blockers Before Default Flip (`legacy` -> `core`)

1. **Real 35B-A3B checkpoint A/B on RTX 3090 + RTX 5060 Ti:** Stage real `Qwen4-35B-A3B` weights on the 9-GPU NVIDIA rig (currently unmounted) and close formal KLD `<= +0.002` across chat/code/multilingual goldens under default `--kv`.
2. **Real 35B-A3B NVIDIA throughput bar (`>= 80%` ceiling or `>= v1.2.43`):** Confirm unified `maya-core` matches/beats `v1.2.43` (`~173.8 tok/s` Q8+MTP on RTX 3090) with 0 `memcheck` errors on the real checkpoint.

---

## 2. `ik2` (Stage 2 -- Inkling-2-Mini ONLY; Inkling-2-Small Out-of-Scope)

- **Legacy Binary / Path:** `maya-ik2` (`src/ik2/`).
- **GGUF Architecture & Formats:** `inkling2`, `inkling2_loop` (`gguf`, `fitq`). *Inkling-2-Small (594B) is explicitly out-of-scope (`ik2-small` -> `legacy`).*
- **Relevant PRs:** `#55`, `#59`, `#69`/`#87`, `#81`/`#87`, `#88`, `#89`, `#90`, `#91`, `#93`, `#94`, `#98` (`H26`), `#100` (`H29b`), `#108` (`H39b`).

### Measured Hardware Benchmarks

| Rig / Benchmark | RTX 3090 (`sm_86`, 835 GB/s D2D) | RTX 5060 Ti (`sm_120`, 389 GB/s D2D) | AMD ROCm 7.14 (`054f09293`) / Ceiling |
|---|---|---|---|
| Real `ik2` `NVFP4` + `DSpark` (`054f09293`, `H39b`) | Unmounted on host | Unmounted on host | `p512` **`832.4 tok/s`** (`+40.7%`, XTX) / **`353.4 tok/s`** (`2.17x`, Halo); `--serve --dspark` **`118.08 / 52.13 tok/s`**, **`64/64` exact** |
| `ik2` `attn_projs` 6-way (`Q8_0+BF16`, PR `#91`/`#100`) | `481.6 GB/s` (`27.48 us`) | `486.7 GB/s` (`27.19 us`) | **125.1% / 57.7%** D2D ceiling |
| `ik2` `O-proj` `BF16+conv` | `582.0 GB/s` (`16.22 us`) | `1,009.1 GB/s` (`9.35 us`, L2) | **259.4% / 69.7%** D2D ceiling |
| `ik2` `moe_up_fast` `T=1` (`NVFP4`) | `470.9 GB/s` (`50.73 us`) | `669.4 GB/s` (`35.68 us`) | **172.1% / 56.4%** D2D ceiling |
| `ik2` `moe_down_fast` `T=1+conv` (`NVFP4`) | `358.3 GB/s` (`33.33 us`) | `508.9 GB/s` (`23.47 us`) | **130.8% / 42.9%** D2D ceiling |
| `ik2` `moe_up_fast` `T=1` (`Q8_0`) | `659.5 GB/s` (`68.42 us`) | `409.7 GB/s` (`110.13 us`) | **105.3% / 79.0%** D2D ceiling |
| `ik2` `moe_down_fast` `T=1+conv` (`Q8_0`) | `524.5 GB/s` (`43.02 us`) | `479.1 GB/s` (`47.09 us`) | **123.2% / 62.8%** D2D ceiling |

### Gate & Subsystem Wiring Status

| Subsystem / Gate | Status | Evidence |
|---|---|---|
| Exact-Suite (8 invariants + G1..G6) | **PASS** | Live `maya-core --exact-suite ik2 --json` -> `all_passed=True`, 0 leaks (unified master) |
| `compute-sanitizer` | **PASS** | 0 errors on `q4_test_track3b_gpu`, `q4_test_h28_live_wiring`, `q4_test_p0_ik2_hy4_regressions` |
| Vision (`inkling2v` mmproj) | **WIRED** | `VisionRuntime` + `VLEND`/`VRECLAIM` tensor map verified (`W4-IK2-LEDGER.md`); live GPU mmproj parity pending real Mini weights |
| Drafter (`DSpark` XS2) | **WIRED & LIVE** | Live `DSparkXs2Loader` + `forward_all_ik2_real` + `window_keep` rollback (PR `#55`, `#90`); verified live on ROCm (`118.08/52.13 tok/s`, `64/64` exact) |
| Multi-GPU TP / Lead+Helper | **WIRED** | Live CUDA TP=2/4/8 & mixed 3090+5060Ti parity `d=0.000000`, 0 leaks (PR `#89`, `#93`) |
| Batched `--parallel N` | **WIRED** | Bit-exact `parallel == solo` + Phase 3 shared prefix blocks (PR `#94`) |
| Long-Context (`fp8`/`f16` KV + BoxIndex) | **WIRED** | `MAYA_KV_FP8`/`F16` live GpuStore (PR `#98`) + Phase 1-3 unified cache |

### Remaining Blockers Before Default Flip (`legacy` -> `core`)

1. **Mount real `Inkling-2-Mini-Maya-L-NVFP4.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf` + `mmproj-BF16.gguf` on the 9-GPU NVIDIA rig:** Host symlinks for `Inkling-2-Mini*` pointed to an unmounted volume during `H20-LIVE` and `H35`.
2. **Real-weight NVIDIA A/B vs `v1.2.43` `maya-ik2`:** Measure full 48-visit looped decode + DSpark tok/s and formal teacher-forced KLD `<= +0.002` on RTX 3090 (`sm_86`) and RTX 5060 Ti (`sm_120`).
3. **Stage 1 prerequisite:** `qwen4moe` must clear cutover first under staged cutover policy.

---

## 3. `hy4` (Stage 3 -- Hy4-Flash / Hy4.1-Flash)

- **Legacy Binary / Path:** `maya-hy4` (`src/hy4/`).
- **GGUF Architecture & Formats:** `hy_v4_flash`, `hy4_flash`, `hy4` (`gguf`, `fitq`).
- **Relevant PRs:** `#57`, `#63`, `#64`, `#68`/`#87`, `#71`/`#91`, `#79`/`#87`, `#81`/`#87`, `#85`, `#88`, `#89`, `#90`, `#93`, `#94`, `#99` (`H29f`), `#107` (`H39a`), `#108` (`H39b`), `#111` (`H39e` `Q4_0` signed offset + 9-GPU `gpu0` headroom).

### H42-FINAL Unified 9-GPU Formal Alternating ABBA Gate (`f0718d399` + `H42-FINAL`, `--rounds 2 --pattern abba`, Deterministic Greedy `temp=0`, Zero Prefix Reuse)

Measured live on 9 GPUs (`1x RTX 3090 sm_86 + 8x RTX 5060 Ti sm_120`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`) via `tools/cutover_bench_gate.py --rounds 2 --pattern abba` comparing `maya-core` (`TP=8 + helper(head=gpu0)`, `--kv q8`, 5-layer `DFly2.1` + lookup) against shipping `maya-hy4` (`--kv q8 --reserve-gb 0.6 --chunk 4096`):

| Workload Cell (`ABBA`) | Legacy `maya-hy4` Median (r0 / r1) | `maya-core` Median (r0 / r1) | Parity (%) | Cold-Start (`READY`) | Parity / Notes |
|---|---:|---:|---:|---|---|
| `p512` (`prefill_tps`, draft off) | `3,306.09 tok/s` (`3,257.00` / `3,355.18`) | **`2,207.86 tok/s`** (`2,212.62` / `2,203.10`; peak `2,312.6`) | `66.78%` | **`3.88-4.08s`** vs `26.2-61.2s` | Restored 4.28x from `516.3 tok/s` fold regression via `prefers_comm_streams` (`Q8S512` + `RS-AG`) |
| `tg128_draft_off` (`decode_tps`, `P=128`) | `132.07 tok/s` (`126.38` / `137.77`) | **`97.84 tok/s`** (`92.63` / `103.05`; `100.7-105.5` in parity runs) | `74.08%` | **`3.89-3.98s`** vs `24.5-26.0s` | Zero fold regression vs `H42c2b` (`99-106 tok/s`) |
| `tg128_draft_on` (`DFly2 + lookup`, `--spec 7 --spec-min-p 0.55`) | `119.06 tok/s` (`120.89` / `117.23`) | **`124.62 tok/s`** (`120.81` / `128.44`; `135.78` on `eng512`) | **`104.67%` (PASS)** | **`3.93-3.99s`** vs `25.3-28.3s` | **`128/128` bit-exact** (`draft_off == draft_on == lookup`) across `eng16`, `eng128`, and `eng512` |

### H35 Real-Weight 9-GPU A/B Cutover Proofs (`Hy4.1-flash-INT4.gguf`, 145 GiB, 42L, 512 Experts, `1380/1380` Tensors)

Measured live on 9 GPUs (GPU 0 RTX 3090 24 GiB + GPUs 1..8 8x RTX 5060 Ti 16 GiB, `CUDA_DEVICE_ORDER=PCI_BUS_ID`) comparing unified `maya-core` (`054f0929` + PR `#111` `220ee3ed`, zero manual `--layer-split`) against shipping `v1.2.43` `maya-hy4` (`--kv q8 --reserve-gb 0.6`, intra-layer TP=8 + GPU 0 helper):

| Config / Prompt | Engine & Topology | Warm Prompt Prefill | Decode (`n=64`) | Parity / VRAM Notes |
|---|---|---|---|---|
| Natural English `P=16`, `--kv q8`, no-draft | `v1.2.43` `maya-hy4` (9 GPUs, TP=8 + GPU 0 helper, 117.4 GB) | `56.1 tok/s` (`0.29 s`) | **86.01 tok/s** (`0.74 s`) | Reference baseline (`P=16` stride-7: `53.0` PP / **98.39 tok/s** decode) |
| Natural English `P=16`, `--kv q8`, `--dfly2 --draft 7` | `v1.2.43` `maya-hy4` (9 GPUs, 118.6 GB) | `60.7 tok/s` (`0.26 s`) | **56.92 tok/s** (`1.12 s`) | 26 rounds, `38/57` kept (`2.5 tok/rd`); stride-7: `68.09 tok/s` (`47/58`, `4.0 tok/rd`) |
| Natural English `P=16`, `--kv q8`, fast + `StepGraph` | `maya-core` 9-GPU auto-split (`gpu0:9L`, `17,902/24,576 MiB`) | **430.2 tok/s** (`37.2 ms`, warm `--serve`) | **29.50 tok/s** (`2,135 ms`, **2.37x** vs repeatable) | **8/8 (100%)** exact match vs `v1.2.43 --serve`; stride-7 `P=16`: **26/26 exact**, `row 1 KL=0.001662` (**404x drop** from `0.6709`), `row 6 KL=0.000009`, `row 7 KL=0.000068`; **0 CPU RAM spill** (`16.66 -> 28.82 tok/s`, **1.73x**) |
| Natural English `P=16`, `--kv q8`, fast | `maya-core` 8-GPU homogenous (`gpus 1..8`, `10.8-13.0 GiB/GPU`) | `412.7 tok/s` (`38.8 ms`, warm `--serve`) | `27.84 tok/s` (`2,263 ms`) | Plans `TP=8` metadata, executes sequential layer-split stages |
| Natural English `P=16`, `--kv f32`, `--repeatable` | `maya-core` 9-GPU auto-split (`gpu0:9L`, `17,880 MiB`) | `198.6 tok/s` (`80.6 ms`, warm `--serve`) | `12.47 tok/s` (`5,050 ms`) | Canonical FP32 reference; `P=32/64/128` top-1 exact vs `v1.2.43 --serve` (`26367`, `15237`, `259`; `P=128` fast vs rep `KL=6.9e-7`) |
| Natural English `P=512`, `--kv q8`, no-draft | `v1.2.43` `maya-hy4` (9 GPUs, TP=8 + GPU 0 helper) | **1,771.9 tok/s** (`0.29 s`) | **108.82 tok/s** (`0.59 s`) | Stride-7 `P=512`: **1,880.8 tok/s** PP / **118.35 tok/s** decode |
| Natural English `P=512`, `--kv q8`, `--dfly2 --draft 7` | `v1.2.43` `maya-hy4` (9 GPUs) | **1,893.4 tok/s** (`0.27 s`) | **62.17 tok/s** (`1.03 s`) | 24 rounds, `40/58` kept (`2.7 tok/rd`); stride-7: `78.55 tok/s` (`57/57`) |
| Natural English `P=512`, `--kv q8`, fast (`H39b`) | `maya-core` 9-GPU auto-split (`gpu0:9L`, 0 RAM spill) | **104.4 tok/s** (`4,902 ms`, **1.77x** vs repeatable) | **16.07 tok/s** (`3,920 ms`, **1.51x** vs repeatable) | 8-GPU `1..8`: `102.6 tok/s` PP / `15.40 tok/s` decode; `--kv f32 --repeatable`: `59.1` PP / `10.63` decode |
| Real 927 MiB `mmproj-Hy4.1-flash-f16.gguf` (`224x224` RGB -> `56 x 3072`) | `maya-core` vs `v1.2.43` `maya-hy4` | `1,946 ms` warm (`maya-core` CPU AVX-512) vs `817 ms` (`v1.2.43` CUDA0) | -- | **`cos = 0.999966`**, `RMSE = 2.12e-03`, `max_abs = 6.34e-02`, 100% finite, `cpu == gpu0 == gpu1` (`0.000e+00`) |
| AMD Gorgon Halo (`gfx1151`, ROCm 7.14, `054f09293`) | Real `hy4` `IQ2_XXS` + `DFly2.1` (single-GPU, 0 symlinks) | `67.0 -> 109.5 tok/s` (**+63.4%**, `p512`) | `DFly2.1` live | **`64/64` exact** on `p512`; `DFly2.1` **`16/16` exact** |

### H29f / H39e Kernel Bandwidth Ceilings on Unified Master (`054f0929` + `#111`, 0 Spills, 0 Memcheck Errors)

| Kernel (`q4_test_h29f_hy4_speed`) | RTX 3090 (`sm_86`, 835 GB/s D2D) | RTX 5060 Ti (`sm_120`, 389 GB/s D2D) | Parity / Notes |
|---|---|---|---|
| `moe_gu_clamp Q4_0` (`16x1024x1536`) | **640.52 GB/s** (`44.20 us`, 76.7% D2D) | **381.60 GB/s** (`74.19 us`, **98.1% D2D**) | `cos=1.000000` |
| `moe_down Q4_0` (`16x1536x1024`, PR `#111` signed fix) | **324.28 GB/s** (`43.65 us`) | **345.93 GB/s** (`40.92 us`, **88.9% D2D**) | `cos=1.000000`; positive-mean `k=16` `cos=0.999926-0.999978` |
| `head_mm k_b Q8_0` (`64x512x192`) | **342.70 GB/s** (`19.51 us`) | **309.27 GB/s** (`21.61 us`, 79.5% D2D) | `max_abs=1.91e-06` |
| `head_mm v_b Q8_0` (`64x192x512`) | **284.46 GB/s** (`23.50 us`) | **243.93 GB/s** (`27.40 us`, 62.7% D2D) | `max_abs=4.77e-06` |
| `dense Q8_0` (`3072x8192`) | **671.73 GB/s** (`39.81 us`, **80.4% D2D**) | **770.92 GB/s** (`34.68 us`, **198% L2**) | `cos=1.000000` |

### Gate & Subsystem Wiring Status

| Subsystem / Gate | Status | Evidence |
|---|---|---|
| Exact-Suite (8 invariants + G1..G6) | **PASS** | Live `maya-core --exact-suite hy4 --json` -> `all_passed=True`, 0 leaks (unified master) |
| `compute-sanitizer` | **PASS** | 0 errors on `q4_test_h39e_hy4_q40_headroom`, `q4_test_h29f_hy4_speed`, `q4_test_track3a_ds4_hy4`, `q4_test_p0_ik2_hy4_regressions` (`sm_86` & `sm_120`) |
| Vision (`mmproj-Hy4.1-flash-f16.gguf`) | **VERIFIED (REAL 927 MiB)** | `maya-core --encode-image` matches `v1.2.43` `maya-hy4` at **`cos=0.999966`** (`56 x 3072`); GPU acceleration of standalone `--encode-image` pending (`1,946 ms` vs `817 ms`) |
| Drafter (`DFly2.1` shared `Q6_K`) | **PASS (1-GPU) / GAP (9-GPU)** | Live **`16/16` exact** on single-GPU Gorgon Halo (`054f09293`); on 9-GPU pipeline `DFly2.1` attaches only to `stage_last_` (`gpu8`, layers `37..41`), missing trunk KV taps from layers `25, 29, 33` (`kept=0/35`) |
| Multi-GPU Auto-Split & Headroom | **PASS (PR `#111`)** | 9-GPU auto-split places `gpu0:9L (17.0/21.5 GiB, live 17,902 MiB)`, eliminating CPU RAM spill (`16.66 -> 28.82 tok/s`, **1.73x**) with zero manual flags |
| Long-Context + NVMe Engram | **WIRED** | `O_DIRECT` Engram LRU/BF16 (`side_table_ram_bytes == 0`) + Unified Cache Phases 1-3 |

### Remaining Blockers Before Default Flip (`legacy` -> `core`)

1. **True intra-layer TP=8 execution on multi-GPU `hy4` + F16/Q8 MLA fast path:** `maya-core` currently runs multi-GPU `hy4` sequentially across layer-split stages (`29.5 tok/s` `P=16`, `16.07 tok/s` `P=512`, `104.4 tok/s` `P=512` prefill) instead of intra-layer TP=8 + GPU 0 helper (`86.0-118.4 tok/s` decode, `1,772-1,881 tok/s` `P=512` prefill); additionally `q4k_hy4_mla_attn_body` register-resident fast path currently covers `kv_fmt == 0` (F32) only and falls back to per-key LDS sync on `--kv q8`.
2. **Multi-GPU pipeline prefill staging & cross-stage `DFly2.1` taps:** On 9-GPU pipeline, `P=32` `chunk=16 == chunk=32` is bit-exact (`max_abs=0.0`, matching `v1.2.43` `26367`) and `P=16/32/64/128` match `v1.2.43`, whereas multi-chunk prefill (`chunk=1/8` without inter-chunk pinned/copy-stream sync) and 9-GPU ping-pong `P>=256` diverged from `v1.2.43` (single-GPU Gorgon Halo `p512` passed `64/64` exact). Cross-stage `DFly2.1` tap gathering across `gpu5..8` is also needed for 9-GPU speculative decoding.
3. **Stage 1-2 prerequisites:** `qwen4moe` and `ik2` must pass cutover first.

---

## 4. `nemochonk` (Stage 4 -- NemoChonk / Mistral-5-Nano 95B-A7B)

- **Legacy Binary / Path:** `maya-nemochonk` (`src/nemochonk/`).
- **GGUF Architecture & Formats:** `nemochonk` (`gguf`; local `.basalt` container is rejected with `not a GGUF file (bad magic)`).
- **Relevant PRs:** `#56`, `#65`, `#69`/`#87`, `#70`/`#77`, `#79`/`#87`, `#81`/`#87`, `#88`, `#89`, `#90`, `#91`, `#93`, `#94`, `#103` (`H29c`), `#108` (`H39b`), `#109` (`H39c` `IQ2_M` NaN & `IQ3_S` warmup SIGSEGV fixes).

### Measured Hardware Benchmarks

| Rig / Config | Artifact / Kernel | Prompt Prefill | Decode | Parity / Notes |
|---|---|---|---|---|
| AMD Gorgon Halo (`gfx1151`, ROCm 7.14, `054f09293`, `H39c`) | Real 72L `nemochonk` Maya-S (`IQ2_M`) | **99.8 tok/s** (`1.67x` vs `--repeatable`) | **31.91 tok/s** (**`1.06x` `v1.2.43`**) | **0 NaN, `64/64` exact** (fixed `H39c`) |
| AMD Gorgon Halo (`gfx1151`, ROCm 7.14, `054f09293`, `H39c`) | Real 72L `nemochonk` Maya-M (`IQ3_S`) | **95.6 tok/s** (`1.64x` vs `--repeatable`) | **31.43 tok/s** (**`1.05x` `v1.2.43`**) | **0 crashes, `64/64` exact** (fixed `H39c`) |
| RTX 3090 (`sm_86`, `CUDA-PROFILE-NC-HY4.md`) | Real `NemoChonk-Nano-95B-A7B` (`L=6`) | `1,709.59 ms` (pre-TC) | **280.19** eager / **283.29 tok/s** CUDA Graph | Greedy match `YES`, `side_table_ram_bytes == 0`, `leaks=0` |
| RTX 5060 Ti (`sm_120`, `CUDA-PROFILE-NC-HY4.md`) | Real `NemoChonk-Nano-95B-A7B` (`L=6`) | `1,474.07 ms` (pre-TC) | **152.03** eager / **152.70 tok/s** CUDA Graph | Greedy match `YES`, `leaks=0` |
| RTX 3090 vs RTX 5060 Ti (`sm_120a`, PR `#91`/`#103`) | Dense & Grouped MoE `T_MXFP4` (`T=512`) | **20.38 / 40.23 TF/s** dense (**2.0x**); **6.02 / 13.98 TF/s** MoE (**2.3x**) | `seal4` KV `cos=0.998508`, `dot_err <= 2.56e-07` | `cos=1.000000`, 0 sanitizer errors, 0 spills |

### Gate & Subsystem Wiring Status

| Subsystem / Gate | Status | Evidence |
|---|---|---|
| Exact-Suite (8 invariants + G1..G6) | **PASS** | Live `maya-core --exact-suite nemochonk --json` -> `all_passed=True`, 0 leaks (unified master) |
| `compute-sanitizer` | **PASS** | 0 errors on `q4_test_h39c_nc_iq_fixes`, `q4_test_track3b_gpu`, `q4_test_h7_prefill_pipeline`, `q4_test_h28_live_wiring` (`sm_86` & `sm_120`) |
| Vision (`mmproj`) | **WIRED** | Declared in `models/nemochonk/manifest.json`; live real-weight vision parity pending |
| Drafter (`MTP depth=3` + JSON lookup) | **WIRED** | Live MTP `depth=3` + `DraftVocabRemap` (`MAYA_NC_MTP_DRAFT_VOCAB`) + `#1935` + `#2241` `MAYA_NC_LOOKUP_JSON` (PR `#56`, `#90`, `#94`) |
| Multi-GPU TP / Lead+Helper | **WIRED** | Live CUDA TP=2/4/8 & mixed 3090+5060Ti parity `d=0.000000`, 0 leaks (PR `#89`, `#93`) |
| Batched `--parallel N` | **WIRED** | Bit-exact `parallel == solo` + `#2238/#2240` multi-conv MTP verify (PR `#94`) |
| Long-Context (`seal4` + BoxIndex) | **WIRED** | `seal4` 4-bit streaming KV (`3.55x` smaller than FP16, `cos=0.9985`, PR `#69`, `#87`) + Unified Cache Phases 1-3 |

### Remaining Blockers Before Default Flip (`legacy` -> `core`)

1. **Full 72-layer real-weight GGUF cross-engine A/B on 9-GPU NVIDIA rig:** ROCm 7.14 already passed both Maya-S (`IQ2_M`, `1.06x` `v1.2.43`, `64/64` exact) and Maya-M (`IQ3_S`, `1.05x` `v1.2.43`, `64/64` exact). On the 9-GPU NVIDIA host, only the 56 GiB `.basalt` container is mounted (`maya-core --info` rejects non-GGUF magic); stage the 72L MXFP4 GGUF and verify formal KLD `<= +0.002` + MTP depth=3 A/B on `sm_86`/`sm_120`.
2. **Stage 1-3 prerequisites:** `qwen4moe`, `ik2`, and `hy4` must pass cutover first.

---

## 5. `glm53` (Stage 5 -- GLM-5.3-Flash ONLY; GLM-5.3-744B Out-of-Scope)

- **Legacy Binary / Path:** `maya` (`src/core/glm_model.cu`, `src/core/glm_fast_path.cu`, `src/core/glm_dflash.cu`).
- **GGUF Architecture & Formats:** `glm53`, `glm5-next`, `glm5next` (`gguf`, `fitq`, `exl3`). *`glm-dsa` / GLM-5.3-744B is explicitly out-of-scope (`glm53-744b` -> `legacy`).*
- **Relevant PRs:** `#63`, `#78`/`#87`, `#81`/`#87`, `#88`, `#89`, `#90`, `#91`, `#93`, `#94`, `#104` (`H29d`), `#107` (`H39a`), `#108` (`H39b`), `#110` (`H39d` DSA/MLA parity, metadata defaults, live `--serve` MTP + DFlash2, folded onto master at `dbd0db80`).

### Measured Hardware Benchmarks

| Rig / Config | Artifact / Kernel | Prompt Prefill | Decode | Parity / Notes |
|---|---|---|---|---|
| RTX 3090 (`sm_86`) & RTX 5060 Ti (`sm_120`, PR `#110` `H39d`) | `q4_test_h39d_glm53_parity_draft` (live `--serve` MTP & DFlash2) | -- | **4/4 PASS** (`dsa_select` 16x8 exact; MTP `17/17`, DFlash2 `causal=0` `11/22`) | **`64/64` exact vs CPU** across `plen 16..19` (repeatable & fast); 0 `memcheck`, 0 `synccheck`, 0B spills across `sm_75`/`sm_86`/`sm_120` |
| AMD Gorgon Halo (`gfx1151`, ROCm 7.14, `7bf2e484`) | Real `glm53` Flash (`IQ2_XXS`, live MTP & external DFlash2) | `55.7 -> 111.65 tok/s` (**2.00x**, `P=512`) | MTP **`21.88 tok/s`** (**`1.13x` `v1.2.43`**, `34/46`, `P=16`) / `18.29` (`P=512`); DFlash2 **`15.52 tok/s`** (**59.7x**, `31/67`, `P=16`) / `9.17` (`P=512`) | `first_diff=2` fixed; `64/64` exact vs `--drafting off` for both MTP & DFlash2 |
| V100 `sm_70` (`W7-GLM53-LEDGER.md`) | Real 3-shard `GLM-5.3-Flash-Maya-S-v2-IQ2_XXS` (`90.8 GiB`, 45L, `1,412/1,412`) | -- | `0.89-0.90 tok/s` (1x V100 on-demand) vs `45.7-46.1` (3x V100 shipping no-MTP) / `55.4-60.3` (MTP) | **32/32 (100.0%)** exact greedy match across P1+P2 (`cos=0.9869-0.9983`, `leaks=0`) |
| RTX 5060 Ti (`sm_120`, PR `#78`, `#91`) | EXL3 `8192x8192, T=1` (`3.5` / `4.0` bpw) | -- | **479.1 GB/s** (125% D2D) / **553.6 GB/s** (144.5% D2D) | `cos >= 0.99995`, 0 register spills, 0 sanitizer errors |
| RTX 3090 (`sm_86`, PR `#78`, `#91`) | EXL3 `8192x8192, T=1` (`3.5` / `4.0` bpw) | -- | **521.1 GB/s** (`58.4 us`) / **588.8 GB/s** (`58.8 us`) | `cos >= 0.99995`, 0 register spills |
| RTX 3090 / RTX 5060 Ti (PR `#91`) | Dense `T_BF16` `T=512` `4096x2048` | `29.35 TF/s` (`sm_86`) / `27.26 TF/s` (`sm_120`) | -- | `cos=1.000000` |

### Gate & Subsystem Wiring Status

| Subsystem / Gate | Status | Evidence |
|---|---|---|
| Exact-Suite (8 invariants + G1..G6) | **PASS** | Live `maya-core --exact-suite glm53 --json` -> `all_passed=True`, 0 leaks (unified master) |
| `compute-sanitizer` | **PASS** | 0 `memcheck` & 0 `synccheck` errors on `q4_test_h39d_glm53_parity_draft`, `q4_test_h29d_glm53_speed`, `q4_test_h6_exl3` (`sm_86` & `sm_120`) |
| Vision (GLM 24-block ViT) | **WIRED** | `maya::glm53::vision_spec` + `VisionRuntime` VLEND/VRECLAIM (`W7-GLM53-LEDGER.md`); live GPU vision parity pending real weights |
| Drafter (`DFlash2` + MTP in `--serve`) | **WIRED & LIVE (`H39d`)** | Auto-enabled built-in NextN MTP (`17/17`) + `ModuleDFlash2Drafter` (`causal=0/1`, `11/22`) in `--serve` (`dbd0db80` + `7bf2e484`) |
| Multi-GPU TP / Lead+Helper | **WIRED** | Live CUDA TP=2/4/8 (`d=0.000000`, PR `#93`) + Lead+Helper (PR `#89`) |
| Batched `--parallel N` | **WIRED** | Bit-exact `parallel == solo` + multi-conv MTP verify (PR `#94`) |
| Long-Context (`mla_fp8` + BoxIndex) | **WIRED** | `MAYA_KV_MLA_FP8` ring + spill + Unified Cache Phases 1-3 |

### Remaining Blockers Before Default Flip (`legacy` -> `core`)

1. **Stage real `GLM-5.3-Flash` weights (GGUF & EXL3 3.05/4.05 bpw) on 9-GPU NVIDIA rig:** Weights were unmounted on the 9-GPU host during `H20-LIVE` and `H35`.
2. **Real-weight 45-layer resident A/B vs `v1.2.43` + formal KLD `<= +0.002`:** Verify resident multi-GPU serving speed (`>= v1.2.43`), formal KLD `<= +0.002`, and live real-weight `DFlash2` / vision parity on `sm_86`/`sm_120` once weights are mounted.
3. **Stage 1-4 prerequisites:** `qwen4moe`, `ik2`, `hy4`, and `nemochonk` must pass cutover first.

---

## 6. `ds4` (Stage 6 -- DeepSeek-V4.1-Flash)

- **Legacy Binary / Path:** `maya-ds4` (`src/ds4/`).
- **GGUF Architecture & Formats:** `deepseek4`, `deepseek41` (`gguf`, `fitq`, `exl3`).
- **Relevant PRs:** `#65`, `#66`/`#73`, `#67`/`#93`, `#68`/`#87`, `#78`/`#87`, `#81`/`#87`, `#85`, `#88`, `#89`, `#90`, `#91`, `#94`, `#98` (`H26`), `#102` (`H29e`), `#107` (`H39a`), `#108` (`H39b`).

### H42-FINAL Unified 9-GPU Formal Alternating ABBA Gate (`f0718d399` + `H42-FINAL`, `--rounds 2 --pattern abba`, Deterministic Greedy `temp=0`, Zero Prefix Reuse)

Measured live on 9 GPUs (`1x RTX 3090 sm_86 + 8x RTX 5060 Ti sm_120`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`) directly on the 46-shard HuggingFace EXL3 safetensors directory (`DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw`, `240.2 GiB` weight shards, `1042/1042` tensors mapped, `ds4-multigroup-tp`: `S0:TP1[gpu0]:0..4(head) -> S1:TP4[gpu1..4]:4..22 -> S2:TP4[gpu5..8]:22..40`) via `tools/cutover_bench_gate.py --rounds 2 --pattern abba` against apples-to-apples shipping `maya-ds4` (`--tp 4 --reserve-mib 384 --dspark off --suffix-draft 0 --expert-profile none --mmap-experts on`):

| Workload Cell (`ABBA`) | Legacy `maya-ds4` Median (r0 / r1) | `maya-core` Median (r0 / r1) | Parity (%) | Cold-Start (`READY`) | Parity / Notes |
|---|---:|---:|---:|---|---|
| `p512` (`prefill_tps`, draft off) | `31.60 tok/s` (`32.57` / `30.63`) | **`98.83 tok/s`** (`95.49` / `102.16`) | **`312.76%` (PASS)** | **`4.42-4.73s`** vs `40.6-43.3s` | **3.13x faster than legacy**, exceeds `H42c3b` (`~93+ tok/s`) |
| `tg128_draft_off` (`decode_tps`, `P=128`) | `19.75 tok/s` (`20.08` / `19.42`) | **`18.29 tok/s`** (`17.34` / `19.23`; `19.75` warm steady-state, peak `31.19`) | `92.59%` | **`4.45-4.82s`** vs `45.1-59.4s` | ~10x faster startup; `P=512` cross-engine greedy parity: `9/9` prefix (`13/16` total) fast, `5/5` prefix repeatable |

### H35 Real-Weight 9-GPU Shipping `v1.2.43` Baselines & Kernel Proofs

Local 9-GPU checkpoint (`DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw`, 430 GiB, 46 safetensors shards + `maya-ds4` legacy pack) was benchmarked live on 9 GPUs (`--tp 4 --reserve-mib 384`, 9,144 CPU RAM experts on 44 Xeon threads) against `maya-core`'s `H29e`/`H6` CUDA kernels. Note: `maya-core --info` currently requires `.gguf` or `.fitq` and rejects the raw HuggingFace safetensors directory (`directory holds no model .gguf or .fitq file`).

| Rig / Config | Artifact / Kernel | Prompt Prefill | Decode (`n=64`) | Parity / Notes |
|---|---|---|---|---|
| 9 GPUs (`v1.2.43` `maya-ds4`, `--tp 4`, `--dspark off`) | Real `DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw` (`P=16`) | `32.14 tok/s` | **43.06 tok/s** | Pure decode baseline without prompt-lookup hits |
| 9 GPUs (`v1.2.43` `maya-ds4`, `--tp 4`, `--dspark on --dspark-conf 0.35`) | Real `DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw` (`P=16`) | `31.75 tok/s` | **42.92 tok/s** | `25/40` drafts accepted (`1.68 tok/rd`) |
| 9 GPUs (`v1.2.43` `maya-ds4`, `--tp 4`, `--dspark off`) | Real `DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw` (natural English `P=512`) | **108.46 tok/s** (`4,721 ms`) | **143.32 tok/s** (`440 ms`) | Prompt lookup `58/58` kept (5 rounds), Engram `78.7%` PP / `100%` decode cache hit |
| 9 GPUs (`v1.2.43` `maya-ds4`, `--tp 4`, `--dspark on --dspark-conf 0.35`) | Real `DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw` (natural English `P=512`) | **108.5+ tok/s** | **145.03 tok/s** (`434 ms`) | `dspark + lookup` `58/58` accepted (`12.80 tok/rd`), `0.0 MB/tok` disk reads |
| AMD Gorgon Halo (`gfx1151`, ROCm 7.14, `054f09293`, `H39a`/`H39b`) | Real 40L `DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S` (`260 GB`, `1044/1044`) | `34.6 -> 53.9 tok/s` (**+55.8%**, `p512`) | `15.67 -> 18.33 tok/s` (**+17.0%**, warm `P=4`) | **`64/64` exact**, 152 GB Engram streamed off-RAM |
| RTX 5060 Ti (`sm_120`, PR `#78`, `#91`) | `maya-core` EXL3 `8192x8192, T=1` (`3.5` / `4.0` bpw) | -- | **479.1-553.6 GB/s** (**123-142% of 389 GB/s D2D**) | `max_err=9.54e-07`, 0 spills, 0 sanitizer errors |
| RTX 3090 (`sm_86`, PR `#78`, `#91`) | `maya-core` EXL3 `8192x8192, T=1` (`3.5` / `4.0` bpw) | -- | **521.1-588.8 GB/s** (`62-71%` D2D) | `max_err=9.54e-07`, 0 spills |
| RTX 3090 / RTX 5060 Ti (`q4_test_h29e_ds4_speed`, unified master) | `moe_gu_clamp` `Q4_0 / Q4_K / Q8_0` (`5120->2304, k=6`) | -- | **615 / 681 / 741 GB/s** (`sm_86`) & **400 / 404 / 414 GB/s** (`sm_120`, **103-106% D2D**) | `cos=0.999962-0.999963`, 0 spills, 0 sanitizer errors |
| RTX 3090 / RTX 5060 Ti (`q4_test_h29e_ds4_speed`, unified master) | `moe_down` `Q4_0 / Q4_K / Q8_0` (`2304->5120, k=6`) | -- | **568 / 647 / 754 GB/s** (`sm_86`, **3.38-5.32x**) & **335 / 386 / 405 GB/s** (`sm_120`, **86-104% D2D**, **2.50-4.35x**) | `cos=0.999987-0.999988`, 0 spills, 0 sanitizer errors |
| RTX 5060 Ti P2P Clique (PR `#67`, `#93`) | `TpA2aCommunicator` BF16 AllReduce (`TP=2/4`, `n=5120`) | `91.8 us` (`TP=2, T=32`, **3.00x** vs FP32-Star) | **13.3 us** (`TP=2, T=1`) / **29.7 us** (`TP=4, T=1`) | Bit-identical cross-rank, 0 sanitizer errors |

### Gate & Subsystem Wiring Status

| Subsystem / Gate | Status | Evidence |
|---|---|---|
| Exact-Suite (8 invariants + G1..G6) | **PASS** | Live `maya-core --exact-suite ds4 --json` -> `all_passed=True`, 0 leaks (unified master) |
| `compute-sanitizer` | **PASS** | 0 errors on `q4_test_h29e_ds4_speed`, `q4_test_track3a_ds4_hy4`, `q4_test_h6_exl3`, `q4_test_tp_allreduce`, `q4_test_h12_cache_phase25`, `q4_test_h28_live_wiring` |
| Vision (`mmproj`) | **PENDING** | Manifest declares `vision: true`; live DS4 vision tower GPU execution pending |
| Drafter (`DSpark` XS2 + `#2199` lookup) | **WIRED** | Live `DSparkXs2Loader` + `DS4_DSPARK_VRAM` auto-yield (PR `#90`) + `#2199` `MAYA_DS4_PAR_LOOKUP` (PR `#94`) |
| Multi-GPU TP / `RHELPER_TP` | **WIRED** | Live TP=2/4/8 (`d=0.000000`, PR `#93`) + live `MAYA_DS4_RHELPER_TP=2` (`max_abs=3.58e-07`, PR `#89`) |
| Batched `--parallel N` | **WIRED** | Bit-exact `parallel == solo` + `#2199` parallel lookup gate + `#2238/#2240` verify (PR `#94`) |
| Long-Context (MLA Cold Pages + Engram) | **WIRED** | DS4 MLA cold pages (`0.64 GiB` @ 1M FP8 `cos=0.9996`, PR `#73`, `#98`) + 152 GB NVMe Engram row-streaming |

### Remaining Blockers Before Default Flip (`legacy` -> `core`)

1. **Direct EXL3 safetensors container loader (or `.gguf`/`.fitq` pack) for 9-GPU `ds4` A/B:** `maya-core` currently opens `.gguf` and `.fitq` files directly and rejects the 46-shard HuggingFace EXL3 safetensors directory; wire clean-room EXL3 safetensors loading (or convert/stage a `ds4` GGUF on the 9-GPU host) and match/beat `v1.2.43` `maya-ds4` (`43.06` pure / `145.03 tok/s` DSpark+lookup).
2. **Formal real-weight KLD (`<= +0.002`)** across both EXL3 3.5 bpw and IQ1_S checkpoints, plus live DS4 vision (`mmproj`) GPU parity.
3. **Stage 1-5 prerequisites:** `qwen4moe`, `ik2`, `hy4`, `nemochonk`, and `glm53` must pass cutover first.

---

## PR Reference Index (`#66`-`#111`)

| PR | Scope | Key Contribution |
|---:|---|---|
| `#66` | Unified Cache Phase 2 | Clean-room exact `BoxIndex` (`~14.2x` smaller than FP16 KV, 100% UB soundness) |
| `#67` | Track 1 TP AllReduce | 1-hop P2P A2A BF16 AllReduce + TP Graph helpers (`1.31x-3.00x` vs FP32-Star, 0 sanitizer errors) |
| `#68` | Track 3A (`v1.2.43` DS4/Hy4) | `row_top` 2-stage (`6.3 us`), `light_lpr16`, `#1328` guards, `#2233` MXFP4 `down_rows2`, `#2237` `sdot4`/`dp4a` |
| `#69` | Track 3B (`v1.2.43` NC/ik2) | `seal4` KV (`cos=0.9985`), `MAYA_NC_Q8_FLOAT`, `MAYA_NC_LOOKUP_JSON`, `IK2_CAPE_POOL`, `IK2_CASE_SKIP` |
| `#70` | Track 3C (`v1.2.43` `serve/`) | HTTP/1.1 chunked keep-alive, `LoopGuard` `#2155`/`#2164`, `/apply-template`, `#2235`/`#1989`/`#1993` |
| `#71` | Track 4 A/B Harness | `tools/maya_core_ab_cutover.py` strict 6-model scope + KLD/throughput/cancel harness |
| `#72` | H19 Release Packager | Deterministic local zip packager + Ed25519 signing/verification (`tools/maya_core_release_pack.py`) |
| `#73` | H12 Cache Phase 2.5 | GPU `BoxIndex` (`0.937 ms` @ 1M on 5060 Ti), `AsyncColdKvPrefetcher`, DS4 MLA cold pages |
| `#74`-`#77` | H14-H17 `maya_app/` | Clean-room `registry`, `cli_aliases`, `config_store`, `tok`, `chat`, `serve`, `install` (Goal-3) |
| `#78` | H6 EXL3 Kernels | Clean-room 1.5-8.0 bpw EXL3 CUDA (`479-589 GB/s`, 0 spills) + AVX2/AVX-512 |
| `#79` | H7 Prefill Pipeline | 96 KiB SMEM carveout, Volta FP16 MLA, RDNA3/4 stride padding, `sm_120a` W4A8 guard |
| `#80` | H11 Pack Loader | Semver `maya_pack_v2` loader (`RTLD_LOCAL` / `LoadLibraryExW`), mixed-vendor registry, `MAYA_BLOB_ENTRY` |
| `#81` | H10 Exact-Suite | Built-in `--exact-suite <id>` (8 invariants + Contract Gates `G1..G6` + planted-fault controls) |
| `#82` | H9 Probe & Plan | Native `--probe --json` and 6-model `--plan <id> --json` |
| `#83` | H13 StepGraph Audit | Ring-buffered `run_void()`, teardown drain, Linux `MAYA_HOST_ALLOC=nostall` hardening (0 memcheck/racecheck) |
| `#84` | H8 CPU Hybrid Sprint | AVX2/AVX-512 `iq2v`/`iq1v` & multi-row batched CPU GEMV/GEMM (`35.5 GB/s` Q8_0 vs `30.1 GB/s` memcpy) |
| `#85` | H31 `v1.2.44` Fixes | 11 `v1.2.44` fixes wired live (`#2251`, `#2250`, `#2245`, `#2247`, `#2261`, `#2031`, `#2062`, `#1935`, `#2166`, `#2113`, `#2167`) |
| `#86` | H30 `maya_app` Unify | Unified `maya_app/` + live `maya.sh`/`setup.sh`/`START-MAYA.bat` + Web UI serving (97/97 tests) |
| `#87` | H28 Live Ops Wiring | Wires `#68`/`#69`/`#78`/`#79`/`#80`/`#81` into live `q4g_backend.cu`, `packs.cpp`, `q4s_ext_*.cpp`, `q4_main.cpp` |
| `#88` | H24 CPU RAM Lane Live | Live `CpuRamExpertLane` + hot-expert VRAM swap + `#2166` swap fence + `#2113`/`#2119`/`#2162` |
| `#89` | H22 Lead+Helper Live | Live asymmetric Lead+Helper split, half-chunk ping-pong overlap, `MAYA_DS4_RHELPER_TP`, remote YOCO KV |
| `#90` | H23 Drafters Live | Live DFly2.1 shared `Q6_K` + `df.snap`, DSpark XS2 + VRAM yield, MTP/DFlash2 + `#1935` cooldown |
| `#91` | H20-LIVE Report | Real-weight 9-GPU A/B baselines (`hy4` 145 GiB, `ds4` EXL3 3.5bpw, `qwen4moe`, `ik2`, MXFP4 TC) + `nsys` top-10 |
| `#92` | H33 Release Dry-Run | Real Goal-3 local release dry-run (`v1.0.0`->`v1.1.0`->rollback + offline bundle, live CUDA 16/16 exact) + MSVC 7/7 |
| `#93` | H21 Multi-GPU TP Live | Live TP=2/3/4/8 via `TpA2aCommunicator`, `TpGraphCoordinator`, replicated shared experts, DFly2.1 `head_tp` guard |
| `#94` | H25 `--parallel N` Live | Live batched `--parallel N` decode + batched graph capture + `#2238/#2240` MTP verify + `#2199` + `#2241` |
| `#95` | H34 Cutover Policy | Model-by-model fail-closed `--engine core` cutover evaluator, 6-model parity records & legacy retirement checklist |
| `#96` | H32 Long-Ctx & Soak | 128K-1M needle+KLD gate + `tools/maya_core_soak_h32.py` live mixed multi-slot soak driver |
| `#97` | H27 Live Vision | Live GPU mmproj vision encoders, `VisionLender` zero-idle-VRAM & `#2215` prefix skip |
| `#98` | H26 Live KV/ColdKv | Live `ik2` `GpuStore` (F16/FP8), `BoxIndex` + async `ColdKv`, and `ds4` `MLA_FP4` cold paging |
| `#99`-`#104` | H29a-H29f Speed Sprints | Real-weight `>= 80%` hardware-ceiling CUDA/HIP kernel speed sprints across all 6 in-scope models (0 spills) |
| `#105` | H38 Retirement Hygiene | Fail-closed legacy retirement & clean-tree hygiene gate (`tools/check_legacy_retirement.py`) |
| `#106` | H37 GPU DFlash2 | GPU-resident graph-captured DFlash2 drafter in `--serve` and sampled `T>0` decoding |
| `#107` | H39a IQ MoE Fast | Real shipping IQ (`IQ1_S`/`IQ2_XXS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`) fast MoE decode kernels (`hy4`/`glm53`/`ds4`) |
| `#108` | H39b MoE Prefill GEMM | Grouped/bucketed `T>8` MoE prefill GEMMs across all 5 plug-in models (up to `50.21x` on V100, `+40-117%` on ROCm) |
| `#109` | H39c NC IQ Fixes | Fixed `nemochonk` `IQ2_M` fast-mode `p512` NaN and `IQ3_S` serve warmup SIGSEGV (`1.05-1.06x` `v1.2.43` on ROCm) |
| `#110` | H39d GLM53 Parity/Draft | Fixed `glm53` DSA WAW race, MLA `--repeatable` parity, metadata defaults, and live `--serve` MTP/DFlash2 |
| `#111` | H39e Hy4 Q4_0 & Headroom | Fixed `q4k_moevf_down_q4_0_fast_body` signed offset (**404x** `row 1 KL` drop) & 9-GPU `gpu0` headroom (**1.73x**) |
| `H42-FINAL` | Unified 9-GPU Confirmation Gate | Full `f0718d399` 9-GPU validation (`308/310` CTest 0 FAIL, `6/6` exact-suite, `0` sanitizer errors, `0B` Wave-4D/4E spills, live 9-GPU ABBA on `Hy4.1` & `ds4`, plus surgical `prefers_comm_streams` 4.28x `Hy4.1` `p512` fold recovery & `count==1` Engram graph-capture fix) |
| `d68073f34` | Cross-Toolchain Micro-Fold & v2.0.0 Prep | Reconciled Volta `sm_70` 13-cell gate, 9-GPU `H42-FINAL`, AMD ROCm 7.14 (`Gorgon Halo (192 GB unified)` + `RX 7900 XTX`), and 3-toolchain Windows MSVC/CUDA + Intel Arc B580 SYCL (Windows + WSL2, ZeBIN `#1647` PASS, Goal-3 dry-run PASS, HTTP `301`/`302`/`307`/`308` redirect upgrade resilience, dual-mode retirement & URL hygiene gates; global defaults remain fail-closed `legacy`) |
| `Phase 5B` | Tooling & Evidence Hardening (`6f038a7f5` + `L1`) | Anchored engine SPDX/Spec doc validators, strict release-record & freshness binding (`--release-check`), full-1a archived `v1.2.45` comparison support, expanded retirement/package/URL scans; final `v2.0.0` RC parity & speed evidence remains `[PHASE 6 PENDING]` |
