<!-- Spec: docs/maya-core/spec/contract-gates.md -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: tools/maya_core_soak_h32.py, docs/maya-core/CUTOVER-AND-ONBOARDING.md -->
# Maya-Core H36 Sustained 30-Minute Mixed Soak Report

**Date:** 2026-12-27
**Branch / Binary Build:** `dev/maya-core-master-1226` (`7bf2e484`, rebased onto unified `8d697b6b`, CUDA 13.4 `sm_86;sm_120`)
**Soak Driver:** `python3 -W error::ResourceWarning tools/maya_core_soak_h32.py`
**Acceptance Gates:**
- Duration: `1800s` (30 minutes) continuous mixed workload per GPU
- Concurrency & Cancellation: `--parallel 4` shared-prefix bit-exact isolation vs solo baseline, rotating mid-stream `STOP <rid>` cancellations, `PAUSE <rid> keep` + `Q4CV` slot-keep persistence, and 4 post-soak rapid reload cycles
- Drift & Stability Ceiling: `<= 0.5 MiB/min` post-warmup Process VmRSS slope, `<= 0.5 MiB/min` GPU VRAM slope, `0` bit-exact mismatches, `0` protocol errors, `0` crashes, `0` Python `ResourceWarning`s

---

## Executive Summary -- PASS (Dual-Architecture Ampere `sm_86` + Blackwell `sm_120`)

Both independent 30-minute CUDA soaks ran concurrently on disjoint GPUs (GPU 0 NVIDIA GeForce RTX 3090 24 GiB and GPU 1 NVIDIA GeForce RTX 5060 Ti 16 GiB) and **PASSED every gate with `+0.0000 MiB/min` RSS and VRAM drift**:

| Metric | GPU 0: RTX 3090 (`sm_86`) | GPU 1: RTX 5060 Ti (`sm_120`) | Combined Total / Gate |
|---|---|---|---|
| **Verdict** | **`PASS`** | **`PASS`** | **`2 / 2 PASS`** |
| **Model** | `bench/qwen4moe/q4tiny-full.gguf` | `bench/qwen4moe/q4tiny-wide.gguf` | `qwen4exp` (vocab=640) |
| **Config** | `--backend cuda --gpus 0 --parallel 4 --max-context 1024` | `--backend cuda --gpus 1 --parallel 4 --max-context 1024` | `--ignore-cal --repeatable` |
| **Duration** | `1800.00 s` (target `1800 s`) | `1800.01 s` (target `1800 s`) | `3600.01 GPU-sec` |
| **Rounds Completed** | `24,113` (`8,038` parallel, `8,038` STOP, `8,037` PAUSE) | `21,915` (`7,305` parallel, `7,305` STOP, `7,305` PAUSE) | **`46,028` rounds** |
| **Total Requests / Tokens** | `96,452` / `2,961,861` | `87,660` / `3,199,585` | **`184,112` reqs / `6,161,446` toks** |
| **Mid-Stream `STOP` Issued / Observed** | `8,038` / `8,038` (`100.0%`) | `7,305` / `7,305` (`100.0%`) | **`15,343 / 15,343` (`100.0%`)** |
| **Rapid Reload Cycles (Mean Time)** | `4` (`1.61 s`) | `4` (`2.04 s`) | **`8` cycles** (`0` errors) |
| **Bit-Exact Mismatches** | `0` | `0` | **`0`** (gate: `0`) |
| **Protocol Errors / Crashes** | `0` / `0` | `0` / `0` | **`0` / `0`** (gate: `0`) |
| **Python `ResourceWarning`s** | `0` (`-W error::ResourceWarning`) | `0` (`-W error::ResourceWarning`) | **`0`** |
| **1 Hz Telemetry Samples** | `1,677` | `1,677` | `3,354` samples |

---

## Run 1: NVIDIA GeForce RTX 3090 (`sm_86`, GPU 0) -- `q4tiny-full.gguf`

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 -W error::ResourceWarning tools/maya_core_soak_h32.py \
  --engine ./build-cuda-pack/maya-core \
  --model bench/qwen4moe/q4tiny-full.gguf \
  --backend cuda --gpus 0 --parallel 4 --max-context 1024 \
  --duration-sec 1800 --reload-cycles 4 \
  --max-rss-slope-mib-per-min 0.5 --max-vram-slope-mib-per-min 0.5
```

### RSS & VRAM Telemetry (`1,677` 1 Hz Samples)

| Metric | Start | Post-Warmup | End | Min..Max | Delta (Post-Warmup) | Slope (MiB/min) | Gate (`<= 0.5`) |
|---|---:|---:|---:|---|---:|---:|---|
| Process VmRSS (MiB) | `1065.81` | `1066.38` | `1066.38` | `1065.81..1066.38` | `+0.004` | **`+0.0000`** | **PASS** |
| GPU VRAM (MiB) | `392.00` | `392.00` | `392.00` | `392.00..392.00` | **`+0.000`** | **`+0.0000`** | **PASS** |

---

## Run 2: NVIDIA GeForce RTX 5060 Ti (`sm_120`, GPU 1) -- `q4tiny-wide.gguf`

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 -W error::ResourceWarning tools/maya_core_soak_h32.py \
  --engine ./build-cuda-pack/maya-core \
  --model bench/qwen4moe/q4tiny-wide.gguf \
  --backend cuda --gpus 1 --parallel 4 --max-context 1024 \
  --duration-sec 1800 --reload-cycles 4 \
  --max-rss-slope-mib-per-min 0.5 --max-vram-slope-mib-per-min 0.5
```

### RSS & VRAM Telemetry (`1,677` 1 Hz Samples)

| Metric | Start | Post-Warmup | End | Min..Max | Delta (Post-Warmup) | Slope (MiB/min) | Gate (`<= 0.5`) |
|---|---:|---:|---:|---|---:|---:|---|
| Process VmRSS (MiB) | `936.00` | `937.11` | `937.12` | `936.00..937.12` | `+0.004` | **`+0.0000`** | **PASS** |
| GPU VRAM (MiB) | `282.00` | `282.00` | `282.00` | `282.00..282.00` | **`+0.000`** | **`+0.0000`** | **PASS** |

---

## Conclusions

1. **Zero Memory / VRAM Leakage:** Over `46,028` mixed `--parallel 4` rounds (`184,112` requests, `6.16M` tokens, `15,343` mid-stream `STOP` cancels, `15,342` `PAUSE keep` slot-keep persistences, and `8` rapid engine reloads), both Ampere (`sm_86`) and Blackwell (`sm_120`) exhibited `+0.0000 MiB/min` RSS and VRAM slopes (`+0.004 MiB` RSS delta, `+0.000 MiB` VRAM delta).
2. **Bit-Exact Cross-Slot Isolation Under Continuous Cancellation:** Zero bit-exact token mismatches (`0 / 184,112` requests) between concurrent `--parallel 4` slots and the solo `--parallel 1` reference despite `15,343` mid-stream `STOP` cancellations and `15,342` `PAUSE keep` cycles.
3. **Clean Process & Resource Hygiene:** Zero crashes, zero protocol errors, clean `QUIT` exit code `0` across all primary and reload cycles, and zero Python `ResourceWarning`s under `-W error::ResourceWarning`.
