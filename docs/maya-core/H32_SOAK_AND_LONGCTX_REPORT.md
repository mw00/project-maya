<!-- Spec: docs/maya-core/spec/contract-gates.md -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Project Maya - Maya-Core: Task H32 Long-Context (`128K`..`1M`) Needle+KLD & Mixed Soak Report

## Overview

Task H32 adds a clean-room long-context verification suite and mixed multi-slot soak harness covering:

1. **Long-Context (`128K`, `256K`, `512K`, `1M` tokens) Needle-in-a-Haystack + KLD (`<= +0.002`) Gate** (`tests/maya-core/test_h32_longctx_soak.cpp`, CTest `q4_h32_longctx_soak`):
   - Exercises `maya::kv::BoxIndex` (`block_size = 16`, `refresh_interval = 1`, GQA 2:1, `top_k_blocks = 32`, `neighbor_radius = 1`, `sink_blocks = 2`, `local_blocks = 4`) paired with `maya::kv::ColdKvStore` (`direct_io = true`, 4 KiB sector-aligned NVMe reads/writes, strict rotational HDD refusal).
   - Plants 5 distinct needles per context at **0%, 25%, 50%, 75%, and 99%** depth plus semantic distractors, streams FP16 K+V blocks to `ColdKvStore` (1 exact 4 KiB sector per 16-token block), clears the warm cache, fetches only BoxIndex-selected blocks via gap-coalesced `O_DIRECT` reads, and compares exact streaming full-context attention against sparse ColdKvStore-fetched attention.
2. **CPU & GPU Mixed Multi-Slot Soak Suites** (`tests/maya-core/test_h32_longctx_soak.cpp`, `tests/maya-core/cuda_h32_soak_test.cpp`, CTest `q4_test_h32_soak`):
   - `--parallel 4` shared `PrefixBlockPool` multi-slot execution with random mid-stream `STOP <rid>` cancellations verifying 100% bit-exact sibling completion vs solo reference.
   - `Q4RF` slot save/restore round-trips (`rp_take` / `rp_write` / `rp_read` / `seq_restore`) and 4-thread concurrent `PrefixBlockPool` Cold L4 `O_DIRECT` reloads with tracked allocator leak verification (`0` leaks).
   - Rapid context create/destroy/reload cycles across hybrid recurrent + attention architectures (`nemochonk`, `glm53`, `hy4`).
   - `VisionLender` / `VisionRuntime` 0-idle-VRAM borrow/encode/reclaim rounds (`lent_bytes() == 0`, `cached_bytes() == 0` when idle, tiled output bit-exact).
3. **Live Binary Mixed Soak & RSS/VRAM Monitor Driver** (`tools/maya_core_soak_h32.py`):
   - Drives a live `maya-core --serve` process with `--parallel 4`, rotating `--parallel` shared-prefix isolation rounds, mid-stream `STOP <rid>` cancellation rounds, `PAUSE <rid> keep` rounds, `Q4CV` slot-keep persistence, and post-soak rapid reload cycles.
   - Supports fast CI soak (`--duration-sec 30`, default), 1-hour production soak (`--duration-sec 3600`), arbitrary GGUF models (including 145 GiB `Hy4.1-flash-INT4.gguf`), optional `--compute-sanitizer` (`memcheck --error-exitcode 99`), 1 Hz `/proc/<pid>/status` VmRSS + `nvidia-smi` VRAM sampling, OLS slope regression, and JSON/Markdown report export.

---

## 1. Long-Context (`128K`..`1M`) Needle-in-a-Haystack & KLD Results

Measured on Linux x86-64 (`WD_BLACK SN770M` NVMe `/var/tmp`, real `O_DIRECT` active, `q4_h32_longctx_soak_test` compiled with `-Wall -Wextra -Werror -ffp-contract=off`):

| Context Length | Tokens | Total Blocks (`B=16`) | Needle Depths (`0/25/50/75/99%`) Recall | Max Attn KLD (`<= +0.002`) | Max Output Logit KLD (`<= +0.002`) | Avg Selected Blocks | `BoxIndex` Size | `ColdKvStore` `O_DIRECT` | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **128K** | 131,072 | 8,192 | **5 / 5 (100%)** | `0.000013` | `0.000000` | 304.4 (3.72%) | 1.03 MiB | `true` | 0.32 s |
| **256K** | 262,144 | 16,384 | **5 / 5 (100%)** | `0.000027` | `0.000000` | 309.2 (1.89%) | 2.06 MiB | `true` | 0.59 s |
| **512K** | 524,288 | 32,768 | **5 / 5 (100%)** | `0.000054` | `0.000000` | 308.6 (0.94%) | 4.12 MiB | `true` | 1.14 s |
| **1M** | 1,048,576 | 65,536 | **5 / 5 (100%)** | `0.000108` | `0.000000` | 310.6 (0.47%) | 8.25 MiB | `true` | 2.25 s |

- Rotational HDD refusal check: **PASS** (`ColdKvStore` refused mock `queue/rotational == 1` path before file creation).
- All 4 context tiers passed **100% needle recall** and stayed more than **18x below** the `+0.002` KLD gate even at `1M` tokens (`0.000108` vs `0.002000`), while fetching only `0.47%` of cold blocks from NVMe.

---

## 2. CPU Mixed Soak & CTest Results (`q4_h32_longctx_soak_test`)

| Check | Coverage | Result |
|---|---|---|
| `--parallel 4` shared `PrefixBlockPool` + mid-stream `STOP` | 8 rounds, random victim slot cancelled mid-stream | **PASS** (`8/8` `STOP` cancels, `0` sibling drift) |
| `Q4RF` save/restore + 4-thread `PrefixBlockPool` Cold L4 | 8 `Q4RF` round-trips + 96 concurrent cold `O_DIRECT` reloads | **PASS** (`0` tracked leaks) |
| Rapid context create/destroy/reload | 15 cycles across `nemochonk`, `glm53`, `hy4` (`n_ctx` 128/256) | **PASS** (100% bit-exact) |
| `VisionLender` / `VisionRuntime` 0-idle-VRAM | 64 borrow/encode/reclaim rounds (full vs 1-row tiled) | **PASS** (tiled bit-exact, `idle = 0 B`) |
| RSS & Tracked Allocator Monitor | `VmRSS` before=`9200 KiB`, post-warmup=`11480 KiB`, end=`11412 KiB` | **PASS** (`delta = -68 KiB`, `leaks = 0`) |

CTest execution (`build-cpu`, CPU-only build):
- `q4_cache_phase3`: **Passed** (`0.51 s`)
- `q4_box_index`: **Passed** (`0.01 s`)
- `q4_h32_longctx_soak`: **Passed** (`5.58 s`)
- `cuda_h32_soak_test.cpp`: syntax verified cleanly with `g++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror -ffp-contract=off`.

---

## 3. Live CUDA GPU 0 Mixed Soak Telemetry (`tools/maya_core_soak_h32.py`)

### 3.1 Live 20-Second CUDA Soak (NVIDIA GeForce RTX 3090, GPU 0)

Command:
```bash
python3 -W error::ResourceWarning tools/maya_core_soak_h32.py \
  --engine /home/ubuntu/project-maya-core/build-cuda-pack/maya-core \
  --model /home/ubuntu/project-maya-core/bench/qwen4moe/q4tiny-full.gguf \
  --backend cuda --gpus 0 --duration-sec 20
```

| Metric | Value |
|---|---|
| Status | **PASS** (`0` `ResourceWarning`s) |
| GPU | NVIDIA GeForce RTX 3090 (`dev=0`, `sm_86`, 24 GiB) |
| Parallelism / Context | `--parallel 4`, `--max-context 1024`, `--repeatable` |
| Duration | `20.004 s` (target `20 s`), 19 telemetry samples (1 Hz) |
| Total Soak Rounds | `268` (`parallel=90`, `stop_cancel=89`, `pause_keep=89`) |
| Total Requests / Tokens Generated | `1,072` requests / `32,829` tokens |
| Mid-Stream `STOP` Issued / Observed `cancel` | `89 / 89` (100% mid-stream cancel catch rate) |
| Rapid Reload Cycles (Mean Latency) | `2` cycles (`3.27 s` mean) |
| Bit-Exact Mismatches vs Solo Baseline | **0** |
| Protocol Errors / Crashes | **0 / 0** |

| Telemetry Stream (1 Hz) | Start | Post-Warmup (`t >= 3.24 s`) | End (`t = 19.44 s`) | Min..Max | Delta (Post-Warmup) | OLS Slope (MiB/min) |
|---|---:|---:|---:|---:|---:|---:|
| Process `VmRSS` (MiB) | 1055.73 | 1056.39 | 1056.39 | 1055.73..1056.39 | **`+0.000`** | **`+0.0000`** |
| GPU VRAM (Per-PID, MiB) | 392.00 | 392.00 | 392.00 | 392.00..392.00 | **`+0.000`** | **`+0.0000`** |
| GPU VRAM (Device Total, MiB) | 400.00 | 400.00 | 400.00 | 400.00..400.00 | **`+0.000`** | **`+0.0000`** |

### 3.2 Live `compute-sanitizer --tool memcheck` GPU Pass (RTX 3090, GPU 0)

Command:
```bash
PATH="/usr/local/cuda/bin:$PATH" python3 -W error::ResourceWarning tools/maya_core_soak_h32.py \
  --engine /home/ubuntu/project-maya-core/build-cuda-pack/maya-core \
  --model /home/ubuntu/project-maya-core/bench/qwen4moe/q4tiny-full.gguf \
  --backend cuda --gpus 0 --duration-sec 3 --reload-cycles 0 --compute-sanitizer
```

| Metric | Value |
|---|---|
| Status | **PASS** (`compute-sanitizer --tool memcheck --error-exitcode 99`, exit code `0`) |
| Rounds / Requests / Tokens | `3` rounds (`parallel=1`, `stop_cancel=1`, `pause_keep=1`), `12` requests, `342` tokens |
| Mid-Stream `STOP` Issued / Observed `cancel` | `1 / 1` |
| Bit-Exact Mismatches / Protocol Errors / Crashes | `0 / 0 / 0` |
| Post-Warmup GPU VRAM Delta / Slope | `+0.000 MiB` / `+0.0000 MiB/min` (`830.00 MiB` flat across 9 samples) |

---

## 4. Production 1-Hour Soak Invocation (e.g. 145 GiB `Hy4.1-flash-INT4.gguf`)

```bash
python3 -W error::ResourceWarning tools/maya_core_soak_h32.py \
  --engine /path/to/maya-core \
  --model /path/to/Hy4.1-flash-INT4.gguf \
  --backend cuda --gpus 0,1,2,3 --parallel 4 --max-context 32768 \
  --duration-sec 3600 --ready-timeout 600 --req-timeout 180 \
  --json-out soak_hy4_1h.json --md-out soak_hy4_1h.md
```
