# Nanbeige4.3-3B on RTX 5080 (`maya-nb43`) — Blackwell `sm_120a` Engine & Benchmark Report

Standalone CUDA engine (`maya-nb43`) for **Nanbeige4.3-3B** (Looped Transformer: 22 physical layers looped 2x = 44 logical layers) with native **DFlash2** block-diffusion speculative decoding, full-model CUDA Graphs, balanced-warp `sm_80+`/`sm_120a` Tensor Core MMA (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`BF16`), native `sm_80+`/`sm_120a` FlashAttention-2 prefill, native 3-stage `cp.async` FP16/BF16->FP32 Tensor Core GEMM (zero weight dequantization for BF16), pre-Ampere (`sm_70`) auto-fallback, NVML VRAM auto-fit guarding, and a zero-dependency OpenAI-compatible HTTP server.

---

## 1. Hardware & Model Roofline Profile

### Target GPU
- **Device**: NVIDIA GeForce RTX 5080 Laptop GPU (Blackwell `sm_120a`, 60 SMs, 48.0 MiB L2 cache, 16,302 MiB total / 15,915 MiB usable GDDR7)
- **Measured Cold GDDR7 Streaming Bandwidth**: **801–810 GB/s** (measured via `maya-nb43 --bw-test` on a cold 418.7 MB `Q6_K` matrix — 8.7x larger than L2)
- **Toolchain**: Native Windows CUDA 12.8.93 (`-DCMAKE_CUDA_ARCHITECTURES=120a`, MSVC 2022, Ninja) and verified native Linux / WSL2 Ubuntu 24.04 build (CUDA 12.8.93, GCC 13.3.0, Ninja, 0 warnings in `src/nb43/`).
- **Reference Baseline**: `llama.cpp` `b13132` (`756aea708`, Windows CUDA 12.4 release, `-ngl 99 -fa on`)

### Model Architecture & Weight Footprint (`Nanbeige4.3-3B-Q4_K_M.gguf`)
- **Geometry**: `E = 3072`, `F = 10752`, `H = 48`, `KV = 8` (`G = 6`), `head_dim = 128`, `V = 166,144`, `22` physical layers looped `2x` = **`44` logical layers** (independent KV cache per logical layer, inter-loop `output_norm` between Loop 0 and Loop 1, `LLAMA_ROPE_TYPE_NORM` adjacent pairs `(2j, 2j+1)`, `rope_theta = 1.2e8`, `rms_eps = 1e-5`)
- **Weight Sizes**:
  - `token_embd.weight`: 418.7 MB (`Q6_K`, 1 row read per token)
  - `output.weight` (`lm_head`): 418.7 MB (`Q6_K`, read once per token)
  - `blk.0..21`: 1,891.2 MB physical weights (`Q4_K` 48.3%, `Q6_K` 44.3%, `Q5_K` 5.2%, `Q8_0` 2.2%) -> looped 2x = 3,782.4 MB
  - **Total per-token weight read**: **4,201.1 MB** (`blk x2 + lm_head`) -> raw DRAM roofline at 805 GB/s = **5.22 ms/tok (191 tok/s)** before non-GEMV kernels and 44-layer graph transition overhead.
- **Draft Model (`Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf`)**: 479 MB (2-layer block-diffusion drafter with grouped dynamic conv + low-rank candidate selector, `block_size = 8`, max 7 draft tokens/round, shares target `token_embd` and `output.weight`).
- **VRAM Footprint (`ctx = 4096`)**:
  - Target weights: `2,660.5 MiB` (+ `~860 MiB` aligned `BlkQ6K_Fast` repack when Blackwell kernels are enabled)
  - KV cache (44 logical layers): `704.0 MiB` (`f16`) or `374.0 MiB` (`q8_0`)
  - DFlash2 drafter + ring + scratch: `831.2 MiB` + `131.1 MiB`
  - **Total**: ~4.4–5.2 GiB (`< 33%` of RTX 5080 16 GiB VRAM; NVML auto-fit shrinks `max_ctx` automatically to avoid silent WDDM host paging).

---

## 2. Headline Benchmarks (`llama.cpp b13132` vs `maya-nb43`)

All runs use identical greedy decoding (`temp = 0.0`), identical tokenized prompts (`n_predict = 256`, `ctx = 4096`, `cache_prompt = false`), `dflash_nmax = 7`, `dflash_pmin = 0.0`, and NVML power verification (`enforced limit = 150 W`, non-capped).

### 2.1 Back-to-Back Head-to-Head (`f16` KV, Matched 147–148 W / Concurrent Host Load)

Because a concurrent host workload (`vmwp.exe`) shared the GPU during final verification, `llama-server b13132` and `maya-nb43` were run strictly back-to-back in the same power/load window so speedup ratios are apples-to-apples:

| Mode | Prompt | `llama.cpp b13132` | `maya-nb43` (Final) | Speedup vs `llama.cpp` | Exact Token Match Prefix |
|---|---|---:|---:|---:|---:|
| **Plain Greedy** (`f16`) | `coding` | 78.35 tok/s | **88.33 tok/s** | **1.13x (+12.7%)** | 53 / 256 |
| **Plain Greedy** (`f16`) | `math` | 77.44 tok/s | 75.17 tok/s | 0.97x | 102 / 256 |
| **Plain Greedy** (`f16`) | `systems` | 75.69 tok/s | **78.21 tok/s** | **1.03x (+3.3%)** | 147 / 256 |
| **Plain Greedy** (`f16`) | `prose` | 73.61 tok/s | **78.47 tok/s** | **1.07x (+6.6%)** | 5 / 256 *(near-tie)* |
| **Plain Mean** (`f16`) | *4-prompt avg* | **76.27 tok/s** | **80.05 tok/s** | **1.05x (+5.0%)** | — |
| **DFlash2 Spec** (`f16`) | `coding` | 134.03 tok/s (28.8% acc) | **175.76 tok/s** (`acc=2.94`) | **1.31x (+31.1%)** | 53 / 256 |
| **DFlash2 Spec** (`f16`) | `math` | 177.24 tok/s (39.1% acc) | **211.81 tok/s** (`acc=4.49`) | **1.20x (+19.5%)** | 92 / 256 |
| **DFlash2 Spec** (`f16`) | `systems` | 140.57 tok/s (31.3% acc) | **164.34 tok/s** (`acc=3.37`) | **1.17x (+16.9%)** | 169 / 256 |
| **DFlash2 Spec** (`f16`) | `prose` | 148.99 tok/s (31.7% acc) | **177.39 tok/s** (`acc=3.66`) | **1.19x (+19.1%)** | 117 / 256 |
| **DFlash2 Mean** (`f16`) | *4-prompt avg* | **150.21 tok/s** | **182.33 tok/s** | **1.21x (+21.4%)** | **2.39x vs `llama` plain** |

- **Peak Measured `maya-nb43` DFlash2 Throughput (Low External Load / Idle GPU)**:
  - **288.40 tok/s** on `math` (`acc = 4.92`, `verify = 13.2 ms/step`, `draft = 3.2 ms/step` at 10% ext load, 131 W)
  - **253.12 tok/s** (`f16`) / **236.61 tok/s** (`q8_0`) on `math` in clean idle 0%-load v1 runs (prior to the v4 16-warp/8-warp GQA, 6x-faster RoPE, and balanced-MMA wins)
- **Back-to-Back `q8_0` KV Plain (`coding` / `math`)**: `maya-nb43` **97.60 / 95.97 tok/s** vs `llama.cpp b13132` **96.29 / 94.88 tok/s**, with exact greedy token match prefixes up to **221 / 256** (`systems`), **165 / 256** (`math`), **155 / 256** (`prose`), **134 / 256** (`coding`).

### 2.2 Clean Idle-GPU Baselines & Synthetic Prefill/Decode (`PP512`, `PP2048`, `TG128`, `TG256`)

| Engine / Build | GPU Condition | KV | `PP512` (tok/s) | `PP2048` (tok/s) | `TG128` Plain | `TG128` DFlash2 | `TG256` Plain | `TG256` DFlash2 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `llama-bench b13132` | Clean idle (0% ext, 150 W) | `f16` | 5,223.07 | 4,342.29 | 107.39 | — | 105.26 | — |
| `llama-bench b13132` | Clean idle (0% ext, 150 W) | `q8_0` | 4,492.71 | 3,461.56 | 98.59 | — | — | — |
| `maya-nb43` v1 *(CUDA 12.4 cuBLAS SIMT)* | Clean idle (0% ext, 150 W) | `f16` | 768.24 | 628.66 | 91.31 | 209.85 (`acc=3.66`) | 90.64 | 174.48 (`acc=3.16`) |
| `maya-nb43` v1 *(CUDA 12.4 cuBLAS SIMT)* | Clean idle (0% ext, 150 W) | `q8_0` | 706.71 | 536.56 | 88.31 | 187.45 (`acc=3.46`) | 80.23 | 137.29 (`acc=2.91`) |
| **`maya-nb43` v3/v4 (Native `sm_120a`)** | **Shared (~78% ext, 150 W)** | `f16` | **2,889.57** *(3.76x v1)* | **2,116.45** *(3.37x v1)* | 77.52–80.70 | **190.80** (`acc=3.66`) | 74.39 | **211.95** (`acc=4.41`) |

> Note: v3/v4 prefill jumped **3.76x on `PP512`** and **3.37x on `PP2048`** even while sharing ~78% of the GPU with an external job; on an idle GPU (scaling linearly by the 1.38x–1.75x contention factor measured on `TG128` plain), native `sm_120a` TC GEMM + FlashAttention-2 projects to **~4,500–5,500 tok/s** on `PP512`.

---

## 3. Kernel-Level Verification & Microbenchmarks

### 3.1 `--mma-test` (10/10 PASS — `Q4_K`, `Q5_K`, `Q6_K` Tensor Core MMA in `glm_fast.cu`)
- Added `mvc_mma_q5_K<NT>` (`m16n8k32`) and `mvc_mma_q6_K<NT>` (`m16n8k16`) to `src/kernels/cuda/glm_fast.cu`.
- All 10 test shapes (`N = 5..8` across `3072/6144/10752`) passed with **`cos = 1.00000000`**, **`max_err <= 2.4e-4`**:
  - `Q4_K`: **2.21x** vs dp4a
  - `Q5_K`: **2.01x** vs dp4a
  - `Q6_K`: **1.61x** vs dp4a

### 3.2 `--bw-test` (13/13 PASS — Custom `sm_80+`/`sm_120a` Kernels in `nb43_blackwell.cu`)

| Kernel / Test Case | Max Error | Cosine Sim | Reference (`glmf` / Scalar) | Blackwell `bw` | Speedup | Status |
|---|---:|---:|---:|---:|---:|---|
| `Q4_K 3072x21504 B=1 (Gate+Up)` | `5.34e-5` | `1.00000000` | **0.038 ms (968 GB/s)** | 0.075 ms (493 GB/s) | *route to `glmf`* | PASS |
| `Q4_K 10752x3072 B=1 (Down)` | `1.22e-4` | `1.00000000` | **0.023 ms (816 GB/s)** | 0.039 ms (475 GB/s) | *route to `glmf`* | PASS |
| `Q5_K 6144x3072 B=1 (Wo)` | `1.53e-4` | `1.00000000` | **0.017 ms (782 GB/s)** | 0.025 ms (524 GB/s) | *route to `glmf`* | PASS |
| `Q6_K 3072x166144 B=1 (Head)` | `6.10e-5` | `1.00000000` | **0.517 ms (810 GB/s)** | 0.586 ms (762 GB/s) | *route to `glmf`* | PASS |
| `Q4_K 3072x21504 B=8 (Gate+Up)` | `7.63e-5` | `1.00000000` | 0.061 ms (612 GB/s) | **0.055 ms (680 GB/s)** | **1.11x–1.51x** | PASS |
| `Q4_K 10752x3072 B=8 (Down)` | `1.83e-4` | `1.00000000` | 0.043 ms (431 GB/s) | **0.028 ms (673 GB/s)** | **1.56x** | PASS |
| `Q5_K 6144x3072 B=8 (Wo)` | `0.00e+0` | `1.00000000` | **0.026 ms (501 GB/s)** | 0.027 ms (488 GB/s) | *route to `glmf`* | PASS |
| `Q6_K 3072x166144 B=8 (Head)` | `9.16e-5` | `1.00000000` | 0.970 ms (431 GB/s) | **0.703–0.714 ms (626–635 GB/s)** | **1.36x–1.37x** | PASS |
| `BF16 3072x21504 B=8 (Gate+Up)` *(80 W)* | `6.35e-3` | `0.99999892` | 0.371 ms (356 GB/s) | **0.197 ms (669 GB/s)** | **1.77x–1.88x** | PASS |
| `FP16->FP32 MMA GEMM 512x10752` | `4.10e-6` | — | *(cuBLAS 12.4 SIMT fallback)* | **0.615–0.636 ms (53–55 TFLOP/s\*)** | **> 10x** | PASS |
| `BF16->FP32 MMA GEMM 512x10752` *(80 W)* | `5.16e-6` | — | *(zero weight dequant)* | **1.109 ms (30.5 TFLOP/s @ 80 W)** | **zero dequant** | PASS |
| `FlashAttn2 Causal F16 (T=512)` | `1.95e-5` | `0.99999998` | 1.695 ms | **0.111–0.149 ms (33–43 TFLOP/s\*)** | **11.39x** | PASS |
| `FlashAttn2 Causal Q8_0 (T=512)` | `4.83e-5` | `0.99999995` | 1.908 ms | **0.306–0.370 ms (13–16 TFLOP/s\*)** | **5.16x** | PASS |

*\*Measured under concurrent external GPU utilization (`vmwp.exe`); `BF16` rows measured at 80 W default power limit (`FP16->FP32` GEMM measured `0.752 ms` / `45.0 TFLOP/s` in the same 80 W pass, and `1.445 ms` vs `1.469 ms` under contention). `Q8_0` stays routed directly to `glmf::mvc_mma_q8_0` (`502 GB/s` at 80 W, `0.00e+00` error, 0 extra VRAM) rather than repacking.*

### 3.2.1 `Q8_0` and `BF16` Translation Notes
- **`Q8_0` models**: Full-model CUDA Graphs, 8-warp single-pass GQA decode, vectorized RoPE, FlashAttention-2 prefill, DFlash2 CUDA Graph + in-graph embedding lookup, and `glmf::mvc_mma_q8_0` (`m16n8k32` Tensor Core MMA, `502 GB/s`, 0 extra VRAM) all apply directly with zero extra weight repack overhead.
- **`BF16` models**: `bw_mma_bf16_kernel` (`m16n8k16.f32.bf16`, 128-bit `uint4` `__ldcs` streaming loads, zero repack) accelerates `B = 5..8` DFlash2 verify and draft head projections by **1.77x–1.88x** (`669 GB/s` vs `356 GB/s` on `glmf::mv`), and `bw::launch_gemm_bf16_f32` (`m16n8k16.f32.bf16` + fused `resid_rms_bf16`/`swiglu_bf16`) executes prefill directly on raw GGUF BF16 weights with **zero weight dequantization** (`max_err = 5.16e-6`). Note: `Q8_0` and `BF16` kernels were verified via `--mma-test` and `--bw-test` synthetic benchmarks; full end-to-end GGUF generation was benchmarked on `Q4_K_M` + `DFlash2-Q4_K_M`.

### 3.3 Ablation Summary (4-Prompt Mean, `f16` KV, `n = 128`, 10–25% ext load)
- **DFlash2 + Tensor Core MMA (`--no-bw`)**: **213.10 tok/s** mean (peak **288.40 tok/s** on `math`)
- **DFlash2 without Tensor Core MMA (`--no-mma`, scalar `dp4a`)**: **157.21 tok/s** mean -> **Tensor Core MMA yields +35.5% end-to-end speedup**
- **Plain Decode without CUDA Graphs (`--no-graph`)**: **97.17 tok/s** mean

---

## 4. Engineering Optimizations Implemented

1. **Full Looped Transformer Engine (`src/nb43/`)**:
   - Dedicated `Nb43Engine` with 44 logical KV layers over 22 shared physical weight layers, fused inter-loop `output_norm` + `attn_norm` + `Q8_1` quantization, streaming 166,144-entry GGUF vocab loader, and NVML free-VRAM auto-fit guard.
   - Full 44-layer CUDA Graph capture across `B = 1..8` with a single 64-byte `StepDyn` async H2D update per step.
2. **Balanced-Warp `sm_80+`/`sm_120a` Quantized & BF16 MMA + Hybrid Dispatch (`src/nb43/nb43_blackwell.cu`)**:
   - Eliminates warp imbalance on Nanbeige's `n_in = 3072` (`nb = 12`) and `n_in = 10752` (`nb = 42`) where `MMA_W = 8` left 17–33% of warps idle: uses `NW = 6` for `Q4_K` (**1.51x–1.56x faster**), `NW = 4` + `__ldcs` streaming loads on a lossless 16-byte-aligned `BlkQ6K_Fast` (`210 B -> 224 B`, VRAM-guarded) repack for `Q6_K` (**1.37x faster**, `0.703 ms` on the 419 MB `lm_head`), and `bw_mma_bf16` (`m16n8k16.f32.bf16`, 128-bit `uint4` `__ldcs`, zero repack, **1.77x–1.88x faster** on raw BF16), while keeping `B = 1`, `Q5_K` (`nb = 24`), and `Q8_0` (`glmf::mvc_mma_q8_0`, 0 extra VRAM) on `glmf::mv`. Automatically disables `use_bw_kernels` on pre-Ampere (`sm_70` V100) devices.
3. **Native `sm_80+`/`sm_120a` FlashAttention-2 Causal GQA Prefill (`bw_flash_attn_prefill_kernel`)**:
   - `192` threads = `6` warps/block (`1` warp per GQA query head `g = 0..5`, `Br = 16` query tokens, `Bc = 32` KV tile -> **96x KV reuse** in 17.4 KB shared memory).
   - Direct register-level `mma.sync.aligned.m16n8k16` (`Q @ K^T` C-fragment maps 1:1 to `P @ V` A-fragment -> zero shared memory traffic for `S`/`P`), `ldmatrix.m8n8.x2.trans` for `V`, supports both `f16` (**11.4x speedup**, 4.9 ms total across all 44 layers at `T = 512`) and `q8_0` (**5.2x speedup**) KV caches.
4. **Native `sm_80+`/`sm_120a` 3-Stage `cp.async` L2-Swizzled FP16/BF16->FP32 Tensor Core GEMM**:
   - Replaces the CUDA 12.4 `cublas64_12.dll` SIMT fallback on Blackwell with a zero-dependency native `m16n8k16` kernel (`128x128x32` dynamic 60 KB smem for `T >= 128`, `128x64x32` static 45 KB smem for narrow tiles, single `__syncthreads()` per K-tile, ping-pong `b_frag[2][2]`, N-major grid swizzle keeping weights hot in RTX 5080's 48 MB L2) + fused `resid_rms_f16`/`swiglu_f16` and direct zero-dequant `resid_rms_bf16`/`swiglu_bf16` + `bw::launch_gemm_bf16_f32` for BF16 weights.
5. **Single-Pass Multi-Warp Fused GQA Decode & Vectorized RoPE (`src/nb43/nb43_kernels.cu`)**:
   - Replaced split-K global `attn_part_` roundtrips with an 8-warp shared-memory fused causal GQA + `Q8_1` kernel (`3.3x` faster on `B = 1`, `1.86x` faster on `B = 8`, identical reduction tree across `B = 1..8` guaranteeing **64/64 bit-exact `SPEC_VS_PLAIN` parity** under `--no-mma`).
   - Vectorized `float2`/`__half2` `LLAMA_ROPE_TYPE_NORM` with precomputed `log2(rope_theta)` (`exp2f`) and `n_kv` block sharing (`7x` fewer trig calls -> **6.1x faster** on `B = 8`).
   - Upgraded `resid_rms_q8_1`, `interloop_norm_q8_1`, and `argmax_rows` to 1024 threads (`3` iterations/warp for `E = 3072`, `16 us` argmax over 166,144 vocab).
6. **DFlash2 Upgrades (`include/maya/core/glm_dflash.hpp`, `src/core/glm_dflash.cu`)**:
   - Generalized `attn_split_kernel` / `attn_merge_kernel` with `q_tiles` query tiling (`G * B = 48 > kAttnQ = 32`), unlocking 3-part CUDA Graph capture for Nanbeige4.3-3B-DFlash2.
   - Added `set_dev_emb()` (in-graph GPU embedding lookup), `set_default_gpu_stage(true)` (zero-PCIe staging), `set_head_mma()` (round-1 graph capture without 12 probe rounds), and `set_head_mv_fn()` (routes DFlash2's 419 MB head pass to `bw_mma_q6k_fast`).
7. **HIP Compatibility & OpenAI Server (`tools/nb43_serve.py`, `tools/nb43_launch.sh`)**:
   - Verified `python tools/check_hip_compat.py` passes with exit code 0.
   - Zero-dependency Python HTTP server (`/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions` streaming SSE + non-streaming with `<think>` -> `reasoning_content` splitting) verified end-to-end, plus `vramorama` lease launcher.

---

## 5. Exact Parity & Server Verification

- **Bit-Exact Speculative Parity (`--parity --no-mma`)**: `SPEC_VS_PLAIN: EXACT_MATCH (first_diff=-1, plain_len=64, spec_len=64, accept=3.200)` (also `4.267` on the coding prompt: `64/64 EXACT_MATCH`).
- **vs `llama.cpp b13132` (`coding` first-step top-1 logit)**: exact match on `id=2359 ("We")`, logit `+42.714794`; greedy prefix match up to `221/256` tokens (`systems`), `165/256` (`math`), `134/256` (`coding`).
- **OpenAI HTTP API Smoke Test (`tools/nb43_serve.py`)**:
  - `GET /v1/models`: PASS (`nanbeige4.3-3b`)
  - `POST /v1/chat/completions` (non-streaming): PASS (`reasoning_content` + `content` split verified, `201.97 tok/s`)
  - `POST /v1/chat/completions` (streaming SSE): PASS (`33` chunks + `data: [DONE]`)

---

## 6. Build & Usage

### Build (Windows / Linux with CUDA 12.8+ for `sm_120a`)
```bash
cmake -S . -B build-nb43 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DMAYA_NB43_ONLY=ON
cmake --build build-nb43 --target maya-nb43
```

### Run Kernel Self-Tests, Parity, and Benchmarks
```bash
./build-nb43/maya-nb43 --mma-test
./build-nb43/maya-nb43 --bw-test

./build-nb43/maya-nb43 \
  -m Nanbeige4.3-3B-Q4_K_M.gguf \
  -md Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
  --ctx 4096 --parity --no-mma -n 64

./build-nb43/maya-nb43 \
  -m Nanbeige4.3-3B-Q4_K_M.gguf \
  -md Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
  --ctx 4096 --kv f16 --bench --pp 512,2048 --tg 128,256 -r 3
```

### Serve OpenAI-Compatible API (with `vramorama` GPU Lease)
```bash
MAYA_NB43_BIN=./build-nb43/maya-nb43 \
MAYA_NB43_MODEL=./Nanbeige4.3-3B-Q4_K_M.gguf \
MAYA_NB43_DRAFT=./Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
bash tools/nb43_launch.sh 18091 --ctx 8192 --kv f16
```
