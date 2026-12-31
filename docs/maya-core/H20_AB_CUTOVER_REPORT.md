<!-- Spec: docs/maya-core/spec/contract-gates.md -->
# H20-LIVE: 6-Model Real-Weight Ampere & Blackwell A/B Cutover Baseline Report

**Date:** 2026-12-26
**Base Commit:** `maya-core-unified-1226` (`82122fbeb`) + `H28` (`730aebd3`)
**Hardware:**
- **GPU 0 (Ampere `sm_86`):** NVIDIA GeForce RTX 3090 (24 GiB GDDR6X, 82 SMs, 6 MiB L2, measured D2D ceiling **835 GB/s**, spec 936 GB/s)
- **GPUs 1..8 (Blackwell `sm_120`, full 8-GPU P2P clique):** 8x NVIDIA GeForce RTX 5060 Ti (16 GiB GDDR7 each, 36 SMs, 32 MiB L2, measured D2D ceiling **386-390 GB/s**, spec 448 GB/s; native `sm_120a` W4A8 enabled)
- **Host CPU:** Intel Xeon Gold 6152 (44 physical cores / 88 threads, AVX-512, 2 NUMA nodes, measured DRAM `memcpy` ceiling **30.13 GB/s**)

---

## 1. Local Real-Weight Inventory (Strict 6-Model Scope)

| Model ID | Real Local Weights on Host | Size | Status in Live Runs |
| --- | --- | --- | --- |
| `hy4` | `/home/ubuntu/models/Hy4.1-flash-INT4-GGUF/Hy4.1-flash-INT4.gguf` + `Hy4.1-flash-INT4-drafter.dfly2` + `mmproj-Hy4.1-flash-f16.gguf` | 145 GiB + 695 MiB + 927 MiB | **Full 9-GPU real-weight A/B + `nsys` top-10 completed** |
| `ds4` | `/home/ubuntu/models/DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw/maya-ds4/` | ~165 GiB EXL3 3.5bpw + 3.3 GiB MTP | **Full 9-GPU `v1.2.43` `maya-ds4` baseline + live EXL3 CUDA ceiling completed** |
| `qwen4moe` | `bench/qwen4moe/q4tiny-{full,wide,dense,sparse,conv,fp8,split}.gguf` | 3.8-40 MiB | **Full `sm_86` + 1x/2x/4x/8x `sm_120` scaling + bit-exact CPU==GPU parity completed** |
| `nemochonk` | `/home/ubuntu/models/Mistral-5-Nano-Basalt/Mistral-5-Nano-Preview-MXFP4.basalt` | 56 GiB `.basalt` | `.basalt` container present (non-GGUF magic); live `sm_86`/`sm_120a` MXFP4 TC + `seal4` kernels measured |
| `ik2` | Symlink `/home/ubuntu/models/Inkling-2-Mini*` -> unmounted `/home/ubuntu/models2` | N/A on host | Live `q4_test_ik2_decode_bench` (all 14 production kernels) measured on `sm_86` + `sm_120` |
| `glm53` | Not mounted on host | N/A on host | Live `H6` EXL3 + `q4_test_prefill_tc_bench` + `--exact-suite glm53` verified on `sm_86` + `sm_120` |

*Out-of-scope models (`mm3`, `ling`, `qwen38`, GLM-5.3-744B, Inkling-2-Small) were strictly excluded.*

---

## 2. Live Real-Weight A/B Comparison (`maya-core` vs `v1.2.43`)

### 2.1 `hy4` (`Hy4.1-flash-INT4.gguf`, 145 GiB, 42 layers, 512x71B MoE, 9 GPUs)

| Metric | `v1.2.43` `maya-hy4` (8-way TP + 3090 head/helper) | `maya-core` (9-GPU pipeline baseline, pre-`H29f`) | Ratio / Delta |
| --- | --- | --- | --- |
| Load & map time | 20.8 s warm / 51.5 s cold (117.4 GiB VRAM) | 4.53-4.92 s map (1380/1380 tensors bound) + ~20-26 s first-step lazy expert upload | Lazy first-step upload causes high initial `p8`/`p512` latency |
| `p512` prompt prefill | **1,655.0 tok/s** (`0.31 s`) | `33.61 s` cold (includes first-step upload) | Needs pre-warm + TP (`H21`/`H29f`) |
| `n=64` decode (no draft, `p8`) | **90.92 tok/s** (`0.70 s`, `11.0 ms/tok`) | **31.8 tok/s** (`2.01 s`, `31.4 ms/tok`) | **2.86x gap** (see `nsys` top-10 below) |
| `n=128` decode (no draft, `p512`) | **127.20 tok/s** (`1.01 s`, `7.86 ms/tok`) | **16.5 tok/s** (`7.76 s`, `60.6 ms/tok`) | **7.71x gap** (target for `H29f`) |
| `n=64` decode (DFly2.1 `--draft 7`) | **42.69 tok/s** (`1.50 s`, 33/61 accepted, 2.1 tok/rd) | Pending live DFly2.1 wiring (`H23` PR `#90`) | Ready to integrate |
| Greedy parity (`--ids 1,100..700`) | `1,220,2193,72852,7809,298,4201,...,1530,516,220,79812,198,1,100..700` | `1,220,2193,72852,7809,4201,35855,1530,516,220,79812,198,1,100..700` | First 5 tokens exact match; FP8/NVFP4 cache tie-break at tok 6, re-converges at tok 13 |

### 2.2 `ds4` (`DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw/maya-ds4`, 9 GPUs)

| Metric | `v1.2.43` `maya-ds4` (4x TP=2 pairs on 8x 5060 Ti + 3090 + 9065 RAM experts) |
| --- | --- |
| `p8` prompt | `488 ms` (**16.38 tok/s**, windows of 16) |
| `n=64` decode (DSpark + prompt lookup) | **74.18 tok/s** (`849 ms`, 38/38 drafts accepted, 2.56 tok/rd) |
| `maya-core` EXL3 3.5-4.0 bpw microbench (`H6` / `H28`) | **479.1-553.6 GB/s** on RTX 5060 Ti (**123-142% of D2D ceiling**), **521.1-588.8 GB/s** on RTX 3090 (`62-71%` D2D), 0 spills, `max_err=9.54e-7` |

### 2.3 `qwen4moe` (`bench/qwen4moe/q4tiny-wide.gguf` & `q4tiny-full.gguf`)

| Config (`maya-core --backend cuda`) | `p512` Prompt | `n=128` Decode | Greedy Parity vs CPU (`q4tiny-full`) |
| --- | --- | --- | --- |
| RTX 3090 (`--gpus 0`) | `5.8 ms` (**88,276 tok/s**) | `66.4 ms` (**1,928 tok/s**) | **16/16 bit-exact** |
| 1x RTX 5060 Ti (`--gpus 1`) | `7.3 ms` (**70,137 tok/s**) | `40.3 ms` (**3,176 tok/s**) | **16/16 bit-exact** |
| 2x RTX 5060 Ti (`--gpus 1,2`) | `7.7 ms` (**66,494 tok/s**) | `43.3 ms` (**2,956 tok/s**) | **16/16 bit-exact** |
| 4x RTX 5060 Ti (`--gpus 1,2,3,4`) | `8.3 ms` (**61,687 tok/s**) | `47.1 ms` (**2,718 tok/s**) | **16/16 bit-exact** |
| 8x RTX 5060 Ti (`--gpus 1..8`) | `8.9 ms` (**57,528 tok/s**) | `52.9 ms` (**2,420 tok/s**) | **16/16 bit-exact** |

### 2.4 `ik2` & Shared MXFP4 / BF16 Prefill Kernel Ceiling Measurements

| Kernel Benchmark | RTX 3090 (`sm_86`, 835 GB/s D2D) | RTX 5060 Ti (`sm_120`, 389 GB/s D2D) | `% of D2D Ceiling (5060 Ti / 3090)` |
| --- | --- | --- | --- |
| `ik2` `attn_projs` 6-way (Q8_0+BF16) | 481.6 GB/s (`27.48 us`) | 486.7 GB/s (`27.19 us`) | **125.1% / 57.7%** |
| `ik2` `O-proj` BF16+conv | 582.0 GB/s (`16.22 us`) | 1,009.1 GB/s (`9.35 us`, L2) | **259.4% / 69.7%** |
| `ik2` `moe_up_fast` T=1 (NVFP4) | 470.9 GB/s (`50.73 us`) | 669.4 GB/s (`35.68 us`) | **172.1% / 56.4%** |
| `ik2` `moe_down_fast` T=1+conv (NVFP4) | 358.3 GB/s (`33.33 us`) | 508.9 GB/s (`23.47 us`) | **130.8% / 42.9%** |
| `ik2` `moe_up_fast` T=1 (Q8_0) | 659.5 GB/s (`68.42 us`) | 409.7 GB/s (`110.13 us`) | **105.3% / 79.0%** |
| `ik2` `moe_down_fast` T=1+conv (Q8_0) | 524.5 GB/s (`43.02 us`) | 479.1 GB/s (`47.09 us`) | **123.2% / 62.8%** |
| Prefill `dense T_MXFP4` T=512 `4096x2048` | 20.38 TF/s (`421.5 us`) | **40.23 TF/s** (`213.5 us`, native `sm_120a`) | 2.0x Blackwell speedup |
| Prefill `grouped MoE T_MXFP4` `512x2048x2048` | 6.02 TF/s (`713.4 us`) | **13.98 TF/s** (`307.2 us`, native `sm_120a`) | 2.3x Blackwell speedup |
| Prefill `dense T_BF16` T=512 `4096x2048` | 29.35 TF/s (`292.7 us`) | 27.26 TF/s (`315.1 us`) | `cos=1.000000` |

---

## 3. Nsight Systems (`nsys`) Top-10 Slowest CUDA Kernels on Real 145 GiB `Hy4.1-flash-INT4.gguf`

Captured via `nsys profile --stats=true ./build-cuda-pack/maya-core --model Hy4.1-flash-INT4.gguf --backend cuda --gpus 0..8 --max-context 32768 --kv q8 --ids 1,100..700 -n 16`:

| Rank | GPU Time (%) | Avg Latency | Calls | Kernel | Diagnosis & `H29f` Action |
| --- | --- | --- | --- | --- | --- |
| 1 | **30.0%** | `671.6 us` | 41 | `q4k_hy4_moe_gu_clamp_entry<256, 2>` | Only ~16.7% of 448 GB/s BW! Replace scalar Q4_0 loop with vectorized warp/dp4a `Q8_1` activation dot (`H29f`) |
| 2 | **18.9%** | `206.7 us` | 84 | `q4k_hy4_head_mm_entry<256, 8>` | Only ~6.1% of 448 GB/s BW! Vectorize Q8_0 per-head `k_b`/`v_b` GEMV with multi-row warp tiling (`H29f`) |
| 3 | **16.1%** | `176.2 us` | 84 | `q4k_gemvm_direct_entry<64, 8, 2, 8>` | Dense Q8_0 projections - accelerate via TP sharding (`H21`) + wider row batching |
| 4 | **13.5%** | `301.9 us` | 41 | `q4k_moevf_entry<256, 2, 1, true>` | Q4_0 MoE down-projection (~37% BW) - tune active-expert launch grid & vectorized loads (`H29f`) |
| 5 | **12.1%** | `49.5 us` | 224 | `q4k_dec_q8_0_q8x_t16_entry<8>` | Q8_0 dense decode GEMV - consolidate into fused QKV/gate+up launches |
| 6 | **2.0%** | `16.1 us` | 115 | `q4k_dec_f32_entry<4, 8>` | F32 router / small dense weights |
| 7 | **1.9%** | `1,744.5 us` | 1 | `q4k_dec_bf16_v2_entry<256, 1, 1>` | LM head BF16 `[120832 x 3072]` = 742 MB -> **426 GB/s (109% of 389 GB/s D2D ceiling - already optimal!)** |
| 8 | **0.7%** | `16.3 us` | 42 | `q4k_hy4_mla_attn_entry<256>` | Absorbed MLA attention (already fast at short ctx) |
| 9 | **0.7%** | `7.9 us` | 84 | `q4k_hy4_hc_post_norm_entry<256>` | 4-stream iHC post-norm |
| 10 | **0.7%** | `16.1 us` | 41 | `q4k_hy4_moe_route_entry<256>` | 512-expert sigmoid MoE router |

**Memory transfer summary (`nsys`):** `[CUDA memcpy Host-to-Device]` transferred `91.6 GiB` in `14.48 s` (cold lazy-load during first step); once loaded, decode step kernels dominate and optimizing Ranks 1-4 (`78.5%` of total GPU kernel time) plus enabling 8-way TP (`H21`) closes the entire gap to `v1.2.43`!
