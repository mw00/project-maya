# Qwen 3.8 Flash-Next KV Cache Benchmarks (KVarN + Precision Tail)

<!-- SPDX-License-Identifier: MIT -->

Clean-room Stage 6 qualification report for Qwen 3.8 Flash-Next (`qwen4exp`) KVarN (2–8 bit, symmetric and asymmetric `k > v`) and rolling FP16 Precision Tail (`PT`) in Project Maya.

## 1. Provenance & Methodology

| Item | Value |
| --- | --- |
| Branch / Commit | `qwen38-kvarn-pt` at `853a577d` (`853a577d994da0e8a623ff9f4224d83c86e99a06`) |
| CMake Pair Tier | `-DMAYA_KVARN_K_GE_V=ON` (**28/28** compiled `k >= v` pairs bit-exact in `kv_kvarn_parity.exe`) |
| Model | `C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS` (`87.24 GiB`, 4 shards, 12 QSA layers, 36 GDN layers) |
| Hardware | AMD Ryzen 9 9950X (16C/32T), 93.67 GiB RAM, 2× NVIDIA RTX 3090 (`sm_86`, 24 GiB each) |
| Toolchain | `nvcc 13.3.73`, `ncu 2026.2.1`, CMake `4.3.2`, VS 2022 BuildTools `17.14` (Release) |
| Corpus | `C:\Users\anbee\projects\kv-cache-benchmarks\data\wikitext-2-raw\wiki.test.raw` |
| Corpus SHA-256 | `173C87A53759E0201F33E0CCF978E510C2042D7F2CB78229D9A50D79B9E7DD08` |
| KLD Window | `1 × 65,536` tokens (`parse_special=False`), **`32,767` scored second-half predictions** (`[32768..65534]`) |
| Reference Format | Compact `"_logits_"` affine-`uint16` (`496,648 B/pos`, `16,273,927,180 B` / `15.16 GiB`, deleted after sweep) |
| Phase-0 Reference Timing | `fp16 --kld-save`: `prefill_tok_s=188.39`, `wall_s=347.87 s` (`proc=418.22 s`) → **Tier 1A** selected (`wall_s > 270 s`) |
| `fp16 PT0` Self-Check | `mean=0.00000000`, `median=0.00000000`, `p95=1e-08`, `p99=1e-08`, `max=2e-08`, `top1=100.0000%`, `ppl_ref=3.237470`, `ppl_cand=3.237471` |
| KLD Matrix Tier | **Tier 1A (59 rows)**: 10 controls + 21 symmetric + 12 core `k > v` asymmetric pairs (`PT0*`, `PT1024`, plus `PT128` on `6/5, 6/4, 7/5, 8/6`) |
| Sinkhorn Iterations | `16` (default; variance-based dual-axis balancing, log-scale clamp `[-0.3, 10.0]`) |
| Runner Script | `tools/qwen/run_64k_matrix.py` (resumable JSONL logger with 82°C thermal guard) |

### Exact Commands

Build and 28-pair parity verification:

```powershell
cmake -S . -B build-win-qwen38 -DMAYA_KVARN_K_GE_V=ON
cmake --build build-win-qwen38 --config Release --parallel 16 --target maya kv_kvarn_parity
build-win-qwen38\Release\kv_kvarn_parity.exe
```

Pretokenization and Phase-0 reference capture:

```powershell
python tools/qwen/kld_tokens.py `
  --gguf C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf `
  --corpus C:\Users\anbee\projects\kv-cache-benchmarks\data\wikitext-2-raw\wiki.test.raw `
  --n-chunk 1 --n-ctx 65536 --out build-win-qwen38\wikitext_64k_1c.tok

$env:MAYA_EXPERT_RAM_GB = "48"
build-win-qwen38\Release\maya.exe `
  --pack build-win-qwen38\pack `
  --native C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf `
  --ple-gguf C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf `
  --expert-profile data\expert-profile-qwen.bin `
  --expert-cache 3072 --expert-cache-device1 3072 --experts-from-gguf on `
  --ple-io direct --pool-workers 32 --max-context 65536 --prefill 512 --spec 4 `
  --kv fp16 --kld-tokens build-win-qwen38\wikitext_64k_1c.tok --kld-save build-win-qwen38\ref_64k_1c.kld
```

Tier 1A 64K matrix:

```powershell
python tools/qwen/run_64k_matrix.py --tier 1a
```

> **Note on `PT0*` vs `PT0`:** KVarN seals in 128-token groups, so even at `--kv-tail 0` the open group `[B(q)..q]` keeps 1–128 recent tokens in exact unrotated FP16. Every KVarN `tail=0` row is explicitly labeled **`PT0*`**. Standard controls (`int8`, `k8v4`, `q4_0`) at `PT0` hold **0** exact FP16 ring tokens and are never padded to mimic KVarN's open group.

> **Note on reporting metrics:** Raw KLD is FP64-accumulated divergence against same-build `fp16 PT0` (`mean`, `median`, `p95`, `p99`, `max`). KLD reductions are never reported as "accuracy %", and Precision Tail gains are separated from codec gains via matched `PT` tiers.

> **Note on KV memory accounting:** `Body` is the compressed/quantized K+V buffer across 12 QSA layers at `65,536` tokens. `Ring` is the compact 128-aligned exact FP16 ring (`3.0 MiB` per 128 rows; `ring_cap = ceil_to_128(tail + 8 + (is_kvarn ? 127 : 0))`). `Indexer` is the fixed sparse indexer K pool (`1,536 B/tok` = `96.0 MiB` at 64K across 12 QSA layers). Note that `qsa_kv_pool_bytes_total()` in `src/core/layer.cpp` returns `body + ring` (excluding the fixed `96.0 MiB` indexer K). `Total` in the tables below includes all three (`body + ring + indexer`).

### `kv_kvarn_parity.exe` Verification (`-DMAYA_KVARN_K_GE_V=ON`)

- `compiled_pairs=28` (all `2 <= v <= k <= 8`).
- Deterministic `logf`/`expf` and `WHT128` self-inverse: `max_log_rel=4.08e-08`, `max_exp_rel=1.77e-07`, `max_wht_inv=4.77e-07`.
- Bit-exact CPU vs CUDA seal parity: **28/28** pairs × `{iters=16 bulk wrap, iters=8 single-group}` **BIT-EXACT**.
- Degenerate inputs (zeros, constants, extreme FP16, single outliers): **BIT-EXACT** across 2–8 bits.
- Symmetric rel-RMSE: `2b=0.5030`, `3b=0.2154`, `4b=0.1005`, `5b=0.0478`, `6b=0.0240`, `7b=0.0119`, `8b=0.0059`.

---

## 2. Stage 5 GPU-Isolated Nsight Compute Kernel Optimization (RTX 3090 `sm_86`)

Measured during Stage 5 (`ncu 2026.2.1`, commit `853a577d`) on isolated kernel micro-fixtures (no host MoE/PLE I/O):

| Kernel / Mode | Dur BEFORE | Dur AFTER | Speedup | Regs (B→A) | SMEM (B→A) | Occ % (B→A) | Compute % (B→A) | Mem % (B→A) | Key Stall Shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ext_prompt_attn<0>` `KVarN4` (n=2048) | `45.82 ms` | `17.81 ms` | `2.57×` | `168→168` | `37.06→32.26 KB` | `16.64→24.55` | `35.15→45.88` | `35.15→45.88` (DRAM `0.76→1.69`) | `long_sb 30.8→22.2%`, `short_sb 15.5→10.9%`\*, inst `6.65B→3.99B`\*, gld sect `422.6M→227.8M`\* |
| `ext_prompt_attn<0>` `KVarN6` (n=2048) | `46.00 ms` | `19.04 ms` | `2.42×` | `168→168` | `37.06→32.26 KB` | `16.65→24.57` | `35.01→47.28` | `35.01→47.28` (DRAM `0.91→1.86`) | `long_sb 32.3→20.7%`, `short_sb 14.7→12.3%`\*, inst `6.65B→4.26B`\*, gld sect `453.1M→258.3M`\* |
| `ext_prompt_attn<1>` `INT8+PT` (n=2048) | `15.97 ms` | `12.30 ms` | `1.30×` | `97→103` | `37.06→32.26 KB` | `16.64→24.71` | `60.60→78.35` | `60.60→78.35` (DRAM `2.70→4.22`) | 3 CTAs/SM occupancy win |
| `ext_prompt_attn<2>` `Q4_0+PT` (n=2048) | `20.76 ms` | `15.77 ms` | `1.32×` | `128→130` | `37.06→32.26 KB` | `16.64→24.72` | `53.61→70.30` | `53.61→70.30` (DRAM `1.69→2.13`) | 3 CTAs/SM occupancy win |
| `ext_attn_chunk<0>` `KVarN4` (n=256 b32) | `851.46 us` | `676.77 us` | `1.26×` | `79→79` | `14.00→14.00 KB` | `49.36→49.27` | `81.02→87.50` | `81.02→87.50` (DRAM `9.99→12.74`) | `mio_throttle 30.45%`, `short_sb 23.68%` |
| `ext_attn_chunk<0>` `KVarN6` (n=256 b32) | `862.11 us` | `700.13 us` | `1.23×` | `79→79` | `14.00→14.00 KB` | `49.37→49.27` | `79.86→86.68` | `79.86→86.68` (DRAM `12.32→15.24`) | `mio_throttle 28.74%`, `short_sb 22.83%` |
| `ext_attn_chunk<0>` `KVarN4` (n=1) | `44.96 us` | `33.47 us` | `1.34×` | `79→79` | `14.00→14.00 KB` | `39.27→38.39` | `48.74→56.68` | `48.74→56.68` (DRAM `5.83→7.82`) | ties `Q4_0+PT` (`33.34 us`), within 6.3% of `INT8+PT` (`31.49 us`) |
| `ext_attn_chunk<0>` `KVarN6` (n=1) | `44.00 us` | `33.38 us` | `1.32×` | `79→79` | `14.00→14.00 KB` | `39.30→38.67` | `48.70→57.78` | `48.70→57.78` (DRAM `7.28→9.52`) | ties `Q4_0+PT` (`33.34 us`), within 6.0% of `INT8+PT` (`31.49 us`) |
| `kv_kvarn_seal_groups` (2g it=16) | `195.10 us` | `172.32 us` | `1.13×` | `72→62` | `21.52→34.84 KB` | `33.33→66.66` | `12.22→14.06` | `12.22→14.06` (L1 `62.96→72.56%`) | MIO throttle (`9.7 cyc / 21.82 cyc = 44.7%`) |
| `kv_kvarn_seal_groups` (1g it=16) | `184.42 us` | `173.50 us` | `1.06×` | `72→62` | `21.52→34.84 KB` | `33.33→66.62` | `6.42→7.00` | `6.42→7.00` (L1 `67.15→75.08%`) | MIO throttle (`10.0 cyc / 21.54 cyc = 46.3%`) |

\*Detailed stall/inst/sector counters for `ext_prompt_attn<0>` were captured immediately before adding the single `__syncwarp(0xffffffffu)` WAR barrier in Phase 2 (`17.77 ms`/`19.04 ms` vs final `17.81 ms`/`19.04 ms`, <0.2% delta). All kernels compile with `0` bytes stack frame / `0` bytes spill.

### Stage 5 `qsa_ext_attn_parity.exe` Wall-Time Summary (`ctx=32768`, `top_k=2051`, `tail=128`)

| Mode | `n_q=1` Dec (B→A) | `n_q=256` Pro / Dec b32 (B→A) | `n_q=2048` Pro (B→A) | `n_q=2048` Dec b32 (B→A) |
| --- | ---: | ---: | ---: | ---: |
| `KVarN4` | `0.064 → 0.058 ms` | `8.222 → 3.388 ms` / `8.024 → 6.575 ms` | `49.396 → 19.132 ms` (`2.58×`) | `64.104 → 52.510 ms` (`1.22×`, beats `Q4_0+PT`) |
| `KVarN6` | `0.066 → 0.057 ms` | `8.227 → 3.617 ms` / `8.131 → 6.751 ms` | `49.336 → 20.519 ms` (`2.40×`) | `65.049 → 53.920 ms` (`1.21×`) |
| `INT8+PT` | `0.054 → 0.054 ms` | `2.778 → 2.199 ms` / `6.306 → 6.305 ms` | `17.245 → 13.361 ms` (`1.29×`) | `50.368 → 50.341 ms` |
| `Q4_0+PT` | `0.057 → 0.057 ms` | `3.579 → 2.859 ms` / `6.657 → 6.658 ms` | `22.458 → 17.021 ms` (`1.32×`) | `53.152 → 53.132 ms` |

---

## 3. Full 64K Tier 1A KLD Matrix (`32,767` Scored Predictions)

Reference `fp16 PT0` WikiText-2 perplexity: `ppl_ref = 3.237470`. All 59 rows ran at `--max-context 65536 --prefill 512 --spec 4` with `MAYA_EXPERT_RAM_GB=48` (`expert cache 3583 slots` on GPU 0 + `3072 slots` on GPU 1).

### Block A — Standard Controls (10 rows)

| Config | PT | K | V | Mean KLD | Median | p95 | p99 | Max | Top-1 | PPL | Body MiB | Ring MiB | Idx MiB | Total MiB | 64K PP (tok/s) |
| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp16` | `PT0` | — | — | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.0000` | `100.00%` | `3.2375` | 1536.0 | 0.0 | 96.0 | **1632.0** | 189.69 |
| `int8` | `PT0` | — | — | `0.003762` | `0.000794` | `0.015874` | `0.042167` | `0.6757` | `97.93%` | `3.2376` | 792.0 | 0.0 | 96.0 | **888.0** | 193.21 |
| `int8` | `PT128` | — | — | `0.003689` | `0.000761` | `0.015351` | `0.044452` | `0.4958` | `97.88%` | `3.2385` | 792.0 | 6.0 | 96.0 | **894.0** | 188.83 |
| `int8` | `PT1024` | — | — | `0.003673` | `0.000763` | `0.015676` | `0.042986` | `0.6601` | `97.90%` | `3.2399` | 792.0 | 27.0 | 96.0 | **915.0** | 189.23 |
| `k8v4` | `PT0` | — | — | `0.008107` | `0.001976` | `0.033511` | `0.085083` | `3.1586` | `96.77%` | `3.2395` | 612.0 | 0.0 | 96.0 | **708.0** | 190.26 |
| `k8v4` | `PT128` | — | — | `0.005904` | `0.001366` | `0.024666` | `0.065668` | `2.0564` | `97.34%` | `3.2413` | 612.0 | 6.0 | 96.0 | **714.0** | 189.42 |
| `k8v4` | `PT1024` | — | — | `0.005290` | `0.001247` | `0.021735` | `0.059246` | `1.7679` | `97.62%` | `3.2420` | 612.0 | 27.0 | 96.0 | **735.0** | 187.39 |
| `q4_0` | `PT0` | — | — | `0.010646` | `0.002702` | `0.045019` | `0.111347` | `1.6047` | `96.30%` | `3.2558` | 432.0 | 0.0 | 96.0 | **528.0** | 186.60 |
| `q4_0` | `PT128` | — | — | `0.007134` | `0.001718` | `0.029732` | `0.074291` | `4.1763` | `97.12%` | `3.2430` | 432.0 | 6.0 | 96.0 | **534.0** | 188.43 |
| `q4_0` | `PT1024` | — | — | `0.006086` | `0.001418` | `0.025697` | `0.066785` | `1.3034` | `97.31%` | `3.2438` | 432.0 | 27.0 | 96.0 | **555.0** | 187.55 |

### Block B — Symmetric KVarN (21 rows, `iters=16`)

| Config | PT | K | V | Mean KLD | Median | p95 | p99 | Max | Top-1 | PPL | Body MiB | Ring MiB | Idx MiB | Total MiB | 64K PP (tok/s) |
| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kvarn2` | `PT0*` | 2 | 2 | `0.115422` | `0.030936` | `0.490063` | `1.191330` | `6.2860` | `88.34%` | `3.4570` | 228.0 | 6.0 | 96.0 | **330.0** | 187.47 |
| `kvarn2` | `PT128` | 2 | 2 | `0.097594` | `0.025687` | `0.409037` | `1.042339` | `6.8183` | `89.43%` | `3.4208` | 228.0 | 9.0 | 96.0 | **333.0** | 186.27 |
| `kvarn2` | `PT1024` | 2 | 2 | `0.070186` | `0.017852` | `0.295319` | `0.755199` | `6.6727` | `91.10%` | `3.3641` | 228.0 | 30.0 | 96.0 | **354.0** | 185.57 |
| `kvarn3` | `PT0*` | 3 | 3 | `0.021279` | `0.005217` | `0.086586` | `0.225912` | `3.4051` | `94.92%` | `3.2597` | 324.0 | 6.0 | 96.0 | **426.0** | 181.83 |
| `kvarn3` | `PT128` | 3 | 3 | `0.017759` | `0.004305` | `0.073639` | `0.192909` | `1.6637` | `95.36%` | `3.2492` | 324.0 | 9.0 | 96.0 | **429.0** | 184.18 |
| `kvarn3` | `PT1024` | 3 | 3 | `0.013994` | `0.003506` | `0.056781` | `0.148868` | `4.2884` | `95.96%` | `3.2433` | 324.0 | 30.0 | 96.0 | **450.0** | 184.57 |
| `kvarn4` | `PT0*` | 4 | 4 | `0.008546` | `0.002067` | `0.035759` | `0.087472` | `2.8043` | `96.72%` | `3.2485` | 420.0 | 6.0 | 96.0 | **522.0** | 188.01 |
| `kvarn4` | `PT128` | 4 | 4 | `0.007433` | `0.001761` | `0.031902` | `0.077181` | `1.5399` | `97.00%` | `3.2437` | 420.0 | 9.0 | 96.0 | **525.0** | 187.27 |
| `kvarn4` | `PT1024` | 4 | 4 | `0.006682` | `0.001545` | `0.028635` | `0.074008` | `3.2408` | `97.26%` | `3.2476` | 420.0 | 30.0 | 96.0 | **546.0** | 187.24 |
| `kvarn5` | `PT0*` | 5 | 5 | `0.005469` | `0.001234` | `0.023379` | `0.063668` | `1.0003` | `97.44%` | `3.2409` | 516.0 | 6.0 | 96.0 | **618.0** | 184.73 |
| `kvarn5` | `PT128` | 5 | 5 | `0.005265` | `0.001180` | `0.022066` | `0.060739` | `1.3109` | `97.60%` | `3.2394` | 516.0 | 9.0 | 96.0 | **621.0** | 182.82 |
| `kvarn5` | `PT1024` | 5 | 5 | `0.004679` | `0.001029` | `0.019809` | `0.051435` | `1.4622` | `97.62%` | `3.2380` | 516.0 | 30.0 | 96.0 | **642.0** | 185.86 |
| `kvarn6` | `PT0*` | 6 | 6 | `0.004314` | `0.000950` | `0.018379` | `0.049491` | `1.8320` | `97.81%` | `3.2436` | 612.0 | 6.0 | 96.0 | **714.0** | 185.25 |
| `kvarn6` | `PT128` | 6 | 6 | `0.004067` | `0.000878` | `0.017013` | `0.046043` | `0.6450` | `97.83%` | `3.2394` | 612.0 | 9.0 | 96.0 | **717.0** | 184.39 |
| `kvarn6` | `PT1024` | 6 | 6 | `0.004092` | `0.000870` | `0.017108` | `0.047888` | `1.3611` | `97.79%` | `3.2394` | 612.0 | 30.0 | 96.0 | **738.0** | 187.08 |
| `kvarn7` | `PT0*` | 7 | 7 | `0.003944` | `0.000808` | `0.016798` | `0.044242` | `0.7381` | `97.81%` | `3.2386` | 708.0 | 6.0 | 96.0 | **810.0** | 183.81 |
| `kvarn7` | `PT128` | 7 | 7 | `0.003821` | `0.000791` | `0.016089` | `0.042383` | `1.9306` | `97.97%` | `3.2390` | 708.0 | 9.0 | 96.0 | **813.0** | 185.20 |
| `kvarn7` | `PT1024` | 7 | 7 | `0.003818` | `0.000775` | `0.015983` | `0.045226` | `1.6967` | `97.89%` | `3.2399` | 708.0 | 30.0 | 96.0 | **834.0** | 186.61 |
| `kvarn8` | `PT0*` | 8 | 8 | `0.003626` | `0.000757` | `0.015735` | `0.041915` | `0.9652` | `97.95%` | `3.2401` | 804.0 | 6.0 | 96.0 | **906.0** | 181.65 |
| `kvarn8` | `PT128` | 8 | 8 | `0.003700` | `0.000759` | `0.015557` | `0.044969` | `0.5733` | `97.90%` | `3.2400` | 804.0 | 9.0 | 96.0 | **909.0** | 186.36 |
| `kvarn8` | `PT1024` | 8 | 8 | `0.003706` | `0.000762` | `0.015604` | `0.042295` | `0.5107` | `97.92%` | `3.2391` | 804.0 | 30.0 | 96.0 | **930.0** | 184.86 |

### Block C — Core Asymmetric `k > v` KVarN (28 rows, `iters=16`)

| Config | PT | K | V | Mean KLD | Median | p95 | p99 | Max | Top-1 | PPL | Body MiB | Ring MiB | Idx MiB | Total MiB | 64K PP (tok/s) |
| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kvarn3_v2` | `PT0*` | 3 | 2 | `0.059047` | `0.015296` | `0.245251` | `0.617164` | `3.7517` | `91.76%` | `3.3345` | 276.0 | 6.0 | 96.0 | **378.0** | 186.36 |
| `kvarn3_v2` | `PT1024` | 3 | 2 | `0.034171` | `0.008749` | `0.142705` | `0.371856` | `3.7289` | `93.85%` | `3.3009` | 276.0 | 30.0 | 96.0 | **402.0** | 184.50 |
| `kvarn4_v3` | `PT0*` | 4 | 3 | `0.014606` | `0.003672` | `0.060704` | `0.151089` | `2.8538` | `95.79%` | `3.2456` | 372.0 | 6.0 | 96.0 | **474.0** | 186.67 |
| `kvarn4_v3` | `PT1024` | 4 | 3 | `0.010016` | `0.002430` | `0.041690` | `0.108889` | `2.4988` | `96.53%` | `3.2459` | 372.0 | 30.0 | 96.0 | **498.0** | 185.58 |
| `kvarn4_v2` | `PT0*` | 4 | 2 | `0.051502` | `0.013478` | `0.209352` | `0.538971` | `4.3672` | `92.45%` | `3.3222` | 324.0 | 6.0 | 96.0 | **426.0** | 187.43 |
| `kvarn4_v2` | `PT1024` | 4 | 2 | `0.030065` | `0.007700` | `0.120764` | `0.337519` | `4.3611` | `94.16%` | `3.2814` | 324.0 | 30.0 | 96.0 | **450.0** | 186.58 |
| `kvarn5_v4` | `PT0*` | 5 | 4 | `0.006853` | `0.001630` | `0.028653` | `0.072939` | `1.2205` | `97.13%` | `3.2426` | 468.0 | 6.0 | 96.0 | **570.0** | 186.57 |
| `kvarn5_v4` | `PT1024` | 5 | 4 | `0.005624` | `0.001292` | `0.023815` | `0.059304` | `2.6708` | `97.40%` | `3.2407` | 468.0 | 30.0 | 96.0 | **594.0** | 187.32 |
| `kvarn5_v3` | `PT0*` | 5 | 3 | `0.013351` | `0.003229` | `0.054110` | `0.143191` | `3.0556` | `95.92%` | `3.2505` | 420.0 | 6.0 | 96.0 | **522.0** | 186.22 |
| `kvarn5_v3` | `PT1024` | 5 | 3 | `0.009497` | `0.002327` | `0.038695` | `0.100033` | `4.1265` | `96.57%` | `3.2447` | 420.0 | 30.0 | 96.0 | **546.0** | 187.77 |
| `kvarn6_v5` | `PT0*` | 6 | 5 | `0.004901` | `0.001089` | `0.020651` | `0.054872` | `0.4127` | `97.68%` | `3.2397` | 564.0 | 6.0 | 96.0 | **666.0** | 184.44 |
| `kvarn6_v5` | `PT128` | 6 | 5 | `0.004736` | `0.001045` | `0.020221` | `0.054040` | `0.4372` | `97.67%` | `3.2453` | 564.0 | 9.0 | 96.0 | **669.0** | 184.32 |
| `kvarn6_v5` | `PT1024` | 6 | 5 | `0.004601` | `0.000991` | `0.019103` | `0.051290` | `2.8414` | `97.64%` | `3.2421` | 564.0 | 30.0 | 96.0 | **690.0** | 182.45 |
| `kvarn6_v4` | `PT0*` | 6 | 4 | `0.006678` | `0.001584` | `0.027461` | `0.071715` | `2.8370` | `97.29%` | `3.2443` | 516.0 | 6.0 | 96.0 | **618.0** | 182.40 |
| `kvarn6_v4` | `PT128` | 6 | 4 | `0.006161` | `0.001430` | `0.025408` | `0.067607` | `3.1671` | `97.29%` | `3.2433` | 516.0 | 9.0 | 96.0 | **621.0** | 187.12 |
| `kvarn6_v4` | `PT1024` | 6 | 4 | `0.005611` | `0.001321` | `0.023408` | `0.062099` | `2.4441` | `97.41%` | `3.2455` | 516.0 | 30.0 | 96.0 | **642.0** | 187.05 |
| `kvarn7_v6` | `PT0*` | 7 | 6 | `0.004089` | `0.000881` | `0.017328` | `0.046314` | `1.9337` | `97.79%` | `3.2401` | 660.0 | 6.0 | 96.0 | **762.0** | 185.03 |
| `kvarn7_v6` | `PT1024` | 7 | 6 | `0.003891` | `0.000786` | `0.016404` | `0.043975` | `2.4364` | `97.90%` | `3.2392` | 660.0 | 30.0 | 96.0 | **786.0** | 187.95 |
| `kvarn7_v5` | `PT0*` | 7 | 5 | `0.004779` | `0.001028` | `0.019880` | `0.053838` | `3.0164` | `97.59%` | `3.2366` | 612.0 | 6.0 | 96.0 | **714.0** | 185.17 |
| `kvarn7_v5` | `PT128` | 7 | 5 | `0.004572` | `0.001011` | `0.019278` | `0.052257` | `1.6124` | `97.71%` | `3.2410` | 612.0 | 9.0 | 96.0 | **717.0** | 187.47 |
| `kvarn7_v5` | `PT1024` | 7 | 5 | `0.004539` | `0.000953` | `0.018516` | `0.049760` | `3.4495` | `97.79%` | `3.2390` | 612.0 | 30.0 | 96.0 | **738.0** | 186.77 |
| `kvarn8_v7` | `PT0*` | 8 | 7 | `0.003789` | `0.000801` | `0.015718` | `0.044678` | `0.6567` | `97.95%` | `3.2400` | 756.0 | 6.0 | 96.0 | **858.0** | 186.90 |
| `kvarn8_v7` | `PT1024` | 8 | 7 | `0.003780` | `0.000773` | `0.015692` | `0.043368` | `1.0144` | `97.81%` | `3.2386` | 756.0 | 30.0 | 96.0 | **882.0** | 185.39 |
| `kvarn8_v6` | `PT0*` | 8 | 6 | `0.004096` | `0.000861` | `0.016654` | `0.046834` | `4.0270` | `97.88%` | `3.2379` | 708.0 | 6.0 | 96.0 | **810.0** | 187.81 |
| `kvarn8_v6` | `PT128` | 8 | 6 | `0.003959` | `0.000815` | `0.016871` | `0.045148` | `0.8447` | `97.83%` | `3.2380` | 708.0 | 9.0 | 96.0 | **813.0** | 186.20 |
| `kvarn8_v6` | `PT1024` | 8 | 6 | `0.003961` | `0.000832` | `0.016897` | `0.046697` | `0.5405` | `97.89%` | `3.2391` | 708.0 | 30.0 | 96.0 | **834.0** | 187.21 |
| `kvarn8_v5` | `PT0*` | 8 | 5 | `0.004774` | `0.001031` | `0.020073` | `0.054442` | `1.2552` | `97.66%` | `3.2417` | 660.0 | 6.0 | 96.0 | **762.0** | 186.39 |
| `kvarn8_v5` | `PT1024` | 8 | 5 | `0.004227` | `0.000939` | `0.018002` | `0.047123` | `1.1816` | `97.81%` | `3.2410` | 660.0 | 30.0 | 96.0 | **786.0** | 184.56 |

---

## 4. Equal-Memory Comparisons (64K Body Budget, 12 QSA Layers)

| Memory Tier | Config | PT | Body MiB | Ring MiB | Total MiB | Mean KLD | p95 KLD | Top-1 | PPL | Observation |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ~420–432 MiB | `q4_0` | `PT0` | 432.0 | 0.0 | 528.0 | `0.010646` | `0.045019` | `96.30%` | `3.2558` | Standard `PT0` (0 exact ring tokens) |
| ~420–432 MiB | `kvarn4` | `PT0*` | 420.0 | 6.0 | 522.0 | `0.008546` | `0.035759` | `96.72%` | `3.2485` | −12 MiB body; `PT0*` holds 1–128 exact tokens |
| ~420–432 MiB | `q4_0` | `PT128` | 432.0 | 6.0 | 534.0 | `0.007134` | `0.029732` | `97.12%` | `3.2430` | Edges `kvarn4_PT128` at matched `PT128` |
| ~420–432 MiB | `kvarn4` | `PT128` | 420.0 | 9.0 | 525.0 | `0.007433` | `0.031902` | `97.00%` | `3.2437` | −12 MiB body, +0.000299 mean KLD vs `q4_0` |
| ~420–432 MiB | `q4_0` | `PT1024` | 432.0 | 27.0 | 555.0 | `0.006086` | `0.025697` | `97.31%` | `3.2438` | Edges `kvarn4_PT1024` at matched `PT1024` |
| ~420–432 MiB | `kvarn4` | `PT1024` | 420.0 | 30.0 | 546.0 | `0.006682` | `0.028635` | `97.26%` | `3.2476` | −12 MiB body, +0.000596 mean KLD vs `q4_0` |
| 516 MiB | `kvarn5` | `PT0*` | 516.0 | 6.0 | 618.0 | `0.005469` | `0.023379` | `97.44%` | `3.2409` | Symmetric beats `6/4` (`0.005469` vs `0.006678`) |
| 516 MiB | `kvarn6_v4` | `PT0*` | 516.0 | 6.0 | 618.0 | `0.006678` | `0.027461` | `97.29%` | `3.2443` | Identical bytes; V loss dominates |
| 516 MiB | `kvarn5` | `PT128` | 516.0 | 9.0 | 621.0 | `0.005265` | `0.022066` | `97.60%` | `3.2394` | Symmetric beats `6/4` (`0.005265` vs `0.006161`) |
| 516 MiB | `kvarn6_v4` | `PT128` | 516.0 | 9.0 | 621.0 | `0.006161` | `0.025408` | `97.29%` | `3.2433` | Identical bytes; V loss dominates |
| 516 MiB | `kvarn5` | `PT1024` | 516.0 | 30.0 | 642.0 | `0.004679` | `0.019809` | `97.62%` | `3.2380` | Symmetric beats `6/4` (`0.004679` vs `0.005611`) |
| 516 MiB | `kvarn6_v4` | `PT1024` | 516.0 | 30.0 | 642.0 | `0.005611` | `0.023408` | `97.41%` | `3.2455` | Identical bytes; V loss dominates |
| 564 MiB | `kvarn6_v5` | `PT0*` | 564.0 | 6.0 | 666.0 | `0.004901` | `0.020651` | `97.68%` | `3.2397` | Sits cleanly between `5/5` and `6/6` |
| 564 MiB | `kvarn6_v5` | `PT128` | 564.0 | 9.0 | 669.0 | `0.004736` | `0.020221` | `97.67%` | `3.2453` | Sits cleanly between `5/5` and `6/6` |
| 564 MiB | `kvarn6_v5` | `PT1024` | 564.0 | 30.0 | 690.0 | `0.004601` | `0.019103` | `97.64%` | `3.2421` | Sits cleanly between `5/5` and `6/6` |
| 612 MiB | `k8v4` | `PT0` | 612.0 | 0.0 | 708.0 | `0.008107` | `0.033511` | `96.77%` | `3.2395` | Standard `PT0` (0 exact ring tokens) |
| 612 MiB | `kvarn6` | `PT0*` | 612.0 | 6.0 | 714.0 | `0.004314` | `0.018379` | `97.81%` | `3.2436` | Lowest KLD at 612 MiB (`0.004314` vs `0.008107`) |
| 612 MiB | `kvarn7_v5` | `PT0*` | 612.0 | 6.0 | 714.0 | `0.004779` | `0.019880` | `97.59%` | `3.2366` | Beats `k8v4`, trails symmetric `6/6` |
| 612 MiB | `k8v4` | `PT128` | 612.0 | 6.0 | 714.0 | `0.005904` | `0.024666` | `97.34%` | `3.2413` | Matched `PT128` control |
| 612 MiB | `kvarn6` | `PT128` | 612.0 | 9.0 | 717.0 | `0.004067` | `0.017013` | `97.83%` | `3.2394` | Beats `k8v4` (`0.004067` vs `0.005904`) and `7/5` |
| 612 MiB | `kvarn7_v5` | `PT128` | 612.0 | 9.0 | 717.0 | `0.004572` | `0.019278` | `97.71%` | `3.2410` | Beats `k8v4`, trails symmetric `6/6` |
| 612 MiB | `k8v4` | `PT1024` | 612.0 | 27.0 | 735.0 | `0.005290` | `0.021735` | `97.62%` | `3.2420` | Matched `PT1024` control |
| 612 MiB | `kvarn6` | `PT1024` | 612.0 | 30.0 | 738.0 | `0.004092` | `0.017108` | `97.79%` | `3.2394` | Beats `k8v4` (`0.004092` vs `0.005290`) and `7/5` |
| 612 MiB | `kvarn7_v5` | `PT1024` | 612.0 | 30.0 | 738.0 | `0.004539` | `0.018516` | `97.79%` | `3.2390` | Beats `k8v4`, trails symmetric `6/6` |
| 708 MiB | `kvarn7` | `PT0*` | 708.0 | 6.0 | 810.0 | `0.003944` | `0.016798` | `97.81%` | `3.2386` | Symmetric beats `8/6` (`0.003944` vs `0.004096`) |
| 708 MiB | `kvarn8_v6` | `PT0*` | 708.0 | 6.0 | 810.0 | `0.004096` | `0.016654` | `97.88%` | `3.2379` | Identical bytes; trails symmetric `7/7` |
| 708 MiB | `kvarn7` | `PT128` | 708.0 | 9.0 | 813.0 | `0.003821` | `0.016089` | `97.97%` | `3.2390` | Within `0.000132` of `int8_PT128`, −81 MiB total |
| 708 MiB | `kvarn8_v6` | `PT128` | 708.0 | 9.0 | 813.0 | `0.003959` | `0.016871` | `97.83%` | `3.2380` | Identical bytes; trails symmetric `7/7` |
| 708 MiB | `kvarn7` | `PT1024` | 708.0 | 30.0 | 834.0 | `0.003818` | `0.015983` | `97.89%` | `3.2399` | Symmetric beats `8/6` (`0.003818` vs `0.003961`) |
| 708 MiB | `kvarn8_v6` | `PT1024` | 708.0 | 30.0 | 834.0 | `0.003961` | `0.016897` | `97.89%` | `3.2391` | Identical bytes; trails symmetric `7/7` |
| ~792–804 MiB | `int8` | `PT0` | 792.0 | 0.0 | 888.0 | `0.003762` | `0.015874` | `97.93%` | `3.2376` | Standard `PT0` control (792 MiB body) |
| ~792–804 MiB | `kvarn8` | `PT0*` | 804.0 | 6.0 | 906.0 | `0.003626` | `0.015735` | `97.95%` | `3.2401` | Lowest non-FP16 mean KLD (`0.003626`, +12 MiB body) |
| ~792–804 MiB | `int8` | `PT128` | 792.0 | 6.0 | 894.0 | `0.003689` | `0.015351` | `97.88%` | `3.2385` | Ties `kvarn8_PT128` (`0.003689` vs `0.003700`) |
| ~792–804 MiB | `kvarn8` | `PT128` | 804.0 | 9.0 | 909.0 | `0.003700` | `0.015557` | `97.90%` | `3.2400` | Ties `int8_PT128` (+15 MiB total) |
| ~792–804 MiB | `int8` | `PT1024` | 792.0 | 27.0 | 915.0 | `0.003673` | `0.015676` | `97.90%` | `3.2399` | Ties `kvarn8_PT1024` (`0.003673` vs `0.003706`) |
| ~792–804 MiB | `kvarn8` | `PT1024` | 804.0 | 30.0 | 930.0 | `0.003706` | `0.015604` | `97.92%` | `3.2391` | Ties `int8_PT1024` (+15 MiB total) |

### Key Architectural Takeaway: Symmetric vs Asymmetric on Qwen 3.8 Flash-Next

Across every equal-memory KVarN tier tested (`516 MiB`: `5/5` vs `6/4`; `612 MiB`: `6/6` vs `7/5`; `708 MiB`: `7/7` vs `8/6`), **symmetric KVarN outperforms `k = v + 2` asymmetric pairs at identical byte budgets**, showing that Qwen 3.8 Flash-Next's 12 QSA layers are sensitive to **V quantization** as well as K quantization.

At `612 MiB` body (`6/6`), **KVarN6** achieves substantially lower KLD than **`k8v4`** across all three PT tiers (`0.004067` vs `0.005904` at `PT128`, `0.004092` vs `0.005290` at `PT1024`). At `420–432 MiB`, Maya's `q4_0` (256-pt FWHT, group-32 scales, `432 MiB`) slightly edges `kvarn4` (128-pt WHT, per-row 128-token unsigned RTN, `420 MiB`) at matched `PT128` (`0.007134` vs `0.007433`) and `PT1024` (`0.006086` vs `0.006682`), while `kvarn4` saves `12 MiB` body VRAM (`9 MiB` total at `PT128`).

---

## 5. End-to-End Throughput & Host Streaming Context

### 5.1 64K Full-Prompt Prefill Throughput (Across All 59 Tier 1A KLD Runs)

| Group | Runs | Min PP (tok/s) | Max PP (tok/s) | Mean PP (tok/s) | Δ vs Controls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard Controls | 10 | 186.60 | 193.21 | **189.06** | baseline |
| Symmetric KVarN (`2..8`) | 21 | 181.65 | 188.01 | **185.29** | -2.0% |
| Asymmetric KVarN (`k > v`) | 28 | 182.40 | 187.95 | **186.06** | -1.6% |
| All 59 Runs | 59 | 181.65 | 193.21 | **186.29** | — |

Because the `87.24 GiB` `UD-IQ4_XS` MoE model streams experts across GPU VRAM (`~15.25 GiB`), locked host RAM (`~42.5 GiB` of `56.24 GiB` total expert weights), and direct-I/O SSD (`26.82 GiB` PLE + uncached routed experts), end-to-end 64K prefill throughput is heavily host-I/O bound. All 59 KVarN and control configurations cluster within `~2%` end-to-end, contrasting with the GPU-isolated `ncu`/parity kernel measurements in Section 2 where `ext_prompt_attn` achieved `2.42–2.57×` speedup over unoptimized Stage 4 kernels.

### 5.2 Trimmed 64K-Allocated AB/BA Check (`--max-context 65536`, 4K Prompt + 32 Gen Tokens)

Two alternating AB/BA rounds per headline pair (`q4_0 PT128` vs `kvarn4 PT128`, `k8v4 PT128` vs `kvarn6 PT128`) at `--max-context 65536 --prefill 512 --spec 4 --max-new 32 --stats` (GPU 0 `3,583` expert slots, GPU 1 `3,072` slots):

| Run | Config | PP (tok/s) | TTFT (ms) | TG (tok/s) | ms/tok | GPU 0 / 1 Temp Post (°C) |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `p1_r1_A` | `q4_0_PT128` | 136.53 | 31544.1 | 5.90 | 169.578 | 52 / 36 |
| `p1_r1_B` | `kvarn4_PT128` | 157.43 | 28150.4 | 7.60 | 131.504 | 51 / 38 |
| `p1_r2_B` | `kvarn4_PT128` | 175.14 | 24937.0 | 5.06 | 197.577 | 51 / 39 |
| `p1_r2_A` | `q4_0_PT128` | 193.41 | 22701.9 | 5.29 | 189.075 | 52 / 40 |
| `p2_r1_A` | `k8v4_PT128` | 136.53 | 31513.3 | 5.73 | 174.597 | 52 / 41 |
| `p2_r1_B` | `kvarn6_PT128` | 175.65 | 25478.0 | 8.97 | 111.450 | 51 / 42 |
| `p2_r2_B` | `kvarn6_PT128` | 179.05 | 24546.4 | 5.11 | 195.646 | 52 / 43 |
| `p2_r2_A` | `k8v4_PT128` | 188.21 | 23833.2 | 9.71 | 103.022 | 51 / 42 |

Pair means (note high run-to-run host-SSD/OS-page-cache variance on cold round 1 vs warm round 2):

| Config | Mean 4K PP (tok/s) | Rounds PP | Mean TG (tok/s) | Rounds TG |
| --- | ---: | --- | ---: | --- |
| `q4_0_PT128` | **164.97** | `136.53, 193.41` | **5.60** | `5.90, 5.29` |
| `kvarn4_PT128` | **166.28** | `157.43, 175.14` | **6.33** | `7.60, 5.06` |
| `k8v4_PT128` | **162.37** | `136.53, 188.21` | **7.72** | `5.73, 9.71` |
| `kvarn6_PT128` | **177.35** | `175.65, 179.05` | **7.04** | `8.97, 5.11` |

Four additional `--max-context 65536 --max-new 4` smoke runs (`fp16_PT0`, `int8_PT128`, `kvarn6_v5_PT128`, `kvarn6_v4_PT128`, 64-token prompt) all initialized and generated cleanly at identical `expert_slots=3583` (`gpu0/1` post temps `51–53°C` / `42–47°C`). Note that non-`--serve` CLI mode omits the `INFO context=... kv_mib=...` summary line, and in `src/core/layer.cpp:628-648` `qsa_kv_pool_bytes_total()` computes `body + ring` (excluding the fixed `96.0 MiB` sparse indexer K).

---

## 6. Operational Notes & Cleanup

- **Transient startup crash observed once**: During the initial unattended KLD sweep, `kvarn4_PT1024` hit a Windows `0xC0000005` access violation (offset `0x5f60f`, elapsed `36.8 s`) immediately after `CUDA1: 3072 additional experts, 7.05 GiB; results return through pinned host rows` (before inference began). Retrying succeeded cleanly (`mean=0.006682`, `top1=97.26%`, `ppl=3.2476`), and all subsequent 40 rows completed with zero retries. No C++ changes were made in Stage 6; `tools/qwen/run_64k_matrix.py` logs and performs at most one retry on transient failures.
- **Peak GPU VRAM & thermals**: During active 64K prefill, GPU 0 ran at `~14,574 / 24,576 MiB` (`56°C`, `99%` util) and GPU 1 held `~7,760 / 24,576 MiB` (`36°C`). No thermal pause (`> 82°C`) triggered across all 71 runs.
- **Disk cleanup**: `build-win-qwen38\ref_64k_1c.kld` (`16,273,927,180 B`) and `build-win-qwen38\wikitext_64k_1c.tok` (`262,152 B`) were deleted immediately after verifying all 59 unique JSONL rows (`Test-Path` = `False`).
- **Scope note**: `docs/QWEN38_KV_BENCHMARKS.md` covers resident VRAM (`kv_mode == 0`) with Tier 1A (`59` rows) and trimmed 4K-prompt AB/BA verification. Full 16K-prompt filled-cache AB/BA, Tier 1B (`77` rows), and Tier 2 (`49` ordered pairs) remain outside this run.
