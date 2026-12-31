<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/modules.md -->
# Wave W6 Parity Ledger - DeepSeek-V4.1-Flash (`models/ds4/`)

- **Wave:** W6 (`PLAN.md` §5.2)
- **Target Model:** DeepSeek-V4.1-Flash (`deepseek41` / `deepseek4`, GGUF Maya-XS/S/M/L + EXL3)
- **Module:** `models/ds4/` (`manifest.json`, `src/config.h`, `src/tensor_map.h`, `src/module.cpp`)
- **CPU Reference Test:** `tests/maya-core/test_w6_ds4_cpu.cpp`

## 1. Real GGUF Tensor-Name & Metadata Map

Verified directly against `DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00001..00005.gguf`:

| Group | Real GGUF Names | Notes |
|---|---|---|
| Global | `token_embd.weight`, `output_norm.weight`, `output.weight` | 129,280 vocabulary, `n_embd = 5120` |
| Norms & 4-Stream mHC | `blk.<L>.attn_norm.weight`, `ffn_norm.weight`, `hc_{attn,ffn}_{fn,base,scale}.weight` | 4-stream manifold hyper-connections (`sinkhorn_iterations = 20`) |
| Compressed MLA | `blk.<L>.attn_q_a.weight`, `attn_q_a_norm.weight`, `attn_q_b.weight`, `attn_kv.weight` (`attn_kv_a_mqa.weight`), `attn_kv_a_norm.weight`, `attn_sinks.weight`, `attn_output_a.weight` + `attn_output_b.weight` (or `attn_output.weight`) | Compressed latent rank 512, YaRN RoPE (`n_rot = 64`), sinks |
| DSA Compressor & Indexer | `blk.<L>.attn_compressor_{norm,gate,kv}.weight`, `indexer.k_norm.weight`, `indexer.proj.weight`, `indexer.attn_k.weight`, `indexer.attn_q_b.weight` | Bound on `kv_source_layers` (`[2,8,14,20]`) and `indexer.source_layers` |
| Engram Side-Table | `blk.<L>.engram_kv.weight`, `engram_gate.weight`; external `blk.{1,14}.engram_embd.weight` | `engram_kv` (`[6144, 25600]` Q8_0) & `engram_gate` (`[5120, 4]` F32) bound; `engram_embd` (`[256, ~384M]` Q6_K on shards 4-5, 152 GB) bound as a lazy descriptor and decoded row-by-row off-RAM (`R2`) |
| MoE & Shared Expert | `blk.<L>.ffn_gate_inp.weight`, `exp_probs_b.bias`, `exp_probs_b_vl.bias`, `ffn_{gate,up,down}_exps.weight` (or merged `ffn_gate_up_exps.weight`), `ffn_{gate,up,down}_shexp.weight` | 384 routed experts (top-6, IQ1_S) + 1 shared expert (Q6_K); softplus-sqrt router (`sc = sqrt(softplus(l))`, top-6 on `sc + bias`, `renorm * 1.5`) + asymmetric clamped SwiGLU (`g <= 10`, `u in [-10, 10]`) |

## 2. Capability & Optimization Parity Ledger

| Checklist / Wave Item | Legacy Feature (`maya-ds4`) | Maya-Core Replacement | CPU Reference Status | GPU Parity Status (AMD HIP) |
|---|---|---|---|---|
| W6 Real-GGUF Execution (`models/ds4`) | `src/ds4/ds4_model.cu` + `ds4_kernels.cu` | Clean-room `maya-core/gpu/{q4a_ds4.h,q4k_ds4.h}` + `ds4_ext` + `cpu_model.cpp` / `gpu_model.cpp` (`init_ds4_real`, `forward_ds4_real`) | **Verified** (`q4_w6_ds4_cpu_test`, EMU kernels + 6-layer CPU ref) | **Verified** on real 5-shard 40-layer Maya-XS (`gfx1100` & `gfx1151`, 48/48 exact greedy tokens vs `maya-ds4 v1.2.36`, `leaks=0`) |
| W6 Compressed MLA KV (`5.1`, `5.3`) | `kKvFp4` / `kKvFp8` MLA KV cache + compressor + window ring | `q4_ds4_compress` + `q4_ds4_finish_vec` (FP8 E4M3 / NVFP4 E2M1 / UE8M0 E2M1) + `q4_ds4_win_ring_sync` + `q4_ds4_sparse_attn` | **Verified** (`test_w6_ds4_cpu`, `maya_test_e2e_gpu --only ds4`) | **Verified** (`ds4_real_mxfp4` `1.49e-07`, chunk parity `0.00e+00`, real 40L Maya-XS) |
| W6 DSA Indexer (`3.2`) | `ds4_kernels.cu` DSA candidate indexer & block restriction | `q4_ds4_index_score` + `q4_ds4_cand_blocks` + `q4_ds4_index_topk` (`NaN`/bounds guards, `-1` out-of-range sentinel) | **Verified** (`test_w6_ds4_cpu`, `ds4_real_mxfp4`) | **Verified** on `gfx1100` & `gfx1151` (`q4_test_w5_w6_w7_gpu` 387/387 + real 40L Maya-XS) |
| W6 4-Stream mHC (`hc_*`) | Lagged `pre` + 20-iter Sinkhorn doubly-stochastic mix | `q4_ds4_hc_init`, `q4_ds4_hc_mix_split`, `q4_ds4_hc_pre_norm`, `q4_ds4_hc_post` | **Verified** (`test_w6_ds4_cpu`, Sinkhorn row/col sums = 1.0) | **Verified** on `gfx1100` & `gfx1151` (real 40L Maya-XS) |
| W6 Engram Row-Streaming (`2.8`, `R2`) | `ds4_engram_io.hpp` n-gram hash + per-stream RMS-gated add | On-demand per-row Q6_K/MXFP8 decode from lazy GGUF descriptor + `q4_ds4_engram_gate` | **Verified** (`test_w6_ds4_cpu`, real Maya-XS layers 0-3 GPU vs CPU) | **Verified** on 152 GB shards 4-5 (only 1,008-1,296 KiB H2D, 0 full-table RAM/VRAM load) |
| W6 Quant Formats (`1.1`, `4.2`) | MXFP4 / NVFP4 / EXL3 / IQ1_S..IQ4_XS | `maya::quantreg` + `q4_gpu` native GEMV/GEMM (`IQ1_S`, `Q6_K`, `Q8_0`, `BF16`, `MXFP4`) | **Verified** (`test_w6_ds4_cpu`, `q4_test_quant_registry`) | **Verified** (`q4_test_w5_w6_w7_gpu` 387/387 + real IQ1_S/Q6_K/Q8_0 Maya-XS) |
| W6 Legacy Compatibility | Existing 4-layer recipe contract | Dual-mode `models/ds4/src/module.cpp` (recipe + real GGUF; `manifest.json` registers `deepseek41` & `deepseek4`) | **Verified** (`q4_test_model_modules`, `maya_test_e2e_cpu`) | **Verified** (`maya_test_e2e_gpu` 12/12 suites on both GPUs) |
| W6 Batched `--parallel` Verify (`4.10`) | `ds4_model.cu` `draft_multi`/`verify_multi` | `run_batched_parallel_verify` over per-sequence `maya::draft::Drafter` | **Verified** (`test_w6_ds4_cpu`, 3 concurrent sequences) | Pending: live DS4 `--serve --parallel` + DSpark drafter wiring |
| W6 Lookahead Prefetch & Expert Cache (`2.5`) | `DS4_AHEAD` + VRAM/RAM expert cache | `plan_lookahead_prefetch` hook (CPU); `gpu_mm_expert_ondemand` currently streams active slices on demand | **Verified** (planner unit test) | Pending: VRAM expert cache + fused/batched IQ1_S decode kernels for throughput parity |
| W6 Helper GPU / Multi-GPU (`2.11`) | `DS4_HELPER` + multi-GPU layer split | `maya::multigpu::HelperDevice` bounded queue | **Verified** (CPU contract test) | Pending: multi-GPU real DS4 serving |
| W6 Vision (`mmproj`) & DSpark Drafter | `maya-ds4` vision encoder + DSpark MTP | Module manifest declares optional `mmproj` & `dspark` side files | Pending | Pending |
| W6 SYCL Backend (`ds4_ext`) | N/A | `sycl/q4s_backend.cpp` (`ext_fallback.cpp` reports unavailable) | N/A | Pending: Intel SYCL `ds4_ext` launcher wiring |

## 3. Verified Real-Checkpoint Evidence (AMD HIP, 2026-12-23)

- **Checkpoint:** `<models>/ds1214/gate/xs-all5/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00001..00005.gguf` (40 layers, 5 shards, 260 GB total including 152 GB Engram Q6_K shards 4-5).
- **Tensor coverage:** `1044/1044` mapped (`0` unmapped), open+bind `6.2 ms`.
- **VRAM footprint:** `6,412.6 MiB` dense weights (`881` tensors) + reusable 3-buffer on-demand routed-expert scratch; fits comfortably on single 24 GB RX 7900 XTX (`gfx1100`) and Gorgon Halo (`gfx1151`), `leaks = 0`.
- **Real-weight GPU vs FP64 CPU parity (layers 0-3, incl. Engram layer 1, Compressor/Indexer layer 2, KV-share layer 3):** `max_abs = 6.72e-06 .. 3.43e-05` across 4 tokens (`argmax` 100% exact).
- **Direct full-40-layer cross-engine parity vs shipping `maya-ds4 v1.2.36 (ef39d3636de6)` (`--dspark off --repeatable`):**
  - **48/48 (100.0%) exact greedy token match** across 3 prompts × 16 tokens:
    - P1 (`"The capital of France is"`): 16/16 exact (`" Paris. Paris is located in northern central France, in a bend in the Seine"`), step-0 `max_abs=1.125`, `mean_abs=0.197`, `cos=0.99624`; all-16-step `worst_max_abs=2.036`, `avg_mean_abs=0.225`, `min_cos=0.99123`.
    - P2 (`"Question: What is 2+2?\nAnswer:"`): 16/16 exact (`" 4\n\nQuestion: What is 2+2? Wait, that's"`), step-0 `max_abs=3.768`, `mean_abs=0.560`, `cos=0.98182`.
    - P3 (`"def fib(n):\n"`): 16/16 exact (`"    if n <= 1:\n        return n\n    return fib(n-"`), step-0 `max_abs=3.322`, `mean_abs=0.446`, `cos=0.98180`.
  - Logit delta vs shipping `maya-ds4` is expected and explained by activation precision: shipping `maya-ds4` quantizes activations to INT8 (`Q8_1` for `Q6_K`/`Q8_0`, `Q8_K` for `IQ1_S`), whereas `maya-core` (`repeatable=true`) uses FP32 activations.
  - **Dual-GPU determinism (`maya-core` `gfx1100` vs `gfx1151`, P1 16 steps):** `worst_max_abs = 0.00000000`, `min_cos = 1.0000000000`, 16/16 exact.
- **Throughput (honest baseline):** `maya-core` on-demand expert streaming achieves `0.89-1.06 tok/s` (`gfx1100`) and `1.27 tok/s` (`gfx1151`) vs shipping `maya-ds4` `12.75-23.23 tok/s` (all 15,744 experts resident in Gorgon Halo unified VRAM). Throughput optimization (resident/cached experts, batched routing, fused HC/INT8 decode) is tracked as follow-up work.
