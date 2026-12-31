<!-- Spec: docs/maya-core/spec/modules.md -->
# Wave W7 Parity Ledger - GLM-5.3-Flash & GLM-5.3 744B (`models/glm53`)

## One-Page Summary

- **Status (GLM-5.3-Flash, `glm5-next`):** Real-GGUF CPU and Volta `sm_70` CUDA GPU execution (`maya-core/gpu/q4a_glm53.h`, `maya-core/gpu/q4k_glm53.h`, `maya-core/src/exec/{cpu_model,gpu_model}.cpp`, `models/glm53/`) is implemented clean-room (zero `#include` of legacy `src/core/glm_*` or `src/kernels/cuda/glm_*`) and verified end-to-end on real 3-shard `GLM-5.3-Flash-Maya-S-v2-IQ2_XXS` (`90.8 GiB`, `1,412 / 1,412` tensors mapped, `0` unmapped) on `Tesla V100-PCIE-32GB` (`sm_70`).
- **Verified against real GGUF weights on NVIDIA Volta `sm_70` CUDA (`2026-12-23`):**
  - **Tensor coverage:** `1,412 / 1,412` (`100%`, `0` unmapped) in `21-22 ms` across all 3 shards (`blk.0..44` trunk + `blk.45` NextN optional MLA/DSA/MoE tensors, F32-array `swiglu_clamp_{exp,shexp}`, non-square KDA `DI = 8192 != E = 4096`, `attn_k_b [256, 512, 64]`, `indexer_compressor_gate [4096, 128]`).
  - **Real 5-layer CPU vs Volta `sm_70` CUDA parity** (`blk.0..2` Dense KDA + `blk.3` MoE MLA/DSA + `blk.4` MoE KDA on real `IQ2_XXS`/`IQ2_S`/`IQ3_XXS`/`Q6_K`/`Q8_0` weights): `max_abs = 4.411e-06`, `max_rel = 3.226e-07`..`4.874e-07`, `argmax` 100% exact on prefill + 2 decode steps, `leaks = 0`.
  - **Full 45-layer cross-engine parity vs shipping `maya` v1.2.35 (`--glm-pack`, `MAYA_GLM_TP=1`, `MAYA_GLM_NO_MTP=1`, `MAYA_GLM_DUMP_LOGITS`):**
    - Prompt P1 (`154822,785,6722,315,9621,374`, 6 prompt + 16 greedy tokens): **`16 / 16` (`100.0%`)** exact top-1 token match; step-0 `max_abs = 2.3151`, `mean_abs = 0.3496`, `cos = 0.986911`; 16-step range `max_abs = 0.8417-2.3151`, `mean_abs = 0.1210-0.3496`, `min cos = 0.986911`.
    - Prompt P2 (`154822,641,6366,8037,11,264,5175,1965,374,264,821,5944,429`, 13 prompt + 16 greedy tokens, exercising DSA `kpool = 4` pools + tail): **`16 / 16` (`100.0%`)** exact top-1 token match; step-0 `max_abs = 1.5057`, `mean_abs = 0.1938`, `cos = 0.996554`; 16-step range `max_abs = 1.0561-2.3132`, `mean_abs = 0.1691-0.3632`, `min cos = 0.987176`.
    - Combined: **`32 / 32` (`100.0%`)** exact greedy token parity across all 45 layers (`leaks = 0`, `6,798.3 MiB` VRAM on 1x V100 via on-demand expert slice streaming, `0.89-0.90 tok/s` unoptimized vs shipping 3x V100 resident `45.7-46.1 tok/s` without MTP / `55.4-60.3 tok/s` with MTP). The `0.12-0.36` mean logit delta vs shipping `glm-fast` comes from shipping's `Q8_1` activation quantization + `BF16` packed dense weights + `INT8` MLA latent cache vs `maya-core`'s exact FP32 activations/weights/latent cache (well within shipping's own `docs/GLM5-FLASH.md` Q8_1-vs-FP32 envelope of `cos > 0.65`, `p50 |Δlogit| < 1.5`).
  - **Suites passed on NVIDIA Volta `sm_70`:** `q4_w7_glm53_cpu_test` (incl. independent double-precision ground-truth + 8 single-bug mutation checks + `Q4_GPU_EMU` kernel parity & NaN/bounds guards), `maya_test_e2e_cpu` (9/9), `maya_test_e2e_gpu` (12/12 incl. `glm53` + `glm53_real`, `leaks = 0`), `q4_test_w5_w6_w7_gpu` (387/387).
- **Still pending (separate waves / out of Wave 2 scope):**
  - High-throughput serving path for GLM-5.3-Flash in `maya-core` (resident VRAM expert pool + RAM tier + CUDA graphs + multi-GPU split / TP=3 + quantized-activation GEMM to close the `0.90` -> `46-60 tok/s` gap).
  - Live GPU execution of DFlash2 speculative drafting (`GLM-5.3-Flash-DFlash2-Q4_K_M.gguf`) and GLM Vision Tower (`vision/`).
  - HIP (AMD RDNA3) and SYCL (Intel Arc) GPU verification (static `check_hip_compat.py` passes; runtime tests pending).
  - GLM-5.3 744B (`glm-dsa`): explicitly out of scope for Maya-Core migration (`maya-core-migration-scope.md`); existing CPU binding/policy unit tests remain passing.

## Real GGUF Tensor Map

### Global Tensors
| Role | GGUF Tensor Name | Required | Notes |
|---|---|---|---|
| `w_tok_embd` | `token_embd.weight` | Yes | `[n_embd, n_vocab]` |
| `w_output_norm` | `output_norm.weight` | Yes | RMSNorm weight `[n_embd]` |
| `w_output` | `output.weight` | Opt | Untied LM head (falls back to `token_embd`) |

### Per-Layer Common & 4-Stream mHC (`blk.<L>.*`)
| Role | GGUF Tensor Name | Condition |
|---|---|---|
| `w_attn_norm` | `blk.<L>.attn_norm.weight` | All trunk layers |
| `w_ffn_norm` | `blk.<L>.ffn_norm.weight` | All trunk layers |
| `w_hc_attn_{fn,base,scale}` | `blk.<L>.hc_attn_{fn,base,scale}.weight` | `hyper_connection.count > 1` (4-stream mHC) |
| `w_hc_ffn_{fn,base,scale}` | `blk.<L>.hc_ffn_{fn,base,scale}.weight` | `hyper_connection.count > 1` (4-stream mHC) |

### KDA Recurrent Layers (`head_count_kv[L] == 0`, 3 of every 4 layers on Flash)
| Role | GGUF Tensor Name |
|---|---|
| `w_kda_{q,k,v,out}` | `blk.<L>.attn_{q,k,v,output}.weight` |
| `w_kda_conv_{q,k,v}` | `blk.<L>.ssm_conv1d_{q,k,v}.weight` |
| `w_kda_{f_a,f_b}` | `blk.<L>.ssm_f_{a,b}.weight` |
| `w_kda_{beta,a,dt_bias}` | `blk.<L>.ssm_beta.weight`, `blk.<L>.ssm_a`, `blk.<L>.ssm_dt.bias` |
| `w_kda_{g_a,g_b,norm}` | `blk.<L>.ssm_g_{a,b}.weight`, `blk.<L>.ssm_norm.weight` |

### MLA + DSA Indexer Layers (`head_count_kv[L] > 0`, every 4th layer on Flash & all 78 layers on 744B)
| Role | GGUF Tensor Name | Required |
|---|---|---|
| `w_mla_q_a`, `w_mla_q_a_norm`, `w_mla_q_b` | `blk.<L>.attn_q_a.weight`, `attn_q_a_norm.weight`, `attn_q_b.weight` | Yes |
| `w_mla_kv_a_mqa`, `w_mla_kv_a_norm` | `blk.<L>.attn_kv_a_mqa.weight`, `attn_kv_a_norm.weight` | Yes |
| `w_mla_k_b`, `w_mla_v_b`, `w_mla_out` | `blk.<L>.attn_k_b.weight`, `attn_v_b.weight`, `attn_output.weight` | Yes |
| `w_idx_k_norm`, `w_idx_k_norm_bias` | `blk.<L>.indexer.k_norm.weight`, `indexer.k_norm.bias` | Weight req, bias opt |
| `w_idx_proj`, `w_idx_attn_k`, `w_idx_attn_q_b` | `blk.<L>.indexer.{proj,attn_k,attn_q_b}.weight` | Yes |
| `w_idx_comp_gate`, `w_idx_comp_ape` | `blk.<L>.indexer_compressor_{gate,ape}.weight` | Opt |

### FFN & Optional MTP NextN Block
| Layer Kind | GGUF Tensor Names |
|---|---|
| Dense lead (`L < leading_dense_block_count`) | `blk.<L>.ffn_{gate,up,down}.weight` |
| MoE (`L >= leading_dense_block_count`) | `blk.<L>.ffn_gate_inp.weight`, `exp_probs_b.bias`, `ffn_{gate,up,down}_exps.weight` (or merged `ffn_gate_up_exps.weight`), `ffn_{gate,up,down}_shexp.weight` |
| Trailing NextN (`blk.45` / `blk.78`) | `blk.<L>.nextn.{eh_proj,enorm,hnorm,shared_head_norm}.weight` |

## Clean Hooks & Policies

1. **DFlash2 Drafter (`maya::glm53::dflash2_spec`, `make_dflash2_config`):** Maps all 6 global tensors (`enc.output_norm.weight`, `fc.weight`, `output_norm.weight`, `selector_{hidden,predecessor,successor}.weight`) and 15 per-layer tensors of `general.architecture = dflash` onto `maya::draft::Drafter` (`family = dflash2`), verified with propose + verify prefix acceptance.
2. **GLM Vision Tower (`maya::glm53::vision_spec`, `make_vision_shape`):** 24-block ViT (1024 hidden, 16 heads, 448 px, patch 14, merge 2, projector 10240 -> 4096) wired to `maya::vision::VisionRuntime` VLEND/VRECLAIM on Flash. Text-only 744B (`glm-dsa`) refuses vision requests explicitly.
3. **GGUF-in-Place 744B & KV Streaming Ring (`make_kv_config`):** Loads `glm-dsa` directly from split GGUF without pack conversion and streams compressed `MAYA_KV_MLA_FP8` rows through `maya::kv::Store` with resident ring + spill tier eviction/reload.
4. **Conditional TP=3 Policy (`PLAN R9`, `plan_tp3_policy`):** Uses `maya::multigpu::plan_uneven_tp` + exact double-accumulator `host_all_reduce` for 3 GPUs only when benchmark confirms TP=3 beats TP=2; otherwise stays on TP=2.
5. **Per-Machine Decode-Mode Hook (`C 4.11`, `select_decode_mode`):** Selects `stream_host_gguf`, `resident_single`, `tp2_resident`, or `tp3_conditional` from GPU count, VRAM budget, model footprint, and TP=3 gate result.

## CPU Verification Matrix (`tests/maya-core/test_w7_glm53_cpu.cpp`)

| Check | Status |
|---|---|
| `glm5-next` probe, geometry (4 KDA + 1 MLA + 1 NextN), full tensor bind (>=90 req tensors), state layout | Implemented & verified |
| Multi-layer Flash CPU forward (KDA + MLA + 4-stream HC + SwiGLU-clamp + MLA FP8 KV) determinism | Implemented & verified |
| Prefill + incremental decode numerical parity vs full prefill (`max_diff < 1e-4`) | Implemented & verified |
| DFlash2 drafter tensor list + propose/verify hook | Implemented & verified |
| GLM Vision Tower VLEND/VRECLAIM on Flash + explicit vision refusal on 744B | Implemented & verified |
| `glm-dsa` 744B GGUF-in-place bind, KV ring eviction + spill reload, R9 TP=3 gate + `host_all_reduce`, C 4.11 decode mode | Implemented & verified (744B real-weight exec out of scope) |
| Real-format `cpu_model` forward vs independent double-precision reference (`max_abs < 1e-4`), chunk parity, and 8 single-bug mutation checks | Implemented & verified |
| Direct `Q4_GPU_EMU` kernel parity & NaN/bounds guards for `maya-core/gpu/q4k_glm53.h` | Implemented & verified |

## GPU Verification Matrix (NVIDIA Volta `sm_70`, `Tesla V100-PCIE-32GB`, `2026-12-23`)

| Check | Result |
|---|---|
| `maya_test_e2e_gpu --only glm53` (recipe `glm53` + synthetic quantized `glm53_real`) | PASS (`glm53` `max_abs=1.192e-07`; `glm53_real` `157/157`, `max_abs=4.768e-07`, `leaks=0`) |
| `maya_test_e2e_gpu` full regression (all 12 suites) | PASS (12/12, `leaks=0`) |
| `q4_test_w5_w6_w7_gpu` | PASS (`387 passed, 0 failed`) |
| Real 3-shard `GLM-5.3-Flash-Maya-S-v2-IQ2_XXS` tensor map audit | PASS (`1,412 / 1,412`, `0` unmapped, `21-22 ms`) |
| Real 5-layer (`blk.0..4`: Dense KDA + MoE MLA/DSA + MoE KDA) CPU vs GPU parity | PASS (`max_abs=4.411e-06`, `max_rel=3.226e-07`, `argmax` exact, `leaks=0`) |
| Full 45-layer cross-engine parity vs shipping `maya` v1.2.35 (P1: 6 prompt + 16 greedy) | PASS (`16/16` = `100.0%` top-1, `cos=0.9869-0.9983`, `mean_abs=0.121-0.350`, `max_abs=0.842-2.315`, `leaks=0`, `0.901 tok/s`) |
| Full 45-layer cross-engine parity vs shipping `maya` v1.2.35 (P2: 13 prompt + 16 greedy, DSA pools + tail) | PASS (`16/16` = `100.0%` top-1, `cos=0.9872-0.9969`, `mean_abs=0.169-0.363`, `max_abs=1.056-2.313`, `leaks=0`, `0.891 tok/s`) |
| Production multi-GPU / VRAM expert-pool serving speed, DFlash2 GPU, Vision GPU, HIP/SYCL runtime | Pending (separate wave) |
