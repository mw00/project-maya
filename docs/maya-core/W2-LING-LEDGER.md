<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/modules.md -->

# Wave W2 Parity Ledger - Ling-3.2-air (`models/ling/`)

- **Reference legacy engine:** `maya-ling` (`src/ling/`, PR #1224 + Maya mixed-type/HIP/Windows additions)
- **Target module:** `models/ling/` (`maya-model-ling`, ABI v1.0)
- **Plan reference:** Engine Overhaul Plan §5.2 Wave W2 & §0.2 #2 (Volta `mma.m8n8k4` MLA)
- **Current stage:** CPU Reference Execution, Real-GGUF Tensor Map, Mixed Gate/Up Types, Post-SiLU Clamp & `VLEND`/`VRECLAIM` Verification

---

## 1. Architecture & Real GGUF Contract

- **GGUF Architecture:** Accepts `"ling3_2"`, `"bailingmoe3"`, and `"bailing_moe_v3_vl"` (score 10).
- **Scale:** 42 trunk layers = 35 constant-state KDA linear-attention layers + 7 compressed-latent MLA full-attention layers; leading dense layer(s) + 40 MoE layers (512 routed experts, top-8 active + 1 shared expert); `blk.42` MTP NextN draft block; `bailing_vit` vision tower (`mmproj`) with on-demand GPU lending (`VLEND`/`VRECLAIM`).
- **Mixed Gate/Up Quant Types:** Maya-M (layers 5, 7) and Maya-L (layers 8-11) store `ffn_gate_exps.weight` and `ffn_up_exps.weight` with different GGUF quant types. `models/ling/src/tensor_map.h` binds split gate and up expert tensors independently so `maya-core` decodes each tensor with its own quant type without repacking or rejecting the file.
- **Post-SiLU Clamp Epilogue:** Reads `ling.swiglu_limit` (default `7.0f`) and emits `MAYA_EPI_SWIGLU_CLAMP` (`clamp(silu(gate), -limit, +limit) * up`) per layer.

### Real GGUF Tensor-Name Map

| Scope | Real GGUF Tensor Name(s) | Fallback / Recipe Name | Shape (ggml order) | Role / Notes |
|---|---|---|---|---|
| Global | `token_embd.weight`, `output_norm.weight`, `output.weight` | same | `[E, V]`, `[E]`, `[E, V]` | Embedding, final norm, LM head |
| Layer Norms | `blk.<i>.attn_norm.weight`, `blk.<i>.ffn_norm.weight` | `norm.weight` | `[E]` | Pre-mixer and pre-FFN RMSNorm |
| KDA Layer | `blk.<i>.attn_{q,k,v,output}.weight`, `ssm_{alpha,beta,conv1d,norm}`, optional `attn_gate.weight` | `kda_*.weight` | `[E, E]`, `[E, H]`, `[3E, 4]`, `[HD]` | Causal conv + recurrent delta state |
| MLA Layer | `blk.<i>.attn_q_a.weight`, `attn_q_b.weight`, `attn_kv_a_mqa.weight`, `attn_kv_b.weight`, `attn_output.weight`, optional `attn_{q,kv}_a_norm.weight` | `mla_*.weight` | `[E, H*HD]`, `[E, H*ROT]`, `[E, KV_RANK]`, `[E, ROT]`, `[E, E]` | Compressed latent KV (`kv_lora_rank` independent of `head_dim`) |
| Dense FFN | `blk.<i>.ffn_{gate,up,down}.weight` | *(dense leading layers)* | `[E, NFF]`, `[NFF, E]` | Leading dense layer(s) |
| MoE Router | `blk.<i>.ffn_gate_inp.weight`, optional `exp_probs_b.bias` | `moe_router.weight` | `[E, 512]`, `[512]` | Top-8 softmax routing |
| MoE Experts | `blk.<i>.ffn_gate_exps.weight` + `ffn_up_exps.weight` (or fused `ffn_gate_up_exps.weight`), `ffn_down_exps.weight` | `moe_gate_up`, `moe_down` | `[E, FF, 512]`, `[FF, E, 512]` | **Mixed gate/up types supported natively** |
| Shared Expert | `blk.<i>.ffn_{gate,up,down}_shexp.weight` | `moe_shared.weight` | `[E, NS]`, `[NS, E]` | Shared expert FFN |
| Vision | `v.*` / `mm.*` (via `module->vision`) | `vision_proj.weight` | `patch=14, merge=2` | `lending_mode = 1` (`VLEND` / `VRECLAIM`) |
| Drafter | `blk.42.nextn.*` (via `module->drafter`) | - | MTP family | `room_invariant = 1` |

---

## 2. Optimisation & Checklist Parity Map (by C IDs)

| C ID | Legacy `maya-ling` Capability | Maya-Core Replacement | Status |
|---|---|---|---|
| `1.1` | Mixed gate/up quant types (`MAYA_LING_SWIGLU`) + post-SiLU clamp | Core `role_moe_gate`/`role_moe_up` independent quant decode + `MAYA_EPI_SWIGLU_CLAMP` | **CPU verified** (`test_w2_ling_cpu`) |
| `1.3` / `3.2` | Volta WMMA 16x16x16 MLA (`ling_kernels.cu`) + `glmd_dec`/`glmd_batch` | Core `MAYA_MLA` + `MAYA_KDA`; GPU wave adds Volta `mma.m8n8k4` MLA with FP16 range guard (reused by W6/W7, PLAN §0.2 #2) | CPU reference verified; GPU Volta kernel pending |
| `1.8` | `--repeatable` exact decode | Deterministic CPU reference + core `--repeatable` flag | **CPU verified** (`test_w2_ling_cpu`) |
| `2.1` / `2.2` / `R1` | 3-tier VRAM/RAM/SSD (`LNGP` profile, async promo) | Core `q4_dev_tiers` 3-tier + live hot-expert swap (gain over legacy) | Core ready |
| `2.3` / `7.6` | `--offload auto\|gpu\|mix\|cpu`, `ling_parity.cpp` | Core calibrated GPU-fetch / CPU-lane split + canonical rounding | Core ready |
| `5.1` | FP16 (8,064 B/tok) / Q8 (4,704 B/tok) MLA KV | Core `maya::kv::Store` (`F16`/`Q8`/`FP8`/`FP4`) + `cost_override` MLA latent sizing | **CPU verified** (`test_w2_ling_cpu`) |
| `5.5` | `.lingrp` validated disk restore points | Core `q4_convo` restore points + fixed recurrent state layout | Core ready |
| `10.8` / `R3` | `ling_vision.cu` GPU lending (`VLEND`/`VRECLAIM`) | Core `maya::vision::VisionLender` + `VisionRuntime` + `module->vision` (`lending_mode=1`) | **CPU state transitions & bit-exact tiling verified** (`test_w2_ling_cpu`) |
| `10.11` | Single-sequence only (no `--parallel`) | Core `--parallel` multi-sequence scheduler | Core ready (gain over legacy) |
| `R11` | No Intel Arc SYCL support | Core `maya-backend-sycl` pack | Core ready (gain over legacy) |

---

## 3. CPU Reference Verification Evidence

- **Test target:** `q4_test_w2_ling_cpu` (`tests/maya-core/test_w2_ling_cpu.cpp`)
- **Verified invariants:**
  1. `probe()` accepts `"ling3_2"`, `"bailingmoe3"`, and `"bailing_moe_v3_vl"`.
  2. Real-GGUF 6-layer hybrid fixture (4 KDA + 2 MLA with `kv_lora_rank = 24 != head_dim = 32`, dense layer 0 + MoE layers 1-5) binds 5 distinct mixed gate/up quant type pairs (`Q8_0+F16`, `Q4_0+BF16`, `F16+Q8_0`, `F8_E4M3+F32`, `Q5_0+Q8_0`).
  3. `prefill(4) + decode(1) + decode(1)` matches full `prefill(6)` within `< 1e-4f`; deterministic across resets.
  4. `MAYA_EPI_SWIGLU_CLAMP` exact bounds verified standalone and end-to-end (`swiglu_limit = 7.0` vs `0.05` produces measurable logit delta `> 1e-3f`).
  5. `VLEND` -> 1-chunk encode -> partial `VRECLAIM` (cache invalidated, generation bumped) -> multi-chunk tiled encode **bit-identical** to 1-chunk encode -> full `VRECLAIM(0)` (`lent_bytes == 0`, invariants clean).
  6. **Module ABI v1 freeze readiness:** Three modules (`qwen4moe`, `qwen38`, `ling`) now share `maya_module_v1` + optional `module_hooks.h` without breaking ABI v1.0 compatibility.

---

## 4. Planned Retirement & Follow-Up Gates

- **Hardware parity gates still required before switching default:** NVIDIA CUDA (1, 2, 3 V100 - incl. Volta `mma.m8n8k4` MLA >= legacy WMMA), AMD HIP (Gorgon Halo, RX 7900 XTX, both), plus Intel Arc exactness suite.
- **Retirement after hardware sign-off:** Delete `src/ling/`; drop one consumer each of `ds4_iq*`, `ds4_gguf_cpu`, `ds4_lane_parity`, `hy4_lane`, `hy4_kernels`, `glmd_dec`, `glmd_batch`.
- **Credits removed at W2:** None (remaining consumers until W6/W7/W8).
