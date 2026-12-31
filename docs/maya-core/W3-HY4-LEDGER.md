<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/modules.md -->
# Wave W3 Parity Ledger - Hy4-Flash (`models/hy4/`)

This ledger records the clean-room Wave W3 / Wave 2 real-GGUF tensor map, CPU and Volta `sm_70` CUDA execution, ground-truth verification, direct cross-engine parity against shipping `maya-hy4`, and honest pending scope for **Hy4-Flash** (`models/hy4/`).

---

## 1. Production Architecture & GGUF Metadata Contract (`hy_v4_flash`)

| Field | Production `Hy4-Flash-Maya-XS` (`hy_v4_flash`) | GGUF Metadata Key | Notes |
| --- | --- | --- | --- |
| GGUF architecture | `hy_v4_flash` (legacy aliases: `hy4_flash`, `hy4`) | `general.architecture` | `probe()` scores `10` on all three aliases; `detect_prod_gguf()` activates production path when `hy_v4_flash` metadata/tensors (`hc_attn_fn.weight`, `attn_k_b.weight`, `ffn_routed_down.weight`) are present, preserving legacy W3/4-layer modes. |
| Trunk layers | 42 layers (`blk.0` dense + 41 MoE; 12 indexed full-MLA + 30 SWA-MLA) | `hy_v4_flash.block_count`, `leading_dense_block_count` | Per-layer `attention.head_count` array (`32` on indexed MLA, `64` on SWA-MLA), `sliding_window_pattern`, `attention.indexer.types`. |
| Hyper-Connections (iHC) | 4-stream residual (`HC = 4`), `hc_eps = 1e-6`, `hc_mag = 2.0` | `hy_v4_flash.hyper_connection.{count,epsilon,magnitude}` | No Sinkhorn-Knopp comb: `pre = sigmoid(m0*scale[0] + base[0:HC]) + hc_eps`, `post = sigmoid(m1*scale[1] + base[HC:2*HC]) * hc_mag + hc_eps`, fused `post_attention_norm` / `post_ffw_norm`, and `output_hc_{fn,base,scale}` head. |
| Absorbed MLA (all layers) | `q_lora=1024`, `kv_lora=512`, `k_mla=256`, `v_mla=256`, `rope_dim=64` | `hy_v4_flash.attention.{q_lora_rank,kv_lora_rank,key_length_mla,value_length_mla}`, `rope.dimension_count` | Both indexed and SWA layers use absorbed MLA (`attn_k_b`, `attn_v_b`, per-head `attn_sinks`, `attn_gate` sigmoid multiply). `rope.freq_base=1e7` (indexed), `rope.freq_base_swa=1e4` (SWA, `sliding_window=512`). |
| DSA Indexer (12 layers) | `ix_heads=16`, `ix_dim=128`, `ix_kpool=4`, `ix_top_k=2048`, `tail=1` | `hy_v4_flash.attention.indexer.{head_count,key_length,top_k,kpool,kpool_select_tail}` | Softmax-gated pooling with APE + RMSNorm + RoPE at `g * kpool`; ReLU-weighted multi-head scoring (`1 / sqrt(ix_dim * ix_heads)`); top `(top_k / kpool - 1)` pools + causal tail. |
| Engram / PLE (4 layers) | Layers `[1, 11, 21, 31]`, `ngram=3`, `heads=8` (16 cols), `dim=96`, F8_E4M3 table | `hy_v4_flash.ple.*`, `engram.{token_map,pad_token_id}`, `embedding_length_per_layer_input` | Rolling XOR n-gram hash over `token_map` (`-1` dead tokens masked); F8_E4M3 lookup + RMSNorm (`eg_eps = 1.1920929e-07f`); `engram_kv` + `engram_kv_b`; signed-sqrt sigmoid gate + `engram_hc_scale` per-stream residual add. |
| Latent-Space MoE (41 layers) | `NE=512`, `K=16`, `NLAT=1536`, `FFE=1536`, `SFF=1536`, `w_scale=3.998`, `w_norm=1` | `hy_v4_flash.expert_*`, `swiglu_clamp_exp` | Sigmoid router + `exp_probs_b.bias`, top-K renormalized (`max(sum, 6.103515625e-5)`), latent down/up (`ffn_routed_down`/`up`), asymmetric SwiGLU clamp (`g <= limit`, `u in [-limit, limit]`) on routed experts only, plus shared expert. |
| MTP / DFly2 metadata | Optional `nextn.*` tensors bound when present | `hy_v4_flash.nextn_*` | Bound cleanly in `tensor_map.h` (`0` unmapped); live MTP/DFly2 speculative drafting remains pending. |

---

## 2. Production GGUF Tensor-Name Map (`models/hy4/src/tensor_map.h`)

All **1,380 / 1,380 (100%, `0` unmapped)** tensors from the real 42-layer `Hy4-Flash-Maya-XS` schema (`tensors.txt`) bind cleanly via `models/hy4/src/tensor_map.h`:

| Group | Tensor Names | Shape (`Hy4-Flash-Maya-XS`) | Production Quant Types |
| --- | --- | --- | --- |
| Global & Head | `token_embd.weight`, `output.weight`, `output_norm.weight`, `output_hc_{fn,base,scale}.weight` | `[3072, V]`, `[3072]`, `[12288, 4]`, `[4]`, `[1]` | `Q8_0` / `Q6_K` / `F32` |
| Engram Table | `per_layer_token_embd.weight` | `[96, 660480000]` (~63.4 GB) | `F8_E4M3` |
| Per-layer iHC & Norms | `blk.<il>.{hc_attn,hc_ffn}_{fn,base,scale}.weight`, `attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm` | `[12288, 8]`, `[8]`, `[2]`, `[3072]` | `F32` |
| Per-layer MLA Attention | `blk.<il>.attn_{q_a,q_a_norm,q_b,kv_a_mqa,kv_a_norm,k_b,v_b,gate,sinks,output}.weight` | `[E, 1024]`, `[1024, H*256]`, `[192, 512, H]`, `[512, 256, H]`, `[H*256, E]` | `Q8_0` / `Q6_K` / `F32` |
| Indexed DSA Layers (12) | `blk.<il>.indexer.{attn_k,k_norm,attn_q_b,proj}.weight`, `blk.<il>.indexer_compressor_{value,gate,ape,norm}.weight` | `[E, 128]`, `[1024, 2048]`, `[E, 16]`, `[128, 128]`, `[128, 4]` | `F32` |
| Engram Layers (4) | `blk.<il>.engram_{kv,kv_b,gate,lookup_norm,hc_scale,pre_gamma}.weight` | `[1536, 15360]`, `[3072, 5]`, `[3072, 4]`, `[96, 16]`, `[3072]` | `Q8_0` / `F32` |
| Dense Block (`blk.0`) | `blk.0.ffn_{gate,up,down}.weight` | `[3072, 13824]`, `[13824, 3072]` | `Q8_0` / `Q6_K` |
| MoE Blocks (`blk.1..41`) | `blk.<il>.{ffn_gate_inp.weight,exp_probs_b.bias,ffn_routed_{down,up}.weight,ffn_{gate,up,down}_exps.weight,ffn_{gate,up,down}_shexp.weight}` | `[1536, 1536, 512]` experts, `[3072, 1536]` latent/shared | `IQ2_XXS` / `Q8_0` / `Q6_K` / `F32` |

Legacy Wave W3 6-layer `hy4_flash` and 4-layer recipe fixtures remain intact alongside the production `hy_v4_flash` path.

---

## 3. Portable GPU Kernels & Clean-Room Execution

- **Kernels:** `maya-core/gpu/q4a_hy4.h` + `maya-core/gpu/q4k_hy4.h` + `maya-core/gpu/q4g_w34.cu` implement 19 portable CUDA/HIP/CPU-EMU device ops (`hc_pre`, `hc_post_norm`, `hc_head`, `rmsnorm`, `engram_rows`, `engram_mix`, `kv_store`, `rope_q`, `ix_rope_q`, `ix_pack_ivg`, `ix_pool`, `ix_score`, `ix_select`, `mla_attn`, `sigmoid_mul`, `swiglu_clamp`, `router`, `moe_accum`, `vec_add`).
- **Portability & safety:** Zero raw `sqrtf(` (all roots via `q4_sqrtf`), zero `#include` of legacy `src/hy4/`, explicit bounds/NaN guards (`HC <= 8`, `KPOOL <= 8`, dynamic LDS for `top_k`, `q4_isfinite` guards in router & indexer selection), and streaming expert slice staging (`d_hy4_exp_stage_`) when 3D expert tensors exceed 64 MiB.
- **Backend ABI:** Wired cleanly through nullable `hy4_ext` in `maya-core/src/backend/{backend_abi.h,client.cpp,ext_fallback.cpp,provider.h}`, `maya-core/gpu/q4g_backend.cu`, and `tests/maya-core/contracts/emulate.cpp`.

---

## 4. Verification Evidence (NVIDIA Volta `sm_70`, CUDA 12.4.131, `-Wall -Wextra -Werror -ffp-contract=off`)

### Verified in this lane

| Check | Scope & Configuration | Result |
| --- | --- | --- |
| `q4_w3_hy4_cpu_test` | Legacy W3 + production `hy_v4_flash` double-precision ground-truth ref, prefill+decode parity (`< 1e-4`), **12 single-bug mutation checks**, `Q4_GPU_EMU` kernel parity & NaN/bounds guards, and **42-layer 1,380-tensor** `Hy4-Flash-Maya-XS` schema bind | **PASS** (`1,380/1,380` mapped, `0` unmapped; 12/12 mutations detected) |
| `maya_test_e2e_cpu` | All 9 model E2E CPU suites | **PASS (9/9)** |
| `maya_test_e2e_gpu --only hy4` | Legacy `hy4` + production `hy4_real` (`142/142` mapped) CPU-vs-GPU on V100 `sm_70` | **PASS** (`hy4` `max_abs=1.192e-07`, `hy4_real` `max_abs=3.949e-07`, `leaks=0`) |
| `maya_test_e2e_gpu` (full) | All 12 E2E GPU parity suites (8 models + 512e + `hy4_real` + `ik2-NVFP4` + `nc-MXFP4`) | **PASS (12/12, `leaks=0`)** |
| `q4_test_w3_w4_gpu` | Wave W3/W4 GPU kernel suite on V100 `sm_70` | **PASS (`719/719`, 0 failed)** |
| Cross-engine parity vs shipping `maya-hy4` | 4-layer production-geometry `hy_v4_flash` GGUF (`136.6 MB`, `142/142` mapped, `Q8_0` attn/dense/embed + `IQ2_XXS` MoE + `F8_E4M3` Engram, `kv_lora=512`, `k_mla=v_mla=256`, `rope=64`, `heads=[32,32,64,64]`, `ix_heads=16`, `ix_dim=128`, `ix_kpool=4`, `ix_top_k=8`, `n_swa=8`, `HC=4`) on V100 `sm_70` | **`maya-core` CPU vs GPU:** `16/16` greedy match, `max_abs <= 2.265e-05`, `max_rel <= 9.446e-07`, `leaks=0`. **vs shipping `maya-hy4` (`--kv f16`):** P1 `15/16` greedy (`10/10` KLD top-1 = `100%`, `step0_cos=0.999987`, `min_cos=0.999982`, `step0_max_abs=0.455`, `step0_mean_abs=0.099`, `mean KL=0.00477`); trained-margin P2 `16/16` (`100%`) greedy (`12/12` KLD top-1 = `100%`, `step0_cos=0.999979`, `min_cos=0.999725`, `step0_max_abs=0.482`, `step0_mean_abs=0.112`, `median KL=0.00446`, `mean KL=0.01626`); P1+P2 combined teacher-forced KLD `21/22 (95.5%)`, `cos >= 0.99973`. Remaining `~0.1` mean log-prob delta is shipping `maya-hy4`'s `int8` Q8_0 activation quantization + FP16 KV cache vs `maya-core`'s FP32 activations/KV. Decode speed on 1x V100 (4L): `maya-core` `225.9 tok/s` (`leaks=0`), shipping `maya-hy4` `952.0 tok/s`. |
| Static & hygiene gates | `check_hip_compat.py`, `parity_inventory.py --check`, `git diff --check`, SPDX, clean-room grep | **ALL CLEAN** |

### Still Pending (Honest Status - Not Yet Verified Here)

1. **Full 42-layer 109 GB real `Hy4-Flash-Maya-XS-IQ2_XXS` checkpoint execution:** On the Tesla V100 NVMe test host during this run, `<models>/Hy4-Flash-Maya-GGUF/Maya-XS/maya-hy4/` held metadata (`hy4.txt`, `tensors.txt`, `engram.bin`, `tokenizer/`), **not** the two `.gguf` weight shards (~46 GB + ~63.4 GB; NVMe had only 40 GB free). Full 42-layer real-weight parity & multi-GPU execution require staging the shards on a host/NVMe with `>= 115 GB` free.
2. **Production serving speed & memory optimizations:** `maya-core` currently executes `hy_v4_flash` with FP32 activations/KV and slice-by-slice expert matmuls (`~226 tok/s` vs `~952 tok/s` on 4L). Resident VRAM expert pooling, FP8/Q8 KV cache, int8/F16 tensor-core GEMMs, CUDA graphs, uneven TP, and `O_DIRECT` Engram NVMe streaming for the 63.4 GB side table are pending.
3. **Live MTP / DFly2 speculative drafting:** Metadata/tensors bind cleanly; live draft-verify execution and acceptance-rate parity are pending.
4. **Vision tower (`hy4_vision`):** Out of scope for this text-trunk lane.
5. **HIP (ROCm) & SYCL runtime execution:** `q4k_hy4.h` passes `check_hip_compat.py` and `Q4_GPU_EMU` statically/on CPU, but live AMD HIP / Intel SYCL hardware runs are pending.
6. **Retirement scope:** Legacy `src/hy4/` remains shipping until items (1)-(3) clear full-checkpoint serving parity.
