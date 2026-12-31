<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/modules.md -->
# Wave W8 Parity Ledger - NemoChonk (`models/nemochonk/`)

- **Wave:** W8 (Track F - NemoChonk plug-in model module + real-GGUF executor)
- **Target Model:** NemoChonk-Nano-95B-A7B-Preview (`nemochonk`, Mistral 5 Nano hybrid GDP + NoPE DSA + 3-stream wide residual + latent MXFP4 MoE + MTP)
- **Module:** `models/nemochonk/` (`manifest.json`, `src/config.h`, `src/tensor_map.h`, `src/module.cpp`)
- **Executors & Kernels:** `maya-core/src/exec/{cpu_model,gpu_model}.cpp`, `maya-core/gpu/{q4a_nc.h,q4k_w8.h,q4g_w567.cu}`
- **CPU Reference & Parity Test:** `tests/maya-core/test_w8_nemochonk_cpu.cpp`
- **Formula Parity Note:** All reference helpers, `cpu_model::forward_nc_real`, `gpu_model::forward_nc_real`, and all 14 `q4k_nc_*` device kernels in `q4k_w8.h` have been aligned to shipping `src/nemochonk/{nc_ref,nc_model}.cpp` (all-`S` wide-residual init, per-stream sigmoid read, `1 - max_forget * sigmoid(-ret)` / `2 * sigmoid(write)` write, `(max(0, c * tanh(x / c)))^2` squared-ReLU clamp, raw GGUF `[head][hh][sub]` GDP layout, `1e-6` L2 norm + `1 / sqrt(qk_head_dim)` Q scale, per-head `group_size = v_head_dim` RMSNorm after `y * silu(gate)`, pre-attention `shortcut_moe_pos1` read, post-accumulation `routed_expert_norm`, DSA `1 / (sqrt(ID) * sqrt(IH))` indexer scale, and `"score"` vs `"logit"` `router_bias_space`).

## 1. Real GGUF Tensor-Name & Metadata Map

Verified directly against `NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001..00002.gguf` (1,251 tensors across 2 shards, 0 unmapped):

| Group | Real GGUF Names | Notes |
|---|---|---|
| Global (4) | `tok_embeddings.weight`, `norm.weight`, `output.weight`, `wide_residual_readout.read_logit` | `n_vocab = 262144`, `n_embd = 3072`, 3-stream wide residual readout |
| Wide Residual | `layers.<L>.{attention,ffn}_connection.{reader.read_logit,writer.discount.retention_logit,writer.write_logit}` | 3-stream discounted wide residual (`num_residuals = 3`, `max_forget = 0.1`, per-stream sigmoid read, `2 * sigmoid` write) |
| GDP Linear Attention (`M`, 32 layers) | `layers.<L>.attention.{wq,wk,wv,q_conv1d,k_conv1d,v_conv1d,w_decay,w_beta,decay.A_log,decay.dt_bias,wo_gate,o_norm,wo}.weight` | `n_qk_heads = 24`, `qk_head_dim = 128`, `n_v_heads = 24`, `v_head_dim = 64`, `num_householder = 3`, `conv_kernel_size = 4`, raw `[head][hh][sub]` layout, per-head gated RMSNorm (`norm_before_gate = false`) |
| NoPE DSA Attention (`*`, 8 layers) | `layers.<L>.attention.{wq,wk,wv,wo}{.weight,.qscale_weight}`, `attention.indexer.{q_input_norm,k_norm}.{weight,bias}`, `wq_b{.weight,.qscale_weight}`, `wk.weight`, `weights_proj.weight` | `n_head = 16`, `n_kv_head = 1`, `head_dim = 256`, NoPE, 4-head DSA indexer (`head_dim = 128`, `topk = 2048`, `idx_scale = 1 / (sqrt(ID) * sqrt(IH))`) |
| Dense FFN (`-`, 4 layers) | `layers.<L>.ffn_norm.weight`, `ffn.ffn.{w1,w2}{.weight,.qscale_weight}` | `hidden_dim = 12288`, squared-ReLU with soft tanh pre-clamp (`scale = 16.0`, asymptote `256.0`) |
| Paired Latent MXFP4 MoE (`M`/`*` before `E`, 28 layers) | `layers.<L>.{gate.weight,router_biases,routed_expert_down_proj.weight,routed_expert_norm.weight,routed_expert_up_proj.weight,experts.{w1,w2}.weight,shared_experts.{w1,w2}{.weight,.qscale_weight},shortcut_moe_pre_norm.weight,shortcut_moe_reader.read_logit}` | `512` routed experts (top-10, `NORMALIZED_SIGMOID`, `routed_scale = 3.16`, `"score"`/`"logit"` bias space), latent dim `768`, hidden dim `4096`, pre-attention `shortcut_moe_pos1`, post-accumulation `routed_expert_norm`, MXFP4 packed experts + 1 shared expert |
| MTP Layer (`mtp_*`, 35 tensors) | `mtp_linear{.weight,.qscale_weight}`, `mtp_norm{,_e,_h}.weight`, `mtp_layers.0.{attention.*,experts.*,shared_experts.*,gate.weight,router_biases,routed_expert_*,shortcut_moe_pre_norm.weight}` | 1-layer DSA + latent MXFP4 MoE MTP drafter (`depth = 3`) |

## 2. Capability & Parity Verification Ledger

| Item | Legacy Feature (`maya-nemochonk`) | Maya-Core Replacement | CPU & Emulated-Kernel Status | Live GPU & Real-95B Cross-Engine Gate |
|---|---|---|---|---|
| Hybrid Layer Pattern (`M/*/-/E`) | `hybrid_layer_pattern` dispatch (72 layers) | `maya::nemochonk::real_config` + `cpu_model`/`gpu_model` real-GGUF executor | **Verified (CPU)** (`q4_w8_nemochonk_cpu_test`, `cpu_model::forward_nc_real` vs independent ground truth) | **Pending** live CUDA `sm_70` / `sm_86` / `sm_120` + HIP run |
| 3-Stream Wide Residual | All-`S` init, sigmoid read, `1 - max_forget * sigmoid(-ret)` + `2 * sigmoid(write)` | `q4k_nc_wide_{init,read,write}` (`q4a_nc` / `nc_ext`) | **Verified (CPU + EMU)** (`cpu_model` + `q4k_w8.h` kernels vs `nc_ref.cpp`/`nc_model.cpp` math) | **Pending** live CUDA/HIP G5 spill/ULEA re-check |
| GDP (3-Householder Linear Attn) | `[head][hh][sub]` layout, `1e-6` L2 + `1/sqrt(128)` Q scale, per-head `o_norm(y * silu(gate))` | `q4k_nc_gdp_conv_silu`, `q4k_nc_l2_head_norm`, `q4k_nc_gdp_step`, `q4k_nc_rms_mul_silu` | **Verified (CPU + EMU)** (`cpu_model` + `q4k_w8.h` kernels vs `nc_ref.cpp`/`nc_model.cpp` math) | **Pending** live CUDA/HIP G5 spill/ULEA re-check |
| NoPE + 4-Head DSA | NoPE MQA + 4-head sparse indexer (`idx_scale`, `dsa_norm_eps`, NaN-safe top-K) | `q4k_nc_dsa_{kv_append,score,topk,attn}` + `MAYA_NORM_LAYER` | **Verified (CPU + EMU)** (dense & sparse top-K + NaN guards; F16/FP8 KV & parallel top-K tracked as follow-up) | **Pending** live CUDA/HIP + long-context top-K optimization |
| Latent MXFP4 MoE + Squared ReLU | Pre-attn shortcut, post-accum `routed_expert_norm`, `"score"`/`"logit"` bias space, `(max(0, c*tanh(x/c)))^2` | `q4k_nc_sq_relu_clamp`, `q4k_nc_moe_{route,accum_add}`, native `T_MXFP4` GEMV/GEMM | **Verified (CPU + EMU)** (including `top_k > 16` and NaN guards; batched GPU MoE launch tracked as follow-up) | **Pending** live CUDA/HIP + direct logit comparison against `maya-nemochonk` on real 95B MXFP4 GGUF |
| Intel Arc SYCL Backend | `nc_ext` device ops | `maya-core/sycl/q4s_backend.cpp` | **Gated / Deferred** (`nc_ext` throws `"nc_ext is not implemented by this backend"`) | **Deferred** to Intel Arc SYCL W8 pass |
| MTP Drafter | 1-layer MTP (`depth = 3`) | Optional `mtp_*` tensor map + `cap_mtp` | **Binding verified (CPU)** (`q4_w8_nemochonk_cpu_test`) | **Deferred** (speculative MTP GPU execution follow-up) |

## 3. Pending Live GPU & Real-95B Cross-Engine Verification

The following gates are **NOT yet run** after the math-parity rework and remain required before claiming production 95B parity:

1. **Direct cross-engine logit parity against shipping `maya-nemochonk` (`src/nemochonk/`):** run both `maya-core` (`cpu_model` + `gpu_model`) and `maya-nemochonk` on the real 58 GB 2-shard `NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4` GGUF and verify top-1 token and logit tolerance match across prefill and decode.
2. **Multi-vendor live GPU execution & G5 audit:** build and run `maya_test_e2e_gpu --only nemochonk` + `contract_audit.py` / `scan_ulea.py` on CUDA (`sm_70` Volta, `sm_86`, `sm_120`) and AMD ROCm HIP once a free GPU slot is available.
3. **Performance follow-ups (tracked, not correctness blockers):** parallel `q4k_nc_dsa_topk` (replacing `O(K * n_kv)` + thread-0 insertion sort for `n_kv > 2048`), FP8/F16 DSA KV cache storage, batched GPU MoE expert dispatch (eliminating per-layer sync + 10 individual GEMV launches), and Intel Arc SYCL `nc_ext` implementation.
