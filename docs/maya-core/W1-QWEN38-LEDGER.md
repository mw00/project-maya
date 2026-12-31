<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/modules.md -->

# Wave W1 Parity Ledger - Qwen-3.8-Flash-Next (`models/qwen38/`)

- **Reference legacy path:** `maya` (`src/program/generate.cpp` + `src/core/{layer,session,mtp}.cpp` + `src/ngram/ple_reader.cpp`, `--pack --native` `qwen4exp` path)
- **Target module:** `models/qwen38/` (`maya-model-qwen38`, ABI v1.0)
- **Plan reference:** Engine Overhaul Plan §5.2 Wave W1
- **Current stage:** CPU Reference Execution, Real-GGUF Tensor Map & Direct-I/O PLE Verification

---

## 1. Architecture & Real GGUF Contract

- **GGUF Architecture & Discrimination:** Accepts `"qwen38"` (recipe/native id, score 10) and `"qwen4exp"` when `qwen4exp.expert_count == 512` (score 20; declines 256-expert Qwen4-35B-A3B files with score 0).
- **Scale:** Up to 48 trunk layers (hybrid recurrent + attention layers), **512 routed experts per MoE layer (top-10 active)** + gated shared expert, large external/shard-3 PLE n-gram side table (e.g., 28.8 GB IQ4_NL on SSD), MTP NextN block (`blk.48` or standalone `mtp-*.gguf`), and Qwen3-VL `mmproj` vision tower.
- **Dual-Mode Binding:** `models/qwen38/src/tensor_map.h` resolves real GGUF tensor layouts (`blk.<i>.attn_norm.weight`, `blk.<i>.ffn_gate_inp.weight`, 3D `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` or fused `ffn_gate_up_exps`, 3-tensor shared experts, PLE projections) while preserving compatibility with the 4-layer structural recipe fixture.

### Real GGUF Tensor-Name Map

| Scope | Real GGUF Tensor Name(s) | Fallback / Recipe Name | Shape (ggml order) | Role / Notes |
|---|---|---|---|---|
| Global | `token_embd.weight` | `token_embd.weight` | `[E, V]` | Token embedding table |
| Global | `output_norm.weight` | `output_norm.weight` | `[E]` | Final RMSNorm |
| Global | `output.weight` | `output.weight` | `[E, V]` | Output LM head (optional; ties to `token_embd`) |
| Side Table | `per_layer_token_embd.weight` / external PLE file | `maya::side::Reader` | `[rows, E]` on SSD | Direct-I/O only; `side_table_ram_bytes = 0` (`R2`) |
| Layer Norm | `blk.<i>.attn_norm.weight` | `blk.<i>.norm.weight` | `[E]` | Pre-mixer RMSNorm |
| Layer Norm | `blk.<i>.ffn_norm.weight` | *(optional)* | `[E]` | Pre-FFN RMSNorm |
| HC (optional) | `blk.<i>.hc_attn_norm.weight`, `blk.<i>.hc_mix.weight` | `hc_norm.weight` | `[E, HC]`, `[HC, HC]` | 4-stream hyper-connection weights |
| PLE Layer | `blk.<i>.ple_key.weight`, `blk.<i>.ple_value.weight` | same | `[E, E]` | Side-table key/value projections |
| Recurrent | `blk.<i>.attn_{q,k,v}.weight`, `ssm_{alpha,beta,conv1d,norm,out}`, optional `attn_gate` | `kda_*.weight` | `[E, E]`, `[E, H]`, `[3E, 4]`, `[HD]` | Recurrent linear-attention mixer |
| Attention | `blk.<i>.attn_{q,k,v,output}.weight`, `attn_{q,k}_norm.weight` | `gqa_*.weight` | `[E, E]`, `[HD]` | GQA / QSA attention mixer |
| MoE Router | `blk.<i>.ffn_gate_inp.weight`, optional `exp_probs_b.bias` | `moe_router.weight` | `[E, 512]`, `[512]` | 512-expert router logits + optional bias |
| MoE Experts | `blk.<i>.ffn_gate_exps.weight` + `ffn_up_exps.weight` (or fused `ffn_gate_up_exps.weight`), `ffn_down_exps.weight` | `moe_gate_up` / `moe_down` | `[E, FF, 512]`, `[FF, E, 512]` | Supports Q5_0/Q8_0/IQ*/F16/BF16/F32 |
| Shared Expert | `blk.<i>.ffn_{gate,up,down}_shexp.weight`, optional `ffn_gate_inp_shexp.weight` | `moe_shared.weight` | `[E, NS]`, `[NS, E]`, `[E]` | Gated shared expert FFN |
| Drafter | `blk.<N>.nextn.eh_proj.weight` (hooked via `module->drafter`) | `drafter_proj.weight` | `[E, E]` | MTP NextN tap & projection |
| Vision | `v.patch_embd.weight` / `mm.*` (hooked via `module->vision`) | `vision_proj.weight` | `patch=14, merge=2` | Qwen3-VL tower on CPU runtime (GPU lending at W2) |

---

## 2. Optimisation & Checklist Parity Map (by C IDs)

| C ID | Legacy `maya` (Qwen3.8) Capability | Maya-Core Replacement | Status |
|---|---|---|---|
| `1.1` | Native expert kernels (incl. Q5_0 down fix) | `maya-core` unified 25-type quant registry + CPU/GPU/SYCL decoders | CPU ref verified; GPU parity pending hardware wave |
| `1.7` / `1.8` | Deterministic `--repeatable` exact checks | `cpu_model` FP32/double deterministic reference + core exact mode | CPU verified (`test_w1_qwen38_cpu`) |
| `2.1` / `2.2` / `R1` | Static/basic expert placement | Core 3-tier VRAM/RAM/SSD + live hot-expert swap (`q4_dev_tiers`) | Core ready (gain over legacy) |
| `2.8` / `R2` | `src/ngram/ple_reader.cpp` direct NVMe PLE | `maya::side::Reader` (`O_DIRECT` + bounded LRU cache) + `cost_override` (`side_table_ram_bytes == 0`) | **CPU & direct-I/O verified** (`test_w1_qwen38_cpu`) |
| `4.1` / `4.3` | `src/core/mtp.cpp` + suffix lookup | Core `maya::draft::Drafter` + `module->drafter` MTP hook (`room_invariant = 1`) | Hook wired; GPU verify-window parity pending |
| `5.1` | `kv_q4.cu` / `kv_q8.cu` (`fp16`/`int8`/`k8v4`/`q4_0`) | Core `maya::kv::Store` (`F16`/`Q8`/`FP8`/`FP4`); `k8v4`/`q4_0` added only if measured faster | Core Q8/F16/FP8/FP4 ready; GPU measurement pending |
| `10.8` / `R3` | External `maya-vision` (`mtmd`) | In-engine `maya::vision::VisionRuntime` via `module->vision` (CPU at W1; GPU lending at W2) | **CPU vision hook verified** (`test_w1_qwen38_cpu`) |
| `10.11` | Single-sequence only (no `--parallel`) | Core `--parallel` multi-sequence scheduler | Core ready (gain over legacy) |
| `R11` | No Intel Arc SYCL support for Qwen3.8 | Core `maya-backend-sycl` pack | Core ready (gain over legacy) |

---

## 3. CPU Reference Verification Evidence

- **Test target:** `q4_test_w1_qwen38_cpu` (`tests/maya-core/test_w1_qwen38_cpu.cpp`)
- **Verified invariants:**
  1. `probe()` discrimination: accepts `"qwen38"` (score 10) and 512-expert `"qwen4exp"` (score 20); rejects 256-expert `"qwen4exp"` (score 0).
  2. Real-GGUF 6-layer bind & forward with **512 routed experts (`top-10`)**, Q8_0 routed gate/up + F16 routed down + 3-tensor gated shared expert.
  3. On-disk PLE direct-I/O (`maya::side::open_file(..., direct=true)` with 4-row cache cap over 64-row Q8_0 table): `rows_read > 0`, `resident_bytes <= budget_bytes`, `check().empty()`, `cost_override` enforces `side_table_ram_bytes == 0`.
  4. `prefill(4) + decode(1) + decode(1)` matches full `prefill(6)` within `< 1e-4f`; cache-clear repeat is bit-identical; zeroed PLE table produces measurable logit delta (`> 1e-4f`).
  5. `module->vision` hook drives `VisionRuntime::encode` deterministically with clean lend/reclaim.

---

## 4. Planned Retirement & Follow-Up Gates

- **Hardware parity gates still required before switching default:** NVIDIA CUDA (1-3x V100), AMD HIP (Gorgon Halo + 7900 XTX), Windows/WSL2 (NVIDIA + Arc B580) `--bench --compare` vs legacy `maya` (`>= 1.0x` speed, same tokens, ceiling % reported per layout).
- **Retirement after hardware sign-off:** Grep-verified removal of Qwen3.8-only paths in `src/core/{layer,session,mtp}.cpp` and `src/ngram/ple_reader.cpp` (only files unused by GLM; `native_*.cu` remain until W7).
- **Credits removed at W1:** None (all third-party credits still have legacy users until W7/W8).
