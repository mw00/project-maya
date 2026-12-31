<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/modules.md -->
# Wave W5 Parity Ledger - MiniMax-M3.1-Flash (`models/mm3/`)

- **Wave:** W5 (`PLAN.md` §5.2)
- **Target Model:** MiniMax-M3.1-Flash (`minimax-m3` / `minimax_m3`, EXL3 + Maya GGUF XS/S/M/L)
- **Module:** `models/mm3/` (`manifest.json`, `src/config.h`, `src/tensor_map.h`, `src/module.cpp`)
- **CPU Reference Test:** `tests/maya-core/test_w5_mm3_cpu.cpp`

## 1. Real GGUF Tensor-Name & Metadata Map

Aligned with `docs/PORT-MINIMAX-METAL.md` and `minimax-m3.*` GGUF metadata:

| Group | Real GGUF Names | Notes |
|---|---|---|
| Global | `token_embd.weight`, `output_norm.weight`, `output.weight` | Gemma RMSNorm final norm |
| Norms & Attention | `blk.<L>.attn_norm.weight`, `ffn_norm.weight`, `attn_q.weight`, `attn_k.weight`, `attn_v.weight`, `attn_output.weight`, `attn_q_norm.weight`, `attn_k_norm.weight` | Gemma RMSNorm + partial RoPE (`n_rot <= head_dim`) |
| 4-Head MSA Indexer | `blk.<L>.indexer.q_proj.weight` (alias `attn_indexer_q.weight`), `indexer.k_proj.weight` (alias `attn_indexer_k.weight`) | 4-head block-sparse indexer (`block_size=128`); optional on dense lead layers when held in `-maya-indexers.bin` |
| Dense Lead FFN | `blk.<L>.ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight` | Layers `< leading_dense_block_count`; SwiGLU-OAI activation |
| MoE & Shared Expert | `blk.<L>.ffn_gate_inp.weight`, `exp_probs_b.bias`, `ffn_gate_up_exps.weight` (or split `ffn_gate_exps` + `ffn_up_exps`), `ffn_down_exps.weight`, `ffn_{gate,up,down}_shexp.weight` | Sigmoid router + selection bias + SwiGLU-OAI (`alpha=1.702`, `beta=1.0`, clamp `[-7, 7]`) |

## 2. Capability & Optimization Parity Ledger

| Checklist / Wave Item | Legacy Feature (`maya-mm3`) | Maya-Core Replacement | CPU Reference Status | GPU Parity Bar (Next Phase) |
|---|---|---|---|---|
| W5 MSA Block-Sparse (`3.2`) | `mm3_kernels.cu` MSA + 4-head block indexer | `maya_core_ref_msa` + `MAYA_MSA` descriptor + 4-head query reduction | **Verified** (`test_w5_mm3_cpu`, block pruning verified over 13 tokens) | CUDA/HIP/SYCL fused MSA + block selector |
| W5 Norms, RoPE, Epilogue | Gemma RMSNorm, partial RoPE, SwiGLU-OAI | `MAYA_NORM_GEMMA_RMS`, `MAYA_ROPE_PARTIAL`, `MAYA_EPI_SWIGLU_OAI` | **Verified** (`test_w5_mm3_cpu`) | Bit-exact GPU epilogue parity |
| W5 Hadamard FP4 KV (`5.1`, `5.2`) | `--kv-cache fp4 --kv-rot` + pinned-RAM streaming | `MAYA_KV_FP4_HADAMARD` + `maya::kv::Store` ring eviction & spill | **Verified** (`test_w5_mm3_cpu`, ring evictions & spill tested) | GPU Walsh-Hadamard + FP4 KV streaming |
| W5 Own EXL3 + MXFP8 (`1.1`, `4.2`) | Legacy EXL3 + MXFP8 DSpark weights | Clean `maya::quantreg::exl3` + `maya::quantreg::mxfp8` registry & codecs | **Verified** (`test_w5_mm3_cpu`, pack/decode/GEMV verified) | GPU/SYCL/CPU fast EXL3 & MXFP8 kernels |
| W5 DSpark MXFP8 Drafter (`4.1`) | `mm3_dspark.cu` | `maya::draft::Drafter` (`maya::draft::dspark`) + `make_dspark_mxfp8_config` | **Verified** (`test_w5_mm3_cpu`) | GPU verify-window parity with `--parallel` |
| W5 3+ GPU Decode Pipeline (`6.5`) | `mm3_model.cu` pipelined multi-GPU decode | `maya::multigpu::plan_token_pipeline` hook (`make_decode_pipeline`, >=3 GPUs) | **Verified** (`test_w5_mm3_cpu`, rejects <3 GPUs) | 3x V100 CUDA pipeline latency check |
| W5 On-Demand Vision (`10.8`, `R3`) | `mm3_vision.cu` (resident in legacy engine) | Clean `maya::vision::VisionRuntime` (`VLEND`/`VRECLAIM` on demand) | **Verified** (`test_w5_mm3_cpu`) | GPU on-demand vision lending |
| W5 Legacy Compatibility | Existing 4-layer recipe contract | Dual-mode `models/mm3/src/module.cpp` (recipe + real GGUF) | **Verified** (`test_model_modules`, `test_e2e_cpu`) | Preserved |
