<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/modules.md -->
# Wave W4 Parity Ledger - Inkling 2 Mini + Small (`models/ik2/`)

- **Wave:** W4 (`PLAN.md` §5.2)
- **Target Models:** Inkling 2 Mini (26B looped, `inkling2` / `inkling2_loop`) and Inkling 2 Small (594B, `inkling2`)
- **Module:** `models/ik2/` (`manifest.json`, `src/config.h`, `src/tensor_map.h`, `src/module.cpp`)
- **CPU Reference Test:** `tests/maya-core/test_w4_ik2_cpu.cpp`

## 1. Real GGUF Tensor-Name & Metadata Map

Verified against real `Inkling-2-Mini-Maya-L-NVFP4.gguf`, `dspark-Inkling-2-Mini-Q8_0.gguf`, `mmproj-BF16.gguf`, and `docs/INKLING2.md`:

| Group | Real GGUF Names | Notes |
|---|---|---|
| Global | `token_embd.weight`, `token_embd_norm.weight`, `output_norm.weight`, `output.weight`, `output_res_query.weight` (`output_res_score`), `loop_res_query.weight`, `loop_kv_res_query.weight` | Looped queries optional when `num_loops == 1` |
| Attention & SWA | `blk.<L>.attn_norm.weight`, `attn_q.weight`, `attn_k.weight`, `attn_v.weight`, `attn_output.weight`, `attn_gate.weight`, `attn_sink_proj.weight`, `attn_rel.weight`, `attn_rel_bias.weight`, `attn_rel_clip.weight`, `attn_q_clip.weight` | No RoPE; relative bias + per-token sinks + L2 clips |
| Short Convs & Residuals | `blk.<L>.attn_k_conv.weight`, `attn_v_conv.weight`, `attn_post_conv.weight`, `ffn_post_conv.weight`, `attn_res_query.weight` (`attn_res_score`), `ffn_res_query.weight` (`ffn_res_score`); full layers add `attn_k_conv_proj.weight`, `attn_v_conv_proj.weight`, `attn_{q,k,v}_inp_norm.weight` | Dynamic conv taps on full-attention layers |
| Looped Core (Mini) | `blk.<L>.loop_{attn,k,v,mlp}_{down,forget,gain}.weight` (and `inkling2_loop` aliases `loop_{q,k,v,ffn}_ctrl_*`) | Active for `loop.core_start <= L < loop.core_end` |
| MoE Experts | `blk.<L>.ffn_norm.weight`, `ffn_gate_inp.weight`, `exp_probs_b.bias`, `ffn_gate_up_exps.weight` (or split `ffn_gate_exps` + `ffn_up_exps`), `ffn_down_exps.weight`, plus `.scale` | `.scale` mandatory beside NVFP4 (`type=40`), optional for IQ/K-quants |
| DSpark Drafter (`dflash`) | `dspark_fuse.weight`, `dspark_norm.weight`, `dspark_hidden_out.{weight,bias}`, `joint_proj.{weight,bias}`, `markov_w1.weight`, `mask_embd.weight`, `output_norm.weight`, `blk.<L>.attn_{q,k,v,k_ctx,v_ctx,output}` + norms + FFN | Also supports `mtp.safetensors` side descriptor |
| Vision Tower (`inkling2v`) | `v.class_embd`, `v.class_position_embd.weight`, `v.patch_embd.weight`, `v.position_embd.weight`, `v.pre_ln.{weight,bias}`, `v.blk.<L>.{ln1,ln2,ls1,ls2,attn_*,ffn_*}`, `mm.1.weight`, `mm.2.weight` | Clean core `VisionRuntime` + `VLEND`/`VRECLAIM` (off `mtmd`) |

## 2. Capability & Optimization Parity Ledger

| Checklist / Wave Item | Legacy Feature (`maya-ik2`) | Maya-Core Replacement | CPU Reference Status | GPU Parity Bar (Next Phase) |
|---|---|---|---|---|
| W4 Attention (`3.2`) | Sliding window + sinks + relative bias + L2 clips | `maya_core_ref_swa` + `MAYA_SWA` descriptor (`n_sinks`, `rel_bias`, `l2_clip`, `MAYA_ROPE_NONE`) | **Verified** (`test_w4_ik2_cpu`) | CUDA (`sm_70`-`sm_120`), HIP RDNA3/4, SYCL Arc B580 |
| W4 KV Format (`5.1`) | `IK2_KV=fp8\|f16` | `MAYA_KV_FP8` / `MAYA_KV_F16` + `maya::kv::Store` ring + spill | **Verified** (`test_w4_ik2_cpu`) | GPU FP8 KV decode parity vs `f16` |
| W4 Multi-GPU EP (`6.1`, `6.2`) | `IK2_EP=1` expert parallel across 1-8 GPUs | `maya::multigpu::plan_expert_parallel` hook (`make_ep_plan`) | **Verified** (`test_w4_ik2_cpu`) | Multi-GPU CUDA/HIP EP scaling |
| W4 Quant Formats (`1.1`, `1.5`) | NVFP4 + IQ1_S..IQ4_XS + per-expert `.scale` | `maya::quantreg` (`nvfp4`, `iq*`) + mandatory NVFP4 `.scale` bind check | **Verified** (`test_w4_ik2_cpu`) | RDNA3/4 & Hopper fast NVFP4/IQ kernels |
| W4 DSpark Drafter (`4.1`, `4.3`) | `ik2_draft.cu` (`dflash` GGUF / `mtp.safetensors`) | `maya::draft::Drafter` (`maya::draft::dspark`) + `dspark_spec` tensor map | **Verified** (`test_w4_ik2_cpu`) | GPU verify-window parity (drafting on == off) |
| W4 Vision Tower (`10.8`, `R3`) | External `maya-vision` + `inkling2v_patch.py` | Clean `maya::vision::VisionRuntime` (`inkling2v` shape + `VLEND`/`VRECLAIM`) | **Verified** (`test_w4_ik2_cpu`) | GPU on-demand vision lending |
| W4 Looped Visits (Mini) | 24-layer weights -> 48 visits with per-visit KV | `real_config::total_visits()` + per-visit KV store & loop controllers | **Verified** (`test_w4_ik2_cpu`) | Resident Mini `--parallel` parity |
| W4 Legacy Compatibility | Existing 4-layer recipe contract | Dual-mode `models/ik2/src/module.cpp` (recipe + real GGUF) | **Verified** (`test_model_modules`, `test_e2e_cpu`) | Preserved |
