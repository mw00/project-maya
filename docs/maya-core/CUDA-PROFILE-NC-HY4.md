<!-- Spec: docs/maya-core/spec/contract-gates.md -->
# CUDA Graph & Kernel Profiling Report: `nemochonk` & `hy4` (Ampere `sm_86` vs Blackwell `sm_120`)

**Date:** 2026-12-24
**Base Commit:** `maya-core` @ `73db8e8c` (W3.1a + W3.1b)
**Toolkit:** CUDA 13.4 (`nvcc`, `nsys`)
**Hardware:**
- **Ampere (`sm_86`):** NVIDIA GeForce RTX 3090 (24 GB GDDR6X, ~936 GB/s)
- **Blackwell (`sm_120`):** NVIDIA GeForce RTX 5060 Ti (16 GB GDDR7, ~448 GB/s)

---

## 1. Benchmark Tool & Reproducibility

Standalone CUDA benchmark executable: `q4_test_nc_hy4_bench` ([tests/maya-core/cuda_nc_hy4_bench.cpp](../../tests/maya-core/cuda_nc_hy4_bench.cpp)).

```bash
cmake --build build-cuda-pack --target q4_test_nc_hy4_bench -j$(nproc)
./build-cuda-pack/q4_test_nc_hy4_bench \
  --real-nemochonk /home/ubuntu/models/NemoChonk-Nano-95B-A7B-Preview/Maya-L/NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf \
  --max-layers 6 --decode-steps 16
```

Each run performs a cold `ExpertPool` reset (`reset_expert_pool_cold()`) before comparing Eager (`graph=OFF`) vs `StepGraph` (`graph=ON`), asserts exact greedy token parity (`graph=ON == graph=OFF`), `side_table_ram_bytes == 0`, and `global_live_allocs() == 0`.

---

## 2. Real 95B `NemoChonk-Nano-95B-A7B-Preview` (`Maya-L` MXFP4, `L=6`, 16-tok prefill + 16 decode steps)

| Device | Arch | Prefill16 (ms) | Prefill16 (tok/s) | Decode Eager (ms/tok) | Decode Eager (tok/s) | Decode Graph (ms/tok) | Decode Graph (tok/s) | Graph Speedup | Saved / tok | Captures / Replays | ExpertPool Slots | Greedy Match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| RTX 3090 | `sm_86` | 1709.59 | 9.36 | 3.569 | 280.19 | 3.530 | 283.29 | 1.011x | 39.1 us | 1 / 18 | 512 | YES |
| RTX 5060 Ti | `sm_120` | 1474.07 | 10.85 | 6.578 | 152.03 | 6.549 | 152.70 | 1.004x | 28.9 us | 1 / 18 | 512 | YES |

- Both cards achieve `side_table_ram_bytes == 0`, `0` GPU allocation leaks, and exact greedy token parity between eager and CUDA-graph decode.
- Extrapolating the 6-layer graph launch savings (`28.9-39.1 us/tok`) across a full 40-layer trunk saves **~200-260 us/tok** in CPU launch overhead per token.

---

## 3. Top-10 Slowest CUDA Kernels (`nsys profile --trace=cuda --stats=true`)

### Ampere - RTX 3090 (`sm_86`)

| Rank | Time % | Total (ms) | Calls | Med (us) | Max (us) | Kernel |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 37.4% | 45.53 | 218 | 35.3 | 1815.7 | `q4k_dec_bf16_v2_entry<256, 1, 1>` |
| 2 | 29.3% | 35.68 | 74 | 270.3 | 1706.3 | `q4k_gemm_entry<256, 30>` (BF16 prefill GEMM) |
| 3 | 10.4% | 12.62 | 20 | 291.3 | 3790.0 | `q4k_nc_moe_w2_accum_entry<256, 39>` (MXFP4 MoE W2) |
| 4 | 6.9% | 8.35 | 60 | 23.6 | 1235.5 | `q4k_nc_gdp_step_entry<128>` |
| 5 | 6.6% | 7.98 | 126 | 40.1 | 120.3 | `q4k_dec_bf16_v2_multi_entry<256, 1, 1>` |
| 6 | 5.2% | 6.27 | 20 | 127.3 | 2043.1 | `q4k_nc_moe_w1_sqrelu_entry<256, 39>` (MXFP4 MoE W1) |
| 7 | 0.7% | 0.90 | 20 | 46.1 | 62.7 | `q4k_nc_dsa_attn_entry<128>` |
| 8 | 0.7% | 0.79 | 180 | 3.5 | 12.1 | `q4k_nc_gdp_conv_silu_entry<256>` |
| 9 | 0.5% | 0.64 | 200 | 3.2 | 3.5 | `q4k_norm_fast_v2_entry<256>` |
| 10 | 0.4% | 0.53 | 140 | 3.9 | 4.9 | `q4k_nc_wide_write_entry<256>` |

### Blackwell - RTX 5060 Ti (`sm_120`)

| Rank | Time % | Total (ms) | Calls | Med (us) | Max (us) | Kernel |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 47.9% | 93.50 | 218 | 61.5 | 3784.2 | `q4k_dec_bf16_v2_entry<256, 1, 1>` |
| 2 | 23.5% | 45.81 | 74 | 286.3 | 2199.6 | `q4k_gemm_entry<256, 30>` (BF16 prefill GEMM) |
| 3 | 9.4% | 18.41 | 20 | 398.3 | 5622.4 | `q4k_nc_moe_w2_accum_entry<256, 39>` (MXFP4 MoE W2) |
| 4 | 8.2% | 15.97 | 126 | 71.0 | 247.9 | `q4k_dec_bf16_v2_multi_entry<256, 1, 1>` |
| 5 | 4.9% | 9.64 | 20 | 195.9 | 3057.7 | `q4k_nc_moe_w1_sqrelu_entry<256, 39>` (MXFP4 MoE W1) |
| 6 | 3.7% | 7.30 | 60 | 21.8 | 1038.1 | `q4k_nc_gdp_step_entry<128>` |
| 7 | 0.5% | 0.92 | 20 | 47.0 | 64.6 | `q4k_nc_dsa_attn_entry<128>` |
| 8 | 0.3% | 0.68 | 180 | 3.1 | 10.7 | `q4k_nc_gdp_conv_silu_entry<256>` |
| 9 | 0.3% | 0.56 | 200 | 2.8 | 3.3 | `q4k_norm_fast_v2_entry<256>` |
| 10 | 0.2% | 0.42 | 140 | 2.9 | 4.0 | `q4k_nc_wide_write_entry<256>` |

---

## 4. Concrete Bottlenecks & Wave 3.2/3.3 Recommendations

1. **BF16 Prefill GEMM (`q4k_gemm_entry<256, 30>`, 23.5-29.3% of total GPU time):**
   - For `T=16` prompt prefill, BF16 dense projections currently dispatch to the scalar `q4k_gemm_entry` path instead of Tensor Core WMMA/MMA (`q4g_gemm_tc`). Routing BF16 `T >= 8` onto Ampere/Blackwell Tensor Cores is the highest-ROI prefill win for both `nemochonk` and `hy4`.
2. **BF16 `lm_head` & Large Dense Decode (`q4k_dec_bf16_v2_entry`, 37.4-47.9% of total GPU time):**
   - Strictly memory-bandwidth bound (`1.82 ms` on 936 GB/s RTX 3090 vs `3.78 ms` on 448 GB/s RTX 5060 Ti = `2.08x`, matching the `2.09x` DRAM bandwidth ratio). Keeping `lm_head` quantized (e.g. `Q6_K` / `Q8_0`) or skipping full-vocab decode via speculative verification (`MTP` depth=3 on `nemochonk`, `DFly2` on `hy4`) directly amortizes this cost across multiple tokens.
3. **MXFP4 MoE W1/W2 (`q4k_nc_moe_w2_accum` + `q4k_nc_moe_w1_sqrelu`, 14.3-15.6% total):**
   - Already fused into 2 kernels per MoE layer (`291 + 127 = 418 us` on `sm_86`, `398 + 196 = 594 us` on `sm_120`). Vectorizing MXFP4 scale+nibble loads and batching multi-token verify (`T=4`) into Tensor-Core-friendly tiles will unlock `MTP` depth=3 speedup on Blackwell (`sm_120`).
4. **Device Argmax (`q4g_argmax_p1` + `q4g_argmax_p2`, <0.1% total, ~6-7.6 us/tok):**
   - Overhead is negligible; `4 B` D2H transfer eliminates full-vocab D2H stalls on both architectures.
5. **Compute-bound recurrence (`q4k_nc_gdp_step_entry`):**
   - Blackwell (`sm_120`) outperforms Ampere (`sm_86`) in median latency (`21.8 us` vs `23.6 us`) despite half the DRAM bandwidth, confirming recurrence kernels are compute/register-latency bound rather than bandwidth bound.
