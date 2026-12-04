# Project Maya - qwen4moe: GPU design (CUDA, HIP, SYCL)

The design every GPU kernel of maya-qwen4moe follows: the backends, every kernel with its signature, launch shape,
numerics, CPU reference and tolerance, the portability rules, multi-GPU, testing without a GPU, and the split of the
work into packages that agents can write in parallel. It is the detail behind step 4 of `docs/QWEN4MOE_PLAN.md`.

- Written 2026-12-04 in a workspace without a GPU. Everything marked *verified* ran here: compiles for every target
  (section 1), the CPU emulation at sub-group widths 16, 32 and 64, and SYCL on the OpenCL CPU device. Nothing has run
  on a GPU yet; that is Step 9.
- `q4_ref.cpp:NNN` is a line of `src/qwen4moe/q4_ref.cpp` (the FP32 CPU reference, 2374 lines at snapshot `650a5d8`).
  Dump names (`"hc_mixed"`, ...) are the names it passes to its dump callback (`ref_engine::set_dump`,
  `q4_ref.cpp:2370`); parity tests read them. Appendix A indexes every operation.
- Files that exist today: `src/qwen4moe/gpu/q4_gpu.h` (portability layer), `src/qwen4moe/gpu/q4_gpu_emu.h` (CPU
  emulation), `src/qwen4moe/sycl/q4_sycl.h` (SYCL half of the layer), `tools/qwen4/gpu_toolchains.sh`,
  `tools/qwen4/gpu_compile_check.sh`. Everything else named here is to be written (section 8).

## 0. Decisions

| # | Decision | Where |
| --- | --- | --- |
| D1 | One source per kernel body, written against `q4_gpu.h`; it compiles as CUDA, as HIP, as SYCL (included from a `sycl/*.cpp` launcher) and as plain C++ (the emulation). Vendor fast paths (MMA, WMMA, MFMA, XMX, dp4a) are extra bodies in vendor files, each checked against the canonical body. | 5 |
| D2 | A *canonical* path for every kernel: FP32 activations, explicit FMAs only, the 16-lane reduction orders of 5.3, our own `exp`/`log1p` (5.4), correctly rounded divide and sqrt. It gives the same bits on CUDA, HIP wave32 and wave64, SYCL sub-groups 16 and 32, the emulation and the CPU lane. `--repeatable` uses only canonical paths. | 5.3, 5.4 |
| D3 | Weights stay in their GGUF blocks on the device: uploaded byte for byte from the mapped file, decoded in registers by our own decoders, bit-exact with `q4::dequantize_row`. No repacking on the canonical path. | 3.3, 4.1 |
| D4 | Type order: Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, BF16, F16, F32, MXFP4; then Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_NL, F8_E4M3 (with its scale), NVFP4. Anything else is refused at load, naming the tensor and the type. | 3.4 |
| D5 | Residual FP32 `[T][hc][n_embd]` as in the reference. KV cache F16 by default, Q8_0 and F32 (parity tests) as options; pooled indexer keys and recurrent states FP32. | 3.5 to 3.7 |
| D6 | The host does tokens, sampling, the PLE hash, the RoPE cos/sin rows and the cell bookkeeping; the device does the rest. Per step: one host-to-device copy (the step record), one device-to-host copy (the logits rows). | 3.8 |
| D7 | Decode steps are captured as CUDA/HIP graphs; SYCL uses an in-order queue first, the graph extension later. | 6.3 |
| D8 | Multi-GPU: split by layers first, expert parallel later. Expert tiers: VRAM, RAM (computed by the CPU lane in the canonical arithmetic), SSD (streamed). | 6.1, 6.2 |
| D9 | MTP drafting runs on the device, with the draft token picked on the device; verification is an `append` with logits for every input. | 6.4 |
| D10 | Tests without a GPU: the compile gate (every target, warnings as errors), kernel tests under the emulation at widths 16, 32 and 64 (bitwise against the CPU canonical code, by tolerance against the reference), the same bodies under SYCL on the OpenCL CPU device. | 7 |

## 1. Toolchains and the compile gate

### 1.1 `tools/qwen4/gpu_toolchains.sh PREFIX`

Installs, without root and without touching the system, everything under `PREFIX` (default `./.q4-toolchains`). The
prefix is added to nothing (not to `PATH`, a shell profile or the repository): `source PREFIX/env.sh` sets the
variables for one shell. Idempotent: a part is skipped when its stamp (`PREFIX/<part>/.q4-ok`) records the same
versions and its compiler still runs.

| Part | Source | Compiles | Size |
| --- | --- | --- | --- |
| `cuda13/` | PyPI `nvidia-cuda-nvcc` 13.5.37 (with nvvm, crt, runtime) and `nvidia-cuda-cccl` 13.3.5.0.6 | sm_75 to sm_121 (no sm_70 in CUDA 13) | 347 MB |
| `cuda12/` | PyPI `nvidia-cuda-nvcc-cu12` 12.0.x (ptxas, libdevice, headers) plus the driver programs (nvcc, cicc, cudafe++, fatbinary, nvlink) from Ubuntu's `nvidia-cuda-toolkit` 12.0.140 and `nv/target` from `libcu++-dev`: no Linux cu12 wheel carries the nvcc driver | sm_60 to sm_90 | 111 MB |
| `gcc12/` | Ubuntu `g++-12`, unpacked when the system has none (nvcc 12.0 refuses gcc 13) | host compiler of `cuda12` | 174 MB |
| `rocm/` | Ubuntu noble's HIP 5.7.1: hipcc, clang 17, lld 17, `libamdhip64-dev`, `rocm-device-libs-17`, unpacked from the .debs | gfx906, gfx90a, gfx942, gfx1030, gfx1100 to gfx1102, gfx1150, gfx1151 | 391 MB |
| `rocm/gfx12-bitcode/` | the system's clang 18 with the HIP 5.7 headers, the device libraries and ISA-version stubs | gfx1200, gfx1201 (compile-only stand-in; real RDNA4 builds need ROCm 6.3 or newer) | (in rocm) |

Verified: a fresh install took 38.8 s, a second run 3.96 s (every part skipped). `env.sh` exports `Q4_CUDA13_HOME`,
`Q4_CUDA12_HOME`, `Q4_CUDA12_CCBIN`, `Q4_ROCM_HOME`, `Q4_ROCM_CLANG`, `Q4_ROCM_DEVICE_LIBS`, `Q4_GFX12_CLANG`,
`Q4_GFX12_BITCODE` and `HIP_PATH`. The SYCL compilers come from the SYCL role's `tools/qwen4/sycl_toolchain.sh PREFIX`
(icpx 2026.2.0, ocloc 24.52, AdaptiveCpp 25.10, all from conda-forge; `PREFIX/sycl_env.sh`); the two scripts can
share one prefix.

### 1.2 `tools/qwen4/gpu_compile_check.sh`

Compiles, links nothing, runs nothing; needs no GPU. Every `src/qwen4moe/gpu/*.cu` becomes an object file, every
`src/qwen4moe/gpu/*.h` is compiled on its own (a one-line file that includes it), and every `src/qwen4moe/sycl/*.cpp`
and `*.h` is compiled with icpx:

| Toolchain | Targets | Command (abridged) |
| --- | --- | --- |
| `cuda12` | sm_70 sm_75 sm_80 sm_86 sm_89 sm_90 (sm_60 sm_61 on request) | `nvcc -std=c++17 -O3 --fmad=false -Werror all-warnings -Xptxas --warning-as-error -Xcompiler -Wall,-Wextra,-Werror -gencode arch=compute_XX,code=sm_XX -c` |
| `cuda13` | sm_75 sm_80 sm_86 sm_89 sm_90 sm_120 (sm_100 on request) | the same |
| `hip` | gfx906 gfx90a (wave64), gfx1030 gfx1100 gfx1101 gfx1102 gfx1150 gfx1151 (wave32) | `clang++ -x hip -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror --offload-arch=...` |
| `gfx12` | gfx1200 gfx1201 | the same with the stand-in clang and bitcode |
| `sycl16`, `sycl32` | spir64, plus `intel_gpu_bmg_g21` (Arc B580) and `intel_gpu_acm_g10` (Arc A770) when ocloc is there | `icpx -fsycl -std=c++17 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -DQ4_SYCL_SG=16` (or 32); the ahead-of-time targets are linked into a shared object with `-foffload-fp32-prec-div -foffload-fp32-prec-sqrt`, since DPC++ builds device code at the link |

Options: `--toolchains PREFIX`, `--sycl PREFIX`, `--only cuda12,cuda13,hip,gfx12,sycl16,sycl32`, `--cuda-arch`,
`--hip-arch`, `--sycl-targets`, `-j N` (default 2), `-I`, `-D`, `-O`, `--keep DIR`, `--resource-usage` (registers,
LDS, spills), `--no-lint`. Exit 0 when everything compiles and the lint passes, 1 otherwise, 2 for a setup error.

The lint runs first. In `gpu/*.cu` and `gpu/*.h` (except `q4_gpu.h` and `q4_gpu_emu.h`) it rejects, outside `//`
comments: `cuda*`/`hip*` API names (use `Q4G(Name)`), `<<<`, `__shfl*`, `__ballot*`, `warpSize`, `__syncwarp`,
`#include <cuda...>`/`<hip...>`, `#pragma unroll` (use `Q4_UNROLL`), `__shared__`, `threadIdx`, `blockIdx`,
`blockDim`, `gridDim`, `__syncthreads`, and `double` (Intel Arc has no FP64; host arithmetic belongs in
`src/qwen4moe/q4_dev_*.cpp`). In `sycl/*` it rejects `dpct`, `sycl_compat`, `#include "maya/..."` and
`#pragma unroll`.

### 1.3 Verified results

| Check | Result |
| --- | --- |
| Repository headers (`q4_gpu.h`, `q4_gpu_emu.h`, `sycl/q4_sycl.h`), every toolchain | 8 compile jobs passed in 19 s (`-j2`) |
| Proof kernels (scratch: 16-lane reductions, canonical dot, ballot, F16, int8 dot, rule-breaking cases) | cuda12 sm_70..90, cuda13 sm_75..120, hip gfx906..gfx1151, gfx12 stand-in: all passed in 15 s |
| The same bodies through a SYCL launcher | sycl16 and sycl32, spir64 + bmg_g21 + acm_g10: passed (17 s with the CUDA and HIP jobs) |
| Extra CUDA targets | cuda12 sm_60 sm_61 sm_70, cuda13 sm_100 sm_120: passed in 2 s |
| Lint, negative | a file with `__shared__`, `threadIdx`, `__syncthreads`, `blockIdx` fails with those four lines, exit 1 |
| Wave size seen by the compiler | `.wavefront_size 64` for gfx906 and gfx90a, 32 for gfx1030 to gfx1201; `ds_bpermute` count 18 (wave64) and 15 (wave32) in the same body |
| One body, every width, same bits (5.3) | emulation W=16, 32, 64: block-sum hash `de2c7bcbd0cb46ae`, dot hash `7782928a0b6a8054`, 0 of 64 results differ from the scalar canonical code (157.5, 187.5, 208.4 ms) |
| The same under SYCL (icpx 2026.2, OpenCL CPU device) | sub-group 16 and 32: probe reports width 16/32 and consecutive lanes; the same two hashes, 0 differ (0.8 ms, 1.1 ms); the AOT binary (spir64 + bmg_g21 + acm_g10, 7.1 s / 6.3 s to build) runs on the CPU device |
| Emulation under sanitizers | ASan (threads mode) W=16: pass, 10.2 s; TSan W=32: pass, 16.3 s, and it reports the planted shared-memory race of rule case 3 (exit 66) |
| Emulation rule checks, W=16/32/64 | a lane leaving while its warp shuffles: caught; `__syncthreads` after a thread returned: caught; planted race: 127 of 128 results differ (fibers), 71 (threads) |

### 1.4 Windows: the same sources

The kernel sources build unchanged with the Windows compilers; only the build drivers differ. Plan 4.8 puts these in
`.github/workflows/qwen4moe-windows-build.yml`.

- **CUDA: MSVC 2022 (v143) + CUDA 12.8 or 12.9** (the only 12.x line that has both sm_70 and sm_120), and CUDA 13.x
  for 75 to 120. CMake with Ninja: `enable_language(CUDA)`, `CMAKE_CUDA_ARCHITECTURES "70;75;80;86;89;90;120"`,
  `CMAKE_CUDA_RUNTIME_LIBRARY Static` (`CUDA::cudart_static`, plan section 4), `CMAKE_CUDA_FLAGS` =
  `--fmad=false -Werror all-warnings -Xcompiler=/W4,/WX,/permissive-,/utf-8,/Zc:__cplusplus`. What the sources avoid
  so that the MSVC host pass accepts them: GNU attributes and builtins outside `#if defined(__clang__) ||
  defined(__GNUC__)` (`__align__` instead of `aligned`), `long` (32-bit on Windows; use `int64_t`), VLAs, `#pragma
  unroll` (MSVC warns; `Q4_UNROLL`), POSIX headers. Commit `3f25465` already made `q4_gpu.h` pass that lint.
- **HIP SDK for Windows** (ROCm 6.x/7.x clang): `cmake -G Ninja -DCMAKE_HIP_COMPILER=%HIP_PATH%\bin\clang++.exe`,
  `enable_language(HIP)`, `CMAKE_HIP_ARCHITECTURES "gfx1030;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201"`
  (RDNA only: the SDK has no gfx9 runtime), `-ffp-contract=off -Wall -Wextra -Werror`, link `hip::host`. The build
  copies `amdhip64_7.dll`, `amd_comgr*.dll` and `rocm_kpack.dll` beside `maya-qwen4moe.exe` (plan, Step 2 Windows
  notes). HIP on Windows holds launches until the host waits: every wait polls `Q4G(EventQuery)` or
  `Q4G(StreamQuery)` at least every 1 ms (3.8) and never spins on device-written memory alone.
- **SYCL: icx** (the MSVC-style driver) `-fsycl -fsycl-targets=spir64,intel_gpu_bmg_g21`, host `/fp:precise /Qfma-
  -Wno-overriding-option`, device `/fp:precise`, link `-foffload-fp32-prec-div -foffload-fp32-prec-sqrt`
  (`tools/qwen4/SYCL_TOOLCHAIN.md`: `-fno-fast-math` and a bare `-ffp-contract=off` are ignored in cl mode). AOT
  needs `ocloc.exe` from oneAPI. The SYCL runtime DLLs (`sycl8.dll`, `ur_loader.dll`, `ur_adapter_level_zero.dll`,
  `libmmd.dll`, `svml_dispmd.dll`) go beside the exe; Level Zero comes with the Arc driver.
- The emulation is Linux/macOS only (ucontext fibers); Windows CI runs the CPU-only unit tests, not kernel tests.

### 1.5 What `cmake/qwen4moe.cmake` needs (another role's file; listed, not edited)

1. The comment on `MAYA_ENABLE_HIP` names `src/qwen4moe/gpu/q4_hip.h`; the header is `q4_gpu.h`.
2. Kernel flags: CUDA `--fmad=false -Werror all-warnings`; HIP `-ffp-contract=off`; SYCL the block of
   `tools/qwen4/SYCL_TOOLCHAIN.md` (host `-fno-fast-math -ffp-contract=off`, link `-foffload-fp32-prec-div
   -foffload-fp32-prec-sqrt`), and `Q4_SYCL_TARGETS` (default `spir64;intel_gpu_bmg_g21;intel_gpu_acm_g10`).
3. Default architectures: CUDA `70;75;80;86;89;90`, plus `100;120` when the toolkit is 12.8 or newer (and without 70
   on CUDA 13); HIP the list of 1.4 plus `gfx906;gfx90a` on Linux, filtered by what the compiler accepts.
4. Emulation tests: each `tests/qwen4moe/gpu/test_*.cpp` built three times (`-DQ4_GPU_EMU -DQ4_EMU_WARP=16/32/64`,
   `-ffp-contract=off`, linking `q4_core` only, never `q4_gpu`), registered with CTest; with `-fsanitize=address` in a
   sanitizer build. SYCL tests: each `tests/qwen4moe/sycl/test_*.cpp` built with `-fsycl -DQ4_SYCL_SG=16` and `=32`
   when `MAYA_ENABLE_SYCL` is on.
5. `q4_gpu` and `q4_sycl` link `q4_core`, which holds the device-neutral host code `src/qwen4moe/q4_dev_*.cpp`
   (globbed already).

## 2. Shapes

### 2.1 Symbols

Names are the fields of `q4::hparams` (`src/qwen4moe/q4_model.h`).

| Symbol | Field | Meaning |
| --- | --- | --- |
| E | `n_embd` | stream width |
| hc, D = hc·E | `hc_mult`, `hc_dim()` | residual streams and the hc-wide residual |
| R | `hc_low_rank` | rank of the HC mixer |
| L, L_mtp | `n_layer`, `n_nextn` | trunk layers, MTP layers (0 or 1) |
| nh, nkv, hd, n_rot | `n_head[il]`, `n_head_kv[il]`, `head_dim`, `n_rot` | attention; RoPE on the first n_rot dims |
| sec[4] | `rope_sections` | IMRoPE sections (t, h, w, e) |
| ih, idim, top_k, kp | `indexer_n_head`, `indexer_head_size`, `indexer_top_k`, `kpool` | QSA indexer; pools of kp cells |
| Hk, Hv, S, dc | `ssm_n_group`, `ssm_dt_rank`, `ssm_d_state`, `ssm_d_conv` | GDN key heads, value heads, head size, conv taps |
| kd = Hk·S, vd = Hv·S, cd = 2·kd + vd | `gdn_key_dim()`, `gdn_value_dim()`, `gdn_conv_dim()` | GDN widths |
| ne, k, nff, nsh | `n_expert`, `n_expert_used[il]`, `n_ff_exp[il]`, `n_ff_shexp` | MoE |
| ng, ngu | `n_expert_groups`, `n_group_used` | group-limited routing |
| V | `n_vocab` | vocabulary |
| PLE | `ple_*` | n-gram size, heads per n-gram, head dim, conv taps; `ple_hist()` = (taps − 1)·ngram |

A layer is GDN when `is_recr[il]`, QSA when `is_qsa(il)` (attention with `compress_ratios[il] > 0` and `kpool > 0`),
else dense attention.

### 2.2 The tiny models (`tests/qwen4moe/tiny_manifest.json`)

| Model | Layers (+MTP); attention at | E, hc, R | nh/nkv, hd, n_rot | experts (k), nff, nsh | GDN Hk, Hv, S, dc | indexer ih×idim, top_k, kp | PLE | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q4tiny-full | 8 (+1); 3, 7, 8 | 64, 4, 8 | 4/2, 32, 16 | 8 (2), 32, 48 | 2, 4, 16, 4 | 2×32, 131072, 4 | layer 0: 3-gram, 4 heads × 16, conv 4, 416 rows | merged qkv_gate, gate_up_exps, hc_down_inject, ssm_beta_alpha; sections [3,3,2,0] |
| q4tiny-split | 6; 1, 4 | 96, 2, 4 | 6/2, 16, 8 | 4 (2), 48, 32 | 2, 6, 16, 3 | 3×16, 131072, 8 | none | nothing merged; tied output; 2-D hc norms; sections [2,1,1,0] |
| q4tiny-sparse | 6 (+1); 2, 5, 6 | 128, 4, 16 | 4/2, 32, 8 | 16 (4), 16, 32 | 2, 4, 32, 4 | 4×32, **8**, 4 | none | the only one with selection pressure: 2 pools picked |
| q4tiny-wide | 4 (+1); 3, 4 | 256, 2, 256 | 4/2, 64, 16 | 4 (2), 256, 256 | 2, 4, 64, 4 | 2×64, 131072, 4 | layer 1: 2-gram, 1 head × 256, 1021 rows | 15 quantised copies: Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, IQ4_NL, IQ4_XS, MXFP4_MOE, F16, BF16 |
| q4tiny-dense | 4 | 64, 2, 8 | 2/1, 32, 16 | 0 | 1, 2, 16, 4 | 1×32 | none | refused by design (no experts) |

Kernel tests cover every odd size these give (E = 96 is not a power of two; S = 16 is below one 16-lane round of
32-value segments; dc = 3; hc = 2 and 4). No tiny file has IQ2/IQ3 or K-quant experts beyond the wide copies, so
those decoders are tested on random blocks against `tests/qwen4moe/quant_goldens.bin` (ggml at `c1ba741d`).

### 2.3 The real model

Known: 40 layers, "35B-A3B". Everything else below is an **assumption** (Qwen3.5-like widths), labelled A35, used
only to size buffers and estimate costs; every kernel takes the dimensions from `hparams` at run time.

A35: E 2048, hc 4 (D 8192), R 64; 10 QSA layers (every 4th) and 30 GDN; nh 16, nkv 2, hd 256, n_rot 64; ih 32,
idim 128, top_k 2048, kp 4 (512 pools picked); Hk 16, Hv 32, S 128, dc 4; 256 experts, k 8, nff 512, nsh 512;
V 248320; one MTP layer; no PLE; 4.85 bits per weight (a Q4_K_M mix).

### 2.4 Work per token, decode (T = 1)

Weights in multiply-adds per layer (×2 for FLOPs; × bits/8 for bytes):

- HC, two mixes per layer: `2·(R·D + D·R + hc·D)` (down with inject, up); plus an RMSNorm of hc rows and the
  sigmoid mix (O(D)).
- QSA: `wq (2·nh·hd)·E + wk, wv (2·nkv·hd)·E + wo E·(nh·hd) + idx_q (ih·idim)·E + idx_k idim·E`. Attention reads
  `n_keep` cells, `n_keep = min(cells, (top_k/kp)·kp + kp − 1)` (2051 for A35): `4·nh·hd·n_keep` FLOPs and
  `n_keep·nkv·hd·2·2` bytes (F16 K, V); the indexer scores every pool: `2·ih·idim·n_pools` FLOPs and
  `n_pools·idim·4` bytes.
- GDN: `qkvz (cd + vd)·E + beta/alpha 2·Hv·E + out E·vd`; state `Hv·S²` floats read and written (8 bytes each),
  about `6·Hv·S²` FLOPs; conv `cd·dc`.
- MoE: `router ne·E + k·3·E·nff + shared 3·E·nsh + E`.
- Head: one HC mix plus `V·E`.

| Model, context | HC / layer | QSA / layer | GDN / layer | MoE / layer | Per token |
| --- | --- | --- | --- | --- | --- |
| q4tiny-full, 512 (F32) | 20.5 KFLOP, 41 KB | 356 KFLOP, 156 KB + 147 KB KV | 41 KFLOP, 67.6 KB + 11.3 KB state | 44.2 KFLOP, 88.3 KB | 1.89 MFLOP, 2.53 MB |
| q4tiny-wide, 512 (F32) | 1.05 MFLOP, 2.11 MB | 1.18 MFLOP, 1.25 MB + 295 KB | 631 KFLOP, 1.06 MB + 143 KB | 1.18 MFLOP, 2.36 MB | 13.9 MFLOP, 26.1 MB |
| A35, 4096 | 4.33 MFLOP, 1.31 MB | 114 MFLOP, 21.8 MB + 4.72 MB | 70.6 MFLOP, 20.4 MB + 4.39 MB | 57.7 MFLOP, 17.5 MB | 6.76 GFLOP, 2.07 GB (weights 1.89 GB) |
| A35, 131072 | 4.33 MFLOP, 1.31 MB | 374 MFLOP, 21.8 MB + 21 MB | 70.6 MFLOP, 20.4 MB + 4.39 MB | 57.7 MFLOP, 17.5 MB | 9.36 GFLOP, 2.23 GB |

The A35 head alone is 511 M weights (the output matrix: 248320 × 2048). Active weights per token: about 3.1 G
(1.89 GB at 4.85 bits), consistent with "A3B".

### 2.5 Memory (A35)

- Weights: about 35 G parameters, 21.2 GB at 4.85 bits: 19.5 GB routed experts (40 × 256 × 3 × 2048 × 512), 1.6 GB
  everything else (the token embedding, 0.3 GB, can stay on the host: 3.3).
- Per input (cuttable): 21.8 KB: per QSA layer F16 K and V `2·nkv·hd·2` = 2 KB plus a pooled key share
  `idim·4/kp` = 128 B. 128K inputs: 2.85 GB per sequence. Q8_0 KV: 1.1 KB per layer per input.
- Per sequence (uncuttable, fixed): 65.9 MB: per GDN layer the state `Hv·S²·4` = 2 MiB and the conv window
  `(dc − 1)·cd·4` = 96 KiB; per QSA layer the unfinished pool's raw keys `kp·idim·4` = 2 KiB; `last_h` 32 KiB; the
  MTP layer's own share. A restore point costs the same 65.9 MB.
- So: V100 32 GB holds everything plus about 4 sequences of 64K; B580 12 GB holds the 1.6 GB of non-expert weights,
  caches and about 8 GB of experts (40 %), the rest from RAM (6.2); sun (192 GB unified) holds everything.

### 2.6 What bounds what

Decode reads every active weight once per token: 1.89 GB. Upper bounds at full bandwidth, one sequence: V100
(900 GB/s) 2.1 ms (475 tokens/s), B580 (456 GB/s) 4.1 ms, gfx1151 (256 GB/s LPDDR5X) 7.4 ms. GEMV efficiency
decides decode; attention and GDN add 10 to 20 % at 4K (4.72 + 4.39 MB of KV and state per layer kind and token).
Prefill is compute-bound only on the fast (MMA) paths; the canonical paths are about 25 % of FP32 peak (4.3).
Small reductions with long chains (the HC down projection: 68 rows of D = 8192) are latency-bound: a few µs each, 80
per token, about 0.2 ms per token.
