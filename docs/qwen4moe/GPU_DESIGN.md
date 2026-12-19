# Project Maya - qwen4moe: GPU design (CUDA, HIP, SYCL)

The design every GPU kernel of maya-qwen4moe follows: the backends, every kernel with its signature, launch shape,
numerics, CPU reference and tolerance, the portability rules, multi-GPU, testing without a GPU, and the split of the
work into packages that agents can write in parallel. It is the detail behind step 4 of `docs/QWEN4MOE_PLAN.md`.

- Written 2026-12-04 in a workspace without a GPU, and revised the same day after a review (indexer keys in the KV
  type, attention scratch bounded independently of the context, launch bounds and NT ≤ 512, implicit-FP64 checks,
  targets and bars per KV type, self-test kernels in the compile gate). Everything marked *verified* ran here:
  compiles for every target (section 1), the CPU emulation at sub-group widths 16, 32 and 64, and SYCL on the OpenCL
  CPU device. Nothing has run on a GPU yet; that is Step 9.
- `q4_ref.cpp:NNN` is a line of `src/qwen4moe/q4_ref.cpp` (the FP32 CPU reference, 2376 lines, last changed in
  commit `25bc698` and the same at `d307bd0`; if the file moves, the function and dump names find the place). Dump
  names (`"hc_mixed"`, ...) are the names it passes to its dump callback (`ref_engine::set_dump`,
  `q4_ref.cpp:2372`); parity tests read them. Appendix A indexes every operation.
- What an operation means is llama.cpp's graph at commit `c1ba741d` (PR 33626); each kernel section names it on a
  **Spec** line. `qwen4exp.cpp:NNN` is `ref/llama.cpp-qwen4/src/models/qwen4exp.cpp`, `dnb.cpp:NNN` its
  `models/delta-net-base.cpp`, `hidx.cpp:NNN` `ref/llama.cpp-qwen4/src/llama-memory-hybrid-idx.cpp`; `graph.cpp`
  (`src/llama-graph.cpp`), `model.cpp` (`src/llama-model.cpp`), `models.h` (`src/models/models.h`) and `ops.cpp`
  (`ggml/src/ggml-cpu/ops.cpp`: the CPU definition of each ggml op the graph calls) are files of the full llama.cpp
  checkout at the same commit (the four vendored files are identical to it). `q4_ref.cpp` implements these lines in
  FP32; the GPU kernels are tested against `q4_ref.cpp` (its dumps), which is tested against llama.cpp by its owner.
- Files that exist today: `src/qwen4moe/gpu/q4_gpu.h` (portability layer), `src/qwen4moe/gpu/q4_gpu_emu.h` (CPU
  emulation), `src/qwen4moe/sycl/q4_sycl.h` (SYCL half of the layer), the self-test kernels the compile gate builds
  (`src/qwen4moe/gpu/q4k_selftest.h`, `q4g_selftest.cu`, `src/qwen4moe/sycl/q4s_selftest.cpp`; 1.2),
  `tools/qwen4/gpu_toolchains.sh`, `tools/qwen4/gpu_compile_check.sh`. Everything else named here is to be written
  (section 8).

## 0. Decisions

| # | Decision | Where |
| --- | --- | --- |
| D1 | One source per kernel body, written against `q4_gpu.h`; it compiles as CUDA, as HIP, as SYCL (included from a `sycl/*.cpp` launcher) and as plain C++ (the emulation). Vendor fast paths (MMA, WMMA, MFMA, XMX, dp4a) are extra bodies in vendor files, each checked against the canonical body. | 5 |
| D2 | A *canonical* path for every kernel: FP32 activations, explicit FMAs only, the 16-lane reduction orders of 5.3, our own `exp`/`log1p` (5.4), correctly rounded divide and sqrt. It gives the same bits on CUDA, HIP wave32 and wave64, SYCL sub-groups 16 and 32, the emulation and the CPU lane. `--repeatable` uses only canonical paths. | 5.3, 5.4 |
| D3 | Weights stay in their GGUF blocks on the device: uploaded byte for byte from the mapped file, decoded in registers by our own decoders, bit-exact with `q4::dequantize_row`. No repacking on the canonical path. | 3.3, 4.1 |
| D4 | Type order: Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M, IQ1_S, BF16, F16, F32, MXFP4; then Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_NL, F8_E4M3 (with its scale), NVFP4. Anything else is refused at load, naming the tensor and the type. | 3.4 |
| D5 | Residual FP32 `[T][hc][n_embd]` as in the reference. KV cache F16 by default, Q8_0 and F32 (parity tests) as options; the indexer keys (the raw keys of a pool being filled and the pooled keys) are stored in the same KV type, as llama.cpp stores them in its indexer cache; recurrent states FP32. Each KV type has its own comparison target and bars (4.0). | 3.5 to 3.7, 4.0 |
| D6 | The host does tokens, sampling, the PLE hash and row gather (through a host row cache: the table is never uploaded), the RoPE cos/sin rows and the cell bookkeeping; the device does the rest. Per step: one host-to-device copy (the step record), one device-to-host copy (the logits rows). | 3.8, 4.10 |
| D7 | Decode steps are captured as CUDA/HIP graphs; SYCL uses an in-order queue first, the graph extension later. | 6.3 |
| D8 | Multi-GPU: split by layers first, expert parallel later. Expert tiers: VRAM, RAM (computed by the CPU lane in the canonical arithmetic), SSD (streamed). | 6.1, 6.2 |
| D9 | MTP drafting runs on the device, with the draft token picked on the device; verification is an `append` with logits for every input. | 6.4 |
| D10 | Tests without a GPU: the compile gate (every target, warnings as errors), kernel tests under the emulation at widths 16, 32 and 64 (bitwise against the CPU canonical code, by tolerance against the reference), the same bodies under SYCL on the OpenCL CPU device. | 7 |

## 1. Toolchains and the compile gate

### 1.1 `tools/qwen4/gpu_toolchains.sh PREFIX`

Installs, without root and without touching the system, everything under `PREFIX` (default `./.q4-toolchains`). The
prefix is added to nothing (not to `PATH`, a shell profile or the repository): `source PREFIX/env.sh` sets the
variables for one shell. Idempotent and safe to re-run:
- a part is skipped when the first line of its stamp (`PREFIX/<part>/.q4-ok`) names the versions the script pins and
  its compiler still runs; apt is asked only when a part is (re)installed, so a re-run over a complete prefix needs no
  apt lists (a CI cache restored without `apt-get update`); the stamp's second line records the package versions that
  were installed, so an Ubuntu rebuild of a package does not trigger a reinstall;
- a part is built and self-tested in `PREFIX/<part>.new` and only then moved into place, so a failed download or
  self-test keeps the previous install;
- an `flock` on `PREFIX/.q4-lock` serialises runs that share a prefix (the second waits up to `Q4_TC_LOCK_WAIT`
  seconds, default 3600); `env.sh` is written to a temporary file and renamed.

| Part | Source | Compiles | Size |
| --- | --- | --- | --- |
| `cuda13/` | PyPI `nvidia-cuda-nvcc` 13.5.37 (with nvvm, crt, runtime) and `nvidia-cuda-cccl` 13.3.5.0.6 | sm_75 to sm_121 (no sm_70 in CUDA 13) | 347 MB |
| `cuda12/` | PyPI `nvidia-cuda-nvcc-cu12` 12.0.x (ptxas, libdevice, headers) plus the driver programs (nvcc, cicc, cudafe++, fatbinary, nvlink) from Ubuntu's `nvidia-cuda-toolkit` 12.0.140 and `nv/target` from `libcu++-dev`: no Linux cu12 wheel carries the nvcc driver | sm_60 to sm_90 | 111 MB |
| `gcc12/` | Ubuntu `g++-12`, unpacked when the system has none (nvcc 12.0 refuses gcc 13) | host compiler of `cuda12` | 174 MB |
| `rocm/` | Ubuntu noble's HIP 5.7.1: hipcc, clang 17, lld 17, `libamdhip64-dev`, `rocm-device-libs-17`, unpacked from the .debs | gfx906, gfx90a, gfx942, gfx1030, gfx1100 to gfx1102, gfx1150, gfx1151 | 391 MB |
| `rocm/gfx12-bitcode/` | the system's clang 18 with the HIP 5.7 headers, the device libraries and ISA-version stubs | gfx1200, gfx1201 (compile-only stand-in; real RDNA4 builds need ROCm 6.3 or newer) | (in rocm) |

Verified: fresh installs took 38.8 s and, into a new prefix on 2026-12-04, 191.6 s and (after the review's changes)
144.2 s (the download speed decides; 1021 MB on disk); re-runs took 3.96 to 6.9 s (every part skipped), also with
empty apt lists; two runs started together on one prefix: the second waited for the lock, then skipped every part;
a reinstall that failed (a cuda13 version pip cannot find) exited 1 and left the previous cuda13, its stamp and
`env.sh` unchanged. `env.sh` exports
`Q4_CUDA13_HOME`, `Q4_CUDA12_HOME`, `Q4_CUDA12_CCBIN`, `Q4_ROCM_HOME`, `Q4_ROCM_CLANG`, `Q4_ROCM_DEVICE_LIBS`,
`Q4_GFX12_CLANG`, `Q4_GFX12_BITCODE` and `HIP_PATH`. The SYCL compilers come from the SYCL role's
`tools/qwen4/sycl_toolchain.sh PREFIX` (icpx 2026.2.0, ocloc 24.52, AdaptiveCpp 25.10, all from conda-forge;
`PREFIX/sycl_env.sh`); the two scripts can share one prefix.

### 1.2 `tools/qwen4/gpu_compile_check.sh`

Compiles, links nothing, runs nothing; needs no GPU. Every `src/qwen4moe/gpu/*.cu` becomes an object file, every
`src/qwen4moe/gpu/*.h` is compiled on its own (a one-line file that includes it), and every `src/qwen4moe/sycl/*.cpp`
and `*.h` is compiled with icpx. A header compiled on its own instantiates no template and, under SYCL, generates no
device code, so the gate also builds the self-test kernels of G0: `gpu/q4k_selftest.h` is one body that calls every
helper of `q4_gpu.h` (the 16-lane and block reductions, shuffles, ballot, group-local memory, F16/BF16 conversions,
the math wrappers, int8 dots, atomics, `Q4_UNROLL` in device and host-callable code), instantiated for NT = 64,
128, 256 and 512 by `gpu/q4g_selftest.cu` (entry points with `Q4_LAUNCH_BOUNDS`, `Q4_LAUNCH`, `q4g_check_kernel`)
and `sycl/q4s_selftest.cpp` (`parallel_for` with `Q4S_KERNEL`, `q4s_check_kernel`). The G0 tests run the same
kernels on the emulation and on SYCL's CPU device (1.3).

| Toolchain | Targets | Command (abridged) |
| --- | --- | --- |
| `cuda12` | sm_70 sm_75 sm_80 sm_86 sm_89 sm_90 (sm_60 sm_61 on request) | `nvcc -std=c++17 -O3 --fmad=false -Werror all-warnings -Xptxas --warning-as-error -Xcompiler -Wall,-Wextra,-Werror,-Wdouble-promotion -gencode arch=compute_XX,code=sm_XX -c` |
| `cuda13` | sm_75 sm_80 sm_86 sm_89 sm_90 sm_120 (sm_100 on request) | the same |
| `hip` | gfx906 gfx90a gfx942 (wave64), gfx1030 gfx1100 gfx1101 gfx1102 gfx1150 gfx1151 (wave32); gfx950 once the compiler knows it (clang 17 does not) | `clang++ -x hip -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -Wdouble-promotion --offload-arch=...` |
| `gfx12` | gfx1200 gfx1201 | the same with the stand-in clang and bitcode |
| `sycl16`, `sycl32` | spir64, plus `intel_gpu_bmg_g21` (Arc B580) and `intel_gpu_acm_g10` (Arc A770) when ocloc is there | `icpx -fsycl -std=c++17 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -Wdouble-promotion -DQ4_SYCL_SG=16` (or 32); the ahead-of-time targets are linked into a shared object with `-foffload-fp32-prec-div -foffload-fp32-prec-sqrt`, since DPC++ builds device code at the link |

`-Wdouble-promotion` makes every implicit float → double promotion an error in HIP and SYCL device code (nvcc passes
it to the host compiler only); every SYCL kernel also carries `[[sycl::device_has()]]` through `Q4S_KERNEL` (5.1),
so icpx rejects any FP64 in a kernel with `-Wsycl-aspect-mismatch` (an error under `-Werror`; checked with a planted
`x * 0.5`). Without these, a double constant compiles everywhere and runs on NVIDIA and AMD, and fails only at submit
on an Arc A770, which has no FP64.

Options: `--toolchains PREFIX`, `--sycl PREFIX`, `--only cuda12,cuda13,hip,gfx12,sycl16,sycl32`, `--cuda-arch`,
`--hip-arch`, `--sycl-targets`, `-j N` (default 2), `-I`, `-D`, `-O`, `--keep DIR`, `--resource-usage` (registers,
LDS, spills), `--no-lint`. Exit 0 when everything compiles and the lint passes, 1 otherwise, 2 for a setup error.

The lint runs first. In `gpu/*.cu` and `gpu/*.h` (except `q4_gpu.h` and `q4_gpu_emu.h`) it rejects, outside `//`
comments: `cuda*`/`hip*` API names (use `Q4G(Name)`), `<<<`, `__shfl*`, `__ballot*`, `warpSize`, `__syncwarp`,
`#include <cuda...>`/`<hip...>`, `#pragma unroll` (use `Q4_UNROLL`), `__shared__`, `threadIdx`, `blockIdx`,
`blockDim`, `gridDim`, `__syncthreads`, and a `__global__` line without `Q4_LAUNCH_BOUNDS(` (rule R4). In `sycl/*`
it rejects `dpct`, `sycl_compat`, `#include "maya/..."`, `#pragma unroll`, a `parallel_for` without `Q4S_KERNEL(`
on it or the next two lines, and the bare `reqd_sub_group_size`, `reqd_work_group_size` or `device_has` attributes.
In both, outside comments and string literals: `double` and `long` (Intel Arc has no FP64; `long` is 32 bits on
Windows; host arithmetic belongs in `src/qwen4moe/q4_dev_*.cpp`), floating literals without the `f` suffix (`0.5`,
`1e-6` and `2.` are doubles; `1.5L` is a long double), and `Q4_WARP` in launch code (`q4g_*.cu`, `q4s_*.cpp`,
`q4a_*.h`: rule R6).

### 1.3 Verified results

Re-run on 2026-12-04, before and after the review's changes; the rows marked *(rev.)* are the run after them
(toolchains freshly installed into a new prefix, the SYCL toolchain of `tools/qwen4/sycl_toolchain.sh`, `-j2` on 4
CPUs shared with other jobs, so times vary by about 2×). Scripts and logs are scratch files of the workspace, not
part of the repository.

| Check | Result |
| --- | --- |
| `gpu_toolchains.sh` | fresh install into an empty prefix: exit 0, 191.6 s, 1021 MB (cuda13 347, cuda12 111, gcc12 174, rocm 391 MB); self-tests sm_75 + sm_120, sm_70 + sm_90, gfx1100 + gfx906 and the gfx12 stand-in passed; three re-runs 4.1, 4.8 and 5.3 s, every part skipped |
| `gpu_toolchains.sh` *(rev.)* | fresh install: exit 0, 144.2 s, 1021 MB, the same self-tests passed; two re-runs 6.9 and 6.2 s, every part skipped; a re-run with empty apt lists (`APT_CONFIG` pointing at an empty list directory): exit 0 in 6.8 s, every part skipped (before the change: exit 1); two runs started 0.3 s apart on one prefix: the second printed "waiting for another run", then skipped every part, both exit 0; a cuda13 reinstall that fails (`Q4_CUDA13_NVCC=13.99.99`, unknown to pip): exit 1, the previous `cuda13/`, its stamp (same md5) and `env.sh` intact, no `.new` left; `bash -n` and `shellcheck -S warning` clean on all three toolchain scripts (only info-level notes) |
| Repository headers (`q4_gpu.h` with each toolchain, `sycl/q4_sycl.h` with icpx; `q4_gpu_emu.h` is built by the emulation runs below) | 8 compile jobs passed in 42 s (the SYCL ahead-of-time compiles of `q4_gpu.h` take 28 to 32 s of it) |
| Repository kernels *(rev.)*: the headers plus the self-test kernels (`q4k_selftest.h` on its own, `q4g_selftest.cu`, `sycl/q4s_selftest.cpp`) | 20 compile jobs passed in 197 s: cuda12 sm_70..90, cuda13 sm_75..120, hip gfx906 gfx90a gfx942 gfx1030 gfx1100..1102 gfx1150 gfx1151, gfx12 stand-in, sycl16 and sycl32 (spir64 + bmg_g21 + acm_g10), with `-Wdouble-promotion` everywhere |
| Proof kernels (scratch: 16-lane reductions, canonical dot, ballot, F16, int8 dot, rule-breaking cases) and their SYCL launcher | cuda12 sm_70..90, cuda13 sm_75..120, hip gfx906..gfx1151, gfx12 stand-in, sycl16 and sycl32 (spir64 + bmg_g21 + acm_g10): 10 compile jobs passed in 24 s |
| Extra CUDA targets | cuda12 sm_60 sm_61 sm_70, cuda13 sm_100 sm_120: passed in 2 s |
| Lint, negative | a body with `__shared__`, `threadIdx`, `double`, `__syncthreads`, `blockIdx` fails on exactly those five lines, exit 1 |
| Lint, negative *(rev.)* | planted breaks in three files are reported on exactly their lines, exit 1: `0.5`, `1e-6`, `2.`, `.25`, `1.5L` and `long` in a body (while `0.5f`, `1e-6f`, `0x1.8p+1f` pass); a `__global__` without `Q4_LAUNCH_BOUNDS` and `256 / Q4_WARP` in a launcher; a SYCL `parallel_for` without `Q4S_KERNEL` and one with a bare `reqd_sub_group_size` |
| FP64 caught at compile time *(rev.)* | `y = x * 0.5 + 1.0` in a SYCL kernel with `Q4S_KERNEL`: icpx `-Werror` fails with `-Wsycl-aspect-mismatch` ("uses aspect 'fp64' not listed in its 'sycl::device_has' attribute") even without `-Wdouble-promotion`; with only `reqd_sub_group_size` it compiled (exit 0); clang 17 HIP with `-Wdouble-promotion` rejects both `x * 0.5` and `q4_expf(x) * 0.1` (exit 0 without the flag) |
| `Q4_UNROLL` in host-callable code *(rev.)* | a `Q4_HD` loop with `Q4_UNROLL`: nvcc 12.0 + g++-12 `-Werror` failed with the old header ("ignoring '#pragma unroll'"), passes now (also inside `q4g_selftest.cu` on every CUDA target) |
| Self-test kernels run *(rev.)* | emulation W=16, 32, 64 and SYCL on the OpenCL CPU device at sub-groups 16 and 32, NT = 64, 128, 256, 512, three work-groups each: 0 mismatches against a scalar model of every output; the 14424 exact outputs have the same bits in all five runs; the math slot (library `exp`, `log`, `sqrt` in a sum of eight terms) equal across the emulation widths and different from the host library in 100 of 2880 values under SYCL, as expected; SYCL probe width 16/32 with consecutive lanes; the kernel checks pass for 64 to 512; a 1024-item launch of a `Q4S_KERNEL(512)` kernel is refused ("doesn't match the required work-group size"), and the emulation refuses a 1024-thread block and reports 512 in `hipFuncGetAttributes` |
| Repository portability lint | `python3 tools/test_port_portability.py --list` prints no finding (none for qwen4moe files) |
| Wave size seen by the compiler | `.wavefront_size 64` for gfx906 and gfx90a, 32 for gfx1030 to gfx1201; `ds_bpermute` count 24 (wave64) and 22 (wave32) in the same bodies; the int8 dot becomes `v_dot4_i32_i8` (gfx906), `v_dot4c_i32_i8` (gfx90a, gfx1030), `v_dot4_i32_iu8` (gfx11, gfx12) |
| One body, every width, same bits (5.3) | emulation W=16, 32, 64: block-sum hash `de2c7bcbd0cb46ae`, dot hash `7782928a0b6a8054`, 0 of 64 results differ from the scalar canonical code; dot error against a double evaluation 6.33e-9 of Σ\|w·x\|; 141.8, 156.8, 175.9 ms |
| The same under SYCL (icpx 2026.2, OpenCL CPU device) | sub-group 16 and 32: probe reports width 16/32 and consecutive lanes; the same two hashes, 0 differ (1.0 ms, 2.8 ms); the AOT binaries (spir64 + bmg_g21 + acm_g10, 7.6 s / 7.5 s to build) run on the CPU device with the same hashes (1.0 ms, 1.2 ms) |
| Emulation under sanitizers | ASan+UBSan (threads mode) W=16: pass, 10.3 s; TSan W=32: pass, 13.6 s, and it reports the planted shared-memory race of rule case 3 (exit 66, 2 reports) |
| Emulation rule checks, W=16/32/64 | a lane leaving while its warp shuffles: caught; `__syncthreads` after a thread returned: caught; planted race: 127 of 128 results differ (fibers), 108 in threads mode (varies by run: 114 in the first run) |

### 1.4 Windows: the same sources

The kernel sources build unchanged with the Windows compilers; only the build drivers differ. Plan 4.8 puts these in
`.github/workflows/qwen4moe-windows-build.yml`.

- **CUDA: MSVC 2022 (v143) + CUDA 12.8 or 12.9** (the only 12.x line that has both sm_70 and sm_120), and CUDA 13.x
  for 75 to 120. CMake with Ninja: `enable_language(CUDA)`, `CMAKE_CUDA_ARCHITECTURES "70;75;80;86;89;90;120"`,
  `CMAKE_CUDA_RUNTIME_LIBRARY Static` (`CUDA::cudart_static`, plan section 4), `CMAKE_CUDA_FLAGS` =
  `--fmad=false -Werror all-warnings -Xcompiler=/W4,/WX,/permissive-,/utf-8,/Zc:__cplusplus`. What the sources avoid
  so that the MSVC host pass accepts them: GNU attributes and builtins outside `#if defined(__clang__) ||
  defined(__GNUC__)` (`__align__` instead of `aligned`), `long` (32-bit on Windows; use `int64_t`), VLAs, `#pragma
  unroll` (MSVC warns, C4068; `Q4_UNROLL` expands to `_Pragma("unroll")` only in device passes and to nothing in
  host passes, so `Q4_HD` functions compile under `/WX`), POSIX headers. Commit `3f25465` already made `q4_gpu.h`
  pass that lint. Not verified here: whether cl.exe's preprocessor, which nvcc runs over the device pass on Windows,
  accepts `_Pragma`; the Windows CI job (plan 4.8) is the check, and the MSVC keyword `__pragma(unroll)` under
  `_MSC_VER` is the fallback.
- **HIP SDK for Windows** (ROCm 6.x/7.x clang): `cmake -G Ninja -DCMAKE_HIP_COMPILER=%HIP_PATH%\bin\clang++.exe`,
  `enable_language(HIP)`, `CMAKE_HIP_ARCHITECTURES "gfx1030;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201"`
  (RDNA only: the SDK has no gfx9 runtime), `-ffp-contract=off -Wall -Wextra -Werror`, link `hip::host`. The build
  copies `amdhip64_7.dll`, `amd_comgr*.dll` and `rocm_kpack.dll` beside `maya-qwen4moe.exe` (plan, Step 2 Windows
  notes). HIP on Windows holds launches until the host waits: every wait polls `Q4G(EventQuery)` or
  `Q4G(StreamQuery)` at least every 1 ms (3.8) and never spins on device-written memory alone.
- **SYCL: icx** (the MSVC-style driver) `-fsycl -fsycl-targets=spir64,intel_gpu_bmg_g21`, host `/fp:precise /Qfma-
  -Wno-overriding-option`, device `/fp:precise`, link `-foffload-fp32-prec-div -foffload-fp32-prec-sqrt`
  (`tools/qwen4/SYCL_TOOLCHAIN.md`: `-fno-fast-math` and a bare `-ffp-contract=off` are ignored in cl mode). AOT
  needs `ocloc.exe` from oneAPI. The SYCL runtime (`sycl*.dll`, `ur_loader.dll`, `ur_adapter_level_zero.dll`) and the
  compiler runtime (`libmmd.dll`, `svml_dispmd.dll`) go beside the exe; Level Zero comes with the Arc driver.
- The emulation is Linux/macOS only (ucontext fibers); Windows CI runs the CPU-only unit tests, not kernel tests.

### 1.5 What `cmake/qwen4moe.cmake` needs (another role's file; listed, not edited)

1. The comment on `MAYA_ENABLE_HIP` names `src/qwen4moe/gpu/q4_hip.h`; the header is `q4_gpu.h`.
2. Kernel flags: CUDA `--fmad=false -Werror all-warnings`; HIP `-ffp-contract=off`; `-Wdouble-promotion` for HIP,
   SYCL and the CUDA host compiler, as the gate has it (1.2); SYCL the block of
   `tools/qwen4/SYCL_TOOLCHAIN.md` (host `-fno-fast-math -ffp-contract=off`, link `-foffload-fp32-prec-div
   -foffload-fp32-prec-sqrt`), and `Q4_SYCL_TARGETS` (default `spir64;intel_gpu_bmg_g21;intel_gpu_acm_g10`).
3. Default architectures: CUDA `70;75;80;86;89;90`, plus `100;120` when the toolkit is 12.8 or newer (and without 70
   on CUDA 13); HIP the list of 1.4 plus `gfx906;gfx90a;gfx942` on Linux (and `gfx950` once the compiler knows it),
   filtered by what the compiler accepts.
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

What the PR fixes: 40 layers make the type `35B_A3B`, the PR's one change to the loader (`qwen4exp.cpp:168-171`; 48
layers, type `A3B`, was there before); without a recurrent-layer array every 4th layer is attention
(`full_attention_interval` defaults to 4, `qwen4exp.cpp:151-159`), so 10 QSA and 30 GDN layers; one compress ratio
kp > 1 for every QSA layer, dividing `top_k` (`qwen4exp.cpp:64-80`); PLE only on linear-attention layers
(`qwen4exp.cpp:161-166`); the MTP block is a QSA layer (`conversion/qwen4exp.py:128-133`); the PLE table may stay
FP8 with one F32 scale (`qwen4exp.cpp:199-224`, `conversion/qwen4exp.py:259-260`). The converter's example is
`Qwen/Qwen3.8-Flash-Next` (`conversion/qwen4exp.py:20`); no file of the PR gives a width. Everything else below is
an **assumption** (Qwen3.5-like widths), labelled A35, used only to size buffers and estimate costs; every kernel
takes the dimensions from `hparams` at run time.

A35: E 2048, hc 4 (D 8192), R 64; 10 QSA layers (every 4th) and 30 GDN; nh 16, nkv 2, hd 256, n_rot 64; ih 4,
idim 128, top_k 2048, kp 4 (512 pools picked); Hk 16, Hv 32, S 128, dc 4; 256 experts, k 8, nff 512, nsh 512;
V 248320; one MTP layer (a QSA layer with its own experts, `eh_proj` and head mixer; the output matrix is shared);
PLE on one GDN layer (the converter's model has "PLE n-gram hash embeddings on a single layer",
`conversion/qwen4exp.py:22-26`) with 3-grams, 4 heads per n-gram (8 heads × 256 = E) and 4 conv taps; 4.85 bits per
weight (a Q4_K_M mix) except the output matrix, which Q4_K_M keeps in Q6_K (6.5625 bits). Indexer heads: llama.cpp
scores with plain ops because "the CUDA lightning indexer takes 32 or 64 heads, QSA has a few" (`qwen4exp.cpp:489`),
so A35 takes 4. Were it 32, the indexer would cost 268 instead of 34 MFLOP per QSA layer at 128K, a QSA layer 374
instead of 124 MFLOP, a token 9.40 instead of 6.90 GFLOP, and the score kernel's LDS (`ih·idim·4`) 16 KB instead of
2 KB.

### 2.4 Work per token, decode (T = 1)

Weights in multiply-adds per layer (×2 for FLOPs; × bits/8 for bytes):

- HC, two mixes per layer: `2·(R·D + D·R + hc·D)` (down with inject, up); plus an RMSNorm of hc rows and the
  sigmoid mix (O(D)).
- QSA: `wq (2·nh·hd)·E + wk, wv (2·nkv·hd)·E + wo E·(nh·hd) + idx_q (ih·idim)·E + idx_k idim·E`. Attention reads
  `n_keep` cells, `n_keep = min(cells, (top_k/kp)·kp + kp − 1)` (2051 for A35): `4·nh·hd·n_keep` FLOPs and
  `n_keep·nkv·hd·2·2` bytes (F16 K, V); the indexer scores every pool: `2·ih·idim·n_pools` FLOPs and
  `n_pools·idim·2` bytes (pooled keys in the KV type, F16 here: 3.6).
- GDN: `qkvz (cd + vd)·E + beta/alpha 2·Hv·E + out E·vd`; state `Hv·S²` floats read and written (8 bytes each),
  about `6·Hv·S²` FLOPs; conv `cd·dc`.
- MoE: `router ne·E + k·3·E·nff + shared 3·E·nsh + E`.
- PLE (one layer): `key E·D + value E·E`; conv `D·taps`; the history `D·(taps − 1)·ngram` floats read and written;
  on the host `ple_heads` table rows per input and `E·4` bytes into the step record (4.10).
- Head: one HC mix plus `V·E` (`V·E·6.5625/8` bytes in Q6_K).
- MTP, per draft token: `eh_proj` (`2E·E` weights applied to the hc streams: `2·hc·2E·E` FLOPs), one QSA layer, one
  MoE layer, three HC mixes and the head; alongside the trunk (no logits) the same without the head.

| Model, context | HC / layer | QSA / layer | GDN / layer | MoE / layer | PLE (its one layer) | Per token |
| --- | --- | --- | --- | --- | --- | --- |
| q4tiny-full, 512 (F32) | 20.5 KFLOP, 41 KB | 356 KFLOP, 156 KB + 147 KB KV | 41 KFLOP, 67.6 KB + 11.3 KB state | 44.2 KFLOP, 88.3 KB | 46.1 KFLOP, 81.9 KB + 18.4 KB history | 1.94 MFLOP, 2.63 MB |
| q4tiny-wide, 512 (F32) | 1.05 MFLOP, 2.11 MB | 1.18 MFLOP, 1.25 MB + 295 KB | 631 KFLOP, 1.06 MB + 143 KB | 1.18 MFLOP, 2.36 MB | 403 KFLOP, 786 KB + 24.6 KB | 14.3 MFLOP, 26.9 MB |
| A35, 4096 | 4.33 MFLOP, 1.31 MB | 91.8 MFLOP, 17.3 MB + 4.46 MB | 70.6 MFLOP, 20.4 MB + 4.39 MB | 57.7 MFLOP, 17.5 MB | 42.1 MFLOP, 12.7 MB + 590 KB | 6.58 GFLOP, 2.15 GB (weights 1.97 GB) |
| A35, 131072 | 4.33 MFLOP, 1.31 MB | 124 MFLOP, 17.3 MB + 12.6 MB | 70.6 MFLOP, 20.4 MB + 4.39 MB | 57.7 MFLOP, 17.5 MB | 42.1 MFLOP, 12.7 MB + 590 KB | 6.90 GFLOP, 2.23 GB |

The A35 head is 508.6 M weights (the output matrix: 248320 × 2048): 417 MB in Q6_K (308 MB at 4.85 bits), the
largest single read of a decode step. Active weights per token: 3.07 G (1.97 GB with the Q6_K head), consistent
with "A3B". An MTP draft token costs 1.24 GFLOP and 0.46 GB at 4K (0.42 GB of it the head); running alongside the
trunk without logits, 0.22 GFLOP and 46 MB per input.

### 2.5 Memory (A35)

- Weights: 35.6 G parameters, 21.7 GB: 19.5 GB routed experts of the trunk (40 × 256 × 3 × 2048 × 512 at 4.85
  bits); 1.67 GB everything else of the trunk, of which the Q6_K head is 0.42 GB and the token embedding 0.31 GB (it
  can stay on the host: 3.3); the MTP block 0.52 GB (its 256 routed experts, 805 M parameters, 0.49 GB; its
  attention, `eh_proj` and mixers, 44 M, 27 MB). Without MTP: 21.2 GB.
- Per input (cuttable), per QSA layer: K and V `2·nkv·hd` values plus the pooled-key share `idim/kp` values, all in
  the KV type (3.6). F16: 2048 + 64 = 2112 B, so 21.1 KB per input for the 10 layers and 23.2 KB with the MTP layer
  (an 11th QSA layer); 128K inputs: 2.77 GB per sequence, 3.05 GB with MTP. Q8_0: 1122 B per layer (11.2 / 12.3 KB
  per input; 1.47 / 1.62 GB at 128K). F32: 4224 B per layer (42.2 / 46.5 KB; 5.54 / 6.09 GB).
- Per sequence (uncuttable, fixed): 66.2 MB: per GDN layer the state `Hv·S²·4` = 2 MiB and the conv window
  `(dc − 1)·cd·4` = 96 KiB; the PLE history `D·(taps − 1)·ngram·4` = 288 KiB; per QSA layer the unfinished pool's
  raw keys, `kp·idim` values in the KV type (1 KiB in F16); `last_h` 32 KiB; with MTP its layer's unfinished pool
  and `h` (34 KB). A restore point costs the same 66.2 MB.
- Scratch, per device, fixed at creation (3.2): 0.21 GB at `n_ubatch` 512 and `n_ctx` 128K: activations 109 MB (the
  widest layer's temporaries, 208 KiB per input for a GDN layer), attention partials 34 MB and indexer scores 4.2 MB
  (both for 32-token sub-batches, 4.8.7), logits 64 MB (at most 64 rows of V floats per step, 3.9).
- Not on the device: the PLE table (4.10), read through the host row cache (512 MiB by default).
- So: V100 32 GB holds everything (MTP included) plus about 6 sequences of 64K with MTP (1.52 GB of KV, the state and
  one restore point each); B580 12 GB holds the 1.36 GB of non-expert weights (the embedding on the host), one 32K
  sequence (0.69 GB of KV, its state and two restore points), the scratch, 0.5 GB of reserve and about 9 GB of the
  20 GB of routed experts (45 %), the rest from RAM (6.2); sun (192 GB unified) holds everything.

### 2.6 What bounds what

Decode reads every active weight once per token: 1.97 GB (0.42 GB of it the Q6_K head). Upper bounds at full
bandwidth, one sequence: V100 (900 GB/s) 2.2 ms (457 tokens/s), B580 (456 GB/s) 4.3 ms, gfx1151 (256 GB/s
LPDDR5X) 7.7 ms. GEMV efficiency decides decode; the KV cache, the GDN states and the PLE history add 9 % to the
bytes at 4K and 13 % at 128K (per token: 4.46 MB of F16 KV and pooled keys per QSA layer at 4K, 12.6 MB at 128K,
4.39 MB of state per GDN layer, 0.59 MB of PLE history). An MTP draft token adds 0.46 GB (2.4).
Prefill is compute-bound only on the fast (MMA) paths; the canonical paths are about 25 % of FP32 peak (4.3).
Small reductions with long chains (the HC down projection: 68 rows of D = 8192) are latency-bound: a few µs each, 80
per token, about 0.2 ms per token.

## 3. Backend structure

### 3.1 Files and layers

| Layer | Files | Compiled by |
| --- | --- | --- |
| Device-neutral host code: the `q4::backend` implementation, sequences, restore points, step planning, the layer schedule, expert tiers, the CPU lane | `src/qwen4moe/q4_dev.h` (`q4_dev_ops`, `q4_dev_info`, factory), `q4_dev_backend.cpp`, `q4_dev_forward.cpp` (4.13), `q4_dev_step.h/.cpp` (3.8), `q4_dev_weights.h/.cpp` (3.3), `q4_dev_lane.cpp` (6.2) | the host compiler, in `q4_core` |
| Shared arithmetic (host and device) | `src/qwen4moe/q4_exact.h` (5.4), `src/qwen4moe/q4_canon.h` (5.3, CPU side) | every compiler |
| Kernel arguments (plain structs, no device code) | `src/qwen4moe/gpu/q4a_<family>.h` | every compiler |
| Kernel bodies | `src/qwen4moe/gpu/q4k_<family>.h` | nvcc, clang HIP, icpx, the emulation |
| CUDA/HIP entry points and launchers; the CUDA/HIP `q4_dev_ops` | `src/qwen4moe/gpu/q4g_<family>.cu`, `q4g_ctx.cu`, `q4g_backend.cu` | nvcc or clang HIP (`q4_gpu`); the emulation in tests |
| SYCL launchers of the same bodies; the SYCL `q4_dev_ops` | `src/qwen4moe/sycl/q4s_<family>.cpp`, `q4s_ctx.cpp`, `q4s_backend.cpp` | icpx (`q4_sycl`) |
| Vendor fast paths | `gpu/q4k_mma_nv.h` (CUDA), `gpu/q4k_mma_amd.h` (HIP), `sycl/q4s_xmx.h` (SYCL `joint_matrix`) | the one vendor each |

The schedule of a step (which kernels, in which order, on which buffers) is written once, in `q4_dev_forward.cpp`,
against `q4_dev_ops`: an abstract class with one method per kernel family of section 4, taking that family's argument
struct (`q4a_*`), plus memory, copies, events and graphs. `q4g_backend.cu` and `sycl/q4s_backend.cpp` implement it;
each method is a launcher (a switch over the weight type to the template instance, then `Q4_LAUNCH` or
`queue.parallel_for`). The methods are declared up front in `q4_dev.h` (section 4 gives every argument struct), so
the work packages of section 8 add bodies and launchers without editing a shared header.

```cpp
// src/qwen4moe/q4_dev.h (device-neutral; sketch of the fixed part)
enum class q4_mem : uint8_t { device, host_pinned, host_mapped };
struct q4_dev_info {
    int         index = 0;
    std::string backend, name, arch;    // "cuda" / "hip" / "sycl" / "emu"; "sm_70", "gfx1151", "bmg_g21", "emu32"
    int         warp = 32, n_cu = 0;    // the sub-group width the kernels were built for (checked by the probe)
    uint64_t    mem_total = 0, mem_free = 0, max_alloc = 0;  // max_alloc: 4 GiB on Arc A
    bool        integrated = false;     // APU: host memory is device memory (sun)
    bool        mma_f16 = false, mma_bf16 = false, dot_i8 = false;  // what the fast paths may use
};
struct q4_launch { int dev = 0; int queue = 0; };   // queue 0: compute, 1: copy
class q4_dev_ops {
  public:
    virtual ~q4_dev_ops() = default;
    virtual int         n_devices() const                                           = 0;
    virtual q4_dev_info info(int dev) const                                         = 0;
    virtual void *      alloc(int dev, size_t bytes, q4_mem kind)                    = 0;  // throws q4::error
    virtual void        release(int dev, void * p, q4_mem kind)                      = 0;
    virtual void        copy(const q4_launch & l, void * dst, const void * src, size_t n) = 0;  // any direction
    virtual void        copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) = 0;
    virtual int         event_record(const q4_launch & l)                            = 0;
    virtual void        event_wait(const q4_launch & l, int ev)                      = 0;  // device-side wait
    virtual bool        event_done(int ev)                                           = 0;  // host poll
    virtual void        graph_begin(const q4_launch & l)                             = 0;
    virtual int         graph_end(const q4_launch & l)                               = 0;
    virtual void        graph_launch(const q4_launch & l, int graph)                 = 0;
    // one method per kernel of section 4, each taking its family's argument struct:
    //   mm (q4k_gemv, q4k_gemm and the grouped GEMM: the launcher picks by T and tiles), quant_q8 (the activation
    //   quantiser of q4k_gemv_q8, 4.2), norm (with RoPE, 4.4/4.5), elem (q4k_swiglu and the other elementwise ops),
    //   hc_up_mix, hc_combine, router, moe_count, moe_scan, moe_fill, moe_up, moe_down, attn_prep, qsa_pool,
    //   qsa_score, qsa_topk, attn, attn_merge, gdn_conv, gdn_prep, gdn_scan, gdn_wy, gdn_out, ple_gate, ple_conv,
    //   embed, mtp_in, draft_pick; for tests decode_rows (G2) and selftest (G0)
    virtual void mm(const q4_launch & l, const struct q4a_mm & a) = 0;
    // ...
};
```
The list is complete for section 4; a kernel added later gets its method through G1 (the owner of `q4_dev.h`), at
the end of the class, so the other packages' launchers do not change. As built (G1), `q4_dev_ops` also has `fill`,
`event_free`, `sync` and `graph_free`, and `q4_dev_info` also `graphs` (the backend can capture graphs) and `lds_max`;
`rope` (a rotation without a norm, 4.5) has a method of its own, `selftest` takes `q4a_selftest` (`gpu/q4a_selftest.h`),
and `Q4_DEV_FAMILIES` lists every kernel method with its argument struct (for test doubles and forwarding wrappers);
one `q4_dev_ops` object serves every device of a backend (per-device queues, event pools and peer state inside it),
made by `q4g_ctx.h` / `q4s_ctx.h`, so 3.2's "per device" means per device inside that object.

### 3.2 Device context

One `q4g_ctx` (`q4g_ctx.cu`; SYCL: `q4s_ctx.cpp`) per device:
- two queues: compute and copy (CUDA/HIP streams; SYCL in-order queues on one context);
- at start, the probe (`q4g_probe_kernel`, `q4s_probe`): the sub-group width the kernels were compiled for must equal
  the device's (an RDNA build with `-mwavefrontsize64`, or a fat binary without this architecture, stops the backend);
  SYCL also checks that sub-group lanes are consecutive work-items;
- memory: weights in per-tensor allocations (at most `max_alloc`, 2 GiB when the device does not say: Arc A splits
  at 4 GiB); everything else from arenas of 256 MiB chunks: a persistent arena (KV pages, states, restore points) and
  a per-step scratch arena (bump allocator reset at every step). The scratch size is fixed at creation, so graphs see
  stable addresses, and only its small score term grows with the context:
  `n_ubatch·A + Ta·nh·NS·(hd + 2)·4 + Ta·kpool_pad(n_ctx/kp)·4 + 64·V·4` bytes, where A is the largest per-input
  footprint of one layer's activations (the residual and the temporaries section 4 names; 208 KiB for an A35 GDN
  layer, the MoE lane buffer `k·E` floats included), `Ta·nh·NS·(hd + 2)` floats are the attention partials of one
  32-token sub-batch (Ta = 32, NS = 64 slots, nh the largest head count; 4.8.7), `Ta·kpool_pad(n_ctx/kp)` floats the
  indexer scores of one sub-batch (4.8.5), and 64 rows of logits the most a step returns (3.9). A35 at `n_ubatch`
  512 and `n_ctx` 128K: 109 + 34 + 4.2 + 64 MB = 0.21 GB (2.5);
- pinned host memory: two step-record slots and two logits slots (double buffering), and the staging buffers of the
  weight upload;
- on an integrated GPU (`integrated`, sun): weights are still uploaded into device allocations when they fit;
  otherwise into `host_mapped` memory, which is the same physical memory there;
- hardware capabilities (`q4_gpu_caps`, `src/qwen4moe/q4_gpu_caps.h`): probed once per device and printed at start-up
  (compute units — SMs on CUDA, CUs on HIP, Xe-cores on SYCL — L2/MALL cache, shared memory, fast mode and scaling
  state). `MAYA_Q4_GPU_SCALE` (`auto` | `off` | `on`, default `auto`) controls adaptive launch sizing, which derives
  launch sizes from the device's unit count: `auto` activates it strictly above 80 units and keeps the fixed sizes
  at 80 units or below, `off` keeps the fixed sizes on every card, `on` forces adaptive sizing on any card. The
  start-up line ends its scaling state with `scale auto:off` on a card of 80 units or fewer and `scale auto:on` on
  a larger one (`scale off` / `scale on` when the switch is set). `--repeatable` takes the canonical path in every
  state. `MAYA_Q4_GPU_N_SM_OVERRIDE=<N>` is a test-only hook that overrides the reported compute-unit count so
  large-GPU launch paths can be exercised on smaller test cards.

### 3.3 Weights, read from the GGUF blocks in place

`q4_dev_weights.cpp` turns `q4::model` into a plan: per tensor its device, its tier (6.2) and a descriptor; the upload
copies the tensor's bytes from the mapped file unchanged (pinned staging chunks of 64 MiB, double-buffered on the copy
queue). A device with `q4_dev_ops::map_host` (Metal: unified memory) reads those tensors in the mapped file instead: the
upload hands it the file's ranges that hold them and copies nothing of them; converted and repacked tensors, FITQ and
experts in per-expert slots are copied as before. Merged tensors stay merged (`attn_qkv_gate`, `ffn_gate_up_exps`, `hc_down_inject`, `ssm_beta_alpha`); the
kernels take views of them exactly as the reference does (`view2d`, `q4_ref.cpp:105`, and its layer setup), so the
split points are the reference's (for example `[gate | up]` rows of a merged expert, `q4_ref.cpp:1589`; `[beta |
alpha]`, `q4_ref.cpp:1007`; `[down rows | inject rows]`, `q4_ref.cpp:771`).

```cpp
// src/qwen4moe/gpu/q4a_mm.h
struct q4_wdesc {                    // one 2-D weight view on a device, or an expert table
    const uint8_t *         data          = nullptr;  // row 0 (2-D), or expert 0 when expert_stride != 0
    const uint8_t * const * experts       = nullptr;  // expert tiers: device table [n_expert], nullptr = not resident
    uint64_t                row_bytes     = 0;        // q4::row_bytes(type, n_in)
    uint64_t                expert_stride = 0;        // bytes between experts of a 3-D tensor
    uint32_t                type          = 0;        // ggml type id (q4_gguf.h T_*)
    int32_t                 n_in = 0, n_out = 0;      // values per row, rows
    float                   scale = 1.0f;             // F8_E4M3 per-tensor scale, applied after the dot
};
```

Small tensors (norm weights, `ssm_a`, `ssm_dt`, conv taps, HC norms) are uploaded as FP32 vectors (decoded once on the
host with `q4::dequantize_row`, bit-identical). The token embedding stays on the host when the VRAM plan is short of
room: its rows are decoded on the host into the step record (`E·4` bytes per input). The PLE table is never uploaded:
its rows are gathered on the host through the row cache of 4.10.

### 3.4 Weight types, in order

| Order | Types | Why |
| --- | --- | --- |
| 1 | Q4_K, Q5_K, Q6_K | the Q4_K_M/Q5_K_M mixes most 35B files will be published in (Q6_K for output and V in those mixes) |
| 2 | Q8_0 | Q8_0 files, and the format of many small tensors |
| 3 | IQ4_XS | the usual 4-bit MoE quant of the "UD"-style files |
| 4 | IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M, IQ1_S | what makes 35B fit in 12 to 16 GB (2.5 to 3.5 bits: 11 to 15 GB): the B580 and 16 GB cards; IQ1_M and IQ1_S for the smallest UD files (and PLE tables) |
| 5 | BF16, F16, F32 | unquantised files; router, HC and norm tensors are often kept at 16 or 32 bits |
| 6 | MXFP4 | `MXFP4_MOE` files (a tiny copy exists) |
| 7 | Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_NL | cheap once 1 to 6 exist (the same decoders as `q4_quant.cpp`); tiny copies exist |
| 8 | F8_E4M3 (+ `.scale`), NVFP4 | official FP8 releases and the FP8 PLE table; refused with a clear error until done |

Every decoder is bit-exact with `q4::dequantize_row` (4.1). A tensor of any other type stops the load: `tensor <name>:
type <type> is not supported by the <backend> backend`.

### 3.5 Activations and scratch

All activations are FP32, row-major, `[T][width]`, in the per-step scratch arena: the residual `res [T][hc][E]` (the
reference's layout `t·D + s·E + i`, `q4_ref.cpp:1745`), `cur`, `blk [T][E]`, `inject [T][hc]`, projections, and the
per-family temporaries named in section 4. The residual is the only activation that lives across layers. The arena's
size is the formula of 3.2: the attention partials and the indexer scores are sized for one 32-token sub-batch
(4.8.5, 4.8.7) and the logits for 64 rows, so no term grows with `T·n_ctx`.

### 3.6 KV cache and indexer keys

- Pages of `P = lcm(256, kp)` cells per sequence (256 for kp = 4 and 8, the values seen), from the persistent arena;
  a sequence's page table (device array) maps cell `c` to its page `c / P`. A page holds, for every QSA or dense
  layer of the device (and the MTP layer), K and V `[P][nkv][hd]` and the pooled keys `[P/kp][idim]` of its cells,
  all in the KV type, so a pool never straddles two pages. Layout and addressing: 4.14.
- K, V types: F16 (default, round to nearest even), Q8_0 (blocks of 32 along hd, quantised exactly as
  `q4::quantize_row(T_Q8_0)`: the same bits on every backend), F32 (parity tests: the reference keeps FP32,
  `q4_ref.cpp:1385`). Later: FP8 E4M3 and K8/V4 (plan 3A), each with its own bar against the F16 run.
- Indexer keys, in the KV type, as llama.cpp keeps them. Its indexer cache is a `llama_kv_cache` built with the
  context's `type_k`/`type_v` (`hidx.cpp:68-71`): a raw key goes in through `cpy_k` (`qwen4exp.cpp:843`) and is read
  back for pooling (`gather_key_gate`, `:849`), and the pooled keys are scattered into and gathered from the same
  cache (`:868-869`) before `ggml_lightning_indexer` (`:881`) converts them to FP32 (`to_float`, `ops.cpp:12721-12800`).
  So with the default F16 cache llama.cpp rounds the raw keys to F16 before the mean and the pooled keys to F16 after
  the norm and RoPE, and a Q8_0 cache quantises both. The engine does the same: a raw key is rounded to the KV type
  when it is written (F16 by `q4_f32_to_f16`, Q8_0 by the quantiser of K, FP32 with F32 KV) and the pool sums the
  rounded values; a pooled key is rounded the same way when it is written (4.8.3). No Hadamard rotation touches the
  indexer keys (in llama.cpp only a quantised attention K/V is rotated, 4.0). A 2^-11 relative change in the keys
  moves the scores by about 1e-4 relative, ten times the tie band of class S, so FP32 keys under an F16 cache would
  pick other pools than llama.cpp at ordinary steps. The pooled key is written when its pool completes (4.8.3); the
  raw keys of the pool still being filled are part of the per-sequence state (3.7), not of the pages: a pool is never
  computed from a partial block, and a cut goes through a restore point, which holds that block (`q4_backend.h`,
  "RESTORE POINTS"). Per input and QSA layer the pooled keys take `idim/kp` values: 64 B in F16 (128 B in F32).
- Cell positions `[n_ctx][3]` int32 (t, y, x) per sequence, for the dense mask and the pool RoPE rows.

### 3.7 Per-sequence state and restore points

One fixed block per sequence (the uncuttable part of `q4_backend.h`), FP32: per GDN layer the conv window
`[cd][dc − 1]` and the state `[Hv][S][S]` (row j is value dim j, column i key dim i, as `q4_ref.cpp:1111`); the PLE
conv history `[D][ple_hist]`; per QSA layer the raw keys of the unfinished pool `[kp][idim]` in the KV type (3.6:
rounded when written, as llama.cpp's cache holds them); `last_h [D]`; with MTP the MTP layer's own share. A restore
point is a copy of that block (66.2 MB for A35; 44,544 B for q4tiny-full with F16 KV, `test_dev_step`) in a
slot of a restore-point pool; `rp_take` and `seq_restore` are device-to-device copies on the compute queue, so they
are ordered with the steps without a host wait.

### 3.8 Queues and the per-step protocol

```cpp
// src/qwen4moe/q4_dev_step.h: built by the host, copied to the device once per step (16-byte aligned arrays)
struct q4_step {
    int32_t  T, n0;           // inputs in this step; the sequence length before it
    int32_t  slot;            // the sequence's state slot
    int32_t  n_out;           // logits rows wanted (0, 1 or T)
    int32_t  flags;           // q4_step_embd (embedding rows), q4_step_mtp (MTP block alongside), q4_step_repeatable
    int32_t  n_pools, pool0;  // complete pools after the step (QSA); first pool completed by it
    uint32_t off_tok;         // int32 [T]: token ids (the PLE image token for embedding rows)
    uint32_t off_pin;         // int32 [T][4]: input positions (t, y, x, z): cells, masks
    uint32_t off_rope;        // float [T][n_rot]: cos, sin pairs at the rotary position (4.5)
    uint32_t off_rope_pool;   // float [n_pools - pool0][n_rot]: at {pos, y, x, pos} of each new pool's first cell
    uint32_t off_embd;        // float [T][E]: embedding rows, or host-decoded token rows (3.3), or unused
    uint32_t off_ple;         // float [T][E]: PLE rows (4.10), or unused
    uint32_t off_out;         // int32 [n_out]: rows whose logits are wanted
    uint32_t off_mtp_h;       // float [D]: the MTP input of the step's first token (the previous step's last_h)
};
```

A step on the compute queue: copy the record (pinned slot → device) → the kernels of 4.13 → copy the logits rows
(device → pinned slot) → record an event. The host writes the next record into the other slot while the device runs,
and waits for the event by polling `event_done` (spin about 50 µs, then yield), never longer than 1 ms between polls
(HIP on Windows releases queued launches only when the host queries; plan Step 2). The record has a fixed capacity
(from `n_ubatch`), so a captured graph replays with only the bytes of the record changed. Its size, each array
16-byte aligned: `64 + T·(4 + 16 + n_rot·4 + 4) + n_new_pools·n_rot·4 + T·E·4·(embd) + T·E·4·(ple) + D·4·(mtp)`
bytes (tokens, positions, RoPE rows, output rows; RoPE rows of the pools the step completes; token rows when the
embedding stays on the host or for embedding inputs; PLE rows when the model has PLE; the MTP input `h`). Decode of
A35 (T = 1, n_rot 64, E 2048, at most one new pool) copies 8.8 KB up (the 8 KB PLE row dominates), 17.0 KB with the
token embedding on the host (B580), and 32 KB more when the MTP `h` is sent: at most 49.8 KB, about 2 µs on PCIe
4.0. Down: `V·4` bytes per logits row (993 KB for A35: about 40 µs); sampling then runs on the host (`q4_sampler`).

### 3.9 `q4_backend.h` on a GPU

| Call | On the device |
| --- | --- |
| `info()` | `name` "cuda"/"hip"/"sycl", `kv_type` "f16"/"q8"/"f32", experts total / in VRAM / in RAM from the tier plan |
| `memory()` | weights per tier; `state_per_seq` = the block of 3.7; `kv_per_input` = 3.6 per layer; restore points = slots × block |
| `seq_new` / `seq_free` / `seq_clear` | take or return a state slot and its pages; clear zeroes the state block (the reference starts from zeros, `init_state`, `q4_ref.cpp:593`) |
| `seq_copy(src, dst)` | device copies of the pages in use, the cell positions and the state block |
| `append(seq, in, opt)` | steps of at most `min(opt.chunk, n_ubatch)` inputs, ending at every `snap_at`; `logits_mode::last`: one row on the last step, `all`: every row, in steps of at most 64 inputs (a step returns at most 64 logits rows, which bounds the scratch: 3.2); `progress` after each step; MTP alongside when on (6.4) |
| `rp_take` / `seq_restore` / `rp_free` | copy of the state block into / out of a pool slot; restore also cuts the host's cell list and the page table to the point's length |
| `draft(seq, last, n_max, p_min, out)` | the MTP loop of 6.4 on the device; one copy back of the tokens and their count |
| `counters()` | expert-cache hits and lookups from the tier code; inputs run |

Errors: a device error throws `q4::error` with the call, the code and the kernel family; the sequences of that call
are then in an unknown state (the `q4_backend.h` contract).

### 3.10 The factory

`q4_backend.h` (another role's file) has only `make_cpu_backend`. Proposed addition, declared in `q4_dev.h` until
then and defined by whichever of `q4_gpu` or `q4_sycl` is linked (`Q4_WITH_CUDA`, `Q4_WITH_HIP`, `Q4_WITH_SYCL` tell
the program which):

```cpp
struct gpu_backend_options {
    std::vector<int>   devices;               // empty: every device of the built backend
    std::vector<float> split;                 // layer split proportions per device (empty: by free memory, 6.1)
    int64_t            n_ctx     = 4096;      // inputs a sequence may hold
    int32_t            n_seq_max = 4;
    uint32_t           n_ubatch  = 512;       // inputs per step at most
    std::string        kv_type   = "f16";     // "f16", "q8", "f32"
    bool               mtp        = false;    // MTP block alongside (draft())
    bool               repeatable = false;    // canonical paths only (5.3)
    bool               graphs     = true;     // capture decode steps (6.3)
    uint64_t           vram_reserve = 512ull << 20;  // bytes left free per device
    uint64_t           ram_experts  = 0;      // bytes of RAM for the expert tier (0: what the plan needs)
    int                lane_threads = 0;      // CPU lane threads (0: hardware threads − 1)
    int64_t            ple_cache_mb = -1;     // PLE row cache (4.10): -1 = min(512, RAM/16) MiB, 0 = none
};
std::unique_ptr<backend> make_gpu_backend(const model & m, const gpu_backend_options & opt);
```

## 4. Kernels

### 4.0 Conventions

- A family `X` has `gpu/q4a_X.h` (argument struct `q4a_X`), `gpu/q4k_X.h` (bodies), `gpu/q4g_X.cu` (CUDA/HIP entry
  points `q4k_X_entry<...>` and the launcher), `sycl/q4s_X.cpp` (the SYCL launcher). A body is
  `template <int NT, ...> Q4_DEV void q4k_X(const q4_item & it, unsigned char * lds, const q4a_X & a)`; the argument
  struct is passed by value (it is a SYCL kernel capture and a CUDA kernel parameter: at most 4 KB, pointers and
  scalars only).
- Launch shape: work-groups of NT threads (1-D), grid `(gx, gy, gz)`, LDS bytes. A "16-group" is 16 consecutive
  threads (`q4_group16`), the unit of the canonical reductions; NT = 256 gives 16 of them.
- Numerics: *canonical* means 5.3 and 5.4; *fast* means a variant allowed only with `repeatable` off.
- Tolerance classes, always against the stated CPU code on the same inputs (reference dumps in, compare out):

| Class | Bar |
| --- | --- |
| B | bitwise: every output has the same bits as the CPU canonical code (`q4_canon.h`), at widths 16, 32, 64 and SYCL 16, 32; an FP32 NaN only has to be a NaN (devices make different payloads: x86 0xffc00000, NVIDIA 0x7fffffff), while stored F16/BF16 values compare bit for bit, NaN included, since the conversions canonicalise it (R11) |
| P(ε) | per element: `\|y − y_ref\| ≤ ε·Σ_i \|a_i·b_i\|` over the products the element sums (a dot or a matmul row), ε = 1e-6 unless stated |
| U(n) | per element: `\|y − y_ref\| ≤ n` ulps of `y_ref` (elementwise math, norms); a value after RoPE in ulps of its rotated pair's magnitude `hypot(y_ref,i, y_ref,pair)` (`q4t::ulps_rot`): `x0·c − x1·s` can cancel, so its own ulps measure the cancellation, not the kernel |
| N(ε) | `‖y − y_ref‖₂ ≤ ε·‖y_ref‖₂` and `max \|y − y_ref\| ≤ 10ε·max \|y_ref\|` (composites: attention, GDN, whole layers) |
| S | selections: the same sets, except where the reference's k-th and (k+1)-th scores differ by at most 1e-5 relative; such a step is flagged and the test continues with the reference's selection (forced-selection mode, plan section 5) |
| F(ε) | fast path against the canonical path: N(ε) |

- Targets per KV type. The bars of section 4 that involve the cache (K, V, the indexer keys: 4.8, 4.11, G8, G11,
  G12) are written for **F32 KV**, against the reference's dumps: the reference keeps everything in FP32
  (`q4_ref.cpp:1385`; it has no KV type). **F16 and Q8_0 KV** change the stored values by their rounding (about
  2^-11 and 2^-8 relative), so a GPU run with them is never compared with those dumps under those bars. Instead:
  1. Kernel tests stay exact: the CPU twins (`q4c_*`) round K, V and the indexer keys through the same conversions
     (`q4_f32_to_f16` on the CPU, `q4::quantize_row(T_Q8_0)`), so class B holds at every KV type; and the attention
     and indexer outputs are compared, in their N and P classes, with an FP32 CPU evaluation that reads the same
     rounded cache, never with the dumps of an FP32-cache run.
  2. End to end, against llama.cpp: oracle runs (`tools/qwen4/oracle`, another role's tool, which has `--kv-type
     f16|q8_0` and `--fa`) with the same cache type for K and V, flash attention off (the setting the plan pins; with
     an F16 cache its non-FA CPU path also rounds q and the softmax probabilities to F16, the `vec_dot_type` of F16
     K and V, which the engine does not), and no Hadamard rotation on either side: llama.cpp rotates a quantised
     cache (`qwen4exp.cpp:970-977`, `:1011-1013`) and the engine does not, so Q8_0 runs set
     `LLAMA_ATTN_ROT_DISABLE=1` in the oracle's environment (its default keeps the rotation for quantised caches).
     The bars for these runs are measured from them (worst of three seeds × 600 inputs on each tiny model, times
     4, recorded with the measured value, as plan section 5 asks) before the tests are frozen; class S gets a tie
     band per KV type from the measured score error (start: 1e-5 for F32, 1e-3 for F16, 1e-2 for Q8_0, relative).
  The alternative, the reference owner's choice (issue 9.16): a KV-rounding option in `q4_ref` (K, V and the
  indexer keys rounded through the KV type when written), after which the F32 machinery (dumps, N bars) applies to
  F16 and Q8_0 as well.
- The N bars are provisional until checked at real size: the tiny models have E ≤ 256, while an A35 layer sums dots
  of D = 8192 terms in an order other than the reference's. Before a package freezes its bars it runs its layer
  tests once on random layers of A35 shape (E 2048, D 8192, hd 256, idim 128, nff 512, S 128) against the
  reference, and widens, with the measured value recorded, any bar the measurement exceeds.

### 4.1 Decoders (`gpu/q4k_decode.h`)

```cpp
template <uint32_t TYPE> struct q4d {      // one specialisation per type of 3.4
    static constexpr int QK;               // values per block (32 or 256; 1 for F32/F16/BF16)
    static constexpr int BYTES;            // bytes per block
    static constexpr int RUN;              // the longest run of values that shares one scale (32 or 16)
    template <int N>                       // N = 1, 2, 4, 8, 16, 32 consecutive values, i0 % N == 0, inside one block
    Q4_DEV static void run(const uint8_t * block, int i0, float (&v)[N]);
};
```
- **Spec**: ggml's `dequantize_row_*` (`ggml/src/ggml-quants.c`: Q4_K :1539, Q5_K :1741, Q6_K :1949, Q8_0 :556,
  IQ4_XS :2759, IQ3_S :2623, IQ3_XXS :2591, IQ2_XXS :2504, IQ2_XS :2532, IQ2_S :2559, MXFP4 :572, Q2_K :970, Q3_K
  :1315, Q4_0 :462, IQ4_NL :2741, NVFP4 :592; F16 and BF16 `ggml/src/ggml-impl.h:439`, `:709`), which
  `q4::dequantize_row` reproduces bit for bit (`quant_goldens.bin`).
- Bit-exact with `q4::dequantize_row` (`src/qwen4moe/q4_quant.cpp`): the same operations in the same order, no
  contraction (scale products like `d·sc` then `·q`, `− dmin·m` are separate roundings exactly where the CPU code has
  them). Lattice tables (IQ2/IQ3 grids, IQ4 values, MXFP4 values) come from `third_party/ggml/ggml-common.h`, which
  compiles on all four toolchains as device constants (`GGML_COMMON_DECL_CPP` with `GGML_COMMON_IMPL_CUDA` / `_HIP` /
  `_SYCL` / `_CPP`; verified).
- Test launcher `q4k_decode_rows` (grid = rows, NT 64) writes whole rows. Tolerance B against `q4::dequantize_row` on
  `quant_goldens.bin`, on 4096 random blocks per type (all exponents, NaN/inf scales) and on every tensor of the 15
  quantised tiny copies.

### 4.2 GEMV, T = 1 to 8 (`gpu/q4k_gemv.h`; the argument struct in `gpu/q4a_mm.h`)

```cpp
struct q4a_mm {
    q4_wdesc      w;
    const float * x;  int32_t ldx;      // [T][ldx] activations
    float *       y;  int32_t ldy;      // [T][ldy]
    int32_t       T;                    // columns
    float         alpha = 1.0f;         // epilogue scale (1/hc for the HC down projection)
    int32_t       epi = 0;              // q4_epi_none, q4_epi_scale (v·alpha), q4_epi_col (v·col_scale[t]),
                                        // q4_epi_scale_silu_lo (rows < n_lo: silu(v·alpha), others v·alpha)
    int32_t       n_lo = 0;             //   the split row of q4_epi_scale_silu_lo
    float *       y2 = nullptr;  int32_t ldy2 = 0;  // rows >= n_lo go here (the HC inject), when set
    const float * col_scale = nullptr;  // q4_epi_col: y = v·col_scale[t] (the shared expert's sigmoid gate)
    const int32_t * cols = nullptr;     // gather/scatter: column t reads x row cols[t] and writes y row cols[t]
    const int32_t * tiles = nullptr;    // grouped GEMM (4.7): [n_tiles][3] = expert, first column, columns (≤ 64)
    int32_t       n_tiles = 0;
};
```
- `q4k_gemv<NT = 256, TYPE, TC>`, TC ∈ {1, 2, 4, 8} (T rounded up; extra columns are computed, not stored). Grid
  `(⌈n_out/16⌉, 1, 1)`, LDS 0 (x is read through the cache).
- 16-group g owns row `r = 16·bx + g`. With `Lr = q4_seg_len(n_in)` (≤ 32, a power of two, so a segment never
  crosses a block), lane l walks the segments `s = l, l + 16, ...`: decode the Lr values of segment s
  (`q4d<TYPE>::run<Lr>`), then for each column one `q4_fma` per value in increasing order into its own accumulator.
  Then `q4_sum16` per column, the epilogue in the reference's order (`v·alpha`, then `silu`), lane 0 stores.
- Canonical, class B against `q4c_gemv_row` (`q4_canon.h`). Against the reference `matmul` (`q4_ref.cpp:654`, `dot`
  `q4_ref.cpp:43`; epilogues `q4_ref.cpp:771-798`): P(1e-6) (the proof measured 6.3e-9).
- **Spec**: every projection is `build_lora_mm` (`graph.cpp:1908`), a `ggml_mul_mat` of the weight with FP32
  activations; the epilogues are the graph's next ops (`qwen4exp.cpp:384-393`, `:1271`). ggml's CPU backend first
  converts the activations to the weight type's `vec_dot_type` (Q8_K, Q8_0, ...; `ggml-cpu/ggml-cpu.c:1365-1366`,
  `:1419`), which the FP32 reference and our canonical path do not: that difference sits in the reference's own
  tolerance against llama.cpp, not in the GPU's.
- Fast `q4k_gemv_q8<TYPE, TC>` (repeatable off): activations quantised once per step by `q4k_quant_q8<NT = 256>`
  (method `quant_q8`, one 16-group per block of 32 values) to blocks of 32 int8 with an FP32 scale and sum (as
  llama.cpp's MMVQ idea, our own layout), dot via `q4_dp4a` (sm_61+, gfx906+ `sdot4`,
  RDNA3+ `sudot4`; portable fallback). Bar: `|y − y_canon| ≤ 2^-7·Σ_i |w_i|·m_b(i) + 1e-6·Σ|w_i x_i|`, m_b the max
  |x| of the block of x_i. Goal (Step 9): 70 % of DRAM bandwidth; the canonical path 50 %.

### 4.3 GEMM, T > 8 (`gpu/q4k_gemm.h`, fast paths in vendor files)

- Canonical `q4k_gemm<NT = 256, TYPE>`: tile 64 rows × 64 columns per work-group, grid `(⌈n_out/64⌉, ⌈T/64⌉)`. Per
  k-round of `16·Lr` values the work-group decodes its 64 weight rows into LDS (FP32, segment stride Lr + 1 to avoid
  bank conflicts) and stages 64 columns of x; thread (group g, lane l) keeps the chain of slot l (5.3) for a 4 × 4
  micro-tile of outputs, so each output's 16 chains and their order are exactly the GEMV's, and the final combine is
  `q4_sum16`. LDS 2 × 64 × 16·(Lr + 1)·4 bytes ≤ 2 × 33.8 KB, so for Lr = 32 the round is split in two halves of 8
  segments (the chain order does not change). About 25 % of FP32 peak (LDS-bound).
- Class B against `q4k_gemv` column by column (a token's result does not depend on T or on its place in the batch),
  so P(1e-6) against `matmul` follows.
- Fast paths (repeatable off), F(2e-3) with F16 inputs, F(1e-2) with BF16 or int8:
  - NVIDIA: sm_70 WMMA 16×16×16 F16 → F32 (the V100s, the only NVIDIA cards on hand); sm_80+ `mma.sync` m16n8k16
    F16/BF16; sm_89/sm_120 FP8 later. `gpu/q4k_mma_nv.h`.
  - AMD: RDNA3/3.5/4 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`; gfx1151 on sun has it), CDNA MFMA.
    `gpu/q4k_mma_amd.h`.
  - Intel: `joint_matrix` 8×16×16 at sub-group 16 (Xe2) through `sycl/q4s_xmx.h`, AOT only (SYCL_TOOLCHAIN.md: with
    spir64 in the target list it does not compile; `if_architecture_is` in an all-AOT build).
  - F16 overflows above 65504: the conversion kernel picks one power of two per activation column (token) over the
    whole of K, `2^-e` with the smallest e ≥ 0 that brings the column's max |x| to at most 2^14, scales the column by
    it (exact), and the epilogue multiplies that column's outputs by `2^e`. One scale per column (and likewise one
    per weight row, for a row whose decoded values exceed 2^14) is what an epilogue can undo: tiles along K are
    summed into one accumulator, so a scale per 16 × 16 tile could not be removed at the end.

### 4.4 RMSNorm and its variants (`gpu/q4k_norm.h`)

```cpp
struct q4a_norm {
    const float * x;  int32_t ldx;    // rows of n values
    float *       y;  int32_t ldy;
    int32_t rows, n;
    float   eps;
    const float * w = nullptr;  int32_t w_groups = 1;  // y *= w[(row % w_groups)·n + i]: grouped (hc streams)
    float   post = 1.0f;          // then y *= post (GDN L2 norm: 1/sqrt(S))
    const float * z = nullptr;  int32_t ldz = 0;       // gated: y *= sigmoid(z) (GDN output)
    const float * rope = nullptr; int32_t rope_ld = 0, rope_rows_per = 1, n_rot = 0;  // then IMRoPE (4.5)
};
```
- `q4k_norm<NT = 256>`: one 16-group per row, grid `(⌈rows/16⌉)`. `ss = canonical dot(x, x)`; `mean = ss / n`;
  `scale = 1 / q4_sqrtf(mean + eps)`; `y = x·scale`; then, each a separate rounding in this order, `·w`, `·post`,
  `·sigmoid(z)`, RoPE. These are the reference's steps (`rms_norm_row`, `q4_ref.cpp:59`; grouped `q4_ref.cpp:753`
  and `:907`; L2 `q4_ref.cpp:1087`; gated `q4_ref.cpp:1143`; per head `q4_ref.cpp:1344`, `:1361`).
- The reference sums the squares in double; ours is the FP32 canonical dot: U(4) against the reference, B against
  `q4c_norm`.
- **Spec**: `build_norm(..., LLM_NORM_RMS)` (`graph.cpp:2026-2034`) is `ggml_rms_norm` times the weight;
  `ggml_rms_norm` sums the squares in `ggml_float` (double), `mean = sum/n` in float, `scale = 1/sqrtf(mean + eps)`
  (`ops.cpp:4263-4270`). Uses: the HC norm grouped over one stream with an `[E][hc]` weight (`qwen4exp.cpp:375`),
  q and k norms per head (`:1042`, `:1052`), indexer norms (`:859`, `:875`), PLE norms (`:1454-1460`, `:1477-1480`),
  MTP `hnorm`/`enorm` (`:642`, `:645`); the GDN L2 norm is `rms_norm(x, eps/n)·(1/sqrt(n))` (`models.h:14`, used at
  `qwen4exp.cpp:1203-1204`), and the gated norm is `rms_norm·w·sigmoid(z)` (`qwen4exp.cpp:714-724`, used at
  `:1216`; Qwen3.5 had silu there).

### 4.5 IMRoPE (host rows, device rotation)

- The host computes the cos/sin row of each rotary position with a copy of the reference's arithmetic, in
  `q4_dev_step.cpp` (`q4_rope_row(const q4_rope_params &, const int32_t p[4], float * row)`): per pair `i0`, the
  sector `(i0/2) % Σsec` picks the t, h, w or e component (`q4_ref.cpp:698`), YaRN mixing and `mscale`
  (`:714`), `cos·mscale`, `sin·mscale`, and every component multiplied by `theta_scale` once per pair (an
  iterated product, `:725`, not a power). The same libm on the same machine gives the reference's bits: class B
  against the dumps `Qcur`/`Kcur` from `Qcur_normed`/`Kcur_normed` (a layer dumps `Kcur` twice: the raw projection,
  `:1356`, then the rotated keys, `:1382`; the test takes the second).
- Rotary positions: a token at p uses `[p, p, p, 0]`; an embedding row its own four components, read as `[z, y, x, t]`
  for a "zyxt" model (`q4_ref.cpp:2215-2217`, `:2223-2224`); a pool uses `[pos, y, x, pos]` of its first cell
  (`:1219-1223`).
- The device applies NeoX halves inside the norm kernels: `x0' = x0·c − x1·s`, `x1' = x0·s + x1·c` on pairs
  `(i, i + n_rot/2)`, no FMA (`rope_apply`, `q4_ref.cpp:733`). Dimensions past n_rot are untouched.
- **Spec**: `build_rope` (`graph.cpp:1878`) → `ggml_rope_multi` (`graph.cpp:1859-1868`) in IMRoPE mode; the cache
  rows are `ggml_mrope_cache_init` (`ops.cpp:6351-6420`: sector `(i0/2) % Σsec`, the interleaved t/h/w choice at
  `:6387-6396`) with `rope_yarn` (`ops.cpp:6318`), and the rotation is `rotate_pairs` (`ops.cpp:6423`). Applied to
  q and k after their norms (`qwen4exp.cpp:1065-1066`), to the indexer queries (`:876`) and to new pooled keys at
  the pool position (`:862`; `new_pool_pos` = `(pos, y, x, pos)` of the pool's first cell, `hidx.cpp:884-890`).

### 4.6 Hyper-connections (`gpu/q4k_hc.h`)

hc_mix (`q4_ref.cpp:748`), per sub-block (attention, FFN, head):
1. `xn = norm(res rows, w = hc norm, w_groups = hc)`: 4.4 over `T·hc` rows of E (`:753`).
2. `mm(w_di or w_down, xn)`, n_in = D, `alpha = 1/hc`, `epi = q4_epi_scale_silu_lo`, `n_lo = n_out − hc` (merged:
   the inject rows go to `y2 = inject`) or `n_lo = n_out` (separate `w_down`; then `mm(w_inj, xn)` with
   `alpha = 1/hc` writes inject) (`:771-798`, `:818`).
3. `q4k_hc_up_mix<NT = 256>`: 16-group per output element i of one token; it computes the hc dots of rows
   `s·E + i` of `w_up` against `lo` (n_in = R, canonical), then `sum = Σ_s xn[s][i]·sigmoid(g_s)` in stream order,
   mul then add, and `mixed[i] = (1/hc)·sum` (`:802-813`). Grid `(⌈E/16⌉, T)`.
- `q4k_hc_combine`: `w = sigmoid(inject[t][s])·2`, `res = blk·w + res`, mul then add (`hc_combine`, `:827-837`).
  Grid over `T·D/256`. Elementwise: B against the reference except the sigmoid, U(2).
- Bars: `hc_mixed`, `hc_inject`, `hc_combine` dumps N(1e-6) against the reference and against the oracle; B only
  against `q4c_*` (the oracle's fused ops round differently, below).
- **Spec**: `build_hc_mix` (`qwen4exp.cpp:361-428`): grouped RMSNorm with the `[E][hc]` weight (`:375`); merged
  `[down | inject]` matmul scaled by `1/hc` before the split (`:381-389`), or separate `down` (`:391`) and `inject`
  (`:422-425`) each scaled by `1/hc`; `silu(lo)` (`:393`); `gate = w_up·lo` (`:394`); `xn·sigmoid(gate)`, the streams
  summed in order 0, 1, ..., then `·1/hc` (`:405-418`). `build_hc_combine` (`:430-458`): `w = 2·sigmoid(inject)`
  (`:439-440`), `res + b·w` (`:453`). The residual starts as hc copies of the embedding (`:499-505`); per layer:
  PLE, attention mix, attention or GDN, combine, FFN mix, FFN, combine (`:507-563`); the head mix has no inject and
  is the output norm (`:576-582`). The reference and the kernels follow these unfused formulas.
- **What the oracle runs**: at `c1ba741d` the fused HC ops are the default, not an option: `fused_dsv4_hc_pre`,
  `_comb` and `_post` are on (`llama-context.cpp:309-311`, resolved at `:708-710`) and stay on for the CPU. So every
  layer's mix (`il ≥ 0`) is `ggml_dsv4_hc_pre_gated` (`qwen4exp.cpp:398-403`; CPU kernel `ops.cpp:11697`) and every
  layer's combine `ggml_dsv4_hc_post` (`:443-446`; `ops.cpp:11777`); the trunk's head mix (`il = −1`, `:577-579`) is
  unfused, the MTP head mix (`il ≥ 0`, `:669-671`) fused. The fused CPU kernels multiply and add in scalar code
  (`1/(1 + expf(−g))` and `sum += xv·wv` in the mix, `xv·pv` then `+ rv` in the combine), which GCC's default
  `-ffp-contract=fast` may turn into FMAs in a `-march=native` build, so the oracle's `hc_mixed` and `hc_combine`
  dumps can differ from the unfused graph's in the last bits. The N(1e-6) bars absorb that; no B or U claim is made
  against the oracle's HC dumps.

### 4.7 MoE (`gpu/q4k_moe.h`)

Router, per token (`ffn_layer`, `q4_ref.cpp:1458`):
```cpp
struct q4a_router {
    const float * logits; int32_t ld;     // [T][ne] from mm(ffn_gate_inp)
    const float * sg_logit;                // [T] from mm(ffn_gate_inp_shexp), the shared expert's gate (one row)
    int32_t T, ne, k0, n_groups, n_group_used;
    int32_t * sel;  float * wts;           // [T][k0]
    float *   sg;                          // [T]: sigmoid(sg_logit)
    int32_t * counts;                      // [ne] (prefill dispatch), or nullptr
};
```
- `q4k_router<NT = 256>`, one work-group per token (grid `(T)`), LDS 4·ne·2 bytes. Softmax with scale 1: max, then
  `e = q4x_expf(x − max)`, sum by the canonical dot with ones, `p = e·(1/sum)` (`:1470`, `softmax_inplace`
  `:72`). Groups (if ng > 1): per group the two largest p, `p1 + p2` (the reference's double sum of two floats rounds
  to the same float), keep the ngu best groups, others −inf (`:1476-1510`). Top-k0 over the masked p: k0 rounds of a
  block arg-max with the total order (p descending, index ascending) (`:1514-1527`). Weights: p of the chosen
  (unmasked) experts; their sum over all k0 slots in slot order in a float pair (`TwoSum` per addition, about 48
  bits) rounded once to float, which equals the reference's double sum rounded to float except when the exact sum
  lies within about 2^-48 of a rounding midpoint; `max(sum, 6.103515625e-5f)`, `w_j = p_j / clamp`
  (`:1532-1556`). The shared gate `sg = sigmoid(sg_logit)` (`:1666-1670`).
- Bars: probabilities U(8); selection S (the reference sorts with `std::sort`, which has no defined tie order; ours is
  the total order); weights U(8).

Shared expert, through the generic kernels (its weights may have another type than the routed experts', so it is not
fused with them): `mm(ffn_up_shexp)`, `mm(ffn_gate_shexp)`, `q4k_swiglu` (`a = silu(g)·u`, the elementwise family of
G5, `:1659`), `mm(ffn_down_shexp)` with the epilogue `q4_epi_col` (`y = v·sg[t]`, `:1663-1674`) → `sh [T][E]`.

Routed experts, decode (T ≤ 8):
- `q4k_moe_up<NT = 256, TYPE>`: grid `(⌈nff/16⌉, k_il, T)`; column block j is expert `sel[t][j]`. A 16-group
  computes the gate row i and the up row i (merged: rows i and nff + i of `[gate | up]`, `:1589`) against `cur[t]`,
  canonical, then `act = silu(g)·u` (`:1603-1608`). Only the first `k_il = min(k0, n_expert_used[il])` slots are
  computed: the reference computes k0 but sums k_il (`:1462`, `:1642`).
- `q4k_moe_down<NT = 256, TYPE>`: grid `(⌈E/16⌉, T)`. A 16-group owns output row r: for j = 0 .. k_il − 1,
  `d_j = dot(down_{e_j}[r], act_j)` when expert `e_j` is resident, else `d_j = lane[t][j][r]` (the CPU lane's dot,
  6.2); `v_j = d_j·w_j`; `moe = (j == 0) ? v_0 : moe + v_j` (slot order, `:1631-1645`); `out = moe + sh[t][r]`
  (`:1680`). Each `d_j` is one canonical dot, so the CPU lane may compute any of them and the sum is the same.
- Expert pointers come from the tier table (`q4_wdesc::experts`, nullptr = not resident).
- Fast wide-row decode (`MAYA_Q4_GPU_MOE_WIDE`, default `1` on CUDA and HIP; `0` turns it off): decouples routed-expert
  gate/up and down dispatch from the shared-memory tile budget so wider quant types (`IQ4_XS`, `IQ4_NL`, `Q5_K`,
  `Q6_K`, `Q8_0`) run through zero-LDS fast MoE kernels during decode (`T <= 8`). Ignored under `--repeatable`, which
  always stays on the canonical path.
- FITQ and shared-kernel switches (`src/qwen4moe/q4_gpu_caps.h`, `q4_dev_backend.cpp`; user-facing table in
  `docs/qwen4moe/FITQ.md`, "Switches"). None of them is active under `--repeatable`:
  - `MAYA_Q4_GPU_FITQ_FAST` (default `1`; `0`: FITQ weights through the canonical FP32 products instead of the A8
    dp4a / FP16 tensor-core path; `DENSE8` and `KERNELS2` stay as they are);
  - `MAYA_Q4_GPU_KERNELS2` (`auto` | `on` | `off`, default `auto` = on for FITQ, off for GGUF, which so stays
    bit-identical to v1.2.8): the rebuilt shared kernels (BF16 decode GEMV and prompt GEMM, HC mix, attention, the
    draft head's vocabulary prefix); their rounding can differ in the last bits from the canonical kernels;
  - `MAYA_Q4_GPU_DENSE8` (`auto` | `on` | `off`, default `auto` = on for FITQ, off for GGUF): raw 2-D BF16 matrices
    (not the token embedding or the output heads) converted at load to 8-bit group-128 rows (`T_I8G128`), half the
    VRAM, slightly different arithmetic;
  - `MAYA_Q4_GPU_DRAFT_VOCAB` (`auto` | `off` | `N`, default `auto`): the MTP draft head scores an adaptive prefix of
    the vocabulary (slab-aligned to 128, widened on a miss), only with `KERNELS2` on; drafts are verified, so the
    tokens do not change;
  - `MAYA_Q4_GPU_EXPERT_SWAP` (`auto` | `on` | `off`, default `auto` = on, GGUF included): routed experts placed by
    use (`q4_dev_tiers.h`), the counts kept as `expert-profile-<quant>.bin` beside the calibration store; same bits
    (lane parity B);
  - `MAYA_Q4_GPU_RAM_EXPERTS` (`auto` | `cpu` | `gpu`, default `auto`): RAM-held FITQ experts read by the device or
    computed by the host, measured once and kept in the calibration store; same bits;
  - `MAYA_Q4_FITQ_IMMA` and `MAYA_Q4_DENSE8_IMMA` (`auto` | `on` | `off`, default `auto`; the second follows the first
    when unset): INT8 IMMA tensor-core products on CUDA compute capability 8.0 and newer, bit-identical to the dp4a
    path, behind a per-device start-up self-check that falls back to dp4a when it fails;
  - `MAYA_Q4_SM75_TC` (`auto` | `on` | `off`, default `auto`): on compute capability 7.5 (m16n8k8 `mma.sync`), the
    chunked DeltaNet WY kernels and the QSA score kernel of that generation, behind a self-check against the general
    path at the first FITQ load (`gpu/q4k_sm75_tc_check.h`); a failed check, or a temporary allocation failure during
    it, keeps the general path (start line `hmma1688:fallback`); a GGUF load runs no check and keeps the general path.
    On 7.5 the FITQ prompt products and the dense prompt products have no variant of their own: the V100 kernels are
    built for [7.0, 7.5) only, so 7.5 takes the general kernels;
  - `MAYA_Q4_GPU_EXPERT_LEND` (`auto` | `on` | `off`, default `auto` = on for FITQ, off for GGUF; only with placement
    by use): the prompt chunks' scratch while short steps run, and the KV pages no sequence holds, lent to the tiers as
    blocks for staged experts, taken back before a step that needs them; with it, a FITQ model's prompt chunk comes
    from the sizes (`chunk_from_sizes`) unless `--prefill-chunk` or `MAYA_Q4_GPU_UBATCH` sets it. Same bits;
    `MAYA_Q4_GPU_EXPERT_LEND_CHECK=1` compares every staged expert with its RAM copy after each step;
  - `MAYA_Q4_GPU_KV_RAM` (unset: automatic; `1`: always; `0`: never; GGUF and FITQ, one card and the layer split): the
    KV pages in pinned RAM. Automatic: only from a 64K context, and then only when the device's fixed weights do not
    fit beside them or when `q4_kv_to_ram` (`q4_dev_tiers.h`) finds that the experts they would displace cost more bus
    traffic a token of a prompt chunk than the pages (`kv / sequences / chunk`), and the pin budget holds them. The
    experts' cost follows the forward's own path (`q4_dev_forward_tables_batched`): read once a chunk through their
    tables (FITQ today: `displaced / chunk`), or once a pick on the per-slot path (GGUF today:
    `displaced · k / n_expert`), so in practice a FITQ model keeps its pages in VRAM and a GGUF model moves them where
    it did before.
    The full list of switches: `docs/qwen4moe/SWITCHES.md`.

Routed experts, prefill (T > 8): `q4k_moe_count` (integer atomics into `counts`), `q4k_moe_scan<NT = 256>` (one
work-group: the exclusive prefix sum of `counts` over the experts, and the tile list), `q4k_moe_fill` (slot
lists per expert, cut into tiles of at most 64 slots: at most `⌈T·k_il/64⌉ + ne` tiles), then one grouped launch of
the canonical GEMM of 4.3 for gate/up (`q4a_mm::tiles`, `cols`: grid `(⌈n_out/64⌉, n_tiles)`, the expert's weights
from the tile), `q4k_swiglu`, and one for down, which writes each slot's `d` row into the `lane` buffer `[T][k][E]`;
then `q4k_moe_down` in its combine-only form (every `d_j` from the buffer). A slot's result does not depend on where
it lands in the lists, so the fill needs no ordering.
- Bars: `ffn_moe_*` dumps P(1e-6) per matmul, `ffn_out` N(1e-6); lane parity B (any expert on the CPU lane or the
  GPU gives the same `ffn_out` bits).
- **Spec**: `build_layer_ffn` (`qwen4exp.cpp:1227-1281`) calls `build_moe_ffn` with softmax gating, `norm_w = true`
  and `hparams.expert_weights_scale` (`:1239-1250`), which this architecture never reads, so it stays 0 and no scale
  is applied (`graph.cpp:2569`). In `build_moe_ffn` (`graph.cpp:2409`): softmax of the router logits
  (`:2454-2457`; `ops.cpp:6023-6039`: max, `expf`, the sum in double, `·(1/sum)`); group-limited routing when the
  file has `expert_group_count` (read for every architecture, `model.cpp:1629-1630`): a group's score is the sum of
  its top two probabilities, the best `n_group_used` groups stay and the rest become −inf (`:2494-2516`); top-k by
  `ggml_argsort_top_k` (`:2522`); weights = the chosen probabilities (`:2538`), divided by their sum clamped to at
  least 6.103515625e-5 (`:2547-2566`); merged `[gate | up]` rows split at n_ff (`:2612-2626`); `silu(gate)·up`
  (`:2653-2678`); down (`:2748`); `·weight` (`:2788`); the expert outputs added in slot order over the first
  `n_expert_used(il)` slots (`:2802-2823`). Shared expert: `build_ffn` with `silu(gate)·up` (`qwen4exp.cpp:1255-1261`,
  `graph.cpp:2237-2261`), times `sigmoid(ffn_gate_inp_shexp·x)` (`qwen4exp.cpp:1265-1271`), added to the routed sum
  (`:1274`). A layer without `ffn_gate_inp` would be a dense FFN (`:1228-1237`); the engine is MoE-only and refuses
  such files at load.

### 4.8 QSA attention (`gpu/q4k_attn.h`, `gpu/q4k_qsa.h`)

4.8.1 Projections: `mm(wq)`, `mm(wk)`, `mm(wv)`, three GEMVs of the same input; `wq` gives per head `[q_h | gate_h]`
(`q4_ref.cpp:1331-1338`). Spec: `qwen4exp.cpp:268-269` (`wq` holds `[q | gate]` interleaved per head), `:1033-1039`
(the q view, stride 2·hd per head), `:1045-1053` (k, v), `:1055-1059` (the gate view). `attn_qkv_gate` is the GDN's
`[qkv | z]` (4.9), not an attention tensor; `build_layer_attn` reads only `wq`, `wk`, `wv`, so a fused `attn_qkv`
(which `create_tensor_qkv`, `model.cpp:4210`, would accept) cannot occur in a working file.

Spec of the whole QSA layer: `build_layer_attn` (`qwen4exp.cpp:1018-1093`) with `build_qsa_sel` (`:821-956`) and
`build_attn_qsa` (`:959-1016`); the indexer cache layout (raw key | pooled key per cell) and the pool bookkeeping are
`llama-memory-hybrid-idx.cpp`: pools are runs of kp consecutive cells in sequence order (`hidx.cpp:449`), a pool's
pooled key lives in the row of its last member (`hidx.cpp:872`), and `n_pool` is padded to `kpool_pad` =
`max(64, round_up(n + 1, 64))` (`hidx.cpp:364-367`).

4.8.2 `q4k_attn_prep<NT = 256>`: one 16-group per (token, q head) and per (token, kv head), grid
`(⌈(nh + 2·nkv)/16⌉, T)`. q: norm (eps) `· q_norm`, RoPE → `q [T][nh][hd]`; gate copied to `gate [T][nh][hd]`; k:
norm `· k_norm`, RoPE → K page at cell `n0 + t`; v → V page (`:1344-1389`). Conversion to F16 (round to nearest even,
`q4_f32_to_f16`) or Q8_0 (as `q4::quantize_row`) or F32. Bars: `Qcur`, `Kcur`, `Vcur` U(4); stored K/V B against the
CPU conversion of those. Spec: `qwen4exp.cpp:1042` (q norm per head), `:1052` (k norm), `:1065-1066` (IMRoPE),
`:1055-1059` (the gate); K and V go into the attention cache in its type (F16 by default).

4.8.3 Indexer keys and pools (`:1184-1228`): `mm(idx_k)` gives raw keys `[T][idim]` in FP32, each then rounded to
the KV type (3.6: F16 by `q4_f32_to_f16`, Q8_0 by the quantiser of K, unchanged with F32 KV). `q4k_qsa_pool<NT =
64>`, one 16-group per pool completed by the step (`pool0 .. n_pools − 1`), grid `(⌈n_new/4⌉)`: the members come
from the state's unfinished block (cells before n0, stored in the KV type) and the step's rounded raw keys, read back
as FP32 (exact); `acc = k_first`, then `acc = acc + k_m` for the next members in order, `acc = acc·(1/kp)`, norm
(eps), `· idx_k_norm`, RoPE at the pool row; the pooled key is rounded to the KV type and written. The new unfinished
block (rounded raw keys) goes back to the state. Bars with F32 KV: `indexer_pool_k_new` U(4) (only the norm's sum
differs from the reference), `indexer_k` likewise; with F16 and Q8_0 KV, the stored keys B against the CPU twin that
rounds the same way, and the end-to-end targets of 4.0. Spec: the raw key `index_k_proj·x` is stored without norm or
RoPE into the indexer cache, in its type (`qwen4exp.cpp:837-843`, `cpy_k` at `:843`), and read back from it for
pooling (`gather_key_gate`, `:849`); the members of each new pool are summed in member order, then scaled by `1/kp`
(`:852-858`), normed with `index_k_norm` (`:859`), rotated at `new_pool_pos` (`:862`, `hidx.cpp:884-890`) and
scattered into the same cache (`:868-869`); new pools are those the ubatch completes (`hidx.cpp:858-897`); the
stale and regroup rules of `hidx.cpp:386-480` (a cut inside a pool, a restore) are what the state's unfinished block
and the restore points of 3.7 reproduce.

4.8.4 Indexer queries (`:1230-1248`): `mm(idx_q)` → `[T][ih][idim]`, then 4.4 per head with `idx_q_norm` and RoPE at
the token row. Bar: `indexer_q` U(4). Spec: `qwen4exp.cpp:873-877`.

4.8.5 Scores `q4k_qsa_score<NT = 256>` (`:1250-1270`), per sub-batch of at most Ta = 32 tokens of the step (the
score, top-k and attention launches of 4.8.5 to 4.8.7 run sub-batch by sub-batch, so their scratch is sized for Ta
tokens, not T: 3.2): grid `(⌈n_pools/64⌉, Ta)`, LDS `ih·idim·4` (token's queries; 2 KB for A35). Scores
`[Ta][kpool_pad(n_pools)]` FP32 in scratch. Each 16-group scores 4 pools; for pool p < nv(t) = `min(n_pools,
(n0 + t + 1)/kp)`: for h = 0 .. ih − 1, `d = dot(q_h, k_p)` (canonical; `k_p` read in the KV type and converted to
FP32, exact for F16, `d·q` per value for Q8_0 as `q4::dequantize_row`), `s = s + max(d, 0)·wgt` (mul then add,
`wgt = 1/sqrt(idim)` rounded as the reference), score `s + 0.0f`; other pools −inf. A token's scores, selection
and attention depend only on its own row, so the cut into sub-batches changes no bit. Bar: `indexer_score` P(1e-6)
per pool over Σ_h Σ_i |q_hi k_pi|·wgt (F32 KV; 4.0 for the others).
Fast (prefill): MMA over (tokens × heads) × pools, F(2e-3), and its selections S against the canonical scores.
Spec: `ggml_lightning_indexer` with every head weight `1/sqrt(idim)` (`qwen4exp.cpp:879-883`): score = Σ_h
`max(q_h·k, 0)·w[h]` + mask (`ops.cpp:12794-12797`); a pool is visible to a token when it ends at or before it,
`nv = min(pools, (rank + 1)/kp)` (`hidx.cpp:937-954`).

4.8.6 Top-k `q4k_qsa_topk<NT = 512>` (`:1272-1299`): grid `(Ta)` per sub-batch, LDS 16 KB. `n_top =
min(kpool_pad(n_pools), top_k/kp)` (`kpool_pad`, `:226`). Radix select on the order-preserving 32-bit key of the score
(two passes of 11 bits and one of 10), ties broken by ascending pool index (a total order; the reference's
`std::partial_sort` plus the swap of the first two has no defined tie order). Keep the valid pools (index < n_pools,
score > −inf), sort them ascending (bitonic in LDS), write `pools [T][n_top]`, `n_sel [T]`, and the tail length `(n0 + t
+ 1) % kp`. Bar: S against `indexer_top_k`/`indexer_sel`; on q4tiny-sparse (2 of up to 150 pools picked) every step is
checked. Spec: `n_top = min(n_pool, top_k/kp)` with `n_pool` the padded count (`qwen4exp.cpp:832`, `:885-887`);
`ggml_top_k` is `std::partial_sort` by score then a swap of the first two, "order not important" (`ops.cpp:8939-8948`);
the kept cells are the picked live pools' cells plus the tail (`:892-955`, `ggml_top_k_mask`, `ops.cpp:11871`), the tail
being the last `(rank + 1) % kp` cells of the token's own unfinished pool (`hidx.cpp:977-996`), so a token keeps at most
`n_sel = kp·n_top + kp − 1` cells (`qwen4exp.cpp:804`).

4.8.7 Attention `q4k_attn<NT = 256>` (`:1391-1438`), decode and prefill alike, per sub-batch of at most Ta = 32
tokens: kept cells of token t are the cells of its selected pools in ascending order, then its tail (`:1281-1297`);
a dense layer keeps every cell the mask of `:1312-1327` lets through. The kept entries are cut into chunks of 64
(chunk c = entries `[64c, 64c + 64)`, `n_chunks = ⌈n_kept/64⌉`), and the chunks are dealt to `NS = min(n_chunks, 64)`
partial slots: slot s takes chunks s, s + NS, s + 2·NS, ... in ascending order. Grid `(NS_max, nkv, Ta)`, NS_max = 64
(for QSA layers `min(64, ⌈(top_k + kp − 1)/64⌉)`, 33 for A35); a work-group whose slot is past its token's NS
returns. The work-group handles slot s for the `nh/nkv` query heads of kv head g, their q rows in LDS (`hd·4` = 1 KB
per head: 8 KB for A35's 8 heads per KV head). For each head and each chunk of the slot: `x_j = dot(q, k_j)·
(1/sqrt(hd))` (canonical dot over K read in the KV type and converted to FP32, then the scale, as `softmax_inplace`
scales), `m_c = max x_j`, `e_j = q4x_expf(x_j − m_c)`, `l_c = Σ e_j` (canonical sum), `o_c[d] = Σ_j e_j·v_j[d]` as one
`q4_fma` chain over j ascending per d. The slot folds its chunks in order into `(m_s, l_s, o_s)`: the first chunk's
values, then per chunk `m' = max(m_s, m_c)`, `a = q4x_expf(m_s − m')`, `b = q4x_expf(m_c − m')`, `l_s = q4_fma(l_c,
b, l_s·a)`, `o_s[d] = q4_fma(o_c[d], b, o_s[d]·a)`, `m_s = m'`. Partials `(m_s, l_s, o_s)`, `hd + 2` floats per
(token, head, slot), go to scratch: `Ta·nh·64·(hd + 2)·4` bytes at most, 34 MB for A35 (3.2). `q4k_attn_merge<NT =
256>`, grid `(nh, Ta)`: slots in ascending order, `m = max m_s`, `l = Σ_s l_s·q4x_expf(m_s − m)`, `o[d] = Σ_s
o_s[d]·q4x_expf(m_s − m)` (fma chains in slot order), `att = o / l`, then `att·sigmoid(gate)` (`:1443-1447`). The
slots and the chunks each folds depend only on n_kept, not on the number of work-groups or the device, so the bits
do not either; and the scratch no longer grows with the context (one partial per chunk would take 279 MB for an
A35 QSA prefill step of 512 tokens and 17.3 GB for a dense layer at 128K). Decode at 4K: 33 chunks of 64 kept
entries per token, one per slot.
- Bars with F32 KV: `kqv`/`attn_pregate` N(2e-6), `attn_gated` N(2e-6); `kq_soft_max` (dumped probabilities,
  reconstructed from `m`, `l`) U(16); with F16 and Q8_0 KV the targets of 4.0. The fold and the merge are B against
  `q4c_attn` for every NS (tests with 1, 33, 64, 65, 200 and 2048 chunks). Then `mm(wo)` (`:1451`).
- Fast prefill: query tiles of 16 tokens sharing the union of their pools, MMA for `QKᵀ` and `PV`, online softmax;
  F(2e-3).
- Spec: `build_attn_qsa` (`qwen4exp.cpp:959-1016`) gives `build_attn_mha` (`graph.cpp:3197`) the selection in
  place of the causal mask and `n_sel` kept entries; `kq_scale = 1/sqrt(hd)` unless the file sets
  `attention.scale` (`qwen4exp.cpp:1072`); `softmax(kq·scale + mask)` (`graph.cpp:3339`, `ops.cpp:6003-6039`:
  the scale first, max, `expf`, sum in double, `·(1/sum)`); a dense layer uses `build_attn` with the causal mask
  (`qwen4exp.cpp:1077-1080`); then `·sigmoid(gate)` (`:1083-1087`) and `wo` (`:1089`).

### 4.9 Gated DeltaNet (`gpu/q4k_gdn.h`)

`gdn_layer`, `q4_ref.cpp:985`. Projections: `mm(qkvz)` → `qkv [T][cd]`, `z [T][vd]` (`:991-1002`); `mm(ssm_beta_alpha)`
→ `[beta | alpha]` (`:1007-1020`).

- `q4k_gdn_conv<NT = 256>`: thread per channel c, grid `(⌈cd/256⌉)`: window `[state (dc − 1) | qkv of the step]`,
  `sum = Σ_{i<dc} win[t + i]·w[c][i]` (i ascending, mul then add), `silu`, and the last dc − 1 inputs back to the
  state (`:1043-1073`). B against the reference except silu: U(2). Spec: the window is `concat(conv state, x)`
  (`build_conv_state_at`, `qwen4exp.cpp:1386-1417`, called at `:1160-1161`; channels `2·kd + vd`, `:1158`),
  `ggml_ssm_conv` sums the taps in order (`ops.cpp:10122-10128`), then `silu` (`:1170`).
- `q4k_gdn_prep<NT = 256>`: per (t, key head) 16-groups for q and k: norm with `eps/S`, then `· (1/sqrt(S))`
  (`:1087-1099`); per (t, value head): `beta = sigmoid(b)`, `g = softplus(alpha + dt[h])·a[h]` (`:1025-1038`;
  `q4x_softplus` = `x > 20 ? x : q4x_log1pf(q4x_expf(x))`, `q4_ref.cpp:39`). Spec: q, k, v are views of the
  convolved channels (`qwen4exp.cpp:1178-1194`); L2 norm `rms_norm(x, eps/S)·(1/sqrt(S))` (`:1203-1204`,
  `models.h:14`); `beta = sigmoid(b)` (`:1139`); `g = softplus(alpha + ssm_dt)·ssm_a` (`:1142-1146`, `ssm_a` =
  −exp(A_log), `conversion/qwen.py:471-472`); merged `[beta | alpha]` rows (`:1120-1128`) or separate (`:1129-1135`).
- `q4k_gdn_scan<NT = 256>`, decode and the canonical prefill: one 16-group per state row (h, j), grid `(Hv·S/16)`; the
  row stays in registers (S/16 values per lane) for all T tokens of the step; per token (key head `kh = h % Hk`,
  `:1112`): `M_j *= q4x_expf(g)`, `d = dot(M_j, k)`, `delta = (v_j − d)·beta`, `M_j[i] = M_j[i] + k[i]·delta` (mul then
  add), `o_j = dot(M_j, q)·(1/sqrt(S))` (`:1105-1135`). k and q of the token are staged in LDS. One step of T tokens
  gives the same bits as T steps of one token (B), so chunked prefill = one-shot = decode. Bars: `attn_output`,
  `new_state` N(1e-5) after 600 tokens of each tiny model.
- Spec: `build_recurrent_attn` (`dnb.cpp:287-319`, called at `qwen4exp.cpp:1210`) → `build_delta_net`
  (`dnb.cpp:8-51`) → `ggml_gated_delta_net_ext`, whose CPU loop per token is (`ops.cpp:11440-11481`): `M *=
  exp(g)` (`:11452-11461`), `delta_j = (v_j − dot(M_j, k))·beta` (`:11464-11468`), `M_j += k·delta_j`
  (`:11471-11473`), `o_j = dot(M_j, q)·(1/sqrt(S))` (`:11479-11480`); value head h reads key head `h % Hk`
  (`ops.cpp:11378-11379`). With `rs_replay` (`dnb.cpp:127-285`) llama.cpp re-runs the kept tokens after a
  rollback; the engine restores a snapshot instead (3.7), the same state by the property above.
- `q4k_gdn_wy` (fast prefill, repeatable off): chunks of C = 64 tokens per head. With `G = cumsum(g)` in the chunk
  and the segment sums `S_r(s) = Σ_{s<t≤r} g_t`, `D[r][s] = exp(S_r(s))`, `A[r][s] = beta_r·D[r][s]·(k_s·k_r)` for
  s < r, `U = (I + A)^-1 (diag(beta)·V − diag(beta·e^G)·K·M0ᵀ)` (forward substitution), `o_r = scale·(e^{G_r}·M0·q_r
  + Σ_{s≤r} D[r][s]·(k_s·q_r)·u_s)`, `M_C = e^{G_C}·M0 + Σ_s exp(S_C(s))·u_s·k_sᵀ`. The segment sums are accumulated
  per row backwards (`S_r(r) = 0`, `S_r(s) = S_r(s + 1) + g_{s+1}`: C²/2 additions per chunk and head, nothing next
  to the products), never as the difference `G_r − G_s` of two chunk cumsums: with per-token |g| ≈ 1
  (`softplus·exp(A_log)` is commonly 0.1 to 5) |G| reaches about 64 in a chunk, and the difference of two such sums
  loses about |G|·2^-24 ≈ 4e-6 in the exponent of exactly the near-diagonal terms that dominate o and M.
- Bars against `q4k_gdn_scan`, FP32: N(2e-6) with max ≤ 5e-6·max|ref|, provisional. The double-precision study in
  the workspace (4.83e-7 / 8.77e-7 for o and 5.13e-7 / 6.93e-7 for the state, C = 64) used the tiny models' small
  decays; G9 sets the bar from a run with realistic ones, g ~ U(−5, 0) per token and head (or `A_log` and `dt` of a
  real checkpoint once one is at hand), over 4096 tokens. With MMA (TF32/F16 inputs) only the in-chunk products
  (`K·Kᵀ`, `K·Qᵀ`, the `U·Kᵀ` update) use the tensor cores; M0, M_C and the inter-chunk update stay FP32, because the
  rounding of every chunk enters the carried state and adds up across chunks for slowly decaying heads; F(2e-3) is
  checked after 4096 tokens (64 chunks), not only 600. The sequential scan is cheap (about 30 µs per layer and 512
  tokens on a V100 at full occupancy), so the WY path matters only for long prompts on small GPUs.
- `q4k_gdn_out`: 4.4 with `ssm_norm` and the gate `sigmoid(z)` (`:1143-1153`), then `mm(ssm_out)` (`:1158`). Bars:
  `final_output` N(1e-5), `linear_attn_out` N(1e-5). Spec: `build_norm_gated` (`qwen4exp.cpp:714-724`, at
  `:1216`), `ssm_out` (`:1221`). The layer: `build_layer_attn_linear` (`:1095-1225`), qkvz split as `[qkv | z]` rows
  of one matmul or two matmuls (`:681-712`).

### 4.10 PLE

- Host (`q4_dev_step.cpp`): the rows of every input with the reference's hash (`ple_rows`, `q4_ref.cpp:847`): the
  window of n-gram predecessors looked up by position among the sequence's cells (by order for embedding rows), cut
  at a missing token or EOS (`:863-883`), `mixed` = XOR over j < n of `ctx[j]·mult[j]` in wrapping 64-bit
  arithmetic, row = `mixed % vocab_h + offset_h` (`:884-895`). The table rows are decoded on the host
  (`q4::dequantize_row`, times the table's scale when there is one) into the record's PLE area (`:1714-1730`): B
  against `ple_embd`. Per input `ple_heads` rows (`ple_heads = (ngram − 1)·heads_per_ngram`, `ple_heads·ple_hd = E`),
  `E·4` bytes in the record (8 KB for E = 2048). The rows come through the row cache below, never from a device
  table: the gather is a hash over the whole table, so a device copy would have to hold all of it.
- Row cache (`src/qwen4moe/q4_dev_ple.h/.cpp`, host code in `q4_core`; package G1). Why: llama.cpp does not load
  the table; it marks it `TENSOR_READ_LAZY` and prefetches the rows a ubatch needs (`qwen4exp.cpp:217-218`,
  `:1372-1379`), because the table is the hash range of every n-gram head (rows ≥ max_h(offset_h + vocab_h),
  `:200-212`), possibly FP8. Its size for the real model is not known (the tiny tables have 416 and 1021 rows); at
  8 heads × 256 values and 1 M rows per head it would be 2 GB in FP8, 4 GB in F16, and every input reads 8 random
  rows of it. The engine maps the GGUF (the loader's mapping), so a row costs a page-cache hit (about 1 µs) or a
  page fault to the SSD (about 100 µs on NVMe, 4 KiB per row); the cache keeps hot rows and turns the faults into
  parallel reads issued before the rows are needed.
  - Content: raw rows exactly as in the file (`q4::row_bytes(type, ple_hd)` each: 256 B for FP8, 512 B for F16 at
    ple_hd = 256), decoded at gather time with `q4::dequantize_row` and the scale, so a hit and a miss give the same
    bits (B). Shared by all sequences: a row id names the same bytes for everyone.
  - Structure: a slab of `cap` row slots, an open-addressing table of `2·cap` (power of two) `uint32_t` row id → slot
    (linear probing, deletion by backward shift), CLOCK replacement (one reference bit per slot, the hand skips
    pinned slots). Rows of the step being built are pinned until its record is written. One mutex; lookups are
    batched per step.
  - Size: `gpu_backend_options::ple_cache_mb` (3.10; default min(512 MiB, RAM/16); 0 reads every row through the
    mapping). With the table's size known at load: a table smaller than the budget is read whole at load, in the
    background, and the cache never misses after that.
  - Prefetch, prefill: all T inputs of a step are known, so the planner hashes them while the device runs the
    previous step (the record is double-buffered, 3.8), deduplicates the misses, sorts them by file offset and reads
    them with the lane threads (`pread` into the slots; `madvise(MADV_WILLNEED)` / `PrefetchVirtualMemory` for
    neighbouring pages). A cold 512-input step misses at most 512·ple_heads rows (4096 for 8 heads): about 8 ms at
    500 K random reads per second, hidden behind the step before it (a 512-input A35 step is far longer).
  - Prefetch, decode: the next token is known only after sampling, its n − 1 predecessors already. When the logits
    arrive, before sampling, the host starts fetching the rows of the top 4 candidates (4·ple_heads lookups); the
    sampled token's rows are then usually present. With MTP the draft tokens' rows are fetched while the draft loop
    runs, so a verification step finds them. A miss in the decode path costs one parallel batch of reads (about
    0.1 ms), not one fault per row.
  - Embedding rows (images) hash the image token, or EOS when the file has no image token (`qwen4exp.cpp:1314-1323`):
    a few hot rows. An EOS in the window cuts it (`:1344-1356`): the inputs right after an EOS hash only (token, EOS,
    ...), a smaller, hotter set.
  - Counters: hits, lookups, bytes read; `q4_backend.h` counters have only the expert pair, so they are exported
    when its owner adds them (issue 9.14).
  - Tests (G1): the records of a 600-input run on q4tiny-full and q4tiny-wide are bit-identical with the cache at 0,
    1, 3 and all rows and with prefetch on and off; the table structure against a `std::unordered_map` model under
    random insert, lookup and pin sequences.
- Device (`gpu/q4k_ple.h`), at the PLE layer before the attention mix (`:1757-1759`): `mm(ple_key)` → `[T][D]`,
  `mm(ple_value)` → `[T][E]` (`:903-904`); 4.4 grouped norms: `keyn` with `ple_norm_key`, `query` of `res` with
  `ple_norm_query` (`:907-918`). `q4k_ple_gate`: per (t, s) one 16-group: `d = dot(keyn, query)` (canonical; the
  reference sums in double), `s = d·(1/sqrt(E))`, `gate = sigmoid(sgn(s)·sqrt(max(|s|, 1e-6)))` (`:920-931`); `gated =
  value·gate` (`:935-942`); grouped norm with `ple_norm_conv` (`:946`). `q4k_ple_conv`: thread per channel of D:
  `padded = [history (ple_hist) | normalized]`, `sum = Σ_k w[c][k]·padded[t + k·ngram]` (k ascending, mul then add),
  `silu`, `res = res + (gated + conv)`, history = the last ple_hist of padded (`:948-978`). Bars: `ple_gate` U(8),
  `ple_gated_value` U(8), `ple_conv_out` N(1e-6).
- Spec: rows `llm_graph_input_qwen4exp_ple::set_input` (`qwen4exp.cpp:1311-1382`: predecessors from the cells'
  tokens, `get_prev_tokens`, `:1340-1342`; the cut `:1344-1356`; `mixed` and the row of head `(n − 2)·per_gram + g`
  `:1358-1369`); gather, scale and flatten with the head index slowest (`build_inp_ple`, `:1419-1440`); the layer
  `build_ple` (`:1442-1514`): key and value matmuls (`:1450-1451`), grouped norms (`:1454-1460`), `s = Σ key·query /
  sqrt(E)` per stream (`:1463-1464`), `gate = sigmoid(sgn(s)·sqrt(clamp(|s|, 1e-6)))` (`:1466-1467`), value broadcast
  to the streams times the gate (`:1470-1475`), `norm_conv` (`:1477-1480`), the causal depthwise conv dilated by
  `ngram` over `hist = (K − 1)·ngram` earlier inputs kept per sequence (`:1482-1507`, `build_conv_state_at`), `silu`
  (`:1509`), `hidden + (gated + conv)` (`:1513`); it runs before the layer's attention mix (`:514-516`).

### 4.11 Output head, logits, MTP

- Head (`head`, `q4_ref.cpp:1688`): hc_mix with the head weights (no inject) → `result_norm` → `mm(output)` for the
  `out` rows only (at most 64 per step, 3.9) → logits `[n_out][V]` FP32 → copied to the pinned slot. Bar: logits
  N(1e-5) against the reference with F32 KV; with F16 and Q8_0 KV the targets of 4.0 (oracle runs with the same
  cache type, bars measured from them).
- MTP input (`mtp_ubatch`, `q4_ref.cpp:1795`): `q4k_mtp_in`: `hn = norm(h rows per stream)·hnorm[s]`, `en =
  norm(e)·enorm`, `cat [T·hc][2E] = [en ; hn_s]` (`:1822-1853`), `mm(eh_proj)` over the T·hc rows → the MTP residual
  (`:1861-1863`); then the layer kernels with the MTP layer's weights and memory (`:1867-1874`), and the head for the
  out rows (`:1876-1888`).
- `q4k_draft_pick<NT = 512>`, one work-group: top 10 of the logits by (logit descending, id ascending) (per-thread
  top-10 lists merged in LDS), `p_top = 1 / Σ_{j<10} q4x_expf(l_j − l_0)` summed in rank order (`mtp_draft`,
  `q4_ref.cpp:2341-2352`); `p_top < p_min` sets the stop flag, else the token is the top id (Spec: llama.cpp's MTP
  drafter samples with top-k 10, takes the top candidate and stops when its probability is below `p_min`,
  `common/speculative.cpp:1999-2001`, `:2337-2345`, at most `n_max` tokens, `:2358`). Bars: the token S (equal
  where the top-1/top-2 logit margin exceeds 1e-4), `p_top` U(16).
- Spec: the trunk's hc-wide output before the head mix is `h_nextn` (`qwen4exp.cpp:565-568`); the head is the
  hc mix with the head weights and no inject, which is the output norm (`:576-582`), then `output` (`:585`); rows
  without output are dropped before the last layer's combine when possible (`:535-543`, `:570-574`). The MTP graph
  (`:590-679`): the token embedding (`:616`), `hnorm` per stream of the previous `h_nextn` (`:642`), `enorm` of the
  embedding copied to every stream (`:645-647`), `eh_proj` of `concat(e_norm, h_norm)` per stream (`:649`), one QSA
  layer with its own memory (`:652-660`), its own `h_nextn` (`:664-667`) and its own head mixer (`:669-678`).

### 4.12 Sampling

On the host (`q4_sampler`), from the FP32 logits rows the backend returns. Nothing samples on the device in the first
version; a device top-k pre-filter (to shrink the 993 KB copy) is an optimisation for later, with the sampler's own
tests as its bar. Spec: the sampler role's (`q4_sampler.*` follows llama.cpp's `src/llama-sampler.cpp`); the GPU
backend only has to return the same logits rows as the CPU backend (`result_output`, `qwen4exp.cpp:585-587`). The
host also uses the logits for the PLE prefetch of 4.10 before it samples.

### 4.13 The schedule of one step (`q4_dev_forward.cpp`)

```
copy record → embed (token rows from the device table or the record; res = hc copies)        q4_ref.cpp:1736-1750
for each layer il:
  [PLE layer]  mm key, mm value, norm ×2, ple_gate (+ norm_conv), ple_conv                  :899
  hc_mix(attn): norm, mm(di/down) [, mm(inj)], hc_up_mix                                     :748
  GDN:   mm qkvz, mm ba, gdn_conv, gdn_prep, gdn_scan (or gdn_wy), gdn_out, mm ssm_out        :985
  QSA:   mm q, mm k, mm v, attn_prep, mm idx_k, qsa_pool, mm idx_q, norm(+rope),
         per 32-token sub-batch: qsa_score, qsa_topk, attn, attn_merge; mm wo                 :1165
  dense: mm q, mm k, mm v, attn_prep, per 32-token sub-batch: attn (mask), attn_merge; mm wo
  hc_combine                                                                                 :827
  hc_mix(ffn); mm router, mm shexp gate, router, mm shexp up/gate, swiglu, mm shexp down,
         moe_up, moe_down (+ CPU lane, 6.2); hc_combine                                      :1458
head: hc_mix(head), mm output (out rows) → copy logits; record event                         :1688
[MTP alongside, 6.4]
```
The order is llama.cpp's graph: `qwen4exp.cpp:478-505` (PLE rows, embedding, hc copies), `:507-563` (layers),
`:565-587` (`h_nextn`, head), `:590-679` (MTP). About 15 launches per layer, 600 per A35 token: at 3 to 5 µs per
launch that is 2 to 3 ms, as much as the whole weight read on a V100, hence graphs (6.3) and, later, fusing the
small kernels (norm + RoPE + KV write, combine + next norm).

### 4.14 Shared argument pieces (`gpu/q4a_common.h`, G1)

The argument structs shown in section 4 (`q4a_mm`, `q4a_norm`, `q4a_router` and the pieces below) are fixed. Each
family's other structs (`q4a_hc`, `q4a_moe`, `q4a_attn`, `q4a_qsa`, `q4a_gdn`, `q4a_ple`, `q4a_head`) belong to its
package and are built from the fields its section names plus these pieces, which every family that touches a
sequence uses, so that the step planner (G1), the backend (G12) and the kernels agree on one layout:

```cpp
struct q4a_seq {                     // the live sizes of a step, read on the device (a graph replays them, 6.3)
    const q4_step * step;            // device copy of the record (3.8): T, n0, slot, n_pools, pool0, offsets
    const uint8_t * rec;             // the record's base; the off_* fields are byte offsets from it
    int32_t         T_cap;           // what the grid is sized for: 1 in a decode graph, else n_ubatch
};
struct q4a_state {                   // one layer's part of the per-sequence block (3.7)
    uint8_t * base;                  // slot s (a sequence or a restore point) at base + s·slot_bytes
    uint64_t  slot_bytes;
    uint64_t  off;                   // this layer's part in a slot: GDN conv window then state, PLE history,
};                                   // QSA unfinished pool, last_h (offsets from the planner of G1)
struct q4a_kv {                      // one attention layer's view of the KV pages (3.6)
    uint8_t *       pages;           // page p at pages + p·page_bytes; a page holds page_cells cells of every
    uint64_t        page_bytes;      // attention layer on this device
    int32_t         page_cells;      // lcm(256, kp)
    const int32_t * page_tab;        // [n_seq_max][max_pages]: the page of each block of page_cells cells, per slot
    int32_t         max_pages;
    uint64_t        k_off, v_off;    // this layer's K and V in a page: [page_cells][nkv] rows of hd values of kv_type
    uint64_t        kp_off;          // this layer's pooled keys in a page: [page_cells / kp] rows of idim values of
                                     // kv_type (QSA layers; the unfinished pool's raw keys, in the state, likewise)
    uint32_t        kv_type;         // T_F16, T_Q8_0 or T_F32
    int32_t         nkv, hd;
    const int32_t * cell_pos;        // [n_seq_max][n_ctx][3]: t, y, x of every cell (dense mask, pool RoPE rows)
    int32_t         n_ctx;
};
```
Cell c of the sequence in slot s: `page = page_tab[s·max_pages + c / page_cells]`, its K row for kv head h at
`pages + page·page_bytes + k_off + ((c % page_cells)·nkv + h)·q4::row_bytes(kv_type, hd)`; pool p (cells `p·kp` to
`p·kp + kp − 1`) has its pooled key at `pages + page·page_bytes + kp_off + (p % (page_cells/kp))·q4::row_bytes(kv_type,
idim)`, with `page` the page of its cells.

### 4.15 Refusal direction (`q4_dev_ops::steer`, `gpu/q4k_elem.h` `q4k_steer`)

`--ablate` (q4_steer.h, docs/SETTINGS.md) on the device: `set_steer` uploads the table's unit rows `[n_layer][E]`
once; an append with `append_options::ablate` projects them out of the trunk's two residual writes of every layer
whose scale is not 0, in `B_BLK` right after the attention / GDN block and right after the MoE block, before the
combine reads them (`q4_dev_forward.cpp` `ablate_write`), as `q4_ref.cpp` does. `q4a_steer` (gpu/q4a_norm.h): one
16-group per row (NT = 64), `d` = the canonical dot of the row with the direction (5.3, `q4_dot16`), then
`y = y - (s * d) * dir`, two roundings, in place; the CPU twin is `q4t::steer_twin` (tests/qwen4moe/q4t_steer.h).
The dot depends on E only, so a prompt chunk, a decode step and a verify window give a row the same bits. The MTP
block never projects (it only drafts; the projecting trunk verifies). Off (no table, a request without `ablate`,
or scale 0) queues exactly the kernels of a build without it. A captured decode graph (6.3) is keyed on the setting,
and `set_steer` / `clear_steer` drop every graph (they hold the rows and scales as launch arguments).
`MAYA_ABLATE_CAPTURE` (tools/ablate_fit.py, `q4_ablate_capture.h`) makes an ablating step eager and reads the plain
writes (or, with `MAYA_ABLATE_CAPTURE_MODE=res`, the streams' mean of the residual each mixer reads) out to the host
instead of projecting. `--parallel` conversations carry their own setting (`step_input::ablate`). Tests:
tests/qwen4moe/gpu/test_steer_dev.cpp (emulation, SYCL twin), tests/qwen4moe/gpu_real/q4_real_steer.cpp (a card).

## 5. Portability

### 5.1 One body, four compilations

```
gpu/q4k_X.h (body)  ── includes ──>  gpu/q4_gpu.h ──┬─ nvcc ........... CUDA      (cuda_runtime.h)
                                                    ├─ clang -x hip ... HIP       (hip_runtime.h)
                                                    ├─ icpx -fsycl .... SYCL      (sycl/q4_sycl.h)
                                                    └─ -DQ4_GPU_EMU ... emulation (gpu/q4_gpu_emu.h)
entry points:  gpu/q4g_X.cu (CUDA, HIP, emulation)      sycl/q4s_X.cpp (SYCL)
```

```cpp
// gpu/q4g_gemv.cu: CUDA / HIP / emulation entry point and launcher (no vendor name: Q4G, Q4_LAUNCH)
template <int NT, uint32_t TYPE, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemv_entry(const q4a_mm a) {  // NT <= Q4_NT_MAX (512)
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemv<NT, TYPE, TC>(q4_item(), lds, a);
}
void q4g_gemv(q4g_stream_t s, const q4a_mm & a) {        // the switch over TYPE and TC is generated per family
    auto * k = &q4k_gemv_entry<256, T_Q4_K, 1>;
    Q4_LAUNCH(k, dim3((a.w.n_out + 15) / 16), dim3(256), 0, s, a);  // exactly NT threads; LDS sized from NT only
}
void q4g_gemv_check() {                                  // at context creation (R4), every instance it launches
    q4g_check_kernel(&q4k_gemv_entry<256, T_Q4_K, 1>, 256, "q4k_gemv<256, Q4_K, 1>");
}

// sycl/q4s_gemv.cpp: the same body under SYCL
template <int NT, uint32_t TYPE, int TC>
class q4s_k_gemv;                                        // the kernel's name: the context check looks it up
template <int NT, uint32_t TYPE, int TC>
void q4s_gemv(sycl::queue & q, const q4a_mm & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_gemv<NT, TYPE, TC>>(q4s_range((a.w.n_out + 15) / 16, 1, 1, NT),
                                                 [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                     q4k_gemv<NT, TYPE, TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                                 });
    });
}
void q4s_gemv_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_gemv<256, T_Q4_K, 1>>(q, 256, "q4k_gemv<256, Q4_K, 1>");
}
```

What the entry points declare, and why (the self-test kernels of 1.2 follow this template):
- `Q4_LAUNCH_BOUNDS(NT)` is `__launch_bounds__(NT)` on CUDA and HIP. Without it nvcc may give a kernel up to 255
  registers, and a launch of NT threads then fails at run time ("too many resources requested for launch") once the
  body needs more than the device's registers allow for NT; clang HIP assumes a 1024-wide work-group for every kernel
  and caps the VGPRs to fit it (64 per lane on gfx906), so 256-thread tiles spill. With it, both compilers budget the
  registers for NT.
- `Q4S_KERNEL(NT)` (`sycl/q4_sycl.h`) is `[[sycl::reqd_sub_group_size(Q4_SYCL_SG), sycl::reqd_work_group_size(1,
  1, NT), sycl::device_has()]]`: the sub-group width (`Q4_WARP` under SYCL); the work-group size IGC compiles the
  kernel for (Xe2's large-GRF mode halves the threads per XVE, so a 1024-item group at sub-group 16 no longer fits,
  while 512 should: issue 18); and no optional aspect, so any FP64 in the kernel is a compile error (1.2).
- At context creation the backend calls `q4g_check_kernel` (`Q4G(FuncGetAttributes)`: `maxThreadsPerBlock` ≥ NT) or
  `q4s_check_kernel` (`is_compatible`, then `kernel_device_specific::work_group_size` ≥ NT) for every instance it
  will launch, and refuses the device with the kernel's name otherwise, instead of failing at the first launch.
- Launch code never uses `Q4_WARP` (rule R6; the lint rejects it): it is a device-pass constant, and in a clang HIP
  host pass it is only a placeholder (16, so a size computed from it by mistake is too large, not too small, while
  the RDNA device passes use 32 and gfx9 64). Group-local sizes come from NT: `Q4_RED_FLOATS(NT)` = NT/16 floats is
  the `red` scratch of `q4_block_sum16` and `q4_block_max` at every width.

### 5.2 Kernel rules

The header of `q4_gpu.h` states them in short; the lint (1.2), the emulation's checks (7.2) and the tests enforce
them.

| Rule | |
| --- | --- |
| R1 | A floating-point reduction whose order reaches a result uses the canonical orders of 5.3. Its structure depends only on the reduced length and compile-time constants of the kernel's specification: never on `Q4_WARP`, the device, a run-time tuning or the number of work-groups. |
| R2 | A body takes `const q4_item & it` and passes it down. No `threadIdx`, `blockIdx`, `nd_item`, `__syncthreads`, `__shfl*` or vendor API in a body (lint). |
| R3 | Group-local memory is the `lds` argument, carved with `q4_lds_take`, 16-byte aligned, at most `Q4_LDS_MAX` = 48 KiB per launch; no `__shared__` (lint). |
| R4 | Work-groups are 1-D of NT threads, NT a compile-time multiple of 64 (so 16, 32 and 64 divide it), at most `Q4_NT_MAX` = 512; every entry point declares its NT (`Q4_LAUNCH_BOUNDS(NT)`, `Q4S_KERNEL(NT)`: lint), is launched with exactly NT, and is checked at context creation (`q4g_check_kernel`, `q4s_check_kernel`; 5.1); grids up to 3-D, `gy`, `gz` ≤ 65535. |
| R5 | `q4_shfl*`, `q4_ballot` and the warp reductions are called by every lane of the sub-group (sub-group-uniform control flow); `q4_sync` by every thread of the group. |
| R6 | Launch shapes and group-local sizes never depend on the sub-group width: no `Q4_WARP` in launch code (`q4g_*.cu`, `q4s_*.cpp`, `q4a_*.h`: lint; in a clang HIP host pass it is a placeholder, 16, not the device's 32 or 64), and the `red` scratch of the block reductions is `Q4_RED_FLOATS(NT)` = NT/16 floats, enough at every width. The host reads `q4_dev_info::warp` only to check the build. |
| R7 | No floating-point atomics on values that reach the logits; integer atomics for counters. |
| R8 | FMAs are explicit (`q4_fma`); `a*b + c` is two roundings (nvcc `--fmad=false`, clang `-ffp-contract=off`, icpx `-fno-fast-math -ffp-contract=off`). Where the reference has `a*b + c`, the canonical path writes the same expression. |
| R9 | Math through `q4_*` wrappers; canonical paths use `q4x_*` (5.4) for exp, log1p, sigmoid, silu, softplus. No `__expf`, `native_*`, `rsqrt` or other approximations on canonical paths. |
| R10 | No FP64, explicit or implicit (Intel Arc has none; a kernel that uses it is rejected at submit on an A770): no `double` and no floating literal without the `f` suffix (`0.5` is a double) in GPU files (lint), `-Wdouble-promotion` in the HIP and SYCL compiles, `device_has()` on every SYCL kernel (1.2). No `long` (lint), no VLAs, no exceptions, RTTI, recursion, function pointers or `printf` in bodies. |
| R11 | Activations FP32; FP16/BF16 only through `q4_f32_to_f16`, `q4_f16_to_f32`, `q4_f32_to_bf16`, `q4_bf16_to_f32` (round to nearest even), bit-identical with `q4::fp32_to_fp16` and `q4::fp32_to_bf16` for every input, NaN included: a NaN becomes `sign | 0x7e00` in F16 on every backend (the vendor conversions differ: CUDA's `__float2half_rn` gives 0x7fff, HIP's cast keeps payload bits), and BF16 keeps the top payload bits with the quiet bit set. |
| R12 | Argument structs are plain (pointers, integers, floats, fixed arrays), passed by value, at most 4 KB. |
| R13 | Every body compiles for CUDA, HIP wave32 and wave64, SYCL 16 and 32 and the emulation 16, 32, 64; a vendor fast path lives in its vendor file and has a canonical twin it is tested against. |

### 5.3 Canonical orders

- `q4_sum16(it, v)`: butterfly over aligned groups of 16 lanes, XOR distances 8, 4, 2, 1; every lane of the group ends
  with `(((a0+a8)+(a4+a12))+((a2+a10)+(a6+a14))) + (((a1+a9)+(a5+a13))+((a3+a11)+(a7+a15)))` (IEEE addition commutes,
  so partner lanes agree bit for bit).
- `q4_block_sum16<NT>(it, v, red)` (`red`: `Q4_RED_FLOATS(NT)` = NT/16 floats of group-local memory, as for
  `q4_block_max`): `q4_sum16`, group g writes `red[g]`, lane l of every group sums `red[l]`,
  `red[l + 16]`, ... in ascending order, then `q4_sum16` again. NT is part of the specification of the kernel that
  uses it.
- Canonical dot of length k (a sum is a dot with ones: `fma(a, 1, acc)` rounds like `acc + a`):
  `Lr = q4_seg_len(k)`, the largest power of two ≤ 32 with `16·Lr ≤ k` (at least 1); lane l of a 16-group sets
  `acc = 0` and for segments `s = l, l + 16, l + 32, ...` while `s·Lr < k`, for `e` from `s·Lr` to
  `min(k, s·Lr + Lr) − 1`: `acc = fma(a_e, b_e, acc)`; the result is `q4_sum16(acc)`. A segment lies inside one
  quantisation block (Lr divides 32 and 256).
- Max, min, arg-max with a total order, integer sums and ballots are exact: any order.
- Where the reference itself sums a few terms in a fixed sequence (streams in the HC mix, heads in the indexer score,
  pool members, conv taps, expert slots), the kernel keeps that sequence, element for element.
- On the CPU, `q4_canon.h` (G0) computes the same: `q4c_sum16(const float *)`, `q4c_block_sum16(const float *, int
  nt)`, `q4c_dot16(a, b, k)`, `q4c_gemv_row(type, row, x, k)` (decode with `q4::dequantize_row`, then `q4c_dot16`).
  Each package writes the CPU twins of its own kernels from these (`q4c_norm`, `q4c_hc_up_mix`, ...) in
  `tests/qwen4moe/gpu/q4c_<family>.h`; the CPU lane (6.2) needs only `q4c_gemv_row` and `q4x_silu`. With
  AVX-512 the 16 chains are the 16 vector lanes (decode 16 segments into a transposed 16 × Lr tile, then Lr vector
  FMAs); AVX2 uses two vectors.
- Verified (1.3): the same bits at widths 16, 32, 64 and under SYCL 16 and 32, equal to the scalar CPU code.
- Why not the reference's own `dot` (eight interleaved partial sums, mul then add, `q4_ref.cpp:43`): layer outputs
  cannot equal the reference's bit for bit anyway (it sums norms and softmax in double and calls the platform's
  `exp`), so the reference is the tolerance baseline; 16 lanes divide every sub-group width (16, 32, 64) and match
  AVX-512 on the CPU lane; FMA chains halve the instructions and the dependent chain of the canonical GEMM; and this
  order is built and verified. Issue 9.3 gives the owner the other choice.

### 5.4 Exact functions and lane parity (`src/qwen4moe/q4_exact.h`)

```cpp
// Q4X_HD: __host__ __device__ inline under nvcc and clang HIP, inline elsewhere (host, SYCL, emulation)
Q4X_HD float q4x_expf(float x);      // < 1 ulp; only +, *, fma, compares and integer bit operations
Q4X_HD float q4x_log1pf(float x);    // < 1 ulp
Q4X_HD float q4x_sigmoid(float x)  { return 1.0f / (1.0f + q4x_expf(-x)); }
Q4X_HD float q4x_silu(float x)     { return x / (1.0f + q4x_expf(-x)); }
Q4X_HD float q4x_softplus(float x) { return x > 20.0f ? x : q4x_log1pf(q4x_expf(x)); }
Q4X_HD float q4x_roundf(float x);    // C roundf (half away from zero): t = trunc(x); |x − t| >= 0.5 ? t ± 1 : t
```
- `q4x_expf`: `n = rint(x·log2(e))` by the add-and-subtract of 1.5·2^23, `r = fma(−n, ln2_hi, x)`, `r = fma(−n, ln2_lo,
  r)`, a degree-6 polynomial in Horner form with `fma`, then the exponent added in the integer bits, in two steps
  for subnormal results; `x > 0x1.62e42ep+6` (88.7228317, the largest float whose exp is finite) gives +inf,
  `x < -0x1.9fe368p+6` (−103.9720764, the smallest whose exp rounds above zero) gives +0, NaN stays NaN (thresholds
  checked here against a 60-digit evaluation). Every step is an IEEE basic operation, so the result has the same
  bits on every device and on the host.
- Conditions for those bits, checked on each GPU in Step 9 by a probe kernel: correctly rounded `+ − × ÷ √` and
  `fma` (nvcc's defaults without `--use_fast_math`; clang HIP's default; DPC++ only with `-foffload-fp32-prec-div
  -foffload-fp32-prec-sqrt`), FP32 subnormals kept (no flush to zero), round to nearest.
- Test `tests/qwen4moe/test_exact.cpp`: every one of the 2^32 inputs against a double-precision evaluation (error
  below 1 ulp), and host bits = emulation bits.
- **Lane parity.** An expert's down-projection dots `d_j` (4.7), computed by the canonical GPU kernels or by the CPU
  lane (`q4_dev_lane.cpp`: `q4::dequantize_row` and `q4c_dot16` for gate, up and down, `q4x_silu` between), have the
  same bits, and the weighting and the combine run in slot order on the GPU, so the MoE output does not depend on
  where an expert ran. This is the property docs/SETTINGS.md
  describes for `IK2_LANE` ("every expert ... in one exact arithmetic ... fixed-order FP32 sums, our own exp"); as
  there, the fast (tensor-core) paths are outside it.

### 5.5 Vendor notes

- CUDA: sm_70 is the baseline every canonical path runs on (no BF16 MMA, no `cp.async`, no FP8 conversion on Volta:
  plan 4.0); `q4_dp4a` uses `__dp4a` from sm_61 and a portable fallback below; CUDA 12.x stays for sm_70 (CUDA 13
  dropped it).
- HIP: the width comes from `__GFX9__` (64) or `__GFX10__`/`__GFX11__`/`__GFX12__` (32), not the deprecated
  `__AMDGCN_WAVEFRONT_SIZE__`; shuffles through `ds_bpermute`, ballots through `__builtin_amdgcn_ballot_w32/_w64`,
  int8 dots through `sdot4` (gfx906, gfx908, gfx90a, gfx94x/950, gfx1030 to gfx1036, gfx1033 included) and `sudot4`
  (gfx11, gfx12), the portable
  code elsewhere (gfx101x, sm_60, SYCL, the emulation), all exact, so every path gives the same sums. RDNA builds
  are wave32; a `-mwavefrontsize64` build is refused by the probe. Newer HIP deprecates some host-allocation names
  (`hipHostMalloc`): `q4_gpu.h` silences the warning around its one call (to confirm on sun's ROCm 7.14).
- Emulation: width 16 stands for Intel's sub-group 16, so all three vendors' widths run in the workspace.

### 5.6 SYCL

- `src/qwen4moe/sycl/q4_sycl.h` (exists): `q4_item` over `sycl::nd_item<3>` (dimension 2 is x), `q4s_range(gx, gy,
  gz, nt)` (CUDA's `<<<dim3(gx, gy, gz), nt>>>`), `q4s_lds_acc` (a `local_accessor<float4>`, so 16-byte aligned),
  `q4s_lds_size`, `q4s_lds_ptr`, `q4s_probe` (width and lane order). `Q4_SYCL_SG` is 16 by default (every Intel Xe GPU
  has it; Xe2 has nothing narrower; Xe2's XMX shapes are for 16) or 32; every kernel carries `Q4S_KERNEL(NT)` (5.1:
  the sub-group width, the work-group size NT and `device_has()`), and `q4s_check_kernel` checks it at context
  creation.
- `q4_gpu.h` maps the primitives onto SYCL 2020 group algorithms: `permute_group_by_xor`, `select_from_group`,
  `reduce_over_group` (the ballot as an OR of `1 << lane`, no extension needed), `group_barrier`, `sycl::` math,
  `sycl::atomic_ref`. No `dpct`, no `include/maya/sycl_compat` (lint).
- Flags (tools/qwen4/SYCL_TOOLCHAIN.md): icpx defaults to `-fp-model=fast` (FTZ for the whole process, contraction,
  approximate sqrt), so builds pass `-fno-fast-math -ffp-contract=off` and link with `-foffload-fp32-prec-div
  -foffload-fp32-prec-sqrt` (without them 27 % of B580 quotients were off: plan section 4).
- One body or two: `tools/qwen4/SYCL_TOOLCHAIN.md` was written recommending each kernel twice (CUDA/HIP, SYCL); the
  plan (4.0, revised on 4 Dec) says each body is written once and is included from a `.cpp` for SYCL, and the note
  now says so in its status line. This design follows the plan, and the workspace verified it (the same bodies give
  the same bits under SYCL and the emulation; the self-test kernels of 1.2 do it on every target). The note's
  reasons hold for the fast paths (MMA, XMX, DPAS, ESIMD), which are vendor files here; its other points are about
  SYCL for every vendor or a migration tool, which this design does not use. The "third dialect" is `q4_item` and a
  dozen helpers.
- AdaptiveCpp ignores `reqd_sub_group_size`: it is not a build compiler for the kernels.

### 5.7 Metal

- Target: Metal Shading Language 4.1 (macOS 27 or newer) on an Apple GPU of family Apple7 or newer (M1 and later).
  MSL 4.1 has generic pointers and references (no address space needed), so the bodies of `gpu/q4k_*.h` compile as
  written. `src/qwen4moe/metal/q4_metal.h` (the twin of `sycl/q4_sycl.h`) gives `q4_item` from the entry point's
  attributes, `Q4_WARP` 32 (every pipeline is checked for a SIMD width of 32), the entry-point macros `Q4M_ENTRY` /
  `Q4M_ENTRY_NOLDS` and the C math names; `q4_gpu.h` maps the primitives onto `simd_shuffle*`, `simd_ballot`,
  `threadgroup_barrier`, `simdgroup_barrier` and generic `metal::atomic_*` (one call for device and group-local
  memory). Host-only code in a shared header sits behind `#if !defined(__METAL_VERSION__)`.
- The library: `metal/q4m_kernels.metal` includes every entry file `metal/q4m_<family>.metal` (the work-group sizes of
  the `gpu/q4g_*.cu` launchers). `tools/qwen4/metal_flatten.py` makes one source of it (includes inlined, a guard per
  file, `constant` on program-scope `constexpr` variables, `#line` kept) which the build embeds; the backend compiles
  it with the runtime compiler at its start (about 4 s cold, 0.04 s from Metal's cache), with `MTLMathModeSafe`,
  precise functions and `#pragma METAL fp contract(off)` (the safe mode alone still fuses `a*b + c`: measured).
  Argument structs arrive as bytes at buffer 0 (a struct with a pointer table is no valid buffer type, a generic
  reference to it is); `q4m_sizes` checks every struct's size and alignment under both compilers at start.
- The context (`metal/q4m_ctx.h/.mm`): one device, two queues, each one concurrent compute encoder with a memory barrier
  before a launch only where it reads or writes what a launch since the last barrier writes or reads (`q4m_access`; a
  launch that names nothing has one before and after it) and command buffers chained by the queue's shared event; a step
  goes to the GPU in pieces (16 dispatches after a drain, then 4 times the one before, each ending at the first barrier
  after its count), each ordered before the next by a fence that stands in for that barrier, so the GPU starts while the
  host encodes the rest; buffers shared, untracked and resident through one `MTLResidencySet`; `alloc(device)` returns
  the GPU address (what the structs hold), `alloc(host_pinned)` the CPU address, `host_mapped` is refused (unified
  memory: device memory is RAM already). `map_host` wraps the pages of the mapped GGUF that hold the weights in buffers
  of their own (`newBufferWithBytesNoCopy`, in the residency set), so the weights are read in the file's mapping and the
  start copies none of them (3.3). Copies and fills are kernels on the queue; pageable uploads go through a 16 MiB
  staging ring. `graphs` is false (eager steps). A command buffer that waits for the other queue is committed once the
  host has seen the values it waits for, so none waits for the other queue on the GPU: macOS's GPU watchdog fails a long
  such wait (`kIOGPUCommandBufferCallbackErrorTimeout`; a wait for one command buffer of 6.7 s fails, of 3.5 s passes),
  and the copy queue's PLE upload of a prompt step waits for the whole step before it (about 7 s at 512 tokens). A
  command buffer that runs for seconds with no waiter passes (36 s measured). A failed command buffer sets its event
  value (a piece, the value of the commit after it) from its completion handler, so later work and waits go on and the
  next check throws its error.
- The launchers (`metal/q4m_launch.h`, `metal/q4m_backend.cpp`): plain C++ over `q4m_ops_base::launch`, with the
  grids, work-group sizes and group-local bytes of the CUDA launchers; they read the host side of the body headers
  through the emulation's definitions of the device names. FITQ and its 8-bit group-128 repack have no Metal kernels
  (a FITQ model is refused before the upload). Every family runs its canonical body, with two fast bodies: the T = 1
  Q8_0 GEMV below, and the prompt GEMM (`metal/q4m_gemm_fast.metal`, dense and grouped, T > 8) on `simdgroup_matrix`,
  ggml-metal's `kernel_mul_mm` tile (64 rows x 32 columns, K in rounds of 32, four SIMD-groups of 32 x 16) with
  weights decoded by `q4d<TYPE>` and activations kept in FP32 in group-local memory, so only the order of summation
  differs from the canonical GEMM (N(1e-5)). It runs while the schedule's prompt switch is on (`set_prompt_fast`,
  never `--repeatable`).
- 32 KiB of group-local memory (CUDA's launches assume 48): the canonical GEMM's x tile drops its pad
  (`Q4K_GEMM_PAD` 0: exactly 32 KiB for 16 columns of 512 values), and `gdn_wy` runs the scan (the WY form's
  matrices take 34 KiB). Each keeps the bits.
- The norm runs a row per work-group of 256 threads (`q4m_norm_row`): one 16-group sums the squares in the canonical
  order (`q4k_sumsq16`), the whole group stores the values. `q4k_norm` leaves a row to one 16-group, which an Apple GPU
  runs latency-bound (a row of 2048 values: 70 us against 12 us). The same bits.
- The decode column over Q8_0 weights (`metal/q4m_gemv1.metal`; `q4m_gemv1` takes a T = 1 launch before
  `q4m_gemv`): the shared `q4k_gemv` reads a lane's block in 2- or 4-byte pieces as the block's address allows, so the
  two halves of a 16-group take different paths, and outputs of a few hundred rows ran latency-bound. `q4m_gemv1c`
  keeps the canonical order and reads each block by aligned word loads that are the same in every lane, x by float4
  loads (n_in a multiple of 512, x 16-byte aligned): the same bits. Under `set_fast`, outputs of at most 1024 rows take
  `q4m_gemv1f` instead (ggml's layout: a row per work-group of four SIMD-groups, `simd_sum`, FP32 x; within
  2^-18 * sum |w_i x_i| of the canonical dot).
- `Q4_PROF=1`: every dispatch in a command buffer of its own and a table of GPU time per kernel at the end (copies
  and fills by size class); `Q4_PROF=2`: the host's encoding and waiting time.
- Subnormals: Apple GPUs flush FP32 subnormal inputs, intermediates and results to zero (measured on the M4 Max:
  division and square root are IEEE apart from that, on all 4,194,304 probe inputs). The canonical bits therefore hold
  wherever no value of a computation is subnormal; the MXFP4 decoder builds a subnormal E8M0 scale from two normal
  factors on Metal, so its values stay exact. The Metal tests compare a subnormal as the zero of its sign and leave
  out the special-value cases that plant subnormals.

## 6. Several GPUs, expert tiers, graphs, MTP

### 6.1 Layer split first

- Devices get contiguous layer ranges in proportion to their free memory after the shared parts (or
  `gpu_backend_options::split`). The first device holds the token embedding (when it is on a device), the last the
  head and the MTP layer; a PLE layer stays with its range (its rows come in the step record, 4.10). Each layer's KV
  pages and state live on its device; a restore point is one slot per device.
- At each boundary the residual `[T][D]` FP32 crosses once per step (32 KB per token for A35): peer copy when the pair
  can (`cudaDeviceCanAccessPeer` / `hipDeviceCanAccessPeer` through `Q4G`), else through pinned host memory. Devices
  run one after the other at T = 1; prefill can pipeline micro-batches of 64 inputs across devices (later).
- jupiter (3 × V100 PCIe Gen3, no NVLink) is where 1, 2 and 3 GPUs are measured; GPU index 3 there (Quadro P400) is
  never used.
- Expert parallelism (later): a layer's experts spread over devices; each device computes its `d_j` rows, the owner
  of the layer weights and combines them in slot order (bits unchanged, 4.7).

### 6.2 Expert tiers and the CPU lane

- A table per (layer, routed expert): VRAM slot, RAM, or file only. The plan (`q4_dev_weights.cpp`) fills VRAM with
  the non-expert weights first (the shared experts among them), then the routed experts by a static score (by index
  first; later by measured routing frequency), within `free − vram_reserve − KV − scratch`.
- At an MoE layer with any expert outside VRAM, the router's choices (`T·k` int32) and the layer's input rows (`T·E`
  floats) are copied to the host. For each missing expert: with 4 or more inputs of the step routed to it, it is
  copied into a VRAM slot (least recently used out) on the copy queue and runs on the GPU; with fewer, the CPU lane
  computes its `d_j` rows (`q4_dev_lane.cpp`, threads, the canonical arithmetic of 5.4) and uploads them (`E·4` bytes
  each) into the `lane` buffer `q4k_moe_down` reads. Same bits either way. The counters give `expert_hits` /
  `expert_lookups`.
- RAM tier: pinned when allowed (WSL pins only about 1 GB: plan), else the mapped file's pages; the SSD tier is the
  mapped file, read ahead by the lane threads for the experts the router chose (later: predicted from the previous
  layer).
- On an integrated GPU (sun) everything is device-visible: one tier.

### 6.3 Graphs

- A decode step (T = 1, the same flags) is captured once and replayed: every kernel reads T, n0, the pool counts and
  the slot from the device copy of the record and launches a grid sized for the capacity, skipping work past the live
  sizes (attention: `min(64, ⌈(top_k + kp − 1)/64⌉)` partial slots per token for QSA, 33 for A35, and 64 for dense
  layers, whose slots loop over their chunks: 4.8.7). Buffers come from arenas fixed at creation, so addresses do not
  move.
- With every expert in VRAM a step is one graph. With a RAM tier the step is split into one graph per span between
  MoE layers (the host acts at each MoE layer, 6.2).
- CUDA graphs via stream capture (CUDA 12.0), HIP graphs (HIP 5.7+). SYCL: eager on an in-order queue first; the
  `sycl_ext_oneapi_graph` extension later. The emulation runs eagerly. Graph runs must equal eager runs bit for bit
  (a Step 9 test).

### 6.4 MTP on the device

- Alongside the trunk (when `mtp` is on): after each trunk step, the MTP block runs over the step's tokens, token i
  paired with the trunk's hc-wide output of token i − 1 and the first with the previous step's `last_h`
  (`q4_ref.cpp:2251`), without logits.
- `draft()`: n_max iterations of embed → `q4k_mtp_in` → MTP layer → head → `q4k_draft_pick`, all on the device; once
  the stop flag is set (`p_top < p_min`), the remaining iterations' kernels return at once, so the whole loop is one
  graph and one copy back (tokens and count). Before the loop the MTP layer's unfinished-pool block and cell count are
  saved and after it restored (the reference truncates its MTP memory the same way, `q4_ref.cpp:2330`, `:2368`).
  The draft loop's per-iteration inputs (the RoPE rows of the draft positions and of the pools they complete) are not
  in the trunk's record: `q4_step_builder` has no entry for them yet; G11 adds one (`q4_dev_step.h`, reviewed by G1).
- Verification is the engine's: `append` of the drafts with `logits_mode::all` (T = drafts + 1 ≤ 8, the GEMV path),
  then a restore point to drop the rejected ones.

## 7. Testing without a GPU

### 7.1 The compile gate

`tools/qwen4/gpu_compile_check.sh --toolchains PREFIX` (1.2) on every change to `src/qwen4moe/gpu` or `sycl`: every
target, warnings as errors, the lint. CI runs the same targets in the vendors' containers (plan 4.8).

### 7.2 The emulation (`src/qwen4moe/gpu/q4_gpu_emu.h`)

- Compile a kernel source as C++ with `-DQ4_GPU_EMU` (and `-DQ4_EMU_WARP=16` or `64`; 32 by default): `q4_gpu.h` then
  provides `threadIdx`, `__syncthreads`, `__shfl*` and the `hip*` runtime subset the engine uses (memory, copies,
  streams and events as synchronous calls, device properties of a fake device "emu16/32/64").
- A launch runs its blocks one after the other; the threads of a block run as fibers (ucontext; default, the same
  interleaving every run) or as threads (`Q4_EMU_THREADS=1`, the default under ASan and TSan, which then see every
  access, shared-memory races included). Dynamic shared memory is filled with `0xff` before each block, so a read of
  an unwritten slot gives NaN.
- Checked: a lane that returns or reaches a barrier while its warp waits in a shuffle; a barrier after a thread of the
  block returned; deadlock; block shape (1-D, a multiple of 64, at most `Q4_NT_MAX` = 512); more than 48 KiB of
  dynamic shared memory. A violation fails the launch (`hipErrorLaunchFailure`) and `q4emu::last_message()` says why.
  `hipFuncGetAttributes` reports 512 threads and 48 KiB, so `q4g_check_kernel` behaves as on a GPU.
- Not modelled: timing, memory spaces (device pointers are host pointers), concurrency between queues, two shuffles
  in complementary branches matched with each other.
- Why our own and not HIP-CPU (evaluated here): HIP-CPU (last commit `e112c935`, March 2024) has wave64 only (no 16
  or 32), missed two of the planted rule breaks (the lane-divergent shuffle and the barrier after a return), and
  built in 23.9 s against about 4 s.

### 7.3 Kernel tests

`tests/qwen4moe/gpu/test_<family>.cpp`, each built at widths 16, 32 and 64 (1.5 item 4), with a shared helper
`tests/qwen4moe/gpu/q4_test_util.h` (seeded inputs, bit comparison, error report, reference dump capture):
- **Bitwise (class B)**: random inputs with fixed seeds over the sizes of 2.2 and the edges (k = 1, 15, 16, 17, 33,
  96, 4096 + 32; T = 1 to 8, 9, 63, 64, 65, 600), kernel against `q4_canon.h`.
- **Against the reference**: the test runs `q4::ref_engine` with a dump callback on each tiny model (the four
  loadable ones in F32, and the 15 quantised copies of q4tiny-wide), feeds an operation's dumped inputs to the kernel
  and compares the output with the dumped output in the class section 4 gives. Selections use the forced-selection
  mode after a flagged near-tie. Some names repeat inside a layer (`norm` for every norm, `Kcur` and `Vcur` twice,
  `attn_output` in GDN and attention layers, `conv_state_at` in GDN and PLE): `q4_test_util.h` keys a dump by layer,
  name and its occurrence within the layer.
- **Properties**: one step of T inputs = T steps of one (GDN scan, PLE conv, pools), restore = fresh, copy = original;
  on hardware also graph = eager.
- **Lane parity**: random routing with experts split between the emulated GPU and the CPU lane: class B.
- Every test prints its worst measured errors, so each bar is justified by a measured run and can be tightened
  (plan section 5).

### 7.4 SYCL tests

`tests/qwen4moe/sycl/test_<family>_sycl.cpp` run the same cases (shared test code) through the SYCL launchers on the
OpenCL CPU device (`ONEAPI_DEVICE_SELECTOR=opencl:cpu`) at sub-groups 16 and 32: class B against `q4_canon.h`, so
SYCL, the emulation and the CPU agree bit for bit before any GPU runs. `tools/qwen4/gpu_emu_tests.sh` (G0) builds and
runs both kinds (and an ASan threads build at width 32), at `-j2` in the workspace.

### 7.5 On the test machines (Step 9, when the owner says they are free)

| Machine | Runs |
| --- | --- |
| jupiter: 3 × V100 32 GB, sm_70, Linux, CUDA 12.x | probe; every kernel test on the device (class B against `q4_canon.h`: the canonical bits must equal the emulation's); fast paths (F); end to end against the CPU backend on the tiny models; 1, 2 and 3 GPUs; graph = eager; the real model. GPU 3 (Quadro P400) never. |
| sun: Radeon 8065S (gfx1151, RDNA 3.5, wave32), 192 GB unified LPDDR5X, ROCm 7.14 on Linux (plan section 8; HIP SDK on Windows if the owner boots it) | the same; the integrated-memory path; the WMMA fast path; the Windows polling test |
| uranus: Arc B580 12 GB (bmg_g21), Windows icx and WSL2 icpx | sub-groups 16 and 32; the same tests; XMX; the RAM tier at 12 GB |

A canonical result that differs from the emulation on a GPU is a portability bug (a contraction, a library call, a
flushed subnormal); the probe kernel of 5.4 narrows it down. What no machine covers stays compile-checked (plan
section 8).

### 7.6 Metal tests

On a Mac with an Apple7 GPU under macOS 27 (`MAYA_ENABLE_METAL`, `tests/qwen4moe/metal/`): `test_ctx_metal` (the
context), `test_mm_metal` (every decoder, GEMV and GEMM of `Q4_WTYPES` bit for bit against `q4::dequantize_row` and
`q4c_gemv_row`, the 128-thread norm), `test_backend_metal` (G12's suite against `make_cpu_backend`), and
`test_gemv1_metal` (the T = 1 Q8_0 kernels of 5.7: the canonical one bit for bit `q4c_gemv_row` with every epilogue,
the fast one within its bar and the same bits twice), and
`test_<family>_metal` for attn, decode, elem, gdn, gemm, gemv, hc, head, moe, norm, ple, qsa and selftest: the shared
test sources with their host side built as the emulation and their kernels launched on the GPU through
`tests/qwen4moe/metal/q4t_metal.h`. `test_gemm_fast_metal` holds the fast prompt GEMM to N(1e-5) of the canonical one
(every type, the epilogues, the grouped launch) and, with `Q4_GEMM_BENCH=1`, times both at the model's shapes. Without
such a GPU every one of them exits 77 (skipped).

## 8. Work breakdown

Each package owns its files; nobody else edits them. Shared headers change only through their owner: `q4_gpu.h`,
`q4_gpu_emu.h`, `sycl/q4_sycl.h`, `q4_exact.h`, `q4_canon.h` (G0); `q4_dev.h`, `q4_dev_step.h`, `gpu/q4a_common.h`
(G1); `gpu/q4a_mm.h` (G2). The argument structs shown in section 4 are fixed and only grow at the end; the other
structs follow 4.14. Every package keeps the compile gate green, names its tests after itself, and checks its N bars
on random A35-shaped layers before freezing them (4.0). Order: G0 → G1, G2
→ G3, G5 → G4, G6 to G11 in parallel → G12.

| Package | Owns (new unless marked) | Tests | Acceptance |
| --- | --- | --- | --- |
| G0 Foundation | exist: `gpu/q4_gpu.h`, `gpu/q4_gpu_emu.h`, `sycl/q4_sycl.h`, the self-test kernels `gpu/q4k_selftest.h`, `gpu/q4g_selftest.cu`, `sycl/q4s_selftest.cpp`, `tools/qwen4/gpu_toolchains.sh`, `gpu_compile_check.sh`, this document; new: `q4_exact.h`, `q4_canon.h`, `tests/qwen4moe/gpu/q4_test_util.h`, `tools/qwen4/gpu_emu_tests.sh` | `test_exact.cpp`; `gpu/test_selftest.cpp` and `sycl/test_selftest_sycl.cpp` (the self-test kernels at NT 64 to 512 against a scalar model, the kernel checks, a 1024-thread launch refused); `gpu/test_layer.cpp` and `sycl/test_layer_sycl.cpp` (the proof kernels: reductions, dot, ballot, F16, int8, rule breaks) | `q4x_*` below 1 ulp on all 2^32 inputs, host = emulation bits; B at 16/32/64 and SYCL 16/32 (the self-test's exact outputs identical in all five runs, as in 1.3); rule breaks caught |
| G1 Context and step | `q4_dev.h`, `q4_dev_step.h/.cpp`, `q4_dev_ple.h/.cpp` (PLE row cache), `gpu/q4a_common.h`, `gpu/q4g_ctx.h/.cu`, `sycl/q4s_ctx.h/.cpp` | `test_dev_step.cpp`, `test_dev_ple.cpp` (host); `gpu/test_ctx.cpp`, `sycl/test_ctx_sycl.cpp` | RoPE rows, applied on the CPU, give `Qcur` and `Kcur` (the layer's second `Kcur`) from `Qcur_normed` and `Kcur_normed`, and `indexer_q` and `indexer_pool_k_new` from the `norm` dumps before them times the norm weights, bit for bit; PLE rows and gather give `ple_embd` bit for bit with the row cache at 0, 1, 3 and all rows and prefetch on and off; the cache against a `std::unordered_map` model; positions of embedding rows and "zyxt"; memory, copies, events under the emulation |
| G2 Weights and decoders | `q4_dev_weights.h/.cpp`, `gpu/q4a_mm.h`, `gpu/q4k_decode.h`, `gpu/q4g_decode.cu`, `sycl/q4s_decode.cpp` | `gpu/test_decode.cpp`, `sycl/test_decode_sycl.cpp` | B against `q4::dequantize_row` for every type of 3.4 on `quant_goldens.bin`, random blocks and the 15 tiny copies; the plan of every tiny model matches the reference's views |
| G3 GEMV | `gpu/q4k_gemv.h`, `gpu/q4g_gemv.cu`, `sycl/q4s_gemv.cpp` | `gpu/test_gemv.cpp` (+ SYCL) | B against `q4c_gemv_row` (types × sizes × T 1..8 × epilogues); P(1e-6) against the reference's matmul dumps; the dp4a path within its bar |
| G4 GEMM | `gpu/q4k_gemm.h`, `gpu/q4k_mma_nv.h`, `gpu/q4k_mma_amd.h`, `sycl/q4s_xmx.h`, `gpu/q4g_gemm.cu`, `sycl/q4s_gemm.cpp` | `gpu/test_gemm.cpp` (+ SYCL) | B equal to the GEMV column by column for T up to 600 and odd shapes; fast paths compile on every target; F on hardware (Step 9) |
| G5 Norms, RoPE, elementwise | `gpu/q4a_norm.h`, `gpu/q4k_norm.h`, `gpu/q4k_elem.h`, `gpu/q4g_norm.cu`, `gpu/q4g_elem.cu`, SYCL twins | `gpu/test_norm.cpp`, `gpu/test_elem.cpp` | B against `q4_canon.h`; U(4) against `hc_norm`, `Qcur_normed`, `Kcur_normed`, the GDN output `norm`, and `q_conv_predelta`/`k_conv_predelta` (from `q_conv`/`k_conv`) |
| G6 HC | `gpu/q4a_hc.h`, `gpu/q4k_hc.h`, `gpu/q4g_hc.cu`, `sycl/q4s_hc.cpp` | `gpu/test_hc.cpp` | `hc_mixed`, `hc_inject`, `hc_combine`, `l_last` N(1e-6) on all tiny models (merged and separate, 1-D and 2-D norms); B against `q4_canon.h` |
| G7 MoE | `gpu/q4a_moe.h`, `gpu/q4k_moe.h`, `gpu/q4g_moe.cu`, `sycl/q4s_moe.cpp` | `gpu/test_moe.cpp` | selections S (with planted ties), weights U(8), `ffn_out` N(1e-6); prefill = decode per token (B); lane parity (B) |
| G8 QSA | `gpu/q4a_attn.h`, `gpu/q4k_qsa.h`, `gpu/q4k_attn.h`, `gpu/q4g_qsa.cu`, `gpu/q4g_attn.cu`, SYCL twins | `gpu/test_qsa.cpp`, `gpu/test_attn.cpp` | F32 KV against the reference: every step of q4tiny-sparse: selection S; indexer dumps U(4) / P(1e-6); attention N(2e-6) for 1 to 600 inputs, across step boundaries, after a restore inside a pool. F16 and Q8_0 KV: stored K, V and raw and pooled indexer keys B against the rounding CPU twins; selection S and attention against the oracle runs of 4.0 (same cache type, flash attention off, no rotation), bars and the S tie band measured from those runs. Every KV type: attention fold and merge B for 1 to 2048 chunks; a step cut into 32-token sub-batches = the same tokens in one sub-batch (B) |
| G9 GDN | `gpu/q4a_gdn.h`, `gpu/q4k_gdn.h`, `gpu/q4g_gdn.cu`, `sycl/q4s_gdn.cpp` | `gpu/test_gdn.cpp` | one step = token by token (B); dumps N(1e-5) after 600 inputs; WY against the scan with realistic decays (g ~ U(−5, 0)) over 4096 tokens: the FP32 bar set from that run (start N(2e-6)), the MMA path F(2e-3) after 4096 tokens |
| G10 PLE | `gpu/q4a_ple.h`, `gpu/q4k_ple.h`, `gpu/q4g_ple.cu`, `sycl/q4s_ple.cpp` | `gpu/test_ple.cpp` | `ple_gate` U(8), `ple_conv_out` N(1e-6) on q4tiny-full and q4tiny-wide; history across steps; EOS cut; embedding rows |
| G11 Head and MTP | `gpu/q4a_head.h`, `gpu/q4k_head.h` (embed, mtp_in, draft_pick), `gpu/q4g_head.cu`, `sycl/q4s_head.cpp` | `gpu/test_head.cpp` | logits N(1e-5) with F32 KV; F16 and Q8_0 KV the targets of 4.0; draft tokens S against `ref_engine::mtp_draft` |
| G12 Backend | `q4_dev_backend.cpp`, `q4_dev_forward.cpp`, `q4_dev_lane.cpp`, `gpu/q4g_backend.cu`, `sycl/q4s_backend.cpp` | `gpu/test_backend.cpp`; the serve contract tests on the emulated GPU backend | the `q4_backend.h` contract; end to end on the tiny models: against `make_cpu_backend` with F32 KV, logits N(1e-5); with F16 and Q8_0 KV against the oracle runs of 4.0 (same cache type, flash attention off, no rotation; `make_cpu_backend` keeps FP32 KV and is no target there), bars measured from them; argmax equal where the margin is above 1e-3; chunked = one-shot, restore = fresh, copy, draft; all at widths 16, 32, 64; then Step 9 |
| G13 Vision tower | (plan 4.9) its own design, after 3.1b | | |
| G14 Metal | `metal/q4_metal.h`, `metal/q4m_*.metal`, `metal/q4m_ctx.h/.mm`, `metal/q4m_launch.h`, `metal/q4m_backend.cpp`, `tools/qwen4/metal_flatten.py` | `metal/test_ctx_metal.mm`, `metal/test_mm_metal.cpp`, `metal/test_backend_metal.cpp`, `metal/test_<family>_metal.cpp` | the G2 to G12 bars on an Apple GPU (B against the CPU twins wherever no value is subnormal); the real model against `make_cpu_backend` with `MAYA_Q4_CPU_LANE=off` |

## 9. Issues and open questions

1. **`cmake/qwen4moe.cmake`** (another role's file) needs the changes of 1.5: the stale `q4_hip.h` comment, kernel
   flags, CUDA 100/120 and the HIP architecture list, emulation and SYCL test targets.
2. **Plan section 4 ("Build") asks for `-ffp-contract=on` on gfx942/950.** That contradicts R8 (explicit FMAs).
   Proposal: no implicit contraction anywhere; a gfx942/950 fast path writes its FMAs explicitly in its own vendor
   file. The same paragraph's "wave64 define for gfx9" is not needed: `q4_gpu.h` takes the width from `__GFX9__`.
3. **Plan 3.3 calls the CPU reference "the lane-parity reference for repeatable greedy".** Here lane parity is a
   property of the canonical arithmetic (5.3, 5.4), shared by the GPU kernels and the GPU backend's CPU lane; the
   reference is the tolerance baseline. If the owner wants `--repeatable` GPU output bit-equal to the reference
   engine, `q4_ref.cpp` could call `q4_canon.h` and `q4_exact.h` for its dot products and activations (its owner's
   change); its double-precision sums would still differ in rare last-bit cases. The comment on `q4::dot_row_f32`
   (`q4_quant.h:39-43`, another role's file) says the GPU kernels' lane-parity tests follow the reference's `dot`
   order; under this design they follow 5.3, so that sentence should name `q4_canon.h` (or, if the owner picks the
   reference's order instead, 5.3 changes to eight interleaved chains of multiply-then-add with the `dot` tree and
   tail: still sub-group-independent, at the cost of strided decoding and two instructions per product).
4. **`tools/qwen4/SYCL_TOOLCHAIN.md` recommended two implementations per kernel**; the plan (4.0) and this design say
   one (5.6). Resolved on 4 Dec: the note's status line now says the plan's one-body rule supersedes that
   recommendation, and keeps its reasons for the vendor fast paths.
5. **`q4_backend.h` has no GPU factory.** Proposed `gpu_backend_options` and `make_gpu_backend` (3.10); declared in
   `q4_dev.h` until its owner adds them.
6. **The reference's helpers are private**: `dot`, `rms_norm_row`, `softmax_inplace` sit in an anonymous namespace
   (`q4_ref.cpp:26-280`), `rope_cache` and `ple_rows` are members of the hidden `ref_engine::impl`. GPU tests compare
   against its dumps, not its functions. Exporting `rope_cache` and `ple_rows` would let `q4_dev_step.cpp` call them
   instead of copying their arithmetic (the bit-for-bit tests of G1 guard the copy meanwhile).
7. **Ties.** The reference breaks expert ties with `std::sort` and pool ties with `std::partial_sort` plus a swap;
   neither order is defined. The GPU uses total orders (value descending, index ascending). Exact ties at the cut are
   handled by class S and the forced-selection mode (plan section 5).
8. **Real dimensions are unknown** beyond what the PR's loader fixes (2.3: 40 layers, 10 QSA and 30 GDN by default,
   one kp): the widths of 2.3 are an assumption; every kernel takes its sizes from `hparams`. Once a published GGUF
   of the real model is at hand, section 2 is recomputed from its header and the type order of 3.4 is checked
   against the types its files use. A35's restore point is 66.2 MB per sequence and per point, which bounds how many
   points the serve layer should keep on a 12 GB card.
9. **Not reachable from this workspace**: any GPU; ROCm 6/7 compilers (gfx12 is a clang 18 stand-in; real RDNA4
   builds need ROCm 6.3 or newer); the HIP SDK and MSVC for Windows; the test PCs (no route to 192.168.0.x). The
   Windows rows of 1.4 and the `hipHostMalloc` pragma under HIP 7 are untested until CI or Step 9.
10. **No tiny GGUF has IQ2/IQ3 tensors**: those decoders are covered by `quant_goldens.bin` and random blocks only
    until a tiny copy exists.
11. **Emulation cost**: fibers switch with `swapcontext` (a system call per switch on glibc), so heavy kernels are slow
    in the emulation; tests use the tiny models and short contexts (600 inputs).
12. **Pascal (sm_60/61)**: compile-checked only (plan: experimental); sm_60 has no `__dp4a`, so the int8 fast path
    falls back to the scalar code there.
13. **Batching across sequences** is not in `q4_backend.h` (one sequence per `append`); GEMV columns T > 1 come from
    verification and prefill only. A batched append would be a later interface change.
14. **PLE row cache (4.10)**: its size option (`ple_cache_mb`, 3.10) and its counters (hits, lookups, bytes read) need
    a place in `q4_backend.h` (`counters()` has only the expert pair; another role's file). The real table's size,
    and so whether the cache matters, is unknown until a real file is at hand; the design does not depend on it.
15. **The reference's PLE gather reads the table through the mapping row by row** (`q4_ref.cpp:1714-1730`) and does
    not prefetch: the CPU backend would benefit from the same row cache, which is why it lives in `q4_core`
    (`q4_dev_ple.cpp`) and not in a GPU library; whether `q4_ref.cpp` uses it is its owner's call.
16. **Targets for F16 and Q8_0 KV (4.0)** need two things from other roles. The oracle (`tools/qwen4/oracle`) has
    `--kv-type f16|q8_0` and `--fa`, but keeps llama.cpp's Hadamard rotation for a quantised cache, which the engine
    does not implement: Q8_0 runs must set `LLAMA_ATTN_ROT_DISABLE=1` (the caller can, since the oracle does not
    unset it; an option would be clearer), and the per-op dumps G8 needs must exist for those runs. The
    alternative, or a complement, is a KV-rounding option in `q4_ref` (K, V and the indexer keys rounded through the
    KV type when written; its owner's change), with which the dumps and N bars of the F32 case cover F16 and Q8_0.
17. **Indexer heads of the real model**: A35 assumes 4 (2.3, from `qwen4exp.cpp:489`); if a real file has 32 or 64,
    the indexer is most of the QSA layer's work at 128K (268 of 374 MFLOP, against 34 of 124 with 4 heads) and its
    score kernel wants an MMA path sooner. The kernels take `ih` from `hparams` either way.
18. **Not verified without hardware**: that Xe2 runs 512-item work-groups at sub-group 16 in large-GRF mode (5.1),
    and that cl.exe accepts `_Pragma("unroll")` in nvcc's device pass on Windows (1.4).
19. **Work-groups of 1024**: the review asked for self-test instances at NT = 1024 as well; with `Q4_NT_MAX` = 512 (R4)
    no kernel may use 1024, so the self-test covers 64 to 512, and the tests check that a 1024 launch is refused
    (1.3) and that the context check reports the limit.

## Appendix A. Reference index

Spec: llama.cpp at `c1ba741d` (file names as in the header: `qwen4exp.cpp`, `dnb.cpp`, `hidx.cpp` in
`ref/llama.cpp-qwen4/src`; `graph.cpp`, `model.cpp`, `models.h`, `ops.cpp`, `unary-ops.cpp`, `vec.h` in the full
checkout). Reference: lines of `src/qwen4moe/q4_ref.cpp` as of commit `25bc698` (unchanged at `d307bd0`).

| Operation | Spec (llama.cpp) | Reference | Dumps | Kernel (section) |
| --- | --- | --- | --- | --- |
| sigmoid, silu, softplus, sgn | `unary-ops.cpp:7`, `:31`, `:80`; `vec.h:1090` | `op_*` :37-40 | | `q4x_*` (5.4) |
| dot product | `ggml_mul_mat` (`ggml-cpu.c:1341`) | `dot` :43 | | canonical dot (5.3) |
| RMSNorm | `graph.cpp:2026-2034`, `ops.cpp:4263-4270`; L2 `models.h:14`; gated `qwen4exp.cpp:714-724` | `rms_norm_row` :59 | `norm` | `q4k_norm` (4.4) |
| softmax | `ops.cpp:6003-6039` | `softmax_inplace` :72 | | router (4.7), attention (4.8.7) |
| pool padding | `hidx.cpp:364-367` | `kpool_pad` :226 | | `q4k_qsa_topk` (4.8.6) |
| state init | zeroed recurrent rows of a new sequence | `init_state` :593 | | `seq_clear` (3.9) |
| matmul | `build_lora_mm` `graph.cpp:1908` | `matmul` :654 | per op | `q4k_gemv`, `q4k_gemm` (4.2, 4.3) |
| IMRoPE | `graph.cpp:1859-1880`, `ops.cpp:6318`, `:6351-6420`, `:6423`; uses `qwen4exp.cpp:862`, `:876`, `:1065-1066` | `rope_cache` :692, `rope_apply` :733 | `Qcur`, `Kcur` | host rows + norm kernels (4.5) |
| HC mix | `qwen4exp.cpp:361-428` | `hc_mix` :748 | `hc_norm`, `hc_inject`, `hc_gate`, `hc_mixed` | 4.6 |
| HC combine | `qwen4exp.cpp:430-458` | `hc_combine` :827 | `hc_combine`, `l_last` | `q4k_hc_combine` (4.6) |
| PLE rows | `qwen4exp.cpp:1311-1382`, `:1419-1440` | `ple_rows` :847 | `ple_embd` | host, row cache (4.10) |
| PLE layer | `qwen4exp.cpp:1442-1514` | `ple_layer` :899 | `ple_gate`, `ple_gated_value`, `conv_state_at`, `ple_conv_out` | 4.10 |
| GDN | `qwen4exp.cpp:681-724`, `:1095-1225`, `:1386-1417`; `dnb.cpp:8-51`, `:287-319`; `ops.cpp:10122-10128`, `:11440-11481` | `gdn_layer` :985 | `linear_attn_qkvz`, `beta_sigmoid`, `a_softplus`, `gate`, `conv_output_raw`, `conv_output_silu`, `q_conv`, `k_conv`, `v_conv`, `attn_output`, `new_state`, `final_output`, `linear_attn_out` | 4.9 |
| QSA indexer | `qwen4exp.cpp:821-956`; `ops.cpp:12794-12797`, `:8939-8948`, `:11871`; `hidx.cpp:449`, `:858-897`, `:937-996` | `attn_layer` :1184-1299 | `indexer_k_raw`, `indexer_pool_k_new`, `indexer_k`, `indexer_q`, `indexer_score`, `indexer_top_k`, `indexer_sel` | 4.8.3 to 4.8.6 |
| attention | `qwen4exp.cpp:959-1093`; `graph.cpp:3197`, `:3339` | `attn_layer` :1312-1451 | `Qcur_full`, `Qcur_normed`, `Kcur_normed`, `Qcur`, `Kcur`, `Vcur`, `kq_soft_max`, `kqv`, `attn_pregate`, `gate_sigmoid`, `attn_gated`, `attn_output` | 4.8.1, 4.8.2, 4.8.7 |
| MoE | `qwen4exp.cpp:1227-1281`; `graph.cpp:2409-2823`; `model.cpp:1629-1630` | `ffn_layer` :1458 | `ffn_moe_logits`, `ffn_moe_probs`, `ffn_moe_group_topk`, `ffn_moe_topk`, `ffn_moe_weights_sum_clamped`, `ffn_moe_gate`, `ffn_moe_weighted`, `ffn_shexp`, `ffn_out` | 4.7 |
| output head | `qwen4exp.cpp:565-587` | `head` :1688 | `result_norm`, `result_output` | 4.11 |
| trunk step | `qwen4exp.cpp:460-588` | `trunk_ubatch` :1699 | `ple_embd`, `model.input_embed`, `hc_init`, `h_nextn` | 4.13 |
| MTP block | `qwen4exp.cpp:590-679` | `mtp_ubatch` :1795 | `mtp_tok_embd`, `mtp_hnorm`, `mtp_enorm`, `mtp_eh_proj` | 4.11 |
| cache cut | `hidx.cpp:156-182` (`mem_idx_stale`), `:386-480` | `truncate_mem` :1898 | | 3.6, 3.9 |
| draft | `common/speculative.cpp:1999-2001` (top-k 10), `:2337-2345` (greedy id, stop below `p_min`), `:2358` (`n_max`) | `mtp_draft` :2321 | | `q4k_draft_pick` (4.11), 6.4 |
| positions | `hidx.cpp:884-890` (pools); token positions from the batch | `forward` :2215-2217, :2223-2224 | | 4.5 |
