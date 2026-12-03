# Project Maya - qwen4moe: the SYCL toolchain

`tools/qwen4/sycl_toolchain.sh PREFIX` installs a SYCL 2020 compiler for the engine's Intel backend on Linux x86_64,
without a GPU and without root, and proves it with `tools/qwen4/sycl_probe.cpp`. Then `source PREFIX/sycl_env.sh`.
Everything below was measured in the qwen4moe workspace (Ubuntu 24.04, 4 shared CPUs, no GPU, outbound traffic through
a policy proxy) on 2026-12-03.

## What was tried, in order

| Route | Result |
| --- | --- |
| Intel's oneAPI apt repository (`apt.repos.intel.com`) | **Blocked** by the network policy (the proxy refuses the connection, 403). So are `registrationcenter-download.intel.com` (offline installers), `repositories.intel.com` (GPU driver packages) and `software.repos.intel.com` (Intel's conda channel). Not worked around. |
| Open-source DPC++ (intel/llvm) release tarballs on GitHub | **Blocked**: GitHub answers 403 "access to this repository is not enabled for this session" for `intel/llvm` and `AdaptiveCpp/AdaptiveCpp`. No access was requested. |
| pip | PyPI has Intel's **runtimes** only (`intel-sycl-rt`, `dpcpp-cpp-rt`, `intel-opencl-rt`, `intel-cmplr-lib-ur` 2026.2.1, Linux and Windows wheels). There is no compiler package (`dpcpp`, `icpx`, `intel-dpcpp*`, `adaptivecpp`, `acpp`, `opensycl`, `hipsycl` all 404). |
| conda-forge (`conda.anaconda.org`, reachable) | **Works. This is what the script uses.** Intel publishes the oneAPI DPC++/C++ compiler there (`dpcpp_linux-64` 2026.2.0, the icpx of the oneAPI 2026.2 release) with its SYCL runtime, the Intel OpenCL CPU runtime and the Level Zero loader. The same channel has `intel-compute-runtime` 24.52 (ocloc) and `adaptivecpp` 25.10.0. Installed with micromamba 2.10.0 (a static binary from the same channel, sha256-pinned). |
| AdaptiveCpp built from source against Ubuntu's LLVM | Not needed. Its sources are on GitHub (blocked); conda-forge's binary (25.10.0, LLVM 19) works. Ubuntu's `clang-18`, `llvm-18-dev`, `libclang-18-dev`, `libomp-18-dev` and `llvm-spirv-18` are installable if it ever has to be built. |
| Ubuntu's `intel-ocloc` (apt, 23.43) | Installs and works, but knows Arc A (dg2) and older only. Not used: conda-forge's ocloc 24.52 also covers Arc B. |

## What works

First run: 45 s, including a 1.1 GB download. About 6 GB on disk, 1.5 GB of it the package cache. A second run skips
every part (stamps) and only repeats the self-test (30 s). The self-test builds the probe five ways and runs it on this
CPU:

| Build | Device code | Runs here on | Probe |
| --- | --- | --- | --- |
| `icpx -fsycl` (2026.2.0), 4 s | SPIR-V, compiled at run time | Intel OpenCL CPU runtime 2026.22.10 (`opencl:cpu`) | 5/5 pass |
| `icpx -fsycl -fsycl-targets=spir64_x86_64`, 5 s | x86 AOT | `opencl:cpu` | 5/5 pass |
| `icpx -fsycl -fsycl-targets=spir64,intel_gpu_bmg_g21,intel_gpu_acm_g10`, 8 to 11 s | SPIR-V + Arc B + Arc A binaries (ocloc 24.52) | `opencl:cpu`, from the SPIR-V image (no GPU here for the others) | 5/5 pass |
| `acpp --acpp-targets=generic` (AdaptiveCpp 25.10.0), 6 s | LLVM IR, compiled at run time for the host or to SPIR-V | OpenMP host device; `opencl:cpu` | 3/3 (sub-group 1); 5/5 |

The probe's kernels:

- **rowdot**: FP16 rows times BF16 activations (GGUF bits), one work-group per row. The sum uses an xor-butterfly
  (`permute_group_by_xor`), `select_from_group`, the built-in `reduce_over_group`, local memory, `group_barrier` and a
  `shift_group_left` tree. It runs with the sub-group width pinned to 16, pinned to 32, and left to the compiler.
  Largest error, as a fraction of sum|terms|: 7.0e-9 (DPC++) and 2.3e-7 (AdaptiveCpp, whose work-group reduction sums
  in order). Every lane's butterfly result is bit-identical.
- **router**: softmax over 256 experts, top-8 by a work-group `maximum` on a packed (probability, index) key, then
  renormalisation. 33 tokens: 0 index mismatches, weights within 1.7e-8 of the host.
- **convert**: float to BF16 (by hand, and through `sycl::ext::oneapi::bfloat16`) and to `sycl::half`, bit-compared
  with host round-to-nearest-even: 0 of 4096 differ.

The device code is real device code. The SPIR-V modules hold `OpGroupNonUniformShuffleXor`, `Shuffle`, `ShuffleDown`,
`OpControlBarrier` and `OpExecutionMode SubgroupSize 16` / `32`. The fat binary holds 6 SPIR-V images and 8 Intel GPU
ELF binaries (`EM_INTELGT`, one per kernel module and GPU).

## Limits

- **No GPU here.** The GPU binaries are built but never run. The CPU device catches algorithm errors (indexing, tails,
  barriers, reductions, assumptions about the sub-group width, which it offers from 4 to 64). It does not catch GPU-only
  ones: local-memory bank conflicts, races that lockstep CPU execution hides, the GPU's rounding of math functions, and
  speed.
- **ocloc 24.52** knows acm-g10/g11/g12 (dg2), bmg-g21, lnl-m, mtl and arl. It rejects ptl (Xe3) and bmg-g31. Always
  keep `spir64` in `-fsycl-targets`: for a device without an AOT binary, the driver compiles the SPIR-V on first use
  (`SYCL_CACHE_PERSISTENT=1` keeps the result).
- **If a kernel does not pin its sub-group width, the compiler picks it per GPU.** The unpinned rowdot and router became
  SIMD32 on bmg and SIMD16 on dg2 (the self-test prints this table from the binaries). A kernel that assumes a width
  must say so with `[[sycl::reqd_sub_group_size(16)]]`. 16 is native on both, and Xe2 has no 8.
- **AdaptiveCpp ignores `reqd_sub_group_size`** ("unknown attribute"). On the OpenCL CPU device it ran 16 wide, and its
  host device is 1 wide. It reports no fp16 aspect and has no bfloat16 type. It is useful as a second compiler (it
  rejects DPC++-only extensions) and for a fast host run. It is not the compiler for Intel GPUs.
- There is no `native_cpu` backend: this build of DPC++ ships the OpenCL and Level Zero adapters only.
- The Intel packages are under the Intel EULA for Developer Tools. The toolchain lives outside the repository, and
  nothing of it is committed.

## Build flags (for cmake/qwen4moe.cmake; not changed here)

The SYCL branch works as written when the C++ compiler is icpx. A scratch copy of the tree with a stand-in
`src/qwen4moe/sycl/*.cpp` configured as IntelLLVM 2026.2.0, built `q4_sycl`, and linked every test with `-fsycl`.
Because `MAYA_ENABLE_SYCL` makes icpx compile the whole engine, these points apply to every target:

- **icpx defaults to `-fp-model=fast`.** On the device that means `-funsafe-math-optimizations -mreassociate
  -freciprocal-math -fapprox-func -ffp-contract=fast`. On the host it adds `-fdenormal-fp-math=preserve-sign` (FTZ/DAZ).
  Results of the same tests:

  | Build | qwen4moe tests |
  | --- | --- |
  | icpx, default flags | `q4_test_quant` **fails**: 8 MXFP4 chunks differ from ggml (FTZ alone reproduces that), and Q8_0 quantisation differs |
  | icpx with `-fno-fast-math` | 4/4 pass |
  | icpx with `-fno-fast-math -ffp-contract=off` | 4/4 pass |
  | g++ 13 | 4/4 pass |

  Use `-fno-fast-math -ffp-contract=off` on Linux. On Windows use `/fp:precise /Qfma-`, or
  `/clang:-ffp-contract=off`; a bare `-ffp-contract=off` is ignored there as an unknown argument. The Windows driver
  mode was checked here with `icx --driver-mode=cl -###`.
- **AOT**: put `-fsycl-targets=spir64,intel_gpu_bmg_g21,intel_gpu_acm_g10` on both the compile and the link step. The
  GPU code is generated at link time. Add `intel_gpu_lnl_m` for Lunar Lake. A cache variable (say `Q4_SYCL_TARGETS`)
  keeps the list in one place. AOT doubled the probe's build time (4 s to 8 to 11 s).
- The sub-group width is part of each kernel's design, so pin it. Keep `-Wall -Wextra`: the probe builds warning-free.

## uranus (Windows + WSL)

- **Windows is the shipping build.** Install Visual Studio 2022 (MSVC toolset and Windows SDK) first, then the Intel
  oneAPI DPC++/C++ compiler (2026.x, the Base Toolkit or the standalone compiler). Its installer hooks into VS. Work in
  the "Intel oneAPI command prompt for Intel 64 for Visual Studio 2022" (`setvars.bat`).
  - Configure with `cmake -G Ninja -DCMAKE_CXX_COMPILER=icx -DMAYA_ENABLE_SYCL=ON`. icx is the MSVC-style driver: it
    uses MSVC's STL, linker and ABI, so CMake takes the `if(MSVC)` branch with `/W4 /permissive- /utf-8`, and `-fsycl`
    is accepted as is. Add `/fp:precise /Qfma-`.
- **Runtime on Windows.** The Arc driver provides Level Zero and the GPU's OpenCL. The SYCL runtime DLLs come with the
  compiler. A user without oneAPI needs them next to `maya-qwen4moe.exe`, or from PyPI (`pip install
  dpcpp-cpp-rt==2026.2.1`, which has win_amd64 wheels), the way Maya already offers AMD's SDK wheels in `.venv`. From
  conda-forge's 2026.2 metadata, the DLLs are `sycl9.dll`, `ur_loader_shared.dll`, `ur_win_proxy_loader.dll`,
  `ur_adapter_level_zero.dll` / `_v2.dll`, `umf.dll`, `sycl-jit.dll`, `libmmd.dll`, `svml_dispmd.dll` and
  `libircmd.dll`. Confirm the set with `dumpbin /dependents` on uranus.
- **AOT on Windows needs `ocloc.exe`.** conda-forge's Windows compiler package has only `opencl-aot.exe` (CPU), so run
  `where ocloc` in the oneAPI prompt. Without it, build `spir64` only, and the driver compiles on first use.
- **WSL (Ubuntu) on uranus** can run this script unchanged for the Linux build and the CPU-device parity tests. To use
  the Arc card from WSL2 it needs Intel's Linux GPU packages (`libze-intel-gpu1`, `intel-opencl-icd` from Intel's
  repository; Ubuntu's 23.43 predates Battlemage) and Intel's oneAPI apt repository. Then `sycl-ls` should list
  `[level_zero:gpu]`. docs/WINDOWS.md notes that WSL2's GPU driver pins only about 1 GB of host RAM. So use WSL for
  builds and smoke runs, and measure on Windows.
- **First check on any Arc machine.** Run `sycl-ls`, then the probe with `ONEAPI_DEVICE_SELECTOR=level_zero:gpu`. All 5
  checks must pass, and rowdot must report the 16 / 32 it was given.

## CUDA/HIP and SYCL: each kernel written twice, or once?

**Recommendation: one algorithm per kernel, implemented twice:** CUDA/HIP (one `.cu` source, HIP through a
name-mapping header, as `cmake/qwen4moe.cmake` already plans) and SYCL. Everything that is not the parallel skeleton
is shared. The reasons:

1. **SYCL for all three does not meet decision 2 (every vendor on Windows and Linux).** There is no SYCL route to AMD
   on Windows. DPC++'s AMD backend is a Linux-only plugin, and conda-forge's Windows AdaptiveCpp builds are CPU and
   CUDA variants only, with no HIP. NVIDIA through SYCL means a third-party plugin or AdaptiveCpp's run-time
   compilation in place of nvcc, CUDA graphs and Nsight. Maya's NVIDIA and AMD tooling and experience are CUDA/HIP.
2. **A SYCLomatic-style migration would not save the second implementation.** The tool is not reachable here (Intel's
   servers and GitHub are blocked). It needs finished CUDA kernels first. Its output becomes a second tree that is
   maintained on its own, tied to a helper layer. llama.cpp's `ggml-sycl` started that way. It still carries 669
   `dpct::` calls and 37 `DPCT1` migration warnings, and it is as large as `ggml-cuda` (51.6k against 54.6k lines).
3. **Upstream writes these kernels twice too, at about one line for one line:** `gated_delta_net` 558 lines in CUDA
   against 670 in SYCL, `dsv4-hc` 341 against 348, `topk-moe` 576 against 631. HIP reuses the CUDA source through a
   365-line mapping header plus 169 HIP-specific conditionals.
4. **The hot kernels differ by vendor anyway.** Prefill GEMM and attention use mma/ldmatrix on NVIDIA, WMMA/MFMA on AMD,
   and joint_matrix/DPAS on Intel. Warps are 32 wide, AMD waves 32 or 64, Intel sub-groups 16 or 32. A single source
   would be full of `#if` exactly where speed matters.
5. **Only the SYCL version can run here.** Each SYCL kernel's parity test runs against the CPU reference on the OpenCL
   CPU device, in CI, at sub-group 16 and 32. CUDA/HIP can only be compiled in this workspace. Write each SYCL kernel
   next to its CUDA sibling, from the same spec. The SYCL build then runs every algorithm before any GPU does.

**How to keep the two from drifting:**

- **One spec per kernel**, which both implementations cite. It fixes the layout, which thread owns what, the tile
  shape, the accumulator types and the reduction order.
- **Shared, compiler-neutral headers for the per-element math.** These cover block decoders, FP16/BF16/FP8 conversion,
  rounding and the gate functions. They are `Q4_HD inline` functions, `__host__ __device__` under nvcc/hipcc and plain
  `inline` under icpx, and the CPU reference uses them too.
- **A thin primitive layer with the same names on both sides**: sub-group sum and max, broadcast, barrier, local
  scratch. A SYCL kernel then reads line by line like its CUDA sibling, and reviewing it is a diff.
- **The same parity test for every backend** (plan step 4.6), run at each sub-group width.

Writing simple kernels once, over a small "work-item" abstraction, would work for norms, RoPE, gates, top-k and the
sampler. Writing them twice is cheap, though, and the abstraction would add a third dialect. It is not worth it for day
one.
