# Project Maya - qwen4moe: the SYCL toolchain

`tools/qwen4/sycl_toolchain.sh PREFIX` installs a SYCL 2020 compiler for the engine's Intel backend on Linux x86_64,
without a GPU and without root, and proves it with `tools/qwen4/sycl_probe.cpp`. Then `source PREFIX/sycl_env.sh`.
Everything below was measured in the qwen4moe workspace (Ubuntu 24.04, 4 shared CPUs of a Xeon with AMX, no GPU,
outbound traffic through a policy proxy) on 2026-12-03, and checked again from a fresh install on 2026-12-04.

**Status (2026-12-04): the last section's recommendation, each kernel written twice, is superseded.** The plan
(`docs/QWEN4MOE_PLAN.md` 4.0: "Each kernel body is written once") and `docs/qwen4moe/GPU_DESIGN.md` (5.6) write every
kernel body once, over `q4_item` and the helpers of `src/qwen4moe/gpu/q4_gpu.h`, and compile it as CUDA, HIP and the
CPU emulation from a `.cu` file and as SYCL from a `.cpp` file in `src/qwen4moe/sycl/`. The self-test kernels
(`src/qwen4moe/gpu/q4k_selftest.h`) give the same bits for every exact result under icpx at sub-groups 16 and 32 (on
`opencl:cpu`) as under the emulation at 16, 32 and 64. The section's reasons still hold for the vendor fast paths
(mma, WMMA/MFMA, `joint_matrix`/DPAS/ESIMD), which live in vendor files; the rest of this note (the install, the flags,
the limits) stands.

## What was tried, in order

| Route | Result |
| --- | --- |
| Intel's oneAPI apt repository (`apt.repos.intel.com`) | **Blocked** by the network policy: the proxy refuses the tunnel (403). So are `registrationcenter-download.intel.com` (offline installers), `repositories.intel.com` (GPU driver packages) and `software.repos.intel.com` (Intel's conda channel). Not worked around. |
| Open-source DPC++ (intel/llvm) release tarballs on GitHub | **Blocked**: GitHub answers 403 "access to this repository is not enabled for this session" for `intel/llvm` and `AdaptiveCpp/AdaptiveCpp`. No access was requested. |
| pip | PyPI has Intel's **runtimes** only (`dpcpp-cpp-rt`, `intel-sycl-rt`, `intel-opencl-rt`, `intel-cmplr-lib-ur` 2026.2.1, Linux and Windows wheels). No compiler: `dpcpp`, `icpx`, `intel-dpcpp`, `dpcpp-cpp-compiler`, `adaptivecpp`, `acpp`, `opensycl`, `hipsycl` and `syclomatic` are 404 (`dpct` exists on PyPI and conda-forge but is an unrelated project). |
| Ubuntu 24.04 apt | No SYCL compiler. It has `intel-ocloc`, `intel-opencl-icd` and `libze-intel-gpu1` 23.43 (Arc A and older, no Battlemage), `libze1` 1.16 and pocl 5.0. `intel-ocloc` 23.43 is installed here and works, but the script does not use it. |
| **conda-forge** (`conda.anaconda.org`, a package registry the policy allows) | **Works; the script uses it.** Intel publishes the oneAPI DPC++/C++ compiler there (`dpcpp_linux-64` 2026.2.0, the icpx of oneAPI 2026.2) with its SYCL runtime, the Intel OpenCL CPU runtime and the Level Zero loader; the channel also has `intel-compute-runtime` 24.52 (ocloc) and `adaptivecpp` 25.10.0. Installed with micromamba 2.10.0, a static binary from the same channel, sha256-pinned. |
| AdaptiveCpp built against Ubuntu's LLVM | Not needed (its sources are on GitHub, blocked). conda-forge's build (25.10.0, LLVM 19) works. |

## What works

A fresh install takes 42 s, including the 1.1 GB download, and uses 6.1 GB: dpcpp 3.6, acpp 1.0, neo 0.3 and 1.1 GB of
downloaded archives (`Q4_SYCL_CLEAN=1` deletes those: 5.0 GB). A second run skips every part and repeats only the
self-test (30 s). `Q4_SYCL_PARTS=dpcpp` is enough to build SPIR-V and run it on the CPU, for CI say: 20 s, 0.8 GB
download, 4.4 GB (3.6 GB without the archives).

| Build | Device code | Runs here on | Probe |
| --- | --- | --- | --- |
| `icpx -fsycl` (2026.2.0), 4 to 6 s | SPIR-V, compiled at run time | Intel OpenCL CPU runtime 2026.22.10 (`opencl:cpu`) | 6/6 pass |
| `icpx -fsycl -fsycl-targets=spir64_x86_64`, 5 to 7 s | x86 AOT | `opencl:cpu` | 6/6 pass |
| `icpx -fsycl -fsycl-targets=spir64,intel_gpu_bmg_g21,intel_gpu_acm_g10`, 9 to 11 s | SPIR-V + Arc B + Arc A binaries (ocloc 24.52) | `opencl:cpu`, from its SPIR-V images (the GPU binaries never run here) | 6/6 pass |
| `acpp --acpp-targets=generic` (AdaptiveCpp 25.10.0), 5 to 6 s | LLVM IR, compiled at run time for the host or to SPIR-V | OpenMP host device; `opencl:cpu` | 3/3; 3/3 |

The probe's kernels (all checked against the host):

- **rowdot**: FP16 rows times BF16 activations (GGUF bits), one work-group per row. Xor butterfly
  (`permute_group_by_xor`), `select_from_group`, `reduce_over_group` for the sub-group and the work-group, local memory,
  `group_barrier`, a `shift_group_left` tree. Run with the sub-group pinned to 16, 32 and 64 (the CPU device offers 4 to
  64, so the NVIDIA/RDNA width 32 and the AMD wave64 width can be exercised here) and unpinned; a pinned run must report
  its width. Largest error as a fraction of sum|terms|: 7.0e-9, 7.6e-9, 9.9e-9, 6.5e-9 (DPC++), 1.7e-7 (AdaptiveCpp,
  whose work-group reduction sums in order). Every lane's butterfly result is bit-identical.
- **router**: softmax over 256 experts, top-8 by a work-group `maximum` on a packed (probability, index) key,
  renormalised. 33 tokens: 0 index mismatches, weights within 1.7e-8.
- **convert**: float to BF16 (by hand and through `sycl::ext::oneapi::bfloat16`) and to `sycl::half`: 0 of 4096 differ.
- INFO: whether FP32 denormals survive on the host and in a kernel (both kept with the flags below).

The device code is real: all 7 SPIR-V modules pass `spirv-val` and hold `OpGroupNonUniformShuffleXor`, `Shuffle`,
`ShuffleDown`, `OpControlBarrier`, `OpGroupFAdd/FMax/UMax`, `OpConvertFToBF16INTEL` and `SubgroupSize 16/32/64`. The
fat binary also holds 8 Intel GPU ELF binaries (IntelGT product family 0x4fa = BMG, 0x4f6 = DG2).

## Limits

- **No GPU here.** The CPU device catches algorithm errors (indexing, tails, barriers, reductions, sub-group width
  assumptions). It does not catch GPU-only ones: local-memory bank conflicts, races that the CPU's execution order
  hides, the GPU's rounding of math functions and its denormal handling, and speed.
- **ocloc 24.52** knows dg2 (acm-g10/g11/g12), bmg (bmg-g21), lnl-m, mtl, arl and the families xe-hpg, xe2-hpg, xe2-lpg.
  It rejects ptl (Xe3) and bmg-g31. Keep `spir64` in the target list: a device without an AOT binary gets the SPIR-V
  compiled by its driver on first use (`SYCL_CACHE_PERSISTENT=1` keeps the result).
- **Name the GPUs with `intel_gpu_*` targets, not `spir64_gen -device ...`.** With the names, DPC++ leaves a kernel out
  of the binary of a GPU that cannot run it (the probe's sub-group-64 kernel gets SPIR-V only). With
  `-fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device dg2,bmg"` ocloc fails on that kernel
  ("Unsupported required sub group size"). The names are also what `if_architecture_is` needs.
- **The compiler picks the sub-group width per GPU unless the kernel pins it.** Unpinned, rowdot and router are SIMD32
  on bmg and SIMD16 on dg2 (the self-test prints the table from the binaries). Pinned, DPC++ builds 16 and 32 for both
  and 8 for dg2 only (a kernel pinned to 8 is left out of the bmg binary). Pin kernels whose algorithm depends on the
  width with `[[sycl::reqd_sub_group_size(16)]]`: both generations have it, Xe2 has nothing narrower, and it is the
  width llama.cpp's SYCL backend uses on Intel (`GGML_SYCL_WARP_SIZE=16`). The engine's kernels carry `Q4S_KERNEL(NT)`
  (`src/qwen4moe/sycl/q4_sycl.h`): the pinned sub-group width (`Q4_SYCL_SG`, 16 by default, or 32), the work-group
  size and `device_has()` (see GPU code below).
- **XMX (`joint_matrix`) runs here only because this Xeon has AMX.** fp16 8x16x16 at sub-group 16 (the Xe2 shape)
  and 8x8x16 at sub-group 8 (the Xe-HPG shape) both matched the host exactly on `opencl:cpu`. With the CPU runtime
  limited to AVX2 (`CL_CONFIG_CPU_TARGET_ARCH=core-avx2`, like most CI runners) the device reports no matrix
  combinations and rejects the kernels. A kernel with the Xe2 shape crashes IGC when the build also targets
  `intel_gpu_acm_g10` (internal compiler error); guarding it with `if_architecture_is` works, but only in an all-AOT
  build (`intel_gpu_bmg_g21,intel_gpu_acm_g10,spir64_x86_64`): with `spir64` in the list it does not compile.
- **AdaptiveCpp ignores `reqd_sub_group_size`** ("unknown attribute"; the probe skips its pinned runs). Its OpenCL
  device ran 16 wide, its host device 1 wide; it reports no fp16 aspect and has no bfloat16 type. It is a second
  compiler (it rejects DPC++-only extensions) and a fast host run, not the compiler for Intel GPUs.
- The runtime ships the Level Zero adapters and a built-in OpenCL adapter. The `native_cpu`, CUDA and HIP adapters it
  knows by name are not shipped. `neo/` also holds an OpenCL GPU driver but no Level Zero GPU driver; `sycl_env.sh` does
  not register it.
- The Intel packages are under the Intel End User License Agreement for Developer Tools. The toolchain lives outside the
  repository and nothing of it is committed.

## Build flags (data for cmake/qwen4moe.cmake, which is not changed here)

The SYCL branch builds as written when the C++ compiler is icpx: a scratch copy of the tree at `4d36e6e` (before that
`c5a7c9d`) with a stand-in `src/qwen4moe/sycl/*.cpp`, configured with `-DCMAKE_CXX_COMPILER=icpx -DMAYA_ENABLE_SYCL=ON`,
identified IntelLLVM 2026.2.0, built `q4_sycl` and linked every test with `-fsycl` (12 s a configuration at `-j2`).
icpx then compiles the whole engine, and **icpx defaults to `-fp-model=fast`**: host and device get
`-funsafe-math-optimizations -mreassociate -freciprocal-math -fapprox-func -fno-signed-zeros
-ffp-contract=fast-honor-pragmas`, the host also `-fdenormal-fp-math=preserve-sign`, and a `main()` compiled that way
sets FTZ and DAZ for the whole process (MXCSR 0x9ff0 instead of 0x1f80; FLT_MIN/2 becomes 0, on the host and in
kernels on the CPU device). In kernels, `sqrt` becomes `native_sqrt`. The tests at `4d36e6e`:

| Build | qwen4moe tests |
| --- | --- |
| g++ 13 | 4/4 pass |
| icpx, default flags | 2/4: `q4_test_quant` **fails** (8 MXFP4 chunks, 4 Q8_0 and 4 Q4_1 quantised blocks, TQ1_0 quantisation; the same at `c5a7c9d`) and `q4_test_sampler` **fails** (its exp is off by 4.1e-6 against a 1e-6 limit; 173 of 1280 draws differ from its reference) |
| icpx `-fno-fast-math` | 4/4 pass |
| icpx `-fno-fast-math -ffp-contract=off` | 4/4 pass |
| the same plus `-fdenormal-fp-math=preserve-sign` | 3/4: `q4_test_quant` fails on MXFP4 and TQ1_0 (so FTZ alone explains those two) |

Kernels differ in one more way: even with `-fno-fast-math`, DPC++ gives fp32 division and `sqrt` OpenCL's accuracy
(2.5 and 3 ulp), where nvcc and clang's HIP default to correctly rounded ones. `-foffload-fp32-prec-div
-foffload-fp32-prec-sqrt` ask for those. DPC++ applies them at the link step, where it builds the device images (ocloc
gets `-ze-fp32-correctly-rounded-divide-sqrt`, the JIT `-cl-fp32-correctly-rounded-divide-sqrt`); on the compile line
alone they change nothing. The self-test builds with them. This change to `cmake/qwen4moe.cmake` passed at `4d36e6e`
with a plain `-DCMAKE_CXX_COMPILER=icpx` (no `CMAKE_CXX_FLAGS`): the 4 tests, and a fifth, scratch-only one that calls
the stand-in SYCL source (its device image carries the two options and runs on `opencl:cpu`):

```cmake
  # after find_package(Threads REQUIRED)
  set(_q4_fp_host "")
  set(_q4_fp_device "")
  set(_q4_fp_device_link "")
  if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    if(MSVC)
      set(_q4_fp_host /fp:precise /Qfma- -Wno-overriding-option)
      set(_q4_fp_device /fp:precise)
    else()
      set(_q4_fp_host -fno-fast-math -ffp-contract=off)
      set(_q4_fp_device -fno-fast-math)
    endif()
    set(_q4_fp_device_link -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
  endif()
  target_compile_options(q4_core PUBLIC ${_q4_fp_host})                # tests and maya-qwen4moe inherit it
  target_compile_options(q4_sycl PRIVATE ${_q4_fp_device} -fsycl)      # replaces PRIVATE -fsycl
  target_link_options(q4_sycl PUBLIC -fsycl ${_q4_fp_device_link})     # replaces PUBLIC -fsycl
```

The device flags keep IEEE semantics and let a*b+c contract into an FMA within an expression (nvcc and hipcc contract
by default too, even across statements); that is a kernel design choice. On Windows (icx in its cl mode, checked here
with `icx --driver-mode=cl -###`), `-fno-fast-math` and a bare `-ffp-contract=off` are ignored ("unknown argument"),
`/fp:precise` alone still contracts, `/fp:precise /Qfma-` warns unless `-Wno-overriding-option` is added, and the two
`-foffload-fp32-prec-*` options are accepted as they are.

GPU code (DPC++ generates it at the link step):

- **AOT**: put the same `-fsycl-targets` on the compile and the link step and keep the list in one cache variable (say
  `Q4_SYCL_TARGETS`). AOT roughly doubles the build time of the probe (5 s to 10 s).
- **ocloc options** go to each GPU target: `-Xsycl-target-backend=intel_gpu_bmg_g21 "-options '...'"`. Both
  `-ze-intel-greater-than-4GB-buffer-required` (for kernels that use a buffer over 4 GiB) and
  `-ze-opt-enable-auto-large-GRF-mode` (lets IGC give a register-hungry kernel 256 registers) build that way. Not with
  `-Xs`: as a plain ocloc argument the build fails ("Invalid option"), and `-Xs "-options ..."` also reaches the SPIR-V
  image, which the OpenCL CPU runtime then refuses to build ("Unrecognized build options"; the program aborts). A GPU
  that JIT-compiles the SPIR-V gets neither.
- **Large-GRF mode and the work-group size.** A kernel in large-GRF mode gets half the hardware threads per XVE (4
  instead of 8), so on Xe2 a work-group at sub-group 16 holds at most 512 items there, and a 1024-item launch of such a
  kernel fails at submit. The engine's kernels therefore declare their size: `Q4S_KERNEL(NT)` carries
  `[[sycl::reqd_work_group_size(1, 1, NT)]]` with NT at most 512 (`Q4_NT_MAX`, rule R4 of the design), so IGC knows
  the size when it picks the mode, and `q4s_check_kernel` reads `kernel_device_specific::work_group_size` at context
  creation, failing with the kernel's and the device's names if it is below NT. The 512 limit in large-GRF mode
  follows from the thread counts; it has not been run on a B580 yet. A launch with another size than the declared
  one throws at submit (SYCL's rule; checked here on `opencl:cpu`: "doesn't match the required work-group size").
- **FP64.** Arc has no FP64; a kernel that uses it compiles and is refused at submit. With `sycl::device_has()` (no
  optional aspect) on the kernel, which `Q4S_KERNEL` adds, icpx reports any FP64 in it at compile time: `uses aspect
  'fp64' not listed in its 'sycl::device_has' attribute [-Wsycl-aspect-mismatch]`, an error under `-Werror` (checked
  here with a `x * 0.5 + 1.0` kernel; with only `reqd_sub_group_size` the same kernel compiles without a word).
  `tools/qwen4/gpu_compile_check.sh` also compiles with `-Wdouble-promotion` and its lint rejects `double` and
  unsuffixed floating literals in GPU files.
- **Device allocations over 4 GiB** also need Level Zero's relaxed size limit
  (`UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`, or allocating through Level Zero itself, as llama.cpp does). Keeping
  every allocation, the expert pool included, in pieces under 4 GiB (and under the device's `max_mem_alloc_size`, to
  be read on uranus) needs neither.

## uranus (Windows + WSL)

- **Windows is the shipping build.** Install Visual Studio 2022 (MSVC toolset and Windows SDK) first, then the Intel
  oneAPI DPC++/C++ Compiler 2026.x (Base Toolkit or the standalone compiler); its installer hooks into VS. Work in the
  "Intel oneAPI command prompt for Intel 64 for Visual Studio 2022" (`setvars.bat`). llama.cpp's SYCL notes report 3.1x
  prompt speed on an Arc B570 from oneAPI 2026.1 over 2025.3, so do not use an older compiler.
  - Configure with `cmake -G Ninja -DCMAKE_CXX_COMPILER=icx -DMAYA_ENABLE_SYCL=ON`. icx is the MSVC-style driver
    (MSVC's STL, linker and ABI), so CMake takes the `if(MSVC)` branches; `-fsycl` is accepted as is. Use the Windows
    flags above.
  - AOT for the B580 is `intel_gpu_bmg_g21` and needs `ocloc.exe` (`where ocloc` in the oneAPI prompt; conda-forge's
    Windows compiler has only `opencl-aot.exe`, which is for CPUs). Without AOT the driver compiles every kernel on
    first start; with it, that step goes away on the B580.
- **Runtime on Windows.** The Arc driver provides Level Zero (`ze_loader.dll` and the GPU driver) and the GPU's OpenCL.
  The SYCL runtime DLLs come with the compiler; a user without oneAPI needs them next to `maya-qwen4moe.exe`, or from
  PyPI (`pip install dpcpp-cpp-rt==2026.2.1`, which has win_amd64 wheels) the way Maya already offers AMD's SDK wheels
  in `.venv`. From conda-forge's 2026.2 package lists and the Linux library dependencies, the set is `sycl9.dll`,
  `ur_win_proxy_loader.dll`, `ur_loader_shared.dll`, `ur_adapter_level_zero.dll`, `ur_adapter_level_zero_v2.dll`,
  `umf.dll`, and the Intel math runtime `libmmd.dll`, `svml_dispmd.dll`, `libirngmd.dll`, `libircmd.dll`. Confirm it on
  uranus with `dumpbin /dependents` and a run from a folder that holds only those.
- **WSL2 (Ubuntu) on uranus** runs this script unchanged for the Linux build and the CPU-device tests. To reach the Arc
  card from WSL2 it needs Intel's Linux GPU user-space packages, newer than Ubuntu's 23.43 (which predates Battlemage),
  and then `sycl-ls` should list `[level_zero:gpu]`. docs/WINDOWS.md notes that WSL2's GPU driver pins only about 1 GB
  of host RAM: use WSL for builds and smoke runs, and measure on Windows.
- **First check on any Arc machine:** `sycl-ls`, then the probe (its header has the Windows command line) with
  `ONEAPI_DEVICE_SELECTOR=level_zero:gpu`. On a B580 that is 5 checks (sub-groups 16, 32 and unpinned, router,
  convert; 64 is not offered), and the INFO line says whether the Arc keeps FP32 denormals (MXFP4 and E8M0 scales
  produce them).

## CUDA/HIP and SYCL: each kernel written twice, or once?

*Superseded on 2026-12-04 (see the status line at the top): kernel bodies are written once. Kept as the record of the
reasoning, and because its points still apply to the vendor fast paths.*

**Recommendation (superseded): one algorithm per kernel, implemented twice:** CUDA/HIP (one `.cu` source through the
portability header `src/qwen4moe/gpu/q4_gpu.h`, already in the tree) and SYCL, with everything that is not the
parallel skeleton shared. Not SYCL for all three, and no SYCLomatic-style migration. The reasons:

1. **SYCL for all three cannot meet decision 2 (every vendor on Windows and Linux).** llama.cpp's SYCL backend dropped
   NVIDIA and AMD in February 2026 "because the oneAPI plugin for Nvidia & AMD GPU is unavailable"
   (docs/backend/SYCL.md at c1ba741d), and this oneAPI runtime ships no CUDA or HIP adapter; the AMD plugin was
   Linux-only anyway. conda-forge's Windows AdaptiveCpp (CPU build) holds only the OpenMP backend
   (`rt-backend-omp.dll`: no OpenCL, Level Zero or HIP backend); its Linux CPU build has OpenMP, OpenCL and HIP. NVIDIA
   through SYCL would also give up nvcc and CUDA graphs (a day-one item of the plan's checklist).
2. **A SYCLomatic-style migration would not save the second implementation.** The tool is not reachable here (Intel's
   servers and GitHub are blocked; no package on PyPI or conda-forge). It needs finished CUDA kernels first, and its
   output becomes a second tree that is maintained on its own, tied to a helper layer we would not own. llama.cpp's
   `ggml-sycl` started that way: 669 of its lines still call `dpct::`, 37 `DPCT1` migration notes remain, a 3.8k-line
   `dpct/` helper tree sits beside it, and its top-level sources are as large as `ggml-cuda`'s (51.6k against 54.6k
   lines).
3. **Upstream writes these kernels twice too, at about one line for one line:** `gated_delta_net` 558 lines in CUDA
   against 670 in SYCL, `dsv4-hc` 341 against 348, `topk-moe` 576 against 631. HIP reuses the CUDA source through a
   365-line mapping header (`vendors/hip.h`); 164 lines in 22 CUDA files mention `GGML_USE_HIP`.
4. **The hot kernels differ by vendor anyway.** Prefill GEMM and attention use mma/ldmatrix on NVIDIA, WMMA/MFMA on AMD,
   and `joint_matrix`/DPAS/ESIMD on Intel. Upstream's CUDA has a tensor-core `gated-delta-net-mma` (551 lines) that its
   SYCL lacks, and its SYCL has DPAS and ESIMD paths (`fattn-dpas`, `fused-gemm-esimd`) built on Intel-only extensions.
   Intel's XMX shapes even differ between Arc A and Arc B (see Limits). Warps are 32 wide, AMD waves 32 or 64, Intel
   sub-groups 16 or 32 (8 too on Arc A). A single source would be full of `#if` exactly where speed matters.
5. **Both halves can be run here, in two different ways.** The SYCL kernels run as the real compiler builds them, on
   the OpenCL CPU device at sub-groups 16, 32 and 64 (XMX kernels only on a CPU with AMX); the CUDA/HIP source runs as
   plain C++ through `q4_gpu.h`'s CPU emulation (`-DQ4_GPU_EMU`, `src/qwen4moe/gpu/q4_gpu_emu.h`, warps of 16, 32 or
   64).
   With a parity test against the CPU reference for each, in CI too, every algorithm has run twice before any GPU
   sees it, and writing the SYCL kernel next to its CUDA sibling checks the spec a second time.

**How to keep the two from drifting:**

- **One spec per kernel**, which both implementations cite: layout, which thread owns what, tile shape, accumulator
  types and reduction order, with the warp width as a parameter: 32 or 64 under `q4_gpu.h`, 16 on Intel (see Limits).
- **Shared, compiler-neutral headers for the per-element math**: block decoders, FP16/BF16/FP8 conversion, rounding and
  the gate functions, which the CPU reference uses too. `q4_gpu.h` holds some of these as `Q4_DEV` functions (plain
  `inline` under icpx and the emulation, `__device__` under nvcc and hipcc; `Q4_HD` marks the ones the host may call
  too); it now compiles under icpx as well, where it includes `src/qwen4moe/sycl/q4_sycl.h`.
- **The same primitive names on the SYCL side.** `q4_gpu.h`'s `q4_lane`, `q4_shfl_xor`, `q4_shfl`, `q4_warp_sum_i32`,
  `q4_warp_max`, `q4_sum16`, `q4_block_sum16` and `q4_block_max` map onto `sycl::sub_group` and the group algorithms
  the probe runs (`permute_group_by_xor`, `select_from_group`, `reduce_over_group`, local memory and `group_barrier`);
  `q4_ballot` is a `reduce_over_group` with `bit_or` over each lane's `1 << lane`, so no extension is needed. A SYCL
  kernel then reads line by line like its CUDA sibling, and reviewing it is a diff.
- **The same parity test for every backend** (plan step 4.6), at each warp width.

Writing the simple kernels once over a small "work-item" abstraction would work for norms, RoPE, gates, top-k and the
sampler, but writing them twice is cheap and the abstraction would be a third dialect. Not worth it for day one.
