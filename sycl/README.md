# sycl/ - Project Maya on Intel GPUs: the SYCL port of the engine

The CUDA engine's sources, migrated to SYCL with Intel's SYCLomatic (dpct) and finished by hand where the tool could
not. This file is the port's documentation for developers: its layout, how it is built and tested, and the rules that
keep it a port. The user-facing build and run instructions are [`../docs/INTEL_ARC.md`](../docs/INTEL_ARC.md).

## Layout

- `CMakeLists.txt` - the port's own project (`cmake -S sycl`). A separate project on purpose: every source it lists is
  taken from `../src` unless this directory carries a migrated copy.
- `include/dpct/` - Intel's SYCLomatic 2025.3 helper headers, vendored unmodified (Apache 2.0 with LLVM exceptions,
  `LICENSE.TXT`).
- `include/maya/` - the port's own headers. First on the include path, so a header here shadows its `../include/maya`
  namesake.
  - `sycl_queue.hpp` - the device layer: `q_of()` (a CUDA stream pointer, null meaning the default in-order queue),
    `require_gpu()` (a clear message and exit 77 instead of the runtime's abort when no GPU is visible), and the
    findings about the `xe` driver and Battlemage cards that Strata's port measured: chunked fills, polled host memory,
    the alias check of a large device arena, and the registry of device allocations.
- `src/` - the migrated twins, mirroring the tree: `src/X.cu` becomes `src/X.dp.cpp`, `src/X.cpp` stays `src/X.cpp`.
  `tools/migrate.sh` writes them; nobody edits them by hand.
- `tools/migrate.sh` - migrates repo-relative CUDA files (dpct, inside the dev image), then runs `fixups.py`.
- `tools/fixups.py` - the port's edits on top of dpct's output, numbered, each with its reason. Idempotent.
- `tools/get-cuda-headers.sh` - the CUDA 12 headers dpct needs to parse (NVIDIA's pip wheels; dpct stops at CUDA 12.9).
- `tools/Dockerfile` - the dev image with dpct (`docker build -t maya-sycl-dev:latest sycl/tools`).
- `probe/sycl_probe.cpp` - each GPU's name and memory, the PCIe copy rates, the device read bandwidth, the
  card-to-card copy.

## Build and test

```
source /opt/intel/oneapi/setvars.sh
cmake -S sycl -B build-sycl -G Ninja -DCMAKE_CXX_COMPILER=icpx [-DMAYA_SYCL_AOT=bmg-g21]
cmake --build build-sycl
ONEAPI_DEVICE_SELECTOR=level_zero:0 SYCL_CACHE_PERSISTENT=0 ctest --test-dir build-sycl -L sycl_parity --output-on-failure
```

- `MAYA_SYCL_AOT=bmg-g21` compiles the device code ahead of time for the Arc Pro B60; empty means SPIR-V, JIT at the
  first start of every program.
- `SYCL_CACHE_PERSISTENT=0` is required on Xe2: the persistent JIT cache segfaults there.
- `ONEAPI_DEVICE_SELECTOR` picks the GPU (`level_zero:0`, `level_zero:1`, `level_zero:*`); a bare `level_zero` is
  rejected by the runtime.
- A parity test ends with exit 77, a skip to ctest, when no GPU is visible to it.

## Rules

1. A CUDA source is never edited for the port. The port is this directory and the tool that produced it.
2. A twin is overwritten by the next `tools/migrate.sh` of its source. An edit that is the port's and not the
   migration's lives in `tools/fixups.py`, never only in the twin.
3. Every `fixups.py` entry says what dpct got wrong and why the fix is right; a rule that no longer matches anything is
   removed, not left to rot.
4. A kernel counts as ported when its parity program passes on the card against the CPU reference, and the parity
   program's own checks are not vacuous (a test that cannot fail proves nothing).
5. Device code follows the CUDA kernel's arithmetic; where the two must be bit-equal, the parity test says so.

## Ported so far

- Kernels: `dequant_s2`, `s2_gemv`, with their parity programs, passing on both Arc Pro B60 (2026-11-25).
