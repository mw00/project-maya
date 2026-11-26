# sycl/ - Project Maya on Intel GPUs: the SYCL port of the engine

The CUDA engine's sources, migrated to SYCL with Intel's SYCLomatic (dpct) and corrected by a tool, `tools/fixups.py`,
where the tool is wrong: nothing under `src/` is edited by hand. This file is the port's documentation for developers:
its layout, how it is built and tested, and the rules that keep it a port. The user-facing `../docs/INTEL_ARC.md` still
describes the route through llama.cpp's backend and says maya has none for Intel; it is rewritten once the engine runs
on this port.

## Layout

- `CMakeLists.txt` - the port's own project (`cmake -S sycl`). A separate project on purpose: the source lists of the
  CUDA build's `maya_core` and `maya_kernels` are read from `../CMakeLists.txt`, and every source in them is resolved
  to the migrated copy under this directory. A `.cu` without its twin stops the configure.
- `include/dpct/` - Intel's SYCLomatic 2025.3 helper headers, vendored (Apache 2.0 with LLVM exceptions,
  `LICENSE.TXT`). `tools/fixups.py` changes three places in them: the capability the helpers assume (`dpct.hpp`),
  and in `device.hpp` the capability a device reports at run time and the lifetime of the one device manager.
- `include/maya/` - the port's own headers, and the project headers the tool had to change. First on the include
  path, so a header here shadows its `../include/maya` namesake.
  - `sycl_queue.hpp` - the device layer: `q_of()` (a CUDA stream pointer, null meaning the default in-order queue),
    `require_gpu()` (a clear message and exit 77 instead of the runtime's abort when no GPU is visible), and the
    findings about the `xe` driver and Battlemage cards that Strata's port measured: chunked fills, polled host memory,
    the alias check of a large device arena, and the registry of device allocations.
  - `sycl_math.hpp` - the explicitly rounded CUDA arithmetic (`__fadd_rn` and its kind, `__fmaf_rn`) as helpers the
    device compiler is told not to fuse into one FMA, and `dev_clock64()`, which reads zero: SYCL has no device-side
    wall clock here.
  - `sycl_doorbell.hpp` - the accesses that reach memory on an Intel card where the CUDA source wrote `volatile`: the
    uncached loads and stores of host-mapped memory (the CPU-expert handshake's doorbells), the atomic loads and stores
    of device memory that other work-items change or watch, and the bound on every device spin
    (`MAYA_SPIN_MAX=<reads>`, else a per-device default; `-DMAYA_SYCL_SPIN_MAX=<reads>` fixes one).
- `third_party/ggml/ggml-common.h` is never written here. The twins that read ggml's IQ tables name the header's
  own SYCL declaration mode (pass 17 of `tools/fixups.py`), and the CPU reference kernels read its plain one, as in
  maya's build.
- `src/` - the migrated twins, mirroring the tree: `src/X.cu` becomes `src/X.dp.cpp`, a host `src/X.cpp` keeps its
  name, and the kernel-local headers a twin includes come along as `src/kernels/cuda/X.dp.hpp`. `tools/migrate.sh`
  writes them; nobody edits them by hand.
- `tools/migrate.sh` - migrates repo-relative CUDA files (dpct, inside the dev image), then runs `fixups.py` on what
  it wrote.
- `tools/dpct-prelude.h` - what the tool parses the CUDA sources with: the rounded intrinsics are already the helpers
  of `sycl_math.hpp`, so the tool cannot expand them into plain operators.
- `tools/fixups.py` - the port's edits on top of dpct's output, numbered, each with its reason. Idempotent.
- `tools/fixups.d/` - what one twin needs on its own: its path under `sycl/` with `.py` for the extension
  (`x.dp.cpp` is `x.dp.py`, a migrated `x.dp.hpp` header is `x.dp.hpp.py`), for example
  `fixups.d/src/kernels/cuda/glm_fast.dp.py`. It runs before the numbered passes, which cover the migrated headers
  too. A rule that finds neither its text nor what it turns it into stops the tool: it has gone stale.
- `tools/fixups_test.py` - the tool's own tests, on the host (`ctest -R sycl_fixups_selftest`).
- `tools/build.sh` - builds named objects or all of them (`all`), and prints a digest per object that failed.
- `tools/coverage.py` - which CUDA source has a twin, and which target compiles it; `--migrate-list` names the
  files the whole port is made from.
- `tools/get-cuda-headers.sh` - the CUDA 12 headers dpct needs to parse (NVIDIA's pip wheels; dpct stops at CUDA 12.9).
- `tools/Dockerfile` - the dev image with dpct (`docker build -t maya-sycl-dev:latest sycl/tools`).
- `probe/sycl_probe.cpp` - each GPU's name, memory and free memory, the PCIe copy rates, the device read bandwidth, the
  card-to-card copy.

## Build and test

```
source /opt/intel/oneapi/setvars.sh
cmake -S sycl -B build-sycl -G Ninja -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
      -DMAYA_GGML_DIR=/path/to/llama.cpp
bash sycl/tools/build.sh -j 12 all
ctest --test-dir build-sycl -R sycl_fixups_selftest --output-on-failure
ONEAPI_DEVICE_SELECTOR=level_zero:0 SYCL_CACHE_PERSISTENT=0 ctest --test-dir build-sycl -L sycl_parity --output-on-failure
```

- `MAYA_GGML_DIR` is a llama.cpp checkout: the parity programs compare through ggml's own dequantizers and its CPU
  kernels. Empty fetches the commit `third_party/ggml/VERSION.txt` pins.
- `MAYA_SYCL_AOT=bmg-g21` compiles the device code ahead of time for the Arc Pro B60; empty means SPIR-V, JIT at the
  first start of every program.
- `SYCL_CACHE_PERSISTENT=0` is required on Xe2: the persistent JIT cache segfaults there.
- `ONEAPI_DEVICE_SELECTOR` picks the GPU (`level_zero:0`, `level_zero:1`, `level_zero:*`); a bare `level_zero` is
  rejected by the runtime. The number is the runtime's order of enumeration. On this machine, measured on 2026-11-25
  through the cards' energy counters, `level_zero:0` is the card at PCI `03:00.0` and `level_zero:1` the one at
  `13:00.0`, which also drives the desktop: a number alone does not say which card it is.
- How much memory a card has free is read from the device, `sycl::ext::intel::info::device::free_memory`;
  `build-sycl/sycl_probe` prints it (`free=`). The `xe` driver keeps no counter for these cards in sysfs. Leave at
  least 1 GiB free on every card: an allocation past VRAM does not fail there, the driver evicts, and the card can
  wedge.
- A parity test ends with exit 77, a skip to ctest, when no GPU is visible to it. `ple_parity` skips the same way
  while the Qwen artifact it reads is not on the machine. It carries its own label, `sycl_needs_inputs`: ctest's `-L`
  takes a regular expression, so `-L sycl_parity` selects the other 28 programs exactly.
- Ending a program while a kernel of its own is in flight on a card (Ctrl-C, a kill) can leave that card in a state
  the driver logs as a compute fault, a blitter fault and the blitter's `Engine memory CAT error`. In that state the
  next program's first copy from unpinned host memory waits for minutes, on either card (2026-11-26: 3 of 3). A program
  that has pinned host memory allocated before that copy was not held up (2 of 2), and ending the waiting program
  clears the state. The port does not protect a program against it yet: end a program that waits, and start it again.
- Four of maya's 33 parity programs are not built, each for a stated reason. `pf_wmma_parity` and
  `qsa_prompt_attn_parity` test the tensor-core paths, which wait for the matrix-unit port. `iq_parity` reads rows
  that `gguf-py` generates (`tools/iq_fixture.py`) and `native_expert_parity` takes a real GGUF shard: neither is a
  registered test in maya, and neither is self-contained.

## Regenerating a twin

```
bash sycl/tools/migrate.sh src/kernels/cuda/<name>.cu      # one source, several, or all of them
python3 sycl/tools/fixups.py                               # once more over everything: it must change nothing
python3 sycl/tools/coverage.py

bash sycl/tools/migrate.sh $(python3 sycl/tools/coverage.py --migrate-list)   # every twin, from the tool
```

- `MAYA_SYCL_KEEP_OUT=<dir>` keeps the tool's raw output tree, as it was before `fixups.py` touched it.
- `MAYA_SYCL_GGML_INC=<dir>` names the directory holding `ggml.h`, for a file that includes it; by default the
  checkout a root build fetched is used, and without any the script stops.
- `fixups.py <twin path under sycl/>...` works on those twins only. A path it does not know is an error, not a skip.
- `sycl/src` is nothing but what these two make of the CUDA sources. When the tool or a rule changes, delete it and
  make it again with the last command: a twin kept from an older run is how a half-migrated header and two stale rules
  survived in this tree until a clean regeneration on 2026-11-25, while every check on the tree as it stood passed.
  The tool's raw output is the same from run to run, compared for the whole tree, so the second `fixups.py` run
  changing nothing is the whole check.

## What the port assumes about the device

`tools/fixups.py` sets the capability dpct's helpers see to 610, a Pascal: every branch the CUDA sources guard with
compute capability 700 or 800 is compiled out, and the plain alternative each of them ships is what remains. That is
the tensor-core code written in inline PTX (`mma.sync`, `ldmatrix`), the `cp.async` pipelines and the `wmma` variants.
Their port to Intel's matrix units is work still to do.

The same 6.1 is what a device answers at run time (pass 2c). maya's launchers ask the device for its compute
capability in 21 places and pick their kernel by the answer; they have to pick the ones that were compiled. Left to
the tool, the answer is parsed off the device's version string, which on an Intel GPU is the driver's (`20.1.0` on an
Arc Pro B60): every `>= 8` gate then opens onto code that is compiled out. `qsa_prompt_attn` ran that way, with every
matrix product compiled to nothing, and still returned a result: no error, only a parity test saw it.

The third assumption is that a `volatile` access is an access to memory. In the CUDA sources it is, and three kinds
of code lean on it: a grid barrier polls a counter, a split's last block waits on a done-flag, the host writes an
answer into mapped memory and a kernel spins until its sequence number appears. An Arc does not keep that promise.
`glm_hc_parity`'s fused kernel polls its grid barrier through `*(volatile unsigned long long *) ctr`: on one of the
B60s here it hung in every run, until ctest's 1500 s were over, while the same binary passed on the other. A
32-work-group arrive-and-poll barrier of its own, with staggered arrivals, put numbers on it: on `level_zero:0` a
`volatile` poll hung in 6 of 6 runs (and in 1 of 3 with simultaneous arrivals), on `level_zero:1` in 0 of 8; the two
boards report the same device and subsystem IDs. The difference is what else touches the card: the same poll that
hangs alone on `level_zero:0` passed in 6 of 6 runs with a second program submitting a brief kernel to that card every
250 ms, which is what the desktop's compositor does on `level_zero:1` all along. The same poll with a device-scope
fence inside the loop passed on both cards, so the load was reading a cached line. An atomic load passed 18 of 18, on
both cards. What replaces the `volatile` follows the memory (pass 21): device memory takes an atomic, host-mapped memory the uncached read hint of
pass 9, and the two do not swap: a device poll on the hint hung on both cards, 9 of 9. Nothing in the port polls
through a `volatile` now, and the tool stops on one it cannot place.

## What the tool gets wrong, and where it is put right

Each pass in `tools/fixups.py` says what it met and why its fix is right; this is the index.

- Streams: a null `cudaStream_t` is the default stream, not a null queue (pass 4); `cudaMemcpy` and `cudaMemset`
  are synchronous (5, 5b).
- The capability, at compile time (2) and at run time (2c).
- Arithmetic the tool spells the CUDA way or rewrites loosely: the rounded intrinsics (3, 15), `__ldg` through a
  cast, where it drops a cast to float and reads one byte (20: the CUDA source decides, and a shape the pass does not
  read stops the tool).
- ggml's IQ tables (11, 17), see below.
- Kernel names and launches (16, 18, 19).
- On the device: the doorbell loads and stores that reach host-mapped memory (9), every other `volatile` access
  and every device read of the host-written response structs (21), the native router's synchronization rows (12),
  `%globaltimer`, which reads zero here (13).
- At exit: the device manager (2d) and the tool's static memory objects (10) outlive what frees through them.
- Errors and exits: `cudaGetErrorString` (6), a `check()` left empty (7), a program without a GPU (8),
  `sycl::free` takes `void*` (14).

## ggml's tables

ggml's IQ tables are read the way the CUDA source read them, as constants by name. Parsed as CUDA the tool turned each
`__constant__` table into a kernel argument and a parameter of every function down the call chain, one table per call
site whatever quant type it needs; the twins undo that and name `ggml-common.h`'s SYCL declaration mode instead, where
the tables are plain `const` arrays that device code can index.

## Rules

1. A CUDA source is never edited for the port. The port is this directory and the tool that produced it.
2. A twin is overwritten by the next `tools/migrate.sh` of its source. An edit that is the port's and not the
   migration's lives in `tools/fixups.py` or in the twin's file under `tools/fixups.d/`, never only in the twin.
3. Every `fixups.py` pass says what dpct got wrong and why the fix is right; a rule that no longer matches anything is
   removed, not left to rot.
4. `fixups.py` is idempotent: run a second time, it changes nothing. A pass that would add half a file again, or 8 KB,
   stops the tool: a rewrite is repeating text. `fixups_test.py` holds both to it.
5. A kernel counts as ported when its parity program passes on the card against the CPU reference, and the parity
   program's own checks are not vacuous (a test that cannot fail proves nothing).
6. Device code follows the CUDA kernel's arithmetic; where the two must be bit-equal, the parity test says so.

## Ported so far

- The kernel library: all 57 sources of maya's `maya_kernels`, 54 CUDA units as twins and three plain C++ sources,
  compiled by `maya_sycl_kernels` (`tools/coverage.py`). The 28 parity programs of those kernels pass against their
  CPU references on both Arc Pro B60, three runs per card, 31 s a run (2026-11-26): `dequant_s2`, `s2_gemv`, `iq1_s`,
  `shared_expert`, `gr`, `glm_hc`, `router_sigmoid`, `glm_kda`, `glm_ffn`, `glm_dsa`, `glm_kv_stream`, `glm_layer`,
  `gdn`, `s2_gemv_q8`, `sampler`, `rope`, `quantize_act`, `router_top10`, `s_gemv`, `elementwise`, `bf16_gemv`,
  `s_gemv_q8k`, `qsa`, `kv_q8`, `kv_stream`, `kv_hybrid`, `kv_q4`, `cvec`. `ple_parity` builds and skips until its
  Qwen artifact is on the machine.
- Not yet: the engine's own sources beyond the four units of `src/core` (the GLM engine, the prefill path,
  `generate.cpp`, `ds4`), the tensor-core paths, and any tuning for the card.
