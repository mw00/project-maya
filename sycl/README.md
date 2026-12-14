# sycl/ - Project Maya on Intel GPUs: the SYCL port of the engine

The CUDA engine's sources, migrated to SYCL with Intel's SYCLomatic (dpct) and corrected by a tool, `tools/fixups.py`,
where the tool is wrong: nothing under `src/` is edited by hand. This file is the port's documentation for developers:
its layout, how it is built and tested, and the rules that keep it a port. The user-facing `../docs/INTEL_ARC.md` is for
the people who run the engine on this port: what runs, how it is built and started, the PC it was measured on, its limits.

## Layout

- `CMakeLists.txt` - the port's own project (`cmake -S sycl`). A separate project on purpose: the source lists of the
  CUDA build's libraries (`maya_core`, `maya_kernels`, `maya_engine`, `maya_prefill`, `maya_spec`) are read from
  `../CMakeLists.txt`, and the files maya's build adds to them afterwards are read from the files that add them
  (`tools/sources.py`). Every source in them is resolved to the migrated copy under this directory. A `.cu` without its
  twin stops the configure, naming all of them and the command that makes them. Every source of the port's targets,
  twin or not, is written to `<build>/sycl-units.txt`: the list of the one tool run that makes the twins.
- `include/dpct/` - Intel's SYCLomatic 2025.3 helper headers, vendored (Apache 2.0 with LLVM exceptions,
  `LICENSE.TXT`). `tools/fixups.py` changes six places in them: the capability the helpers assume (`dpct.hpp`),
  and in `device.hpp` the capability a device reports at run time, the lifetime of the one device manager, the event
  `sync_barrier` records again on a stream (pass 2e: the one recorded before is kept by the thread that recorded it,
  the newest 512, because this runtime hands a released event to the next command at once while a stream's wait for
  the old record may still be queued on the device; maya-ds4's prompt in chunks stopped for good on it, see "What the
  port assumes about the device"), and `destroy_queue()`, which leaves the device's own two queues alone (pass 2f: a
  null stream is the in-order queue after the migration, and a teardown's `if (s) destroy_queue(s)` met it in every
  stream no prompt had made; destroyed, the next use of it was a jump through freed memory). In the same function the
  record notes the device of the stream it was made on (pass 28: a stream's wait on another device has to know it).
  The tool's BLAS wrappers (`blas*.hpp`) are as they came: their calls go through oneMKL, so everything that compiles or
  links `maya_sycl_engine` does so with `-qmkl=sequential`.
- `include/maya/` - the port's own headers, and the project headers the tool had to change. First on the include
  path, so a header here shadows its `../include/maya` namesake.
  - `sycl_queue.hpp` - the device layer: `q_of()` (a CUDA stream pointer, null meaning the default in-order queue),
    `require_gpu()` (a clear message and exit 77 instead of the runtime's abort when no GPU is visible), and the
    findings about the `xe` driver and Battlemage cards that Strata's port measured: chunked fills, polled host memory,
    the alias check of a large device arena, and the registry of device allocations.
  - `sycl_copy_lane.hpp` - the copy lane: a command list of the card's copy-only queue group in the SYCL context, Level
    Zero's few descriptors for it under names of the port's own and the loader's calls looked up by name. The prompt's
    expert copies go through it beside the kernels (`MAYA_SYCL_COPY_LANE=1`): every SYCL queue of a card under the `xe`
    driver runs its commands one after another, and a stream left waiting holds that one queue.
  - `sycl_blas.hpp` - `gemm_batch_interleaved()`: a `cublasSgemmStridedBatched` over matrices that interleave (GLM's
    prompt attention, a batch over the heads) as one GEMM a matrix, since oneMKL's strided batch refuses a stride
    shorter than a matrix's span and computes nothing.
  - `sycl_math.hpp` - the explicitly rounded CUDA arithmetic (`__fadd_rn` and its kind, `__fmaf_rn`) as helpers the
    device compiler is told not to fuse into one FMA, and `dev_clock64()`, which reads zero: SYCL has no device-side
    wall clock here.
  - `sycl_doorbell.hpp` - the accesses that reach memory on an Intel card where the CUDA source wrote `volatile`: the
    uncached loads and stores of host-mapped memory (the CPU-expert handshake's doorbells), the atomic loads and stores
    of device memory that other work-items change or watch, the bound on the handshake's device spins
    (`MAYA_SPIN_MAX=<reads>`, else a per-device default; `-DMAYA_SYCL_SPIN_MAX=<reads>` fixes one), and `wait_reads()`,
    the bound in reads of the engine's own waits for the host's answer.
  - `sycl_compiled_out.hpp` - `compiled_out<Kernel>()`: the constant false a twin answers where its CUDA source
    dispatches to kernels that cannot be compiled for an Intel GPU (exl3's multi-token prompt kernels; see "What the
    port assumes about the device").
  - `sycl_kda_chunk.hpp` - the chunked recurrence of the linear-attention layers (`native/kda_chunk.cpp`):
    `kda_rec_chunked()`, the door the twin's `kda_rec_split` asks (`MAYA_SYCL_KDA_CHUNK=1`), and
    `kda_rec_chunked_forced()`, the same naming the chunk size (8 or 16) for the test.
  - `sycl_mv_q6.hpp` - the Q6_K mat-vec of the fast decode path (the type of Maya-M's dense weights), its row read in
    coalesced loads (`native/mv_q6.cpp`): `mv_q6()` for one column (checking `skip` on-device) and `mv_q6_nt()` for
    multi-row batches (`nt = 2..8`, reading and unpacking each 210-byte block once across all `nt` activations), the
    doors the twin's `mv` and `mv_nt_launch` ask before their own kernels (`MAYA_SYCL_MV_Q6=0` keeps the twin's), and
    `mv_q6_forced()` / `mv_q6_nt_forced()`, the same without the setting, for the test.
  - `sycl_moe.hpp` - the experts a decode token reads from its own card, the twin's `moe_gate_up` and `moe_down` (IQ2_S
    gate and up rows, IQ3_XXS and IQ3_S down rows) with the signs read from tables (`native/moe_experts.cpp`):
    `moe_gate_up()` and `moe_down()`, the doors the twin's two launchers ask before their own kernels
    (`MAYA_SYCL_MOE=0` keeps the twin's), and `moe_gate_up_forced()` and `moe_down_forced()`, the same without the
    setting, for the test.  `sycl_q6_row.hpp` is a Q6_K row against a q8_1 activation, as `mv_q6.cpp` reads it and as
    the fused shared expert's rows are read.
- `third_party/ggml/ggml-common.h` is never written here. The twins that read ggml's IQ tables name the header's
  own SYCL declaration mode (pass 17 of `tools/fixups.py`), and the CPU reference kernels read its plain one, as in
  maya's build.
- `src/` - the migrated twins, mirroring the tree: `src/X.cu` becomes `src/X.dp.cpp`, a host `src/X.cpp` keeps its
  name, and the kernel-local headers a twin includes come along as `src/kernels/cuda/X.dp.hpp`. A host file has a twin
  where the tool changed it, where it reaches a migrated header lying beside it, or where it has a rule file of its
  own under `tools/fixups.d` (then maya's text, for the rules to run on: `src/core/glm_helper_link.cpp`); any other
  stays in maya's tree, compiled as it is. `tools/migrate.sh` writes the twins; nobody edits them by hand.
- `tests/` - the twins of maya's GPU test programs under `tests/`, made the same way (`tests/X.cu` becomes
  `tests/X.dp.cpp`): the GLM engine's, which the build registers under the label `sycl_glm`. Written for the port, not
  migrated: `glm_agreement.py`, the reference agreement on the real pack ("Build and test"), and its test on the host,
  `glm_agreement_test.py`.
- `tools/migrate.sh` - runs dpct in the dev image and takes its output over into the tree, then runs `fixups.py` on
  what it wrote. Its header is its documentation, the sections "Regenerating a twin" below included.
- `tools/sources.py` - reads the files maya's build adds to its libraries after their `add_library()` calls
  (`target_sources()` in `cmake/glm_dsa.cmake` and one registration file per feature in `cmake/glm_dsa.d/`: the
  glm-dsa family, 46 files), as a GPU backend evaluates their conditions. Reading the `add_library()` calls alone left
  those out of the port, and `maya` did not link. It stops on a condition it does not know and on a file under `cmake/`
  that is neither read nor named with the reason it is not. `tools/sources_test.py` is its test
  (`ctest -R sycl_sources_selftest`).
- `tools/dpct-prelude.h` - what the tool parses the CUDA sources with: the rounded intrinsics are already the helpers
  of `sycl_math.hpp`, so the tool cannot expand them into plain operators.
- `tools/fixups.py` - the port's edits on top of dpct's output, numbered, each with its reason. Idempotent.
- `tools/fixups.d/` - what one twin needs on its own: its path under `sycl/` with `.py` for the extension
  (`x.dp.cpp` is `x.dp.py`, a migrated `x.dp.hpp` header is `x.dp.hpp.py`), for example
  `fixups.d/src/kernels/cuda/glm_fast.dp.py`. It runs before the numbered passes, which cover the migrated headers
  too. A rule that finds neither its text nor what it turns it into stops the tool: it has gone stale.
- `tools/fixups_test.py` - the tool's own tests, on the host (`ctest -R sycl_fixups_selftest`).
- `tools/migrate_test.py` - the migration script's repair mode, on a throwaway tree: no dev image needed
  (`ctest -R sycl_migrate_selftest`).
- `tools/build.sh` - builds named objects or all of them (`all`), and prints a digest per object that failed.
- `tools/coverage.py` - which CUDA source of the kernel library has a twin, and whether the sycl build compiles it.
  It reads the build's `compile_commands.json`, so configure with `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`.
- `tools/get-cuda-headers.sh` - the CUDA 12 headers dpct needs to parse (NVIDIA's pip wheels; dpct stops at CUDA 12.9).
- `tools/Dockerfile` - the dev image with dpct (`docker build -t maya-sycl-dev:latest sycl/tools`).
- `probe/sycl_probe.cpp` - each GPU's name, memory and free memory, the PCIe copy rates, whether the RAM tier's memory
  can be held there and at what copy rates (`include/maya/sycl_held_memory.hpp`), the device read bandwidth, the
  card-to-card copy.
- `native/` - what is written for this backend by hand: what a CUDA or HIP build takes from a library this port does
  not have. `mmq.cpp` is the twin of the MMQ interface (`include/maya/prefill/moe_mmq.hpp`, `moe_mmq_strata.hpp`) that
  a CUDA or HIP build compiles into `maya_mmq` from a patched copy of ggml's sources: for the packs' seven weight types
  (IQ1_S, IQ2_XXS, IQ3_XXS, IQ2_S, IQ3_S, IQ4_XS, Q5_K) the activations quantized to q8_1 as ggml-cuda's MMQ does, the expert products on the
  card's matrix units (a SIMD product beside them gives the same bits), and the helpers the prompt path calls: the gate
  and up products gathered, SwiGLU, the gather of the rows, an index vector. `tests/mmq_parity.dp.cpp` (`mmq_parity`,
  the label `sycl_glm`) holds all of it against the host and the two products against each other; `--bench` times them.

## Build and test

```
source /opt/intel/oneapi/setvars.sh
cmake -S sycl -B build-sycl -G Ninja -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
      -DMAYA_GGML_DIR=/path/to/llama.cpp
bash sycl/tools/build.sh -j 12 all
ctest --test-dir build-sycl -R 'sycl_(fixups|migrate|sources)_selftest' --output-on-failure
ONEAPI_DEVICE_SELECTOR=level_zero:0 SYCL_CACHE_PERSISTENT=0 ctest --test-dir build-sycl -L sycl_parity --output-on-failure
cmake --build build-sycl --target maya                  # the engine, and its program
cmake --build build-sycl --target glm_layer_graph_test glm_model_test glmd_ref_parity glmd_width_gpu_test held_memory_test \\
    stream_wait_event_test
ONEAPI_DEVICE_SELECTOR=level_zero:0 SYCL_CACHE_PERSISTENT=0 ctest --test-dir build-sycl -L sycl_glm --output-on-failure
ctest --test-dir build-sycl -R stream_wait_event_test --output-on-failure    # with both cards visible to the runtime
```

- `MAYA_SYCL_ENGINE` (ON) builds the engine besides the parity programs: `maya_sycl_engine` (the CUDA build's
  `maya_engine`), `maya_sycl_prefill`, `maya_sycl_spec` and the `maya` program. `MAYA_SYCL_PARITY` (ON) builds those.
- `sycl_glm` is the GLM engine's label: its three parity programs of the kernel library (`glm_layer_parity`,
  `glm_kv_stream_parity`, `glm_dsa_parity`) and four of maya's own tests on twins of their sources, registered as maya
  registers them: `glm_layer_graph_test` (a layer's graph captured and replayed), `glm_model_test --selftest` (the whole
  synthetic model of `data/glm5-synth.gguf` against its oracle dumps, run from maya's root), `glmd_ref_parity` and
  `glmd_width_gpu_test`. Each ends with 77, a skip to ctest, when no GPU is visible to it. The port's own
  `held_memory_test` has the label too: the RAM tier's held host memory on the card (odd sizes, the card's read of a
  pattern against the processor's sum, freed and taken again; and a shared block of the expert helper link: the card's
  read of it, a second program's read through the descriptor it inherits, the export's descriptor not inherited, more
  than one import refused), which ends with 77 where that memory cannot be held.
  So does the port's own `stream_wait_event_test`: a stream's wait on another card's event (`stream_wait_event`,
  what a layer split's hop between two parts stands on), four hand-overs of 64 MiB - one card's second stream, two
  cards from the recording thread, two cards from another thread, and the other way round - whose rows must be the
  first card's; it ends with 77 where the runtime sees one card, so run it without the selector's one card.
- The reference agreement on the real pack is `tests/glm_agreement.py`: four requests of 512+ tokens and four short
  ones, rendered through the pack's chat template with maya's tokenizer, run through this port's `maya` and through
  maya's HIP build with the arguments maya.py hands them, one engine at a time (a run pins 47.4 GB). Each long prompt
  goes twice through the decode path teacher-forced, with maya's own `MAYA_GLM_KL_DUMP`: from its start
  (`--whole-positions 600`: the 599 positions whose next token is in the file, the same path on both builds) and as
  its tail (`--decode-positions 128`: the prompt path reads the rest first, then 127 positions). The short ones run
  greedily for 64 tokens (`--stream-token`). It measures, over the whole run's rows, whether the argmax is the same
  token, the mean difference of the log-probabilities, KL(reference || port), each build's loss and the difference of
  the two with its paired standard error, and which continuations are the same tokens. Those measures are reported,
  not demanded: the engine requantises activations to 8-bit blocks between its matmuls and routes the top 10 of each
  layer's experts, so two builds that are not bit for bit the same part from the first rounding step (measured
  2026-11-27, the port against maya's HIP build: the same argmax at 80 to 90 % of the positions, 0.5 to 0.7 nats,
  and each build as far from itself with the processor lane on against off as from the other). `--floor` is the test
  for two builds, and the exit code follows it: each build reads every long prompt once more with the processor
  lane at maya's default and `MAYA_GLM_CPU_LANE_CHECK=1` (maya's check of one real expert through the device's
  kernels, its processor lane and a double-precision reference); the two builds' distance in KL, in the mean
  difference and in the share of positions with another argmax must stay within each build's distance from itself
  plus two paired standard errors; the port's mean loss must be within two paired standard errors of the
  reference's; its device within one part in ten of the reference build's against the double reference; and the
  seams of layers 0 and 1 (`GLM_CB_DIR`, both builds on the first two tokens: the one measure that sees rounding)
  within 1e-6 of each other. Without `--floor` the verdict is the argmax the same at 99.5 % of the positions, the
  mean difference at most 0.01 nats and three of the four continuations the same tokens: it says whether the port
  repeats itself, and no other build can pass it on this model. The tail's rows are reported and do not decide:
  the reference reads a prompt with its chunked prefill kernels and the port token by token, so a difference there
  is expected. 24 runs of the engine, 36 with `--floor`, 3 to 9 minutes each; a run whose output is in the output
  directory is not made again. Both engines run with the processor lane off (`MAYA_GLM_CPU_LANE=0`; `--cpu-lane N`
  or `auto` for maya's own): with maya's calibration the lane's share of the experts depends on timing, and the
  same card does not repeat its tokens from one run to the next. With `--reference` naming the port's own `maya` the
  second run is the port again, on the
  port's card, and the verdict says whether the port repeats itself. An engine that prints its stall line
  (`token N waiting > 10 s`) is ended at once. `--restarts N` with `--probe <build>/sycl_probe` makes the run again
  then, at most N times and only once the card has its memory back (within 128 MiB of its free memory at the first
  start, read with the probe's `--free`); each stalled run's log is kept as `<log>.stalled-<n>` and `compare.json`
  counts the restarts. Without them the run counts as failed. maya's HIP build runs with `tests/hip_heap_align.c`
  loaded before it, built into the output directory (`--no-heap-align` for without): ROCm 10.1's runtime stores
  into a stream's structure with 32-byte aligned instructions although it holds the structure in a block that the C
  library's allocator may place on a 16-byte boundary, and the engine then dies at its first call into the runtime
  (`SIGSEGV`, `si_code` `SI_KERNEL`), depending on the sizes of everything allocated before. The library hands
  every block out on a 32-byte boundary; `tests/hip_heap_align_test.c` and `tests/hip_heap_align_cpp_test.cpp` are
  its tests, run by the unit test. `--prefill` is the engines' own prompt setting for both builds and
  `--decode-positions 0` makes no tail run: on a machine whose ROCm ships no rocBLAS kernel for its HIP card (ROCm
  10.1 for gfx906; maya's HIP prompt path then stops at its router), `--prefill 0 --decode-positions 0
  --whole-positions <at least the longest prompt>` reads every token of every prompt one at a time on both builds,
  and the verdict is over all of those positions.

  python3 sycl/tests/glm_agreement.py --pack ~/models/glm-maya-xs/pack --port build-sycl-aot/maya \
      --reference build-hip/maya --out /tmp/glm-agree --device 0 --floor --restarts 3 --probe build-sycl-aot/sycl_probe
  python3 -m unittest sycl.tests.glm_agreement_test

- `MAYA_GGML_DIR` is a llama.cpp checkout: the parity programs compare through ggml's own dequantizers and its CPU
  kernels. Empty fetches the commit `third_party/ggml/VERSION.txt` pins.
- `MAYA_SYCL_AOT=bmg-g21` compiles the device code ahead of time for the Arc Pro B60; empty means SPIR-V, JIT at the
  first start of every program.
- `SYCL_CACHE_PERSISTENT=0` is required on Xe2: the persistent JIT cache segfaults there.
- `ONEAPI_DEVICE_SELECTOR` picks the GPU (`level_zero:0`, `level_zero:1`, `level_zero:*`); a bare `level_zero` is
  rejected by the runtime. The number is the runtime's order of enumeration, and neither the order nor the cards' bus
  numbers last from boot to boot: on 2026-11-25 `level_zero:0` was the card at PCI `03:00.0` and `level_zero:1` the one
  at `13:00.0`, which also drove the desktop; on 2026-11-29 the second card came up at `12:00.0`. A number alone does
  not say which card it is: read the address the probe prints beside it.
- How much memory a card has free is read from the device, `sycl::ext::intel::info::device::free_memory`;
  `build-sycl/sycl_probe --free` prints it (`free=`, and the card's PCI address): the cards' figures alone, nothing
  allocated, so it can be asked while an engine runs. The `xe` driver keeps no counter for these cards in sysfs. Leave at
  least 1 GiB free on every card: an allocation past VRAM does not fail there, the driver evicts, and the card can
  wedge. The setup of the port writes the engine's reserve for this into its config, `MAYA_GLM_RESERVE_MB` 2048
  (with the 1536 it wrote before 2026-11-29 a reader saw 0.94 GiB free on an Arc Pro B60 once loaded and used: the first
  request takes about 330 MiB past the memory plan, and a program coming to the card costs 150 to 300 MiB before it has
  anything of its own; maya's default is 700, with which the engine left 0.72 GiB free on 2026-11-26), unless `--env`
  or `--vram-reserve-mib` says otherwise.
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
bash sycl/tools/migrate.sh src/kernels/cuda/<name>.cu                 # one source, or several
MAYA_SYCL_KEEP_OUT=/tmp/maya-dpct bash sycl/tools/migrate.sh $(cat build-sycl/sycl-units.txt)   # every unit, in one run
MAYA_SYCL_OUT_DIR=/tmp/maya-dpct bash sycl/tools/migrate.sh $(cat build-sycl/sycl-units.txt)    # the rules alone, on that run's output
python3 sycl/tools/fixups.py                               # once more over everything: it must change nothing
python3 sycl/tools/coverage.py
```

- `build-sycl/sycl-units.txt` is the configure's: every source of the port's targets, by maya's name (166 on
  2026-11-26; 186 with `src/ds4` and its three GPU tests, 2026-11-30), a host unit whether it has a twin or not. A host unit the tool changed has a twin (`X.cpp.dp.cpp`
  in its output, `sycl/src/X.cpp` in the tree); one it had nothing to change is compiled from maya's tree, and a twin
  an earlier run left of it is removed. The exceptions are a unit that reaches a migrated header lying under its
  own directory (`src/core/glm_req_knobs.cpp` includes `src/core/glm_layer_graphs.hpp`, CUDA runtime throughout):
  from maya's tree that quoted include finds the original, so maya's file is the unit's twin, beside the shadow; and
  a unit with a rule file of its own under `tools/fixups.d` (`src/core/glm_helper_link.cpp`): its twin is maya's
  file as it is, for the rules.
- **One run makes every twin, and a repair works on that run's output.** The tool's text for a header is not a
  function of the header: it depends on the units of the run. Over the 19 CUDA units of the glm-dsa family, and
  again over those and their 27 host units, `glmd_rope.cuh` came out with the names of its two host copies swapped
  (`rope_cs_host_ct0` and `rope_pair_host_ct1` became `rope_cs_host_ct1` and `rope_pair_host_ct0`) and with a
  different remnant of a guard, and the units call those names. So twins are never mixed from two runs, and a kept
  output is not reused for a unit it did not cover: the script records a run's units in the kept output (`.units`)
  and stops on one that is not in them.
- **A rule changed after a stopped run is read on the tree of a new complete run.** Pass 21 recognises the access it
  wrote (`dev_load`, `sys_load`) and leaves it as it is, so on a tree that a stopped run left half fixed a new table
  entry never reaches its site: `mx_wait_kernel` kept a device read for one such round on 2026-11-30. Take the kept
  output over again (`MAYA_SYCL_OUT_DIR`) and read the sites in what that leaves.
- `MAYA_SYCL_KEEP_OUT=<dir>` keeps the tool's raw output tree, as it was before `fixups.py` touched it.
- `MAYA_SYCL_OUT_DIR=<a tree MAYA_SYCL_KEEP_OUT saved>` takes that tree over instead of running the tool: for a
  repair of `tools/fixups.py` or of its fragments, where the tool's output is the same again for the same sources and
  the same units. The tool's output of an earlier run is no proof for sources changed since. The takeover writes a
  twin or a shadow only where its text differs from what is there, so a build after a repair compiles only what a
  rule changed; and a link in its way is replaced, never written through: through a link to maya's header the tool's
  text would have landed in maya's own tree (found by a test on 2026-11-30, before it ever fired).
- `MAYA_SYCL_GGML_INC=<dir>` names the directory holding `ggml.h`, for a file that includes it; by default the
  checkout a root build fetched is used, and without any the script stops.
- `fixups.py <twin path under sycl/>...` works on those twins only. A path it does not know is an error, not a skip.
- What the script prints about what it took over, one line per kind, each naming its files:
  - `sycl/src/...` - a twin written, from the tool's text.
  - `unchanged, compiled as it is: <unit>` - a host unit the tool had nothing to change. `no longer changed, twin
    removed:` is the same for a unit an earlier run had left a twin of; `unchanged, beside its migrated header: <unit>
    (<header>)` for one that has a twin for the sake of a header next to it; `unchanged, twinned for its rules:
    <unit>` for one with a rule file of its own under `tools/fixups.d`.
  - `migrated headers: ...` - the headers whose text differs from maya's: written under `sycl/` as shadows, in the
    tool's text (a kernel-local `X.cuh` as `sycl/src/kernels/cuda/X.dp.hpp`).
  - `unchanged, a link to maya's file: ...` - the headers the tool did not change: a symlink to maya's file, so a
    change there is the port's too. A same-directory include is looked up in the including file's directory first,
    so from the port's tree it always lands in the port's tree: a header the tool changed is never also read as
    the original beside its shadow (`glm_tier_plan.hpp`, included both ways: 14 redefinitions). A link whose entry
    is a migrated name (`X.dp.hpp`) is on the rules' list with the shadows': a rule that changes it replaces the link
    with the port's copy, and maya's file stays as it is. ds4's `ds4_peer_cuda_compat.cuh` is the first that needs
    one (`cudaEventDisableTiming`, a name the tool's event API has no longer). A header the tool migrated under its
    own name beside the twins (`ds4_par_exp.h`) is on that list too: it is the tool's text as much as a twin is.
  - `no longer differing from the original, now a link: ...`, `never shadowed, removed: ...` (`ggml-common.h`),
    `seen from no CUDA unit this run, shadow kept as it is: ...`, `link removed, maya's file is gone: ...`.
- `sycl/src` is nothing but what these two make of the CUDA sources. When the tool or a rule changes, delete it and
  make it again with the second command: a twin kept from an older run is how a half-migrated header and two stale
  rules survived in this tree until a clean regeneration on 2026-11-25, while every check on the tree as it stood
  passed. The tool's raw output is the same from run to run for the same sources and the same units, compared for
  the whole tree. A second `fixups.py` run over the twins as they stand, changing nothing, proves that the rules
  repeat themselves and no more: it passed on 2026-12-04 over a twin with an edit of the port's own in it (the copy
  lane's members, `glm_fast_state.hpp`, rule 2) and over a rule whose anchor was not the tool's text (rule 7), and
  the clean regeneration of 2026-12-05 found both. That is the whole check: `tools/migrate.sh` over every unit, or
  over a kept output of the same sources (`MAYA_SYCL_OUT_DIR`), ending in the committed twins.

## What the port assumes about the device

`tools/fixups.py` sets the capability dpct's helpers see to 610, a Pascal: every branch the CUDA sources guard with
compute capability 700 or 800 is compiled out, and the plain alternative each of them ships is what remains. That is
the tensor-core code written in inline PTX (`mma.sync`, `ldmatrix`), the `cp.async` pipelines and the `wmma` variants.
Their port to Intel's matrix units is work still to do.

A kernel's arguments may take 2048 bytes on an Intel GPU; CUDA allows 4 KB, and maya passes structs of that size by
value. The offline compiler refuses such a kernel (`Total size of kernel arguments exceeds limit`), and a JIT build
is no way around it: the runtime's compiler refuses the kernel again at its first launch, as a 2304-byte struct handed
to both compilers showed (2026-11-26), so in a JIT build such a kernel is a failure waiting on the path that
launches it. Three places in the engine's units had one. exl3's multi-token expert kernels take `SetArgs` by value:
the two families written for tensor cores (`RunWmmaGateUp`, `RunWmmaDown`: inline PTX that the capability never
selects as it is) and the two portable families the source falls to without them (`RunHipGateUp`, `RunHipDown`:
4040 and 4048 bytes). Their fragment (`tools/fixups.d/src/kernels/cuda/exl3.dp.py`) turns all eight dispatches into
`maya::gpuport::compiled_out<...>()` (`include/maya/sycl_compiled_out.hpp`), which answers false and instantiates
nothing, and maya's own alternative takes the work; their port, with the argument block passed through memory, is
work still to do. The window path's wait kernel captured a 4144-byte block to read two members of it: the fragment
names the two beside the launch, so that is all the kernel takes. And `glmf::hc_rows`' batched launch captured
sixteen `HcArgs` by value (2304 bytes; `glm_fast.dp.py`): the rows go one launch a row, maya's own other way, which
every width but 4096 takes already, so GLM-5.3-Flash (6144 wide) loses nothing. Since maya launches that batch by
the kernel's pointer, through `cudaLaunchCooperativeKernel` (`main`, 2026-12-11), the tool gives the kernel a
wrapper of its own that launches it with the same 2304 bytes: the wrapper leaves with the launch, and the kernel is
inline again. DeepSeek's
`comp_restore_batch_kernel` takes a batch of 64 elements by value (2840 bytes) where a block reads only its own
element: the kernel takes an element's five pointers and its ratio, and the wrapper launches it once an element
(`ds4_kernels.dp.py`), on the compressor's restore path, which runs per context restore and not per token.

Two more things the tool's replacements hide or undo. It wrote 0 for four `cudaPeekAtLastError()` checks of a launch
(`src/core/layer.cpp`, `glm_prefill_dsa.dp.cpp`, `native_head.cpp`, `kernels/cuda/cvec.dp.cpp`) and left one in a host
header as text: a failed launch throws from the launch in SYCL, so the failure ends the call with the runtime's message
instead of maya's own, and nothing passes silently. And SYCL has no call to register existing host memory for the
device: the tool wrote 0 for the two `cudaHostRegister` calls of the GLM fast path's NUMA-placed RAM tier, where pass
4l puts a failure, so maya's own fallback takes the tier: the runtime's pinned host memory (`sycl::malloc_host`, which
every `cudaHostAlloc` of the twins became) - and, since 2026-12-01, the tier's own pinning allocations are held memory
where the system can hold it ("What the tool gets wrong": the RAM tier's host memory).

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
pass 9, and the two do not swap: a device poll on the hint hung on both cards, 9 of 9. Nothing in the GLM engine polls
through a `volatile` now, and the tool stops on one it cannot place. The tables are per kernel, by name:
`MAPPED_POINTERS` for a pointer the source declares `volatile`, `MAPPED_CASTS` for a cast by the name it is applied
to, `MAPPED_TYPES` for a struct type that is host-mapped memory, and `DEVICE_POINTERS` for a `volatile` pointer into
device memory (ds4's `stream_fetch_kernel` alone polls the host and copies what it saw into a device flag for the
other blocks; its `Pull` is a request of the host's, in host-mapped memory). Where an entry's memory is, the host code
that allocates it says. ds4 keeps `volatile` reads the pass cannot place: its `ld_fresh` family, which is neither
device code nor host code by the pass's test, and the peer kernels' flags through `reinterpret_cast`, which it does
not read. Those stay as they are: ds4's three test programs pass with them (2026-11-30, an Arc Pro B60), and so
does its first prompt in chunks since pass 2e.

A read of host-mapped memory that a loop polls goes through `sys_load`, with its acquire fence. Through
`sys_load_mapped`, which has none, the compiler hoists the load out of the loop and the poll never sees a store the
host makes after the kernel started: on an Arc Pro B60 (2026-11-26, oneAPI 2026.2, the same ahead of time and just
in time) such a spin read its register 2 M times in 44 ms and saw nothing, 8 of 8 trials, on `sycl::malloc_host` and on
uncached host memory alike, while the same spin on `sys_load` saw the store as soon as it was written (about 0.9 us a
read). GLM-5.3-Flash's first real run stood on one for 25 minutes: the service thread had answered the first route,
and the card's wait for that answer never saw it. And maya bounds these waits on `clock64()`, which reads zero here,
so nothing ended them.

The fourth assumption is that an event can be recorded again on its stream at once. In CUDA it can: a stream's wait
on the event takes its state at the call. Here the event is a counter the runtime's Level Zero adapter gives back
to the next command the moment its last reference is dropped, and a wait still queued on the device for the old
record then waits for that command's signal as well. maya-ds4's prompt in chunks stopped for good on it
(2026-11-30, oneAPI 2026.2, an Arc Pro B60): the first bounds copy of a streamed batch after the first layers with
many rows, with the kernel before it finished, the copy queue's next copy waiting for a ring slot that only the
batches behind that copy free, and the worker waiting for that copy. Not the copy's doing: the same command
stopped when it was padded to 64 bytes and when its bytes were taken through a page-aligned buffer first. Every
start of the day that let the adapter have those events back stopped, and every start that kept the events
`sync_barrier` records out of its pool ran the prompt through (seven of seven: no event released, twice; the last
256 released events held, twice; the last 16, once; the barrier events alone kept, twice). So pass 2e keeps the
event recorded before by the thread that recorded it, the newest 512. In the stalled state a question for an
event's status does not return either, and a start with one inside every release stopped in its start-up instead.

The fifth assumption is that an event belongs to the process. In CUDA it does: maya's layer split over several cards
hands rows from one part to the next on the devices alone - the rows copied down on the first part's stream, an
event recorded, the next part's stream made to wait for it, the rows copied up (`glm_window.cu`, `glm_fast_path.cu`,
`glm_multi.cu`: "the host never waits between the parts"). A Level Zero event belongs to the context that recorded
it, and this port has a context per device (the tool library's device manager), so the tool's form of the wait - the
next part's queue waiting in its barrier for the first part's event - had the second card's engine poll a signal in
the first card's memory. On two Arc Pro B60s (2026-11-30, oneAPI 2026.2) that was a read fault at an address no
allocation owns, an engine memory CAT error and the engine reset, at the first crossing of every two-card prompt; the
runtime's call trace shows the second queue waiting for the first queue's event four lines after the copy down. The
runtime does not say which device an event was recorded on, so the record remembers it (pass 28: the tool's
`sync_barrier`, which is what `cudaEventRecord` came out as, notes the stream's device in
`include/maya/sycl_event_record.hpp`), and every stream's wait on an event goes through
`maya::gpuport::stream_wait_event()` (`include/maya/sycl_queue.hpp`): on the event's own device the queue waits
there, as the tool wrote it; across devices the calling thread waits for the event, and what it enqueues afterwards
is behind it.

Measured with the fix on two Arc Pro B60s (2026-12-01 and 12-02, GLM-5.3-Flash, the engine built 2026-12-01 23:07:20
UTC): the engine starts with layers [0, 24) on the first card and [24, 45) on the second, 89% of the routed experts
in VRAM. A 256-token prompt and 8 greedy tokens: 8.05 tok/s with the drafter on, token by token 12.62 tok/s (one
card, the drafter off and the experts fetched from the disk: 5.51 and 7.49 tok/s). The server answers the needle of a
525-token prompt on both paths: 54.9 tok/s read and 12.0 tok/s decoded with the batched path, 6 of 6 drafts
accepted; token by token 15.4 tok/s decoded. The known patterns keep what the one-card run passes (13 of 15, the same
two lost). Teacher-forced, two cards against one: the argmax is the same at 100.00 % of the 599 positions read one at a
time on each of the four long passages (loss 3.4195 / 2.6663 / 1.2457 / 2.6566 on both, mean |dlogprob| 0.00000) and
of the 127 after the prompt path, and the four short passages are the same token for token (G006's `compare-dual.json`).
`tests/stream_wait_event.cpp` is the test of the wait itself: four hand-overs of 64 MiB between the cards, whose rows
must be the first card's. It passed 18 of 19 runs (2026-12-01 and 12-02); the one refusal - its first kernel on the
second card, "no image for the selected device" - came 7 s after a two-card server had stopped, and did not come
again: not in 15 runs on a quiet machine, nor in three started 0, 7 and 3 s after a two-card server stopped. Its cause
is not known.

## A card that does not come back from sleep

The kernel puts an Intel card to sleep when nothing holds it open, and wakes it at the next open. On 2026-11-29, on
the machine this port was built on, a B60 whose path runs through a PLX switch (PCI 12:00.0 in that boot) went to sleep
seventeen seconds after maya's engine on it had stopped and did not wake: the driver logged `Unable to change power
state from D3hot to D0, device inaccessible`, then `from D3cold to D0` again and again, and `not ready 1023ms after
resume; giving up`, with a warning in xe's display code (`bxt_get_cdclk`) from the error-recovery thread. From then on
the kernel reported the card about ten lines a second (`Runtime PM usage count underflow!`, `PCI error: detected
state = 3`), and the ports above it `Unable to change power state from D3cold to D0` and `AER: device recovery
failed` every few seconds, whether or not anything ran. The runtime has not listed the card since: `sycl_probe --free`
shows the other one alone. Nothing without root brings such a card back: a PCI remove and rescan of its bus, or a
reboot.

What it costs the port: nothing while an engine runs, since the engine holds its card open. Afterwards any card that
nothing else holds is at that risk, and the next start finds one card fewer; maya.py's setup takes the cards the
runtime lists, so the dead one is passed over, not chosen. `sycl/tests/cold_starts.py` reads each card again after
its last stop and fails on a card that fell asleep and did not come back, and on a start whose engine loaded an
expert profile and did not fill its tiers in its order - the engine says which order it filled them in, in a line at
its warm-up. What the kernel keeps saying about a card
that was gone before a run began it reports with its count and does not count, since nothing of the run can reach
that card. Not determined: whether the failed wake lies in the switch's path, in the card or in the driver, and
whether an engine's having run on the card matters (it failed in the one sleep of that card this day's runs saw).
A card kept from sleeping (`power/control` `on` in sysfs) is not at that risk; that is the machine's to set, not the
port's.

## What the tool gets wrong, and where it is put right

Each pass in `tools/fixups.py` says what it met and why its fix is right; this is the index.

- Streams: a null `cudaStream_t` is the default stream, not a null queue (pass 4); `cudaMemcpy` and `cudaMemset`
  are synchronous (5, 5b); a queue query keeps its answer, in `cudaStreamQuery`'s own codes, wherever the answer is
  used - assigned, compared, or the value of a conditional - and a queue reached through one of its members is a
  queue too (23; the last two shapes and the member since 2026-11-30, from ds4's health probe, its flow pump and
  its waits that fall back to the stream). The device's own two queues are nobody's to destroy (2f, since 2026-12-01):
  a null stream is the in-order queue, and a teardown's `if (s) destroy_queue(s)` met it in every stream no prompt
  had made - the engine ended with 139 on QUIT after a start that served nothing. A stream's wait on an event goes
  through `maya::gpuport::stream_wait_event()` (28, since 2026-12-01): CUDA's events belong to the process, and the
  hop between the parts of a layer split has the second part's stream wait for the first part's event; a Level Zero
  event belongs to the context that recorded it, and the port has a context per device, so the tool's wait - the
  second queue's barrier over the first queue's event - reset the second card's engine at the first hop of every
  two-card prompt (a read fault at an address no allocation owns). The runtime does not say which device an event
  is, so the record notes it (in the tool's `sync_barrier`): one device, the queue waits there as the tool wrote it;
  two, the calling thread waits for the event and what it enqueues afterwards is behind it. A wait of a shape the
  pass does not know - several events, or one no pointer points to - stops the tool.
- The capability, at compile time (2) and at run time (2c).
- Arithmetic the tool spells the CUDA way or rewrites loosely: the rounded intrinsics (3, 15), `__ldg` through a
  cast, where it drops a cast to float and reads one byte (20: the CUDA source decides, and a shape the pass does not
  read stops the tool). A cast with an offset after the name, `__ldg((const float4 *) x + q)`, it reads since
  2026-11-30: the tool keeps that cast, and the twin must have it at as many sites as the source has. Its scalar
  conversion is `sycl::vec<double, 1>{x}.convert<...>()[0]`: a comma inside a template's list is not the next
  argument's. The call rules' splitting of arguments learned that on 2026-11-30, after one of `__fadd_rn`'s
  arguments came out as `sycl::vec<double`.
- An intrinsic inside another, where the tool's operators bind as they will (`glm_lat8.dp.hpp.py` and
  `glmd_dec.dp.py`, since 2026-12-01): `__hmul2(__hsub2(lo, bias), d)` came out as `lo - bias * d`, the product
  first where the intrinsic subtracts first. It is how the INT8 latent records' four codes take their scale (`lo` is
  a code's half, 1152 + q), so every latent the batched prompt kernels read came out near 1151, and the first
  prompt through the batched path on this port attended to those. maya's own test of the reader,
  `tests/glm_lat8_test.cu`, is `sycl/tests/glm_lat8_test.dp.cpp` (`glm_lat8_test`, the label `sycl_glm`): every code
  with every finite FP16 scale, bit for bit; on the twin as the tool wrote it 14,779,052 words differ.
- The card's compiler on a lane sum, where the tool's text is faithful (26): a floating-point sum over an
  exclusive-or tree of lane exchanges that lies inside one 16-lane half of the sub-group is compiled as a tree of
  neighbours - another association, so other last bits - where maya's CPU lane reproduces the written order (ds4's
  `lanes_sum<2>`, a down row of the IQ experts: 12 of `ds4_gguf_test`'s lane-parity checks differed, by 1e-6 to
  6e-5). A tree that starts across the two halves (`lane ^ 16` first) keeps the written order, and no build option
  of the compiler changes the other (eight tried: the kernel comes out byte for byte the same). After every
  addition of the two sums but the last, the value passes
  through `maya::gpuport::opaque()` in `include/maya/sycl_math.hpp`, an empty inline assembly on an integer copy of
  the value: each exchange is then lowered on its own, in registers and in the written order. The 32-lane sum is
  pinned too: its written order is as much a part of what the CPU lane checks, and this compiler's keeping it is no
  promise for the next one (alone on the card the barrier adds 0.2 ns to a sum). It has to
  sit after
  the addition: on an exchange's operand the sum is no sum of the row (measured: neither tree's value in any of 1600
  groups).
- Memory freed by the other allocator (27): the tool frees the ds4 engine's host allocations (`host_allocs`) with
  the C library's `free` where maya says `cudaFreeHost`, and the port allocates every one of them with
  `sycl::malloc_host`. The runtime's allocator owns them: the C library's `free` on one ended every run of the engine
  with `free(): invalid size` on its way out (its first start on the real pack, 2026-11-30; maya's own HIP build
  leaves the same early exit with code 1). The pass writes `sycl::free(p, dpct::get_in_order_queue())`, and sits
  before 14 so that the cast 14 gives `sycl::free` lands in the same run.
- ggml's IQ tables (11, 17), see below.
- Kernel names and launches (16, 18, 19); the fetch kernel's launch, plain again as the source's (22); a kernel the
  tool gave one wrapper template for all its template arguments, named with those arguments as the tool names a
  launch written in maya's own code, so that no two instantiations answer to one name (24). A kernel whose live
  code loads a joint matrix A operand is launched with a 16-thread sub-group (25): the card's backend compiler
  lowers that load in no kernel built for the port's 32 - the device compile ends in an undefined reference to
  `__builtin_spriv_OpJointMatrixLoadINTEL_PackedA_...`, with a row-major and a column-major operand and a generic and
  a local address alike (measured 2026-11-30) - while the B loads, the multiply-add, the stores and the accumulator
  loads go through at either size. The port's other kernels are written for 32-lane warps: a kernel that loads an A
  operand and also uses a sub-group collective, or whose launch names another size, stops the tool and is named.
  The tool's own tensor-core branches sit behind compute capability 7.0, which the port sets to 6.1 (pass 2), so
  they are built with empty bodies: ds4's two expert kernels are the port's first matrix kernels, and the two halves
  of each of their 32-lane warps compute the same fragments (a tuning item). The tool
  gives every launch whose kernel has a work-group barrier `use_root_sync`, which the Level Zero adapter passes on as
  a cooperative launch, one the card may start only with the whole grid resident (160 work-groups on an Arc Pro B60).
  That kernel has no grid-wide barrier. Its launch's form is not what stops the engine: with the plain launch it
  stopped in the same kernel too (2 of 2 runs of the shipped build), as it had with the property (9 of 27 runs
  before); the stall is open.
  A cooperative launch of more groups than the card holds is not refused here, though (2026-12-12: 4096 groups of
  512 work-items, accepted at the submit and run to its end), so maya's fallback on a refused one
  (`coop_barrier_launch`, its fix of the freeze 1447, to which `glm_fast.dp.py` answers `coop = 1` as the twin chose
  hc's modes before) never opens on the port: what keeps `hc2` and `hc3` off a grid that is not resident is the
  count `hc_mode` makes before the launch, as it was.
- On the device: the doorbell loads and stores that reach host-mapped memory (9), every other `volatile` access
  and every device read of the host-written response structs (21), a read of host-mapped memory that a loop polls,
  which takes the fenced reader (21b), the native router's synchronization rows (12), `%globaltimer`, which reads zero
  here, in every twin that reads it (13). A loop that walks with its counter and indexes through names it sets from
  that counter (`const int t = j / kPicks, i = j % kPicks;`) is no poll: its reads stay payload reads (21b,
  2026-11-30, after ds4's router had a float read handed to a reader that takes 32-bit integers only).
- At exit: the device manager (2d) and the tool's static memory objects (10) outlive what frees through them.
- Errors and exits: `cudaGetErrorString` (6), a `check()` left empty (7), a program without a GPU (8),
  `sycl::free` takes `void*` (14).
- The engine's units, taken in after the kernel library:
  - Streams and device calls: `cudaStreamSynchronize((cudaStream_t) s)` (4a), a call whose stream was a choice (4b),
    `cudaDeviceSynchronize()` as `nullptr->wait()` (4c), a device attribute with no SYCL counterpart (4d), an
    instantiated graph's upload (4e), `cudaLaunchHostFunc`'s callback (4g), a stream maya holds as `void*` (4h), the
    flag of `cudaEventCreateWithFlags` (4j), `cudaDeviceGetPCIBusId` (4k), `cudaHostRegister` (4l), `cudaHostAlloc`
    of the cast form (4m), a `cudaGetLastError()` left as a statement (4n), a two-line `cudaDeviceGetAttribute` (4o),
    ds4's shapes of the two questions on registered memory and the registration flags it names (4p), a kernel's
    specialization that the tool passes to ds4's `pdl_launch` by the type of one of its arguments, which `decltype`
    cannot take of a function template (4q; `main` of 2026-12-11 began to pass 36 so).
  - cuBLAS calls left under their CUDA name (4i): through the tool's BLAS wrappers and oneMKL; maya's Volta path's
    two (`glm_prefill.dp.py`), which no card here takes, are BLAS's not-supported status.
  - A `cublasSgemmStridedBatched` over heads whose matrices interleave, the GLM prompt attention's `q_abs` and
    `mla out` (`glm_prefill.dp.py`, since 2026-12-01): oneMKL's strided batch refuses a stride shorter than a
    matrix's span ("Illegal value supplied for parameter stride_c") and computes nothing (a batch of one column is
    legal, so a one-token test would not see it; no prompt had run this path on the port before that one).
    The batch is one GEMM a head, `maya::gpuport::gemm_batch_interleaved()` (`include/maya/sycl_blas.hpp`).
  - A kernel body that calls a host lambda of its function (4f), and every spin maya bounds on `clock64()`, eight,
    bounded by reads instead (9c).
  - DeepSeek's engine (`src/ds4`), taken in after the GLM engine: its programmatic dependent launch is a plain
    launch, as maya's own rule for a card without it says (`ds4_pdl.dp.hpp.py`: the two calls left empty, and the
    tool's line for the launch, which holds the argument pack unexpanded - eighteen times over the units of
    2026-12-11, twenty over them with `main` at v1.2.13 merged in, a count of the tool's and not of the header -
    written to the launcher's contract in dpct/kernel.hpp); `pdl_on()` answers no, and the driver's stream wait on a
    memory flag is `nullptr`,
    maya's answer where a driver has none (`ds4_kernels.dp.py`); a `#pragma unroll` the tool set inside a struct and
    an event status it compared with a number (`ds4_model.dp.py`); arithmetic on a `void *` (`ds4_rhelper.inc.py`);
    the hand-off it reads from host-mapped memory, through the uncached read (`ds4_kernels.dp.py`: the tool made
    maya's uncached load a plain one); its fp8 conversions by maya's arithmetic for HIP, which is what the HIP build
    computes (`ds4_numerics.dp.hpp.py`: the tool cannot migrate CUDA's); a matrix load whose cast names its type
    without the `const` of the pointer it is given (`ds4_iq.dp.py`).
  - Text the tool left out of place: a block maya writes for CUDA and for HIP apart, where HIP's branch is the
    port's too (1c); the profiling define it opens a migrated file with (2b); a definition left with its CUDA
    specifiers (3b); a `SYCL_EXTERNAL` the compiler refuses (3c).
- Defaults that are CUDA's, in a build that is not HIP (`glm_fast_path.dp.py`): the decode layers replay as captured
  graphs unless `MAYA_GLM_KDA_GRAPH` says otherwise. The port keeps direct launches, as maya's HIP build does, and says
  once which it does. With the graphs on, the decode after a prompt read in batches stood for 45 to 130 s a token:
  a layer's wait kernel spins on the card for the processor lane's answer, the lane's threads take page faults into
  the driver's execution lock (the host expert tier is mapped from `/dev/dri/renderD128`), and a replayed layer is one
  execution that holds the lock - each layer to the spin's bound. A direct launch is one short execution, and the
  faults pass between them (the same prompt: 7.9 tok/s; 2026-12-01).
- A prompt on a layer split (`glm_prefill.dp.py`, 2026-12-02): maya reads it in one chunk at a time and the parts of
  the split run one after the other, so each card is idle for half of its chunk; its own switch for that,
  `MAYA_GLM_PREFILL_MIN_CHUNKS`, cuts the read so the parts pipeline it. The port carried 4 chunks as its default for
  a day, kept for the prompt's experts on MMQ alone (two Arc Pro B60s with an MI50 beside each: 134 tokens/s against
  105 to 116 at 8K). With the FP16 path below the chunks cost more than the pipelining gives: a chunk of 2048 rows
  sends fewer experts over BLAS's threshold and more through MMQ, and two B60s read the prompt of 8K tokens at 119 to
  124 tokens/s in four chunks against 127 to 137 in one (six runs against five), two chunks giving nothing over one.
  The port keeps maya's default, one chunk; the setting is the user's.
- The FP16 expert path of a prompt (`glm_prefill.dp.py`, 2026-12-02): maya dequantizes to FP16 once an expert that
  `MAYA_GLM_PREFILL_BLAS` rows of a chunk route to, and multiplies it by BLAS; the rest stay on MMQ. Its default is 128
  rows on a device of compute capability 7.0 and MMQ only elsewhere, so the port never took the path. On the port the
  default is 128 rows when the setting is unset (the rule `BLAS_DEFAULT`) and the start's line says so; the
  environment's word is maya's. On the Arc Pro B60 it is the faster path wherever copies are not the limit: one B60
  on PCIe x8 reads the prompt of 8K tokens at 158 tokens/s against 120 (94 against 90 at 2K).
- The RAM tier's host memory (`glm_fast_path.dp.py`, 2026-12-01): maya pins it as page-locked memory, one address
  for the card and for the processor's lane, and the port took the runtime's host allocation for it. On an Intel card
  under the xe driver that is a buffer object of system memory, and every such object of a process is the driver's
  shrinker's to back up whenever the kernel reclaims for a large-page allocation - any program's - after which a
  fault on the tier waits for the card job holding the object. The lane must fault every page of every expert: with
  the graphs already off, two of nine starts stood at 3.7 to 8.5 s a token after a prompt read in batches. No process
  can ask the driver for an object it may not take, and plain memory is no answer on this card (its pages move toward
  the card once the card has read them, and the processor reading while the card first takes a page costs the card
  its job). So the tier comes from `maya::gpuport::held_malloc()` (`include/maya/sycl_held_memory.hpp`): the pages
  of a memory file, held by the kernel's exporter (`/dev/udmabuf`) and imported by the runtime as host memory, which
  binds it at the processor's address as it binds its own - one address still, so no kernel or table changes. An
  import may not be larger than the card's largest allocation, so a tier is pinned in pieces of
  `held_piece_mb()` (16 GiB at most). Each allocation asks the card to read back a page the processor wrote; where
  any of it is missing the tier is the runtime's memory as before, and the engine says so once (`MAYA_HOST_HELD=0`
  asks for that). In the engine the prompt takes 115 to 122 s and the decode 172 to 216 ms a token, as on the
  runtime's memory, and its driver objects are 1.2 to 1.6 GiB where they were 48.7 GB; under a provoker that presses
  until 1.5 GiB is left and stands there for 90 s, 800 tokens came in 95.7 s with the held files, the other objects
  and the shared memory unmoved by a sample (`tests/held_memory_test` is the test; 2026-12-01).
- The expert helper link's tier (`src/core/glm_helper_link.cpp`, `glm_helper_link.py`; `glm_fast_path.dp.py`,
  2026-12-02): maya gives the link's shared tier to its lead's card by registering the mapping and letting the card
  fault on the pages of a memory file. The tool wrote 0 for the registration, and on this driver a card cannot read a
  memory file's pages that way: the first expert the MI50 helper was to read in place took the lead's card its job
  (G006). So the link's block is the same held memory (`held_shared_malloc()`), of a file whose descriptor the
  helper program inherits at its start as before; and as one block is one import, the tier is taken in pieces through
  the engine's own piece mechanism (`shared_tier`), which is also what hands the helper its regions, one a piece. A
  block that cannot be held is refused with the reason, for the runtime's memory has no descriptor to inherit and the
  file without the import is the plain memory the entry above rules out. The control block and the prompt exchange
  stay maya's: only the processors touch them. The shared block's half of `tests/held_memory.cpp` is its test. What
  a start with the helper takes on a PC, and what it measured there, is in `../docs/INTEL_ARC.md`, "An AMD card as the
  expert helper".
- A header is not a function of its source either ("Regenerating a twin"): where the tool's text for one is broken,
  the twin's file under `tools/fixups.d/` puts it right (`glmd_rope.dp.hpp.py`: the `#elif` and `#else` the tool
  leaves dangling in a device copy, and CUDA's `sincosf`).

## ggml's tables

ggml's IQ tables are read the way the CUDA source read them, as constants by name. Parsed as CUDA the tool turned each
`__constant__` table into a kernel argument and a parameter of every function down the call chain, one table per call
site whatever quant type it needs; the twins undo that and name `ggml-common.h`'s SYCL declaration mode instead, where
the tables are plain `const` arrays that device code can index.

## Rules

1. A CUDA source is never edited for the port. The port is this directory and the tool that produced it.
2. A twin is overwritten by the next `tools/migrate.sh` of its source. An edit that is the port's and not the
   migration's lives in `tools/fixups.py` or in the twin's file under `tools/fixups.d/`, never only in the twin (the
   copy lane's members in `glm_fast_state.hpp` lived only there from 2026-12-04 until the regeneration of the next
   day took them out).
3. Every `fixups.py` pass says what dpct got wrong and why the fix is right; a rule that no longer matches anything is
   removed, not left to rot.
4. `fixups.py` is idempotent: run a second time, it changes nothing. A pass that would add half a file again, or 8 KB,
   stops the tool: a rewrite is repeating text. `fixups_test.py` holds both to it.
5. A kernel counts as ported when its parity program passes on the card against the CPU reference, and the parity
   program's own checks are not vacuous (a test that cannot fail proves nothing).
6. Device code follows the CUDA kernel's arithmetic; where the two must be bit-equal, the parity test says so.
7. A twin's file under `tools/fixups.d/` runs first, on the tool's raw output; the passes of `fixups.py` run after
   it. So an anchor quotes the tool's text, never a pass's: the copy lane's three in `glm_prefill` quoted the
   finished form of a stream wait, pass 28's, matched the committed twin they were written on, and stopped the clean
   regeneration of 2026-12-05. `fixups_test.py` reads every file under `tools/fixups.d/` for it.

## Ported so far

- The kernel library: all 57 sources of maya's `maya_kernels`, 54 CUDA units as twins and three plain C++ sources,
  compiled by `maya_sycl_kernels` (`tools/coverage.py`). The 28 parity programs of those kernels pass against their
  CPU references on both Arc Pro B60, three runs per card, 31 s a run (2026-11-26): `dequant_s2`, `s2_gemv`, `iq1_s`,
  `shared_expert`, `gr`, `glm_hc`, `router_sigmoid`, `glm_kda`, `glm_ffn`, `glm_dsa`, `glm_kv_stream`, `glm_layer`,
  `gdn`, `s2_gemv_q8`, `sampler`, `rope`, `quantize_act`, `router_top10`, `s_gemv`, `elementwise`, `bf16_gemv`,
  `s_gemv_q8k`, `qsa`, `kv_q8`, `kv_stream`, `kv_hybrid`, `kv_q4`, `cvec`. `ple_parity` builds and skips until its
  Qwen artifact is on the machine.
- The engine: the other 109 units of maya's build that the port's targets compile, in one run of the tool
  (2026-11-26; `build-sycl/sycl-units.txt` lists all 166): `maya_sycl_engine`, `maya_sycl_prefill`, `maya_sycl_spec` and
  the `maya` program build, as SPIR-V for JIT and compiled ahead of time for the Arc Pro B60 (`MAYA_SYCL_AOT=bmg-g21`).
  The `maya` target's link is the long step: 904 s with 14 jobs (2026-11-26), every kernel of the program, about 1900,
  handed to `ocloc` one after another; a unit's compile runs the same for its own kernels (46 s for exl3's) and the
  compiler cache keeps that object. The GLM engine's seven GPU tests (the label `sycl_glm`) pass on the second
  card, JIT and compiled ahead of time (2026-11-26): the kernel library's three parity programs (`glm_dsa_parity`,
  `glm_kv_stream_parity`, `glm_layer_parity`) and maya's own `glm_layer_graph_test`, `glm_model_test` (the whole
  synthetic model within 2.7e-06 of its oracle, streaming identical to batched), `glmd_ref_parity` and
  `glmd_width_gpu_test`. Ahead of time a test program's link runs the kernels it pulls through `ocloc` one at a time:
  19 s for `glmd_ref_parity`, 660 s for `glm_layer_graph_test`, 913 s for `glm_model_test`.
- The DeepSeek engine (2026-11-30): the 15 CUDA units of `src/ds4` as twins beside their own headers, and its three
  GPU test programs as twins, `maya-ds4`, compiled ahead of time for the Arc Pro B60 (4,772 kernels in the program
  and its three test programs; the program's device link is the long step, 24 to 28 minutes with 14 jobs). The three
  test programs are registered with the label `sycl_ds4` and pass on the working card: `ds4_gguf_test` (28.8 s),
  `ds4_route_count` and `ds4_multi_attn_test`; the gguf test's lanes by hand pass too (a plain run, `--parity`,
  `--mx-lane`, `--lane`, `--trims`, `--kv`, `--persist`, `--q8k`, `--rows`); `--ar` and `--devices` need the second
  card. Two rules of the tool exist for this engine, 25 and 26 under "What the tool gets wrong".
- The prompt's expert products (2026-12-01): `native/mmq.cpp`, the twin of the MMQ interface for the packs' four types
  (IQ1_S, IQ2_XXS, IQ3_XXS, IQ2_S), so the GLM prompt path takes its branch for every expert layer (until then the prompt
  ran token by token: the engine's startup named the two layers in types the twin did not read, blk.3 and blk.44). The
  quantizer gives ggml-cuda's q8_1 blocks bit for bit (133,936 in the test); the product runs on the card's matrix units
  (8 rows by 16 weight rows by 32 a step, a sub-group of 16) and has the same bits as the SIMD product written beside
  it in all 384 products of `mmq_parity`. `mmq_parity --bench`, 8 experts of 256 rows: 2,081 GMAC/s for the GLM
  gate/up product of 4096 by 4096 (the SIMD product: 337), 2,347 for the GLM down product, 2,244 and 3,035 for
  DeepSeek's two, 1,853 for the GLM gate/up product in IQ3_XXS and 1,398 in IQ2_S (two scales a sub-block: two
  products). Half of the product's time is the decode of the weight bytes, five small loads a work-item a step: the
  first item of the tuning to come. `MAYA_SYCL_MMQ_SIMD=1` keeps the SIMD product.
- IQ3_S (2026-12-06): the down matrices of Maya-M (GLM-5.3-Flash-Maya-M-IQ2_S), whose gate and up
  matrices are IQ2_S. The fifth type through the same interface: a sub-block of 32 weights as eight codes (four
  weights each, the ninth bit of a code in the block's `qh`), a sign bit a weight and one four-bit scale. Until
  then one uncovered type kept Maya-M's whole prompt on the token path ("glm prefill: CUDA0 has no prompt path
  (not covered: blk.3 experts (types 22/21)) - token by token"), at about sixteen tokens a second in every prompt
  source. `mmq_parity`: 480 products, both kernels the same bits, IQ3_S's rows 0.53 % from the double product
  (IQ2_S's figure: the q8 rounding). `mmq_parity --bench`, the same run: 1,762 GMAC/s for the GLM down product
  of 4096 by 2048 in IQ3_S (the SIMD product 164), beside 1,833 for IQ3_XXS and 1,497 for IQ2_S on the gate/up
  shape. Measured through the server on Maya-M with an MI50 beside each B60: a 2K prompt in 9 s in `helper`, 24
  in `p2p`, 40 in `ram` and 74 in `ssd` against 125 to 139 token by token; an 8K prompt in 28, 33, 44 and 75 s
  against 505 to 522. A short prompt pays for the staging of its experts' weights and not for its tokens: 35
  tokens took 22 s in `ram`, 27 in `ssd` and 10 in `p2p` against 3 s token by token, and 3 s in `helper`, where
  the helper computes its own experts' rows (36, 28 and 10 s, and 2.3 s, as first measured that afternoon - before
  the warm order's fix, the next entry). On the fifteen known-answer patterns (`sycl/tests/known_patterns.py`,
  `p2p` on both sides: the engine from before, reading token by token, against this one): 11 of 15 in three
  comparisons, two before the fix and one after, the same eleven word for word the other's and
  `count-primes-10-to-30` lost in each; the other passes 12 and fails three of its own.
- IQ4_XS and Q5_K (2026-12-13): the down matrices of Maya-L (GLM-5.3-Flash Maya-L, IQ3_S) on 34 and 8 layers; its
  gate and up matrices are IQ3_S, read since the entry above. The sixth and seventh type through the same
  interface. IQ4_XS: one four-bit code a weight, on `kvalues_iq4nl`, and one six-bit scale a 32; a sub-block's 16
  codes hold its first 16 weights in their low nibbles and its last 16 in the high ones. Q5_K is a trait of its
  own, a weight `d * sc * q - dmin * mn`, its minimum through the offset slot IQ1_S uses for its delta. Its codes
  are read as 32-bit words and a word's four codes are folded to their five bits at once: a code at a time, with
  shifts and picks of its own, left `MulMatQ<Q5K>` six times slower and had the backend recompile that one kernel.
  Until then every Maya-L prompt stayed on the token path ("glm prefill: CUDA0 has no prompt path (not covered:
  blk.3 experts (types 21/13) ...) - token by token"), at 76 to 151 ms a token served. `mmq_parity`: 672 products
  over seven types, both kernels the same bits, 234,388 q8 blocks bit for bit. `mmq_parity --bench`, 8 experts of
  256 rows, on the matrix units of the two cards: 1,883 and 1,847 GMAC/s for the down product of 4096 by 2048 in
  IQ4_XS (the SIMD product 232), 2,087 and 2,084 in Q5_K (283), and 1,684 and 1,662 for Maya-L's gate/up product
  of 4096 by 4096 in IQ3_S (160). Measured through the server on two B60s with an MI50 beside each (`helper`, 8 GB
  of headroom): a 525-token prompt in 13.6 s against 55.0 token by token, a 2K prompt in 18.4 s (112 tokens/s)
  against 196.6, an 8K prompt in 37.7 s (218 tokens/s); one request decodes at 11.0 tokens/s against 15.3 and four
  together at 21.0 against 23.9. An answer starts slowly after a batched prompt: 2.8 tokens/s over its first 36
  tokens, the token path's rate from about the 77th.
- The warm-up's order (2026-12-06): `fast_warm_order()` leads with the expert profile's pairs again. They were
  dropped when the order moved into that function for the helper's planning, so a start with a profile - the setup's
  shipped one included - filled its tiers in identifier order for a day, to no line's saying so: as many experts in
  VRAM, not the most-routed ones. On two B60s without helpers that cost four to seven per cent of the decode in
  Maya's bench (this tree's 15.7 and 15.4 tokens/s against the engine from the day before's 16.4 and 16.6, the two
  interleaved in one session); the engines' own lines showed 71 against 81 per cent of the routed experts found in
  VRAM on the first decode after a prompt. With the two lines back the same comparison reads 16.9 and 17.0 against
  16.0 and 17.0, and the counters from token to token are that engine's, counter for counter. The engine now says at
  its warm-up which order its tiers filled in (`glm fast: CUDA0 the tiers fill in the expert profile's order`), and
  `tests/cold_starts.py` fails a start whose engine loaded a profile and filled them in any other order.
- The prompt's attention (2026-12-03): `native/prompt_attn.cpp`, the twin's plain F32 kernel's sums for glm_batch's
  `mla_attn` on the card's matrix units, behind that kernel's door (`MAYA_SYCL_ATTN_XMX=1`, off by default): a
  work-group is 32 heads of a token (1024 work-items), the cells in steps of 32, the scores made transposed by sixteen
  sub-groups of 16 and reduced, the context each work-item's sixteen floats carried across the steps.
  `prompt_attn_parity` holds it to a plain F32 kernel of the twin's arithmetic (rows as halves and INT8 records: the
  worst head 9.4e-04 and 1.4e-03). On one B60, 512 tokens x 2048 cells: 48 ms against the twin's kernel's 298; an 8K
  prompt's attention 4.1 s against 24.9 s, the prompt 365 against 196 tokens/s on a B60 on PCIe x8 and 224 against 133
  on PCIe x4 ([Intel Arc](../docs/INTEL_ARC.md), "Measured against the targets").
- The prompt's expert copies (2026-12-04): the copy lane (`include/maya/sycl_copy_lane.hpp`, opt-in:
  `MAYA_SYCL_COPY_LANE=1`) puts them on a command list of the card's copy-only queue group, beside the kernels. Two
  faults of the port kept the prestaging in the card's way once the copies were off the copy stream, and rules of
  `fixups.d/src/core/glm_prefill.dp.py` mend both. The layer's end read the prestaging's time through
  `get_profiling_info`, which returns when the event has (`cudaEventElapsedTime`, where the read came from, does not
  wait), and so stood there for every copy: it reads only events that have completed now (`elapsed_ms()` in
  `sycl_queue.hpp`, `elapsed_ms_test`). And a stream left waiting holds the card's one compute queue: the copy stream
  waited for the lane after every few copies and the next layer's attention stood behind the wait; the compute stream
  waits for the lane's mark now, at the batches that read the prestaged experts. `copy_lane_test` holds the lane to the
  copy stream's bytes; `lane_rate` measures the lane's rate for a size of copy, on one card at a time: on this
  PC's two B60s (2026-12-05, 160 copies of 5.44 MB from host memory) 6.98 GB/s on the card on PCIe x8 and 2.18
  on the card on PCIe x4. A copy, a wait or a mark of an open lane that the driver refuses ends the process with its
  reason: an answer read from a slot the lane did not fill would be wrong. The chunk line's `disk wait` is the prompt
  thread's wait for the disk reader between two marks of the lane, where it is not to be told from the lane's own time
  (4.7 s of a 20.8 s prompt; that field was never fed and read 0 until 2026-12-04). An 8K prompt on a B60 on PCIe x8: 16.2 s against 20.9 s with the lane as it first was and 22.3
  to 23.0 s with it off (526 tokens/s against 413 and 372 to 387), by the bench's method 513 against 365 on PCIe x8 and
  297 against 224 on PCIe x4; a warm MoE layer 288 ms against 402 ([Intel
  Arc](../docs/INTEL_ARC.md), "Measured against the targets").
- The prompt path's staging ring (2026-12-05, the port's default): the rule `RING_DEPTH` of
  `fixups.d/src/core/glm_prefill.dp.py` makes the ring 24 groups of four staged experts where maya's is three: a
  layer's staged experts (43 to 99) all in flight at its plan, their copies in the prestaged experts' kernels'
  window. With three groups the copy lane ran out of slots ten milliseconds after every plan, and a
  linear-attention layer ended 275 ms after its start whatever its attention cost. The largest depth that keeps
  maya's landing ring whole (96 slots at its ceiling); the buffer is borrowed from the expert pool while a prompt
  runs. By the bench's method an 8K prompt on one B60: 546 tokens/s on PCIe x8 (513 with three groups) and 321 on
  PCIe x4 (297).
- The linear-attention layers' recurrence, a chunk at a time (2026-12-05): `native/kda_chunk.cpp`, behind the
  twin's `kda_rec_split` kernel's door (`MAYA_SYCL_KDA_CHUNK=1`, off by default): a chunk of 8 tokens at a time
  with three barriers a chunk, where the twin's runs a token at a time with three a token; a work-group is one
  head (512 work-items, 32 sub-groups), a work-item 32 state values. `kda_chunk_parity` holds it to the recurrence
  in double on the host at 16 lengths (the largest error 1.1e-07). On one B60, 2048 tokens x 64 heads: the kernel
  4.9 ms against the twin's whole call's 16.5; by the bench's method an 8K prompt on PCIe x8 555 tokens/s against
  546 with it off ([Intel Arc](../docs/INTEL_ARC.md), "Measured against the targets").
- The decode token's dense products: the one-column Q6_K mat-vec, its row read in coalesced loads (2026-12-07):
  `native/mv_q6.cpp`, behind a door the twin's `mv` asks before its own kernel (`MAYA_SYCL_MV_Q6=0` keeps it; on by
  default, since it gives the same bits). Maya-M's dense weights are Q6_K: the linear-attention layers' projections and
  output, the attention layers', the dense layers' gate, up and down, the router's shared experts, the head, and the draft
  block's. The twin's `mv_kernel_t<14>` has a lane read its own slice of every 210-byte block where it lies: eleven
  loads a block whose 32 addresses are 4 to 64 bytes apart, each touching nine 32-byte sectors for a few bytes, and the
  head's 508 MB read at 226 GB/s. Here the lane keeps the twin's slice, loaded coalesced: the low nibbles a lane an
  aligned word (the warp's 32 words cover the block's 128 bytes once), the high bits a word two lanes share, the scales
  and the block's scale bytes inside the block's last sector; every other block of a row starts two bytes past a word
  boundary, and there the lane takes the bottom of a field from its neighbour's word by one shift of the sub-group. On
  one B60, the port's source against the twin's kernel copied beside it, launch included: the head's 154880 rows x 4096
  (508 MB) in 1376 us against the twin's 2303 (378 against 226 GB/s), the dense FFN's 4096 x 12288 in 130 against 234,
  the attention's 1536 x 16384 in 116 against 208. `mv_q6_parity` holds it to the twin's kernel bit for bit at 280 shapes,
  one job and three in a batch, and to the door's word. In the engine on two B60s with an MI50 beside each (Maya-M,
  `--parallel 2`, the layers split at 24): the dense mat-vecs' kernel time a token 26.2 against 19.0 ms by the engine's
  own profile, and a decode of 420 tokens 25.2 against 28.2 tokens/s, three interleaved runs each (39.6 against 35.4 ms
  a token). Extended to multi-row decode (`mv_q6_nt<2..8>`, 2026-12-12) in the same file and header, hooked into
  `mv_nt_launch<NT>` (`fixups.d/src/kernels/cuda/glm_fast.dp.py`) and gated by the same `MAYA_SYCL_MV_Q6` switch: each
  210-byte Q6_K block is loaded and unpacked once across all `nt` activations in the twin's exact rounding order, and
  `mv_q6`'s `skip` flag is read on-device inside `kernel()` (fixing the host dereference of device `F->spec_skip_d`
  that crashed `MAYA_GLM_SPEC_CANCEL=1` with `SIGSEGV`). On both B60s `mv_q6_parity` holds `nt = 1..8` and device
  `skip` to the twin bit for bit (0 failures): at `nt = 2`, 3x 8192x4096 in 250 against 427 us (331 GB/s, 1.71x) and
  the head in 1502 against 2610 us (346 GB/s, 1.74x); at `nt = 4`, 1.53 to 1.57x. On two B60s with two MI50 helpers
  (`MAYA_GLM_EVEN_GROUPS=2`), 4-request parallel decode rises from 48.0 to 58.45 tokens/s (+21.8%, all 5 streams
  token-identical) on synthetic `MAYA_GLM_MULTI_BENCH=4,512,256,32`, from 37.35 to 41.92 (+12.2%) at 2K x 4, and from
  35.23 to 44.10 (+25.2%) at 8K x 4.
- The decode token's own experts: `moe_gate_up` and `moe_down` for the experts that sit in the card's own pool
  (2026-12-07): `native/moe_experts.cpp`, behind doors the twin's two launchers ask before their own kernels
  (`MAYA_SYCL_MOE=0` keeps them; on by default, since they give the same bits). Maya-M's routed experts are IQ2_S in the
  gate and up rows and IQ3_XXS in the down rows (IQ3_S in eight layers); about three of the eight a layer plans for stay
  in the lead card. The twin's dots give every codebook byte its sign through dpct's byte-wise compare and subtract,
  several instructions for four weights, and its down kernel gives a warp one expert slot, so with three of eight slots
  resident five warps in eight stand at the barrier. Here a lane keeps the twin's slice and adds in the twin's order, and
  reads the signs: IQ2_S's and IQ3_S's sign byte names its two masks in a 256-entry table of local memory, IQ3_XXS's sign
  nibble is folded into a 16 KB table the work-group builds from ggml's own, and the down kernel's warp takes four output
  rows for every expert of the plan in turn. What such a kernel's time follows is the count of its reads from local
  memory, so a dot makes two reads a code byte. On one B60, against the twin's kernels copied beside them, launch
  included, at three experts with the shared expert fused: gate and up 120 to 141 us against the twin's 224 to 234, down
  69 against 143 to 154; at eight experts 255 and 178 against 385 and 194. `moe_parity` holds them to the twin's kernels
  bit for bit at 246 shapes, with the shared expert fused and without, and to the doors' word. In the engine on two B60s
  with an MI50 beside each (Maya-M, `--parallel 2`): the lead card's own expert marks 3.37 against 6.47 ms a token by
  the engine's own profile (gate and up 100 against 160 us a layer, down 61 against 148), and a decode of 420 tokens
  29.4 against 28.2 tokens/s, three interleaved runs each (34.0 against 35.4 ms a token). What the cards do with the
  time is wait for the host's experts (`moe_cpu_wait`, 2.5 against 4.2 ms a token on the first card in that profile):
  the next of a token's time to look at is there, not in these kernels.
- The compiler and a product's elements (icpx 2026.2): two ways of reading them are miscompiled, silently, just in time
  and ahead of time alike - copied into an array before use (every row of a tile then gets the last row's product), and
  two multiplies in one accumulator fragment (both terms read the second). The kernel keeps one fragment a product and
  passes each element into its row's expression as it is read; `mmq_parity` holds the two products against each other
  on every product, which is what catches a slip.
- Several conversations at once (2026-12-05): `--parallel N` is Maya's several-conversation scheduler, the twin of
  `generate.cpp`'s multi path (`MAYA_GLM_SEQS`), unchanged since its first build; the setup's check of the PC refused
  the flag until 17cdfc37. On one GPU a step of several conversations runs maya's migrated row kernels (`multi_rows`,
  `glm_rows.dp.cpp`), the processor lane included. Neither engine loads a drafter's block on one card (`INFO ...
  mtp=0` in their first lines, taken at their own surface: `READY 32768 stop pause`, and with `--parallel 2`
  `READY 32768 stop pause multi=2`). Through the server: on one B60 on PCIe x8 one conversation 13.5 to 17.3
  tokens/s, two 17.5 to 19.5 in all, four 19.1 to 21.6, each state 0.3 to 0.5 GB out of the expert pool at a 32K
  context; on two B60s by a layer split the step is the pipelined decode (a token of each through the cards one
  behind the other), two conversations 17.1 and 22.4 tokens/s in all against 14.5 and 19.1 for one. DeepSeek's engine
  takes the flag too (`ds4_main.cpp`'s own multi path: on the x4 B60 7.85 tokens/s for one conversation, 13.4 in all
  for two). With the processor lane on, an answer the model holds weakly can differ from the one-conversation
  engine's, as between two starts of one engine; with the lane off (`MAYA_GLM_CPU_LANE=0`) both engines answered six
  such prompts alike, at about half the decode speed. What is the port's own here, measured: the prompt path reads a
  prompt in one call whatever its length, so `MAYA_GLM_PREFILL_INTERLEAVE` in its exact form has no chunk boundary
  to cut at, and in its cut form every piece pays the call's fixed 22 GB of copies (a prompt of 11.6K tokens: 19 s
  whole, 172 s in pieces of 256); and the several-conversation engine prints no `glm stat` line, so the processor
  lane's share of a batched step is not read from its log. The numbers and their method are in
  [Intel Arc](../docs/INTEL_ARC.md), "Several conversations at
  once".
- The Monitor with the helpers (2026-12-05): Maya's sampler knew neither the Intel cards nor the AMD ones beside
  them - it fell back to reading the two MI50s as the engine's cards. `serve/telemetry.py` takes the helpers now,
  `serve/gpu_intel.py` reads an Intel card as the kernel's files show it (the memory its processes hold, the engines'
  time, the energy counter, the link over the ports above the card) and `serve/pcie_counters.py` reads amdgpu's
  `pcie_bw`; no twin of the port is involved. The page, its figures and what they mean are in
  [Intel Arc](../docs/INTEL_ARC.md), "An AMD card as the expert helper".
- Not yet: the twin's grouped gate-and-up product (`run_glu`), exl3's multi-token expert kernels (a 4 KB argument
  block by value), the tensor-core paths other than the prompt's attention, and any tuning for the card.
