# Device operation contracts

A case owns its inputs, the mathematical answer, the complete output extent and the
claims it makes about independent rows. The subject is the device implementation.
Use the same descriptors with the emulated provider and the selected pack. Derive
the list of required cases from the operations table. A new family needs a case
before the suite can build. Include support operations separately. Exercise the
module image through the blob loader and use its CPU implementation as the oracle.

## Dynamic checks

* G1 compares a nonempty result with a separate scalar calculation. Use binary64
  for real arithmetic and round to binary32 at the operation's specified boundaries.
  Exact cases compare words. Include irregular tails, one row, seven through nine,
  sixteen, sixty-four and 513 rows. Run the emulator at lane widths 16, 32 and 64.
  Override the reported processor count with 36, 82, 108 and 170 and check the
  value delivered to dispatch.
* G2 resets the output before replay. Compare five launches byte for byte. Place a
  known row among unrelated rows in batches of two, four, eight and sixteen and
  compare it to its isolated result. Counts, scans, causal state and grouped
  reductions need their own whole-problem answer. Check padding on both sides
  of device outputs and local scratch. Use address and undefined behaviour
  sanitizers as a second check.
* G3 exercises both multiplicands of a scale, including signed zero, gradual
  underflow, infinities and NaNs. Arithmetic may change a NaN payload. Classify
  NaNs explicitly and compare other words exactly. Any non-finite score invalidates
  that row's winning index. Integer-only operations have no floating exception rule.
* G4 distinguishes a binary32 sum from a narrow sum with an exactly representable
  unit between cancelling large terms. A product just below one which rounds to
  one before subtraction distinguishes separate roundings from a fused operation.
* G6 checks each custom operation's reference, output shape, repeat and row claims.
  A row partition must reconstruct the full answer in original order. The module
  image also has to work after its launch arguments have gone out of scope.

Use the same comparison routines for negative tests. A one-ulp change, an omitted
tail, a batch-dependent lane sum, an overwritten guard byte, replacing NaN by zero,
a half-precision sum and an untrue row claim must each produce the intended
diagnostic. An unrelated error cannot satisfy a negative test. Failure to detect
even one error fails the suite.

For the weight registry, feed basis vectors to the short and long matrix
paths. Decode the input bytes with the scalar reader and compare the selected
coordinate with each output. The dense case also uses nontrivial sums. Check
the all-row decoder separately. A device test uses the backend's table and
the same input builders as the emulator. The two fused families have no
individual launcher. Verify their results in attention and pool selection and
require the separate requests to fail explicitly.

## G5 compiled code

Inspect every kernel in each supplied image. Record registers, static shared storage
and local memory or reported spills. Require zero spills on hot decode paths and
limit shared memory to 48 KiB without a verified opt-in. Portable IR cannot prove
resource consumption after device compilation. Report absent evidence explicitly.
Lint the runtime mappings and check the step submission path for blocking copies.

On sm_100 and sm_120 track scaled uniform integer offsets in disassembly. A narrow
address calculation that reaches a wide pointer addition can wrap before the base
is added. Distinguish live definitions from overwritten registers, high halves and
unrelated functions. Check the detector against a compiled deliberately narrowed
offset. Empty images, absent symbols and unrecognised disassembly are errors.

## Reproducing the checks

Enable `MAYA_BUILD_TESTS`, `Q4_BUILD_CPU_TESTS` and `Q4_BUILD_CONTRACT_TESTS`.
The last option defaults to the emulator option. To run just these cases, disable
`Q4_BUILD_EMU_TESTS` and keep `Q4_BUILD_CONTRACT_TESTS` enabled. Select a subset
with `Q4_EMU_WIDTHS` if needed. On Linux add `-DQ4_CONTRACT_SANITIZE=ON` in a
second build directory. Use CTest to select the fiber mode for that build.

```sh
ctest --test-dir build --no-tests=error -V -R '^q4_(contract_w(16|32|64)|test_blobs)$'
```

For hardware, build the corresponding pack and test runner with the relevant
backend enabled. Run the registered `q4_contract_cuda`, `q4_contract_hip` or
`q4_contract_sycl` case with a single visible device. A skip leaves the case
unverified. The processor-count override and planted emulator kernels belong
to the CPU run. Device cases exercise the provider and the loaded module.

Run the static check on a build host with Python, cuobjdump and nvdisasm.
Capture both output streams of a clean CUDA build with `-Xptxas=-v` in
`CMAKE_CUDA_FLAGS`. Build the pack and the corresponding `q4_blob_image_*`
target. Supply the paths to those artifacts and the matching log. Compile
the control for Blackwell even when auditing the other two backends. Never
load the control on a device.

```sh
python3 tests/maya-core/contracts/test_audit.py
nvcc --cubin -arch=sm_120 tests/maya-core/contracts/narrow.cu -o narrow.cubin
python3 tests/maya-core/contracts/contract_audit.py cuda --arch 100 --arch 120 --control narrow.cubin \
  --pack "$CUDA_PACK" --blob "$OUT/reverse.fatbin" --ptxas-log "$LOG" --report cuda.json
python3 tests/maya-core/contracts/contract_audit.py hip --arch gfx1100 --arch gfx1151 --control narrow.cubin \
  --pack "$HIP_PACK" --blob "$OUT/reverse.gfx1100.hsaco" --blob "$OUT/reverse.gfx1151.hsaco" \
  --readelf "$ROCM_PATH/llvm/bin/llvm-readelf" --report hip.json
python3 tests/maya-core/contracts/contract_audit.py sycl --arch spir64 --control narrow.cubin \
  --pack "$SYCL_PACK" --blob "$OUT/reverse.spv" --report sycl.json
```

`OUT` denotes each build's `model-modules` directory. The JSON records the
kernel symbol and target so the exact compiled variant can be located.
CUDA stack bytes and AMD private storage can include ordinary locals. Use
assembler spill bytes and AMD metadata spill counts for the decode check.
The shared-memory counts are static. Review dynamic allocations at launch.
A SPIR-V inventory covers entry points and function definitions only.
