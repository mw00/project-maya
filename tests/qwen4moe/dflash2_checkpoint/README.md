Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

This opt-in CPU fixture checks real BF16 DFlash2 weights through the public
`dflash2_model` API. It does not generate target-model answers or test a GPU
backend. Without `MAYA_TEST_DFLASH2_DIR`, CTest reports **skipped** (exit 77)
before importing NumPy or reading any checkpoint. It never downloads files.
An explicitly supplied invalid checkpoint fails.

With an existing checkpoint and NumPy installed:

```sh
cmake -S tests/qwen4moe -B build-q4 -DCMAKE_BUILD_TYPE=Release
cmake --build build-q4 --target q4_dflash2_checkpoint_probe
MAYA_TEST_DFLASH2_DIR=/path/to/existing/draft \
  ctest --test-dir build-q4 -R '^q4_dflash2_checkpoint$' --output-on-failure
```

FC/RMSNorm, unrotated K, V, convolution coefficients and both grouped
convolutions use an independent NumPy F64 reference over the checkpoint's
BF16 bytes, with `atol=rtol=1e-4`. Both the first and last layer and two
consecutive draft blocks are exercised.

RoPE has two separate results. The required CPU guard compares bits after
the documented F32 exponent/frequency/angle rounding, at positions
0, 31, 2047, 2048 and 65,535. The stricter F64-angle comparison is retained
separately in `RESULTS.json`, including failures: on the tested RadixArk
revision `cb9d9b21`, the two position-65,535 K comparisons fail this unchanged
tolerance. Passing the F32 contract does not relabel those F64 results or
establish model-quality equivalence. A deliberate CPU precision change
needs an explicit update of this guard.

Sources in this directory follow the Project Maya Attribution License 1.0
in `src/qwen4moe/LICENSE`.
