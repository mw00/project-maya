<!-- Project Maya - qwen4moe -->
# Weight formats against ggml, on the published model files

Specification: llama.cpp PR #33626 (commit c1ba741d), MIT.

`ggml_goldens.bin` holds what ggml itself computes for every weight type the engine decodes (`maya-core/q4_quant.cpp`): the floats its `to_float` decodes blocks to, and the float ggml-cpu's `vec_dot` returns for rows of those blocks and three activation vectors. `tests/maya-core/test_quant_ggml.cpp` (CTest `q4_test_quant_ggml`) checks the engine against it without llama.cpp or the network. It complements `tests/maya-core/test_quant.cpp`, whose goldens are synthetic blocks and conversions.

| file | what |
| --- | --- |
| `real_samples.tsv` | the 97 real rows: file, tensor, row, byte range and sha256 of each, from `unsloth/Qwen4-35B-A3B-GGUF` at revision `85a51187d937d87d799be9a10fa30732ee31432c` (Apache-2.0) |
| `ggml_goldens.bin` | the goldens, 1,358,226 bytes (budget 2 MB) |
| `tools/qwen4/quant_goldens.cpp` | the generator; its header documents the binary format |
| `tools/qwen4/quant_goldens.sh` | fetches the rows (HTTP range requests, about 180 KB), builds and runs the generator twice, requires identical bytes |
| `tools/qwen4/make_iquant_fixtures.sh` | the importance-matrix quantizations of the tiny test model (below); their sha256 in `tests/maya-core/iquant_manifest.json` |
| `iquant_compare.cpp` | the engine against llama.cpp on those files (`make_iquant_fixtures.sh --compare` builds and runs it) |

## What is in the goldens

Samples per type, by source (blocks; element formats count values):

* **real**: rows read in place from the published files, at least 64 blocks of each of the 17 types they use: F32, F16, BF16, Q8_0, Q5_1, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS. They come from expert tensors (`ffn_{gate,up,down}_exps`, several layers and experts, including the last expert's last rows), attention and SSM projections, the router, the shared expert, `token_embd` / `output`, the MTP file, and the n-gram embedding table (`per_layer_token_embd`, 160,003,584 rows, sampled up to its last row) of the `engram/` files and of the UD quantizations that carry it.
* **ggml / imatrix**: `ggml_quantize_chunk` of eight real rows (`QSRC`, BF16 and F32 tensors) for every decodable type, without an importance matrix where ggml allows it and with one (built from the activations) where it changes the bytes or is required (IQ2_XXS, IQ2_XS, IQ1_S).
* **random**: random bytes with finite fp16 scales (MXFP4 exponents 100..150), so every grid index, sign pattern and sub-scale is reached.
* **edge** (decode only): every F16, BF16 and F8_E4M3 code; for block formats, fp16 scales of 0, -0, the smallest subnormal, +-65504, +-inf and NaN in every combination of a block's scale fields; every MXFP4 exponent and every NVFP4 scale byte.

For each sample with dot products: ggml-cpu's `vec_dot` for every row and activation vector, after converting the activation with the `from_float` of the type's `vec_dot_type`, and the scalar `_generic` `vec_dot` of the same commit where one exists. The generator also requires each `vec_dot` result to equal a one-column `ggml_mul_mat` computed by the CPU backend (1,746 checks). The activation conversion ggml-cpu applies (`.vec_dot_type` in `type_traits_cpu`, `ggml/src/ggml-cpu/ggml-cpu.c`):

| weight types | activations | ggml-cpu.c lines |
| --- | --- | --- |
| F32, F16, F8_E4M3 | F32 (unchanged) | 222, 228, 305 |
| BF16 | BF16 (round to nearest even) | 407 |
| Q4_1, Q5_1 | Q8_1 | 256, 272 |
| Q1_0, Q2_0, Q4_0, Q5_0, Q8_0, MXFP4, NVFP4, IQ4_NL | Q8_0 | 234, 240, 246, 266, 278, 293, 299, 392 |
| Q2_K .. Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, TQ1_0, TQ2_0 | Q8_K | 311-339, 349-386, 398, 413, 419 |

## What the test requires, and the measured numbers

1. `dequantize_row` is bit-identical to ggml's `to_float` on every golden block (any NaN matches any NaN). It is, for all 29 types and all sources, including the edge cases.
2. `quantize_row` gives the bytes of ggml's reference quantizers on the real rows, for the 14 types the engine writes (F16, BF16, F8_E4M3, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q1_0, Q2_0, MXFP4, NVFP4, TQ1_0, TQ2_0). It does.
3. `dot_row_f32` against ggml-cpu's float. No type shares ggml's summation order (ggml sums integer products per block and scales per block; the engine multiplies decoded FP32 values in eight float lanes per 256 values and adds the runs in double), so no result is bit-exact by design; between 0 and 20 per type happen to be. Two bars, for every type:
   * **ggml's own inputs** (its quantized activations, decoded): `|engine - ggml| <= 2^-16 * sum|w_i x_i|`, after adding the one rounding ggml's Q4_1 / Q5_1 dot makes on purpose (its min term uses Q8_1's `s = fp16(d * sum q)`). Measured maximum: 1.3e-6 (TQ1_0, TQ2_0), 1.1e-6 (Q5_1), 5.6e-7 (Q4_1), 5.1e-7 (Q4_K), 4.2e-7 (Q5_K), 1.9e-7 (IQ4_NL), 1.5e-7 (Q2_K, F32), below 1e-7 for the rest; ggml's native and `_generic` implementations differ from each other by about as much (up to 1.3e-6, for the same types).
   * **the engine's FP32 activations**: the difference is the activation rounding ggml adds, bounded (Cauchy-Schwarz) by `||w|| * ||x - x_q||`; the bar is that plus the first bar. Measured: at most 0.21 of the bound (Q5_1), 0.04-0.16 for the other types with converted activations; relative to `||w|| * ||x||` that is at most 4.2e-3 (Q4_K, Q8_K activations), 1.1e-4 for BF16, and 0 activation error for F32 / F16 / F8_E4M3.

The test prints the per-type table (blocks per source, activation type, the measured ratios).

## Limits

* The dot-product goldens are the floats of this build: ggml-cpu at c1ba741d compiled with `GGML_NATIVE` on an x86-64 CPU with AVX-512 (VNNI, BF16, VBMI), FMA and F16C; the features are recorded in the file's INFO record. Another CPU or build picks other `vec_dot` kernels with other summation orders; the bars above cover that, the bit-exact decoding does not depend on it (ggml-base is built without `-march` flags).
* They are the plain `vec_dot` path, which is what a one-token matmul in a plain CPU buffer runs. llama.cpp may take others: with its default extra buffer types the CPU backend repacks weights into interleaved layouts with their own GEMV kernels (`ggml-cpu/repack.cpp`, `--no-repack` turns it off): on x86-64 Q4_0, Q4_K, IQ4_NL and MXFP4 (AVX2) and Q2_K (AVX-512), on ARM also Q5_K, Q6_K, Q8_0 and Q1_0, and for two or more tokens `llamafile_sgemm` handles several types (it declines `n < 2`). Their results differ from these goldens only in summation order.
* x86 ggml-cpu converts activations to Q8_0 / Q8_1 with its own AVX code (scale `127 / amax`, round half to even), which is not byte-identical to the reference `quantize_row_q8_0_ref`; the goldens store the bytes ggml-cpu actually made.
* NVFP4 and F8_E4M3 matmuls also multiply by a per-tensor or per-row scale tensor after the dot product (`ggml_mul_mat_ext`, `ggml_compute_forward_mul_mat_scale`); the goldens use scale 1.

## Regenerating

```sh
tools/qwen4/quant_goldens.sh <llama.cpp checkout at c1ba741d> [<its CPU build>] [<output>]
```

It fetches the rows into `build/qwen4-quant-rows` (or `$Q4_QUANT_CACHE`), compiles the generator against the build's `libggml-base` and `libggml-cpu`, runs it twice with one thread, requires byte-identical results and the 2 MB budget, and installs `tests/maya-core/quant/ggml_goldens.bin`. On the build described above it reproduces the committed file byte for byte (sha256 `5ca75de837e5c332852975700953ae208dd037899c6c6f0058c6734838bdd066`).

## The importance-matrix fixtures

Seven types of the published files can only be made with an importance matrix: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S. `tools/qwen4/make_iquant_fixtures.sh` makes them for the tiny test model `q4tiny-wide` (`tests/maya-core/tiny_manifest.json`) the way such files are made: `llama-imatrix` over a fixed text (in the script), then `llama-quantize --imatrix`. It writes one file per type, `q4tiny-wide-<type>.gguf` (mostly tensors of that type), and `q4tiny-wide-UD-mix.gguf`, which maps the per-role types of the published `UD-IQ2_M` file onto the tiny model. `llama-simple` then generates 4 tokens with each. `tests/maya-core/iquant_manifest.json` records the sha256, size and tensor types of every output; four runs, each in a fresh directory, gave the same bytes, and `--check FILE` compares a run with the manifest. The files go next to `q4tiny-wide.gguf`, by default `bench/qwen4moe`, where the `quant` check of `tests/maya-core/test_ref.cpp` also runs them.

The script needs the overrides the published files have: `output_hc_down` / `output_hc_up` get Q8_0 and the MTP projections Q4_K, because `llama-imatrix` collects no data for them and `llama-quantize` refuses the very-low-bit types without it; `ple_conv1d` stays F32, because its importance entry does not fit the 4-wide tensor, which `llama-quantize` rejects for every type but a copy. The IQ2_S file comes from the file type IQ2_M: `llama-quantize`'s file type IQ2_S writes IQ2_XS tensors (`src/llama-quant.cpp`).

`--compare ORACLE` then checks the engine against llama.cpp on every file. The oracle (`tools/qwen4/oracle`) runs its fixed 40-token prompt in one batch, with logits at every position, on each file and on each file dequantized to F32 by `llama-quantize`; `iquant_compare.cpp` runs the engine on the same tokens and applies the bars it documents. Measured with llama.cpp c1ba741d on x86-64 with AVX-512 (max_rel: the largest |engine - llama.cpp| over the largest |logit|, about 4.4; rms_rel: the rms difference over the rms logit; top-1: positions where both pick the same token):

| file | llama.cpp on F32 weights: max_rel, rms_rel, top-1 | llama.cpp on the file: max_abs, max_rel, rms_rel, top-1 | distance to the F32 model (rms_rel): engine / llama.cpp |
| --- | --- | --- | --- |
| F32 (`q4tiny-wide.gguf`) | 4.55e-7, 3.46e-7, 40/40 | - | - |
| IQ1_S | 5.69e-7, 4.03e-7, 40/40 | 0.304, 0.0695, 0.0228, 39/40 | 0.574 / 0.575 |
| IQ1_M | 4.27e-7, 3.52e-7, 40/40 | 0.106, 0.0276, 0.0158, 40/40 | 0.553 / 0.554 |
| IQ2_XXS | 5.67e-7, 3.50e-7, 40/40 | 0.217, 0.0515, 0.0183, 40/40 | 0.499 / 0.499 |
| IQ2_XS | 7.44e-7, 3.83e-7, 40/40 | 0.225, 0.0503, 0.0186, 40/40 | 0.488 / 0.488 |
| IQ2_S | 3.88e-7, 3.42e-7, 40/40 | 0.259, 0.0563, 0.0212, 39/40 | 0.338 / 0.338 |
| IQ3_XXS | 5.69e-7, 3.43e-7, 40/40 | 0.121, 0.0289, 0.0153, 39/40 | 0.344 / 0.345 |
| IQ3_S | 3.23e-7, 3.32e-7, 40/40 | 0.291, 0.0659, 0.0201, 39/40 | 0.309 / 0.309 |
| UD-mix | 5.23e-7, 3.67e-7, 40/40 | 0.230, 0.0546, 0.0186, 36/40 | 0.147 / 0.147 |

On the same F32 weights (the F32 model, or a file dequantized by ggml's `to_float`, which the engine's decoders match bit for bit) the two differ only in summation order; the bar is 1e-5. On the quantized files llama.cpp also rounds the activations to Q8_K, Q8_0 or BF16 before each product (the `vec_dot_type` above) and the engine does not, which accounts for the rest; the bars are rms_rel 0.05 and max_rel 0.15, about twice the largest measured. Every top-1 change there is a near-tie of llama.cpp's own logits: its top two differ by 0.0011 to 0.03 at those positions. Both engines are equally far from the F32 model, which is the quantization error itself.
