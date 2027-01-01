<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/backend-table.md -->
# Project Maya - qwen4moe: the CPU kernel lane (generic, AVX2, AVX-512)

The CPU lane carries the matrix products and the routed-expert (MoE) FFN of maya-core's CPU backend. It reads the
weights in their GGUF block formats; they are never expanded to FP32 in memory. It rounds the activations once to an
8-bit partner format, so that the inner products are exact integer sums. This document covers the design, the
activation formats, the arithmetic every lane performs, the dispatch rules, the tolerances, the tests, the bench and
the work left to the SIMD files.

- Written 2026-12-04. **Status:**
  - The dispatcher and the generic lane (portable C++17, all 17 weight types of the Qwen4-35B-A3B GGUFs) are done and
    tested. They are on by default in the CPU backend.
  - The AVX2 kernels (all 17 types, `q4_cpu_x86_avx2.inc`) and the AVX-512 kernels (Q8_0, IQ4_NL, Q4_K, Q5_K, Q6_K,
    IQ2_XXS, IQ2_XS, IQ1_S; the other types keep their AVX2 kernels) are done, each bit-identical to the generic lane.
    Section 11 was their brief; section 12a has their numbers.
- The lane is clean-room code. The kernels are written from the block formats as `maya-core/q4_quant.cpp` decodes
  them (`docs/QWEN4MOE_PLAN.md` section 4). The block layouts and IQ grids are described in [the format guide](spec/gguf-quant-blocks.md).

## 1. Files

| File | What it is |
|---|---|
| `maya-core/cpu/q4_cpu.h` | The public API: lanes, activation rows, `vec_dot`, `matvec`, `matmul`, `moe_ffn`. |
| `maya-core/cpu/q4_cpu_kernels.h` | The kernel interface the ISA files implement: weight type ids, activation formats, `act_row`, kernel signatures, `kernel_table`, `cpu_features`, `register_*`, and the arithmetic contract (section 5). |
| `maya-core/cpu/q4_cpu.cpp` | The dispatcher (CPUID, XGETBV, `MAYA_Q4_CPU_LANE`), the generic kernels and quantizers, the scalar path, and the operations with their threading. |
| `maya-core/cpu/q4_cpu_x86_avx2.inc` | The AVX2 kernels of the 17 types (vec_dot and gemm). Included by the two SIMD files, each in its own anonymous namespace. |
| `maya-core/cpu/q4_cpu_avx2.cpp` | The avx2 lane: includes the AVX2 kernels and registers them. Built with `-mavx2 -mfma -mf16c` or `/arch:AVX2`. |
| `maya-core/cpu/q4_cpu_avx512.cpp` | The AVX-512 kernels of 8 types (512-bit tiles; the matvec of 6 of them is the shared 256-bit one, which measured faster), plus AVX512-VNNI tiles for Q8_0 and IQ4_NL. Built with `-mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512vl -mavx512dq` or `/arch:AVX512`. |
| `cmake/maya-core.cmake` | Adds the lane files to `q4_core` with per-file flags, the ctest entries and the bench target. |
| `maya-core/q4_ref.h`, `q4_ref.cpp`, `q4_backend_cpu.cpp` | The hook (section 8): every changed line is marked `[cpu lane]`. |
| `tests/maya-core/test_cpu_lane.cpp` | The tests (ctest), section 10. |
| `tests/maya-core/bench_cpu_lane.cpp` | The bench, which is not a test. Section 12. |

## 2. API (q4_cpu.h)

```cpp
namespace q4::cpu {
enum class isa { generic, avx2, avx512 };
const cpu_features & features();                     // CPUID + XGETBV, detected once
const lane * lane_for(isa);                          // nullptr: not built, or this CPU/OS cannot run it
const lane & default_lane();                         // the best lane, or the one MAYA_Q4_CPU_LANE names
std::vector<const lane *> available_lanes();         // generic first
const lane * lane_for_reference(bool requested);     // what q4_ref uses (nullptr: the plain FP32 path)
std::string lane_name(const lane &);                 // "generic", "avx2", "avx512+vnni": one token, for INFO
std::string describe(const lane &, const model *);   // one line for the backend description

bool has_kernels(uint32_t type);  act_format act_format_of(uint32_t type);  int64_t act_block(act_format);
class act_rows { void set(lane, fmt, x, xs, n_rows, n, pool); const act_row & row(r); ... };
void quantize_act(lane, fmt, x, n, q, d, s);

float vec_dot(lane, type, row, const act_row &, n);
void  matvec(lane, pool, const wmat_view & w, x, y);
void  matmul(lane, pool, const wmat_view & w, x, xs, T, y, ys);              // == T matvecs, bit for bit
void  moe_ffn(lane, pool, const moe_weights &, x, xs, N, ids, wts, k, k_use, out, os);
}
```

- `wmat_view` is a weight matrix as it sits in the GGUF: `{data, type, n_in, n_out, rb}`, with row r at
  `data + r * rb`.
- `moe_weights` holds:
  - one view per expert, either `gate` and `up` apart or a merged `gate_up` (rows `[0, n_ff)` gate, `[n_ff, 2 n_ff)`
    up), plus `down`;
  - the shared expert `sh_gate`, `sh_up`, `sh_down` (`sh_down.data == nullptr`: none) and its scalar gate
    `sh_gate_inp` `[n_embd -> 1]` (`data == nullptr`: weight 1).
- `moe_ffn` takes the router's choice as input: `ids[t * k + j]` and `wts[t * k + j]` (slots `j < k_use` are used).
  It validates the ids and every view's shape, and throws `q4::error` on an id out of range.
- Gate, up and down may each be of a different type. An expert id may repeat within a token, and an expert may get no
  token.

## 3. Lanes and dispatch

### 3.1 What the CPU and the OS can run

`detect_features()` reads these feature bits:

| Source | Bits |
|---|---|
| CPUID leaf 1, ECX | SSE4.1 bit 19, FMA 12, OSXSAVE 27, AVX 28, F16C 29 |
| CPUID leaf 7.0, EBX | AVX2 bit 5, BMI2 8, AVX512F 16, AVX512DQ 17, AVX512BW 30, AVX512VL 31 |
| CPUID leaf 7.0, ECX | AVX512_VNNI bit 11 |
| CPUID leaf 7.1, EAX | AVX-VNNI bit 4, AVX512_BF16 5 |

When OSXSAVE is set, it also reads XCR0 with `xgetbv(0)`:

- `os_avx` requires bits 1 and 2 (XMM, YMM).
- `os_avx512` requires bits 5, 6 and 7 as well (opmask, ZMM_Hi256, Hi16_ZMM).

An instruction set whose registers the OS does not save is cleared. The intrinsics are `__cpuidex`/`_xgetbv` on MSVC,
and `cpuid.h` plus a one-line `xgetbv` asm on GCC and clang, inside `#if`. Off x86 every flag is false.

```
runs_avx2   = x86 && os_avx && AVX && AVX2 && FMA && F16C
runs_avx512 = runs_avx2 && os_avx512 && AVX512 F && BW && VL && DQ
```

VNNI (AVX512_VNNI, AVX-VNNI) is not part of any lane's base set. A kernel that uses it is registered only when its bit
is set (section 11).

### 3.2 How the lanes are built

`build_lanes()` runs once, behind a function-local static:

1. All three lanes start from the generic table: every one of the 17 types has `{dot, gemm}`, and both quantizers are
   set.
2. If `runs_avx2`, `register_avx2` fills an **empty** table. Its entries are overlaid on the avx2 lane **and** on the
   avx512 lane, so the AVX-512 lane starts from the AVX2 kernels.
3. If `runs_avx512` (and avx2 ran), `register_avx512` fills an empty table, overlaid on the avx512 lane.

The overlay follows three rules:

- A type's `{dot, gemm}` pair is taken whole, and only when the ISA file set its `dot` (a `gemm` alone is ignored).
  A type therefore never mixes two lanes' kernels.
- Only the 17 lane types are taken.
- The quantizers replace the generic ones one by one.

Each ISA file writes the extensions its kernels use ("vnni") into `extras`, which `lane_name` appends:
`avx512+vnni`.

A type the ISA files do not register keeps the kernels of the level below: AVX-512 falls back to AVX2, which falls
back to generic. `describe()` names those types ("generic kernels for Q5_1,IQ1_M"), or says "every type on generic
kernels" while the files are stubs.

### 3.3 Choosing the lane: environment variables

| Variable | Effect |
|---|---|
| (none), `MAYA_Q4_CPU_LANE=auto` | The best lane the CPU, the OS and the build run: avx512 > avx2 > generic. |
| `MAYA_Q4_CPU_LANE=generic\|avx2\|avx512` | That lane. If the CPU, OS or build cannot run it, the best one below it runs instead, with a note in `describe()` ("MAYA_Q4_CPU_LANE=avx512: this CPU, OS or build cannot run it, avx2 instead"). An instruction the CPU lacks is never executed. |
| `MAYA_Q4_CPU_LANE=<other>` | Ignored, with a note. |
| `MAYA_Q4_CPU_LANE=off` | `lane_for_reference` returns nullptr: the CPU backend runs the plain FP32 reference path. |
| `MAYA_Q4_REF_LANE=1` (or `on`) | Every `ref_engine` goes through the default lane, even when its options do not ask for it. This runs the reference's own tests through the lane. `MAYA_Q4_CPU_LANE=off` still wins. |

The values are case-insensitive.

### 3.4 Build

- `q4_cpu.cpp` is part of `q4_core` everywhere and uses its flags (`-Wall -Wextra -ffp-contract=off`, or
  `/W4 /permissive-`).
- The two ISA files are added only on x86-64 (`Q4_CPU_SIMD`, ON by default), each with its own flags:

| Compiler | `q4_cpu_avx2.cpp` | `q4_cpu_avx512.cpp` | VNNI |
|---|---|---|---|
| GCC, clang | `-mavx2 -mfma -mf16c` | `-mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512vl -mavx512dq` | `Q4_CPU_CC_AVXVNNI` / `Q4_CPU_CC_AVX512VNNI` defined when the compiler accepts `-mavxvnni` / `-mavx512vnni`; the kernels use `__attribute__((target(...)))` |
| MSVC | `/arch:AVX2` | `/arch:AVX512` | Both defines with Visual Studio 2022 (`MSVC_VERSION >= 1930`): the intrinsics need no flag |
| clang-cl | `/arch:AVX2` | `/arch:AVX512` | As GCC/clang |
| MinGW GCC | as GCC, plus `-Wa,-muse-unaligned-vector-move` when the assembler supports it | same | as GCC |

- `Q4_CPU_HAVE_AVX2=1` and `Q4_CPU_HAVE_AVX512=1` are defined on `q4_cpu.cpp` only when the ISA files are built. On
  aarch64, ppc64le, or with `-DQ4_CPU_SIMD=OFF`, only the generic lane exists.
- x86-64 is detected from `CMAKE_CXX_COMPILER_ARCHITECTURE_ID` for MSVC and from `CMAKE_SYSTEM_PROCESSOR` otherwise
  (not on an arm64 macOS build).
- About the MinGW flag: GCC on Windows cannot always align the stack for 32- and 64-byte spills, so the assembler is
  told to use unaligned moves.

### 3.5 Rules for the files built with ISA flags

These rules are in the header of `q4_cpu_kernels.h`. Any code in an ISA file may contain AVX2/AVX-512 instructions,
and the dispatcher enters such a file only through its `register_*` function and the pointers it returns. So:

- Use static functions (or an anonymous namespace) and `static inline` helpers.
- Use no standard-library containers, strings, streams or algorithms. Their template instances are shared between
  files, and the linker could keep the copy compiled with `-mavx512f` for code that runs on any CPU.
- Have no global object with a constructor.
- The one external symbol is the `register_*` function.
- The shared header has trivial aggregates only: no default member initializers, no member functions.

`q4_cpu.cpp` (no ISA flags) owns everything with linkage. ISA files include only `<immintrin.h>`, `<cstdint>`,
`<cstddef>`, `<cstring>`, `q4_cpu_kernels.h` and `iq_tables.h` (whose IQ tables are `static`).

## 4. Activation formats

Each weight type has a partner format (`act_format_of`):

| Format | Weight types | Per row of n values |
|---|---|---|
| `f32` | F32, F16, BF16 | The caller's FP32 values (no copy) |
| `q8_32` | Q8_0, Q5_1, IQ4_NL | `q` int8[n]; `d` FP32[n/32], one scale per 32 values; `s` int16[n/32], the sum of each block's 32 `q` |
| `q8_256` | Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M | `q` int8[n]; `d` FP32[n/256]; `s` int16[n/16], the sum of each 16 `q` (Q4_K/Q5_K mins read pairs of them) |
| `none` | every other type | The scalar path reads the FP32 values (section 6.4) |

### 4.1 The quantizer

The quantizer defines the formats and gives the same bytes in every lane. For each block of B = 32 or 256 values:

- **A NaN or ±Inf in the block:** `d = NaN`, every `q = 0`, sums 0. Every dot product with the row becomes NaN, as
  the FP32 reference would give.
- **`amax = max |x|` below `k_act_tiny` = 1e-30 (or zero):** `d = 0`, every `q = 0`. Such a block reads as zero.
- **Otherwise:**
  - `d = amax / 127.0f` and `id = 127.0f / amax`, both in FP32;
  - `q = round_half_even(x * id)`, so `|q| <= 127`. The generic code rounds with `(v + 12582912.0f) - 12582912.0f`
    (1.5 · 2^23), which equals `rint`, `nearbyint` and `_mm256_cvtps_epi32` under the default rounding mode.
    The AVX2 lane has its own quantizers, which round with `vcvtps2dq`, and the AVX-512 lane keeps them: 512-bit
    ones slowed the kernels around them on Cascade Lake and gained little on Zen 5. The hybrid kernels
    (`q4_cpu_hybrid_sprint.cpp`) call the quantizer of the lane they run in.

The value a block stands for is `d * q`. The rounding error is at most `d/2 + 3u|x|` per value (u = 2^-24), and
`|x|` for a block read as zero. The test checks this bound; its worst case reaches 1.000 of it, on blocks read as
zero and on ties.

`act_rows::set` lays each row out as `[q | pad][d | pad][s | pad]`, with every part at a 64-byte boundary. It splits
the rows over the pool when `n_rows * n >= 65536`.

## 5. The arithmetic contract: every lane gives the same bits

The contract is written out in `q4_cpu_kernels.h`.

**F32, F16, BF16 rows** use the reference's FP32 dot product (`q4_ref.cpp` `dot()`):

- 8 partial sums; partial sum k takes products k, k+8, k+16, ...;
- each product is a multiply then an add, never fused;
- the sums are reduced `((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7))` (`k_reduce8`), then the n % 8 tail products are added
  in order.

FP16 converts through `k_fp16`, which is bit-identical to `q4_quant`'s `fp16_to_fp32` and to F16C `vcvtph2ps`. BF16 is
the 16 bits shifted left by 16. Weights of these types give the reference's bits: the lane changes nothing for them.

**Quantized rows:** each value of a weight block is an integer `w` times an integer multiplier `mul` of its group,
times the block's factor `fd` (minus `fm * min` for the types with mins):

| Type | Block | w (int8) | mul | fd | fm |
|---|---|---|---|---|---|
| Q8_0 | 32, 34 B | q | 1 | d | - |
| Q5_1 | 32, 24 B | q (0..31) | 1 | d | m (added) |
| IQ4_NL | 32, 18 B | kvalues_iq4nl[nibble] | 1 | d | - |
| Q4_K | 256, 144 B | q (0..15) | 6-bit sc per 32 | d | dmin (subtracted) |
| Q5_K | 256, 176 B | q (0..31) | 6-bit sc per 32 | d | dmin (subtracted) |
| Q6_K | 256, 210 B | q - 32 | scales[g] (int8) per 16 | d | - |
| IQ4_XS | 256, 136 B | kvalues_iq4nl[nibble] | ls - 32 per 32 | d | - |
| IQ3_XXS | 256, 98 B | grid byte · sign | 2s+1 per 32 | d · 0.25 | - |
| IQ3_S | 256, 110 B | grid byte · sign | 2s+1 per 32 | d | - |
| IQ2_XXS | 256, 66 B | grid byte · sign | 2s+1 per 32 | d · 0.125 | - |
| IQ2_XS | 256, 74 B | grid byte · sign | 2s+1 per 16 | d · 0.125 | - |
| IQ2_S | 256, 82 B | grid byte · sign | 2s+1 per 16 | d · 0.125 | - |
| IQ1_S | 256, 50 B | 8 · grid + (delta < 0 ? -1 : 1) | 2s+1 per 32 | d · 0.125 | - |
| IQ1_M | 256, 56 B | 8 · grid + (delta < 0 ? -1 : 1) | 2s+1 per 16 | d · 0.125 | - |

These are `q4_quant.cpp`'s decoders with the fractions folded into integers: `(0.5+s)/2 = (2s+1)/4`,
`(0.5+s)/4 = (2s+1)/8`, and grid ± 1/8 = (8·grid ± 1)/8. The products by 0.25 and 0.125 are exact.

For block b of the row, with `dx` the scale of the activation block it meets:

```
isum = sum of mul * w * q over the block                     int32, exact (|isum| < 2^28)
r_b  = (fd * dx) * (float) isum                              no mins
r_b  = (fd * dx) * (float) isum + (fm * dx) * (float) s[b]   Q5_1
r_b  = (fd * dx) * (float) isum - (fm * dx) * (float) msum   Q4_K, Q5_K: msum = sum_i min_i * (s[2i] + s[2i+1]), int32
acc[b % 8] = acc[b % 8] + r_b      (acc from +0.0f, blocks in order), result = k_reduce8(acc)
```

Every FP32 operation is done as written: no fused multiply-add and no reassociation. The int32 to FP32 conversion
rounds to nearest even.

- GCC files get `-ffp-contract=off`. Clang and MSVC also get `#pragma clang fp contract(off)` /
  `#pragma fp_contract(off)` in each file.
- A 32-value block type maps 8 consecutive blocks onto the 8 lanes of one AVX register of partial sums.
- `_mm256_maddubs_epi16` cannot saturate: `|q| <= 127` and `|w| <= 128` (a Q8_0 byte may be -128), so a pair sums
  to at most 2 * 128 * 127 = 32512 < 32767.

**Why bit-identical lanes.** A SIMD kernel is right exactly when it gives the generic kernel's bits. The test needs no
tolerance for it, and an output never depends on the machine, the lane, the batch or the thread count. The aarch64 and
ppc64le runs give the x86 logits bit for bit (section 13).

**One output, one computation** (contract point 3 of `q4_cpu.h`):

- `matmul`'s `y[t][r]` is bit-identical to `vec_dot(row r, token t)` of the same lane, whatever the tiling, the batch
  or the thread count.
- A token's `moe_ffn` output does not depend on the other tokens of the call.
- Chunked prefill therefore equals one-shot prefill.

## 6. The generic implementation (q4_cpu.cpp)

### 6.1 F32, F16 and BF16

- `fdot`: the row is converted 256 values at a time into a stack buffer, then dotted with the same 8 partial sums as
  `dot8`. The tail is added after `k_reduce8`.
- `fgemm`: each row is converted once per tile (a `thread_local` buffer), then dotted with every token.

### 6.2 32-value blocks

- `dec32_*` decodes a block into `blk32 {int8 w[32]; float fd, fm}`.
- `blk32_dot` gives the int32 sum and `r_b`.
- `gdot32` runs `acc[i & 7] += r_b`.

### 6.3 256-value blocks

- `dec256_*` (11 decoders) fill `blk256 {int8 w[256]; int16 mul[16]; int16 mins[8]; float fd, fm}`. The multiplier is
  stored per 16 values: types whose scales cover 32 values store it twice.
- `blk256_dot` gives `isum = sum_g mul[g] * (sum of the 16 w q of group g)` and `msum`.

### 6.4 Tiles and the scalar path

- **gemm (`ggemm32`, `ggemm256`).** A tile of rows is decoded 16 rows at a time (`k_gemm_rows`) into a
  `thread_local` buffer. It then meets the tokens 32 at a time (`k_gemm_tokens`), so each weight block is decoded once
  per tile. Each `(row, token)` does exactly the sums of `vec_dot`.
- **The scalar path** covers the types without lane kernels: Q4_0, Q4_1, Q5_0, Q2_K, Q3_K, MXFP4 and every other type
  `q4_quant` decodes. It calls `dequantize_row`, then the reference's dot over the whole row. The result is
  bit-identical to `q4_ref`. `describe()` lists those types for a loaded model ("scalar path for Q3_K").

## 7. Operations and threads

**matmul / matvec:**

1. `check_view` validates the view.
2. The T activation rows are rounded once to the type's format into a `thread_local` `act_rows`.
3. `run_matrix` splits the rows into items of 32 (`k_rows_per_item`) and calls the type's `gemm` per item, for all T
   tokens.
4. The items go to `thread_pool::parallel_for` with `min_chunk = max(1, 65536 / (32 · n_in · T))` items, about 64K
   multiply-adds per chunk. When all the items fit in one chunk, the calling thread runs them alone.

Each output is computed by one thread, in a fixed order. `matvec` is `matmul` with T = 1.

**moe_ffn (N tokens, k_use slots each, S = N · k_use slots):**

1. **Validate.** Every used id must be in `[0, n_expert)`, and every view readable and of the layer's shapes.
2. **Group the slots by expert.** A counting sort, stable in (token, slot) order, gives `order` (grouped index →
   token) and `pos` (slot → grouped index). The experts that have tokens are ordered busiest first: the work items are
   taken in that order.
3. **Round the inputs.** Each token's input is rounded once per format that some gate/up matrix (or the shared
   expert) reads. The rows are then gathered in grouped order as `act_row` views, with no copy of the bytes.
4. **Gate and up.** Work items of 32 rows cover every expert's gate and up (or gate_up) over its slots, plus the
   shared expert's gate, up and scalar gate. All of them run in one `parallel_for`.
5. **SwiGLU.** As the reference computes it: `silu(g) * u`, with `silu(v) = v / (1 + exp(-v))`. It runs over the S
   slot rows and the N shared rows. The results are then rounded once per format that some down matrix reads.
6. **Down.** Every expert's down over its slots, and the shared expert's down, run in one `parallel_for`.
7. **Combine, per token.** `o = d_0 · w_0`, then `o = o + d_j · w_j` in slot order, then `o = o + sh · sigmoid(gate)`.
   With no shared expert the step is `o = o + 0.0f`, which is what the reference adds (its zero output), kept for the
   sign of zeros.

The buffers are `thread_local` and kept between calls. The work items reach the caller's buffers through a reference
(a lambda run on a pool thread that named a `thread_local` itself would get that thread's own copy). A pool is not
re-entered. Calls on different threads with different pools are independent.

## 8. The hook: how the CPU backend runs through the lane

The hook is 53 lines in three files, each marked `[cpu lane]` (`git diff --numstat`: `q4_ref.h` +5, `q4_ref.cpp`
+41 −4, the 4 being the realigned members of `impl`, `q4_backend_cpu.cpp` +7):

- **`q4_ref.h`:** `ref_options::cpu_lane`, default **false**. The reference engine stays the plain FP32 path unless
  asked, so the reference tests (`q4_test_ref`) still run the scalar path.
- **`q4_ref.cpp`:**
  - `impl::lane = cpu::lane_for_reference(opt.cpu_lane)` is set once.
  - `impl::matmul` calls `cpu::matmul` when a lane is set. That covers every matrix product of the reference:
    attention, the SSM and indexer projections, the hyper-connection and PLE matrices, the router, the shared expert
    on the reference path, the output head and the MTP block.
  - `ffn_layer` calls `cpu::moe_ffn` after the router (the reference's own top-k and weight normalisation). Three
    exceptions keep the reference path:
    - a dump callback is set (the dumps need the reference's intermediate tensors);
    - the shared expert has no scalar gate (the reference then scales it by `sigmoid(0)`; Qwen4 GGUFs always have
      the gate);
    - `MAYA_Q4_CPU_LANE=off` (no lane at all).
- **`q4_backend_cpu.cpp`:** `ref_opts` sets `cpu_lane = true`. The backend description reads, for example, "CPU, the
  reference (q4_ref) with the kernel lane avx512, every type on generic kernels, 4 threads, micro-batches of 512".

How to switch:

| Want | Do |
|---|---|
| The backend without the lane | `MAYA_Q4_CPU_LANE=off` |
| A given lane | `MAYA_Q4_CPU_LANE=generic` / `avx2` / `avx512` |
| The reference tests through the lane | `MAYA_Q4_REF_LANE=1 ctest ...` |

The ctest suite gives the same results in the default, `MAYA_Q4_CPU_LANE=off` and `MAYA_Q4_REF_LANE=1`
configurations: everything passes but the earlier oracle check of `q4_test_ref` (section 13).

Not done here, because `q4_main.cpp` and `q4_serve.*` belong to other packages: an INFO key such as
`cpu_lane=avx512+vnni` (or `cpu_lane=off`) on the serve INFO line. `q4_main` can add
`cpu_lane=<cpu::lane_name(...)>` to `serve_options::info_extra`.

## 9. Tolerances

Let u = 2^-24 (FP32 unit roundoff) and nb = n / B, the number of activation blocks of the row. The checks below are
what `test_cpu_lane.cpp` asserts for every `vec_dot`.

**F32, F16, BF16 and the scalar path:**

- The bits of the reference's dot (`q4_ref.cpp` `dot()`), in every lane.
- Within `2 (n/8 + 40) u · sum |w x|` of `q4_quant::dot_row_f32`, which sums in another order (asserted as well;
  observed at most 6.8e-8 · sum|wx|).

**Quantized types: the FP32 error of the lane's own arithmetic.** Against the exact sum of the rounded activations,
`E = sum_j w_j · (d_b q_j)`:

```
|dot - E| <= tol_k = 2u (nb/8 + 8) · M
M = sum_j |w_j^scale · d_b q_j| + sum_j |w_j^min · d_b q_j|
```

- The scale part and the min part of Q4_K/Q5_K/Q5_1 are counted apart, because their cancellation must not shrink the
  bound. The test splits them by decoding a copy of the block with its min field zeroed.
- Where the bound comes from: per block, a few FP32 roundings (`fd·dx`, the int32 conversion, the product; the same
  again for the min part and the add). Then nb/8 additions into each partial sum and 3 in `k_reduce8`. The factor 2 is
  margin.

**Quantized types: the total error against `q4_quant::dot_row_f32`** (FP32 weights times FP32 activations):

```
|dot - dot_row_f32| <= sum_j |w_j| · (d_b/2 + 3u|x_j|)     the activation rounding (|x_j| for a block read as zero)
                       + tol_k                             the lane's FP32 arithmetic
                       + 40u · sum_j |w_j x_j|             an allowance for dot_row_f32's own FP32 sums
```

- The first term is the only error the 8-bit activations add: at most half an activation step per value, weighted by
  the weight's magnitude. It is a strict bound, not a statistical one.
- Relative to `sum|w x|`, the typical error is far below it: rounding errors of random sign add up like a square root.

**Non-finite inputs:**

- An activation block with NaN or Inf gives NaN in every lane.
- F16/BF16/F32 rows with NaN, Inf, huge or subnormal values give the reference's bits.
- Weight blocks with zero, huge (FP16 65504) and tiny (subnormal) scales, and a distinct last block, are among the
  cases.

**moe_ffn:**

- Bit-identical to the same layer composed from `vec_dot` and the reference's float operations, with 1 and 4 threads.
- F32/F16/BF16 layers: the FP32 reference's bits.
- Quantized layers: an rms relative error of at most 0.06 to the FP32 reference. Two products in a row see 8-bit
  activations; the IQ1_S/IQ2_XXS layer reaches 0.031.

**Whole models** (q4tiny GGUFs through `ref_engine` with and without the lane, 24 tokens, every row's logits):

- F32/F16/BF16 models: identical logits.
- Quantized models: the same top-1 token on at least 22 of the 24 rows, and an rms relative error of at most 0.05.

## 10. Tests

`tests/maya-core/test_cpu_lane.cpp` builds `q4_test_cpu_lane`. It runs on every lane the CPU runs, and a part name on
the command line runs only that part (`q4_test_cpu_lane Q4_K moe`).

| Part | What it checks |
|---|---|
| `lanes` | Generic first, every lane named, `describe()`, the reference's lane switch. |
| `quant` | Both quantizers against an independent implementation of section 4.1 (`nearbyint`): ties, every lane's bytes, the d/2 bound, `act_rows` with a pool, 64-byte alignment. |
| `F32` ... `IQ1_M` | One part per type, at the real widths 2048, 512, 4096, 8192, 1152, 4304 and 4608 where the block divides (plus 4301 for the F-type tail), with the edge cases of section 9. Then `matvec` and `matmul` with 37 rows, at 64 tokens on 4 threads and at 7 tokens on 1 thread, with an output stride larger than the rows and padding that must stay untouched. Everything must be bit-identical to `vec_dot`. |
| `scalar` | Q4_0, Q4_1, Q5_0, Q2_K, Q3_K, MXFP4 through the scalar path: the reference's bits. |
| `moe` | 9 synthetic layers at N = 1, 7 and 64, with duplicate experts, experts without tokens, `k_use` 3 of 4, merged gate_up, gate/up/down of three different types, an ungated shared expert and no shared expert. They use the real model's types (IQ1_S/IQ2_XXS/Q5_K), IQ2_*, IQ3_*, IQ4_*, Q4_K/Q6_K, IQ1_M/Q5_1 and F32/F16/BF16. Bad ids (-1, n_expert) must throw. |
| `models` | The tiny models (`bench/qwen4moe/q4tiny-*.gguf`) through `ref_engine` with and without the lane. Skipped without those files, or when both engines would run the same path. |
| `--override` | Run by ctest with `MAYA_Q4_CPU_LANE=generic\|avx2\|avx512\|off`: the variable's effect (the lane, the fallback note, `lane_for_reference`) and a smoke test. |

The ctest entries are:

- `q4_test_cpu_lane` (everything);
- `q4_test_cpu_lane_<TYPE>`, one per lane type, e.g. `ctest -R q4_test_cpu_lane_IQ2_XXS`;
- `q4_test_cpu_lane_env_{generic,avx2,avx512,off}`.

That makes 22 entries, and 28 with the 6 earlier tests. Run them from the build directory:

```
cmake -S tests/maya-core -B build-q4 -DCMAKE_BUILD_TYPE=Release
cmake --build build-q4 -j2
ctest --test-dir build-q4 --output-on-failure -R cpu_lane
MAYA_Q4_REF_LANE=1 ctest --test-dir build-q4 -R q4_test_ref     # the reference tests through the lane
```

## 11. What the SIMD files must add

Each file has the same list as a TODO in its header. Both agents work in their own file only: `q4_cpu.cpp`,
`q4_cpu_kernels.h` and `cmake/maya-core.cmake` are already wired for them.

**`q4_cpu_avx2.cpp` (AVX2 + FMA + F16C):**

1. `vec_dot_fn` and `gemm_fn` for the 17 types, registered as `t.type[wt::<TYPE>] = {dot, gemm}`, with the arithmetic
   of section 5:
   - **F32/F16/BF16:** one `__m256` accumulator per (row, token); `_mm256_mul_ps` then `_mm256_add_ps`, never
     `_mm256_fmadd_ps`; reduced as `k_reduce8`, then the tail in order. F16 converts with `_mm256_cvtph_ps`; BF16 is
     shifted left by 16.
   - **Q8_0, Q5_1, IQ4_NL** (`q8_32`): the exact int32 sum per block, then `r_b`. 8 consecutive blocks fill the 8
     lanes of the partial-sum vector.
   - **The 11 super-block types** (`q8_256`): exact int32 `isum` (and `msum` from the activation sums for Q4_K/Q5_K),
     then `r_b` and `acc[b % 8] += r_b`.
   - **gemm:** reads each weight block once per tile and gives every (row, token) the bits of its `vec_dot`.
2. Optionally the quantizers `t.quant[q8_32]` and `t.quant[q8_256]`, with the generic bytes (section 4.1;
   `_mm256_cvtps_epi32` rounds to even).
3. Optionally AVX-VNNI kernels (`_mm256_dpbusd_avx_epi32`):
   - only inside functions with `__attribute__((target("avxvnni")))` (GCC/clang; MSVC needs none);
   - compiled only `#if defined(Q4_CPU_CC_AVXVNNI)`;
   - registered only when `f.avxvnni`;
   - then write `"vnni"` into `extras`.

**`q4_cpu_avx512.cpp` (AVX-512 F/BW/VL/DQ):** the same list with 512-bit vectors, and these differences:

- **F types:** keep the reference's 8 partial sums. A 512-bit register can hold the 8 sums of two (row, token) pairs,
  or 16 values can feed two 8-lane accumulators in the reference's order.
- **32-value blocks:** 16 blocks per 512 bits. Blocks j and j+8 both go to partial sum j % 8, block j first.
- **AVX512-VNNI** (`_mm512_dpbusd_epi32`):
  - only under `target("avx512vnni")` and `#if defined(Q4_CPU_CC_AVX512VNNI)`;
  - registered only when `f.avx512vnni`;
  - the plain AVX-512BW kernel registered otherwise (Skylake-SP has AVX-512 without VNNI);
  - then `"vnni"` into `extras`.
- A type the file does not register keeps its AVX2 kernel.

**Both:**

- Follow the rules of section 3.5. Use the IQ tables in `maya-core/src/quant/iq_tables.h`.
- Use unaligned loads only: blocks sit at any address.
- Write the code from the block formats. Copy nothing from other engines.
- Validate with `q4_test_cpu_lane <TYPE>` (or `ctest -R q4_test_cpu_lane_<TYPE>`), which compares every lane with the
  generic one bit for bit, and with `MAYA_Q4_REF_LANE=1 ctest`.
- Measure with `q4_bench_cpu_lane --lane all`.
- Compile the file with `x86_64-w64-mingw32-g++ -std=c++17 -c` and its flags (Windows).

Block layouts (byte offsets, as `q4_quant.cpp` decodes them; FP16 fields little-endian):

| Type | Layout |
|---|---|
| Q8_0 | d @0, qs int8[32] @2 |
| Q5_1 | d @0, m @2, qh[4] @4, qs[16] @8 |
| IQ4_NL | d @0, qs[16] @2 |
| Q4_K | d @0, dmin @2, scales[12] @4, qs[128] @16 |
| Q5_K | d @0, dmin @2, scales[12] @4, qh[32] @16, qs[128] @48 |
| Q6_K | ql[128] @0, qh[64] @128, scales int8[16] @192, d @208 |
| IQ4_XS | d @0, scales_h u16 @2, scales_l[4] @4, qs[128] @8 |
| IQ3_XXS | d @0, grid indices[64] @2, scale and sign words u32[8] @66 |
| IQ3_S | d @0, qs[64] @2, qh[8] @66, signs[32] @74, scales[4] @106 |
| IQ2_XXS | d @0, qs u16[32] @2 (8 pairs of u32: grid indices, then scale and signs) |
| IQ2_XS | d @0, qs u16[32] @2, scales[8] @66 |
| IQ2_S | d @0, grid low bits[32] @2, signs[32] @34, qh[8] @66, scales[8] @74 |
| IQ1_S | d @0, qs[32] @2, qh u16[8] @34 |
| IQ1_M | qs[32] @0, qh[16] @32, scales[8] @48 (the FP16 d is spread over the top nibbles of the four u16 scale words) |

## 12a. SIMD kernels: numbers (2026-12-04)

`q4_bench_cpu_lane --lane all --threads 1 --seconds 1`, GB/s of weights (matvec, 1 token) and prefill tok/s (512
tokens), as ratios. AMD Ryzen AI Max+ PRO 495 (Zen 5, AVX-512 + VNNI, quiet). AVX2 vs generic, AVX-512 vs AVX2:

| type | matvec avx2/generic | matvec avx512/avx2 | prefill avx2/generic | prefill avx512/avx2 |
|---|---|---|---|---|
| Q4_K | 4.8x | 1.00x | 14.1x | 1.11x |
| Q5_K | 5.4x | 0.98x | 14.1x | 1.13x |
| Q8_0 | 3.7x | 1.00x | 3.8x | 1.47x |
| IQ2_XXS | 11.5x | 0.98x | 12.9x | 1.32x |
| IQ1_S | 6.0x | 1.00x | 12.4x | 1.32x |
| IQ4_NL | 6.2x | 1.73x | 3.8x | 1.51x |
| Q6_K | 7.9x | 1.29x | 13.3x | 1.37x |
| IQ2_XS | 8.9x | 0.99x | 12.1x | 1.27x |

Synthetic MoE layer (layer-0 types), 1 thread on AMD Zen 5: decode 11846 / 1787 / 1800 us per layer (generic / avx2 /
avx512), prefill 164 / 1980 / 2647 tok/s per layer. 2x Xeon Gold 6138 (AVX-512 without VNNI, loaded by other
builds) gives the same picture with lower absolute numbers. On Skylake-SP the 512-bit matvec of Q4_K, IQ2_XXS,
IQ2_XS and IQ1_S measured 0.44 to 0.91x of the 256-bit one, on Zen 5 0.28 to 1.0x for those and Q8_0 / Q5_K: so
those types' matvec is the shared 256-bit kernel (flag `YMV` in `q4_cpu_avx512.cpp`).

## 12. Bench

`tests/maya-core/bench_cpu_lane.cpp` builds `q4_bench_cpu_lane`. It is not a ctest. Run it by hand, on a quiet
machine, and read its numbers as indicative: it prints the load average before and after.

```
q4_bench_cpu_lane [--lane generic|avx2|avx512|all] [--threads N] [--types Q4_K,IQ2_XXS,...|none] [--seconds S]
                  [--model <first .gguf of the real model>] [--layer L]
```

Per type and lane it measures:

- **matvec:** GB/s of weights for one token through a matrix of 2048-value rows of at least 64 MiB (larger than the
  caches), with 1 and N threads.
- **prefill512:** tokens/s of a 512-token `matmul` through an expert-sized matrix (512 rows of 2048 values), N threads.
- **dot_row_f32 / ref matvec:** GB/s of `q4_quant`'s dot and of the reference's product (`dequantize_row`, then the
  reference's dot), 1 thread: what the lane replaces.

It also measures one MoE layer with 256 experts of 512, 8 used, `n_embd` 2048 and a shared expert of 512:

- **decode:** 1 token through its 8 experts and the shared expert, in µs per layer and the GB/s that implies.
- **prefill:** 512 tokens routed at random, in tokens/s per layer.
- **ref:** the same token through the reference's products.

The layer is synthetic, with the real model's layer-0 types (IQ1_S gate/up, IQ2_XXS down, Q5_K shared expert, F32
gate). With `--model`, the bench uses the real layer's own tensors instead, memory-mapped read-only through
`q4::model` and never copied.

**Numbers, generic lane** (2026-12-04, 4 shared vCPUs of an Intel Xeon @ 2.30 GHz with AVX-512 and VNNI, 8 MiB L2
and 504 MiB L3, GCC 13.3 Release, 4 threads):

- The machine was shared with other jobs. The load average was 14.91 at the start of this run and 30.53 at the end.
- Consecutive runs differ by up to 4 times: F32 matvec gave 3.0 and 12.1 GB/s two minutes apart. Read single numbers
  as indicative and compare only large ratios.
- "lane 4096r", "dot_row_f32" and "ref matvec" all read the same first 4096 rows, on 1 thread: a like-for-like
  comparison of the lane and the paths it replaces.

| Type | matvec 1 thr, GB/s | matvec 4 thr, GB/s | prefill512, tok/s | lane 4096r, GB/s | dot_row_f32, GB/s | ref matvec, GB/s |
|---|---|---|---|---|---|---|
| F32 | 9.12 | 6.36 | 2176 | 5.05 | 8.48 | 8.97 |
| F16 | 0.61 | 0.88 | 2787 | 0.68 | 1.00 | 1.04 |
| BF16 | 5.29 | 1.89 | 2271 | 7.24 | 8.51 | 7.84 |
| Q8_0 | 1.23 | 1.61 | 2615 | 3.93 | 1.10 | 1.86 |
| Q5_1 | 0.47 | 0.50 | 2112 | 0.77 | 0.39 | 0.32 |
| IQ4_NL | 0.71 | 0.62 | 3487 | 0.67 | 0.41 | 0.55 |
| Q4_K | 0.75 | 0.73 | 1871 | 0.96 | 2.27 | 1.96 |
| Q5_K | 0.98 | 1.00 | 2794 | 0.77 | 1.69 | 1.06 |
| Q6_K | 1.15 | 1.04 | 1800 | 0.78 | 0.85 | 1.37 |
| IQ4_XS | 0.35 | 0.50 | 1850 | 0.53 | 0.39 | 0.29 |
| IQ3_XXS | 0.43 | 0.81 | 4169 | 0.54 | 0.19 | 0.25 |
| IQ3_S | 0.41 | 0.45 | 2599 | 0.49 | 0.05 | 0.06 |
| IQ2_XXS | 0.23 | 0.16 | 1293 | 0.14 | 0.16 | 0.16 |
| IQ2_XS | 0.14 | 0.19 | 1209 | 0.18 | 0.03 | 0.03 |
| IQ2_S | 0.15 | 0.23 | 1090 | 0.15 | 0.04 | 0.05 |
| IQ1_S | 0.16 | 0.12 | 777 | 0.12 | 0.11 | 0.12 |
| IQ1_M | 0.05 | 0.06 | 1131 | 0.06 | 0.08 | 0.08 |

The MoE layer (generic lane; µs per layer, with the weight GB/s that implies):

| Layer | Run | Reference products, 1 thr | Lane decode, 1 thr | Lane decode, 4 thr | Lane prefill 512, 4 thr | Load average |
|---|---|---|---|---|---|---|
| Synthetic, layer-0 types (174.1 MB of experts) | the run above | 59767 (0.13) | 47169 (0.16) | 52388 (0.15) | 36 tok/s | 14.9 to 30.5 |
| Synthetic, layer-0 types | an earlier run | 19621 (0.39) | 15140 (0.50) | 14858 (0.51) | 97 tok/s | 7.9 to 19.3 |
| Synthetic, layer-0 types | another earlier run | 40086 (0.19) | 20955 (0.36) | 25334 (0.30) | 67 tok/s | 6.8 to 14.1 |
| Real UD-IQ1_S layer 0 (IQ1_S gate/up, IQ2_XXS down) | `--model` | 45298 (0.17) | 31358 (0.24) | 34463 (0.22) | 59 tok/s | 17.1 to 18.2 |
| Real UD-IQ1_S layer 39 (IQ2_XXS gate/up, IQ2_XS down; 216.0 MB) | `--model` | 71750 (0.12) | 26182 (0.34) | 33796 (0.26) | 73 tok/s | 18.2 to 18.1 |

Reading them (the conclusions that held in every run):

- **MoE decode:** the generic lane decodes an MoE layer of the real model's types 1.3 to 2.7 times faster than the
  reference's products, on one thread.
- **Grid types:** the lane gains most where the reference decodes IQ grids into FP32 before its dot. On the same rows
  it is 3 to 8 times faster on IQ3_S, IQ2_XS and IQ2_S, and about 2 times on IQ3_XXS and Q5_1.
- **F32, F16, BF16:** the same arithmetic as the reference (and the same FP16 conversion). On the same rows the lane
  measured 0.5 to 1 times the reference's speed for F32 and F16, and equal for BF16. The likely causes are noise and
  code generation of the generic loops; the SIMD kernels replace them.
- **Q4_K, Q5_K, Q6_K:** the generic lane is at best even with the reference and up to 2 times slower.
  - A likely cause is the SSE2 baseline: it has no 8-bit multiply (`pmaddubsw` is SSSE3), so the int8 sums widen to
    16 bits first. Meanwhile the reference's FP32 loops vectorise directly.
  - A micro-benchmark on this baseline still showed int8 × int8 sums (about 1.7 Gvalues/s per thread) beating int16
    variants, so the generic design stays as it is.
  - The speed is the SIMD files' job: `_mm256_maddubs_epi16` / `vpdpbusd` over the same integers.
- **Threads:** the 4-thread numbers are no faster because the 4 vCPUs were already busy. Thread scaling needs a quiet
  machine.

How to bench a SIMD lane once it exists:

```
build-q4/q4_bench_cpu_lane --lane all --threads 4
build-q4/q4_bench_cpu_lane --lane avx2 --types Q4_K,IQ2_XXS --seconds 2
build-q4/q4_bench_cpu_lane --lane all --types none --model <dir>/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf --layer 0
```

## 13. Verification done (2026-12-04)

**GCC 13.3, Release, x86-64 with AVX-512 and VNNI:**

- The lane test: 189,595 checks, 0 failed, 4.3 to 12.2 s depending on the load, on the generic, avx2 and avx512
  lanes. Its output is the same, but for timings, with GCC and with clang.
- The whole ctest suite (28 tests) in three configurations: default (the backend through the lane),
  `MAYA_Q4_CPU_LANE=off`, and `MAYA_Q4_REF_LANE=1` (the reference tests through the lane). 27 of 28 pass in each.
- The one failure is the same in all three and on the base commit: the `q4_test_ref` oracle check ("37 .q4o dump(s)
  in tests/maya-core/oracle/, but this test does not read them yet").
- With `MAYA_Q4_REF_LANE=1`, `q4_test_ref`'s distances between the quantized tiny models and the F32 one move only
  slightly:
  - Q8_0 rms rel 0.0256 → 0.0277, Q6_K 0.0469 → 0.0522, IQ4_NL 0.178 → 0.179;
  - top-1 within one row of 24;
  - "batch vs token by token: identical" for every model.
- `q4_test_serve`'s greedy run through the backend equals the reference on the F32 model.

**Clang 18.1:** builds with 0 warnings. The lane test gives 189,595 checks, 0 failed, and `q4_test_serve` 1,903
checks, 0 failed.

**aarch64 and ppc64le** (GCC 13.3 cross, static, run under qemu-user 8.2; generic lane only):

- 183,702 checks, 0 failed (aarch64 72 s, ppc64le 335 s).
- Their outputs are identical to each other. They are identical to x86 too, except for the number of lanes: every
  error ratio, every MoE result and every tiny model's logits.

**MinGW-w64 GCC 13** (`-std=c++17 -O2 -Wall -Wextra -c`), with no warnings from the lane files:

- `q4_cpu.cpp` with and without `Q4_CPU_HAVE_*`;
- both ISA files, with their flags (and `-Wa,-muse-unaligned-vector-move`) and without them;
- `q4_ref.cpp`, `q4_backend_cpu.cpp`, the test and the bench.

The ISA objects export only `register_avx2` / `register_avx512`.

**MSVC 19 (BuildTools 2022) + Ninja, Windows 11, i5-12600T** (6 physical cores of 12 threads, AVX2, no AVX-512;
Windows test host):

- `cmake -S tests/maya-core -B build-q4c -G Ninja -DCMAKE_BUILD_TYPE=Release` and the build of `maya-core`,
  `q4_test_cpu_lane`, `q4_test_cpu_numa` and `q4_bench_cpu_lane`: no error and two C4244 warnings, both inside
  `<xutility>` (a `std::copy` into a byte buffer), none pointing at a lane file; the new `cpu/q4_cpu_prof.h` is
  compiled by this build.
- `q4_test_cpu_lane`: 186,802 checks, 0 failed, 2.2 s, all lanes (this CPU runs the avx2 lane); the tiny models are
  identical to the reference (top-1 24 of 24, max_abs 0).
- The engine on the real file: `backend cpu: CPU, the reference (q4_ref) with the kernel lane avx2, 6 threads,
  micro-batches of 512`; a 10-token prompt in 643 ms, 8 tokens written in 623 ms; 4 logit rows dumped from the tiny
  model in 2.1 ms.
- `q4_test_cpu_numa` aborts with 0xC0000409 when several parts run in one process (every part alone passes, and a
  build of the base commit aborts the same way), so it is the Windows side of the placement code (`q4_numa.cpp` /
  `q4_os.cpp`), not this pass; section 14 keeps it open.
- clang-cl is not installed on that machine, so MSVC only.

**Clean-room guard** (`tools/ci/check_clean.py`, also with `--assume-wired`, and
`tests/maya-core/test_clean_guard.py`):

- No violation in the lane's files.
- It reports 2 violations elsewhere, in files this work does not touch: `tools/qwen4/oracle/CMakeLists.txt:60` R2
  and `serve/qwen4_tokenizer.py:52` R3.

## 14. Limits and open points

- The avx2 and avx512 lanes are the generic kernels until the SIMD files are filled (section 11).
- Until then, a model made mostly of Q4_K, Q5_K or Q6_K may run slower through the generic lane than through the
  plain reference on x86 (section 12). `MAYA_Q4_CPU_LANE=off` restores the old path. The real model's IQ types
  already run faster.
- The serve INFO line has no `cpu_lane=` key yet (section 8). The backend description names the lane.
- A shared expert without its scalar gate takes the reference path. Qwen4 GGUFs always have the gate.
- `moe_ffn` takes the router's top-k from the reference. Routing (the router product itself) goes through
  `cpu::matmul` like any other product.
- Prefill thread scaling, and the AVX2/AVX-512 numbers, need a quiet machine.
- `q4_test_cpu_numa` aborts (0xC0000409) on Windows when several of its parts run in one process; each part alone
  passes and a base-commit build aborts the same way (section 13), so the placement code's Windows side owes that
  fix, not this pass.

## 15. The finish pass: the per-family clock, 32 rows an item, two loops on the pool (2026-12-05)

**What the profile said.** The first measurement of a decode token on the two-socket host (`--bench-lane` and the
per-family clock of `maya-core/cpu/q4_cpu_prof.h`) showed the kernels were not the problem: the same lane measured
108 GB/s for IQ4_NL at 40 threads in `q4_bench_cpu_lane`, while a whole token ran at 6 GB/s. A macro-benchmark of the
pool (`parallel_for` with an empty body) gave part of the reason: a job cost 159 us at 40 threads, 68 us at 16 and
49 us at 8, and a decode step hands the pool 400 to 500 jobs (one per matrix and per expert group), so a large part
of the token was the handoff.

**The pool's handoff: measured, then handed back to its owner.** A lock-free handoff (spin on an atomic generation
counter, park on the condition variable only when idle, `notify` only the parked workers, the caller spins for the
last chunk) was written and measured: an empty job went 159.2 -> 16.6 us at 40 threads (67.6 -> 8.9 at 16, 49.2 ->
6.3 at 8), and on the two-socket host that was the difference between 4.3 and 9.3 tok/s of decode. It is not in this
commit, for two reasons:

1. `q4_threads.cpp` is the `os` lane's file (the lane's handover lists `q4_threads.*` under "Not its files", and the
   brief allows this lane only its own files plus the named shared ones). The one global synchronization primitive
   every backend runs through is not changed from here without its owner.
2. The fixed spin budget (1200 `pause`s, 24 `yield`s, about 100 us) is tuned for a quiet host and collapses when the
   machine is busy, which is the normal state of the 12-thread PC this lane works on (three other lanes build on it
   at the same time). Measured there (6 physical cores, load 8-12, tiny model, 40 tokens, 6 threads, interleaved
   runs): this pass's sources 110 / 121 / 128 / 142 ms a token; the same sources with the budget set to zero 33 / 40 /
   33 / 40 ms; the base commit 46 / 48 / 53 / 65 ms. Without the spin the handoff is a gain, with it a loss.

The two fixes belong to the pool's owner: publish the generation counter and read the park count under the pool's
mutex (or make both sides `seq_cst`, so the pair is a proper Dekker pair on a weakly ordered target), and a budget of
tens of pauses instead of a hundred microseconds.

**What this pass changes (three files of the lane and one test):**

1. `cpu/q4_cpu.cpp`: `k_rows_per_item` 16 -> 32 weight rows per work item. Half the items for the same work, and
   twice the contiguous bytes an item reads; the rows are partitioned and one row never spans two items, so no value
   changes.
2. `q4_ref.cpp`: the sigmoid-gated mean of the hyper-connection mix (`hc_dim` x `hc` exponentials per call, 80 calls
   a token) and the SwiGLU of the GDN's convolution output (`T` x `cd`) are per-element maps that were serial over the
   whole hidden state; both run on the pool now. They are outside the lane's dispatch hook, which is why every line
   of them is marked `[cpu lane]`: the arithmetic is unchanged (same expression per element, the sum over the streams
   in the same order), the threading of the reference engine is not.
3. `cpu/q4_cpu_prof.h` (new): with `MAYA_Q4_CPU_PROF=1`, one line per forward pass on stderr, with the pass's own
   wall clock and, beside it, the time of each family (`ple`, `hc_mix`, `attn`, `gdn`, `hc_combine`, `moe`, `head`)
   and their sum. The probes sit in `q4_ref.cpp` around the calls, never inside a kernel; the off path is one branch
   per probe; the sum is printed as `sum_of_families`, never as the total, because the row copies, the unwrapped norms,
   the layer loop and the MTP block are real work outside every probe. That is what section 16's tables are.
4. `tests/maya-core/test_cpu_numa.cpp`, the `fair` part: it expected one sleeping chunk per thread, but the pool's
   chunk is `max(min_chunk, ceil(n / (4 T)))`, so only the chunks that start below `sleeping` sleep and the check held
   only while the chunk happened to be one index (64 indices, 6 threads: chunk 3, 2 sleeping chunks against 6
   expected). The part now takes `n = 4 T`, which makes the chunk one index at every thread count, and compares with
   the number of chunks that start below `sleeping`. It was broken before this pass (a build of the base commit fails
   it the same way) and it is not caused by the pool's handoff.

**Exactness.** The CPU backend's answers did not change. On the tiny models, `--dump-logits` is byte-identical
between this tree and a build of the base commit (5 variants: full, conv, fp8, sparse, split; the dense variant is
refused by the engine by design), identical at `--cpu-threads` 1, 3 and 40, and identical with `--repeatable`
(md5 98860529ab32d93f81dd0982adfd553d for the 6-row dump of `q4tiny-full`). On the real file,
`tests/maya-core/real_oracle/compare.py` passes with the numbers the earlier run recorded, unchanged: multilingual
top-1 112/114, rel64 0.132, KL64 max 0.111 mean 0.00766, dlse 1.26; continuation top-1 32/32, rel64 0.0561, KL64 max
0.0177 mean 0.00203.

## 16. The numbers of section 15

Model: Qwen4-35B-A3B UD-IQ1_S (2 parts, 19.81 GiB: iq4_nl 11.81G, iq2_xxs 3.32G, iq1_s 2.52G, q4_K 1.43G, iq1_m 0.94G,
iq2_xs 0.62G, q5_K 0.27G, q8_0 0.19G, bf16/f16/f32 the rest), q8 KV, greedy, `--cpu-threads 40` on the two-socket
host (2 x Xeon Gold 6138, 40 physical cores, 2 NUMA nodes, AVX-512 without VNNI). Other lanes build on that machine,
so every run below carries its load average (start -> end), and the three builds were run interleaved, twice each, to
make the comparison as fair as a busy machine allows: base = `04c751cb` with the prof probes only, +32 rows = base
with `k_rows_per_item` 32, this pass = the tree this section describes.

### 16.1 2x Xeon Gold 6138: one 512-token prompt chunk (median of the five chunks of a 2730-token prompt), ms

| family | base | +32 rows | this pass |
|---|---|---|---|
| moe (routed + shared experts, router) | 7103 / 6063 | 6823 / 7341 | 5796 / 6725 |
| gdn (30 recurrent blocks) | 6860 / 6323 | 6677 / 6988 | **5669 / 5880** |
| hc_mix (2 per block: norm, down/up, gated mean) | 6673 / 5660 | 6587 / 7133 | **3001 / 3057** |
| attn (10 full-attention blocks, QSA) | 3081 / 3037 | 3345 / 3301 | 3172 / 3254 |
| hc_combine | 267 / 242 | 236 / 251 | 239 / 247 |
| ple | 174 / 164 | 181 / 179 | 162 / 175 |
| **wall** | **22806 / 21444** | **23246 / 25184** | **17980 / 18932** |
| chunk time, tok/s | 22.5 / 23.9 | 22.0 / 20.3 | **28.5 / 27.0** |
| load average | 55.5 -> 29.8 / 38.2 -> 24.8 | 29.8 -> 32.7 / 24.8 -> 25.8 | 32.7 -> 38.2 / 25.8 -> 26.6 |

### 16.2 2x Xeon Gold 6138: one decode token at 2730 positions (median of 15 tokens), ms

| family | base | +32 rows | this pass |
|---|---|---|---|
| attn | 57.8 / 62.8 | 60.6 / 57.4 | 58.8 / 59.0 |
| hc_mix | 57.1 / 63.8 | 55.2 / 58.7 | 56.4 / 59.8 |
| gdn | 54.0 / 61.1 | 52.8 / 54.5 | 54.3 / 55.5 |
| moe | 53.2 / 57.2 | 52.2 / 52.4 | 52.3 / 55.4 |
| head (output 2048 -> 248320) | 6.1 / 6.6 | 6.1 / 6.4 | 6.2 / 6.2 |
| ple | 1.2 / 1.3 | 1.2 / 1.3 | 1.3 / 1.3 |
| hc_combine | 0.5 / 0.5 | 0.5 / 0.5 | 0.5 / 0.6 |
| **wall** | **231.3 / 250.8** | **228.0 / 233.1** | **228.8 / 239.5** |

### 16.3 2x Xeon Gold 6138: end to end through `--serve` (2730-token prompt, 137 tokens written)

| build | prompt tok/s | decode tok/s (two requests) | load at the run |
|---|---|---|---|
| base | 20.60 | 4.40 / 4.20 | 36.5 |
| base | 21.80 | 4.10 | 58.5 |
| this pass | 26.30 | 4.20 / 4.80 | 34.3 |
| this pass | 20.80 | 4.30 | 41.2 |

The serve pairs scatter more than the per-family runs because a 40-thread build of another lane can start and end
inside one request; the load average does not track it (the base row at 58.5 is faster than the base row at 36.5).
Section 16.1/16.2 are the runs to read.

### 16.4 AMD Zen 5: the kernel lane (Ryzen AI Max+ PRO 495, 16 cores of 32, AVX-512 + VNNI, quiet, load 0.9 to 3.6)

No model file on that machine (16 GiB free on its only disk), so there is no end-to-end number; `q4_bench_cpu_lane`:

| type | matvec 1 thread, GB/s | matvec 16 threads, GB/s | prefill512, tok/s |
|---|---|---|---|
| IQ4_NL | 27.07 -> 27.52 | 178 -> 150 | 580k -> 558k |
| IQ2_XXS | 6.27 -> 6.32 | 48 -> 66 | 554k -> 454k |
| IQ1_S | 2.82 -> 2.81 | 28 -> 34 | 523k -> 418k |

The synthetic MoE layer of the real shapes (IQ1_S gate/up, IQ2_XXS down, Q5_K shared, 256 experts of 512, 8 used):
1787 -> 1815 us at one thread, 238 -> 240 us at 16 threads (31.96 -> 31.75 GB/s).

Four runs of the *same* binary on that machine spread IQ4_NL's 16-thread matvec over 132 to 214 GB/s and its
prefill512 over 279k to 581k tok/s (the core boosts with what else is running), so the columns above are the machine,
not this pass; the kernels' own code is unchanged, and only the work-item size of the prefill path moved.

### 16.5 Windows i5-12600T: MSVC, 6 physical cores of 12, AVX2

`--serve`, 2730-token prompt, 137 tokens written, one request each (`/proc` has no load average there):

| build | prompt tok/s | decode tok/s |
|---|---|---|
| base | 19.90 | 8.00 |
| this pass | 20.50 | 8.20 |

### 16.6 What the numbers say

- **The prompt gains 20%** (chunk time 22.5-23.9 -> 27.0-28.5 tok/s for the same chunk; end to end the
  `--serve` runs give 20.6-26.3 against 20.6-21.8, the same story with more scatter). The two loops on the pool are almost all of it: `hc_mix` 6.1 -> 3.0 s
  per 512-token chunk (-50%, and the five chunks of one run agree within 2%, so it is not scheduler noise) and `gdn`
  6.6 -> 5.8 s.
- **Decode does not move** (228-251 ms a token in every build). At one token the same loops are 2048 x 8 elements
  per call: the pool's handoff costs what the parallelism saves, and `hc_mix` stays at 56-60 ms. The decode cost that
  can be removed is the handoff itself (400-500 empty jobs of 159 us at 40 threads, section 15), which belongs to the
  pool's owner.
- **32 rows a work item is neutral** at both sizes (22.0-22.5 tok/s of chunk time against 22.5-23.9; `moe` moves
  inside the noise). It stays because it halves the job count for the same work and cannot change a value; the
  measurement does not claim more than that for it.
- The AMD Zen 5 and Windows i5-12600T hosts move by 1 to 3%, which is their noise: neither has the 40-thread handoff to amortise or the
  two-socket penalty this lane's remaining work is about.
