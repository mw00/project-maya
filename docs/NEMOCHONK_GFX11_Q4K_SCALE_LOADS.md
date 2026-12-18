# NemoChonk on gfx11: random wrong results from byte-wise Q4_K scale loads

Found on 2026-12-18 on an RX 7900 XTX (gfx1100, wave32), building with ROCm on Ubuntu with LLVM 21 (`/usr/lib/llvm-21`).
The fix is a workaround. The root cause, whether a compiler bug or a hardware hazard, is not confirmed yet.

## Symptom

- MTP drafting with the verify window (`append(..., verify_window)` + `window_keep`) gave other tokens than plain
  decoding, starting about 17 tokens into the answer.
- A test that appends the same 3 tokens twice (`NC_WKTEST=3`) gave logits up to 0.3–0.7 apart. With `NC_GEMVN=0`
  the difference was exactly 0.
- The cause was `k_gemv_i8n` (`gemvn`, the 2–8 input GEMV used for verify steps), and only its **Q4_K** path. Its
  Q3_K path was always exact.

## How it was narrowed down

1. The same `gemvn` call was run again on the same input. It gave other results, but only for the Q4_K matrices with
   3072 outputs (n_in 1536, 4096 or 12288). These are the projections back into the hidden size.
2. The same test was run on **private** copies of x, the int8 scratch, the output **and the weights**, four times
   in a row on one stream. About 23% of the calls still differed, in 1–40 isolated output entries. The entries were
   mostly for input j = 1, and badly wrong (for example −5.82 instead of −0.73). A run that differed did not match
   the single-input `gemv1` either.
3. It was not a race with other streams: it still happened with `NC_NO_BG=1 NC_ADAPT=0`. Everything ran on one
   stream (`st_`), and none of the buffers overlap the prompt arena or the lent slots.
4. It was not `ROWS`: it happened with 1 or 2 rows a wave.
5. It was not the weight loads: loading the 16-byte Q4_K quant words with 2-byte alignment (as the Q3_K path does)
   changed nothing.
6. The kernel (`k_gemv_i8n<false, 2, 3>`) has no spills: 84 VGPRs, 34 SGPRs, no private segment, no LDS apart from
   the `ds_bpermute` shuffles.
7. The ISA reads the Q4_K scale bytes (`q4k_sm(b + 4, ...)`) with **sub-dword `global_load_d16_u8` /
   `global_load_d16_hi_u8` loads into the halves of one VGPR**.

## Fix (workaround)

In `q4k_item_i8` (`src/nemochonk/gpu/nc_kernels.cu`), the 12 scale bytes are now read as **three aligned 32-bit
words** (`b + 4` is 4-aligned) and the bytes are taken out with shifts, instead of calling `q4k_sm` with byte loads.

After the change:
- 1,144 of 1,144 checked calls repeat bit for bit.
- The 3-input append matches the plain append exactly (difference 0.0000).
- The verify window's cut (`window_keep`, keep 1/2/3) matches plain appends exactly (difference 0.0000).

## Still to check

- **Other kernels still read the Q4_K scales byte-wise.** These are `q4k_16` (around line 936 of `nc_kernels.cu`,
  `sc[jb]`, `sc[jb + 4]`) and `q4k_sm` itself, which other kernels may still call. Plain decoding has looked
  deterministic so far (the same token md5 on every run), but they may carry the same rare fault. Each should get a
  repeatability test like the one above (one call several times on private buffers), and the same word-load rewrite
  if it fails.
- **The Hy4 / Qwen4 engines' Q4_K GEMVs** (`src/qwen4moe/gpu/...`) may use the same byte-load pattern.
- **Root cause.** Build a minimal stand-alone repro: one kernel, Q4_K item dot plus byte scale loads, several inputs.
  Check whether it reproduces with another LLVM/ROCm version or at `-O1`, and whether a `s_waitcnt` or a hazard
  (`d16` loads writing half of a VGPR that a pending load or VALU op still uses) is missing in the ISA. If it
  reproduces, report it upstream (LLVM AMDGPU / ROCm).

## How to reproduce (before the fix)

Restore the `q4k_sm(b + 4, ...)` calls in `q4k_item_i8`, then run the 3-token double append:

```
NC_WKTEST=3 maya-nemochonk --model <NemoChonk Q3_K_M gguf> --ids <1000 ids> --gpu --ctx 245760
```

`NC_WKTEST` in `nc_main.cpp` is a debug mode. Before the fix, `max |diff|` is greater than 0; after the fix it is
0.0000. `NC_WKTEST=1` tests the verify window's cut the same way.
