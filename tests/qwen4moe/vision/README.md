<!-- Project Maya - qwen4moe -->
<!-- Specification: llama.cpp PR #33626 (commit c1ba741d), MIT -->

# Vision fixtures and goldens of maya-qwen4moe

Plan items 1.2b and 1.3b (docs/QWEN4MOE_PLAN.md). Qwen4 reads pictures with the unmodified Qwen3-VL vision tower
(mmproj projector `qwen3vl_merger`). This directory holds a tiny mmproj of that tower, a second one that llama.cpp
must refuse (plan 2.2c), and what libmtmd at commit c1ba741d makes of fixed pictures with them: preprocessed sizes,
resized RGB bytes, eval-callback activations, output embeddings, and one text + picture + text run on the tiny text
model. The tower's tests (tests/qwen4moe/test_vision.cpp) compare maya-qwen4moe with these files. The tools that
make them are in tools/qwen4/vision (README there).

Total size about 3.1 MB. Every file is deterministic: regenerating gives the same bytes (see the end).

## Files

| file | bytes | what |
|---|---:|---|
| mmproj-q4vis-tiny-f32.gguf | 515424 | tiny Qwen3-VL tower, F32, no deepstack; output width 64 = n_embd of q4tiny-full |
| mmproj-q4vis-deepstack-f32.gguf | 914464 | the same tower plus deepstack mergers after blocks 1 and 2; width 64 x 3 = 192, refused |
| manifest.json | 5287 | checkpoint and GGUF sha256s, tower geometry, what llama.cpp is expected to do with each; the bars of test_vision (below) |
| q4v_pictures.h | 4136 | the source pictures (C++17 header, no dependencies); none is stored |
| square.q4o, square.rgb | 51087, 12288 | case square |
| nonsquare.q4o, nonsquare.rgb | 495745, 13824 | case nonsquare (also the picture of e2e.q4o); its GELU inputs whole |
| small.q4o, small.rgb | 37567, 2304 | case small |
| large.q4o, large.rgb | 51087, 770304 | case large |
| clip.q4o, clip.f0.rgb, clip.f1.rgb, clip.f2.rgb | 81278, 3 x 4608 | case clip (3 video frames) |
| e2e.q4o | 79228 | text, picture, text on q4tiny-full: tokens, positions, logits |

`.q4o` files are Q4O1 (tests/qwen4moe/q4o.h: `q4o::read`, `record.f32()`, `.i32()`, `.i64()`). `.rgb` files are
the resized pictures exactly as the tower saw them: height x width x 3 bytes, RGB, row major, top row first, no
header (sizes in the matching `.q4o`).

## The mmproj fixtures

`tools/qwen4/vision/make_tiny_hf.py` writes two tiny random Hugging Face checkpoints (class
`Qwen4MoeForConditionalGeneration`, BF16 safetensors with the `model.visual.*` tensors, config.json with
`vision_config` and the `text_config` fields the converter reads, preprocessor_config.json) and converts them with
the PR's converter, `convert_hf_to_gguf.py <checkpoint> --mmproj --outtype f32`.

| | q4vis-tiny | q4vis-deepstack |
|---|---|---|
| blocks, width, heads, FFN | 3, 48, 2 (head 24), 112 | same tensors |
| patch, temporal patch, merge | 4, 2, 2 (8 x 8 pixels per output token) | same |
| position table | 256 = 16 x 16 | same |
| merger | post-LayerNorm (48), 4 patches side by side (192) -> 192 -> GELU -> 64 | same, plus 2 deepstack mergers (LayerNorm on 192, 192 -> 192 -> GELU -> 64) |
| GGUF keys | projection_dim 64, image_size 64, patch_size 4, embedding_length 48, feed_forward_length 112, block_count 3, head_count 2, layer_norm_epsilon 1e-6, spatial_merge_size 2, is_deepstack_layers [F, F, F], image_mean/std (below); no image_min/max_pixels | is_deepstack_layers [F, T, T] |
| mmproj width (n_mmproj_embd) | 64 | 192 |
| llama.cpp c1ba741d with q4tiny-full | loads | refused |

image_mean and image_std are the CLIP values (0.48145466, 0.4578275, 0.40821073) and (0.26862954, 0.26130258,
0.27577711), stored as F32. The
partner text model is q4tiny-full (bench/qwen4moe/q4tiny-full.gguf from tools/qwen4/make_tiny_gguf.py; n_embd 64,
`<|vision_start|>` 565, `<|vision_end|>` 566, `<|image_pad|>` 568, which is also its ple.image_token_id).

The refusal (plan 2.2c), from `mtmd_init_from_file` (llama-mtmd-cli prints the same and exits 1):

    mtmd_init_from_file: error: mismatch between text model (n_embd = 64) and mmproj (n_embd = 192)
    hint: you may be using wrong mmproj

## The pictures

`q4v_pictures.h` makes them (`q4v::make_picture(key, w, h)`, `q4v::cases()`); its comment gives the formula, and
`tools/qwen4/vision/check_goldens.py` makes the same bytes in Python. Each golden stores the FNV-1a-64 of its
sources (`q4v::fnv1a64`), so a test can check its own copy first.

| case | key | source | resized (nx x ny) | token grid | tokens | patches | positions | why |
|---|---|---|---|---|---:|---:|---:|---|
| square | 1 | 62 x 62 | 64 x 64 | 8 x 8 | 64 | 256 | 8 | the 16 x 16 patch grid of the position table: no interpolation |
| nonsquare | 2 | 100 x 52 | 96 x 48 | 12 x 6 | 72 | 288 | 12 | both edges round half to even (12.5 -> 12, 6.5 -> 6) |
| small | 3 | 10 x 7 | 32 x 24 | 4 x 3 | 12 | 48 | 4 | below the minimum of 8 tokens: scaled up |
| large | 4 | 600 x 520 | 544 x 472 | 68 x 59 | 4012 | 16048 | 68 | above the maximum of 4096 tokens: scaled down |
| clip | 10, 11, 12 | 3 frames of 50 x 30 | 48 x 32 per frame | 6 x 4 per chunk | 24 + 24 | 96 per chunk | 6 per chunk | video: frames 0+1 make one chunk, frame 2 one alone |

How libmtmd c1ba741d gets there (the tower must do the same):

- Still pictures: `calc_size_preserved_ratio` in float32 with align 8 (patch 4 x merge 2): each edge rounded to a
  multiple of 8 with round half to even (`nearbyint`), at least 8; if the area is above max_pixels = 4096 x 64 =
  262144, beta = sqrt(h * w / max_pixels) and each edge becomes floor(edge / beta / 8) * 8 (at least 8); if below
  min_pixels = 8 x 64 = 512, beta = sqrt(min_pixels / (h * w)) and each edge becomes ceil(edge * beta / 8) * 8. The
  limits are the Qwen3-VL defaults (8 to 4096 tokens): the Qwen4 mmproj has no clip.vision.image_min/max_pixels.
  A Python smart_resize in double precision with round() gives the same sizes for all four cases.
- Video frames (bitmaps marked `mtmd_bitmap_set_is_video` and `_set_mergeable`): only snapped to the grid,
  max(8, nearbyint(edge / 8) * 8), no token limits. `mtmd_get_video_config(50, 30, 3 frames, 2 fps)` answers
  template QWEN3VL (3), fps 2, 3 frames, 48 x 32 (stored in clip.q4o).
- Resize: Pillow-compatible bicubic (fixed point), no padding. Pillow 13.0.0's `Image.resize(size, BICUBIC)` of the
  same sources gives exactly the bytes of all seven `.rgb` files (812544 bytes, none differs). To repeat that check:

      python3 tools/qwen4/vision/check_goldens.py --ppm /tmp/q4v_ppm
      python3 -c "import sys, numpy as np; from PIL import Image; d, g = sys.argv[1:3]; \
      a = np.asarray(Image.open(d + '/nonsquare.ppm').resize((96, 48), Image.BICUBIC)); \
      print((a != np.fromfile(g + '/nonsquare.rgb', np.uint8).reshape(48, 96, 3)).sum(), 'bytes differ')" \
      /tmp/q4v_ppm tests/qwen4moe/vision

- Normalization, in float32: v = ((float) u / 255.0f - mean[c]) / std[c]. The oracle reads the tower's input
  (`inp_raw`, planar [frame][channel][y][x]) and maps every float back to its byte bit for bit; that is how the
  `.rgb` files are made, since the public API does not return resized pixels.

## Settings of the oracle run

tools/qwen4/vision/mtmd_oracle.cpp, linked to libmtmd and libllama of c1ba741d (CPU build, GGML_NATIVE, AVX-512
machine), through the public mtmd API: `use_gpu` false, `n_threads` 2, `flash_attn_type` DISABLED, `warmup` false,
`image_min_tokens` / `image_max_tokens` -1 (from the mmproj), the default media marker. Text model: CPU, no weight
repacking, n_ctx 256, n_batch = n_ubatch = 128, F32 K and V, flash attention off, LLAMA_ATTN_ROT_DISABLE=1.

Every image chunk is encoded twice, once with the eval callback asking for no tensor (the graph runs in one piece)
and once collecting; the oracle fails unless both give the same embedding bytes. Runs with 1, 2 and 3 threads give
byte-identical files. With flash attention on (K and V cast to F16) the embeddings move by up to 1.0e-3 (largest
|value| 3.8) and the e2e logits after the picture by up to 1.4e-3; the goldens are with it off.

## Records of `<case>.q4o`

A case is a list of mtmd chunks: text chunks (the `<|vision_start|>` / `<|vision_end|>` around each picture) and
image chunks. Image chunk k has the prefix `chunk<k>.` (k = 0 for a still picture; 0 and 1 for the clip).

| record | dtype, dims | content |
|---|---|---|
| src_size | i32 [2] | source width, height |
| n_frames | i32 [] | 1, or 3 for the clip |
| src_fnv1a64 | i64 [n_frames] | FNV-1a-64 of each source picture (the uint64 value in an i64) |
| video_config, video_config_fps | i32 [4], f32 [] | clip only: template, n_frames, frame width, height; fps |
| text<i> | i32 [n] | token ids of chunk i when it is text: 565, or 566 565 between two clip chunks, 566 at the end |
| chunks | i32 [n_chunks, 2] | per mtmd chunk: type (0 text, 1 image) and token count |
| n_image_chunks | i32 [] | 1, or 2 for the clip |
| chunk<k>.frames | i32 [1 or 2] | source frames in the chunk (clip chunk 0: 0, 1) |
| chunk<k>.size | i32 [2] | preprocessed size nx, ny in pixels |
| chunk<k>.grid | i32 [2] | token grid gx = nx / 8, gy = ny / 8 |
| chunk<k>.n_tokens, chunk<k>.n_pos | i32 [] | gx * gy output tokens; max(gx, gy) decoder positions |
| chunk<k>.rgb_fnv1a64 | i64 [frames] | FNV-1a-64 of each resized frame (the `.rgb` file) |
| chunk<k>.embd_rows | i32 [r] | output tokens stored in embd: all of them, except for large: 0, 64, 128, ..., 3968, 4011 |
| chunk<k>.embd | f32 [r, 64] | `mtmd_get_output_embd` at those tokens |
| chunk<k>.embd_stats | f32 [3] | over all n_tokens x 64 values: mean, mean of absolute values, largest absolute value |
| chunk<k>.probe_patches | i32 [3] | patch rows of the activations: 0, 4 * (n_tokens / 2) + 1, n_patches - 1 |
| chunk<k>.probe_tokens | i32 [3] | token rows of the merger activations: 0, n_tokens / 2, n_tokens - 1 |
| chunk<k>.act.<name> | f32 [3, ...] | eval-callback tensor `<name>` at the probe rows (below) |
| chunk<k>.gelu_in.<name> | f32 [rows, n] | nonsquare only (the picture of e2e.q4o): the GELU inputs whole, every row: `ffn_up_b-0` to `ffn_up_b-2` [288, 112] and the merger's `ffn_up_b` [72, 192] (110592 values); the forced mode of the tests (below) |

Rows: patches are in the tower's order, 2 x 2 blocks of the patch grid one after the other in raster order of the
token grid (patch (px, py) is row ((py / 2) * (npx / 2) + px / 2) * 4 + (py % 2) * 2 + px % 2), so patches 4t to 4t + 3
make output token t, and token t is grid cell (t % gx, t / gx). The middle probe patch belongs to the middle probe
token. Activations are stored with ggml's dims reversed, outermost (the row) first.

The activations (names as the eval callback sees them at c1ba741d; `-<l>` is the block, 0 to 2):

| name | dims | after |
|---|---|---|
| patch_bias | [3, 48] | the two 4 x 4 convolutions (kernel 0 on frame 0, kernel 1 on frame 1; a still picture or a lone frame goes through both), reordered to 2 x 2 blocks, plus the patch bias |
| inp_pos_emb | [3, 48] | plus the position table (bilinear with align corners to the patch grid when it is not 16 x 16) |
| ln1-l | [3, 48] | LayerNorm (eps 1e-6) with weight and bias |
| Vcur-l | [3, 2, 24] | the V part of W_qkv x + b_qkv, per head (Q, K, V are 48-wide slices in that order) |
| Qcur_rope-l, Kcur_rope-l | [3, 2, 24] | Q and K after M-RoPE (ggml_rope_multi, vision mode, 12 rotated dims, sections 6 6 6 6, base 10000; patch positions (y, x, y, x)) |
| kqv_out-l | [3, 48] | attention over all patches (no mask), heads concatenated |
| attn_out-l | [3, 48] | output projection with bias |
| ffn_inp-l | [3, 48] | plus the block input |
| ffn_inp_normed-l | [3, 48] | second LayerNorm |
| ffn_up_b-l | [3, 112] | up projection with bias |
| ffn_gelu-l | [3, 112] | GELU |
| ffn_out-l | [3, 48] | down projection with bias |
| layer_out-l | [3, 48] | plus ffn_inp-l |
| norm_b-3 | [3, 48] | post-LayerNorm |
| ffn_up_b | [3, 192] | merger: 4 patches of a token side by side (192), times mm.0 plus bias |
| ffn_gelu | [3, 192] | merger GELU; the output is mm.2 times this plus bias (= embd) |

Numerical notes for comparisons:
- llama.cpp's CPU GELU (tanh form) is a table: the input is rounded to F16 and the F16 result of the F16 input is
  returned (inputs at or below -10 give 0, at or above 10 give x). The `ffn_gelu` records show it (values on the F16
  grid). A tower with an exact float GELU differs there by up to about 1e-3 relative.
- The table is computed by ggml_cpu_init with ggml_gelu_f32, and the build decides one entry: the CPU backend is
  compiled with -O3 for the machine (GGML_NATIVE), where GCC and clang fuse `1 + a x^2` into one multiply-add, and
  that gives -0.0455017 (-1491 / 32768) at x = -1.9990234375 where a build without the contraction gives -0.0454712.
  Every other entry is the same. The goldens are from such an FMA build; all 37376 entries for F16 inputs in
  (-10, 10) of its libggml-cpu were checked once against maya-qwen4moe's table, and test_vision checks every probed
  (ffn_up_b, ffn_gelu) pair and that entry.
- Nothing else in the tower is quantized: weights and activations are F32 on this path; matrix products accumulate
  in float in an order the goldens do not pin down, so compare with a tolerance, not bit for bit (except the sizes,
  the `.rgb` bytes, the grids and the token ids).
- A GELU input that lies within that float noise of an F16 rounding boundary can round to the neighbouring F16 value
  in another implementation, and the output then steps by one F16 ulp (about 2^-10 relative); later activations and
  the embeddings carry the step. That is most of a faithful tower's difference from these goldens (about 2e-4
  relative in the embeddings, 4e-4 in the e2e logits after the picture). The `chunk0.gelu_in.*` records of
  nonsquare.q4o let a test replay libmtmd's rounding: it takes libmtmd's input wherever the two inputs give
  different table entries, after checking that every input agrees within float noise (the forced mode, as plan
  section 5 continues with the oracle's selection at a QSA near-tie). The tower then matches to about 3e-7.

The full dumps (every named tensor whole, including the duplicated `norm_w-l#0`/`#1`, `Qcur-l`, `Kcur-l`,
`ffn_up-l`, `ffn_down-l`, `norm_w-3`, the merger's `ffn_up`/`ffn_down`, the input planes and all embeddings) are
not committed; `mtmd_oracle --out DIR` writes them as `<case>.full.q4o` (cases up to 4096 patches, about 11 MB).

## Records of `e2e.q4o`

The prompt `<|im_start|>user\nLook: <__media__> What is it?<|im_end|>\n<|im_start|>assistant\n` with the
nonsquare picture, through `mtmd_tokenize` (add_special false, parse_special true): 3 chunks. Text chunks are decoded
with llama_batch_ext token entries; the picture with `mtmd_helper_decode_image_chunk` (one batch of 72), whose
post-decode callback gives the positions.

| record | dtype, dims | content |
|---|---|---|
| tokens0, pos0 | i32 [11] | 557 84 326 198 43 78 78 74 25 220 565 at positions 0..10 |
| logits0_last | f32 [640] | logits at the last of them (`<|vision_start|>`) |
| image_n_tokens, image_n_pos, image_pos0 | i32 [] | 72, 12, 11 |
| image_pos | i32 [4, 72] | positions of the picture's tokens, section-major t, y, x, z: token i has (11, 11 + i / 12, 11 + i % 12, 0) |
| image_embd | f32 [72, 64] | the embeddings decoded (bit-equal to nonsquare.q4o chunk0.embd) |
| tokens2, pos2 | i32 [14] | 566 415 71 439 373 303 30 558 198 557 289 395 443 198 at positions 23..36 |
| logits2 | f32 [14, 640] | logits at every one of them |
| gen_tokens, gen_pos | i32 [8] | greedy continuation 310 126 623 455 327 352 181 212 at positions 37..44 |
| gen_logits | f32 [8, 640] | logits after each of those tokens |
| n_ctx, n_batch, flash_attn | i32 [] | 256, 128, 0 |

A text token at position p goes to the model as (p, p, p, 0) in the four M-RoPE sections (llama-batch.cpp); the text
after a picture continues at pos0 + max(gx, gy). For the PLE n-gram window llama.cpp stands in the image token id
568 (q4tiny-full's ple.image_token_id) for every picture position.

## Bars (`bars` of manifest.json)

tests/qwen4moe/test_vision.cpp reads its bars from manifest.json (plan section 5: the manifest holds every number,
each set by a measured run). A relative error is max |ours - libmtmd's| / max |libmtmd's| over one record or the
rows compared; `measured` is the worst value of the run that set the bar.

| bar | value | measured | compared |
|---|---:|---:|---|
| act_early | 1e-5 | 4.5e-7 | probed activations before the first GELU, every case |
| act | 1e-3 | 3.9e-4 | probed activations from the first GELU on, every case |
| embd | 1e-3 | 1.8e-4 | output embeddings, every case |
| gelu_input | 1e-5 | 2.2e-7 | forced mode: every GELU input of nonsquare against `chunk0.gelu_in.*` |
| forced | 1e-5 | 2.9e-7 | forced mode: probed activations and embeddings of nonsquare |
| logits | 1e-4 | 2.8e-6 | e2e logits with libmtmd's rows and with the tower's forced rows |
| logits_tower | 1e-3 | 3.8e-4 | e2e logits after the picture with the tower's own rows |
| top1_margin | 1e-3 | 8.3e-3 | top-1 must agree where libmtmd's top-1 / top-2 margin is above the bar (measured: the smallest margin) |

Exact, without a bar: the sizes and grids, the `.rgb` bytes, the positions, the GELU table at the probed pairs.

## Regenerating

From the repository root, with a llama.cpp checkout at c1ba741d (`LLAMA`), a Python with the converter's
requirements and torch (`PY`, its own virtual environment) and scratch directories of your choice:

    # 1. the tiny text model (if bench/qwen4moe has none) and the mmproj fixtures, then check them
    python3 tools/qwen4/make_tiny_gguf.py --out bench/qwen4moe --variant all --check tests/qwen4moe/tiny_manifest.json
    $PY tools/qwen4/vision/make_tiny_hf.py --out bench/qwen4moe/hf --variant all --convert $LLAMA --python $PY \
        --gguf-out tests/qwen4moe/vision --manifest tests/qwen4moe/vision/manifest.json
    $PY tools/qwen4/vision/make_tiny_hf.py --out /tmp/q4v_hf --variant all --convert $LLAMA --python $PY \
        --gguf-out /tmp/q4v_gguf --check tests/qwen4moe/vision/manifest.json

    # 2. the oracle (builds the mtmd and llama-mtmd-cli targets of $LLAMA/build-cpu when missing), then the goldens
    JOBS=3 tools/qwen4/vision/build.sh $LLAMA $LLAMA/build-cpu build/qwen4-mtmd-oracle
    build/qwen4-mtmd-oracle/mtmd_oracle --model bench/qwen4moe/q4tiny-full.gguf \
        --mmproj tests/qwen4moe/vision/mmproj-q4vis-tiny-f32.gguf \
        --refuse tests/qwen4moe/vision/mmproj-q4vis-deepstack-f32.gguf --golden tests/qwen4moe/vision

    # 3. checks from Python (standard library and numpy)
    python3 tools/qwen4/vision/check_goldens.py

Step 1 takes about 10 s, step 2 about 30 s on 2 threads (the large case is most of it). Both give the same bytes as
the committed files (sha256s of the GGUFs in manifest.json).
