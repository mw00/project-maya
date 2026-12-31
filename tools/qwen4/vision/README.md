<!-- Project Maya - qwen4moe -->
<!-- Specification: llama.cpp PR #33626 (commit c1ba741d), MIT -->

# tools/qwen4/vision: vision fixtures and the libmtmd oracle

Plan items 1.2b (tiny mmproj fixtures) and 1.3b (libmtmd oracle). What they produce, record by record, and the exact
settings are in tests/maya-core/vision/README.md.

| file | what |
|---|---|
| make_tiny_hf.py | tiny random HF checkpoints with the Qwen3-VL tower of a Qwen4 model, and their conversion into mmproj GGUFs with the PR's converter; `--manifest` also writes the bars of test_vision (BARS) |
| mtmd_oracle.cpp | the oracle: links libmtmd and libllama of c1ba741d, runs the tiny tower on the fixed pictures and the tiny text model on a text + picture + text prompt, writes the goldens |
| CMakeLists.txt, build.sh | standalone build of the oracle against a llama.cpp checkout (not part of Maya's build) |
| check_goldens.py | Python check of the goldens (standard library and numpy): picture generator, sizes, resized-byte hashes; writes the sources as PPM |

## Requirements

- A llama.cpp checkout at c1ba741d4b2f9f4a05b3689f21ccfd74c59e3b06 (head of PR #33626). build.sh clones it into an
  empty directory; an existing checkout is only read. Called `$LLAMA` below.
- For the conversion: a Python with the converter's requirements, torch among them, in its own virtual environment
  (`$PY` below), for example `python3 -m venv $VENV && $VENV/bin/pip install torch numpy sentencepiece protobuf
  safetensors transformers pyyaml requests tqdm` (CPU wheels from PyPI are enough).
- The tiny text model: `python3 tools/qwen4/make_tiny_gguf.py --out bench/qwen4moe --variant all --check
  tests/maya-core/tiny_manifest.json` (from the repository root).

## Fixtures (1.2b)

    $PY tools/qwen4/vision/make_tiny_hf.py --out bench/qwen4moe/hf --variant all --convert $LLAMA --python $PY \
        --gguf-out tests/maya-core/vision --manifest tests/maya-core/vision/manifest.json

writes bench/qwen4moe/hf/q4vis-tiny and bench/qwen4moe/hf/q4vis-deepstack (config.json, preprocessor_config.json,
model.safetensors; gitignored) and runs, for each,

    $PY $LLAMA/convert_hf_to_gguf.py bench/qwen4moe/hf/<variant> --mmproj --outtype f32 \
        --outfile tests/maya-core/vision/mmproj-<variant>-f32.gguf

- q4vis-tiny: no deepstack; the merger is 64 wide, the n_embd of the tiny text model q4tiny-full, so the pair runs
  end to end in llama.cpp.
- q4vis-deepstack: the same tower (same seeds, same tensors) plus deepstack mergers after blocks 1 and 2; its mmproj
  is 64 x 3 = 192 wide and llama.cpp c1ba741d refuses it with any qwen4exp model (plan 2.2c).

The converter warns that transformers does not know model_type qwen4_moe and reads config.json instead; that is
expected. `--check FILE` (instead of `--manifest`) regenerates and compares with the committed manifest (exit 4 on a
difference); regenerating anywhere gives byte-identical GGUFs.

## Oracle (1.3b)

    JOBS=3 tools/qwen4/vision/build.sh $LLAMA [$LLAMA/build-cpu] [build/qwen4-mtmd-oracle]

builds the `mtmd` and `llama-mtmd-cli` targets of the CPU build when they are missing (shared libraries,
GGML_NATIVE, an existing configuration is reused) and then the oracle. Then:

    build/qwen4-mtmd-oracle/mtmd_oracle --model bench/qwen4moe/q4tiny-full.gguf \
        --mmproj tests/maya-core/vision/mmproj-q4vis-tiny-f32.gguf \
        --refuse tests/maya-core/vision/mmproj-q4vis-deepstack-f32.gguf \
        --golden tests/maya-core/vision [--out DIR] [--threads N] [--fa] [--cases LIST] [--no-e2e] [--verbose]

`--golden` writes the committed goldens (for the e2e picture also its GELU inputs whole, for the tests' forced
mode), `--out` the full dumps (every named tensor of the tower graph, whole, for debugging; about 11 MB). `--refuse` checks that `mtmd_init_from_file` refuses the deepstack mmproj and prints
llama.cpp's message. The run takes about 30 s on 2 threads and gives the same bytes with any thread count.

The oracle uses only mtmd's public API (mtmd.h, mtmd-helper.h). The resized pixels are not in that API: the eval
callback reads the tower's input tensor `inp_raw` and inverts mtmd's normalization bit for bit (the program stops if
a value is not exactly a normalized byte).

## Checks

    python3 tools/qwen4/vision/check_goldens.py [--ppm DIR]

The Python generator makes the same source pictures as tests/maya-core/vision/q4v_pictures.h, mtmd's float32 sizing
and a double-precision smart_resize give the golden sizes, and the `.rgb` files have the golden hashes. With
`--ppm DIR` it writes the sources as PPM files for llama-mtmd-cli:

    $LLAMA/build-cpu/bin/llama-mtmd-cli -m bench/qwen4moe/q4tiny-full.gguf \
        --mmproj tests/maya-core/vision/mmproj-q4vis-tiny-f32.gguf --image DIR/nonsquare.ppm \
        -p "Describe this picture." -n 8 --temp 0 --seed 1 -t 3 -fa off -ctk f32 -ctv f32 -v

loads the pair (projector qwen3vl_merger, image_min_pixels 512, image_max_pixels 262144), encodes the picture at
96 x 48 into a 12 x 6 grid ("encode: output embedding shape [64, 72, 1]"), decodes the 72 embeddings and generates 8
tokens. With `--mmproj tests/maya-core/vision/mmproj-q4vis-deepstack-f32.gguf` it exits with status 1:

    mtmd_init_from_file: error: mismatch between text model (n_embd = 64) and mmproj (n_embd = 192)
    hint: you may be using wrong mmproj
    Failed to load vision model from tests/maya-core/vision/mmproj-q4vis-deepstack-f32.gguf
