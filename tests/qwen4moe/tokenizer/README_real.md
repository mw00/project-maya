<!-- Project Maya - qwen4moe -->
# The real Qwen4 vocabulary: tokenizer goldens

Specification: llama.cpp PR #33626 (commit c1ba741d), MIT.

`serve/test_qwen4_tokenizer_real.py` checks `serve/qwen4_tokenizer.py` on the vocabulary of the published model
(Qwen4-35B-A3B: 248,320 tokens, 247,587 merges) against llama.cpp at c1ba741d. It checks the ids of 1,425 texts,
with special tokens parsed and not. It checks the bytes of 216 decoded id runs and the piece of each of the
248,320 ids, rendered and not. It also checks what llama.cpp's vocabulary load resolves: the special ids, the
end-of-generation set and the token attributes. The tiny goldens (`goldens.json`, from the 4,096-token test
vocabulary) stay the check that always runs in CI. These goldens add the real merges, the real special tokens and
the server's real chat prompts.

## Files

| file | what it is | in the repository |
|---|---|---|
| `tools/qwen4/make_real_vocab.py` | makes everything below (`vocab`, `check-all`, `cases`, `goldens`, `all`) | yes |
| `bench/qwen4moe/real-vocab.gguf` | the vocabulary-only GGUF: 10,947,712 bytes, sha256 `bd2ca600...5ecd7735` | no (`bench/qwen4moe/` is ignored) |
| `tests/qwen4moe/tokenizer/real-vocab.gguf.xz` | the same file, `xz -9`: 2,322,620 bytes | yes (decision D6) |
| `bench/qwen4moe/real-vocab.source.json` | where the file came from and what was checked | no |
| `tests/qwen4moe/tokenizer/real_cases.json` | the inputs: 1,425 texts in 17 categories, 216 id runs in 7 | yes |
| `tests/qwen4moe/tokenizer/real_goldens.json` | llama.cpp's answers for them | yes |
| `serve/test_qwen4_tokenizer_real.py` | the test; run by `serve/test_qwen4_tokenizer.py` too | yes |

## The vocabulary file

`make_real_vocab.py vocab` reads the start of `UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf` from
`unsloth/Qwen4-35B-A3B-GGUF` at revision `85a51187d937d87d799be9a10fa30732ee31432c`. That file is 9,752,076,384
bytes, and its key/values end at byte 10,948,108. The tool reads 12,582,912 bytes with 3 HTTP range requests and
never reads tensor data. It writes a GGUF v3 file with no tensors. Its 61 key/values are copied byte for byte from
the source: `general.*`, `qwen4exp.*` and `tokenizer.*`. It leaves out the keys that describe tensors or the split:
`general.file_type`, `general.quantization_version`, the four `quantize.imatrix.*` keys and the three `split.*` keys.
`llama-tokenize -m bench/qwen4moe/real-vocab.gguf` loads it (llama.cpp's vocab-only load reads no tensors).

Evidence that it is the real vocabulary:

- **llama.cpp's own load** (`llama-tokenize -v`): n_vocab 248320, n_merges 247587, vocab type BPE, EOS and EOT 248046
  `<|im_end|>`, PAD 248044 `<|endoftext|>`, BOS 11 `,`, LF 198, and EOG {248044, 248046, 248063, 248064, 248065}.
  It tokenizes `Hello world` to [9419, 1814].
- **Every quant agrees** (`check-all`, 302 MB of headers in 33 s): the first file of each of the 23 quants (BF16, Q8_0
  and the 21 UD-* quants) gives a byte-identical vocabulary file. The MTP file
  (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`) has identical `tokenizer.*` keys, but it lacks the 10 per-layer-embedding keys
  (`qwen4exp.ple.*`, `qwen4exp.embedding_length_per_layer_input`) and has 32 tensors.
- **Hugging Face agrees**: the Hub's API for this revision reports the same eos token, chat template, architecture
  and context length.
- **The chat template matches**: it is 11,373 characters, sha256 `50383841...72dd4e78`, byte-identical to
  `ref/llama.cpp-qwen4/models/templates/Qwen4-35B-A3B.jinja`.
- **The pinned facts hold**:
  - 248,320 tokens: 248,044 normal, 33 control (248044-248076) and 243 unused (`[PAD248077]` to `[PAD248319]`);
  - 247,587 merges, the first ones `Ġ Ġ`, `ĠĠ ĠĠ`, `i n`;
  - eos 248046 and pad 248044, and add_bos and add_eos false;
  - the pre-tokenizer is `qwen4`, and `clean_spaces` is false;
  - token texts such as 0 `!`, 279 `Ġthe`, 9419 `Hello` and 248068 `<think>`.
  - The digests of the token and merge lists are in `real-vocab.source.json`.

The model and its files are Apache-2.0 (`general.license` = `apache-2.0` in the file itself).

## Making it again

```sh
export SSL_CERT_FILE=/path/to/ca-bundle.crt   # only behind a proxy that re-signs TLS
python tools/qwen4/make_real_vocab.py vocab      # ~12 MB of range requests -> bench/qwen4moe/real-vocab.gguf
python tools/qwen4/make_real_vocab.py check-all  # optional: the headers of all 23 quants and the MTP file
python tools/qwen4/make_real_vocab.py cases      # -> real_cases.json (needs the vocabulary file)
python tools/qwen4/make_real_vocab.py goldens --jobs 3 --ids-cache /tmp/q4-ids.jsonl   # -> real_goldens.json
python -m unittest serve.test_qwen4_tokenizer_real -v
QWEN4_TOKENIZER=/other/checkout/serve/qwen4_tokenizer.py python -m unittest serve.test_qwen4_tokenizer_real -v
python serve/test_qwen4_tokenizer_real.py --bench
```

- `vocab --from FILE.gguf` reads a local GGUF instead of the Hub; any quant's first file gives the same bytes.
- `goldens` needs a llama.cpp checkout at c1ba741d with a CPU build in `build-cpu/bin` (`llama-tokenize`,
  `libllama.so`; `--llama-dir` or `LLAMA_CPP_DIR`) and a C++17 compiler (`CXX`, default g++).
- Every step is deterministic (fixed seeds). A rerun at the same commits rewrites the same files, apart from the
  timings they record.

## How the goldens were made

- **encode**: these are `llama-tokenize -m real-vocab.gguf -f TEXT --ids --no-escape --log-disable`, run once per
  text (1,425 runs).
  - With `--no-parse-special`, it ran only on the 567 texts that hold the text of a control token, the one place
    where the two modes can differ.
  - On the other texts, `tokenizer_st_partition` (src/llama-vocab.cpp) finds no token whose handling
    `parse_special` changes, so both runs make the same `llama_tokenize` call. The plain ids there are the special
    run's.
  - Each run loads the whole vocabulary again (~0.4 s of a free core). `--ids-cache` keeps the answers, so an
    interrupted run can resume.
- **The oracle**: a small libllama program in the tool, compiled by the `goldens` step. It must build without a
  warning under `-Wall -Wextra`; that was checked with g++ 13.3 and clang++ 18.1.
  - Its `llama_tokenize` must give llama-tokenize's ids on every text, in both modes, and it did. Its
    `parse_special=false` ids also equal the special run's on all 858 texts without control text.
  - It also supplies the decode answers: `llama_detokenize(remove_special=false)` on the 216 id runs, with
    `unparse_special` true and false. The runs include tokens that end or start inside a UTF-8 character, orphan
    continuation bytes, all 256 single-byte tokens, every control token and every unused token.
  - It supplies `llama_token_to_piece` of every id: the ids the cases use in full (hex), and all 248,320 ids, both
    ways, as one sha256 per block of 4,096 ids.
  - It supplies the load facts: special ids, add_bos/eos/sep, the EOG set, the control ids and the attribute of
    every id.
  - It times `llama_tokenize` on the benchmark text.
- **The texts**: the 673 texts of the tiny goldens (every category, with this vocabulary's special tokens), plus:
  - long numbers and numerals in many scripts;
  - CJK, Arabic, Hebrew, Thai and Lao, Devanagari and other Indic scripts, and 43 texts in other scripts;
  - emoji, including skin tones, ZWJ sequences, flags and keycaps;
  - code in 17 languages and formats, and whitespace runs (spaces past the 128-space token, tabs, CRLF, Unicode
    spaces);
  - every control token's text alone, doubled, inside text and cut, all of them in one text, and the unused
    tokens' texts;
  - text that touches special tokens, or looks like them;
  - Unicode edge cases (including lone surrogates, written as their raw 3-byte forms), long texts, seeded random
    strings;
  - all 97 distinct prompts in `tests/qwen4moe/chat/render_goldens.json`.

## What llama.cpp resolves on this vocabulary

- **BOS is 11 `,`**, although the file has no bos key: llama.cpp's BPE default. add_bos is false, so it is never
  added.
- **EOT is 248046 `<|im_end|>`**. The file has no eot key, so llama.cpp looks for one by text: it walks
  `token_to_id`, a `std::unordered_map` (src/llama-vocab.cpp, the loop at line 3076). Both `<|im_end|>` and
  `<|endoftext|>` are candidates, and the first one the map yields wins. With libstdc++ that is `<|im_end|>`; another
  C++ library could yield `<|endoftext|>`.
- **The EOG set** is 248044 `<|endoftext|>`, 248046 `<|im_end|>`, 248063 `<|fim_pad|>`, 248064 `<|repo_name|>` and
  248065 `<|file_sep|>`.
- **The FIM ids** are pre 248060, suf 248062, mid 248061, pad 248063, rep 248064 and sep 248065. There is no sep or
  mask token.
- **`<think>`, `</think>`, `<tool_call>`, `<tool_response>`** and the other 29 special tokens are CONTROL tokens.
  - Their text becomes the token only with parse_special.
  - They decode to nothing unless special tokens are rendered.
  - The 243 `[PAD...]` tokens are UNUSED: they decode to nothing either way, and their texts tokenize as ordinary
    text.

## Results

`python -m pytest serve/test_qwen4_tokenizer_real.py`: 15 passed (about 2 s, most of it the 0.5 s vocabulary load and
the 248,320 pieces). On every text and id run of the cases, `serve/qwen4_tokenizer.py` gives llama.cpp's answers:

- the ids of all 1,425 texts with special tokens parsed, and of the 567 texts with control text without;
- the bytes of all 216 decoded id runs, rendered and not, and the round trip of every encode golden;
- the piece of every one of the 248,320 ids, both ways (one sha256 per block of 4,096 ids);
- the load facts: special ids, add_bos/add_eos, the EOG set, the control ids and every token's attribute.

On the ~1 MiB benchmark text it encodes the same 354,317 ids (parsed) and 431,981 ids (not parsed) as
llama.cpp's `llama_tokenize`.

## The vocabulary in the repository (CI)

Decision D6: the real vocabulary goes into the repository as a vocabulary-only GGUF only if it is at most 5 MB
compressed. It is 2.32 MB with `xz -9`, so `tests/qwen4moe/tokenizer/real-vocab.gguf.xz` is committed. The test
uses `bench/qwen4moe/real-vocab.gguf` (or `QWEN4_REAL_VOCAB`) first where it exists; otherwise it decompresses the
`.xz` with Python's `lzma` into a temporary directory (0.3 s) and deletes it afterwards. `serve/test_qwen4_tokenizer.py`
imports `RealVocabTests`, so the suite CI already runs checks the real tokenizer offline. To remake it:

```sh
xz -9 -T1 -k -c bench/qwen4moe/real-vocab.gguf > tests/qwen4moe/tokenizer/real-vocab.gguf.xz
```

| file | bytes |
|---|---|
| `real-vocab.gguf` | 10,947,712 |
| `real-vocab.gguf.xz` (`xz -9`, XZ Utils 5.4.5; sha256 `dd841d4f...86778dc4`) | 2,322,620 (21.2 %) |
| `real_goldens.json` | 833,796 |
| `real_cases.json` | 272,557 |

The license allows it: the vocabulary and the template are Apache-2.0 data from the model files (Copyright 2026
Alibaba Cloud). The Apache-2.0 notice is kept: the full text is `LICENSE.qwen4` at the top of the repository, and the
file itself keeps `general.license` = `apache-2.0` and records its source (`general.repo_url`, `general.name`).
