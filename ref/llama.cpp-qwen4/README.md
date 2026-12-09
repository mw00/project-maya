# llama.cpp Qwen4 reference files (PR #33626, commit c1ba741d)

Project Maya - qwen4moe

**Reference only: nothing under src/qwen4moe includes, links or copies these files.**
They are kept here so that the qwen4moe specification (`docs/qwen4moe/SPEC.md`)
can cite upstream lines that stay fixed. They are not part of any build target,
and no Maya source file may `#include`, link against, or copy code from them.

## Provenance

| | |
|---|---|
| Source repository | https://github.com/ggml-org/llama.cpp |
| Pull request | #33626, "add qwen4" |
| Commit | `c1ba741d4b2f9f4a05b3689f21ccfd74c59e3b06` |
| Commit date | 2026-12-03 18:50:42 +0100 |
| Parent commit | `c1d3746` ("CUDA: add internal ops (#33600)") |
| Copied on | 2026-12-03, from a clean checkout of that commit |
| License | MIT, Copyright (c) 2023-2026 The ggml authors; see `LICENSE` (verbatim copy of upstream `LICENSE`) |

## Files

All files except the excerpt and the diff are byte-identical copies of the
upstream file at commit c1ba741d. "PR" marks files that the commit itself
changes; the others are unchanged by the commit but define the code paths the
Qwen4 model uses.

| File here | Upstream path | PR | Lines |
|---|---|---|---|
| `src/models/qwen4exp.cpp` | `src/models/qwen4exp.cpp` | yes | 1514 |
| `src/models/delta-net-base.cpp` | `src/models/delta-net-base.cpp` | no | 319 |
| `src/llama-memory-hybrid-idx.h` | `src/llama-memory-hybrid-idx.h` | no | 237 |
| `src/llama-memory-hybrid-idx.cpp` | `src/llama-memory-hybrid-idx.cpp` | no | 1003 |
| `conversion/qwen4exp.py` | `conversion/qwen4exp.py` | yes | 291 |
| `conversion/qwen.py` | `conversion/qwen.py` | no | 1209 |
| `models/templates/Qwen4-35B-A3B.jinja` | `models/templates/Qwen4-35B-A3B.jinja` | yes (new) | 220 |
| `common/parsers/qwen3-coder.cpp` | `common/parsers/qwen3-coder.cpp` | yes | 210 |
| `tests/test-chat.qwen4-excerpt.cpp` | excerpt of `tests/test-chat.cpp` | yes | 360 |
| `pr-33626-c1ba741d.diff` | output of `git show c1ba741d` | - | 678 |
| `LICENSE` | `LICENSE` | no | 21 |

### The test-chat excerpt

`tests/test-chat.qwen4-excerpt.cpp` holds only the Qwen4 parts of upstream
`tests/test-chat.cpp`. Its header lists the upstream line ranges. Between the
marker lines the text is verbatim. It does not compile on its own.

- Part 1, the blocks the PR adds: 2906-2975 (PEG parser cases), 8713-8718
  (generation prompts), 9678-9741 (`test_qwen4_chat_session()`), 9893
  (reasoning effort levels), 10078 (the call from `main()`). The diff adds each
  of these blocks followed by one blank line, so the diff hunks read
  2906-2976, 8713-8719, 9678-9742, 9893 and 10078.
- Part 2, the fixtures those blocks use, which the PR does not change:
  507-539, 1038-1047, 1066-1079, 1117, 1130, 1143-1144, 1164-1165,
  2419-2425, 2431-2436, 8654-8711 and 9879-9882.

### Files the PR changes that are not copied here

- `conversion/__init__.py`: maps the Hugging Face architectures
  `Qwen4Moe*` and `Qwen4*` (`ForCausalLM`, `ForConditionalGeneration`) to the
  `qwen4exp` converter.
- `gguf-py/gguf/constants.py`: adds the dense `ffn_gate`, `ffn_up` and
  `ffn_down` tensors to the `qwen4exp` tensor list.
- `src/llama-vocab.cpp`: adds the `qwen4` pre-tokenizer name (the Qwen3.5
  pre-tokenizer regex with `ignore_merges = true` and `clean_spaces = false`).
- `tools/server/server-common.cpp`: accepts `reasoning_effort` = `"off"` like
  `"none"`.

Their hunks are in `pr-33626-c1ba741d.diff`.

## How to check these copies

With a llama.cpp clone at commit c1ba741d:

    git -C <llama.cpp> show c1ba741d:src/models/qwen4exp.cpp | cmp - src/models/qwen4exp.cpp
    git -C <llama.cpp> show c1ba741d | cmp - pr-33626-c1ba741d.diff

and the same `cmp` for each file in the table above.
