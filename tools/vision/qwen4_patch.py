"""tools/vision/qwen4_patch.py - Qwen4-35B-A3B's "qwen4" pre-tokenizer in the pinned llama.cpp's vocabulary.

maya-vision opens the text model's GGUF vocab-only for mtmd, and Qwen4's GGUFs name their pre-tokenizer "qwen4"
(tokenizer.ggml.pre): this adds upstream llama.cpp commit 74e7f4465's ("model: qwen4", #33626) five lines to
src/llama-vocab.cpp, which read it as qwen35's split rule with ignore_merges on.  The engines build only ggml from
this tree.  The edit is anchored on the pinned source and idempotent, as glm5next_patch.py's.

    python qwen4_patch.py <llama.cpp dir>
"""
from __future__ import annotations

import pathlib
import sys

MARK = "qwen4"

QWEN35 = ('                    tokenizer_pre == "qwen35") {\n'
          '                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;\n'
          '                clean_spaces = false;\n')


def edit(path: pathlib.Path, pairs: list[tuple[str, str]], count: int | None = 1):
    s = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if new in s:
            continue                                   # already applied
        n = s.count(old)
        if n == 0 or (count is not None and n != count):
            raise SystemExit(f"qwen4 patch: {path}: anchor found {n} times:\n{old}")
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8", newline="\n")


def main():
    root = pathlib.Path(sys.argv[1])
    edit(root / "src" / "llama-vocab.cpp", [
        (QWEN35,
         QWEN35 +
         '            } else if (\n'
         '                    tokenizer_pre == "qwen4") {\n'
         '                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;\n'
         '                ignore_merges = true;\n'
         '                clean_spaces = false;\n'),
    ])
    print(f"llama.cpp at {root}: {MARK} pre-tokenizer added")


if __name__ == "__main__":
    main()
