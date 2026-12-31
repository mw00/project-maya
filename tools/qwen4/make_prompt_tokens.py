# Project Maya - qwen4moe
"""tools/qwen4/make_prompt_tokens.py - the long prompts of the prompt bench (tests/maya-core/gpu_real/q4_real_prompt.cpp).

Tokenises repository text with the engine's tokenizer (maya_app/tok) and the real Qwen4 vocabulary, and
writes the ids as little-endian int32: the file q4_real_prompt.cpp reads. The text is the repository's own (docs,
sources, tests), in a fixed order, so two runs of the bench read the same ids.

  python tools/qwen4/make_prompt_tokens.py OUT.bin [--n 16384] [--vocab PATH]
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from maya_app import tok as Q  # noqa: E402

VOCAB = ROOT / "bench" / "qwen4moe" / "real-vocab.gguf"
VOCAB_XZ = ROOT / "tests" / "maya-core" / "tokenizer" / "real-vocab.gguf.xz"

# the texts, in this order: prose, then the engine's own sources
GLOBS = ("docs/maya-core/*.md", "docs/*.md", "maya-core/*.cpp", "maya-core/*.h", "maya-core/gpu/*.h",
         "tests/maya-core/*.py", "maya_app/serve/*.py")


def vocab_path(given: str | None) -> pathlib.Path:
    if given:
        return pathlib.Path(given)
    if VOCAB.is_file():
        return VOCAB
    import lzma

    out = pathlib.Path(tempfile.mkdtemp(prefix="q4vocab-")) / "real-vocab.gguf"
    with lzma.open(VOCAB_XZ) as src, open(out, "wb") as dst:
        while block := src.read(1 << 20):
            dst.write(block)
    return out


def corpus() -> str:
    parts = []
    for g in GLOBS:
        for p in sorted(ROOT.glob(g)):
            if p.is_file() and p.stat().st_size < (1 << 20):
                parts.append(p.read_text(encoding="utf-8", errors="replace"))
    return "\n\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=16384)
    ap.add_argument("--vocab", default=None)
    a = ap.parse_args()
    tok = Q.from_gguf(vocab_path(a.vocab))
    ids = tok.encode(corpus())
    if len(ids) < a.n:
        raise SystemExit(f"only {len(ids)} tokens of repository text, {a.n} asked for")
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(struct.pack(f"<{a.n}i", *ids[: a.n]))
    print(f"{out}: {a.n} tokens, first {ids[:8]}, {len(set(ids))} distinct")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
