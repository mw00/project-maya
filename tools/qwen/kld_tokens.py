#!/usr/bin/env python3
# Copyright (c) 2026 Project Maya contributors (MIT License).
"""Pretokenize a raw text corpus into binary int32 chunks for `maya --kld-tokens`.

Binary format (little-endian int32):
    int32 n_chunk
    int32 n_ctx
    int32 tokens[n_chunk * n_ctx]

Tokenization uses Qwen 3.8's GGUF tokenizer via `tools/strata_tokenizer.py` with
`parse_special=False` so raw corpus text is never interpreted as control literals.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys

TOOLS_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from strata_tokenizer import Tokenizer  # noqa: E402


def load_tokenizer(gguf: str | None, tokenizer_dir: str | None) -> Tokenizer:
    if gguf:
        return Tokenizer.from_gguf(gguf)
    if tokenizer_dir:
        d = pathlib.Path(tokenizer_dir)
        cfg = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
        vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        tokens = [""] * len(vocab)
        for tok, idx in vocab.items():
            tokens[idx] = tok
        merges_text = (d / "merges.txt").read_text(encoding="utf-8")
        merges = [ln for ln in merges_text.splitlines() if ln]
        tt_path = d / "token_type.json"
        token_types = json.loads(tt_path.read_text(encoding="utf-8")) if tt_path.exists() else None
        return Tokenizer(
            tokens,
            merges,
            token_types=token_types,
            pre=cfg.get("pre", "qwen35"),
            special_ids=cfg.get("special_ids"),
        )
    raise ValueError("Provide either --gguf or --tokenizer-dir")


def main() -> int:
    ap = argparse.ArgumentParser(description="Create binary int32 chunk file for `maya --kld-tokens`.")
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--gguf", help="Path to Qwen 3.8 GGUF shard 1 (metadata + tokenizer)")
    src_grp.add_argument("--tokenizer-dir", help="Path to pack/tokenizer directory")
    ap.add_argument("--corpus", required=True, help="Input raw text file (e.g. wiki.test.raw)")
    ap.add_argument("--out", required=True, help="Output binary int32 file")
    ap.add_argument("--n-ctx", type=int, default=65536, help="Tokens per chunk (default: 65536)")
    ap.add_argument("--n-chunk", type=int, default=1, help="Number of chunks (default: 1)")
    ap.add_argument("--offset", type=int, default=0, help="Starting token offset in tokenized corpus")
    ap.add_argument("--max-chars", type=int, default=0,
                    help="Optional character limit read from corpus (0 = whole file)")
    args = ap.parse_args()

    if args.n_ctx < 4 or args.n_chunk < 1 or args.offset < 0:
        print("kld_tokens.py: require --n-ctx >= 4, --n-chunk >= 1, --offset >= 0", file=sys.stderr)
        return 2

    text = pathlib.Path(args.corpus).read_text(encoding="utf-8")
    if args.max_chars > 0:
        text = text[:args.max_chars]

    tk = load_tokenizer(args.gguf, args.tokenizer_dir)
    ids = tk.encode(text, parse_special=False)

    need = args.offset + args.n_chunk * args.n_ctx
    if len(ids) < need:
        print(
            f"kld_tokens.py: corpus yielded {len(ids)} tokens, need {need} "
            f"(offset={args.offset}, n_chunk={args.n_chunk}, n_ctx={args.n_ctx})",
            file=sys.stderr,
        )
        return 2

    selected = ids[args.offset:need]
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<ii", args.n_chunk, args.n_ctx))
        f.write(struct.pack(f"<{len(selected)}i", *selected))

    print(
        f"wrote {out_path}: n_chunk={args.n_chunk} n_ctx={args.n_ctx} "
        f"total_tokens={len(selected)} corpus_tokens={len(ids)} bytes={8 + 4 * len(selected)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
