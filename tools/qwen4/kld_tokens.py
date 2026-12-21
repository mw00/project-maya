#!/usr/bin/env python3
# Project Maya - qwen4moe
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Freeze consecutive plain-text chunks for a teacher-forced Qwen4 comparison.

  python tools/qwen4/kld_tokens.py --model MODEL --text corpus.txt --ctx 8192 --chunks 2 --out ids.bin
  maya-qwen4moe --model MODEL --ctx 8192 --kv f16 --kld-tokens ids.bin --kld-save base.kld
  maya-qwen4moe --model MODEL --ctx 8192 --kv q8 --kld base.kld

Use the same GPU backend and weights throughout. Save to a new file on a filesystem
supporting hard links (e.g. NTFS). The reference includes the token IDs. For each
chunk the engine saves rows ctx//2 through ctx-2, predicting the following token.
"""

import argparse
import hashlib
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "serve"))
from qwen4_tokenizer import Qwen4Tokenizer


def freeze(tokenizer, text, ctx, chunks):
    count = ctx * chunks
    if ctx < 4 or chunks < 1 or count > 1 << 26:
        raise ValueError("need ctx >= 4, chunks >= 1 and at most 2^26 tokens")
    ids = tokenizer.encode(text, parse_special=False, add_special=False)
    if len(ids) < count:
        raise ValueError(f"corpus has {len(ids)} tokens, need {count}")
    header = struct.pack("<8siii", b"_tokens_", ctx, len(tokenizer), chunks)
    return header + struct.pack(f"<{count}i", *ids[:count])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="GGUF (first shard)")
    parser.add_argument("--text", type=Path, required=True, help="UTF-8 corpus, line endings preserved")
    parser.add_argument("--ctx", type=int, required=True)
    parser.add_argument("--chunks", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        tokenizer = Qwen4Tokenizer.from_gguf(args.model)
        data = freeze(tokenizer, args.text.read_bytes().decode("utf-8"), args.ctx, args.chunks)
        with args.out.open("xb") as out:
            out.write(data)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    rows = args.chunks * (args.ctx - 1 - args.ctx // 2)
    size = len(data) + rows * (8 + 4 * ((len(tokenizer) + 1) // 2))
    print(f"{rows} predictions, {size} reference bytes, token file SHA256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
