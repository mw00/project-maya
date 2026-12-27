#!/usr/bin/env python3
"""Freeze consecutive raw WikiText chunks for nc-score and cold serving, without chat markup or BOS."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_tokenizer import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "text", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--chunks", type=int, default=1)
    args = parser.parse_args()
    if args.length < 2 or args.chunks < 1:
        parser.error("need at least two tokens and one chunk")

    tokenizer = Tokenizer.from_gguf(args.model)
    if tokenizer.pre not in ("tekken-num3", "tekken"):
        parser.error("expected a NemoChonk Tekken tokenizer")
    raw = args.text.read_bytes()
    ids = tokenizer.encode(raw.decode("utf-8"))
    total = args.length * args.chunks
    if len(ids) < total:
        parser.error(f"requested {total} tokens but found only {len(ids)}")
    data = "".join(" ".join(map(str, ids[i:i + args.length])) + "\n"
                   for i in range(0, total, args.length)).encode("ascii")
    with args.output.open("xb") as out:
        out.write(data)
    print(json.dumps(dict(model=str(args.model.resolve()), tokenizer=tokenizer.pre,
                          text=str(args.text.resolve()), text_sha256=hashlib.sha256(raw).hexdigest(),
                          ids_sha256=hashlib.sha256(data).hexdigest(), chunks=args.chunks, length=args.length)))


if __name__ == "__main__":
    main()
