#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Build or check the NemoChonk draft head's token list (MAYA_NC_MTP_DRAFT_VOCAB_FILE, data/draft-vocab-nemochonk.bin).

The list is int32 token ids, the most likely first: the control tokens, then the tokens of the given text by
frequency (every --set's frequencies sum to one and are added with the set's weight, so a small set of tool calls
counts as much as its weight says), then nothing: the engine fills a longer request with the token ids in order.
Build it from public text only; a list is a ranking of the vocabulary, it carries no text.

    python3 tools/nemochonk/draft_vocab_build.py --tokenizer <dir> --out data/draft-vocab-nemochonk.bin \
        --set 1.5:code.txt --set 1:prose.txt --set 0.5:toolcalls.txt
    python3 tools/nemochonk/draft_vocab_build.py --tokenizer <dir> --check data/draft-vocab-nemochonk.bin held_out.txt

<dir> is what tools/nemochonk_extract_tokenizer.py writes from the model's GGUF.  --check prints the share of each
file's tokens that the first 8K, 16K, 32K, 64K ... entries hold.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from array import array
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import strata_tokenizer as ST  # noqa: E402

SIZES = (8192, 16384, 32768, 49152, 65536, 98304, 131072)
_tok = None


def _init(tok_dir: str) -> None:
    global _tok
    _tok = ST.Tokenizer.from_dir(tok_dir)


def _count(chunk: str) -> Counter:
    return Counter(_tok.encode(chunk))


def chunks(text: str, n: int = 150_000):
    i = 0
    while i < len(text):
        j = min(len(text), i + n)
        if j < len(text):
            k = text.rfind("\n", i, j)
            if k > i:
                j = k + 1
        yield text[i:j]
        i = j


def counts(pool, path: str) -> Counter:
    total: Counter = Counter()
    for c in pool.imap_unordered(_count, chunks(pathlib.Path(path).read_text(encoding="utf-8")), chunksize=2):
        total.update(c)
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="the tokenizer directory (vocab.json, merges.txt, ...)")
    ap.add_argument("--set", action="append", default=[], metavar="WEIGHT:FILE", help="a text file and its weight")
    ap.add_argument("--out", help="the list to write")
    ap.add_argument("--entries", type=int, default=131072, help="entries written at most (131072)")
    ap.add_argument("--check", help="a list to measure instead: the positional files are held-out text")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("text", nargs="*")
    a = ap.parse_args()
    vocab = json.loads((pathlib.Path(a.tokenizer) / "vocab.json").read_text(encoding="utf-8"))
    with Pool(a.jobs, initializer=_init, initargs=(a.tokenizer,)) as pool:
        if a.check:
            ids = array("i", pathlib.Path(a.check).read_bytes())
            rank = {t: r for r, t in reversed(list(enumerate(ids)))}
            for path in a.text:
                c = counts(pool, path)
                n = sum(c.values()) or 1
                row = "  ".join(f"{k // 1024}K {100 * sum(v for t, v in c.items() if rank.get(t, k) < k) / n:6.2f}"
                                for k in SIZES if k <= len(ids))
                print(f"{pathlib.Path(path).name:20s} {n:9d} tokens  {row}")
            return 0
        if not a.out or not a.set:
            ap.error("--out and at least one --set, or --check")
        score: dict[int, float] = {}
        for spec in a.set:
            w, _, path = spec.partition(":")
            c = counts(pool, path)
            n = sum(c.values()) or 1
            for t, v in c.items():
                score[t] = score.get(t, 0.0) + float(w) * v / n
            print(f"{path}: {n} tokens, {len(c)} distinct")
    # the control tokens first (the named ones below the byte tokens: [INST], [TOOL_CALLS], [THINK], ...)
    ctrl = sorted(i for t, i in vocab.items() if i < 1000 and not t.startswith("<SPECIAL_"))
    have = set(ctrl)
    ids = ctrl + [t for t in sorted(score, key=lambda t: (-score[t], t)) if t not in have]
    ids = ids[: a.entries]
    pathlib.Path(a.out).write_bytes(array("i", ids).tobytes())
    print(f"wrote {a.out}: {len(ids)} ids ({len(ctrl)} control tokens, {len(score)} tokens seen in the text)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
