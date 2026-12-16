# tab7.py [pairs file ...] : the compact relay-7 table - one line a pair, one cell a size class (short / 2K / 8K):
# "top-1 same % / mean KL / p99 KL / real disagreements % (positions)".  Same sums as cmp7.py.
import sys
from pathlib import Path

import cmp7 as C

files = [Path(a) for a in sys.argv[1:]] or [C.HERE / "pairs.txt"]
print("| pair (reference / test) | scope | short (6 seq) | 2K (3 seq) | 8K (1 seq) |")
print("|---|---|---|---|---|")
for pf in files:
    for ln in pf.read_text(encoding="utf-8").split("\n"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            if ln.startswith("##"):
                print(f"| **{ln[2:].strip()}** | | | | |")
            continue
        label, ref, test, scope = [x.strip() for x in ln.split("|")]
        cells, any_ = [], False
        for cn, full in (("short", 6), ("2k", 3), ("8k", 1)):
            r = C.pair(ref, test, C.CLASSES[cn], scope == "tail")
            if r is None:
                cells.append("-")
                continue
            any_ = True
            part = "" if len(r["seqs"]) == full else f", {len(r['seqs'])} seq"
            cells.append(f"{r['top1']:.1f} / {r['kl']:.3f} / {r['p99']:.1f} / {r['real']:.2f}% ({r['n']}{part})")
        if any_:
            print(f"| {label} | {'tail' if scope == 'tail' else 'every position'} | " + " | ".join(cells) + " |")
