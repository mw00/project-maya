# acc7.py [class,...] : every run against the TEXT itself - over the batched runs' scored tails (positions c..n-2):
# how often the run's top token is the sequence's real next token, and the mean negative log-probability it gives
# the real next token (a token outside the run's top 64 counts with the 64th's log-prob: a lower bound; their count
# is shown).  A path that computes a worse model shows here, whatever it is compared with.
import sys
import numpy as np
import cmp7 as C
classes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["short", "2k", "8k"]
groups = sorted({m + ":" + p.name.split("_")[0] for m, d in C.DIRS.items() for p in d.glob("*.t64")})
print("| run | " + " | ".join(f"{c}: positions | top-1 = text % | nll (outside top 64)" for c in classes) + " |")
print("|---|" + "---|---|---|" * len(classes))
for g in groups:
    cells = []
    for cn in classes:
        hit, nll, out, n = 0, 0.0, 0, 0
        for s in C.CLASSES[cn]:
            x = C.load(g, s)
            if x is None:
                continue
            ids = [int(v) for v in (C.HERE / f"seqs/{s}.ids").read_text().split(",")]
            nn, c = C.SEQS[s]
            for pos in range(c, nn - 1):
                i = pos - x[2]
                if i < 0 or i >= len(x[0]):
                    continue
                w = np.where(x[0][i] == ids[pos + 1])[0]
                hit += int(x[0][i, 0] == ids[pos + 1])
                nll -= float(x[1][i, w[0]]) if len(w) else float(x[1][i, -1])
                out += 0 if len(w) else 1
                n += 1
        cells.append(f"{n} | {100.0 * hit / n:.1f} | {nll / n:.3f} ({out})" if n else "- | - | -")
    print(f"| {g} | " + " | ".join(cells) + " |")
