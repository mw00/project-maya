# pos7.py <seq> <pos> [groups...] : every run's top 3 (token id : probability) at one position of a forced sequence
import sys
from pathlib import Path
import numpy as np
import cmp7 as C
seq, pos = sys.argv[1], int(sys.argv[2])
groups = sys.argv[3:] or sorted({m + ":" + p.name[: -len(seq) - 5] for m, d in C.DIRS.items() for p in d.glob(f"*_{seq}.t64")})
for g in groups:
    x = C.load(g, seq)
    if x is None or pos < x[2] or pos - x[2] >= len(x[0]):
        continue
    i = pos - x[2]
    print(f"{g:14s} " + "  ".join(f"{x[0][i, j]}:{np.exp(x[1][i, j]):.3f}" for j in range(3)))
