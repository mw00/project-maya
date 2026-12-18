# diag7.py <ref group> <test group> [min ref top prob] : the positions where the two tops differ and the reference's
# top probability is above the bound: sequence, position, both tops with both sides' probabilities
import sys
import numpy as np
sys.argv, a = sys.argv[:1], sys.argv[1:]
import cmp7 as C
ref, test, lim = a[0], a[1], float(a[2]) if len(a) > 2 else 0.9
for s in C.CLASSES["all"]:
    x, y = C.load(ref, s), C.load(test, s)
    if x is None or y is None:
        continue
    lo = max(x[2], y[2])
    ri, rl, ti, tl = x[0][lo - x[2]:], x[1][lo - x[2]:], y[0][lo - y[2]:], y[1][lo - y[2]:]
    m = min(len(ri), len(ti))
    for i in range(m):
        if ri[i, 0] != ti[i, 0] and np.exp(rl[i, 0]) > lim:
            def pr(ids, lps, t):
                w = np.where(ids == t)[0]
                return "%.3f" % np.exp(lps[w[0]]) if len(w) else "<%.3f" % np.exp(lps[-1])
            print(f"{s} pos {lo + i}: ref top {ri[i, 0]} p {np.exp(rl[i, 0]):.3f} (test gives it {pr(ti[i], tl[i], ri[i, 0])}); "
                  f"test top {ti[i, 0]} p {np.exp(tl[i, 0]):.3f} (ref gives it {pr(ri[i], rl[i], ti[i, 0])})")
