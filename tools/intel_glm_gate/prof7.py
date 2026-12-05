# prof7.py <ref group> <test group> [seq,...] : KL(ref || test) and top-1 agreement by POSITION in the sequence (buckets):
# two builds that compute the same model start out equal and drift apart as the context grows (every later position
# reads what the earlier ones left in the cache); a build that computes something else differs from position 0.
import sys

import numpy as np

import cmp7 as C

ref, test = sys.argv[1], sys.argv[2]
seqs = sys.argv[3].split(",") if len(sys.argv) > 3 else C.CLASSES["all"]
B = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 1 << 30]
pos_all, kl_all, same_all = [], [], []
for s in seqs:
    a, b = C.load(ref, s), C.load(test, s)
    if a is None or b is None:
        continue
    lo = max(a[2], b[2])
    ri, rl = a[0][lo - a[2]:, :20], a[1][lo - a[2]:, :20].astype(np.float64)
    ti, tl = b[0][lo - b[2]:], b[1][lo - b[2]:].astype(np.float64)
    m = min(len(ri), len(ti))
    ri, rl, ti, tl = ri[:m], rl[:m], ti[:m], tl[:m]
    eq = ti[:, None, :] == ri[:, :, None]
    found, at = eq.any(axis=2), eq.argmax(axis=2)
    lt = np.where(found, np.take_along_axis(tl, at, axis=1), tl[:, -1:])
    p = np.exp(rl)
    k = (p * (rl - lt)).sum(axis=1)
    pr, pt = p.sum(axis=1), np.exp(lt).sum(axis=1)
    rr, rt = np.maximum(1.0 - pr, 1e-12), np.maximum(1.0 - pt, 1e-12)
    k += np.where(pr < 1.0, rr * (np.log(rr) - np.log(rt)), 0.0)
    pos_all.append(np.arange(lo, lo + m))
    kl_all.append(k)
    same_all.append(ri[:, 0] == ti[:, 0])
if not kl_all:
    sys.exit("no common sequence")
pos, kl, same = np.concatenate(pos_all), np.concatenate(kl_all), np.concatenate(same_all)
print(f"{ref} / {test}: positions | n | top-1 same % | mean KL | median KL | max KL")
for lo, hi in zip(B[:-1], B[1:]):
    w = (pos >= lo) & (pos < hi)
    if w.any():
        print(f"  {lo:5d} - {min(hi - 1, int(pos.max())):5d} | {int(w.sum()):5d} | {100.0 * same[w].mean():6.2f} | "
              f"{kl[w].mean():.6f} | {np.median(kl[w]):.6f} | {kl[w].max():.4f}")
