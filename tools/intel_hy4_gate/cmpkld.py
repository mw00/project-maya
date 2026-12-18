# cmpkld.py REF TEST [REF2 TEST2 ...] : two maya-hy4 --kld-save files of the SAME base (same tokens) compared offline,
# a line a pair: positions, top-1 agreement, mean / median / p99 / max KL(ref || test) in nats over the whole vocabulary,
# the share of positions where the two tops differ while the reference's top probability is above 0.9 (a real
# disagreement, not a near tie), and both perplexities of the forced tokens.  (Each row is 16-bit log-probabilities
# from the row's min to its max - maya-hy4's own saving - so a file compared with itself gives 0 exactly.)
import struct
import sys

import numpy as np


def rows(path):
    with open(path, "rb") as f:
        if f.read(8) != b"_logits_":
            sys.exit(f"{path}: not a _logits_ file")
        nctx, nvoc, nch = struct.unpack("<iii", f.read(12))
        toks = np.frombuffer(f.read(nctx * nch * 4), dtype=np.int32).reshape(nch, nctx)
        first = nctx // 2
        nrow, nv = nctx - 1 - first, 2 * ((nvoc + 1) // 2) + 4
        for c in range(nch):
            blk = np.frombuffer(f.read(nrow * nv * 2), dtype=np.uint16).reshape(nrow, nv)
            if blk.shape[0] != nrow:
                sys.exit(f"{path}: chunk {c} cut short")
            for r in range(0, nrow, 64):   # (64 rows at a time: ~60 MB of float64 each, not a chunk's GBs)
                b = blk[r:r + 64]
                hd = b[:, :4].copy().view(np.float32)   # [scale, min] a row
                lp = hd[:, 1:2].astype(np.float64) + hd[:, 0:1].astype(np.float64) * b[:, 4:4 + nvoc]
                yield (nctx, nvoc, nch), toks[c, first + 1 + r:first + 1 + r + len(b)], lp


def compare(a, b):
    kls, same, sure, nll_a, nll_b, n = [], 0, 0, 0.0, 0.0, 0
    for (ha, ta, la), (hb, tb, lb) in zip(rows(a), rows(b)):
        if ha != hb or not np.array_equal(ta, tb):
            sys.exit(f"{a} / {b}: not the same base")
        pa = np.exp(la)
        kls.append((pa * (la - lb)).sum(1))
        ra, rb = la.argmax(1), lb.argmax(1)
        same += int((ra == rb).sum())
        sure += int(((ra != rb) & (pa.max(1) > 0.9)).sum())
        idx = np.arange(len(ta))
        nll_a -= la[idx, ta].sum()
        nll_b -= lb[idx, ta].sum()
        n += len(ta)
    k = np.sort(np.concatenate(kls))
    print(f"{a} || {b}: {n} positions, top-1 same {100.0 * same / n:.2f}%, KL mean {k.mean():.5f} median "
          f"{k[n // 2]:.5f} p99 {k[int(n * 0.99)]:.4f} max {k[-1]:.4f}, sure-disagree {100.0 * sure / n:.2f}%, "
          f"PPL {np.exp(nll_a / n):.4f} / {np.exp(nll_b / n):.4f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    for i in range(0, len(args) - 1, 2):
        compare(args[i], args[i + 1])
