# cmp7.py [pairs file] : the relay-7 table.  Reads the reduced score dumps (<dir>/<group>_<seq>.t64: int32 k, then per
# scored position k token ids, best first, and their k log-probs) of two runs of the SAME forced token sequence and
# reports, over the positions both scored: top-1 agreement, mean / 99th-percentile / max KL(ref || test) in nats (over
# the reference's top 20 tokens plus one bucket for the rest - the engine's own MAYA_GLM_SCORE_TOPK sum), and the share
# of positions where the two tops differ AND the reference's top probability is above 0.9 (a real disagreement, not a
# near tie).  A group named j:<g> is read from jupiter_out, u:<g> from uranus_out.  tok groups hold positions 0..n-2,
# bat groups positions c..n-2 (c from seqs/list.txt).
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEQS = {}
for ln in (HERE / "seqs/list.txt").read_text().split("\n"):
    if ln.strip():
        a, n, c = ln.split()
        SEQS[a] = (int(n), int(c))
DIRS = {"j": HERE / "jupiter_out", "u": HERE / "uranus_out"}
_cache = {}


def load(group, seq):
    key = (group, seq)
    if key not in _cache:
        m, g = group.split(":")
        p = DIRS[m] / f"{g}_{seq}.t64"
        if not p.exists() or p.stat().st_size < 8:
            _cache[key] = None
        else:
            raw = np.fromfile(p, dtype=np.int32)
            k = int(raw[0])
            body = raw[1:]
            rows = body.size // (2 * k)
            body = body[: rows * 2 * k].reshape(rows, 2 * k)
            ids = body[:, :k]
            lp = body[:, k:].copy().view(np.float32)
            n, c = SEQS[seq]
            first = 0 if rows == n - 1 else c
            if rows not in (n - 1, n - 1 - c):
                # a run that was cut short: a token-path dump starts at position 0, a batched one at c
                first = 0 if "tok" in g else c
            _cache[key] = (ids, lp, first)
    return _cache[key]


CAP = {}  # sequence -> compare only positions below this (set by a pairs line's scope "all<N")


def pair(ref, test, seqs, tail_only):
    kl, same, rtop, miss = [], [], [], 0
    used = []
    for s in seqs:
        a, b = load(ref, s), load(test, s)
        if a is None or b is None:
            continue
        n, c = SEQS[s]
        lo = max(a[2], b[2], c if tail_only else 0)
        ri, rl = a[0][lo - a[2]:, :20], a[1][lo - a[2]:, :20].astype(np.float64)
        ti, tl = b[0][lo - b[2]:], b[1][lo - b[2]:].astype(np.float64)
        m = min(len(ri), len(ti))
        if s in CAP:
            m = min(m, max(0, CAP[s] - lo))
        ri, rl, ti, tl = ri[:m], rl[:m], ti[:m], tl[:m]
        eq = ti[:, None, :] == ri[:, :, None]                      # [m, 20, k]
        found = eq.any(axis=2)
        at = eq.argmax(axis=2)
        lt = np.where(found, np.take_along_axis(tl, at, axis=1), tl[:, -1:])
        miss += int((~found).sum())
        p = np.exp(rl)
        k = (p * (rl - lt)).sum(axis=1)
        pr, pt = p.sum(axis=1), np.exp(lt).sum(axis=1)
        rr, rt = np.maximum(1.0 - pr, 1e-12), np.maximum(1.0 - pt, 1e-12)
        k += np.where(pr < 1.0, rr * (np.log(rr) - np.log(rt)), 0.0)
        kl.append(k)
        same.append(ri[:, 0] == ti[:, 0])
        rtop.append(p[:, 0])
        used.append(s)
    if not kl:
        return None
    kl, same, rtop = np.concatenate(kl), np.concatenate(same), np.concatenate(rtop)
    real = (~same) & (rtop > 0.9)
    return dict(n=len(kl), top1=100.0 * same.mean(), kl=kl.mean(), p99=np.percentile(kl, 99), mx=kl.max(),
                real=100.0 * real.mean(), nreal=int(real.sum()), ndiff=int((~same).sum()), miss=miss, seqs=used)


SH = ["s_prose", "s_code", "s_list", "s_tools", "s_nonen", "s_doc"]
MD = ["m_readme", "m_code", "m_notes"]
LG = ["l_readme"]
CLASSES = {"all": SH + MD + LG, "short": SH, "2k": MD, "8k": LG}
CLASSES.update({s: [s] for s in SH + MD + LG})


def main():
    pf = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "pairs.txt"
    cls = sys.argv[2].split(",") if len(sys.argv) > 2 else ["all"]
    print("| pair (reference / test) | scope | positions | top-1 same % | mean KL | p99 KL | max KL | tops differ | "
          "real disagreements (ref top > 0.9) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for ln in pf.read_text(encoding="utf-8").split("\n"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            if ln.startswith("##"):
                print(f"| **{ln[2:].strip()}** | | | | | | | | |")
            continue
        label, ref, test, scope = [x.strip() for x in ln.split("|")]
        for cn in cls:
            r = pair(ref, test, CLASSES[cn], scope == "tail")
            if r is None:
                continue
            sc = ("tail" if scope == "tail" else "every position") + ("" if cn == "all" else f", {cn}")
            if cn == "all" and len(r["seqs"]) < 10:
                sc += f" ({len(r['seqs'])} seq)"
            print(f"| {label} | {sc} | {r['n']} | {r['top1']:.2f} | {r['kl']:.5f} | {r['p99']:.4f} | {r['mx']:.3f} | "
                  f"{r['ndiff']} | {r['nreal']} ({r['real']:.2f}%) |")


if __name__ == "__main__":
    main()
