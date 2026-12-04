#!/usr/bin/env python3
"""q4_drift.py - reproduce the owner's quant-vs-BF16 drift numbers of a Qwen4-35B-A3B tier with the Strata engine (lane Q4-REF).

The golden (phaseA-tests/qwen4/evals/golden_qwen4_drift_ref.npz) holds, for 36 probes p00..p35, the BF16 model's teacher-forced numbers:
  pNN_full_ids      int32 [L+160]   prompt + 160 continuation tokens, already tokenised (no tokenizer needed)
  pNN_cont_offset   int32 [1]       = L-1: logits row j is the position cont_offset+j and predicts full_ids[cont_offset+j+1], j = 0..159
  pNN_top128_idx    int32 [160,128] BF16 top-128 token ids (descending)
  pNN_top128_lp     float16 [160,128] their log-probs
  pNN_tail_prob     float32 [160]   probability mass outside the top-128 (1e-12 where it rounds to zero)
  pNN_last_R39      float16 [4,2048] the 4 hyper-connection streams after layer 39 at the last position
The engine side: teacher-force full_ids through the quantised tier (ONE prefill pass of all of full_ids, as the reference did; a decode-step teacher
force is allowed too, say so in the log) and write per probe, in an output directory (see README.md):
  <id>.tf.bin     int32 P,K ; int32 ids[P,K] ; float32 logits[P,K] ; float32 lse[P]     (Ling layout; P = 160 rows from position cont_offset, K >= 128, 256 advised)
    or  <id>.logits.f32 / .f16 / .npy   [160, 248320] full logits  (exact tail; the big files, use for a few probes)
  <id>.R39.f32    8192 float32, the 4 x 2048 residual streams after layer 39 at the LAST position of full_ids (optional, cosine only)
  <id>.gen.json   {"nan": false}  (optional; a true NaN flag fails GATE-NAN)

    python -I q4_drift.py make-jobs  GOLDEN.npz OUT.jsonl [--probes p00,p01] [--ids-dir DIR]       jobs for the engine (and pNN.ids.txt, comma separated)
    python -I q4_drift.py drift      --golden GOLDEN.npz --engine DIR --tier compact|balanced|ultra [--owner drift_report_compact_v2.json]
                                     [--probes p00,p01] [--json OUT.json]
    python -I q4_drift.py selftest

Metrics, per position over the 160 rows (the owner's definitions, inferred from the numbers: see notes-q4-ref.md; the variants that are not certain are printed too):
  top-1       engine argmax == BF16 top-1 id (top128_idx[:,0])
  KL          KL(BF16 || engine) over the BF16 top-128 plus ONE tail bucket:  sum_i p_i (lp_i - q_i) + t_ref (ln t_ref - ln t_eng),  p_i = exp(lp_i),
              q_i = the engine's log-prob of that id (logit - full-vocabulary lse), t_eng = 1 - sum_i exp(q_i) (floored at 1e-12), t_ref = tail_prob.
              Also printed: top-128 without the tail bucket, and the two renormalised top-128 distributions.
  top-5       (a) BF16 top-1 within the engine's top-5  (b) engine top-1 within the BF16 top-5
  flip rate   among the positions where BF16 p(top-1) >= 0.9 (4659 of 5760): the fraction where the engine's top-1 differs  (the denominator that reproduces the owner's 0.03692 etc.)
  R39         cosine of the engine's 4x2048 streams with the golden's (informational; a quantised tier is not expected to be 1.0)
Per probe and mean (mean over all tokens = mean over probes, every probe has 160 rows).  suite means: p00..p20 loktar21, p21..p35 canary15.
Gates (the coordinator's brief): GATE-DRIFT-TOP1 within +-0.5 points of the owner's tier number, GATE-DRIFT-KL within +-10 %, GATE-DRIFT-PROBES the
per-probe numbers close (|dKL| <= max(20 % of the owner's, 0.005) and |dtop-1| <= 0.03 on >= 90 % of the probes; provisional, set by --tol-*), GATE-NAN, GATE-COVERAGE.
A probe subset (--probes) is compared with the owner's per-probe numbers of the same probes; the overall gates then use their mean over the subset.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4_exact as qx  # noqa: E402

# the owner's per-tier means over the 5760 tokens (Q4-LAUNCH-BRIEF.md, v2_top1_upgrade_summary.json)
OWNER = {
    "compact": {"top1": 0.89288, "kl": 0.213052, "top5": 0.99514, "flip": 0.03692},
    "balanced": {"top1": 0.96788, "kl": 0.026649, "top5": 0.99983, "flip": 0.00129},
    "ultra": {"top1": 0.97622, "kl": 0.013379, "top5": 1.0, "flip": 0.00043},
}
EPS_TAIL = 1e-12


def load_golden(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    meta = {m["key"]: m for m in json.loads(bytes(z[" metadata_json"]).decode("utf-8"))} if " metadata_json" in z.files else {}
    keys = sorted({k.split("_", 1)[0] for k in z.files if k.startswith("p") and "_" in k and k.split("_", 1)[0][1:].isdigit()})
    out = {}
    for k in keys:
        s = qx.Seq(k)
        ids = z[k + "_full_ids"].astype(np.int64)
        off = int(z[k + "_cont_offset"][0])
        idx = z[k + "_top128_idx"].astype(np.int64)
        s.full_ids = ids
        s.cont_offset = off
        s.prompt_ids = ids[: off + 1]
        s.cont_ids = ids[off + 1:]
        s.top_ids = idx
        s.top_logits = z[k + "_top128_lp"].astype(np.float64)     # log-probs: lse 0 below makes them logits of a normalised distribution
        s.lse = np.zeros(idx.shape[0])
        s.positions = off + np.arange(idx.shape[0], dtype=np.int64)
        s.tail = z[k + "_tail_prob"].astype(np.float64)
        s.r39 = z[k + "_last_R39"].astype(np.float64).reshape(-1) if (k + "_last_R39") in z.files else None
        s.meta = meta.get(k, {})
        out[k] = s
    return out


def _lse(x):
    m = x.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))[:, 0]


def probe_rows(g, e, block: int = 32):
    """per-row arrays of engine e against golden g; engine rows aligned by qx.align_rows (positions, 160 rows, or absolute rows)"""
    ra, ea, n, note = qx.align_rows(g, e)
    res = {k: [] for k in ("kl_tail", "kl_top", "kl_renorm", "kl_rev", "top1", "top5a", "top5b", "conf", "flip", "cov")}
    nonfin = 0
    for a in range(0, max(n, 0), block):
        b = min(a + block, n)
        r_ids = g.top_ids[ra + a: ra + b]
        r_lp = g.top_logits[ra + a: ra + b]
        tail = np.maximum(g.tail[ra + a: ra + b], EPS_TAIL)
        if e.full is not None:
            x = e.full.block(ea + a, ea + b)
            nonfin += int((~np.isfinite(x)).sum())
            x = np.nan_to_num(x, nan=-1e30, posinf=1e30, neginf=-1e30)
            lse = _lse(x.astype(np.float64))
            q = np.take_along_axis(x, r_ids, 1).astype(np.float64) - lse[:, None]
            arg = x.argmax(axis=1)
            ref1 = np.take_along_axis(x, r_ids[:, :1], 1)
            top5a = ((x > ref1).sum(axis=1) < 5)
            top5b = (r_ids[:, :5] == arg[:, None]).any(1)
            cov = np.ones(len(arg))
        else:
            e_ids, e_lg, e_lse = e.topk_block(ea + a, ea + b, e.K)
            nonfin += int((~np.isfinite(e_lg)).sum()) + int((~np.isfinite(e_lse)).sum())
            e_lg = np.nan_to_num(e_lg, nan=-1e30, posinf=1e30, neginf=-1e30)
            eq = r_ids[:, :, None] == e_ids[:, None, :]
            hit = eq.any(2)
            j = eq.argmax(2)
            v = np.where(hit, np.take_along_axis(e_lg, j, 1), e_lg[:, -1:])      # an id below the engine's top-K: its K-th logit (an upper bound)
            q = v - e_lse[:, None]
            arg = e_ids[:, 0]
            top5a = hit[:, 0] & (j[:, 0] < 5)
            top5b = (r_ids[:, :5] == arg[:, None]).any(1)
            p = np.exp(r_lp)
            cov = (p * hit).sum(1) / p.sum(1)                                    # share of the BF16 top-128 mass that the engine's top-K covers
        p = np.exp(r_lp)
        d = r_lp - q
        kl_top = (p * d).sum(1)
        tq = np.maximum(1.0 - np.exp(q).sum(1), EPS_TAIL)
        kl_tail = kl_top + tail * (np.log(tail) - np.log(tq))
        kl_rev = (np.exp(q) * (q - r_lp)).sum(1) + tq * (np.log(tq) - np.log(tail))      # KL(engine || BF16), in case the owner's direction is the other one
        zp, zq = p.sum(1), np.exp(q).sum(1)
        kl_renorm = (p / zp[:, None] * (np.log(p / zp[:, None] + 1e-300) - np.log(np.exp(q) / zq[:, None] + 1e-300))).sum(1)
        top1 = arg == r_ids[:, 0]
        conf = p[:, 0] >= 0.9
        for k, v_ in (("kl_tail", kl_tail), ("kl_top", kl_top), ("kl_renorm", kl_renorm), ("kl_rev", kl_rev), ("top1", top1), ("top5a", top5a), ("top5b", top5b), ("conf", conf),
                      ("flip", conf & ~top1), ("cov", cov)):
            res[k].append(np.asarray(v_))
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in res.items()}
    out["n"] = n
    out["nonfinite"] = nonfin
    out["note"] = note
    return out


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def run_drift(args) -> int:
    gold = load_golden(args.golden)
    eng = qx.load_set(args.engine, args.vocab, {}, "eng")
    keys = sorted(gold)
    if args.probes:
        keys = [k for k in keys if k in set(args.probes.split(","))]
    owner_pp, owner_sum = {}, None
    if args.owner:
        o = json.loads(Path(args.owner).read_text(encoding="utf-8"))
        gd = o.get("golden_drift") or o.get("golden_drift_summary") or o
        for r in gd.get("per_probe", []):
            owner_pp[r["id"]] = r
        owner_sum = gd
    exp = OWNER.get(args.tier, {}) if args.tier else {}
    if owner_sum and "mean_kld" in owner_sum:
        exp = {"top1": owner_sum["top1_agreement"], "kl": owner_sum["mean_kld"], "top5": owner_sum.get("top5_coverage"), "flip": owner_sum.get("high_conf_p09_flip_rate")}
    rows, missing = [], []
    for k in keys:
        g, e = gold[k], eng.get(k)
        if e is None or (e.full is None and e.top_ids is None):
            missing.append(k)
            continue
        r = probe_rows(g, e)
        if r["n"] <= 0:
            missing.append(k)
            continue
        row = {"key": k, "id": g.meta.get("id", k), "suite": g.meta.get("suite", ""), "prompt_len": len(g.prompt_ids), "n": r["n"], "note": r["note"],
               "top1": float(r["top1"].mean()), "top5a": float(r["top5a"].mean()), "top5b": float(r["top5b"].mean()), "kl": float(r["kl_tail"].mean()),
               "kl_top": float(r["kl_top"].mean()), "kl_renorm": float(r["kl_renorm"].mean()), "kl_rev": float(r["kl_rev"].mean()), "conf": int(r["conf"].sum()), "flips": int(r["flip"].sum()),
               "cov_min": float(r["cov"].min()), "nonfinite": r["nonfinite"] + (e.nonfinite() if e.full is None else 0), "nan_flag": e.nan_flag, "cos": None, "rel_l2": None}
        if e.r39 is not None and g.r39 is not None and e.r39.size == g.r39.size:
            row["cos"] = cos(e.r39, g.r39)
            row["cos_streams"] = [cos(e.r39.reshape(4, -1)[i], g.r39.reshape(4, -1)[i]) for i in range(4)]
            row["rel_l2"] = float(np.linalg.norm(e.r39 - g.r39) / max(np.linalg.norm(g.r39), 1e-30))
        ow = owner_pp.get(row["id"])
        if ow:
            row["owner_kl"], row["owner_top1"] = ow["kld"], ow["top1"]
        rows.append(row)
    print(f"HARNESS q4_drift.py  golden={args.golden}  engine={args.engine}  tier={args.tier or '?'}")
    print(f"{'probe':<5}{'len':>6}{'top1':>8}{'(owner)':>9}{'KL':>9}{'(owner)':>9}{'ratio':>7}{'top5a':>7}{'top5b':>7}{'flip/conf':>10}{'R39 cos':>9}  id")
    for r in rows:
        ok = ""
        print(f"{r['key']:<5}{r['prompt_len']:>6}{r['top1']:>8.4f}{r.get('owner_top1', float('nan')):>9.4f}{r['kl']:>9.4f}{r.get('owner_kl', float('nan')):>9.4f}"
              f"{(r['kl'] / r['owner_kl']) if r.get('owner_kl') else float('nan'):>7.2f}{r['top5a']:>7.3f}{r['top5b']:>7.3f}{r['flips']:>5}/{r['conf']:<4}"
              f"{(format(r['cos'], '.4f') if r['cos'] is not None else '-'):>9}  {r['id']}{ok}{'  NaN' if (r['nonfinite'] or r['nan_flag']) else ''}"
              f"{('  [' + r['note'] + ']') if r['note'] else ''}")
    for k in missing:
        print(f"{k:<5}  MISSING in engine output")
    if not rows:
        print("GATE-COVERAGE FAIL no probe compared")
        return 1
    tok = sum(r["n"] for r in rows)
    mean = lambda f: sum(r[f] * r["n"] for r in rows) / tok  # noqa: E731
    conf, flips = sum(r["conf"] for r in rows), sum(r["flips"] for r in rows)
    agg = {"top1": mean("top1"), "kl": mean("kl"), "top5a": mean("top5a"), "top5b": mean("top5b"), "kl_top": mean("kl_top"), "kl_renorm": mean("kl_renorm"), "kl_rev": mean("kl_rev"),
           "flip": flips / max(1, conf)}
    for suite in ("loktar21", "canary15"):
        sr = [r for r in rows if r["suite"] == suite]
        if sr:
            agg[suite + "_kl"] = sum(r["kl"] * r["n"] for r in sr) / sum(r["n"] for r in sr)
    full = len(rows) == len(gold)
    print(f"ALL {len(rows)}/{len(gold)} probes, {tok} tokens: top-1 {agg['top1']:.5f}  KL {agg['kl']:.6f}  top-5 (a) {agg['top5a']:.5f} (b) {agg['top5b']:.5f}  "
          f"flip rate {agg['flip']:.5f} ({flips}/{conf})" + "".join(f"  {s} KL {agg[s + '_kl']:.6f}" for s in ("loktar21", "canary15") if s + "_kl" in agg))
    print(f"INFO KL variants: with tail bucket {agg['kl']:.6f}, top-128 only {agg['kl_top']:.6f}, renormalised top-128 {agg['kl_renorm']:.6f}, reverse direction KL(engine||BF16) {agg['kl_rev']:.6f}")
    covm = min(r["cov_min"] for r in rows)
    if covm < 0.999:
        print(f"INFO the engine's top-K covers only {covm:.4f} of the BF16 top-128 mass at the worst position: KL is biased low; dump more candidates (K=256 or full logits)")
    cs = [r["cos"] for r in rows if r["cos"] is not None]
    if cs:
        print(f"INFO R39 cosine vs the golden: mean {np.mean(cs):.4f} min {np.min(cs):.4f} on {len(cs)} probes; relative L2 mean {np.mean([r['rel_l2'] for r in rows if r['rel_l2'] is not None]):.4f}")
    gates = []

    def gate(name, ok, text):
        gates.append(ok)
        print(f"GATE-{name} {'PASS' if ok else 'FAIL'} {text}")

    gate("COVERAGE", not missing, f"{len(rows)}/{len(keys)} probes have engine output" + (f"; missing {','.join(missing)}" if missing else ""))
    sub = {}
    if owner_pp and not full:
        sel = [owner_pp[r["id"]] for r in rows if r["id"] in owner_pp]
        if sel:
            sub = {"top1": float(np.mean([x["top1"] for x in sel])), "kl": float(np.mean([x["kld"] for x in sel]))}
    ref = sub or (exp if full else {})
    if not full and not sub:
        print("GATE-DRIFT SKIP subset run without --owner: the tier means cover all 36 probes (give --owner drift_report_<tier>_v2.json for the subset's own numbers)")
    elif ref.get("top1") is not None:
        d = agg["top1"] - ref["top1"]
        gate("DRIFT-TOP1", abs(d) <= args.tol_top1, f"top-1 {agg['top1']:.5f} vs owner {ref['top1']:.5f}: {100 * d:+.2f} points (tolerance +-{100 * args.tol_top1:.1f}){' [subset mean]' if sub else ''}")
        rel = agg["kl"] / ref["kl"] - 1.0
        gate("DRIFT-KL", abs(rel) <= args.tol_kl, f"KL {agg['kl']:.6f} vs owner {ref['kl']:.6f}: {100 * rel:+.1f} % (tolerance +-{100 * args.tol_kl:.0f} %){' [subset mean]' if sub else ''}")
    else:
        print("GATE-DRIFT SKIP no owner numbers (give --tier or --owner)")
    if exp.get("top5") is not None and full:
        print(f"INFO top-5 owner {exp['top5']:.5f}: ours (a) {agg['top5a']:.5f} (b) {agg['top5b']:.5f};  flip rate owner {exp['flip']:.5f}: ours {agg['flip']:.5f}")
    pp = [r for r in rows if "owner_kl" in r]
    if pp:
        good = [r for r in pp if abs(r["kl"] - r["owner_kl"]) <= max(args.tol_probe_kl * r["owner_kl"], 0.005) and abs(r["top1"] - r["owner_top1"]) <= args.tol_probe_top1]
        bad = [r["key"] for r in pp if r not in good]
        gate("DRIFT-PROBES", len(good) >= args.probe_frac * len(pp), f"{len(good)}/{len(pp)} probes within |dKL| <= max({100 * args.tol_probe_kl:.0f} % of the owner's, 0.005) and |dtop-1| <= {args.tol_probe_top1}"
             + (f"; outside: {','.join(bad)}" if bad else "") + " (provisional)")
    nan_total = sum(r["nonfinite"] for r in rows) + sum(1 for r in rows if r["nan_flag"])
    gate("NAN", nan_total == 0, f"NaN/Inf count in the engine output: {nan_total}")
    ok = all(gates)
    print(f"GATE-Q4-DRIFT {'PASS' if ok else 'FAIL'} ({sum(gates)}/{len(gates)} gates){' (subset run)' if not full else ''}")
    if args.json:
        Path(args.json).write_text(json.dumps({"tier": args.tier, "aggregate": agg, "owner": exp, "probes": rows, "missing": missing}, indent=1, default=float))
    return 0 if ok else 1


def run_make_jobs(args) -> int:
    gold = load_golden(args.golden)
    keys = [k for k in sorted(gold) if not args.probes or k in set(args.probes.split(","))]
    if args.ids_dir:
        Path(args.ids_dir).mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for k in keys:
            g = gold[k]
            f.write(json.dumps({"id": k, "full_ids": g.full_ids.tolist(), "cont_offset": g.cont_offset, "rows": int(g.top_ids.shape[0]), "dump_r39": True,
                                "prompt_ids": g.prompt_ids.tolist(), "cont_ids": g.cont_ids.tolist(), "gen": 0, "tf": int(g.top_ids.shape[0])}) + "\n")
            if args.ids_dir:
                (Path(args.ids_dir) / f"{k}.ids.txt").write_text(",".join(str(int(i)) for i in g.full_ids))
    print(f"{len(keys)} jobs -> {args.out}" + (f"; comma separated ids in {args.ids_dir}" if args.ids_dir else ""))
    return 0


def run_selftest(_args) -> int:
    rng = np.random.default_rng(3)
    V, R = 3000, 40
    tmp = Path(tempfile.mkdtemp(prefix="q4_drift_selftest_"))
    gz, ed = tmp / "gold.npz", tmp / "eng"
    ed.mkdir()
    arrs, meta, truth = {}, [], {}
    fails = []
    for i, (L, suite) in enumerate(((30, "loktar21"), (50, "canary15"))):
        k = f"p{i:02d}"
        ids = rng.integers(0, V, L + R)
        bf = (rng.standard_normal((R, V)) * 3).astype(np.float32)
        bf[:, 0] += 6 * (np.arange(R) % 2)         # make some rows confident
        lse = _lse(bf.astype(np.float64))
        idx = np.argsort(-bf, axis=1)[:, :128]
        lp = (np.take_along_axis(bf, idx, 1) - lse[:, None]).astype(np.float16)
        tail = np.maximum(1.0 - np.exp(np.take_along_axis(bf, idx, 1) - lse[:, None]).sum(1), 1e-12).astype(np.float32)
        arrs.update({k + "_full_ids": ids.astype(np.int32), k + "_cont_offset": np.array([L - 1], np.int32), k + "_top128_idx": idx.astype(np.int32),
                     k + "_top128_lp": lp, k + "_tail_prob": tail, k + "_last_R39": rng.standard_normal((4, 2048)).astype(np.float16)})
        meta.append({"key": k, "id": f"{suite}::t{i}", "suite": suite, "prompt_len": L, "gen_len": R})
        q = bf + (rng.standard_normal(bf.shape) * 0.3).astype(np.float32)          # the "quantised" engine
        # brute-force truth: bucket KL on the stored (fp16) reference numbers
        p = np.exp(lp.astype(np.float64))
        qlse = _lse(q.astype(np.float64))
        qi = np.take_along_axis(q, idx, 1).astype(np.float64) - qlse[:, None]
        tq = np.maximum(1 - np.exp(qi).sum(1), 1e-12)
        t = np.maximum(tail.astype(np.float64), 1e-12)
        kl = (p * (lp.astype(np.float64) - qi)).sum(1) + t * (np.log(t) - np.log(tq))
        truth[k] = (float(kl.mean()), float((q.argmax(1) == idx[:, 0]).mean()))
        if i == 0:
            q.astype("<f4").tofile(ed / f"{k}.logits.f32")
        else:
            order = np.argsort(-q, axis=1)[:, :256]
            vals = np.take_along_axis(q, order, 1)
            with open(ed / f"{k}.tf.bin", "wb") as f:
                import struct
                f.write(struct.pack("<ii", R, 256) + order.astype(np.int32).tobytes() + vals.astype(np.float32).tobytes() + qlse.astype(np.float32).tobytes())
        (ed / f"{k}.R39.f32").write_bytes((arrs[k + "_last_R39"].astype(np.float32).reshape(-1) + rng.standard_normal(8192).astype(np.float32) * 0.05).astype("<f4").tobytes())
    arrs[" metadata_json"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    np.savez(gz, **arrs)
    ns = argparse.Namespace(golden=str(gz), engine=str(ed), tier="compact", owner=None, probes=None, json=str(tmp / "o.json"), vocab=V, tol_top1=0.005, tol_kl=0.10,
                            tol_probe_kl=0.20, tol_probe_top1=0.03, probe_frac=0.9)
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_drift(ns)
    out = buf.getvalue()
    print(out)
    res = json.loads((tmp / "o.json").read_text())
    for r in res["probes"]:
        tk, tt = truth[r["key"]]
        if abs(r["kl"] - tk) > 2e-3 * max(1.0, tk) or abs(r["top1"] - tt) > 1e-9:
            fails.append(f"{r['key']}: kl {r['kl']:.6f} vs brute force {tk:.6f}, top1 {r['top1']} vs {tt}")
        if r["cos"] is None or r["cos"] < 0.99:
            fails.append(f"{r['key']}: R39 cosine {r['cos']}")
    if "GATE-NAN PASS" not in out or "GATE-COVERAGE PASS" not in out:
        fails.append("NaN or coverage gate line missing")
    bad = np.fromfile(ed / "p00.logits.f32", "<f4")
    bad[5] = np.nan
    bad.astype("<f4").tofile(ed / "p00.logits.f32")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_drift(ns)
    if "GATE-NAN FAIL" not in buf.getvalue():
        fails.append("NaN not caught")
    print("selftest:", "FAIL " + "; ".join(fails) if fails else "PASS (golden npz, f32 full logits, tf.bin K=256, R39, brute-force KL and top-1, NaN)")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("drift")
    d.add_argument("--golden", required=True)
    d.add_argument("--engine", required=True)
    d.add_argument("--tier", choices=sorted(OWNER))
    d.add_argument("--owner", help="drift_report_<tier>_v2.json of the owner (per-probe numbers and the tier means)")
    d.add_argument("--probes")
    d.add_argument("--json")
    d.add_argument("--vocab", type=int, default=qx.DEFAULT_VOCAB)
    d.add_argument("--tol-top1", type=float, default=0.005)
    d.add_argument("--tol-kl", type=float, default=0.10)
    d.add_argument("--tol-probe-kl", type=float, default=0.20)
    d.add_argument("--tol-probe-top1", type=float, default=0.03)
    d.add_argument("--probe-frac", type=float, default=0.9)
    j = sp.add_parser("make-jobs")
    j.add_argument("golden")
    j.add_argument("out")
    j.add_argument("--probes")
    j.add_argument("--ids-dir")
    sp.add_parser("selftest")
    a = ap.parse_args()
    return {"drift": run_drift, "make-jobs": run_make_jobs, "selftest": run_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
