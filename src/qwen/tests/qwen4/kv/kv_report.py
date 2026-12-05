#!/usr/bin/env python3
"""kv_report.py - the KV-format table of lane Q4-KV from the run directories (numpy only).

usage: kv_report.py --ref fp16 --runs ROOT/fp16 ROOT/int8 ... --golden GOLDEN.npz --out table.json [--tokenizer-hf HFDIR]
Each run dir holds golden/*.tf.bin (36 probes, q4_drift layout) and bench/bench.json, bench/long_L*k.tf.bin (kv_bench.py).
Per format:
  vs BF16     top-1 / KL(BF16 || engine) over the BF16 top-128 plus a tail bucket, the 36 golden probes (the q4_drift.py definition)
  vs ref KV   the same numbers against OUR run with the reference format (KL(ref || fmt), top-1 agreement), same probes; and the long-context rows
  speed       decode / prefill tok/s at ~0K, 4K, 32K; VRAM MiB; needle answer"""
import argparse, json, os, struct, sys
import numpy as np


def read_tf(path):
    b = open(path, "rb").read()
    P, K = struct.unpack_from("<ii", b, 0)
    o = 8
    ids = np.frombuffer(b, dtype="<i4", count=P * K, offset=o).reshape(P, K); o += P * K * 4
    lg = np.frombuffer(b, dtype="<f4", count=P * K, offset=o).reshape(P, K); o += P * K * 4
    lse = np.frombuffer(b, dtype="<f4", count=P, offset=o)
    return ids, lg, lse


def kl_rows(ref_ids, ref_lp, ref_tail, ids, lg, lse):
    """KL(ref || engine) per row over the reference's ids (+ one tail bucket); ref_lp [P,n] log-probs, ref_tail [P] mass outside."""
    P, n = ref_lp.shape
    out = np.zeros(P)
    for r in range(P):
        pos = {int(t): j for j, t in enumerate(ids[r])}
        kth = float(lg[r, -1])
        q = np.array([lg[r, pos[int(t)]] if int(t) in pos else kth for t in ref_ids[r]], dtype=np.float64) - float(lse[r])
        p = np.exp(ref_lp[r].astype(np.float64))
        t_ref = max(float(ref_tail[r]), 1e-12)
        t_eng = max(1.0 - float(np.exp(q).sum()), 1e-12)
        out[r] = float((p * (ref_lp[r] - q)).sum() + t_ref * (np.log(t_ref) - np.log(t_eng)))
    return out


def tf_to_ref(ids, lg, lse, n=128):
    lp = lg[:, :n].astype(np.float64) - lse[:, None].astype(np.float64)
    tail = np.maximum(1.0 - np.exp(lp).sum(axis=1), 1e-12)
    return ids[:, :n], lp, tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="fp16")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf", default=None)
    a = ap.parse_args()
    g = np.load(a.golden, allow_pickle=False)
    shim = None
    if a.hf:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        import q4_prompts as qp
        from pathlib import Path
        shim = qp.Shim(Path(a.hf))
    names = [os.path.basename(r.rstrip("/")) for r in a.runs]
    runs = dict(zip(names, a.runs))
    res = {}
    probes = ["p%02d" % i for i in range(36)]
    for nm, d in runs.items():
        r = {"format": nm}
        gdir = os.path.join(d, "golden")
        have = [p for p in probes if os.path.exists(os.path.join(gdir, p + ".tf.bin"))]
        r["probes"] = len(have)
        t1, kl_b, t1_ref, kl_ref = [], [], [], []
        for p in have:
            ids, lg, lse = read_tf(os.path.join(gdir, p + ".tf.bin"))
            idx = g[p + "_top128_idx"]; lp = g[p + "_top128_lp"].astype(np.float64); tail = g[p + "_tail_prob"].astype(np.float64)
            kl_b.append(kl_rows(idx, lp, tail, ids, lg, lse))
            t1.append((ids[:, 0] == idx[:, 0]).astype(float))
            if nm != a.ref and os.path.exists(os.path.join(runs[a.ref], "golden", p + ".tf.bin")):
                rids, rlg, rlse = read_tf(os.path.join(runs[a.ref], "golden", p + ".tf.bin"))
                ri, rl, rt = tf_to_ref(rids, rlg, rlse)
                kl_ref.append(kl_rows(ri, rl, rt, ids, lg, lse))
                t1_ref.append((ids[:, 0] == rids[:, 0]).astype(float))
        if have:
            r["vs_bf16"] = {"top1": float(np.concatenate(t1).mean()), "kl": float(np.concatenate(kl_b).mean())}
        if kl_ref:
            r["vs_fp16kv"] = {"top1_agree": float(np.concatenate(t1_ref).mean()), "kl": float(np.concatenate(kl_ref).mean()),
                              "kl_p99": float(np.percentile(np.concatenate(kl_ref), 99))}
        bj = os.path.join(d, "bench", "bench.json")
        if os.path.exists(bj):
            b = json.load(open(bj))
            r["vram_mib"] = b.get("vram_mib")
            r["ready_s"] = b.get("ready_s")
            ds = b.get("decode_short") or []
            if ds:
                r["decode_short_tps"] = float(np.median([x["decode_tps"] for x in ds]))
            for tag in ("L4k", "L32k"):
                sp = b.get(tag + "_speed") or {}
                if sp:
                    r[tag] = {"prefill_tps": sp.get("prefill_tps"), "decode_tps": sp.get("decode_tps"), "gen": sp.get("gen"), "read": sp.get("read"),
                              "acc": sp.get("acc"), "drafts": sp.get("drafts")}
                nd = b.get(tag) or {}
                r.setdefault(tag, {})["answer_ids"] = nd.get("answer_ids")
                r[tag]["tf_top1_forced"] = nd.get("tf_top1_forced")
                if shim is not None and nd.get("answer_ids"):
                    txt = shim.model.decode([int(t) for t in nd["answer_ids"]])
                    r[tag]["answer"] = txt[:80]
                    r[tag]["needle_ok"] = "velvet-harbor-7342" in txt
                tfp = os.path.join(d, "bench", "long_%s.tf.bin" % tag)
                rp = os.path.join(runs[a.ref], "bench", "long_%s.tf.bin" % tag)
                if os.path.exists(tfp) and os.path.exists(rp) and nm != a.ref:
                    ids, lg, lse = read_tf(tfp)
                    rids, rlg, rlse = read_tf(rp)
                    ri, rl, rt = tf_to_ref(rids, rlg, rlse)
                    k = kl_rows(ri, rl, rt, ids, lg, lse)
                    r[tag]["kl_vs_fp16kv"] = float(k.mean())
                    r[tag]["top1_agree_vs_fp16kv"] = float((ids[:, 0] == rids[:, 0]).mean())
        res[nm] = r
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
