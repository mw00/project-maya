#!/usr/bin/env python3
"""kvq4_report.py - the KV-format table of the .strata path (strata-q4-lite) of lane Q4-KV.
usage: kvq4_report.py --ref fp16 --root DIR --tier Compact --formats fp16 int8 fp8 k8v4 q4_0 --golden GOLDEN.npz --hf HFDIR --out table.json
DIR holds <tier>-<fmt>/golden/*.tf.bin, <tier>-<fmt>/long/L4k.tf.bin, L32k.tf.bin and the logs <tier>-<fmt>.log written by kvq4_run.sh."""
import argparse, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import kv_report as kr  # noqa: E402
import q4_prompts as qp  # noqa: E402
from pathlib import Path  # noqa: E402

KV_BYTES_PER_TOKEN = {"fp16": 20480, "int8": 10560, "fp8": 10560, "k8v4": 8160, "q4_0": 5760}   # 10 QSA layers x 2 KV heads x 256


def parse_log(path):
    txt = open(path, errors="replace").read()
    out = {}
    for tag in ("L4k", "L32k"):
        m = re.search(r"== speed %s\n(.*?)(?:== |\Z)" % tag, txt, re.S)
        if m:
            sec = m.group(1)
            pf = re.search(r"prefill (\d+) tokens: ([\d.]+) s", sec)
            dc = re.search(r"decode (\d+) tokens: ([\d.]+) s \(([\d.]+) tok/s\)", sec)
            out[tag] = {"prefill_tokens": int(pf.group(1)) if pf else None, "prefill_s": float(pf.group(2)) if pf else None,
                        "prefill_tps": (int(pf.group(1)) / float(pf.group(2))) if pf else None,
                        "decode_tps": float(dc.group(3)) if dc else None}
        m = re.search(r"== needle %s\n(.*?)(?:== |\Z)" % tag, txt, re.S)
        if m:
            ids = re.search(r"^ids:(.*)$", m.group(1), re.M)
            out.setdefault(tag, {})["answer_ids"] = [int(x) for x in ids.group(1).split()] if ids else None
    m = re.search(r"(\d+) jobs done", txt)
    out["jobs_done"] = m.group(1) if m else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="fp16")
    ap.add_argument("--root", required=True)
    ap.add_argument("--tier", required=True)
    ap.add_argument("--formats", nargs="+", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = np.load(a.golden, allow_pickle=False)
    shim = qp.Shim(Path(a.hf))
    probes = ["p%02d" % i for i in range(36)]
    res = {}
    for fmt in a.formats:
        d = os.path.join(a.root, "%s-%s" % (a.tier, fmt))
        rd = os.path.join(a.root, "%s-%s" % (a.tier, a.ref))
        r = {"format": fmt, "kv_bytes_per_token": KV_BYTES_PER_TOKEN[fmt], "kv_gib_32k": KV_BYTES_PER_TOKEN[fmt] * 32768 / 2 ** 30}
        t1, klb, t1r, klr = [], [], [], []
        have = [p for p in probes if os.path.exists(os.path.join(d, "golden", p + ".tf.bin"))]
        r["probes"] = len(have)
        for p in have:
            ids, lg, lse = kr.read_tf(os.path.join(d, "golden", p + ".tf.bin"))
            idx, lp, tail = g[p + "_top128_idx"], g[p + "_top128_lp"].astype(np.float64), g[p + "_tail_prob"].astype(np.float64)
            klb.append(kr.kl_rows(idx, lp, tail, ids, lg, lse))
            t1.append((ids[:, 0] == idx[:, 0]).astype(float))
            rp = os.path.join(rd, "golden", p + ".tf.bin")
            if fmt != a.ref and os.path.exists(rp):
                rids, rlg, rlse = kr.read_tf(rp)
                ri, rl, rt = kr.tf_to_ref(rids, rlg, rlse)
                klr.append(kr.kl_rows(ri, rl, rt, ids, lg, lse))
                t1r.append((ids[:, 0] == rids[:, 0]).astype(float))
        if have:
            r["vs_bf16"] = {"top1": float(np.concatenate(t1).mean()), "kl": float(np.concatenate(klb).mean())}
        if klr:
            r["vs_fp16kv"] = {"top1_agree": float(np.concatenate(t1r).mean()), "kl": float(np.concatenate(klr).mean()), "kl_p99": float(np.percentile(np.concatenate(klr), 99))}
        lg_ = parse_log(os.path.join(a.root, "%s-%s.log" % (a.tier, fmt))) if os.path.exists(os.path.join(a.root, "%s-%s.log" % (a.tier, fmt))) else {}
        for tag in ("L4k", "L32k"):
            x = dict(lg_.get(tag, {}))
            ans = x.pop("answer_ids", None)
            if ans:
                txt = shim.model.decode(ans)
                x["answer"] = txt[:60]
                x["needle_ok"] = "velvet-harbor-7342" in txt
            tfp = os.path.join(d, "long", tag + ".tf.bin")
            rp = os.path.join(rd, "long", tag + ".tf.bin")
            if os.path.exists(tfp) and os.path.exists(rp) and fmt != a.ref:
                ids, lg2, lse = kr.read_tf(tfp)
                rids, rlg, rlse = kr.read_tf(rp)
                ri, rl, rt = kr.tf_to_ref(rids, rlg, rlse)
                x["kl_vs_fp16kv"] = float(kr.kl_rows(ri, rl, rt, ids, lg2, lse).mean())
                x["top1_agree_vs_fp16kv"] = float((ids[:, 0] == rids[:, 0]).mean())
            r[tag] = x
        res[fmt] = r
    json.dump(res, open(a.out, "w"), indent=1)
    for fmt, r in res.items():
        b, f = r.get("vs_bf16") or {}, r.get("vs_fp16kv") or {}
        print("%s %-5s probes %s vsBF16 top1 %.5f KL %.6f | vsFP16kv agree %s KL %s p99 %s | KV 32K %.2f GiB" % (
            a.tier, fmt, r["probes"], b.get("top1", float("nan")), b.get("kl", float("nan")),
            "%.5f" % f["top1_agree"] if f else "-", "%.6f" % f["kl"] if f else "-", "%.4f" % f["kl_p99"] if f else "-", r["kv_gib_32k"]))
        for tag in ("L4k", "L32k"):
            x = r.get(tag, {})
            print("      %s prefill %s tok/s dec %s tok/s | needle %s | KL vs fp16 %s agree %s" % (
                tag, "%.0f" % x["prefill_tps"] if x.get("prefill_tps") else "-", x.get("decode_tps"), x.get("needle_ok"), x.get("kl_vs_fp16kv"), x.get("top1_agree_vs_fp16kv")))


if __name__ == "__main__":
    main()
