#!/usr/bin/env python3
"""kv_show.py TABLE.json - prints kv_report.py's table as short lines."""
import json, sys
d = json.load(open(sys.argv[1]))
for k, v in d.items():
    b, f = v.get("vs_bf16") or {}, v.get("vs_fp16kv") or {}
    print("%-5s vsBF16 top1 %.5f KL %.6f | vsFP16kv top1agree %s KL %s p99 %s" % (
        k, b.get("top1", float("nan")), b.get("kl", float("nan")),
        "%.5f" % f["top1_agree"] if f else "-", "%.6f" % f["kl"] if f else "-", "%.5f" % f["kl_p99"] if f else "-"))
    vr = v.get("vram_mib") or {}
    print("      decode(short) %s | VRAM MiB ready %s 4k %s 32k %s end %s" % (v.get("decode_short_tps"), vr.get("ready"), vr.get("L4k"), vr.get("L32k"), vr.get("end")))
    for t in ("L4k", "L32k"):
        x = v.get(t, {})
        print("      %s prefill %s dec %s (gen %s, acc %s/%s) | needle %s (%s) | KL vs fp16 %s agree %s" % (
            t, x.get("prefill_tps"), x.get("decode_tps"), x.get("gen"), x.get("acc"), x.get("drafts"), x.get("needle_ok"), (x.get("answer") or "")[:50],
            x.get("kl_vs_fp16kv"), x.get("top1_agree_vs_fp16kv")))
