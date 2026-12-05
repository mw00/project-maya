#!/usr/bin/env python3
"""kv_mkids.py - turn kv_mklong.py's long.jsonl into the files the strata-q4-lite runs read (lane Q4-KV):
  OUT/ids_gen_L4k.txt, ids_needle_L4k.txt (comma separated ids; --ids-file),  OUT/jobs_long.jsonl (teacher-forced needle answer rows: --jobs).
usage: python -I -B kv_mkids.py long.jsonl OUTDIR"""
import json, os, sys

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
jobs = open(os.path.join(out, "jobs_long.jsonl"), "w", encoding="utf-8", newline="\n")
for line in open(src, encoding="utf-8"):
    if not line.strip():
        continue
    d = json.loads(line)
    tag = d["id"]
    open(os.path.join(out, "ids_gen_%s.txt" % tag), "w", newline="\n").write(",".join(map(str, d["gen_ids"])))
    open(os.path.join(out, "ids_needle_%s.txt" % tag), "w", newline="\n").write(",".join(map(str, d["prompt_ids"])))
    full = d["prompt_ids"] + d["answer_ids"]
    jobs.write(json.dumps({"id": tag, "full_ids": full, "cont_offset": len(d["prompt_ids"]) - 1, "rows": len(d["answer_ids"])}) + "\n")
jobs.close()
print("ok", os.listdir(out))
