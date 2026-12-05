#!/usr/bin/env python3
"""tools/ci/stall_sweep.py - run the arms of a stall investigation one after another with stall_probe.py.

Each arm gets the same tree, config, GPUs, prompt and context; only its env/arg/drop fields differ.  Every arm writes
its own folder under --out (through --probe), then one TSV/JSON summary is written from the arms' meta.json.  The
script never touches the engine's defaults: the arms file says exactly what each run changes.

    python tools/ci/stall_sweep.py --tree DIR --config FILE.json --gpus 0,1,2,3,4,5,6,7,8 \
        --prompt /path/prompt.txt --arms tools/ci/stall-arms.json --out ~/maya-ci/stall/sweep-1 \
        [--timeout 900] [--stall-s 20] [--fail] [--repeat 2]

An arms file is a JSON list, each item a dict with name, optional env (dict), arg (list of '--name value' strings),
drop (list of '--name'), and optional timeout/prompt overrides.  See tools/ci/stall-arms.json for the arms of #1447/#1448.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpus", default="")
    ap.add_argument("--prompt")
    ap.add_argument("--prompt-ids")
    ap.add_argument("--arms", default=str(HERE / "stall-arms.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--max-new", type=int, default=1200)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--stall-s", type=int, default=20)
    ap.add_argument("--fail", action="store_true")
    ap.add_argument("--recovery", action="store_true")
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()

    arms = json.loads(Path(a.arms).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for rep in range(a.repeat):
        for arm in arms:
            name = re.sub(r"[^A-Za-z0-9._-]+", "-", arm["name"]) + (f"-r{rep + 1}" if a.repeat > 1 else "")
            run = out / name
            cmd = [sys.executable, str(HERE / "stall_probe.py"), "--tree", a.tree, "--config", a.config,
                   "--label", name, "--out", str(run), "--ctx", str(a.ctx), "--max-new", str(a.max_new),
                   "--timeout", str(arm.get("timeout", a.timeout)), "--stall-s", str(a.stall_s)]
            if a.gpus:
                cmd += ["--gpus", a.gpus]
            if a.prompt:
                cmd += ["--prompt", a.prompt]
            if a.prompt_ids:
                cmd += ["--prompt-ids", a.prompt_ids]
            if a.fail or arm.get("fail"):
                cmd += ["--fail"]
            if a.recovery or arm.get("recovery"):
                cmd += ["--recovery"]
            for k, v in (arm.get("env") or {}).items():
                cmd += ["--env", f"{k}={v}"]
            for arg in arm.get("arg") or []:
                cmd += ["--arg", arg]
            for arg in arm.get("drop") or []:
                cmd += ["--drop", arg]
            t0 = time.time()
            print(f"SWEEP {name}: {', '.join((arm.get('env') or {}).keys()) or 'defaults'}", flush=True)
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=float(arm.get("timeout", a.timeout)) + 300)
                log = p.stdout + p.stderr
            except subprocess.TimeoutExpired as e:
                log = f"sweep timeout: {e}"
            (run / "sweep.log").write_text(log)
            meta = {}
            try:
                meta = json.loads((run / "meta.json").read_text())
            except OSError:
                pass
            rows.append({"arm": name, "wall_s": round(time.time() - t0, 1), "status": meta.get("status", "probe-failed"),
                         "site": meta.get("site", ""), "report_after_s": meta.get("report_after_s", ""),
                         "prompt_tokens": meta.get("prompt_tokens", ""),
                         "think_token": (meta.get("think") or {}).get("token", ""),
                         "tok_s": (meta.get("done") or {}).get("decode_tok_s", ""),
                         "draft_acc": (meta.get("done") or {}).get("draft_acc", ""),
                         "recovery_s": meta.get("recovery_s", ""), "out": str(run)})
    with (out / "summary.tsv").open("w") as f:
        cols = ["arm", "wall_s", "status", "site", "report_after_s", "prompt_tokens", "think_token", "tok_s",
                "draft_acc", "recovery_s", "out"]
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"  {r['arm']:22s} {r['status']:14s} site={r['site'] or '-':38s} {r['wall_s']}s", flush=True)
    print(f"SWEEP summary: {out / 'summary.tsv'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
