#!/usr/bin/env python3
# Project Maya - qwen4moe
"""tools/qwen4/hw/collect.py - one report out of the runs of a hardware-validation folder.

The per-machine scripts of tools/qwen4/hw/ run tools/qwen4/hw_validate.py once for every platform of the PC (a
native Windows run and a WSL run of the same PC, say) and put each run's folder under one run folder. This reads
every report.json below that folder and writes the folder's own report.md and report.json: the same items, each
tagged with the run it came from, and one table per harness row.

Standard library only, and no machine, user or address anywhere: the names come from the folder names.

    tools/qwen4/hw/collect.py RUN_DIR
    tools/qwen4/hw/collect.py RUN_DIR --title "hardware validation"

Exit status: 0 when at least one report was read, 2 when the folder holds none (or is not a directory).
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path


def load(path):
    """The report.json under `path` that is not the folder's own combined one, or None."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(report, dict) or not isinstance(report.get("items"), list):
        return None
    return report


def find_runs(root):
    """(name, dir, report) of every run below root, outermost first; the folder's own report is skipped."""
    runs = []
    try:
        found = sorted(p for p in root.rglob("report.json") if p.parent != root)
    except OSError:
        return runs
    for p in found:
        report = load(p)
        if report is None:
            continue
        name = p.parent.relative_to(root).as_posix()
        runs.append((name, p.parent, report))
    return runs


# plan Step 9.2's rows (docs/QWEN4MOE_PLAN.md) and the harness's own. A plan row the harness has no row for is
# written as not run, so a report whose only line is "pass N" cannot read as full Step 9 coverage.
HARNESS_ROWS = ("build", "a", "b", "c", "d", "f", "j", "api", "speed")
PLAN_ROWS = (("e", "multi-GPU modes"), ("g", "KV formats against the f16-KV run"),
             ("h", "long context"), ("i", "restore points"), ("k", "bench and data"), ("l", "faults"))


def gaps(name, rep, rows_had):
    """One not_run item per plan row this run did not measure: no harness row yet, or not in this run's rows."""
    asked = ", ".join(rep.get("rows") or []) or "?"
    out = []
    for row, what in PLAN_ROWS:
        if row in rows_had:
            continue   # the harness gained a row for it: its own item stands
        out.append({"item": f"{row}-plan", "row": row, "backend": "", "status": "not_run",
                    "reason": f"no harness row yet: {what} (plan 9.2)", "run": name, "plan": True})
    for row in HARNESS_ROWS:
        if row not in rows_had:
            out.append({"item": f"{row}-plan", "row": row, "backend": "", "status": "not_run",
                        "reason": f"not in this run's rows ({asked})", "run": name, "plan": True})
    return out


def build_md(title, root, runs, items, counts):
    out = [f"# {title}", "", f"- folder: `{root}`",
           f"- made: {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}",
           f"- runs: {len(runs)}", ""]
    if counts:
        out.append("- result: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    out.append("")
    for name, d, rep in runs:
        m = rep.get("machine") or {}
        gpus = ", ".join(f"{g.get('vendor', '?')} #{g.get('index', '?')} {g.get('name', '?')}"
                         for g in m.get("gpus") or []) or "none"
        tc = ", ".join(f"{k} {v}" for k, v in (m.get("toolchains") or {}).items() if v) or "none"
        out.append(f"## Run `{name}`")
        out.append("")
        out.append(f"- commit: `{rep.get('commit', '?')}`")
        out.append(f"- backends: {', '.join(rep.get('backends') or []) or '?'}; rows: "
                   f"{', '.join(rep.get('rows') or []) or '?'}")
        out.append(f"- OS: {m.get('os', '?')}; CPU: {m.get('cpu', '?')} ({m.get('threads', '?')} threads)")
        out.append(f"- GPUs: {gpus}")
        out.append(f"- toolchains: {tc}")
        counts = {}
        for it in items:
            if it.get("run") == name:
                s = it.get("status", "?")
                counts[s] = counts.get(s, 0) + 1
        out.append(f"- result: {', '.join(f'{k} {v}' for k, v in sorted(counts.items())) or 'none'}")
        if rep.get("aborted"):
            out.append(f"- STOPPED: {rep['aborted']}")
        if rep.get("restored"):
            out.append("- restored: " + "; ".join(rep["restored"]))
        out.append("")
    rows, backends = [], []
    for it in items:
        if it["row"] not in rows:
            rows.append(it["row"])
        if it["run"] not in backends:
            backends.append(it["run"])
    if rows:
        out.append("## Rows")
        out.append("")
        out.append("| Row | " + " | ".join(f"`{b}`" for b in backends) + " |")
        out.append("|---|" + "---|" * len(backends))
        for row in rows:
            cells = []
            for b in backends:
                st = [i["status"] for i in items if i["row"] == row and i["run"] == b]
                cells.append(", ".join(st) or "-")
            out.append(f"| {row} | " + " | ".join(cells) + " |")
        out.append("")
    out.append("## Items")
    out.append("")
    for it in items:
        reason = (it.get("reason") or "").strip()
        out.append(f"- **{it['run']} / {it['item']}** {it['status']}" + (f": {reason}" if reason else ""))
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="one report out of the runs of a hardware-validation folder")
    ap.add_argument("run_dir", help="the folder the per-platform run folders are in")
    ap.add_argument("--title", default="qwen4moe hardware validation", help="the report's title")
    args = ap.parse_args(argv)
    root = Path(args.run_dir).expanduser()
    if not root.is_dir():
        print(f"collect: not a directory: {root}", file=sys.stderr)
        return 2
    runs = find_runs(root)
    if not runs:
        print(f"collect: no run report.json below {root}", file=sys.stderr)
        return 2
    items, counts, summaries = [], {}, []
    for name, d, rep in runs:
        rows_had = {it.get("row") for it in rep["items"]}
        run_items = [dict(it, run=name) for it in rep["items"]]
        # the plan rows this run did not measure, so that the run's own total is the whole of Step 9.2's matrix
        run_items += gaps(name, rep, rows_had)
        run_counts = {}
        for it in run_items:
            s = it.get("status", "?")
            run_counts[s] = run_counts.get(s, 0) + 1
            counts[s] = counts.get(s, 0) + 1
        items += run_items
        summaries.append({"run": name, "dir": str(d), "commit": rep.get("commit"),
                          "machine": rep.get("machine"), "counts": run_counts,
                          "aborted": rep.get("aborted"), "restored": rep.get("restored")})
    summary = {"title": args.title, "folder": str(root),
               "made": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "runs": summaries, "counts": counts, "items": items}
    (root / "report.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (root / "report.md").write_text(build_md(args.title, root, runs, items, counts), encoding="utf-8")
    print(f"report: {root / 'report.md'} ({', '.join(f'{k} {v}' for k, v in sorted(counts.items()))})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
