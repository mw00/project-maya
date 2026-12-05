#!/usr/bin/env python3
"""tools/ci/prefill_report.py - turn engine logs into a prefill comparison table (#1447's speed-up request).

Parses `glm prefill:` and `glm vram:` lines from one or more logs.  Nothing is measured here: the numbers are the
engine's own, with the hardware and the setting written beside them.  Use it to compare a baseline with a setting,
e.g. MAYA_GLM_PREFILL_MIN_CHUNKS=4,512, on the same prompt and the same cards.

    python tools/ci/prefill_report.py --log baseline=/tmp/stall/baseline/engine.log \
        --log chunks=/tmp/stall/chunks/engine.log --out /tmp/prefill

Writes prefill.tsv (one row per `glm prefill:` line) and prefill.md (one table per label, with the mean speed,
the largest per-GPU hop and the smallest free VRAM seen in that label's logs).
"""
from __future__ import annotations

import argparse
import re
import statistics
from pathlib import Path

PREFILL = re.compile(
    r"glm prefill: (?P<tokens>\d+) tokens in (?P<ms>[\d.]+) ms \((?P<ms_tok>[\d.]+) ms/token, (?P<tok_s>[\d.]+) tok/s\), "
    r"(?P<chunks>\d+) chunk of (?P<chunk_tokens>\d+) tokens \| (?P<parts>.*)")
PART = re.compile(r"CUDA(?P<gpu>\d+) (?P<ms>[\d.]+) ms")
HOP = re.compile(r"hop in (?P<ms>[\d.]+) ms")
VRAM = re.compile(r"glm vram: prompt (?P<tokens>\d+) tokens read in (?P<s>[\d.]+) s; VRAM free CUDA\d+ (?P<gb>[\d.]+) of")
V_FREE = re.compile(r"(?:VRAM free )?CUDA(?P<gpu>\d+) (?P<gb>[\d.]+) of")


def parse(path: Path, label: str) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    vram_events = [(i, VRAM.search(ln).groupdict(), ln) for i, ln in enumerate(lines) if VRAM.search(ln)]
    rows: list[dict] = []
    for i, ln in enumerate(lines):
        m = PREFILL.search(ln)
        if not m:
            continue
        parts = [(int(x["gpu"]), float(x["ms"])) for x in PART.finditer(m["parts"])]
        hops = [float(x["ms"]) for x in HOP.finditer(m["parts"])]
        vm = next((e for e in reversed(vram_events) if e[0] <= i), None)   # the last VRAM line before this read
        free = [float(x["gb"]) for x in V_FREE.finditer(vm[2])] if vm else []
        rows.append({"label": label, "log": path.name, "tokens": int(m["tokens"]), "ms": float(m["ms"]),
                     "ms_per_token": float(m["ms_tok"]), "tok_s": float(m["tok_s"]), "chunks": int(m["chunks"]),
                     "chunk_tokens": int(m["chunk_tokens"]), "parts_ms": ",".join(f"{g}:{v:g}" for g, v in parts),
                     "hop_max_ms": max(hops) if hops else 0.0, "prompt_read_s": float(vm[1]["s"]) if vm else "",
                     "vram_min_gb": min(free) if free else ""})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", action="append", required=True, metavar="NAME=FILE")
    ap.add_argument("--out", default="", help="folder for prefill.tsv and prefill.md")
    a = ap.parse_args()
    rows: list[dict] = []
    for spec in a.log:
        name, path = spec.split("=", 1)
        rows += parse(Path(path), name)
    out = Path(a.out) if a.out else Path.cwd()
    out.mkdir(parents=True, exist_ok=True)
    cols = ["label", "log", "tokens", "ms", "ms_per_token", "tok_s", "chunks", "chunk_tokens", "parts_ms",
            "hop_max_ms", "prompt_read_s", "vram_min_gb"]
    with (out / "prefill.tsv").open("w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    md = ["# Prefill from the engine's own lines", "", "Numbers are the engine's; each row names the log it came from.",
          "", "| label | tokens | chunk | tok/s | ms/token | hop max ms | VRAM free min GB |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        md.append(f"| {r['label']} | {r['tokens']} | {r['chunk_tokens']} | {r['tok_s']:g} | "
                  f"{r['ms_per_token']:g} | {r['hop_max_ms']:g} | {r['vram_min_gb']} |")
    md += ["", "## Means by label", "", "| label | runs | mean tok/s | mean hop max ms |",
           "| --- | ---: | ---: | ---: |"]
    labels = sorted({r["label"] for r in rows})
    for name in labels:
        x = [r for r in rows if r["label"] == name]
        md.append(f"| {name} | {len(x)} | {statistics.mean(r['tok_s'] for r in x):.1f} | "
                  f"{statistics.mean(r['hop_max_ms'] for r in x):.1f} |")
    (out / "prefill.md").write_text("\n".join(md) + "\n")
    print(f"prefill: {len(rows)} lines from {len(a.log)} logs -> {out / 'prefill.tsv'}, {out / 'prefill.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
