#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/backend-table.md
"""CUDA sm_80/sm_86/sm_120 resource-usage, spill, and ptxas-warning auditor."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ENTRY_RE = re.compile(r"Compiling entry function '([^']+)' for '(sm_\d+)'")
SPILL_RE = re.compile(r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads")
REG_RE = re.compile(r"Used\s+(\d+)\s+registers")
CUOBJ_FUNC_RE = re.compile(r"Function\s+([^:]+):")
CUOBJ_RES_RE = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)")
CUOBJ_ARCH_RE = re.compile(r"arch\s*=\s*(sm_\d+)")


def parse_ptxas_log(text: str) -> Dict[str, Any]:
    kernels: List[Dict[str, Any]] = []
    warnings: List[str] = []
    cur: Optional[Dict[str, Any]] = None
    for line in text.splitlines():
        if "warning:" in line.lower():
            warnings.append(line.strip())
        m = ENTRY_RE.search(line)
        if m:
            cur = {
                "name": m.group(1),
                "arch": m.group(2),
                "stack": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "registers": 0,
            }
            kernels.append(cur)
            continue
        if cur is None:
            continue
        ms = SPILL_RE.search(line)
        if ms:
            cur["stack"] = int(ms.group(1))
            cur["spill_stores"] = int(ms.group(2))
            cur["spill_loads"] = int(ms.group(3))
            continue
        mr = REG_RE.search(line)
        if mr:
            cur["registers"] = int(mr.group(1))
    spilling = [k for k in kernels if k["spill_stores"] > 0 or k["spill_loads"] > 0]
    return {
        "total_entries": len(kernels),
        "spilling_entries": spilling,
        "warnings": sorted(set(warnings)),
    }


def inspect_binary_resources(binary: Path, cuobjdump: str = "cuobjdump") -> Dict[str, Any]:
    proc = subprocess.run(
        [cuobjdump, "--dump-resource-usage", str(binary)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cuobjdump failed on {binary}: {proc.stderr.strip()}")
    arch = "unknown"
    fn = ""
    records: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        ma = CUOBJ_ARCH_RE.search(line)
        if ma:
            arch = ma.group(1)
        mf = CUOBJ_FUNC_RE.search(line)
        if mf:
            fn = mf.group(1).strip()
        mr = CUOBJ_RES_RE.search(line)
        if mr and fn:
            records.append({
                "arch": arch,
                "name": fn,
                "registers": int(mr.group(1)),
                "stack": int(mr.group(2)),
                "shared": int(mr.group(3)),
                "local": int(mr.group(4)),
            })
            fn = ""
    local_nonzero = [r for r in records if r["local"] > 0]
    by_arch: Dict[str, int] = {}
    for r in records:
        by_arch[r["arch"]] = by_arch.get(r["arch"], 0) + 1
    return {
        "binary": str(binary),
        "total_kernels": len(records),
        "by_arch": by_arch,
        "local_nonzero": local_nonzero,
        "peak_registers": max((r["registers"] for r in records), default=0),
        "peak_shared": max((r["shared"] for r in records), default=0),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit CUDA sm_80/sm_86/sm_120 spills and resource usage")
    parser.add_argument("--binary", help="CUDA shared library or object to scan with cuobjdump --dump-resource-usage")
    parser.add_argument("--ptxas-log", help="ptxas -v build log to scan for spills and warnings")
    parser.add_argument("--cuobjdump", default="cuobjdump", help="path to cuobjdump")
    parser.add_argument("--filter", default="", help="only check kernels whose name matches this regex")
    parser.add_argument("--fail-on-spill", action="store_true", help="exit 1 if any matched kernel spills")
    parser.add_argument("--json", action="store_true", dest="json_out", help="emit JSON report")
    args = parser.parse_args(argv)

    filt = re.compile(args.filter) if args.filter else None
    report: Dict[str, Any] = {}
    spills_found = 0

    if args.binary:
        res = inspect_binary_resources(Path(args.binary), cuobjdump=args.cuobjdump)
        if filt:
            res["local_nonzero"] = [r for r in res["local_nonzero"] if filt.search(r["name"])]
        report["cuobjdump"] = res
        spills_found += len(res["local_nonzero"])

    if args.ptxas_log:
        ptx = parse_ptxas_log(Path(args.ptxas_log).read_text(encoding="utf-8", errors="replace"))
        if filt:
            ptx["spilling_entries"] = [r for r in ptx["spilling_entries"] if filt.search(r["name"])]
        report["ptxas"] = ptx
        spills_found += len(ptx["spilling_entries"])

    if args.json_out:
        print(json.dumps(report, indent=2))
    else:
        if "cuobjdump" in report:
            c = report["cuobjdump"]
            print(f"cuobjdump: {c['total_kernels']} kernels {c['by_arch']} peak_reg={c['peak_registers']} "
                  f"peak_shared={c['peak_shared']}B local>0={len(c['local_nonzero'])}")
            for r in c["local_nonzero"][:25]:
                print(f"  LOCAL>0 {r['arch']} {r['name']} reg={r['registers']} local={r['local']} stack={r['stack']}")
        if "ptxas" in report:
            p = report["ptxas"]
            print(f"ptxas: {p['total_entries']} entries spilling={len(p['spilling_entries'])} "
                  f"warnings={len(p['warnings'])}")
            for r in p["spilling_entries"][:25]:
                print(f"  SPILL {r['arch']} {r['name']} reg={r['registers']} "
                      f"stores={r['spill_stores']} loads={r['spill_loads']} stack={r['stack']}")

    return 1 if (args.fail_on_spill and spills_found > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
