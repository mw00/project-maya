#!/usr/bin/env python3
"""The engine on an MTP drafter whose routed experts tools/nemochonk/mtp_exl3.cpp re-quantised to EXL3.

A tiny NemoChonk trunk and its MXFP4 drafter sidecar (make_tiny_gguf, experts 128 -> 256: whole 128-blocks), the
sidecar converted at K = 4 and K = 2 (and with --drop-embd-head), and nc_test_mtp run on each pairing: it loads the
drafter, checks its draft row and drafts on every backend it was built with, and that speculative decoding with the
drafter gives the tokens of plain decoding. The K = 4 drafter's row must match the MXFP4 one's closely (its experts are
the same weights to ~0.5 % squared error) and pick the same token; the K = 2 row is reported.

  test_mtp_exl3.py --tool build/nc_mtp_exl3 --mtp-test build/nc_test_mtp
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
import make_tiny_gguf  # noqa: E402


def run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        print(p.stdout)
        raise SystemExit("FAILED: " + " ".join(cmd))
    return p.stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", required=True)
    ap.add_argument("--mtp-test", required=True)
    a = ap.parse_args()
    ok = True
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        trunk = d / "tiny-trunk.gguf"
        side = d / "mtp" / "mtp-tiny-MXFP4.gguf"
        make_tiny_gguf.write_tiny_gguf(trunk, seed=0, mtp=True, mtp_sidecar=side,
                                       dims={"moe_latent": 128, "moe_intermediate": 256})
        rows = {}
        for tag, extra in (("mxfp4", None), ("k4", ["--bits", "4"]), ("k2", ["--bits", "2", "--drop-embd-head"])):
            f = side
            if extra is not None:
                f = d / "mtp" / f"mtp-tiny-{tag}.gguf"
                out = run([a.tool, "--src", str(side), "--out", str(f), "--threads", "2"] + extra)
                print(out.strip())
            dump = d / f"row-{tag}.bin"
            out = run([a.mtp_test, str(trunk), str(f), "--dump-row", str(dump)])
            print(f"[{tag}] " + " | ".join(line for line in out.splitlines() if "PASS" in line or "maxdiff" in line))
            rows[tag] = np.frombuffer(dump.read_bytes(), dtype="<f4")
        ref = rows["mxfp4"]
        span = float(ref.max() - ref.min())
        for tag, lim in (("k4", 0.05), ("k2", None)):
            r = rows[tag]
            diff = float(np.max(np.abs(r - ref)))
            same = int(r.argmax()) == int(ref.argmax())
            good = bool(np.all(np.isfinite(r))) and (lim is None or (diff <= lim * span and same))
            print(f"draft row {tag} vs MXFP4: max |diff| {diff:.4g} (logit span {span:.4g}), argmax "
                  f"{int(r.argmax())} vs {int(ref.argmax())}: {'ok' if good else 'FAIL'}")
            ok = ok and good
    print("test_mtp_exl3:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
