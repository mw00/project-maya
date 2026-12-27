#!/usr/bin/env python3
"""GPU parity test for Chunk-Parallel WY / UT GDP prefill (MAYA_NC_GDP_WY = off vs fp32 vs tc vs CPU).

Tests T = 16, 17, 32, 64, 100 (multi-chunk, partial tail chunks, >kBatchMax multi-call continuity)
plus --serve decode + MTP parity after a 64-token WY prefill.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
import make_tiny_gguf  # noqa: E402


def run_logits(engine: str, gguf: pathlib.Path, backend: str, ids: list[int],
               wy_mode: str | None = None, extra_env: dict[str, str] | None = None) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out = pathlib.Path(tf.name)
    try:
        cmd = [engine, "--model", str(gguf), "--ids", ",".join(map(str, ids)),
               "-n", "0", "--kv", "f32", "--dump-logits", str(out), "--max-context", "256",
               "--backend", backend]
        if backend in ("cuda", "hip", "sycl"):
            cmd += ["--gpus", "0"]
        env = os.environ.copy()
        if wy_mode is not None:
            env["MAYA_NC_GDP_WY"] = wy_mode
        if extra_env:
            env.update(extra_env)
        subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        b = out.read_bytes()
        nv, _ = struct.unpack("<II", b[:8])
        return np.frombuffer(b[8:], dtype="<f4").reshape(nv, -1)[:, -1].copy()
    finally:
        if out.exists():
            out.unlink()


def kl_div(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    p = p_logits.astype(np.float64)
    q = q_logits.astype(np.float64)
    p = p - np.max(p)
    q = q - np.max(q)
    lp = p - np.log(np.sum(np.exp(p)))
    lq = q - np.log(np.sum(np.exp(q)))
    return float(np.sum(np.exp(lp) * (lp - lq)))


def run_serve_gen(engine: str, gguf: pathlib.Path, backend: str, drafting: str,
                  gen_line: str, wy_mode: str) -> list[int]:
    cmd = [engine, "--serve", "--model", str(gguf), "--backend", backend, "--kv", "f32",
           "--max-context", "256", "--drafting", drafting, "--spec-min-p", "0"]
    if backend in ("cuda", "hip", "sycl"):
        cmd += ["--gpus", "0"]
    env = os.environ.copy()
    env["MAYA_NC_GDP_WY"] = wy_mode
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, env=env)
    assert p.stdin is not None and p.stdout is not None
    toks = []
    while True:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith("READY "):
            p.stdin.write(gen_line + "\n")
            p.stdin.flush()
            break
    while True:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith("T "):
            toks.append(int(line.split()[1]))
        elif line.startswith("DONE "):
            break
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=30)
    return toks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--backend", required=True, choices=["cuda", "hip", "sycl"])
    a = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="nc-gdp-wy-", ignore_cleanup_errors=True) as td:
        d = pathlib.Path(td)
        gguf = d / "tiny_gdp.gguf"
        make_tiny_gguf.write_tiny_gguf(gguf, seed=7, mtp=True)

        ok = True
        rng = np.random.default_rng(123)
        mode_cfgs: list[tuple[str, str, dict[str, str]]] = [
            ("fp32",     "fp32", {"MAYA_NC_GDP_WY_T32": "0"}),
            ("fp32_t32", "fp32", {"MAYA_NC_GDP_WY_T32": "1"}),
        ]
        if a.backend != "sycl":
            mode_cfgs.append(("ozaki", "ozaki", {}))
            if a.backend == "cuda":
                mode_cfgs.append(("ozaki16", "ozaki16", {}))
            mode_cfgs.append(("tc", "tc", {}))
        for T in (16, 17, 32, 64, 100):
            ids = [int(x) for x in rng.integers(1, 31, size=T)]
            cpu_l = run_logits(a.engine, gguf, "cpu", ids)
            off_l = run_logits(a.engine, gguf, a.backend, ids, "off")
            for label, mode, extra in mode_cfgs:
                wy_l = run_logits(a.engine, gguf, a.backend, ids, mode, extra)
                d_cpu = float(np.max(np.abs(wy_l - cpu_l)))
                d_off = float(np.max(np.abs(wy_l - off_l)))
                kl_off = kl_div(off_l, wy_l)
                same = (int(wy_l.argmax()) == int(off_l.argmax()) == int(cpu_l.argmax()))
                tol = 5e-4 if mode in ("fp32", "ozaki", "ozaki16") else 5e-2
                passed = same and (d_off < tol) and np.isfinite(d_off)
                print(f"[{a.backend}] T={T:3d} mode={label:8s} | argmax cpu={cpu_l.argmax()} off={off_l.argmax()} wy={wy_l.argmax()} | "
                      f"max_vs_off={d_off:.2e} max_vs_cpu={d_cpu:.2e} kl={kl_off:.2e} -> {'PASS' if passed else 'FAIL'}")
                ok = ok and passed

        # Serve continuity + MTP parity after 64-token WY prefill
        prompt64 = ",".join(str(int(x)) for x in rng.integers(1, 31, size=64))
        ref_toks = run_serve_gen(a.engine, gguf, a.backend, "off", f"GEN 16 temperature=0 {prompt64}", "off")
        modes = ["fp32"] if a.backend == "sycl" else (["fp32", "ozaki", "ozaki16", "tc"] if a.backend == "cuda" else ["fp32", "ozaki", "tc"])
        for mode in modes:
            wy_off = run_serve_gen(a.engine, gguf, a.backend, "off", f"GEN 16 temperature=0 {prompt64}", mode)
            wy_mtp = run_serve_gen(a.engine, gguf, a.backend, "mtp",
                                   f"GEN 16 temperature=0 spec=4 spec_n_min=3 spec_min_p=0 {prompt64}", mode)
            passed = (wy_off == ref_toks) and (wy_mtp == wy_off) and len(wy_off) == 16
            print(f"[{a.backend}] serve64+16 mode={mode:4s} | eq_ref={wy_off==ref_toks} off==mtp={wy_mtp==wy_off} -> {'PASS' if passed else 'FAIL'}")
            ok = ok and passed

        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
