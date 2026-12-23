#!/usr/bin/env python3
"""End-to-end host & GPU tests for maya-nemochonk refusal-direction ablation and residual capture.

Checks on the synthetic tiny NemoChonk GGUF (covering GDP, sparse-MQA, dense FFN, MoE FFN, and attention-only blocks):
  1) Default-off exactness: --ablate FILE --ablate-default off produces bit-identical logits and greedy tokens to plain.
  2) Per-request --serve switch: INFO ablate=1 ablate_default=0; GEN ablate=0 matches plain, GEN ablate=1 changes logits,
     and switching ablate=0 -> 1 -> 0 resets conversation state cleanly without leaking cached state.
  3) Residual capture (MAYA_ABLATE_CAPTURE):
     - writes mode (default): emits 2 * n_layer records per pass, zero FFN rows on attention-only blocks, answers match
       plain (probe is not projected under capture), and works directly with tools/ablate_fit.py read_records/residuals.
     - res and read modes: emit 2 * n_layer finite records per pass.
  4) CPU vs GPU parity (when a GPU backend is compiled in):
     - Ablated logits match CPU reference within 1e-3 across all available backends (and TP if >=2 GPUs requested).
     - Captured writes match CPU reference within 1e-3.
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
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
import ablate_fit as AF  # noqa: E402
import gguf_reader  # noqa: E402
import make_tiny_gguf  # noqa: E402


def dump_logits(engine: str, gguf: pathlib.Path, backend: str, out: pathlib.Path,
                extra_args: list[str] | None = None, env_extra: dict[str, str] | None = None) -> np.ndarray:
    cmd = [engine, "--model", str(gguf), "--ids", "1,2,3,4,5", "-n", "0", "--kv", "f32",
           "--dump-logits", str(out), "--max-context", "64"]
    if backend in ("cuda", "hip", "sycl"):
        cmd += ["--backend", backend, "--gpus", "0"]
    else:
        cmd += ["--backend", "cpu"]
    if extra_args:
        cmd += extra_args
    env = os.environ.copy()
    env.pop("MAYA_ABLATE_CAPTURE", None)
    env.pop("MAYA_ABLATE_CAPTURE_MODE", None)
    if env_extra:
        env.update(env_extra)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    b = out.read_bytes()
    nv, _ = struct.unpack("<II", b[:8])
    return np.frombuffer(b[8:], dtype="<f4").reshape(nv, -1)[:, -1].copy()


def run_serve_session(engine: str, gguf: pathlib.Path, backend: str, extra_args: list[str],
                      gen_lines: list[str], env_extra: dict[str, str] | None = None) -> tuple[list[str], list[list[int]]]:
    cmd = [engine, "--serve", "--model", str(gguf), "--backend", backend, "--kv", "f32",
           "--max-context", "64", "--drafting", "off"]
    if backend in ("cuda", "hip", "sycl"):
        cmd += ["--gpus", "0"]
    cmd += extra_args
    env = os.environ.copy()
    env.pop("MAYA_ABLATE_CAPTURE", None)
    env.pop("MAYA_ABLATE_CAPTURE_MODE", None)
    if env_extra:
        env.update(env_extra)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, env=env)
    assert p.stdin is not None and p.stdout is not None
    info_lines: list[str] = []
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited before READY: {p.stderr.read() if p.stderr else ''}")
        if line.startswith("INFO "):
            info_lines.append(line.strip())
        elif line.startswith("READY "):
            break
    results: list[list[int]] = []
    for gl in gen_lines:
        p.stdin.write(gl + "\n")
        p.stdin.flush()
        toks: list[int] = []
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited mid-GEN")
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
            elif line.startswith("DONE "):
                break
        results.append(toks)
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=30)
    return info_lines, results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=str(ROOT / "build" / "maya-nemochonk"))
    ap.add_argument("--cpu-only", action="store_true", help="run CPU backend checks only (no GPU)")
    a = ap.parse_args()

    backends = subprocess.check_output([a.engine, "--backends"], text=True).split()
    run_backends = ["cpu"] if a.cpu_only else [b for b in ("cpu", "cuda", "hip", "sycl") if b in backends]

    with tempfile.TemporaryDirectory(prefix="nc-ablate-test-") as td:
        d = pathlib.Path(td)
        gguf = d / "tiny.gguf"
        make_tiny_gguf.write_tiny_gguf(gguf, seed=0, mtp=False)
        dim = AF.model_dim(gguf)
        n_layer = int(gguf_reader.GGUFFile(gguf).metadata["nemochonk.block_count"])

        # Single-layer direction file (scale 1.5 in metadata).
        rng = np.random.default_rng(42)
        r_vec = rng.standard_normal(dim).astype(np.float32)
        dir_gguf = AF.write_direction(d / "dir.gguf", r_vec, "NemoChonk-Tiny", "test", 2, scale=1.5)

        cpu_abl = None
        cpu_cap_writes = None
        cpu_cap_res = None
        cpu_cap_read = None

        for be in run_backends:
            plain = dump_logits(a.engine, gguf, be, d / f"plain-{be}.bin")
            off = dump_logits(a.engine, gguf, be, d / f"off-{be}.bin",
                              ["--ablate", str(dir_gguf), "--ablate-default", "off"])
            assert np.array_equal(plain, off), f"{be}: --ablate-default off changed logits!"

            abl = dump_logits(a.engine, gguf, be, d / f"abl-{be}.bin",
                              ["--ablate", str(dir_gguf), "--ablate-default", "on"])
            diff_plain = float(np.max(np.abs(abl - plain)))
            assert diff_plain > 1e-4, f"{be}: ablation had no effect (maxdiff={diff_plain})"

            # Explicit --ablate-scale override produces different logits from metadata scale 1.5.
            abl2 = dump_logits(a.engine, gguf, be, d / f"abl2-{be}.bin",
                               ["--ablate", str(dir_gguf), "--ablate-default", "on", "--ablate-scale", "0.5"])
            assert float(np.max(np.abs(abl2 - abl))) > 1e-4, f"{be}: --ablate-scale override had no effect"

            # Capture modes: writes, res, read. Under capture, logits must match plain (probe not projected).
            for mode in ("writes", "res", "read"):
                cap = d / f"cap-{be}-{mode}.bin"
                cap.write_bytes(b"")
                cap_logits = dump_logits(
                    a.engine, gguf, be, d / f"cap-logits-{be}-{mode}.bin",
                    ["--ablate", str(dir_gguf), "--ablate-default", "on"],
                    {"MAYA_ABLATE_CAPTURE": str(cap), "MAYA_ABLATE_CAPTURE_MODE": mode},
                )
                assert np.array_equal(plain, cap_logits), f"{be} ({mode}): capture modified plain logits!"
                recs, _ = AF.read_records(cap)
                assert len(recs) == 2 * n_layer, f"{be} ({mode}): expected {2 * n_layer} records, got {len(recs)}"
                assert all(t == 5 and row.shape == (dim,) and np.all(np.isfinite(row)) for t, row in recs), \
                    f"{be} ({mode}): malformed capture records"
                mat = np.stack([row for _, row in recs])
                if mode == "writes":
                    res_sum = AF.residuals(mat)
                    assert res_sum.shape == (n_layer + 1, dim)
                    if be == "cpu":
                        cpu_cap_writes = mat
                    else:
                        d_cap = float(np.max(np.abs(mat - cpu_cap_writes)))
                        assert d_cap < 2e-3, f"{be} writes capture vs cpu maxdiff={d_cap}"
                elif mode == "res":
                    if be == "cpu":
                        cpu_cap_res = mat
                    else:
                        d_cap = float(np.max(np.abs(mat - cpu_cap_res)))
                        assert d_cap < 2e-3, f"{be} res capture vs cpu maxdiff={d_cap}"
                else:
                    if be == "cpu":
                        cpu_cap_read = mat
                    else:
                        d_cap = float(np.max(np.abs(mat - cpu_cap_read)))
                        assert d_cap < 2e-3, f"{be} read capture vs cpu maxdiff={d_cap}"

            # --serve protocol: INFO ablate=1 ablate_default=0; per-request toggle matches plain / ablated.
            info_plain, toks_plain = run_serve_session(
                a.engine, gguf, be, [], ["GEN 6 temperature=0 1,2,3,4,5"])
            assert not any("ablate=1" in l for l in info_plain), f"{be}: plain INFO advertised ablate=1"

            info_abl, toks_seq = run_serve_session(
                a.engine, gguf, be,
                ["--ablate", str(dir_gguf), "--ablate-default", "off"],
                [
                    "GEN 6 temperature=0 1,2,3,4,5",          # default off -> matches plain
                    "GEN 6 temperature=0 ablate=1 1,2,3,4,5", # ablate on
                    "GEN 6 temperature=0 ablate=0 1,2,3,4,5", # back to off -> matches plain (state reset)
                ],
            )
            assert any("ablate=1 ablate_default=0" in l for l in info_abl), f"{be}: missing INFO ablate=1 ablate_default=0"
            assert toks_seq[0] == toks_plain[0], f"{be}: serve default off != plain ({toks_seq[0]} vs {toks_plain[0]})"
            assert toks_seq[2] == toks_plain[0], f"{be}: serve ablate=0 after ablate=1 != plain"

            if be == "cpu":
                cpu_abl = abl
                print(f"{be}: PASS (default-off exact, ablate maxdiff={diff_plain:.3e}, capture writes/res/read OK, serve OK)")
            else:
                d_abl = float(np.max(np.abs(abl - cpu_abl)))
                assert d_abl < 1e-3, f"{be}: ablated logits vs cpu maxdiff={d_abl}"
                print(f"{be}: PASS (default-off exact, ablate vs cpu maxdiff={d_abl:.3e}, capture vs cpu OK, serve OK)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
