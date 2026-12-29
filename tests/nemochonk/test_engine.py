#!/usr/bin/env python3
"""Parity test of maya-nemochonk (CPU and CUDA) on the tiny synthetic NemoChonk GGUF (trunk + MTP).

Builds the tiny GGUF/checkpoint with tools/nemochonk/make_tiny_gguf.py, runs:
  1) Trunk logits parity against tests/nemochonk/ref_nemochonk.py
  2) Inline MTP + sidecar mtp-*.gguf tests via nc_test_mtp (CPU & CUDA parity + spec_decoder + restore points)
  3) --serve protocol test with MTP enabled (GEN spec=4 spec_mtp=1 vs spec=1)
"""
from __future__ import annotations

import argparse
import gc
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
sys.path.insert(0, str(ROOT / "tests" / "nemochonk"))
import make_tiny_gguf  # noqa: E402
import ref_nemochonk as R  # noqa: E402


def run_serve_gen(engine: str, gguf: pathlib.Path, backend: str, mtp_arg: pathlib.Path | None,
                  drafting: str, gen_line: str) -> tuple[list[int], str]:
    cmd = [engine, "--serve", "--model", str(gguf), "--backend", backend, "--kv", "f32",
           "--max-context", "64", "--drafting", drafting, "--spec-min-p", "0"]
    if backend in ("cuda", "hip", "sycl"):
        cmd += ["--gpus", "0"]
    if mtp_arg is not None:
        cmd += ["--mtp", str(mtp_arg)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert p.stdin is not None and p.stdout is not None
    toks = []
    dp_line = ""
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
        elif line.startswith("DP "):
            dp_line = line.strip()
        elif line.startswith("DONE "):
            break
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=30)
    return toks, dp_line


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=str(ROOT / "build" / "maya-nemochonk"))
    ap.add_argument("--mtp-test", default=str(pathlib.Path(ROOT / "build" / "nc_test_mtp")))
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="nc-test-", ignore_cleanup_errors=True) as td:
        d = pathlib.Path(td)
        gguf, ckpt = d / "tiny.gguf", d / "ckpt"
        make_tiny_gguf.write_tiny_gguf(gguf, seed=0, write_checkpoint=ckpt, mtp=True)
        mref = R.NemoChonk(ckpt)
        ref = mref.forward([1, 2, 3, 4, 5]).astype(np.float32)[:, -1]
        backends = subprocess.check_output([a.engine, "--backends"], text=True).split()
        ok = True
        for backend in [b for b in ("cpu", "cuda", "hip", "sycl") if b in backends]:
            out = d / f"logits-{backend}.bin"
            cmd = [a.engine, "--model", str(gguf), "--ids", "1,2,3,4,5", "-n", "0", "--kv", "f32",
                   "--dump-logits", str(out), "--max-context", "64"]
            if backend in ("cuda", "hip", "sycl"):
                cmd += ["--backend", backend, "--gpus", "0"]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            b = out.read_bytes()
            nv, _ = struct.unpack("<II", b[:8])
            eng = np.frombuffer(b[8:], dtype="<f4").reshape(nv, -1)[:, -1]
            diff = float(np.max(np.abs(eng - ref)))
            same = int(eng.argmax()) == int(ref.argmax())
            print(f"{backend}: trunk argmax ref={ref.argmax()} engine={eng.argmax()} maxdiff={diff:.3e}")
            ok = ok and same and diff < 1e-3

        # Sidecar MTP test (auto-discovery + explicit) + Python ref_nemochonk MTP logits parity
        trunk_gguf = d / "tiny-trunk.gguf"
        sidecar_gguf = d / "mtp-tiny-trunk.gguf"
        make_tiny_gguf.write_tiny_gguf(trunk_gguf, seed=0, mtp=True, mtp_sidecar=sidecar_gguf)
        if pathlib.Path(a.mtp_test).exists():
            mtp_dump = d / "mtp-row.bin"
            print("Running nc_test_mtp (inline)...")
            subprocess.run([a.mtp_test, str(gguf), "--dump-row", str(mtp_dump)], check=True)
            next_tok = int(ref.argmax())
            ref_mtp = mref.mtp_logits(mref.h_nextn, [2, 3, 4, 5, next_tok]).astype(np.float32)[:, -1]
            eng_mtp = np.frombuffer(mtp_dump.read_bytes(), dtype="<f4")
            mtp_diff = float(np.max(np.abs(eng_mtp - ref_mtp)))
            print(f"ref vs engine mtp_row argmax ref={ref_mtp.argmax()} engine={eng_mtp.argmax()} maxdiff={mtp_diff:.3e}")
            ok = ok and (int(ref_mtp.argmax()) == int(eng_mtp.argmax())) and (mtp_diff < 1e-3)
            print("Running nc_test_mtp (sidecar auto-discovery)...")
            subprocess.run([a.mtp_test, str(trunk_gguf)], check=True)
            print("Running nc_test_mtp (explicit --mtp)...")
            subprocess.run([a.mtp_test, str(trunk_gguf), str(sidecar_gguf)], check=True)
            # #2052: sidecar carrying identical token_embd/output deduplicates to trunk; perturbed token_embd stays distinct
            dup_sidecar = d / "mtp-dup-globals.gguf"
            make_tiny_gguf.write_tiny_gguf(trunk_gguf, seed=0, mtp=True, mtp_sidecar=dup_sidecar,
                                           mtp_include_globals=True)
            print("Running nc_test_mtp (sidecar identical globals dedup #2052)...")
            subprocess.run([a.mtp_test, str(trunk_gguf), str(dup_sidecar), "--expect-dedup"], check=True)
            diff_sidecar = d / "mtp-diff-embd.gguf"
            make_tiny_gguf.write_tiny_gguf(trunk_gguf, seed=0, mtp=True, mtp_sidecar=diff_sidecar,
                                           mtp_include_globals=True, mtp_perturb_embd=True)
            print("Running nc_test_mtp (sidecar perturbed embd stays distinct #2052)...")
            subprocess.run([a.mtp_test, str(trunk_gguf), str(diff_sidecar), "--expect-distinct"], check=True)
            # Native Mistral sidecar with nemochonk.params.hybrid_layer_pattern and no duplicated globals
            nat_no_glob = d / "mtp-native-noglobals.gguf"
            make_tiny_gguf.write_tiny_gguf(trunk_gguf, seed=0, mtp=True, mtp_sidecar=nat_no_glob,
                                           mtp_native=True, mtp_pattern_key="nemochonk.params.hybrid_layer_pattern")
            print("Running nc_test_mtp (native sidecar params.hybrid_layer_pattern, inherited embd)...")
            subprocess.run([a.mtp_test, str(trunk_gguf), str(nat_no_glob), "--expect-native-mtp", "--expect-dedup"], check=True)
            # Native Mistral sidecar with perturbed tok_embeddings.weight (distinct bytes)
            nat_diff = d / "mtp-native-diff-embd.gguf"
            make_tiny_gguf.write_tiny_gguf(trunk_gguf, seed=0, mtp=True, mtp_sidecar=nat_diff,
                                           mtp_native=True, mtp_include_globals=True, mtp_perturb_embd=True)
            print("Running nc_test_mtp (native sidecar perturbed tok_embeddings stays distinct)...")
            subprocess.run([a.mtp_test, str(trunk_gguf), str(nat_diff), "--expect-native-mtp", "--expect-distinct"], check=True)
            # Native Mistral sidecar with missing required tensor must fail cleanly
            nat_missing = d / "mtp-native-missing-wq.gguf"
            make_tiny_gguf.write_tiny_gguf(trunk_gguf, seed=0, mtp=True, mtp_sidecar=nat_missing,
                                           mtp_native=True, mtp_omit_tensor="mtp_layers.0.attention.wq.weight")
            print("Running nc_test_mtp (native sidecar missing required tensor rejected)...")
            subprocess.run([a.mtp_test, str(trunk_gguf), str(nat_missing),
                            "--expect-fail", "mtp_layers.0.attention.wq.weight"], check=True)
            # Standard sidecar with native-named optional tok_embeddings.weight keeps standard metadata layout
            std_nat_embd = d / "mtp-std-native-embd.gguf"
            make_tiny_gguf.write_tiny_gguf(trunk_gguf, seed=0, mtp=True, mtp_sidecar=std_nat_embd,
                                           mtp_include_globals=True, mtp_global_embd_name="tok_embeddings.weight")
            print("Running nc_test_mtp (standard sidecar with optional tok_embeddings.weight)...")
            subprocess.run([a.mtp_test, str(trunk_gguf), str(std_nat_embd), "--expect-dedup"], check=True)

        # Serve protocol test with MTP
        for backend in [b for b in ("cpu", "cuda", "hip", "sycl") if b in backends]:
            plain_toks, _ = run_serve_gen(a.engine, trunk_gguf, backend, sidecar_gguf, "off",
                                          "GEN 10 temperature=0 1,2,3,4,5")
            mtp_toks, dp = run_serve_gen(a.engine, trunk_gguf, backend, None, "mtp",
                                         "GEN 10 temperature=0 spec=4 spec_n_min=3 spec_min_p=0 1,2,3,4,5")
            print(f"{backend} serve: plain={plain_toks} mtp={mtp_toks} ({dp})")
            ok = ok and len(plain_toks) == 10 and (plain_toks == mtp_toks) and ("ds_offered=" in dp)

        del mref
        gc.collect()
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
