#!/usr/bin/env python3
"""Flash-prep checks on the tiny synthetic NemoChonk, CPU only (no GPU is touched: CUDA_VISIBLE_DEVICES is emptied).

  python tests/nemochonk/test_flash_prep.py --engine BUILD/maya-nemochonk --mtp-test BUILD/nc_test_mtp
         [--base-engine BASE/maya-nemochonk --base-mtp-test BASE/nc_test_mtp]

For both GGUF layouts (blk.N, written by make_tiny_gguf.write_tiny_gguf, and the consolidated "mistral" layout of the
Maya GGUFs, make_tiny_gguf.write_tiny_mistral_gguf):
  1. Nano (no decay bound, MTP with shortcut): trunk logits and the MTP draft row match ref_nemochonk.py, and, given a
     base build, are byte-identical to it.
  2. GDP decay lower bound (params.gdp.decay.lower_bound / ssm.decay_min): -20 (Flash's value) and -0.05 (active on
     this tiny model's decays): the engine matches ref_nemochonk.py, which applies max(g, bound); with -0.05 the
     logits differ from the unbounded model's (the bound is applied).
  3. MTP MoE without shortcut (params.mtp.shortcut_moe false, no shortcut_moe_pre_norm, as Flash): the model loads
     and the MTP draft row matches ref_nemochonk.py (router and latent down from the ffn-normed state).
"""
from __future__ import annotations

import argparse
import gc
import os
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

ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="")
PROMPT = [1, 2, 3, 4, 5]


def engine_logits(engine: str, gguf: pathlib.Path, out: pathlib.Path) -> bytes:
    subprocess.run([engine, "--model", str(gguf), "--ids", ",".join(map(str, PROMPT)), "-n", "0", "--kv", "f32",
                    "--dump-logits", str(out), "--max-context", "64", "--cpu-threads", "2"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV)
    return out.read_bytes()


def last_row(b: bytes) -> np.ndarray:
    nv, _ = struct.unpack("<II", b[:8])
    return np.frombuffer(b[8:], dtype="<f4").reshape(-1, nv)[-1]


def mtp_row(mtp_test: str, gguf: pathlib.Path, out: pathlib.Path) -> bytes:
    # a CPU-only build stops after the CPU checks; a GPU build would go on to the GPU, which is hidden here, so its
    # exit code is ignored once the CPU row is written
    subprocess.run([mtp_test, str(gguf), "--dump-row", str(out)], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, env=ENV)
    if not out.exists():
        raise RuntimeError(f"{mtp_test} wrote no MTP row for {gguf}")
    return out.read_bytes()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--mtp-test", required=True)
    ap.add_argument("--base-engine", default=None)
    ap.add_argument("--base-mtp-test", default=None)
    a = ap.parse_args()
    ok = True

    def check(cond: bool, what: str) -> None:
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + what)
        ok = ok and cond

    writers = {"blk": make_tiny_gguf.write_tiny_gguf, "mistral": make_tiny_gguf.write_tiny_mistral_gguf}
    with tempfile.TemporaryDirectory(prefix="nc-flashprep-", ignore_cleanup_errors=True) as td:
        d = pathlib.Path(td)
        for layout, wr in writers.items():
            cases = [("nano", None, True), ("lb-20", -20.0, True), ("lb-0.05", -0.05, True), ("noshortcut", None, False)]
            rows = {}
            for name, lb, shortcut in cases:
                tag = f"{layout}/{name}"
                gguf, ckpt = d / f"{layout}-{name}.gguf", d / f"{layout}-{name}-ckpt"
                wr(gguf, seed=0, write_checkpoint=ckpt, mtp=True, gdp_decay_lower_bound=lb, mtp_shortcut=shortcut)
                mref = R.NemoChonk(ckpt)
                ref = mref.forward(PROMPT).astype(np.float32)[:, -1]
                ref_mtp = mref.mtp_logits(mref.h_nextn, PROMPT[1:] + [int(ref.argmax())]).astype(np.float32)[:, -1]
                b = engine_logits(a.engine, gguf, d / f"{layout}-{name}.bin")
                eng = last_row(b)
                rows[name] = eng
                diff = float(np.max(np.abs(eng - ref)))
                check(int(eng.argmax()) == int(ref.argmax()) and diff < 1e-3,
                      f"{tag}: trunk logits vs ref_nemochonk maxdiff {diff:.2e}")
                mb = mtp_row(a.mtp_test, gguf, d / f"{layout}-{name}.mtp")
                em = np.frombuffer(mb, dtype="<f4")
                mdiff = float(np.max(np.abs(em - ref_mtp)))
                check(int(em.argmax()) == int(ref_mtp.argmax()) and mdiff < 1e-3,
                      f"{tag}: MTP draft row vs ref_nemochonk maxdiff {mdiff:.2e}")
                if a.base_engine and name == "nano":
                    bb = engine_logits(a.base_engine, gguf, d / f"{layout}-{name}-base.bin")
                    check(bb == b, f"{tag}: trunk logits byte-identical to the base build")
                if a.base_mtp_test and name == "nano":
                    bm = mtp_row(a.base_mtp_test, gguf, d / f"{layout}-{name}-base.mtp")
                    check(bm == mb, f"{tag}: MTP draft row byte-identical to the base build")
                del mref
                gc.collect()
            dl = float(np.max(np.abs(rows["lb-0.05"] - rows["nano"])))
            check(dl > 1e-4, f"{layout}: the -0.05 bound changes the logits (max change {dl:.2e})")
            d20 = float(np.max(np.abs(rows["lb-20"] - rows["nano"])))
            print(f"     {layout}: the -20 bound changes the logits by {d20:.2e} (decays this tiny model reaches "
                  f"are above -20)")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
