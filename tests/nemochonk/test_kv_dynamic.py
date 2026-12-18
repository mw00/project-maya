#!/usr/bin/env python3
"""Unit & integration tests for NemoChonk dynamic KV (--kv auto) and KV streaming (--kv-streaming / --kv-resident).

Tests:
  1) --kv-convert-test: bit-for-bit f16 -> q8 in-place conversion == direct q8 write (CPU + GPU).
  2) Below threshold (--kv auto, MAYA_NC_KV_AUTO_THRESHOLD=64, total <= 64):
     bit-identical logits & greedy tokens to --kv f16 (one-shot + --serve plain/MTP).
  3) Crossing threshold (both during prefill and mid-decode) + multi-turn --serve restore points
     across the f16 -> q8 switch (including restoring a pre-switch f16 restore point onto a post-switch q8 seq).
  4) KV streaming (--kv-streaming on --kv-resident 32, GPU backends):
     - Window holds whole context (total <= 32): bit-identical logits to non-streaming --kv f16.
     - Ring wraps (total > 32): parity vs non-streaming for --kv f16 and --kv auto across the threshold.
     - --serve MTP exactness and restore-point rewind across ring wrap + f16 -> q8 switch.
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


def dump_logits(exe: str, gguf: pathlib.Path, backend: str, ids: list[int], n_pred: int,
                kv: str, extra: list[str], env_add: dict[str, str], out_path: pathlib.Path,
                gpus: str | None = None) -> tuple[list[int], np.ndarray]:
    cmd = [exe, "--model", str(gguf), "--backend", backend, "--kv", kv,
           "--max-context", "192", "--ids", ",".join(str(x) for x in ids),
           "-n", str(n_pred), "--greedy", "--no-stop", "--dump-logits", str(out_path)] + extra
    if backend != "cpu" and gpus is not None:
        cmd += ["--gpus", gpus]
    env = dict(os.environ, **env_add)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    out_ids: list[int] = []
    for line in r.stdout.splitlines():
        if line.startswith("ids "):
            rest = line[4:].strip()
            if rest:
                out_ids = [int(x) for x in rest.split(",")]
    raw = out_path.read_bytes()
    nv, _ = struct.unpack("<II", raw[:8])
    arr = np.frombuffer(raw[8:], dtype="<f4").reshape(-1, nv).copy()
    return out_ids, arr


class ServeProc:
    def __init__(self, exe: str, gguf: pathlib.Path, backend: str, kv: str, drafting: str,
                 extra: list[str], env_add: dict[str, str], gpus: str | None = None):
        cmd = [exe, "--serve", "--model", str(gguf), "--backend", backend, "--kv", kv,
               "--max-context", "192", "--drafting", drafting, "--spec-min-p", "0",
               "--prompt-cache", "8"] + extra
        if backend != "cpu" and gpus is not None:
            cmd += ["--gpus", gpus]
        env = dict(os.environ, **env_add)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, env=env)
        assert self.p.stdin is not None and self.p.stdout is not None
        while True:
            line = self.p.stdout.readline()
            if not line:
                err = self.p.stderr.read() if self.p.stderr else ""
                raise RuntimeError(f"serve exited before READY:\n{err}")
            if line.startswith("READY "):
                break

    def gen(self, line: str) -> tuple[list[int], str]:
        assert self.p.stdin is not None and self.p.stdout is not None
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        toks: list[int] = []
        dp = ""
        while True:
            out = self.p.stdout.readline()
            if not out:
                err = self.p.stderr.read() if self.p.stderr else ""
                raise RuntimeError(f"serve EOF during GEN:\n{err}")
            if out.startswith("T "):
                toks.append(int(out.split()[1]))
            elif out.startswith("DP "):
                dp = out.strip()
            elif out.startswith("ERR "):
                raise RuntimeError(f"serve returned {out.strip()}")
            elif out.startswith("DONE "):
                break
        return toks, dp

    def close(self) -> None:
        if self.p.poll() is None:
            try:
                assert self.p.stdin is not None
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
            except Exception:
                pass
            self.p.wait(timeout=30)


def run_backend(exe: str, gguf: pathlib.Path, backend: str, td: pathlib.Path,
                gpus: str | None = None) -> None:
    print(f"\n=== Testing backend={backend} gpus={gpus or 'default'} ===")

    # 1. Bit-exact conversion self-test
    cmd_conv = [exe, "--kv-convert-test", "--backend", backend]
    if backend != "cpu" and gpus is not None:
        cmd_conv += ["--gpus", gpus.split(",")[0]]
    r = subprocess.run(cmd_conv, capture_output=True, text=True, check=True)
    print(r.stdout.strip())
    assert "PASS" in r.stdout and "FAIL" not in r.stdout

    env_thr = {"MAYA_NC_KV_AUTO_THRESHOLD": "64", "MAYA_Q4_SNAPSHOT_EVERY": "16"}
    no_stream = ["--kv-streaming", "off"] if backend != "cpu" else []

    # 2. Below threshold: --kv auto MUST be bit-identical to --kv f16
    p_short = [1 + (i % 29) for i in range(24)]
    ids_f16, log_f16 = dump_logits(exe, gguf, backend, p_short, 8, "f16", no_stream, env_thr,
                                   td / f"{backend}_short_f16.bin", gpus=gpus)
    ids_auto, log_auto = dump_logits(exe, gguf, backend, p_short, 8, "auto", no_stream, env_thr,
                                     td / f"{backend}_short_auto.bin", gpus=gpus)
    assert ids_f16 == ids_auto, f"below-threshold token mismatch: {ids_f16} vs {ids_auto}"
    assert np.array_equal(log_f16, log_auto), (
        f"below-threshold logits NOT bit-identical: maxdiff={np.max(np.abs(log_f16 - log_auto))}"
    )
    print(f"[{backend}] below-threshold auto == f16: BIT-IDENTICAL ({len(ids_auto)} tokens, {log_auto.shape})")

    # 3. Crossing threshold during prefill (80 > 64) and mid-decode (58 + 14 = 72 > 64)
    p_long = [1 + ((i * 7 + 3) % 29) for i in range(80)]
    ids_long_f16, log_long_f16 = dump_logits(exe, gguf, backend, p_long, 8, "f16", no_stream, env_thr,
                                             td / f"{backend}_long_f16.bin", gpus=gpus)
    ids_long_auto, log_long_auto = dump_logits(exe, gguf, backend, p_long, 8, "auto", no_stream, env_thr,
                                               td / f"{backend}_long_auto.bin", gpus=gpus)
    diff_long = float(np.max(np.abs(log_long_f16 - log_long_auto)))
    assert np.all(np.isfinite(log_long_auto)) and len(ids_long_auto) == 8
    print(f"[{backend}] cross-prefill (80+8, thr=64): f16={ids_long_f16} auto={ids_long_auto} maxdiff={diff_long:.3e}")

    p_mid = [1 + ((i * 5 + 1) % 29) for i in range(58)]
    ids_mid_f16, log_mid_f16 = dump_logits(exe, gguf, backend, p_mid, 14, "f16", no_stream, env_thr,
                                           td / f"{backend}_mid_f16.bin", gpus=gpus)
    ids_mid_auto, log_mid_auto = dump_logits(exe, gguf, backend, p_mid, 14, "auto", no_stream, env_thr,
                                             td / f"{backend}_mid_auto.bin", gpus=gpus)
    # First 6 steps (positions 58..63) must be bit-identical to f16!
    assert np.array_equal(log_mid_f16[:6], log_mid_auto[:6]), (
        f"pre-switch mid-decode rows diverged: maxdiff={np.max(np.abs(log_mid_f16[:6] - log_mid_auto[:6]))}"
    )
    assert np.all(np.isfinite(log_mid_auto)) and len(ids_mid_auto) == 14
    print(f"[{backend}] cross-mid-decode (58+14, thr=64): pre-switch 6 rows BIT-IDENTICAL, post-switch finite OK")

    # 4. --serve: MTP exactness below threshold + multi-turn restore points across f16 -> q8 switch
    s_plain = ServeProc(exe, gguf, backend, "auto", "off", no_stream, env_thr, gpus=gpus)
    s_mtp = ServeProc(exe, gguf, backend, "auto", "mtp", no_stream, env_thr, gpus=gpus)
    try:
        # Turn 1: below threshold (24 + 12 = 36 < 64) -> MTP == plain exact
        p1 = ",".join(str(x) for x in p_short)
        t_plain, _ = s_plain.gen(f"GEN 12 temperature=0 no_stop=1 {p1}")
        t_mtp, dp = s_mtp.gen(f"GEN 12 temperature=0 no_stop=1 spec=4 spec_n_min=2 spec_min_p=0 {p1}")
        assert t_plain == t_mtp and len(t_plain) == 12, f"MTP mismatch below threshold: {t_plain} vs {t_mtp}"
        print(f"[{backend}] serve below-threshold MTP == plain: EXACT ({len(t_plain)} tokens, {dp})")

        # Turn 2: extend past threshold (80 + 10 = 90 > 64) -> switches to q8 in place
        p2_ids = p_short + [1 + ((i * 3 + 2) % 29) for i in range(56)]
        p2 = ",".join(str(x) for x in p2_ids)
        t2_plain, _ = s_plain.gen(f"GEN 10 temperature=0 no_stop=1 {p2}")
        t2_mtp, dp2 = s_mtp.gen(f"GEN 10 temperature=0 no_stop=1 spec=4 spec_n_min=2 spec_min_p=0 {p2}")
        assert t2_plain == t2_mtp and len(t2_plain) == 10, f"MTP mismatch post-switch: {t2_plain} vs {t2_mtp}"
        print(f"[{backend}] serve cross-threshold MTP == plain: EXACT ({len(t2_plain)} tokens, {dp2})")

        # Turn 3: rewind to pre-switch prefix (length 20 < 64) + different suffix -> tests restoring f16 RP onto q8 seq!
        p3_ids = p_short[:20] + [11, 12, 13, 14]
        p3 = ",".join(str(x) for x in p3_ids)
        t3_plain, _ = s_plain.gen(f"GEN 8 temperature=0 no_stop=1 {p3}")
        t3_mtp, _ = s_mtp.gen(f"GEN 8 temperature=0 no_stop=1 spec=4 spec_n_min=2 spec_min_p=0 {p3}")
        assert t3_plain == t3_mtp and len(t3_plain) == 8, f"post-rewind MTP mismatch: {t3_plain} vs {t3_mtp}"
        print(f"[{backend}] serve restore pre-switch RP onto q8 seq: OK (MTP==plain {len(t3_plain)} tokens)")

        # Turn 4: rewind to post-switch prefix (length 72 > 64) -> tests restoring q8 RP onto q8 seq!
        p4_ids = p2_ids[:72] + [19, 20, 21]
        p4 = ",".join(str(x) for x in p4_ids)
        t4_plain, _ = s_plain.gen(f"GEN 8 temperature=0 no_stop=1 {p4}")
        t4_mtp, _ = s_mtp.gen(f"GEN 8 temperature=0 no_stop=1 spec=4 spec_n_min=2 spec_min_p=0 {p4}")
        assert t4_plain == t4_mtp and len(t4_plain) == 8, f"post-q8-rewind MTP mismatch: {t4_plain} vs {t4_mtp}"
        print(f"[{backend}] serve restore post-switch RP onto q8 seq: OK (MTP==plain {len(t4_plain)} tokens)")
    finally:
        s_plain.close()
        s_mtp.close()

    # 5. GPU KV streaming tests (--kv-streaming on --kv-resident 32)
    if backend != "cpu":
        st_args = ["--kv-streaming", "on", "--kv-resident", "32"]

        # 5a. Context fits inside resident window (24 + 6 = 30 <= 32): BIT-IDENTICAL to non-streaming f16
        ids_st_s, log_st_s = dump_logits(exe, gguf, backend, p_short, 6, "f16", st_args, env_thr,
                                         td / f"{backend}_stream_short.bin", gpus=gpus)
        assert ids_st_s == ids_f16[:6], f"streaming-in-window token mismatch: {ids_st_s} vs {ids_f16[:6]}"
        assert np.array_equal(log_st_s, log_f16[:6]), (
            f"streaming-in-window NOT bit-identical: maxdiff={np.max(np.abs(log_st_s - log_f16[:6]))}"
        )
        print(f"[{backend}] streaming in-window (30 <= 32) == plain f16: BIT-IDENTICAL")

        # 5b. Ring wraps (80 + 8 = 88 > 32) in f16: matches non-streaming f16
        ids_st_f16, log_st_f16 = dump_logits(exe, gguf, backend, p_long, 8, "f16", st_args, env_thr,
                                             td / f"{backend}_stream_long_f16.bin", gpus=gpus)
        diff_st_f16 = float(np.max(np.abs(log_st_f16 - log_long_f16)))
        assert ids_st_f16 == ids_long_f16 and diff_st_f16 < 1e-4, (
            f"streaming wrap f16 mismatch: {ids_st_f16} vs {ids_long_f16}, maxdiff={diff_st_f16}"
        )
        print(f"[{backend}] streaming wrap f16 (80+8, res=32) == non-stream f16: EXACT tokens, maxdiff={diff_st_f16:.3e}")

        # 5c. Ring wraps (32) AND crosses dynamic switch (64): matches non-streaming auto
        ids_st_auto, log_st_auto = dump_logits(exe, gguf, backend, p_long, 8, "auto", st_args, env_thr,
                                               td / f"{backend}_stream_long_auto.bin", gpus=gpus)
        diff_st_auto = float(np.max(np.abs(log_st_auto - log_long_auto)))
        assert ids_st_auto == ids_long_auto and diff_st_auto < 1e-4, (
            f"streaming wrap auto mismatch: {ids_st_auto} vs {ids_long_auto}, maxdiff={diff_st_auto}"
        )
        print(f"[{backend}] streaming wrap auto (80+8, res=32, thr=64) == non-stream auto: EXACT tokens, maxdiff={diff_st_auto:.3e}")

        # 5d. Streaming --serve with MTP + restore points across ring wrap & 64 switch
        ss_plain = ServeProc(exe, gguf, backend, "auto", "off", st_args, env_thr, gpus=gpus)
        ss_mtp = ServeProc(exe, gguf, backend, "auto", "mtp", st_args, env_thr, gpus=gpus)
        try:
            p2_ids = p_short + [1 + ((i * 3 + 2) % 29) for i in range(56)]
            p1 = ",".join(str(x) for x in p_short)
            p2 = ",".join(str(x) for x in p2_ids)
            p3 = ",".join(str(x) for x in (p_short[:20] + [11, 12, 13, 14]))
            for label, pr in (("in-window", p1), ("wrap+switch", p2), ("rewind-pre-switch", p3)):
                tp, _ = ss_plain.gen(f"GEN 10 temperature=0 no_stop=1 {pr}")
                tm, dpm = ss_mtp.gen(f"GEN 10 temperature=0 no_stop=1 spec=4 spec_n_min=2 spec_min_p=0 {pr}")
                assert tp == tm and len(tp) == 10, f"streaming serve {label} MTP mismatch: {tp} vs {tm}"
                print(f"[{backend}] streaming serve {label}: MTP == plain EXACT ({len(tp)} tokens, {dpm})")
        finally:
            ss_plain.close()
            ss_mtp.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=str(ROOT / "build" / "maya-nemochonk"))
    ap.add_argument("--backend", default="all", help="all, cpu, cuda, hip, sycl")
    ap.add_argument("--gpus", default=None, help="comma-separated GPU ids for GPU backend")
    a = ap.parse_args()
    avail = subprocess.check_output([a.engine, "--backends"], text=True).split()
    if a.backend == "all":
        backends = [b for b in ("cpu", "cuda", "hip", "sycl") if b in avail]
    else:
        if a.backend not in avail:
            raise SystemExit(f"backend {a.backend} not in {avail}")
        backends = [a.backend]
    with tempfile.TemporaryDirectory(prefix="nc-kvdyn-", ignore_cleanup_errors=True) as td:
        d = pathlib.Path(td)
        gguf = d / "tiny-mtp.gguf"
        make_tiny_gguf.write_tiny_gguf(gguf, seed=0, mtp=True)
        for b in backends:
            run_backend(a.engine, gguf, b, d, gpus=a.gpus)
    print("\nALL KV-DYNAMIC + KV-STREAMING TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
