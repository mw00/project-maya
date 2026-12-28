#!/usr/bin/env python3
"""Integration tests for maya-nemochonk session parking (MAYA_NC_SLOT_KEEP + MAYA_Q4_SLOT_KEEP fallback).

Verifies on CPU and GPU (CUDA / HIP / SYCL) backends with --parallel 1:
  1) Session A -> Session B -> Resume Session A:
     - 0 tokens re-prefilled beyond the new turn (reused == len(session A history))
     - Greedy continuation is bit-exact vs uninterrupted Session A
  2) Disk (.ncslots) persistence across engine restart (QUIT -> relaunch):
     - Both Session A and Session B reload from disk with 0 tokens re-prefilled
     - Greedy continuations are bit-exact
  3) Coverage across KV modes (f16, q8, f32, auto across threshold), KV streaming ring-wrap,
     MTP drafting, and legacy MAYA_Q4_SLOT_* fallback env names.
  4) --parallel 3 with the conversations set aside shared (MAYA_NC_SLOT_SHARE): agents with one system prompt do not
     cut each other's conversation, read that prompt once, and more of them than slots come back without a re-read;
     each answer is the one a plain re-read gives
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
import make_tiny_gguf  # noqa: E402


class ServeClient:
    def __init__(self, exe: str, gguf: pathlib.Path, backend: str, kv: str, drafting: str,
                 extra: list[str], env_add: dict[str, str], gpus: str | None = None,
                 max_ctx: int = 192, parallel: int = 1):
        cmd = [
            exe, "--serve", "--model", str(gguf), "--backend", backend, "--kv", kv,
            "--max-context", str(max_ctx), "--parallel", str(parallel),
            "--drafting", drafting, "--spec-min-p", "0", "--prompt-cache", "8",
        ] + extra
        if backend != "cpu" and gpus is not None:
            cmd += ["--gpus", gpus]
        env = dict(os.environ)
        for k in list(env):
            if k.startswith("MAYA_NC_SLOT_") or k.startswith("MAYA_Q4_SLOT_"):
                del env[k]
        env.update(env_add)
        self.p = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=env,
        )
        assert self.p.stdin is not None and self.p.stdout is not None and self.p.stderr is not None
        # Drain stderr continuously so long multi-turn runs cannot block on Windows' 4 KiB pipe buffer.
        self._stderr_chunks: list[str] = []
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"maya-nemochonk exited before READY:\n{self._collect_stderr()}")
            if line.startswith("READY "):
                break

    def _drain_stderr(self) -> None:
        assert self.p.stderr is not None
        for chunk in iter(lambda: self.p.stderr.read(4096), ""):
            self._stderr_chunks.append(chunk)

    def _collect_stderr(self) -> str:
        self._stderr_thread.join(timeout=5)
        return "".join(self._stderr_chunks)

    def gen(self, ids: list[int], max_new: int = 6) -> tuple[list[int], int, float]:
        assert self.p.stdin is not None and self.p.stdout is not None
        id_s = ",".join(str(x) for x in ids)
        t0 = time.perf_counter()
        self.p.stdin.write(f"GEN {max_new} temperature=0 no_stop=1 {id_s}\n")
        self.p.stdin.flush()
        toks: list[int] = []
        reused = -1
        while True:
            out = self.p.stdout.readline()
            if not out:
                raise RuntimeError(f"maya-nemochonk EOF during GEN:\n{self._collect_stderr()}")
            if out.startswith("T "):
                toks.append(int(out.split()[1]))
            elif out.startswith("ERR "):
                raise RuntimeError(f"serve returned {out.strip()}")
            elif out.startswith("DONE "):
                parts = out.strip().split()
                # DONE <n_gen> <n_prompt> <prompt_ms> <decode_ms> <reason> <draft_kept> <draft_off> <reused> ...
                reused = int(parts[8])
                break
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return toks, reused, dt_ms

    def gen_rid(self, rid: int, ids: list[int], max_new: int = 6, keys: str = "") -> tuple[list[int], int]:
        assert self.p.stdin is not None and self.p.stdout is not None
        self.p.stdin.write(f"GEN {max_new} rid={rid} temperature=0 no_stop=1 {keys}{','.join(map(str, ids))}\n")
        self.p.stdin.flush()
        toks: list[int] = []
        while True:
            out = self.p.stdout.readline()
            if not out:
                raise RuntimeError(f"maya-nemochonk EOF during GEN:\n{self._collect_stderr()}")
            f = out.split()
            if f[0] == "T" and int(f[1]) == rid:
                toks.append(int(f[2]))
            elif f[0] == "ERR":
                raise RuntimeError(f"serve returned {out.strip()}")
            elif f[0] == "DONE" and int(f[1]) == rid:
                return toks, int(f[9])

    def quit_and_read_stderr(self) -> str:
        assert self.p.stdin is not None and self.p.stderr is not None
        if self.p.poll() is None:
            try:
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
            except OSError:
                pass
            self.p.wait(timeout=30)
        return self._collect_stderr()


def run_case(exe: str, gguf: pathlib.Path, backend: str, label: str, kv: str, drafting: str,
             extra: list[str], env_extra: dict[str, str], slot_file: pathlib.Path,
             gpus: str | None = None, use_legacy_env: bool = False) -> None:
    if slot_file.exists():
        slot_file.unlink()

    p_a1 = [1 + ((i * 3 + 1) % 29) for i in range(40)]
    p_a2_delta = [2, 5, 8, 11, 14]
    p_a3_delta = [4, 9, 15, 20]
    p_b1 = [1 + ((i * 7 + 2) % 29) for i in range(36)]
    p_b2_delta = [6, 12, 18, 24]

    # 1. Uninterrupted reference for Session A (3 turns) and Session B (2 turns)
    # Note: after generating max_new tokens, the final generated token is sampled without being
    # appended to the sequence yet, so live state length is len(hist) - 1.
    ref_env = dict(env_extra)
    ref_a = ServeClient(exe, gguf, backend, kv, drafting, extra, ref_env, gpus=gpus)
    try:
        a1_ref, r1, _ = ref_a.gen(p_a1, max_new=6)
        assert r1 == 0
        hist_a1 = p_a1 + a1_ref
        exp_a1 = len(hist_a1) - 1
        a2_ref, r2, _ = ref_a.gen(hist_a1 + p_a2_delta, max_new=6)
        assert r2 == exp_a1, f"[{label}] ref turn 2 reused {r2} != {exp_a1}"
        hist_a2 = hist_a1 + p_a2_delta + a2_ref
        exp_a2 = len(hist_a2) - 1
        a3_ref, r3, _ = ref_a.gen(hist_a2 + p_a3_delta, max_new=6)
        assert r3 == exp_a2, f"[{label}] ref turn 3 reused {r3} != {exp_a2}"
    finally:
        ref_a.quit_and_read_stderr()

    ref_b = ServeClient(exe, gguf, backend, kv, drafting, extra, ref_env, gpus=gpus)
    try:
        b1_ref, _, _ = ref_b.gen(p_b1, max_new=6)
        hist_b1 = p_b1 + b1_ref
        exp_b1 = len(hist_b1) - 1
        b2_ref, rb2, _ = ref_b.gen(hist_b1 + p_b2_delta, max_new=6)
        assert rb2 == exp_b1, f"[{label}] ref B turn 2 reused {rb2} != {exp_b1}"
    finally:
        ref_b.quit_and_read_stderr()

    # 2. Session A -> Session B -> Resume Session A in RAM, then QUIT to flush .ncslots
    prefix = "MAYA_Q4_SLOT_" if use_legacy_env else "MAYA_NC_SLOT_"
    park_env = dict(env_extra)
    park_env.update({
        f"{prefix}KEEP": "1",
        f"{prefix}CAP": "4",
        f"{prefix}MIN": "16",
        f"{prefix}MIB": "0",
        f"{prefix}FILE": str(slot_file),
        f"{prefix}FILE_MIB": "256",
    })

    s1 = ServeClient(exe, gguf, backend, kv, drafting, extra, park_env, gpus=gpus)
    try:
        a1_got, r_a1, _ = s1.gen(p_a1, max_new=6)
        assert a1_got == a1_ref and r_a1 == 0
        # Switch to Session B -> parks Session A in RAM
        b1_got, r_b1, _ = s1.gen(p_b1, max_new=6)
        assert b1_got == b1_ref and r_b1 == 0
        # Resume Session A -> parks Session B, restores Session A from RAM
        a2_got, r_a2, dt_a2 = s1.gen(hist_a1 + p_a2_delta, max_new=6)
        assert r_a2 == exp_a1, (
            f"[{label}] RAM resume Session A reused {r_a2} != {exp_a1} "
            f"(expected 0 cached tokens re-prefilled)"
        )
        assert a2_got == a2_ref, f"[{label}] RAM resume Session A tokens {a2_got} != ref {a2_ref}"
    finally:
        err1 = s1.quit_and_read_stderr()

    assert slot_file.exists() and slot_file.stat().st_size > 0, (
        f"[{label}] .ncslots file was not written at QUIT:\n{err1}"
    )
    assert "slots: wrote 2 conversations" in err1, f"[{label}] expected 2 conversations written:\n{err1}"

    # 3. Relaunch engine and reload BOTH Session A and Session B from .ncslots on disk
    s2 = ServeClient(exe, gguf, backend, kv, drafting, extra, park_env, gpus=gpus)
    try:
        # Resume Session B first from disk
        b2_got, r_b2, dt_b2 = s2.gen(hist_b1 + p_b2_delta, max_new=6)
        assert r_b2 == exp_b1, f"[{label}] disk resume Session B reused {r_b2} != {exp_b1}"
        assert b2_got == b2_ref, f"[{label}] disk resume Session B tokens {b2_got} != ref {b2_ref}"
        # Resume Session A from disk (with Session B parked again)
        a3_got, r_a3, dt_a3 = s2.gen(hist_a2 + p_a3_delta, max_new=6)
        assert r_a3 == exp_a2, f"[{label}] disk resume Session A reused {r_a3} != {exp_a2}"
        assert a3_got == a3_ref, f"[{label}] disk resume Session A tokens {a3_got} != ref {a3_ref}"
    finally:
        err2 = s2.quit_and_read_stderr()

    assert "slots: read 2 conversations" in err2, f"[{label}] expected 2 conversations read on restart:\n{err2}"
    print(
        f"[{label}] PASS: RAM resume reused={r_a2}/{exp_a1} ({dt_a2:.1f}ms), "
        f"disk resume B={r_b2}/{exp_b1} ({dt_b2:.1f}ms) A={r_a3}/{exp_a2} ({dt_a3:.1f}ms), "
        f"file={slot_file.stat().st_size}B, bit-exact"
    )


def run_shared(exe: str, gguf: pathlib.Path, backend: str, label: str, kv: str, extra: list[str],
               gpus: str | None = None) -> None:
    """Five agents with one 96-token system prompt on three slots, two turns each, against the same turns read cold."""
    env = {"MAYA_NC_SLOT_KEEP": "1", "MAYA_NC_SLOT_CAP": "16", "MAYA_NC_SLOT_MIN": "32", "MAYA_NC_SLOT_FILE": "off",
           "MAYA_NC_SLOT_POINTS": "3", "MAYA_Q4_SNAPSHOT_EVERY": "32"}
    root = [1 + ((i * 5 + 3) % 29) for i in range(96)]
    first = {a: root + [1 + ((i * (2 * a + 3) + 7 * a) % 29) for i in range(200 + 40 * a)] for a in range(5)}
    keys = f"shared={len(root)} "
    c = ServeClient(exe, gguf, backend, kv, "off", extra, env, gpus=gpus, max_ctx=1024, parallel=3)
    n, turns = 0, []
    try:
        hist = {}
        for a in range(5):
            out, reused = c.gen_rid(n, first[a], keys=keys)
            n += 1
            want = 0 if a == 0 else len(root)
            assert reused == want, f"[{label}] agent {a} turn 1 reused {reused}, not {want} (the system prompt)"
            hist[a] = first[a] + out
            turns.append((first[a], out))
        for a in range(5):  # every one comes back: three slots, five conversations
            ids = hist[a] + [3 + a, 9, 4]
            out, reused = c.gen_rid(n, ids, keys=keys)
            n += 1
            assert reused == len(hist[a]) - 1, f"[{label}] agent {a} turn 2 reused {reused} of {len(hist[a]) - 1}"
            turns.append((ids, out))
        for ids, out in turns:
            cold, reused = c.gen_rid(n, ids, keys="cold=1 " + keys)
            n += 1
            assert reused == 0 and cold == out, f"[{label}] a continued answer {out} is not the cold one {cold}"
    except AssertionError:
        print(c.quit_and_read_stderr(), file=sys.stderr)
        raise
    finally:
        err = c.quit_and_read_stderr() if c.p.poll() is None else ""
    assert "copied the first 96 tokens" in err and "took back a conversation" in err, f"[{label}]\n{err}"
    print(f"[{label}] PASS: 5 agents on 3 slots, nothing read twice")


def run_shared_file(exe: str, gguf: pathlib.Path, backend: str, label: str, kv: str, extra: list[str],
                    slot_file: pathlib.Path, gpus: str | None = None) -> None:
    """Conversations live in different slots at QUIT all come back after a restart, not only the first slot's."""
    env = {"MAYA_NC_SLOT_KEEP": "1", "MAYA_NC_SLOT_CAP": "8", "MAYA_NC_SLOT_MIN": "16", "MAYA_NC_SLOT_FILE": str(slot_file)}
    first = [[1 + ((i * (2 * a + 3) + 7 * a) % 29) for i in range(120 + 30 * a)] for a in range(3)]
    c = ServeClient(exe, gguf, backend, kv, "off", extra, env, gpus=gpus, max_ctx=1024, parallel=3)
    try:
        # all three at once, so that each is in a slot of its own
        assert c.p.stdin is not None and c.p.stdout is not None
        for a, ids in enumerate(first):
            c.p.stdin.write(f"GEN 40 rid={a} temperature=0 no_stop=1 {','.join(map(str, ids))}\n")
        c.p.stdin.flush()
        out, left = [[], [], []], 3
        while left:
            f = c.p.stdout.readline().split()
            assert f and f[0] != "ERR", f"[{label}] {f}"
            if f[0] == "T":
                out[int(f[1])].append(int(f[2]))
            left -= f[0] == "DONE"
    finally:
        err = c.quit_and_read_stderr()
    assert "slots: set aside" not in err, f"[{label}] a conversation was set aside: not the case this tests\n{err}"
    assert "slots: wrote 3 conversations" in err, f"[{label}] not every live conversation was written\n{err}"
    c = ServeClient(exe, gguf, backend, kv, "off", extra, env, gpus=gpus, max_ctx=1024, parallel=3)
    try:
        for a in range(3):
            ids = first[a] + out[a]
            _, reused = c.gen_rid(10 + a, ids + [3, 9, 4])
            assert reused == len(ids) - 1, f"[{label}] conversation {a} reused {reused} of {len(ids) - 1}"
    finally:
        c.quit_and_read_stderr()
    print(f"[{label}] PASS: every slot's conversation is in the file")


def run_shared_cases(args, td: pathlib.Path, gguf: pathlib.Path, no_stream: list[str]) -> None:
    run_shared(args.engine, gguf, args.backend, f"{args.backend}:shared-f16", "f16", no_stream, gpus=args.gpus)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, help="Path to maya-nemochonk executable")
    ap.add_argument("--backend", default="cpu", choices=("cpu", "cuda", "hip", "sycl"))
    ap.add_argument("--gpus", default=None, help="Optional --gpus value for GPU backends")
    ap.add_argument("--only", default="", help="Run only the shared-conversations cases: --only shared")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="nc_slot_keep_") as tmp:
        td = pathlib.Path(tmp)
        gguf = td / "tiny_mtp.gguf"
        make_tiny_gguf.write_tiny_gguf(gguf, seed=0, mtp=True)

        no_stream = ["--kv-streaming", "off"] if args.backend != "cpu" else []
        run_shared_cases(args, td, gguf, no_stream)
        run_shared_file(args.engine, gguf, args.backend, f"{args.backend}:shared-file", "f16", no_stream,
                        td / "shared.ncslots", gpus=args.gpus)
        if args.only == "shared":
            return 0
        run_case(args.engine, gguf, args.backend, f"{args.backend}:f16", "f16", "off",
                 no_stream, {}, td / "f16.ncslots", gpus=args.gpus)
        run_case(args.engine, gguf, args.backend, f"{args.backend}:f16-legacy-env", "f16", "off",
                 no_stream, {}, td / "f16_q4.ncslots", gpus=args.gpus, use_legacy_env=True)
        run_case(args.engine, gguf, args.backend, f"{args.backend}:q8", "q8", "off",
                 no_stream, {}, td / "q8.ncslots", gpus=args.gpus)
        run_case(args.engine, gguf, args.backend, f"{args.backend}:f32", "f32", "off",
                 no_stream, {}, td / "f32.ncslots", gpus=args.gpus)
        run_case(args.engine, gguf, args.backend, f"{args.backend}:auto-switch", "auto", "off",
                 no_stream, {"MAYA_NC_KV_AUTO_THRESHOLD": "32"}, td / "auto.ncslots", gpus=args.gpus)
        run_case(args.engine, gguf, args.backend, f"{args.backend}:f16-mtp", "f16", "mtp",
                 no_stream, {}, td / "mtp.ncslots", gpus=args.gpus)

        if args.backend != "cpu":
            stream_flags = ["--kv-streaming", "on", "--kv-resident", "16"]
            run_case(args.engine, gguf, args.backend, f"{args.backend}:stream-f16", "f16", "off",
                     stream_flags, {}, td / "sf16.ncslots", gpus=args.gpus)
            run_case(args.engine, gguf, args.backend, f"{args.backend}:stream-q8", "q8", "off",
                     stream_flags, {}, td / "sq8.ncslots", gpus=args.gpus)
            run_case(args.engine, gguf, args.backend, f"{args.backend}:stream-auto-mtp", "auto", "mtp",
                     stream_flags, {"MAYA_NC_KV_AUTO_THRESHOLD": "32"}, td / "sauto.ncslots", gpus=args.gpus)

    print(f"test_slot_keep ({args.backend}): ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
