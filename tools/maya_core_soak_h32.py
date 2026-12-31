#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Project Maya - Maya-Core
"""tools/maya_core_soak_h32.py - Live Mixed Soak & RSS/VRAM Monitor Driver (Task H32).

Runs a continuous mixed soak against a live `maya-core` binary (fast CI default
`--duration-sec 30` or 1-hour production soak `--duration-sec 3600`) with any GGUF
model (from `bench/qwen4moe/q4tiny-full.gguf` up to 145 GiB `Hy4.1-flash-INT4.gguf`):
  - Samples `/proc/<pid>/status` VmRSS and `nvidia-smi` GPU VRAM every second
  - Verifies `--parallel 4` shared-prefix bit-exact isolation vs solo baseline
  - Injects mid-stream `STOP <rid>` cancellations on rotating victim slots while
    verifying all sibling slots finish 100% bit-exact with zero cross-slot bleed
  - Exercises `PAUSE <rid> keep` + `Q4CV` slot-keep persistence and rapid reload cycles
  - Verifies flat post-warmup RSS/VRAM slope, zero crashes, zero protocol errors
  - Emits structured JSON and Markdown reports (`--json-out`, `--md-out`)
  - Clean under `python3 -W error::ResourceWarning`
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class TelemetrySample:
    t_sec: float
    rss_mib: float
    vram_mib: Optional[float]
    proc_vram_mib: Optional[float]


@dataclass
class SoakSummary:
    engine: str
    model: str
    backend: str
    gpus: Optional[str]
    parallel: int
    max_context: int
    duration_target_sec: float
    duration_actual_sec: float
    compute_sanitizer: bool
    vocab_size: int
    rounds_completed: int = 0
    parallel_isolation_rounds: int = 0
    stop_cancel_rounds: int = 0
    stop_cancels_issued: int = 0
    stop_cancels_observed: int = 0
    pause_keep_rounds: int = 0
    reload_cycles_completed: int = 0
    reload_mean_sec: float = 0.0
    total_requests: int = 0
    total_tokens_generated: int = 0
    bit_exact_mismatches: int = 0
    protocol_errors: int = 0
    crashes: int = 0
    samples_count: int = 0
    rss_start_mib: float = 0.0
    rss_post_warmup_mib: float = 0.0
    rss_end_mib: float = 0.0
    rss_min_mib: float = 0.0
    rss_max_mib: float = 0.0
    rss_delta_mib: float = 0.0
    rss_slope_mib_per_min: float = 0.0
    vram_start_mib: Optional[float] = None
    vram_post_warmup_mib: Optional[float] = None
    vram_end_mib: Optional[float] = None
    vram_min_mib: Optional[float] = None
    vram_max_mib: Optional[float] = None
    vram_delta_mib: Optional[float] = None
    vram_slope_mib_per_min: Optional[float] = None
    passed: bool = False
    failures: List[str] = field(default_factory=list)


def read_proc_rss_mib(pid: int) -> float:
    """Read VmRSS (MiB) from /proc/<pid>/status on Linux; returns 0.0 if unavailable."""
    status_path = Path(f"/proc/{pid}/status")
    try:
        with status_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(int(parts[1])) / 1024.0
    except OSError:
        return 0.0
    return 0.0


def query_nvidia_vram(gpu_index: str, pid: int) -> Tuple[Optional[float], Optional[float]]:
    """Query total GPU memory.used and per-PID compute app memory (MiB) via nvidia-smi."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, None
    first_gpu = gpu_index.split(",")[0].strip() if gpu_index else "0"
    total_vram: Optional[float] = None
    proc_vram: Optional[float] = None
    try:
        res = subprocess.run(
            [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", first_gpu],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            total_vram = float(res.stdout.strip().splitlines()[0].strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    try:
        res2 = subprocess.run(
            [smi, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits", "-i", first_gpu],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if res2.returncode == 0:
            acc = 0.0
            found = False
            for ln in res2.stdout.splitlines():
                cols = [c.strip() for c in ln.split(",")]
                if len(cols) >= 2 and cols[0].isdigit() and int(cols[0]) == pid:
                    try:
                        acc += float(cols[1])
                        found = True
                    except ValueError:
                        pass
            if found:
                proc_vram = acc
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    return total_vram, proc_vram


def linear_slope_per_min(points: Sequence[Tuple[float, float]]) -> float:
    """Ordinary least-squares slope in units/minute over (t_sec, value) points."""
    n = len(points)
    if n < 2:
        return 0.0
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    num = sum((p[0] - mx) * (p[1] - my) for p in points)
    den = sum((p[0] - mx) ** 2 for p in points)
    if den <= 1e-12:
        return 0.0
    return (num / den) * 60.0


def inspect_model_info(engine: str, model: str) -> Tuple[int, int, set]:
    """Query `maya-core --info --model <model>` for vocab size, trained context, and EOS IDs."""
    vocab = 640
    ctx_train = 8192
    eos_ids = {556, 558, 575, 576, 577}
    try:
        res = subprocess.run(
            [engine, "--info", "--model", model],
            capture_output=True,
            text=True,
            timeout=60.0,
            check=False,
        )
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        m_v = re.search(r"\bvocab=(\d+)\b", combined)
        if m_v:
            vocab = int(m_v.group(1))
        m_c = re.search(r"\bctx_train=(\d+)\b", combined)
        if m_c:
            ctx_train = int(m_c.group(1))
        m_e = re.search(r"^end ids\s+(.*)$", combined, re.MULTILINE)
        if m_e:
            found = {int(x) for x in re.findall(r"\b(\d+)\b", m_e.group(1))}
            if found:
                eos_ids = found
    except (OSError, subprocess.SubprocessError):
        pass
    return vocab, ctx_train, eos_ids


def build_safe_prompts(vocab: int, eos_ids: set, n_slots: int, prefix_len: int = 48) -> List[List[int]]:
    """Build deterministic shared-prefix + distinct-suffix token prompts avoiding EOS IDs."""
    safe_pool = [t for t in range(1, min(vocab, 512)) if t not in eos_ids]
    if len(safe_pool) < 16:
        safe_pool = [t for t in range(1, max(vocab, 32)) if t not in eos_ids]
    if not safe_pool:
        safe_pool = [1, 2, 3, 4, 5, 6, 7, 8]

    prefix = [safe_pool[(i * 7 + 3) % len(safe_pool)] for i in range(prefix_len)]
    prompts: List[List[int]] = []
    for s in range(n_slots):
        suf = [safe_pool[(s * 31 + k * 13 + 5) % len(safe_pool)] for k in range(10 + (s % 3))]
        prompts.append(prefix + suf)
    return prompts


class EngineClient:
    """Interactive stdio client for `maya-core --serve` with zero ResourceWarnings."""

    def __init__(self, cmd: List[str], env: Dict[str, str], ready_timeout: float = 180.0):
        self.cmd = cmd
        self.env = env
        self.ready_timeout = ready_timeout
        self.proc: Optional[subprocess.Popen] = None
        self.lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self.stderr_tail: List[str] = []
        self._stdout_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self.ready_line: str = ""
        self.info_lines: List[str] = []

    def __enter__(self) -> "EngineClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def start(self) -> None:
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=self.env,
        )
        assert self.proc.stdout is not None and self.proc.stderr is not None

        def _pump_stdout() -> None:
            assert self.proc is not None and self.proc.stdout is not None
            try:
                for ln in self.proc.stdout:
                    self.lines.put(ln.rstrip("\r\n"))
            finally:
                self.lines.put(None)

        def _pump_stderr() -> None:
            assert self.proc is not None and self.proc.stderr is not None
            for ln in self.proc.stderr:
                s = ln.rstrip("\r\n")
                if len(self.stderr_tail) >= 60:
                    self.stderr_tail.pop(0)
                self.stderr_tail.append(s)

        self._stdout_thread = threading.Thread(target=_pump_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=_pump_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

        deadline = time.monotonic() + self.ready_timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise RuntimeError(f"Timed out waiting for READY from engine. stderr tail:\n" + "\n".join(self.stderr_tail[-15:]))
            try:
                ln = self.lines.get(timeout=min(rem, 1.0))
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"Engine exited ({self.proc.returncode}) before READY. stderr tail:\n"
                        + "\n".join(self.stderr_tail[-15:])
                    )
                continue
            if ln is None:
                raise RuntimeError(
                    f"Engine closed stdout before READY (rc={self.proc.poll()}). stderr tail:\n"
                    + "\n".join(self.stderr_tail[-15:])
                )
            if ln.startswith("INFO "):
                self.info_lines.append(ln)
            elif ln.startswith("READY "):
                self.ready_line = ln
                return

    @property
    def pid(self) -> int:
        assert self.proc is not None
        return self.proc.pid

    def send(self, line: str) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def get_line(self, timeout: float = 30.0) -> Optional[str]:
        try:
            return self.lines.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"Timed out waiting for engine stdout line ({timeout}s)")

    def close(self) -> int:
        rc = 0
        if self.proc is not None:
            try:
                if self.proc.stdin is not None and not self.proc.stdin.closed:
                    try:
                        if self.proc.poll() is None:
                            self.proc.stdin.write("QUIT\n")
                            self.proc.stdin.flush()
                    except (BrokenPipeError, OSError):
                        pass
                    try:
                        self.proc.stdin.close()
                    except OSError:
                        pass
                try:
                    rc = self.proc.wait(timeout=20.0)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    try:
                        rc = self.proc.wait(timeout=10.0)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        rc = self.proc.wait(timeout=5.0)
            finally:
                if self._stdout_thread is not None:
                    self._stdout_thread.join(timeout=5.0)
                if self._stderr_thread is not None:
                    self._stderr_thread.join(timeout=5.0)
                if self.proc.stdout is not None and not self.proc.stdout.closed:
                    try:
                        self.proc.stdout.close()
                    except OSError:
                        pass
                if self.proc.stderr is not None and not self.proc.stderr.closed:
                    try:
                        self.proc.stderr.close()
                    except OSError:
                        pass
                self.proc = None
        return rc


def build_engine_cmd(args: argparse.Namespace, parallel: int, max_ctx: int) -> List[str]:
    cmd: List[str] = []
    if args.compute_sanitizer:
        cs = shutil.which("compute-sanitizer") or "/usr/local/cuda/bin/compute-sanitizer"
        if not Path(cs).exists():
            raise RuntimeError("--compute-sanitizer requested but compute-sanitizer binary not found")
        cmd.extend([cs, "--tool", "memcheck", "--error-exitcode", "99"])
    cmd.extend([
        args.engine,
        "--serve",
        "--model", args.model,
        "--backend", args.backend,
        "--parallel", str(parallel),
        "--max-context", str(max_ctx),
        "--ignore-cal",
        "--repeatable",
    ])
    if args.gpus is not None and args.gpus != "":
        cmd.extend(["--gpus", str(args.gpus)])
    for extra in args.extra_arg:
        cmd.append(extra)
    return cmd


def run_parallel_batch(
    client: EngineClient,
    prompts: List[List[int]],
    base_rid: int,
    max_new: int,
    victim_slot: Optional[int] = None,
    pause_slot: Optional[int] = None,
    stop_after_tokens: int = 1,
    timeout: float = 60.0,
) -> Tuple[Dict[int, List[int]], Dict[int, str], bool, List[str]]:
    """Submit N concurrent GEN requests; optionally issue mid-stream STOP or PAUSE keep."""
    n = len(prompts)
    for s, pr in enumerate(prompts):
        rid = base_rid + s
        ids_csv = ",".join(str(x) for x in pr)
        client.send(f"GEN {max_new} rid={rid} temperature=0 {ids_csv}")

    toks: Dict[int, List[int]] = {base_rid + s: [] for s in range(n)}
    finishes: Dict[int, str] = {}
    errors: List[str] = []
    action_sent = False
    victim_rid = (base_rid + victim_slot) if victim_slot is not None else -1
    pause_rid = (base_rid + pause_slot) if pause_slot is not None else -1

    while len(finishes) < n:
        ln = client.get_line(timeout=timeout)
        if ln is None:
            errors.append("engine closed stdout mid-batch")
            break
        if ln.startswith("T "):
            parts = ln.split()
            if len(parts) >= 3:
                rid = int(parts[1])
                tid = int(parts[2])
                if rid in toks:
                    toks[rid].append(tid)
                    if not action_sent and rid == victim_rid and len(toks[rid]) >= stop_after_tokens:
                        client.send(f"STOP {victim_rid}")
                        action_sent = True
                    elif not action_sent and rid == pause_rid and len(toks[rid]) >= stop_after_tokens:
                        client.send(f"PAUSE {pause_rid} keep")
                        action_sent = True
        elif ln.startswith("PP "):
            # For fast models, also allow early STOP right after prompt progress if stop_after_tokens == 0.
            if not action_sent and stop_after_tokens == 0 and victim_rid >= 0:
                parts = ln.split()
                if len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) == victim_rid:
                    client.send(f"STOP {victim_rid}")
                    action_sent = True
        elif ln.startswith("DONE "):
            parts = ln.split()
            if len(parts) >= 7:
                rid = int(parts[1])
                finishes[rid] = parts[6]
        elif ln.startswith("ERR "):
            errors.append(ln)
    return toks, finishes, action_sent, errors


def run_soak(args: argparse.Namespace) -> Tuple[SoakSummary, List[TelemetrySample]]:
    vocab, ctx_train, eos_ids = inspect_model_info(args.engine, args.model)
    max_ctx = args.max_context if args.max_context > 0 else min(ctx_train, 2048)
    max_ctx = min(max_ctx, ctx_train)

    summary = SoakSummary(
        engine=args.engine,
        model=args.model,
        backend=args.backend,
        gpus=args.gpus,
        parallel=args.parallel,
        max_context=max_ctx,
        duration_target_sec=float(args.duration_sec),
        duration_actual_sec=0.0,
        compute_sanitizer=bool(args.compute_sanitizer),
        vocab_size=vocab,
    )

    prompts = build_safe_prompts(vocab, eos_ids, args.parallel, prefix_len=48)
    gen_std = 16
    gen_cancel = 64  # Longer decode for STOP/PAUSE rounds so mid-stream cancel lands cleanly.
    samples: List[TelemetrySample] = []

    with tempfile.TemporaryDirectory(prefix="maya_h32_soak_") as tmpdir:
        slot_file = str(Path(tmpdir) / "h32.q4slots")
        env = os.environ.copy()
        env["MAYA_Q4_SLOT_KEEP"] = "1"
        env["MAYA_Q4_SLOT_FILE"] = slot_file
        env["MAYA_Q4_SLOT_MIN"] = "16"

        # 1. Capture solo deterministic reference tokens (--parallel 1 --repeatable).
        solo_ref: List[List[int]] = []
        solo_cmd = build_engine_cmd(args, parallel=1, max_ctx=max_ctx)
        with EngineClient(solo_cmd, env, ready_timeout=args.ready_timeout) as solo:
            for pr in prompts:
                ids_csv = ",".join(str(x) for x in pr)
                solo.send(f"GEN {gen_cancel} temperature=0 {ids_csv}")
                got: List[int] = []
                while True:
                    ln = solo.get_line(timeout=args.req_timeout)
                    if ln is None:
                        raise RuntimeError("Solo reference engine exited unexpectedly")
                    if ln.startswith("T "):
                        parts = ln.split()
                        if len(parts) >= 2:
                            got.append(int(parts[1]))
                    elif ln.startswith("DONE "):
                        break
                    elif ln.startswith("ERR "):
                        raise RuntimeError(f"Solo reference ERR: {ln}")
                solo_ref.append(got)

        # 2. Persistent --parallel N soak session with 1 Hz RSS + VRAM telemetry sampler.
        par_cmd = build_engine_cmd(args, parallel=args.parallel, max_ctx=max_ctx)
        stop_sampler = threading.Event()
        soak_t0 = time.monotonic()

        with EngineClient(par_cmd, env, ready_timeout=args.ready_timeout) as client:
            pid = client.pid
            soak_t0 = time.monotonic()

            def _sampler_loop() -> None:
                while not stop_sampler.is_set():
                    t_rel = time.monotonic() - soak_t0
                    rss = read_proc_rss_mib(pid)
                    vram, pvram = (None, None)
                    if args.backend == "cuda":
                        vram, pvram = query_nvidia_vram(args.gpus or "0", pid)
                    samples.append(TelemetrySample(round(t_rel, 3), round(rss, 3), vram, pvram))
                    stop_sampler.wait(args.sample_interval_sec)

            sampler_thread = threading.Thread(target=_sampler_loop, daemon=True)
            sampler_thread.start()
            try:
                next_rid = 1
                round_idx = 0
                while (time.monotonic() - soak_t0) < float(args.duration_sec) or round_idx < 3:
                    mode = round_idx % 3
                    base_rid = next_rid
                    next_rid += args.parallel

                    if mode == 0:
                        # Clean --parallel N shared-prefix bit-exact isolation round.
                        toks, fin, _, errs = run_parallel_batch(
                            client, prompts, base_rid, gen_std, timeout=args.req_timeout
                        )
                        summary.parallel_isolation_rounds += 1
                        summary.protocol_errors += len(errs)
                        for s in range(args.parallel):
                            rid = base_rid + s
                            got = toks[rid]
                            exp = solo_ref[s][: len(got)]
                            summary.total_requests += 1
                            summary.total_tokens_generated += len(got)
                            if got != exp or len(got) == 0:
                                summary.bit_exact_mismatches += 1
                    elif mode == 1:
                        # Mid-stream STOP <victim_rid> cancellation round.
                        victim = round_idx % args.parallel
                        toks, fin, sent, errs = run_parallel_batch(
                            client, prompts, base_rid, gen_cancel,
                            victim_slot=victim, stop_after_tokens=1, timeout=args.req_timeout
                        )
                        summary.stop_cancel_rounds += 1
                        summary.protocol_errors += len(errs)
                        if sent:
                            summary.stop_cancels_issued += 1
                        if fin.get(base_rid + victim) == "cancel":
                            summary.stop_cancels_observed += 1
                        for s in range(args.parallel):
                            rid = base_rid + s
                            got = toks[rid]
                            exp = solo_ref[s][: len(got)]
                            summary.total_requests += 1
                            summary.total_tokens_generated += len(got)
                            if s == victim:
                                if got != exp:
                                    summary.bit_exact_mismatches += 1
                            else:
                                expected_full = solo_ref[s][:gen_cancel]
                                if got != expected_full:
                                    summary.bit_exact_mismatches += 1
                    else:
                        # PAUSE <rid> keep round + sibling bit-exact isolation.
                        p_slot = (round_idx + 1) % args.parallel
                        toks, fin, _, errs = run_parallel_batch(
                            client, prompts, base_rid, gen_cancel,
                            pause_slot=p_slot, stop_after_tokens=2, timeout=args.req_timeout
                        )
                        summary.pause_keep_rounds += 1
                        summary.protocol_errors += len(errs)
                        for s in range(args.parallel):
                            rid = base_rid + s
                            got = toks[rid]
                            exp = solo_ref[s][: len(got)]
                            summary.total_requests += 1
                            summary.total_tokens_generated += len(got)
                            if s == p_slot:
                                if got != exp:
                                    summary.bit_exact_mismatches += 1
                            else:
                                expected_full = solo_ref[s][:gen_cancel]
                                if got != expected_full:
                                    summary.bit_exact_mismatches += 1

                    round_idx += 1
                    summary.rounds_completed = round_idx
                    if client.proc is not None and client.proc.poll() is not None:
                        summary.crashes += 1
                        summary.failures.append(f"Engine crashed mid-soak with rc={client.proc.returncode}")
                        break
            finally:
                stop_sampler.set()
                sampler_thread.join(timeout=5.0)
                summary.duration_actual_sec = round(time.monotonic() - soak_t0, 3)

            rc = client.close()
            if rc != 0:
                summary.crashes += 1
                summary.failures.append(f"Engine exited with non-zero rc={rc} on QUIT")

        # 3. Rapid reload cycles (start -> READY -> parallel bit-exact check -> QUIT).
        reload_times: List[float] = []
        for cyc in range(args.reload_cycles):
            rt0 = time.monotonic()
            with EngineClient(par_cmd, env, ready_timeout=args.ready_timeout) as rclient:
                toks, _, _, errs = run_parallel_batch(
                    rclient, prompts, base_rid=10000 + cyc * 10, max_new=gen_std, timeout=args.req_timeout
                )
                summary.protocol_errors += len(errs)
                for s in range(args.parallel):
                    got = toks[10000 + cyc * 10 + s]
                    if got != solo_ref[s][: len(got)] or len(got) == 0:
                        summary.bit_exact_mismatches += 1
                r_rc = rclient.close()
                if r_rc != 0:
                    summary.crashes += 1
                    summary.failures.append(f"Reload cycle {cyc} exited with rc={r_rc}")
            reload_times.append(time.monotonic() - rt0)
            summary.reload_cycles_completed += 1
        if reload_times:
            summary.reload_mean_sec = round(sum(reload_times) / len(reload_times), 3)

    # 4. Telemetry statistics & flat RSS/VRAM slope verification.
    summary.samples_count = len(samples)
    if samples:
        warmup_skip = min(3, max(0, len(samples) // 5))
        if len(samples) - warmup_skip < 2:
            warmup_skip = 0
        post = samples[warmup_skip:]

        rss_vals = [s.rss_mib for s in samples]
        post_rss = [(s.t_sec, s.rss_mib) for s in post]
        summary.rss_start_mib = rss_vals[0]
        summary.rss_post_warmup_mib = post[0].rss_mib
        summary.rss_end_mib = rss_vals[-1]
        summary.rss_min_mib = min(rss_vals)
        summary.rss_max_mib = max(rss_vals)
        summary.rss_delta_mib = round(post[-1].rss_mib - post[0].rss_mib, 3)
        summary.rss_slope_mib_per_min = round(linear_slope_per_min(post_rss), 4)

        vram_series = [(s.t_sec, s.proc_vram_mib if s.proc_vram_mib is not None else s.vram_mib) for s in samples]
        vram_valid = [(t, v) for (t, v) in vram_series if v is not None]
        if vram_valid:
            v_skip = min(3, max(0, len(vram_valid) // 5))
            if len(vram_valid) - v_skip < 2:
                v_skip = 0
            v_post = vram_valid[v_skip:]
            summary.vram_start_mib = round(vram_valid[0][1], 3)
            summary.vram_post_warmup_mib = round(v_post[0][1], 3)
            summary.vram_end_mib = round(vram_valid[-1][1], 3)
            summary.vram_min_mib = round(min(v for _, v in vram_valid), 3)
            summary.vram_max_mib = round(max(v for _, v in vram_valid), 3)
            summary.vram_delta_mib = round(v_post[-1][1] - v_post[0][1], 3)
            summary.vram_slope_mib_per_min = round(linear_slope_per_min(v_post), 4)

    # Gate checks
    if summary.crashes > 0:
        summary.failures.append(f"crashes={summary.crashes} > 0")
    if summary.protocol_errors > 0:
        summary.failures.append(f"protocol_errors={summary.protocol_errors} > 0")
    if summary.bit_exact_mismatches > 0:
        summary.failures.append(f"bit_exact_mismatches={summary.bit_exact_mismatches} > 0")
    if summary.stop_cancels_issued == 0:
        summary.failures.append("no mid-stream STOP cancellations issued")
    if abs(summary.rss_slope_mib_per_min) > args.max_rss_slope_mib_per_min:
        summary.failures.append(
            f"RSS slope {summary.rss_slope_mib_per_min:.3f} MiB/min exceeds {args.max_rss_slope_mib_per_min:.3f}"
        )
    if summary.rss_delta_mib > args.max_rss_delta_mib:
        summary.failures.append(
            f"RSS delta {summary.rss_delta_mib:.2f} MiB exceeds {args.max_rss_delta_mib:.2f}"
        )
    if summary.vram_slope_mib_per_min is not None and abs(summary.vram_slope_mib_per_min) > args.max_vram_slope_mib_per_min:
        summary.failures.append(
            f"VRAM slope {summary.vram_slope_mib_per_min:.3f} MiB/min exceeds {args.max_vram_slope_mib_per_min:.3f}"
        )
    if summary.vram_delta_mib is not None and summary.vram_delta_mib > args.max_vram_delta_mib:
        summary.failures.append(
            f"VRAM delta {summary.vram_delta_mib:.2f} MiB exceeds {args.max_vram_delta_mib:.2f}"
        )

    summary.passed = len(summary.failures) == 0
    return summary, samples


def format_markdown(summary: SoakSummary, samples: Sequence[TelemetrySample]) -> str:
    lines = [
        "# Maya-Core H32 Live Soak Report",
        "",
        f"- **Status**: `{'PASS' if summary.passed else 'FAIL'}`",
        f"- **Engine**: `{summary.engine}`",
        f"- **Model**: `{summary.model}` (vocab={summary.vocab_size})",
        f"- **Backend**: `{summary.backend}` (gpus=`{summary.gpus}`, `--parallel {summary.parallel}`, `--max-context {summary.max_context}`)",
        f"- **Duration**: `{summary.duration_actual_sec:.2f}s` (target `{summary.duration_target_sec:.0f}s`)",
        f"- **Compute Sanitizer**: `{summary.compute_sanitizer}`",
        "",
        "## Workload & Determinism Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Rounds completed | {summary.rounds_completed} (parallel={summary.parallel_isolation_rounds}, stop_cancel={summary.stop_cancel_rounds}, pause_keep={summary.pause_keep_rounds}) |",
        f"| Total requests / tokens | {summary.total_requests} / {summary.total_tokens_generated} |",
        f"| Mid-stream STOP issued / observed cancel | {summary.stop_cancels_issued} / {summary.stop_cancels_observed} |",
        f"| Rapid reload cycles (mean time) | {summary.reload_cycles_completed} ({summary.reload_mean_sec:.2f}s) |",
        f"| Bit-exact mismatches | {summary.bit_exact_mismatches} |",
        f"| Protocol errors / Crashes | {summary.protocol_errors} / {summary.crashes} |",
        "",
        "## RSS & VRAM Telemetry (1 Hz Sampling)",
        "",
        "| Metric | Start | Post-Warmup | End | Min..Max | Delta (Post-Warmup) | Slope (MiB/min) |",
        "|---|---|---|---|---|---|---|",
        f"| Process VmRSS (MiB) | {summary.rss_start_mib:.2f} | {summary.rss_post_warmup_mib:.2f} | {summary.rss_end_mib:.2f} | {summary.rss_min_mib:.2f}..{summary.rss_max_mib:.2f} | {summary.rss_delta_mib:+.3f} | {summary.rss_slope_mib_per_min:+.4f} |",
    ]
    if summary.vram_start_mib is not None:
        lines.append(
            f"| GPU VRAM (MiB) | {summary.vram_start_mib:.2f} | {summary.vram_post_warmup_mib:.2f} | "
            f"{summary.vram_end_mib:.2f} | {summary.vram_min_mib:.2f}..{summary.vram_max_mib:.2f} | "
            f"{summary.vram_delta_mib:+.3f} | {summary.vram_slope_mib_per_min:+.4f} |"
        )
    lines.append("")
    lines.append(f"Collected `{len(samples)}` 1 Hz telemetry samples.")
    if summary.failures:
        lines.append("")
        lines.append("## Failures")
        for f in summary.failures:
            lines.append(f"- {f}")
    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Maya-Core Task H32 live mixed soak & RSS/VRAM monitor")
    p.add_argument("--engine", required=True, help="Path to maya-core executable")
    p.add_argument("--model", required=True, help="Path to GGUF model (tiny or full 145 GiB model)")
    p.add_argument("--backend", default="cuda", choices=["cpu", "cuda", "hip", "sycl", "metal"])
    p.add_argument("--gpus", default="0", help="GPU device id(s), e.g. '0' or '0,1'")
    p.add_argument("--parallel", type=int, default=4, help="Concurrent --parallel slots (default 4)")
    p.add_argument("--max-context", type=int, default=1024, help="Context window (default 1024; 0=auto)")
    p.add_argument("--duration-sec", type=float, default=30.0, help="Soak duration in seconds (30 CI, 3600 1h prod)")
    p.add_argument("--sample-interval-sec", type=float, default=1.0, help="RSS/VRAM sampling period in seconds")
    p.add_argument("--reload-cycles", type=int, default=2, help="Post-soak rapid reload verification cycles")
    p.add_argument("--ready-timeout", type=float, default=180.0, help="Timeout waiting for READY (seconds)")
    p.add_argument("--req-timeout", type=float, default=60.0, help="Timeout per stdout line (seconds)")
    p.add_argument("--max-rss-slope-mib-per-min", type=float, default=8.0)
    p.add_argument("--max-rss-delta-mib", type=float, default=64.0)
    p.add_argument("--max-vram-slope-mib-per-min", type=float, default=8.0)
    p.add_argument("--max-vram-delta-mib", type=float, default=64.0)
    p.add_argument("--compute-sanitizer", action="store_true", help="Wrap engine under compute-sanitizer memcheck")
    p.add_argument("--extra-arg", action="append", default=[], help="Extra flag forwarded to maya-core")
    p.add_argument("--json-out", default="", help="Optional path to write JSON report")
    p.add_argument("--md-out", default="", help="Optional path to write Markdown report")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    summary, samples = run_soak(args)
    md = format_markdown(summary, samples)
    print(md, end="")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": asdict(summary), "samples": [asdict(s) for s in samples]}
        with out_p.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    if args.md_out:
        md_p = Path(args.md_out)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        with md_p.open("w", encoding="utf-8") as f:
            f.write(md)

    return 0 if summary.passed else 1


if __name__ == "__main__":
    sys.exit(main())
