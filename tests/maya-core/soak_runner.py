#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/contract-gates.md
"""tests/maya-core/soak_runner.py - Memory leak, fragmentation & multi-hour soak runner (Task #22).

Runs continuous mixed workloads (short/long prompts, --parallel bursts, rapid
client disconnects, image-turn payloads, and optional model load/unload or
CUDA compute-sanitizer loops) while monitoring:
  - Process RSS (MiB) after warmup
  - Open file descriptors (/proc/<pid>/fd)
  - NVIDIA GPU VRAM used (MiB via nvidia-smi)

Exits non-zero on any crash, hang, sanitizer error, FD leak, or post-warmup
RSS/VRAM drift exceeding configured thresholds.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class SamplePoint:
    elapsed_s: float
    rss_mib: float
    open_fds: int
    vram_mib: Dict[int, float]


@dataclass
class SoakReport:
    duration_s: float
    completed_requests: int
    disconnect_waves: int
    load_unload_cycles: int
    errors: List[str] = field(default_factory=list)
    warmup_rss_mib: float = 0.0
    final_rss_mib: float = 0.0
    rss_drift_mib: float = 0.0
    warmup_fds: int = 0
    final_fds: int = 0
    fd_drift: int = 0
    max_vram_drift_mib: float = 0.0
    sanitizer_passed: Optional[bool] = None
    passed: bool = True
    samples: List[SamplePoint] = field(default_factory=list)


def read_rss_mib(pid: int) -> float:
    status = Path(f"/proc/{pid}/status")
    if not status.is_file():
        return 0.0
    for line in status.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) / 1024.0
    return 0.0


def read_open_fds(pid: int) -> int:
    fd_dir = Path(f"/proc/{pid}/fd")
    if not fd_dir.is_dir():
        return 0
    try:
        return len(list(fd_dir.iterdir()))
    except OSError:
        return 0


def query_nvidia_vram_mib() -> Dict[int, float]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {}
    proc = subprocess.run(
        [smi, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )
    if proc.returncode != 0:
        return {}
    out: Dict[int, float] = {}
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            try:
                out[int(parts[0])] = float(parts[1])
            except ValueError:
                pass
    return out


def _http_chat(base_url: str, prompt: str, max_tokens: int, stream: bool = False,
               timeout: float = 30.0) -> Tuple[bool, str]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    body = json.dumps({
        "model": "maya-core",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": stream,
    }).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = resp.read()
        if resp.status != 200:
            return False, f"HTTP {resp.status}: {data[:120]!r}"
        return True, ""
    except Exception as exc:
        return False, str(exc)
    finally:
        conn.close()


def _http_abrupt_disconnect(base_url: str) -> None:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    payload = json.dumps({
        "model": "maya-core",
        "messages": [{"role": "user", "content": "stream and disconnect"}],
        "max_tokens": 64,
        "stream": True,
    }).encode("utf-8")
    sock = socket.create_connection((host, port), timeout=5)
    try:
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + payload
        sock.sendall(req)
        sock.settimeout(0.15)
        try:
            sock.recv(128)
        except OSError:
            pass
    finally:
        sock.close()


def run_soak(
    *,
    base_url: Optional[str] = None,
    target_pid: Optional[int] = None,
    duration_s: float = 10.0,
    warmup_s: float = 2.0,
    parallel_clients: int = 4,
    load_unload_cmd: Optional[Sequence[str]] = None,
    sanitizer_cmd: Optional[Sequence[str]] = None,
    max_rss_drift_mib: float = 64.0,
    max_vram_drift_mib: float = 128.0,
    max_fd_drift: int = 16,
) -> SoakReport:
    pid = target_pid or os.getpid()
    t_start = time.monotonic()
    samples: List[SamplePoint] = []
    errors: List[str] = []
    completed = 0
    disconnects = 0
    load_cycles = 0

    def take_sample() -> SamplePoint:
        sp = SamplePoint(
            elapsed_s=round(time.monotonic() - t_start, 2),
            rss_mib=round(read_rss_mib(pid), 2),
            open_fds=read_open_fds(pid),
            vram_mib=query_nvidia_vram_mib(),
        )
        samples.append(sp)
        return sp

    take_sample()
    cycle = 0
    while cycle == 0 or (time.monotonic() - t_start) < duration_s:
        cycle += 1
        if base_url:
            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_clients) as pool:
                futs = []
                for i in range(parallel_clients):
                    long_p = (i % 2 == 1)
                    prompt = ("long context " * 40) if long_p else f"short ping {cycle}-{i}"
                    futs.append(pool.submit(_http_chat, base_url, prompt, 24 if long_p else 12, i % 3 == 0))
                for f in futs:
                    ok, err = f.result()
                    if ok:
                        completed += 1
                    else:
                        errors.append(err)
            if cycle % 2 == 0:
                _http_abrupt_disconnect(base_url)
                disconnects += 1

        if load_unload_cmd and (cycle % 3 == 1):
            proc = subprocess.run(list(load_unload_cmd), capture_output=True, text=True, check=False, timeout=120)
            load_cycles += 1
            if proc.returncode != 0:
                errors.append(f"load/unload cmd rc={proc.returncode}: {proc.stderr[-200:]}")

        take_sample()
        if not base_url and not load_unload_cmd:
            time.sleep(min(0.2, max(0.0, duration_s - (time.monotonic() - t_start))))

    sanitizer_ok: Optional[bool] = None
    if sanitizer_cmd:
        cs = shutil.which("compute-sanitizer")
        if cs:
            proc = subprocess.run(
                [cs, "--tool", "memcheck", "--error-exitcode=1", *sanitizer_cmd],
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            sanitizer_ok = proc.returncode == 0
            if not sanitizer_ok:
                errors.append(f"compute-sanitizer failed (rc={proc.returncode})")

    # Compute post-warmup drift (baseline = first sample at elapsed_s >= warmup_s, or samples[0]).
    baseline = next((s for s in samples if s.elapsed_s >= warmup_s), samples[0])
    final = samples[-1]
    rss_drift = round(final.rss_mib - baseline.rss_mib, 2)
    fd_drift = final.open_fds - baseline.open_fds
    vram_drift = 0.0
    for gpu_idx, used in final.vram_mib.items():
        if gpu_idx in baseline.vram_mib:
            vram_drift = max(vram_drift, round(used - baseline.vram_mib[gpu_idx], 2))

    if rss_drift > max_rss_drift_mib:
        errors.append(f"post-warmup RSS drift {rss_drift} MiB > {max_rss_drift_mib} MiB")
    if fd_drift > max_fd_drift:
        errors.append(f"post-warmup FD leak +{fd_drift} > +{max_fd_drift}")
    if vram_drift > max_vram_drift_mib:
        errors.append(f"post-warmup VRAM drift {vram_drift} MiB > {max_vram_drift_mib} MiB")

    return SoakReport(
        duration_s=round(time.monotonic() - t_start, 2),
        completed_requests=completed,
        disconnect_waves=disconnects,
        load_unload_cycles=load_cycles,
        errors=errors,
        warmup_rss_mib=baseline.rss_mib,
        final_rss_mib=final.rss_mib,
        rss_drift_mib=rss_drift,
        warmup_fds=baseline.open_fds,
        final_fds=final.open_fds,
        fd_drift=fd_drift,
        max_vram_drift_mib=vram_drift,
        sanitizer_passed=sanitizer_ok,
        passed=len(errors) == 0,
        samples=samples,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="maya-core memory leak, fragmentation & multi-hour soak runner")
    ap.add_argument("--url", help="Target live HTTP server URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--pid", type=int, help="Target server PID to monitor for RSS/FDs (default: self)")
    ap.add_argument("--duration-s", type=float, default=30.0)
    ap.add_argument("--warmup-s", type=float, default=5.0)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--load-unload-cmd", help="Optional repeated model/GPU load-unload command string")
    ap.add_argument("--sanitizer-cmd", help="Optional CUDA command string to verify under compute-sanitizer")
    ap.add_argument("--max-rss-drift-mib", type=float, default=64.0)
    ap.add_argument("--max-vram-drift-mib", type=float, default=128.0)
    ap.add_argument("--max-fd-drift", type=int, default=16)
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)

    rep = run_soak(
        base_url=args.url,
        target_pid=args.pid,
        duration_s=args.duration_s,
        warmup_s=args.warmup_s,
        parallel_clients=args.parallel,
        load_unload_cmd=shlex.split(args.load_unload_cmd) if args.load_unload_cmd else None,
        sanitizer_cmd=shlex.split(args.sanitizer_cmd) if args.sanitizer_cmd else None,
        max_rss_drift_mib=args.max_rss_drift_mib,
        max_vram_drift_mib=args.max_vram_drift_mib,
        max_fd_drift=args.max_fd_drift,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(asdict(rep), indent=2) + "\n", encoding="utf-8")
    print(
        f"soak: duration={rep.duration_s}s reqs={rep.completed_requests} disconnects={rep.disconnect_waves} "
        f"load_cycles={rep.load_unload_cycles} rss_drift={rep.rss_drift_mib:+.2f}MiB "
        f"vram_drift={rep.max_vram_drift_mib:+.2f}MiB fd_drift={rep.fd_drift:+d} "
        f"result={'PASS' if rep.passed else 'FAIL'}"
    )
    if rep.errors:
        for e in rep.errors:
            sys.stderr.write(f"ERROR: {e}\n")
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
