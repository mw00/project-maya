#!/usr/bin/env python3
# Project Maya - qwen4moe
"""tools/qwen4/hw_validate.py - the hardware validation harness of maya-qwen4moe (docs/QWEN4MOE_PLAN.md, Step 9).

Runs the rows of the hardware matrix on the PC it is started on and writes one result file per item plus a JSON and a
Markdown report. Everything about a machine is an option (or a JSON profile of options kept outside the repository):
the GPU indices to use and the ones never to use, the lock files to hold during GPU runs, a GPU temperature that stops
the run, the free disk to keep, files to restore at the end. The code names no machine, user or address.

Items (row:backend; every one can run alone with --rows, each takes the binaries the build row left, or --engine):
  build    configure and build maya-qwen4moe and its tests for the backend (tests/qwen4moe standalone, build-q4-hw-*)
  a        kernel parity: cpu = the whole ctest suite (the CPU reference and CPU lane); a GPU backend = the build's GPU
           kernel parity tests (ctest names matching --gpu-test-regex)
  b        the engine contract (serve/test_qwen4moe_contract.py) on a tiny GGUF, and on the real model with --model
  c        the tiny GGUFs: cpu = the llama.cpp goldens (ctest q4_test_oracle / q4_test_ref); every backend = greedy
           tokens chunked = one-shot, a second request in one session = a fresh process, a GPU backend = the CPU's;
           the row is known_fail / not_available when the goldens are, even when the token checks pass
  d        the real model (--model, a quant folder or a .gguf): load and answer fixed prompts; on the CPU the llama.cpp
           goldens of the real file (tests/qwen4moe/real_oracle/compare.py, teacher-forced logits) when they are of
           that file, else not_run (answered, not compared); a GPU backend's greedy tokens against the CPU's
  f        MTP drafting on and off give the same tokens (real model when given, else the tiny ones)
  j        pictures: the tiny mmproj (--mmproj) end to end, when the engine takes --mmproj
  api      the server API (serve/server.py) answering a chat request through the engine, when the server wires it
  speed    speed lines from the engine's DONE lines (prompt and decode tokens a second), tiny and real
An item that needs a binary, a backend or an option the engine does not have yet is "not_available", never "pass".
Statuses: pass, fail, known_fail (only --known-fail ctest names failed), not_available, not_run (a prerequisite is
missing: no GPU, no model, the machine is not quiet), stopped (temperature, hot flag, disk), error (the harness).

    python tools/qwen4/hw_validate.py --dry-run                     # the plan: commands, disk / RAM budget, time
    python tools/qwen4/hw_validate.py --backends cpu --rows build,a,c,speed
    python tools/qwen4/hw_validate.py --profile <machine>.json --model <quant folder> --resume

A profile is a JSON object of option names (dashes or underscores) and values, e.g. {"gpus": "0,1,2", "never_gpu": "3",
"lock": ["<lock dir>/gpu0"], "max_temp": 80, "min_free_gb": 50}; the command line wins over it. --shell powershell or
wsl prints the commands in that form (Windows over ssh lands in PowerShell; run the harness itself inside WSL for the
WSL rows). Exit code 0 when nothing failed or stopped, 1 otherwise, 2 for a bad command line.

GPU indices are the runtime's own: CUDA by PCI bus (nvidia-smi), HIP in rocminfo's agent order (ROCR's), SYCL the
Level Zero GPU numbers sycl-ls prints (ONEAPI_DEVICE_SELECTOR's); sysfs order only when those tools are missing. In
WSL2 the GPU is not in sysfs (it sits behind /dev/dxg): give --gpus by hand and, with --max-temp, a --temp-cmd that
prints the temperature (e.g. "nvidia-smi.exe --query-gpu=temperature.gpu --format=csv,noheader"). With --max-temp and
no temperature source, or a read that gives no number, GPU items are not run (a run is never unguarded).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKENDS = ("cpu", "cuda", "hip", "sycl")
ROWS = ("build", "a", "b", "c", "d", "f", "j", "api", "speed")
GPU_ROWS = frozenset(("a", "b", "c", "d", "f", "j", "api", "speed"))  # rows that hold the GPU (on a GPU backend)
STATUSES = ("pass", "fail", "known_fail", "not_available", "not_run", "stopped", "error")
EXE_NAME = "maya-qwen4moe" + (".exe" if os.name == "nt" else "")
NOT_BUILT = re.compile(r"backend is not built|not built into|unknown argument|needs cpu, cuda, hip or sycl")

# fixed prompts: token ids of the tiny vocabularies (every id below 512), and texts for the real model
TINY_PROMPTS = ([1, 2, 3, 4, 5, 6, 7, 8],
                [100 + (7 * i) % 300 for i in range(40)],
                [500, 17, 42, 99, 7, 3, 250, 12, 8, 1, 64, 300])
REAL_PROMPTS = ("What is the capital of France? Answer in one sentence.",
                "Write a Python function that returns the n-th Fibonacci number.",
                "List three prime numbers greater than 100.")
TINY_TOKENS = 16
REAL_TOKENS = 64
TIE_MARGIN = 1e-3  # the plan's top-1 rule: a divergence where the reference's top-1/top-2 gap is below this is a tie

# rough minutes per item, for the dry run's expected time (GPU builds compile every kernel)
MINUTES = {"build": {"cpu": 2, "cuda": 15, "hip": 15, "sycl": 25}, "a": 10, "b": 5, "c": 3, "d": 30, "f": 10,
           "j": 5, "api": 5, "speed": 3}
BUILD_GB = 1.5


class Abort(Exception):
    """The run must stop now (temperature, hot flag, disk): every later item is not run."""


# ------------------------------------------------------------------------------------------------------------------
# options
# ------------------------------------------------------------------------------------------------------------------

def int_list(text):
    if text is None or text == "" or text == "auto":
        return None
    out = []
    for p in str(text).split(","):
        p = p.strip()
        if not p.isdigit():
            raise argparse.ArgumentTypeError(f"not a list of GPU indices: {text!r}")
        out.append(int(p))
    return out


def build_parser():
    ap = argparse.ArgumentParser(prog="hw_validate.py", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", help="a JSON file of option values (the command line wins)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and run nothing")
    ap.add_argument("--repo", default=str(ROOT), help="the checkout to build and test (default: this one)")
    ap.add_argument("--out", help="result folder (default: <repo>/hw-results/<commit>)")
    ap.add_argument("--label", default="this-pc", help="the machine's label in the report (never a host name)")
    ap.add_argument("--backends", default="auto", help="cpu,cuda,hip,sycl or auto (cpu + what the PC has)")
    ap.add_argument("--rows", default=",".join(ROWS), help="items to run, comma list of " + ",".join(ROWS))
    ap.add_argument("--resume", action="store_true", help="skip items whose result file says pass on this commit with "
                                                          "the same model, engine binaries, GPUs and options")
    ap.add_argument("--build-root", help="where build-q4-hw-<backend> go (default: the repo)")
    ap.add_argument("--engine", action="append", default=[], metavar="BACKEND=EXE",
                    help="use this engine binary for a backend instead of the build row's")
    ap.add_argument("--generator", default="Ninja")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--cmake-arg", action="append", default=[], help="an extra cmake -D argument (repeatable)")
    ap.add_argument("--cuda-arch", help="CMAKE_CUDA_ARCHITECTURES (default: the GPUs' compute capability)")
    ap.add_argument("--hip-arch", help="CMAKE_HIP_ARCHITECTURES (default: the gfx target rocminfo shows)")
    ap.add_argument("--sycl-cxx", help="the SYCL compiler (default icpx, icx on Windows)")
    ap.add_argument("--known-fail", action="append", default=[], help="a ctest name expected to fail (known_fail)")
    ap.add_argument("--gpu-test-regex", default=r"gpu|cuda|hip|sycl|kernel",
                    help="ctest names that are GPU kernel parity tests (row a on a GPU backend)")
    ap.add_argument("--tiny-dir", help="the tiny GGUFs (default <repo>/bench/qwen4moe; made when missing)")
    ap.add_argument("--model", help="the real model: a quant folder or its (first) .gguf")
    ap.add_argument("--mmproj", help="the vision projector for row j (tiny, or the real one)")
    ap.add_argument("--picture", help="a picture for row j (default: one the harness writes)")
    ap.add_argument("--tokens", type=int, help=f"greedy tokens a prompt (default {TINY_TOKENS} tiny, {REAL_TOKENS} real)")
    ap.add_argument("--context", type=int, default=4096, help="--max-context for the engine starts")
    ap.add_argument("--gpus", type=int_list, help="GPU indices to use, e.g. 0,1 (default: every GPU found but "
                                                  "--never-gpu)")
    ap.add_argument("--never-gpu", type=int_list, help="GPU indices never to use")
    ap.add_argument("--lock", action="append", default=[], help="a lock file to hold during GPU items (repeatable)")
    ap.add_argument("--lock-held-ok", action="store_true", help="a lock file that already exists was taken by hand "
                                                                "for this run")
    ap.add_argument("--hot-flag", action="append", default=[], help="a file whose presence means too hot: stop")
    ap.add_argument("--max-temp", type=float, help="stop at once when a GPU in use reaches this many degrees C")
    ap.add_argument("--temp-cmd", help="a command that prints the GPU temperatures (numbers, one or more)")
    ap.add_argument("--temp-poll", type=float, default=10.0, help="seconds between temperature reads")
    ap.add_argument("--min-free-gb", type=float, default=10.0, help="free disk to keep where the results go")
    ap.add_argument("--max-load", type=float, default=2.0, help="the quiet check: CPU load below this")
    ap.add_argument("--quiet-wait", type=float, default=0.0, help="minutes to wait for a quiet machine")
    ap.add_argument("--no-quiet-check", action="store_true", help="skip the quiet check before GPU items")
    ap.add_argument("--restore-file", action="append", default=[],
                    help="a file to save at the start and put back at the end (e.g. a .wslconfig)")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds an item's command may take")
    ap.add_argument("--shell", choices=("posix", "powershell", "wsl"),
                    default="powershell" if os.name == "nt" else "posix", help="how commands are printed")
    return ap


def load_profile(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a profile is a JSON object of option names and values")
    return {str(k).replace("-", "_"): v for k, v in data.items()}


def parse_args(argv=None):
    ap = build_parser()
    first = ap.parse_args(argv)
    if first.profile:
        try:
            prof = load_profile(first.profile)
        except (OSError, ValueError) as e:
            ap.error(f"--profile: {e}")
        known = {a.dest for a in ap._actions}
        unknown = sorted(set(prof) - known)
        if unknown:
            ap.error("--profile: unknown option(s) " + ", ".join(unknown))
        for k in ("gpus", "never_gpu"):
            if k in prof and not isinstance(prof[k], list):
                prof[k] = int_list(prof[k])
        for k in ("lock", "hot_flag", "restore_file", "known_fail", "cmake_arg", "engine"):
            if k in prof and isinstance(prof[k], str):
                prof[k] = [prof[k]]
        ap.set_defaults(**prof)
        args = ap.parse_args(argv)
    else:
        args = first
    rows = [r.strip() for r in args.rows.split(",") if r.strip()]
    bad = [r for r in rows if r not in ROWS]
    if bad:
        ap.error("--rows: unknown row(s) " + ", ".join(bad))
    args.rows = rows
    if args.backends != "auto":
        bks = [b.strip() for b in args.backends.split(",") if b.strip()]
        bad = [b for b in bks if b not in BACKENDS]
        if bad:
            ap.error("--backends: unknown backend(s) " + ", ".join(bad))
        args.backends = bks
    engines = {}
    for e in args.engine:
        b, sep, exe = e.partition("=")
        if not sep or b not in BACKENDS:
            ap.error(f"--engine {e!r}: BACKEND=EXE with a backend of " + ",".join(BACKENDS))
        engines[b] = exe
    args.engine = engines
    if args.gpus and args.never_gpu:
        both = sorted(set(args.gpus) & set(args.never_gpu))
        if both:
            ap.error(f"--gpus names GPU {both} that --never-gpu forbids")
    return args


# ------------------------------------------------------------------------------------------------------------------
# commands: printing in three forms, running with our own PIDs only
# ------------------------------------------------------------------------------------------------------------------

def _ps_quote(s):
    s = str(s)
    return s if re.fullmatch(r"[A-Za-z0-9_./:=,+\\-]+", s) else "'" + s.replace("'", "''") + "'"


def show(cmd, env=None, cwd=None, shell="posix"):
    """One command as the chosen shell would take it: env assignments first, then the arguments."""
    env = env or {}
    if shell == "powershell":
        pre = "".join(f"$env:{k}={_ps_quote(v)}; " for k, v in env.items())
        loc = f"Set-Location {_ps_quote(cwd)}; " if cwd else ""
        return loc + pre + "& " + " ".join(_ps_quote(c) for c in cmd)
    line = " ".join(shlex.quote(f"{k}={v}") for k, v in env.items())
    line = (line + " " if line else "") + shlex.join([str(c) for c in cmd])
    if cwd:
        line = f"cd {shlex.quote(str(cwd))} && {line}"
    if shell == "wsl":
        return "wsl -e bash -lc " + _ps_quote(line)
    return line


class Runner:
    """Starts the harness's children (each in a group of its own), kills only those, by PID."""

    def __init__(self):
        self.procs = {}
        self.lock = threading.Lock()

    def popen(self, cmd, **kw):
        if os.name == "nt":
            kw.setdefault("creationflags", getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        else:
            kw.setdefault("start_new_session", True)
        p = subprocess.Popen([str(c) for c in cmd], **kw)
        with self.lock:
            self.procs[p.pid] = p
        return p

    def forget(self, p):
        with self.lock:
            self.procs.pop(p.pid, None)

    def kill(self, p):
        if p.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, timeout=30)
            else:
                os.killpg(p.pid, signal.SIGKILL)  # the group we created for it: our PIDs only
        except (OSError, subprocess.SubprocessError):
            try:
                p.kill()
            except OSError:
                pass

    def kill_all(self):
        with self.lock:
            procs = list(self.procs.values())
        for p in procs:
            self.kill(p)

    def run(self, cmd, log, env=None, cwd=None, timeout=3600.0, watch=None):
        """Run to the end with stdout and stderr appended to log; returns (exit code, output text of this run)."""
        log = Path(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        start = log.stat().st_size if log.exists() else 0
        with open(log, "ab") as f:
            f.write(("$ " + show(cmd, cwd=cwd) + "\n").encode())
            f.flush()
            p = self.popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd,
                           env=full_env(env))
            t0 = time.monotonic()
            try:
                while p.poll() is None:
                    if watch:
                        watch()
                    if time.monotonic() - t0 > timeout:
                        self.kill(p)
                        p.wait()
                        raise TimeoutError(f"timed out after {timeout:.0f} s: {show(cmd)}")
                    time.sleep(0.2)
            except BaseException:
                self.kill(p)
                raise
            finally:
                self.forget(p)
        with open(log, "rb") as f:
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
        return p.returncode, text


def full_env(extra):
    env = dict(os.environ)
    env.update({k: str(v) for k, v in (extra or {}).items()})
    return env


def tail(text, n=3):
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return " | ".join(lines[-n:])


# ------------------------------------------------------------------------------------------------------------------
# the machine
# ------------------------------------------------------------------------------------------------------------------

def out_of(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def parse_nvidia_smi(text):
    """Rows of `nvidia-smi --query-gpu=index,name,memory.total,temperature.gpu,driver_version,compute_cap
    --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 5 or not f[0].isdigit():
            continue
        g = {"vendor": "nvidia", "backend": "cuda", "index": int(f[0]), "name": f[1], "driver": f[4]}
        try:
            g["memory_mib"] = int(float(f[2]))
        except ValueError:
            pass
        try:
            g["temp_c"] = float(f[3])
        except ValueError:
            pass
        if len(f) > 5 and re.fullmatch(r"\d+\.\d+", f[5]):
            g["arch"] = f[5].replace(".", "")
        gpus.append(g)
    return gpus


def parse_rocminfo(text):
    """The gfx targets of GPU agents in rocminfo's output, in agent order."""
    targets, agent_gpu, name = [], False, ""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("Agent ") or s.startswith("*******"):
            agent_gpu, name = False, ""
        m = re.match(r"Name:\s+(gfx[0-9a-f]+)\s*$", s)
        if m:
            name = m.group(1)
        if re.match(r"Device Type:\s+GPU", s):
            agent_gpu = True
        if agent_gpu and name and name not in targets[-1:]:
            targets.append(name)
            agent_gpu = False
    return targets


def parse_sycl_ls(text):
    """(Level Zero index, name) of the GPUs in sycl-ls's output, in its order (ONEAPI_DEVICE_SELECTOR's numbers)."""
    out = []
    for line in text.splitlines():
        m = re.match(r"\s*\[(?:ext_oneapi_)?level_zero:gpu(?::(\d+))?\](?:\[(?:ext_oneapi_)?level_zero:(\d+)\])?\s*(.*)",
                     line)
        if not m:
            continue
        idx = m.group(1) if m.group(1) is not None else m.group(2)
        if idx is None:
            continue
        name = m.group(3).split(",", 1)[-1].strip()
        name = re.sub(r"\s+\d+(?:\.\d+)+\s*\[[^\]]*\]\s*$", "", name).strip() or "Level Zero GPU"
        out.append((int(idx), name))
    return out


def sysfs_gpus(drm="/sys/class/drm"):
    """GPUs by PCI vendor from sysfs (Linux): AMD and Intel ones, with a temperature when hwmon has one."""
    out = []
    base = Path(drm)
    if not base.is_dir():
        return out
    for card in sorted(base.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        try:
            vendor = (card / "device" / "vendor").read_text().strip().lower()
        except OSError:
            continue
        kind = {"0x1002": ("amd", "hip"), "0x8086": ("intel", "sycl"), "0x10de": ("nvidia", "cuda")}.get(vendor)
        if not kind:
            continue
        try:
            dev = (card / "device" / "device").read_text().strip().lower()
        except OSError:
            dev = "?"
        g = {"vendor": kind[0], "backend": kind[1], "index": len([x for x in out if x["vendor"] == kind[0]]),
             "name": f"PCI {vendor}:{dev}",
             "temp_paths": [str(p) for p in sorted((card / "device").glob("hwmon/hwmon*/temp*_input"))]}
        out.append(g)
    return out


def read_temps(gpus):
    temps = []
    for g in gpus:
        for p in g.get("temp_paths", ()):
            try:
                temps.append(int(Path(p).read_text().strip()) / 1000.0)
            except (OSError, ValueError):
                pass
    return temps


def detect_gpus():
    nv = parse_nvidia_smi(out_of(["nvidia-smi", "--query-gpu=index,name,memory.total,temperature.gpu,"
                                  "driver_version,compute_cap", "--format=csv,noheader,nounits"]))
    others = [g for g in sysfs_gpus() if g["vendor"] != "nvidia" or not nv]
    gfx = parse_rocminfo(out_of(["rocminfo"])) if any(g["vendor"] == "amd" for g in others) or shutil.which("rocminfo") \
        else []
    sysfs_amd = [g for g in others if g["vendor"] == "amd"]
    sysfs_intel = [g for g in others if g["vendor"] == "intel"]
    # the runtimes number their GPUs in their own order, which need not be sysfs's: HIP/ROCR by rocminfo's agents,
    # SYCL by Level Zero (sycl-ls). Which sysfs sensor belongs to which GPU is then unknown, so each GPU of a vendor
    # watches every sensor of that vendor (stricter, never weaker).
    if gfx:
        every = [p for g in sysfs_amd for p in g.get("temp_paths", ())]
        amd = [{"vendor": "amd", "backend": "hip", "index": i, "name": t, "arch": t, "temp_paths": every,
                "temp_scope": "every AMD GPU's sensor"} for i, t in enumerate(gfx)]
    else:
        amd = sysfs_amd
    l0 = parse_sycl_ls(out_of(["sycl-ls"])) if shutil.which("sycl-ls") else []
    if l0:
        every = [p for g in sysfs_intel for p in g.get("temp_paths", ())]
        intel = [{"vendor": "intel", "backend": "sycl", "index": i, "name": n, "temp_paths": every,
                  "temp_scope": "every Intel GPU's sensor"} for i, n in l0]
    else:
        intel = sysfs_intel
    gpus = nv + amd + intel
    if os.name == "nt" and not gpus:
        for line in out_of(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_VideoController).Name"]).splitlines():
            n = line.strip()
            kind = ("intel", "sycl") if "Arc" in n or "Intel" in n else ("amd", "hip") if "Radeon" in n else None
            if kind:
                gpus.append({"vendor": kind[0], "backend": kind[1],
                             "index": len([g for g in gpus if g["vendor"] == kind[0]]), "name": n})
    return gpus


def toolchains():
    def ver(cmd, pat):
        m = re.search(pat, out_of(cmd))
        return m.group(1) if m else None
    tc = {"cmake": ver(["cmake", "--version"], r"version (\S+)"),
          "ninja": ver(["ninja", "--version"], r"(\S+)"),
          "cuda": ver(["nvcc", "--version"], r"release (\d+\.\d+)") if shutil.which("nvcc") else None,
          "hip": None, "sycl": None}
    hipcc = shutil.which("hipcc") or ("/opt/rocm/bin/hipcc" if Path("/opt/rocm/bin/hipcc").exists() else None)
    if hipcc:
        tc["hip"] = ver([hipcc, "--version"], r"HIP version: (\S+)") or "found"
    for cxx in ("icpx", "icx"):
        if shutil.which(cxx):
            tc["sycl"] = ver([cxx, "--version"], r"(\d+\.\d+\.\d+)") or cxx
            break
    return tc


def cpu_facts():
    facts = {"machine": platform.machine(), "threads": os.cpu_count()}
    try:
        text = Path("/proc/cpuinfo").read_text(errors="replace")
        m = re.search(r"model name\s*:\s*(.*)", text)
        facts["cpu"] = m.group(1).strip() if m else platform.processor()
        fm = re.search(r"flags\s*:\s*(.*)", text)
        flags = set(fm.group(1).split()) if fm else set()
        facts["simd"] = [f for f in ("avx2", "avx512f", "avx512_vnni", "avx512_bf16", "avx_vnni") if f in flags]
        facts["numa_nodes"] = len(list(Path("/sys/devices/system/node").glob("node[0-9]*")))
    except (OSError, AttributeError):
        facts["cpu"] = platform.processor()
    return facts


def mem_available_gb():
    try:
        m = re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())
        return int(m.group(1)) / 1048576 if m else None
    except OSError:
        return None


def cpu_load():
    try:
        a = [int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        time.sleep(1.0)
        b = [int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        d = [y - x for x, y in zip(a, b)]
        total = sum(d[:8])
        idle = d[3] + (d[4] if len(d) > 4 else 0)
        return (total - idle) / total * (os.cpu_count() or 1) if total > 0 else 0.0
    except (OSError, IndexError, ValueError):
        try:
            return os.getloadavg()[0]
        except (AttributeError, OSError):
            return None


def gpu_processes(backend, gpus):
    """PIDs computing on the GPUs we would use (NVIDIA only; other vendors give no list: None)."""
    if backend != "cuda" or not shutil.which("nvidia-smi"):
        return None
    uuids = {}
    for line in out_of(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"]).splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 2 and f[0].isdigit():
            uuids[f[1]] = int(f[0])
    pids = []
    for line in out_of(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"]).splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 2 and f[0].isdigit() and (not gpus or uuids.get(f[1]) in gpus):
            pids.append(int(f[0]))
    return pids


def git_commit(repo):
    c = out_of(["git", "-C", str(repo), "rev-parse", "HEAD"]).strip()
    dirty = out_of(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"]).strip()
    if not c:
        m = Path(repo) / "BUILD.json"
        try:
            c = json.loads(m.read_text()).get("commit", "")
        except (OSError, ValueError):
            c = ""
    return (c or "unknown") + ("+dirty" if dirty else "")


# ------------------------------------------------------------------------------------------------------------------
# the machine rules: locks, hot flags, temperature, disk, restore
# ------------------------------------------------------------------------------------------------------------------

class Guard:
    def __init__(self, args, gpus_in_use, runner, say):
        self.args, self.gpus, self.runner, self.say = args, gpus_in_use, runner, say
        self.note = f"qwen4moe hw_validate pid {os.getpid()}"
        self.taken = []
        self.stop_reason = None
        self._stop = threading.Event()
        self._thread = None
        self.saved = {}
        self.restore_dir = None

    # temperature ---------------------------------------------------------------------------------------------
    def temperatures(self, gpus=None):
        return self.reading(gpus)[0]

    def reading(self, gpus=None):
        """(temperatures, problem): problem names a GPU (or the --temp-cmd) that gave no number this time."""
        gpus = self.gpus if gpus is None else gpus
        if self.args.temp_cmd:
            text = out_of(shlex.split(self.args.temp_cmd, posix=os.name != "nt"))
            temps = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]
            return temps, None if temps else "--temp-cmd printed no number"
        temps, missing = [], []
        nv = [g for g in gpus if g.get("vendor") == "nvidia"]
        if nv:
            want = {g["index"] for g in nv}
            got = {}
            if shutil.which("nvidia-smi"):
                for g in parse_nvidia_smi(out_of(["nvidia-smi", "--query-gpu=index,name,memory.total,temperature.gpu,"
                                                   "driver_version", "--format=csv,noheader,nounits"])):
                    if g["index"] in want and "temp_c" in g:
                        got[g["index"]] = g["temp_c"]
            temps += list(got.values())
            missing += [f"nvidia #{i}" for i in sorted(want - set(got))]
        for g in gpus:
            if g.get("vendor") == "nvidia":
                continue
            t = read_temps([g])
            if t:
                temps += t
            else:
                missing.append(f"{g.get('vendor', g.get('backend', '?'))} #{g.get('index', '?')}")
        if not gpus:
            missing.append("no GPU")
        return temps, ("no temperature from " + ", ".join(missing)) if missing else None

    def temp_source(self, gpus=None):
        """What reads the temperature of every GPU given; None when one of them has no source."""
        gpus = self.gpus if gpus is None else gpus
        if self.args.temp_cmd:
            return "--temp-cmd"
        if not gpus:
            return None
        src = set()
        for g in gpus:
            if g.get("vendor") == "nvidia" and shutil.which("nvidia-smi"):
                src.add("nvidia-smi")
            elif g.get("vendor") != "nvidia" and g.get("temp_paths"):
                src.add("sysfs hwmon")
            else:
                return None
        return " + ".join(sorted(src))

    def check(self):
        """Raises Abort when a rule says stop; called between items and while a command runs."""
        if self.stop_reason:
            raise Abort(self.stop_reason)
        for f in self.args.hot_flag:
            if Path(f).expanduser().exists():
                self.stop_reason = f"the hot flag {f} is set"
                raise Abort(self.stop_reason)

    def _halt(self, reason):
        self.stop_reason = reason
        self.say("STOP: " + reason + "; killing our processes")
        self.runner.kill_all()

    def _temp_rule(self, gpus):
        """Reads the temperature once; stops the run when it is too hot or cannot be read. True when stopped."""
        try:
            temps, problem = self.reading(gpus)
        except (OSError, ValueError) as e:
            temps, problem = [], f"the temperature read failed: {e}"
        if problem:
            self._halt(f"{problem} (--max-temp {self.args.max_temp:g} cannot be enforced)")
            return True
        hot = [t for t in temps if t >= self.args.max_temp]
        if hot:
            self._halt(f"a GPU reached {max(hot):.0f} C (limit {self.args.max_temp:.0f} C)")
            return True
        return False

    def _watch(self, gpus, temps_on):
        while not self._stop.wait(self.args.temp_poll):
            for f in self.args.hot_flag:
                if Path(f).expanduser().exists():
                    self._halt(f"the hot flag {f} is set")
                    return
            if temps_on and self._temp_rule(gpus):
                return

    def start_watch(self, gpus=None, temps=True):
        """Watches the hot flags, and with --max-temp the temperature of gpus, while an item runs (a thread that
        kills our children when a rule says stop). Returns a reason when the item must not run: --max-temp is set
        and the GPUs' temperature cannot be read. A first read happens here, before the item starts."""
        gpus = self.gpus if gpus is None else gpus
        temps_on = temps and self.args.max_temp is not None
        if self._thread:
            return None
        if temps_on:
            if not self.temp_source(gpus):
                return (f"--max-temp {self.args.max_temp:g} is set but no temperature source covers the GPUs in use "
                        "(give --temp-cmd)")
            try:
                temps, problem = self.reading(gpus)
            except (OSError, ValueError) as e:
                temps, problem = [], str(e)
            if problem:
                return f"--max-temp {self.args.max_temp:g} is set but {problem}"
            hot = [t for t in temps if t >= self.args.max_temp]
            if hot:  # too hot already: stop_reason is set, the caller's check() stops the run
                self._halt(f"a GPU reached {max(hot):.0f} C (limit {self.args.max_temp:.0f} C)")
                return None
        if temps_on or self.args.hot_flag:
            self._thread = threading.Thread(target=self._watch, args=(gpus, temps_on), daemon=True)
            self._thread.start()
        return None

    def stop_watch(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        self._stop = threading.Event()

    # locks -----------------------------------------------------------------------------------------------------
    def held_by_others(self):
        out = []
        for f in self.args.lock:
            p = Path(f).expanduser()
            if p.exists() and p not in self.taken:
                try:
                    who = p.read_text(errors="replace").strip().splitlines()[:1]
                except OSError:
                    who = []
                if who != [self.note]:
                    out.append(f"{p} ({who[0] if who else 'no note'})")
        return out

    def take_locks(self):
        lost = []
        for f in self.args.lock:
            p = Path(f).expanduser()
            if p in self.taken:
                continue
            try:
                with open(p, "x", encoding="utf-8") as fh:
                    fh.write(self.note + "\n")
                self.taken.append(p)
            except FileExistsError:
                if not self.args.lock_held_ok:
                    lost.append(str(p))
        if lost:
            self.release_locks()
            raise RuntimeError("lock(s) held by someone else: " + ", ".join(lost))

    def release_locks(self):
        for p in self.taken:
            try:
                if p.read_text(errors="replace").strip().splitlines()[:1] == [self.note]:
                    p.unlink()
            except OSError:
                pass
        self.taken = []

    # quiet check -----------------------------------------------------------------------------------------------
    def quiet_reasons(self, backend, gpu_indices):
        why = []
        load = cpu_load()
        if load is not None and load >= self.args.max_load:
            why.append(f"CPU load {load:.1f} (limit {self.args.max_load:g})")
        pids = gpu_processes(backend, gpu_indices)
        mine = set(self.runner.procs)
        if pids:
            others = [p for p in pids if p not in mine]
            if others:
                why.append("other GPU processes: " + ",".join(map(str, others)))
        held = self.held_by_others()
        if held and not self.args.lock_held_ok:
            why.append("held lock(s): " + ", ".join(held))
        for f in self.args.hot_flag:
            if Path(f).expanduser().exists():
                why.append(f"hot flag {f}")
        return why

    def wait_quiet(self, backend, gpu_indices):
        if self.args.no_quiet_check:
            return []
        end = time.monotonic() + self.args.quiet_wait * 60
        while True:
            why = self.quiet_reasons(backend, gpu_indices)
            if not why or time.monotonic() >= end:
                return why
            time.sleep(20)

    # disk ------------------------------------------------------------------------------------------------------
    def disk_ok(self, where):
        free = shutil.disk_usage(where).free / 1e9
        if free < self.args.min_free_gb:
            self.stop_reason = f"free disk {free:.1f} GB is below --min-free-gb {self.args.min_free_gb:g}"
            raise Abort(self.stop_reason)
        return free

    # restore ---------------------------------------------------------------------------------------------------
    def save_files(self, out):
        self.restore_dir = Path(out) / "restore"
        for i, f in enumerate(self.args.restore_file):
            p = Path(f).expanduser()
            if p.is_file():
                self.restore_dir.mkdir(parents=True, exist_ok=True)
                copy = self.restore_dir / f"{i}-{p.name}"
                shutil.copy2(p, copy)
                self.saved[str(p)] = str(copy)
            else:
                self.saved[str(p)] = None  # absent at the start: removed again at the end

    def restore_files(self):
        done = []
        for p, copy in self.saved.items():
            path = Path(p)
            try:
                if copy is None:
                    if path.exists():
                        path.unlink()
                        done.append(f"removed {p} (absent at the start)")
                elif not path.exists() or path.read_bytes() != Path(copy).read_bytes():
                    shutil.copy2(copy, path)
                    done.append(f"restored {p}")
            except OSError as e:
                done.append(f"could not restore {p}: {e}")
        return done


# ------------------------------------------------------------------------------------------------------------------
# the engine, spoken to over its stdio protocol (docs/qwen4moe/PROTOCOL.md)
# ------------------------------------------------------------------------------------------------------------------

class EngineError(Exception):
    pass


class Engine:
    def __init__(self, runner, exe, model, args, log, env=None, ready_s=900.0, line_s=600.0):
        self.runner, self.line_s = runner, line_s
        self.cmd = [str(exe), "--serve", "--model", str(model)] + [str(a) for a in args]
        self.log = Path(log)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.err = open(self.log, "ab")
        self.err.write(("$ " + show(self.cmd, env=env) + "\n").encode())
        self.err.flush()
        self.p = runner.popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err,
                              env=full_env(env), text=True, encoding="utf-8", bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.info, self.ready = {}, None
        t0 = time.monotonic()
        try:
            while True:
                line = self._line(max(1.0, ready_s - (time.monotonic() - t0)))
                if line is None:
                    raise EngineError("the engine exited before READY: " + self.last_err())
                if line.startswith("INFO "):
                    for tok in line.split()[1:]:
                        k, sep, v = tok.partition("=")
                        if sep:
                            self.info[k] = v
                elif line.startswith("READY "):
                    self.ready = line.split()
                    break
        except BaseException:
            self.close(kill=True)  # no `with` was entered: the process, its log handle and the runner's entry
            raise
        self.ready_s = time.monotonic() - t0

    def _pump(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put(None)

    def _line(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            self.close(kill=True)
            raise EngineError(f"no line from the engine in {timeout:.0f} s")

    def last_err(self):
        self.err.flush()
        try:
            text = self.log.read_text(errors="replace")
        except OSError:
            return ""
        return tail(text, 2)

    def gen(self, ids, n, logprobs=None, **keys):
        """One greedy request: returns {tokens, lps (each a list of (id, logprob) alternatives), done fields}."""
        kv = {"temperature": "0"}
        if logprobs is not None:
            kv["logprobs"] = str(logprobs)
        kv.update({k: str(v) for k, v in keys.items()})
        line = f"GEN {n} " + " ".join(f"{k}={v}" for k, v in kv.items()) + " " + ",".join(map(str, ids))
        try:
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()
        except OSError as e:
            raise EngineError(f"the engine's stdin closed: {e}; " + self.last_err())
        toks, lps, errs = [], [], []
        while True:
            ln = self._line(self.line_s)
            if ln is None:
                raise EngineError("the engine exited during a request: " + self.last_err())
            f = ln.split()
            if not f:
                continue
            if f[0] == "T":
                toks.append(int(f[1]))
            elif f[0] == "LP":
                alts = []
                for a in f[3:]:
                    i, _, v = a.partition(":")
                    alts.append((int(i), float(v)))
                lps.append(alts)
            elif f[0] == "ERR":
                errs.append(ln)
            elif f[0] == "DONE":
                vals = f[1:]
                done = {"generated": int(vals[0]), "prompt_tokens": int(vals[1]), "prompt_ms": float(vals[2]),
                        "decode_ms": float(vals[3]), "finish": vals[4]}
                if len(vals) >= 7:
                    done["drafts_accepted"], done["drafts_offered"] = int(vals[5]), int(vals[6])
                if errs:
                    raise EngineError("the engine refused the request: " + errs[0])
                return {"tokens": toks, "lps": lps, "done": done}

    def close(self, kill=False):
        try:
            if not kill and self.p.poll() is None:
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
                self.p.wait(timeout=60)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
        if self.p.poll() is None:
            self.runner.kill(self.p)
            self.p.wait()
        self.runner.forget(self.p)
        try:
            self.err.close()
        except OSError:
            pass
        return self.p.returncode

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close(kill=exc[0] is not None)


def compare_tokens(ref, got, ref_lps=None, margin=TIE_MARGIN):
    """(same, note): tokens equal, or equal up to a divergence where the reference's top-1/top-2 logprob gap is below
    margin (a tie the plan's top-1 rule allows; nothing after it is compared)."""
    n = min(len(ref), len(got))
    for i in range(n):
        if ref[i] != got[i]:
            if ref_lps and i < len(ref_lps) and len(ref_lps[i]) >= 2:
                gap = ref_lps[i][0][1] - ref_lps[i][1][1]
                if gap < margin:
                    return True, f"tie at token {i} (reference gap {gap:.2e}), compared up to it"
            return False, f"token {i}: reference {ref[i]}, got {got[i]}"
    if len(ref) != len(got):
        return False, f"lengths differ: reference {len(ref)}, got {len(got)}"
    return True, ""


# ------------------------------------------------------------------------------------------------------------------
# the harness
# ------------------------------------------------------------------------------------------------------------------

class Item:
    def __init__(self, row, backend):
        self.row, self.backend = row, backend
        self.key = f"{row}-{backend}"

    def gpu(self):
        return self.backend != "cpu" and self.row in GPU_ROWS


class Harness:
    def __init__(self, args, out=sys.stdout):
        self.args = args
        self.stream = out
        self.repo = Path(args.repo).resolve()
        self.commit = git_commit(self.repo)
        self.outdir = Path(args.out) if args.out else self.repo / "hw-results" / self.commit[:12]
        self.build_root = Path(args.build_root) if args.build_root else self.repo
        self.tiny_dir = Path(args.tiny_dir) if args.tiny_dir else self.repo / "bench" / "qwen4moe"
        self.runner = Runner()
        self.gpus_found = detect_gpus()
        self.tc = toolchains()
        self.backends = self.pick_backends()
        self.results = {}

    def say(self, text):
        try:
            print(text, file=self.stream, flush=True)
        except (OSError, ValueError):  # the terminal is gone (a dropped ssh session): the files still get written
            pass

    # what the PC has ----------------------------------------------------------------------------------------------
    def pick_backends(self):
        if self.args.backends != "auto":
            return list(self.args.backends)
        # a GPU backend needs both: a GPU of its vendor and the toolchain to build for it (an Intel desktop's
        # integrated graphics without oneAPI is no test target)
        out = ["cpu"]
        for b in ("cuda", "hip", "sycl"):
            if any(g["backend"] == b for g in self.gpus_found) and self.tc.get(b):
                out.append(b)
        return out

    def gpus_for(self, backend):
        never = set(self.args.never_gpu or [])
        found = [g for g in self.gpus_found if g["backend"] == backend]
        if self.args.gpus is not None:
            want = [i for i in self.args.gpus if i not in never]
            return [g for g in found if g["index"] in want] or [{"index": i, "backend": backend} for i in want
                                                                if not found]
        return [g for g in found if g["index"] not in never]

    def gpu_env(self, backend):
        idx = ",".join(str(g["index"]) for g in self.gpus_for(backend))
        if backend == "cuda":
            return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": idx}
        if backend == "hip":
            # HIP numbers its devices among those ROCR leaves visible: filter in one place only (ROCR on Linux; on
            # Windows there is no ROCR and HIP_VISIBLE_DEVICES takes the physical indices)
            return {"HIP_VISIBLE_DEVICES": idx} if os.name == "nt" else {"ROCR_VISIBLE_DEVICES": idx}
        if backend == "sycl":
            return {"ONEAPI_DEVICE_SELECTOR": "level_zero:" + (idx or "*")}
        return {}

    def engine_args(self, backend):
        a = ["--max-context", str(self.args.context)]
        if backend != "cpu":
            a += ["--backend", backend]
            # gpu_env() makes only the chosen GPUs visible, so inside the engine they are 0..n-1
            gl = self.gpus_for(backend)
            if gl:
                a += ["--gpus", ",".join(str(i) for i in range(len(gl)))]
        return a

    def build_dir(self, backend):
        return self.build_root / f"build-q4-hw-{backend}"

    def exe(self, backend):
        if backend in self.args.engine:
            return Path(self.args.engine[backend])
        return self.build_dir(backend) / EXE_NAME

    def tiny_files(self):
        files = sorted(p for p in self.tiny_dir.glob("q4tiny-*.gguf") if "dense" not in p.name)
        return files

    def real_model(self):
        if not self.args.model:
            return None
        p = Path(self.args.model)
        if p.is_dir():
            parts = sorted(p.glob("*-00001-of-*.gguf")) or sorted(p.glob("*.gguf"))
            parts = [x for x in parts if "mmproj" not in x.name.lower()]
            return parts[0] if parts else None
        return p

    def model_bytes(self):
        if not self.args.model:
            return 0
        p = Path(self.args.model)
        files = list(p.glob("*.gguf")) if p.is_dir() else [p]
        return sum(f.stat().st_size for f in files if f.is_file())

    def items(self):
        return [Item(r, b) for b in self.backends for r in self.args.rows]

    def tokens(self, real):
        return self.args.tokens or (REAL_TOKENS if real else TINY_TOKENS)

    # build commands ------------------------------------------------------------------------------------------------
    def configure_cmd(self, backend):
        b = self.build_dir(backend)
        cmd = ["cmake", "-S", self.repo / "tests" / "qwen4moe", "-B", b, "-G", self.args.generator,
               "-DCMAKE_BUILD_TYPE=Release"]
        if backend == "cuda":
            arch = self.args.cuda_arch or ";".join(sorted({g["arch"] for g in self.gpus_for("cuda") if g.get("arch")})) \
                or "70"
            cmd += ["-DMAYA_ENABLE_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}"]
        elif backend == "hip":
            arch = self.args.hip_arch or ";".join(sorted({g["arch"] for g in self.gpus_for("hip") if g.get("arch")})) \
                or "gfx1151"
            cmd += ["-DMAYA_ENABLE_HIP=ON", f"-DCMAKE_HIP_ARCHITECTURES={arch}", f"-DGPU_TARGETS={arch}"]
        elif backend == "sycl":
            cxx = self.args.sycl_cxx or ("icx" if os.name == "nt" else "icpx")
            cmd += ["-DMAYA_ENABLE_SYCL=ON", f"-DCMAKE_CXX_COMPILER={cxx}"]
            if os.name == "nt":
                cmd += [f"-DCMAKE_C_COMPILER={cxx}"]
        cmd += list(self.args.cmake_arg)
        return cmd

    def build_cmd(self, backend):
        return ["cmake", "--build", self.build_dir(backend), "-j", str(self.args.jobs)]

    def ctest_cmd(self, backend, regex=None):
        cmd = ["ctest", "--test-dir", self.build_dir(backend), "--timeout", "900", "-j", "4", "--output-on-failure"]
        return cmd + (["-R", regex] if regex else [])

    def contract_env(self, backend, gguf):
        env = {"MAYA_TEST_Q4_ENGINE": str(self.exe(backend)), "MAYA_TEST_Q4_GGUF": str(gguf)}
        extra = self.engine_args(backend)[2:]  # without --max-context (the test sets its own)
        if extra:
            env["MAYA_TEST_ARGS"] = shlex.join(extra)
        env.update(self.gpu_env(backend))
        return env

    def pytest_cmd(self):
        return [sys.executable, "-m", "pytest", "serve/test_qwen4moe_contract.py", "-q", "-p", "no:cacheprovider"]

    # the plan (dry run) ------------------------------------------------------------------------------------------------
    def plan_of(self, it):
        """(commands, notes) of one item, as they would run."""
        b, sh, cwd = it.backend, self.args.shell, self.repo
        env = self.gpu_env(b)
        exe = self.exe(b)
        tiny = self.tiny_dir / "q4tiny-full.gguf"
        eng = lambda m, extra=(): show([exe, "--serve", "--model", m] + self.engine_args(b) + list(extra),  # noqa
                                       env=env, shell=sh)
        real = self.real_model()
        if it.row == "build":
            cmds = [show(self.configure_cmd(b), shell=sh), show(self.build_cmd(b), shell=sh)]
            notes = [] if b == "cpu" or self.tc.get(b) else [f"no {b} toolchain found on PATH: not_available"]
            return cmds, notes
        if it.row == "a":
            if b == "cpu":
                return [show(self.ctest_cmd(b), shell=sh)], ["the whole CPU suite (reference and CPU lane)"]
            return [show(["ctest", "--test-dir", self.build_dir(b), "-N"], shell=sh),
                    show(self.ctest_cmd(b, self.args.gpu_test_regex), env=env, shell=sh)], \
                ["not_available until the build lists GPU kernel parity tests"]
        if it.row == "b":
            cmds = [show(self.pytest_cmd(), env=self.contract_env(b, tiny), cwd=cwd, shell=sh)]
            if real:
                cmds.append(show(self.pytest_cmd(), env=self.contract_env(b, real), cwd=cwd, shell=sh))
            return cmds, []
        if it.row == "c":
            cmds = [show(self.ctest_cmd(b, r"q4_test_(oracle|ref)$"), shell=sh)] if b == "cpu" else []
            for m in self.tiny_files() or [tiny]:
                cmds.append(eng(m) + f"   # {len(TINY_PROMPTS)} prompts, GEN {self.tokens(False)} greedy, chunk 512 "
                                     "and 3, then a second request in the session")
            return cmds, [] if b == "cpu" else ["each fixture's tokens against the CPU engine's"]
        if it.row == "d":
            if not real:
                return [], ["not_run without --model"]
            cmds = [eng(real) + f"   # {len(REAL_PROMPTS)} prompts, GEN {self.tokens(True)} greedy"]
            if b == "cpu":
                cmds.append(show([sys.executable, "tests/qwen4moe/real_oracle/compare.py", "--model", real, "--build",
                                  self.build_dir("cpu")], cwd=cwd, shell=sh)
                            + "   # when the goldens are of this file")
            if b != "cpu":
                cmds.append(show([self.exe("cpu"), "--serve", "--model", real] + self.engine_args("cpu"), shell=sh)
                            + "   # the CPU reference's tokens")
            return cmds, []
        if it.row == "f":
            m = real or tiny
            return [eng(m, ["--drafting", "mtp"]), eng(m, ["--drafting", "off"])], ["same greedy tokens"]
        if it.row == "j":
            return [eng(real or tiny, ["--mmproj", self.args.mmproj or "<--mmproj>"])], \
                ["not_available until the engine takes --mmproj" if not self.args.mmproj else "GENI with a picture"]
        if it.row == "api":
            return [show([sys.executable, "serve/server.py", "--engine", "maya", "--config", "<out>/api/config.json",
                          "--port", "<free port>"], env=env, cwd=cwd, shell=sh)], \
                ["POST /v1/chat/completions; not_available until serve/server.py wires qwen4moe"]
        if it.row == "speed":
            cmds = [eng(tiny) + "   # 2 x GEN 64 greedy"]
            if real:
                cmds.append(eng(real) + "   # a warm-up, then 3 answers of 256 tokens")
            return cmds, []
        return [], []

    def minutes_of(self, it):
        m = MINUTES[it.row]
        m = m[it.backend] if isinstance(m, dict) else m
        if it.row in ("b", "d", "speed", "f") and self.real_model():
            m += 15
        return m

    def dry_run(self):
        a = self.args
        self.say(f"qwen4moe hardware validation - plan (dry run, nothing is run)")
        self.say(f"  commit {self.commit}; machine label {a.label}; results {self.outdir}")
        cf = cpu_facts()
        self.say(f"  OS {platform.system()} {platform.release()}; CPU {cf.get('cpu', '?')} ({cf.get('threads')} "
                 f"threads; {','.join(cf.get('simd', [])) or 'no AVX2'})")
        for g in self.gpus_found:
            self.say(f"  GPU {g['vendor']} #{g['index']}: {g.get('name', '?')}"
                     + (f" ({g['arch']})" if g.get("arch") else "") + (f", driver {g['driver']}" if g.get("driver")
                                                                       else ""))
        if not self.gpus_found:
            self.say("  GPU none found" + (" (WSL2: the GPU is behind /dev/dxg, not in sysfs; give --gpus, and "
                                           "--temp-cmd with --max-temp)" if Path("/dev/dxg").exists() else ""))
        self.say("  toolchains: " + ", ".join(f"{k} {v}" for k, v in self.tc.items() if v) or "none")
        self.say(f"  backends: {','.join(self.backends)}; rows: {','.join(a.rows)}")
        for b in ("cuda", "hip", "sycl"):
            if b not in self.backends and any(g["backend"] == b for g in self.gpus_found):
                self.say(f"  ({b} left out: a GPU is there but no {b} toolchain; --backends {b} forces it)")
        for b in self.backends:
            if b != "cpu":
                gl = self.gpus_for(b)
                self.say(f"  {b}: GPUs {[g['index'] for g in gl] or 'none'} (never: {a.never_gpu or []}); env "
                         + show([], env=self.gpu_env(b), shell=a.shell).strip())
        self.say("rules:")
        self.say(f"  locks held during GPU items: {', '.join(a.lock) or 'none'}; hot flags: "
                 f"{', '.join(a.hot_flag) or 'none'}")
        g = Guard(a, [x for b in self.backends if b != "cpu" for x in self.gpus_for(b)], self.runner, self.say)
        src = g.temp_source()
        self.say(f"  temperature stop: " + (f"{a.max_temp:g} C, read by {src or 'NOTHING (give --temp-cmd)'}"
                                            if a.max_temp is not None else "none"))
        self.say(f"  quiet check: {'off' if a.no_quiet_check else f'load < {a.max_load:g}, no other GPU process'}"
                 f"; restore at the end: {', '.join(a.restore_file) or 'nothing'}; kill: our own PIDs only")
        self.say("budget:")
        where = self.outdir if self.outdir.exists() else self.repo
        free = shutil.disk_usage(where).free / 1e9
        need = BUILD_GB * sum(1 for it in self.items() if it.row == "build")
        ok = free - need >= a.min_free_gb
        self.say(f"  disk: {free:.1f} GB free; builds need about {need:.1f} GB; keep {a.min_free_gb:g} GB -> "
                 + ("OK" if ok else "TOO LITTLE"))
        mb = self.model_bytes() / 1e9
        ram = mem_available_gb()
        if self.args.model:
            fits = ram is not None and mb * 1.1 <= ram
            self.say(f"  RAM: model {mb:.1f} GB; MemAvailable {ram if ram is None else f'{ram:.1f}'} GB -> "
                     + ("fits the CPU reference" if fits else "the CPU reference may not fit (rows d, f on cpu)"))
        else:
            self.say(f"  RAM: no --model (real-model rows not run); MemAvailable "
                     f"{ram if ram is None else f'{ram:.1f}'} GB")
        self.say("items:")
        total = 0
        for it in self.items():
            cmds, notes = self.plan_of(it)
            mins = self.minutes_of(it)
            total += mins
            self.say(f"  [{it.key}] about {mins} min" + (" (GPU: quiet check, locks, temperature watch)"
                                                          if it.gpu() else ""))
            for c in cmds:
                self.say("    " + c)
            for n in notes:
                self.say("    # " + n)
        self.say(f"expected time: about {total} min ({total / 60:.1f} h)")
        if a.shell != "wsl":
            self.say("in WSL: wsl -e python3 tools/qwen4/hw_validate.py ... (the same options)")
        return 0

    # running -------------------------------------------------------------------------------------------------------
    def machine_record(self):
        cf = cpu_facts()
        return {"label": self.args.label, "os": f"{platform.system()} {platform.release()}",
                "cpu": cf.get("cpu"), "threads": cf.get("threads"), "simd": cf.get("simd"),
                "numa_nodes": cf.get("numa_nodes"),
                "gpus": [{k: v for k, v in g.items() if k != "temp_paths"} for g in self.gpus_found],
                "toolchains": self.tc, "python": platform.python_version()}

    def result_path(self, it):
        return self.outdir / "items" / f"{it.key}.json"

    def fingerprint(self, it):
        """The options that change what an item measures; --resume keeps a result only when they are the same."""
        if it.row == "build":
            return {"configure": [str(c) for c in self.configure_cmd(it.backend)]}

        def exe_id(b):
            p = self.exe(b)
            try:
                s = p.stat()
                return [str(p.resolve()), s.st_size, s.st_mtime_ns]
            except OSError:
                return [str(p), None, None]
        real = self.real_model()
        return {"model": str(real.resolve()) if real else None, "model_bytes": self.model_bytes(),
                "engine": {b: exe_id(b) for b in sorted({it.backend, "cpu"})},
                "gpus": [g["index"] for g in self.gpus_for(it.backend)] if it.backend != "cpu" else [],
                "tokens": self.args.tokens, "context": self.args.context, "mmproj": self.args.mmproj,
                "picture": self.args.picture, "tiny_dir": str(self.tiny_dir.resolve()),
                "known_fail": sorted(self.args.known_fail)}

    def previous(self, it):
        try:
            r = json.loads(self.result_path(it).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if r.get("commit") != self.commit or r.get("options") != self.fingerprint(it):
            return None
        return r

    def log_of(self, it):
        return self.outdir / "logs" / f"{it.key}.log"

    def run(self):
        a = self.args
        self.outdir.mkdir(parents=True, exist_ok=True)
        used = [g for b in self.backends if b != "cpu" for g in self.gpus_for(b)]
        guard = Guard(a, used, self.runner, self.say)
        guard.save_files(self.outdir)
        aborted = None
        self.say(f"qwen4moe hw_validate: commit {self.commit}, backends {','.join(self.backends)}, results "
                 f"{self.outdir}")
        old_handlers = self.trap_signals()
        try:
            for it in self.items():
                if a.resume:
                    prev = self.previous(it)
                    if prev and prev.get("status") in ("pass", "known_fail"):
                        self.results[it.key] = prev
                        self.say(f"[{it.key}] {prev['status']} (kept from an earlier run)")
                        continue
                if aborted:
                    self.record(it, "not_run", f"the run stopped: {aborted}", 0.0, {})
                    continue
                try:
                    guard.check()
                    guard.disk_ok(self.outdir)
                    self.one(it, guard)
                except Abort as e:
                    aborted = str(e)
                    self.record(it, "stopped", aborted, 0.0, {})
        except KeyboardInterrupt:
            aborted = "interrupted"
            self.runner.kill_all()
        finally:
            guard.stop_watch()
            self.runner.kill_all()
            guard.release_locks()
            restored = guard.restore_files()
            for r in restored:
                self.say("restore: " + r)
        try:
            self.write_report(restored, aborted)
        finally:
            self.restore_signals(old_handlers)
        bad = [r for r in self.results.values() if r["status"] in ("fail", "error", "stopped")]
        return 1 if bad or aborted else 0

    TRAPPED = ("SIGTERM", "SIGHUP", "SIGBREAK")

    def trap_signals(self):
        """SIGTERM, SIGHUP (a dropped ssh session) and SIGBREAK (Windows) take the Ctrl-C path, so our children are
        killed, the locks released and the files restored. Only the main thread can install handlers."""
        old = {}
        if threading.current_thread() is not threading.main_thread():
            return old

        def handler(signum, frame):
            for s in old:  # a second signal must not cut the clean-up short
                try:
                    signal.signal(s, signal.SIG_IGN)
                except (OSError, ValueError):
                    pass
            raise KeyboardInterrupt(f"signal {signum}")
        for name in self.TRAPPED:
            s = getattr(signal, name, None)
            if s is None:
                continue
            try:
                old[s] = signal.signal(s, handler)
            except (OSError, ValueError):
                pass
        return old

    def restore_signals(self, old):
        for s, h in old.items():
            try:
                signal.signal(s, h if h is not None else signal.SIG_DFL)
            except (OSError, ValueError, TypeError):
                pass

    def one(self, it, guard):
        t0 = time.monotonic()
        self.say(f"[{it.key}] ...")
        holding = False
        try:
            if it.gpu():
                if not self.gpus_for(it.backend):
                    return self.record(it, "not_run", f"no {it.backend} GPU found (or every one excluded)", t0, {})
                why = guard.wait_quiet(it.backend, [g["index"] for g in self.gpus_for(it.backend)])
                if why:
                    return self.record(it, "not_run", "the machine is not quiet: " + "; ".join(why), t0, {})
                try:
                    guard.take_locks()
                except RuntimeError as e:
                    return self.record(it, "not_run", str(e), t0, {})
                holding = True
            # the watcher: the hot flags on every item, the temperature (first read now) on a GPU item
            why = guard.start_watch(self.gpus_for(it.backend) if it.gpu() else [], temps=it.gpu())
            if why:
                return self.record(it, "not_run", why, t0, {})
            guard.check()
            status, reason, details = getattr(self, "row_" + it.row)(it, guard)
            guard.check()
        except Abort:
            raise
        except TimeoutError as e:
            guard.check()
            status, reason, details = "fail", str(e), {}
        except EngineError as e:
            guard.check()
            status, reason, details = "fail", str(e), {}
        except Exception as e:  # the harness itself: recorded, the run goes on
            guard.check()
            status, reason, details = "error", f"{type(e).__name__}: {e}", {}
        finally:
            guard.stop_watch()
            if holding:
                guard.release_locks()
        return self.record(it, status, reason, t0, details)

    def record(self, it, status, reason, t0, details):
        r = {"item": it.key, "row": it.row, "backend": it.backend, "status": status, "reason": reason,
             "commit": self.commit, "options": self.fingerprint(it), "machine": self.machine_record(),
             "details": details,
             "seconds": round(time.monotonic() - t0, 1) if t0 else 0.0,
             "finished": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
             "log": str(self.log_of(it)) if self.log_of(it).exists() else None}
        p = self.result_path(it)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(r, indent=1), encoding="utf-8")
        os.replace(tmp, p)
        self.results[it.key] = r
        self.say(f"[{it.key}] {status}" + (f": {reason}" if reason else ""))
        return r

    # helpers of the rows -----------------------------------------------------------------------------------------------
    def need_exe(self, backend):
        exe = self.exe(backend)
        if not exe.is_file():
            return f"no {backend} engine binary ({exe}): run row build first"
        return None

    def probe(self, it):
        """None when the engine starts on this backend; else the reason it is not available yet."""
        miss = self.need_exe(it.backend)
        if miss:
            return miss
        tiny = self.tiny_dir / "q4tiny-full.gguf"
        if not tiny.is_file():
            return f"no tiny GGUF {tiny}"
        if it.backend == "cpu":
            return None
        try:
            with Engine(self.runner, self.exe(it.backend), tiny, self.engine_args(it.backend), self.log_of(it),
                        env=self.gpu_env(it.backend), ready_s=1200):
                return None
        except EngineError as e:
            text = str(e)
            if NOT_BUILT.search(text):
                return f"the engine has no {it.backend} backend yet ({tail(text, 1)})"
            raise

    def ensure_tiny(self, it):
        if (self.tiny_dir / "q4tiny-full.gguf").is_file():
            return
        cmd = [sys.executable, self.repo / "tools" / "qwen4" / "make_tiny_gguf.py", "--out", self.tiny_dir,
               "--variant", "all", "--check", self.repo / "tests" / "qwen4moe" / "tiny_manifest.json"]
        rc, text = self.runner.run(cmd, self.log_of(it), cwd=self.repo, timeout=self.args.timeout)
        if rc != 0:
            raise EngineError("making the tiny GGUFs failed: " + tail(text))

    def ctest(self, it, regex=None, env=None):
        if not (self.build_dir(it.backend) / "CTestTestfile.cmake").is_file():
            return "not_available", f"no ctest build in {self.build_dir(it.backend)}: run row build first", {}
        rc, text = self.runner.run(self.ctest_cmd(it.backend, regex), self.log_of(it), env=env, cwd=self.repo,
                                   timeout=self.args.timeout)
        failed = re.findall(r"^\s*\d+\s+-\s+(\S+)\s+\(", text.split("The following tests FAILED:")[-1], re.M) \
            if "The following tests FAILED:" in text else []
        m = re.search(r"(\d+)% tests passed, (\d+) tests? failed out of (\d+)", text)
        summary = m.group(0) if m else tail(text, 1)
        det = {"summary": summary, "failed": failed}
        if "No tests were found" in text or (m and m.group(3) == "0") or (not m and rc == 0):
            return "not_available", "no test matches" + (f" {regex}" if regex else ""), det
        if rc == 0:
            return "pass", summary, det
        if failed and all(f in self.args.known_fail for f in failed):
            return "known_fail", f"{summary} (known: {', '.join(failed)})", det
        return "fail", summary + (f"; failed: {', '.join(failed)}" if failed else ""), det

    def greedy(self, it, backend, model, prompts, n, extra=(), env=None, logprobs=2, two_in_session=False, keys=None):
        """Each prompt in a fresh session (plus, when asked, a second request after another prompt in one session)."""
        keys = dict(keys or {})
        out = []
        args = self.engine_args(backend) + list(extra)
        env = self.gpu_env(backend) if env is None else env
        for ids in prompts:
            with Engine(self.runner, self.exe(backend), model, args, self.log_of(it), env=env) as e:
                r = e.gen(ids, n, logprobs=logprobs, **keys)
                r["ready_s"] = e.ready_s
                r["info"] = dict(e.info)
                if two_in_session:
                    other = [x for x in prompts if x is not ids][0]
                    e.gen(other, 4, **keys)
                    r["second"] = e.gen(ids, n, logprobs=logprobs, **keys)
            out.append(r)
        return out

    def real_prompts(self, model):
        sys.path.insert(0, str(self.repo / "serve"))
        try:
            import qwen4_tokenizer
        finally:
            sys.path.pop(0)
        tok = qwen4_tokenizer.Qwen4Tokenizer.from_gguf(str(model))
        prompts = [tok.encode(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
                   for q in REAL_PROMPTS]
        return prompts, tok

    # the rows -------------------------------------------------------------------------------------------------------
    def row_build(self, it, guard):
        b = it.backend
        if b != "cpu" and not self.tc.get(b):
            return "not_available", f"no {b} toolchain found (nvcc / hipcc / icpx on PATH)", {}
        if not shutil.which("cmake"):
            return "not_run", "cmake is not on PATH", {}
        rc, text = self.runner.run(self.configure_cmd(b), self.log_of(it), cwd=self.repo, timeout=self.args.timeout,
                                   watch=guard.check)
        if rc != 0:
            return "fail", "configure failed: " + tail(text), {}
        rc, text = self.runner.run(self.build_cmd(b), self.log_of(it), cwd=self.repo, timeout=self.args.timeout,
                                   watch=guard.check)
        if rc != 0:
            return "fail", "build failed: " + tail(text), {}
        if not (self.build_dir(b) / EXE_NAME).is_file():
            return "fail", f"the build made no {EXE_NAME}", {}
        libs = {"cuda": "q4_gpu", "hip": "q4_gpu", "sycl": "q4_sycl"}
        if b != "cpu":
            made = [p.name for p in self.build_dir(b).rglob("*") if p.name.startswith(("lib" + libs[b], libs[b]))]
            if not made:
                return "not_available", f"built, but the {b} kernels ({libs[b]}) are not part of this build yet", {}
        return "pass", f"{self.build_dir(b) / EXE_NAME}", {"build_dir": str(self.build_dir(b))}

    def row_a(self, it, guard):
        miss = self.need_exe(it.backend)
        if miss:
            return "not_available", miss, {}
        if it.backend == "cpu":
            self.ensure_tiny(it)
            st, why, det = self.ctest(it)
            det["cpu"] = cpu_facts()
            return st, why, det
        rc, text = self.runner.run(["ctest", "--test-dir", self.build_dir(it.backend), "-N"], self.log_of(it),
                                   timeout=120)
        names = re.findall(r"Test\s+#\d+:\s+(\S+)", text)
        gpu_tests = [n for n in names if re.search(self.args.gpu_test_regex, n)]
        if not gpu_tests:
            return "not_available", f"the {it.backend} build has no GPU kernel parity test yet", {"tests": names}
        self.ensure_tiny(it)
        return self.ctest(it, "^(" + "|".join(map(re.escape, gpu_tests)) + ")$", env=self.gpu_env(it.backend))

    def contract(self, it, gguf):
        rc, text = self.runner.run(self.pytest_cmd(), self.log_of(it), env=self.contract_env(it.backend, gguf),
                                   cwd=self.repo, timeout=self.args.timeout)
        m = re.findall(r"^=*\s*(\d+ \w+.*? in [\d.]+s.*?)\s*=*$", text, re.M)
        summary = m[-1] if m else tail(text, 1)
        if rc == 5 or re.fullmatch(r"\d+ skipped.*", summary):
            return "not_run", "every contract test was skipped: " + summary
        return ("pass" if rc == 0 else "fail"), summary

    def row_b(self, it, guard):
        self.ensure_tiny(it)
        why = self.probe(it)
        if why:
            return "not_available", why, {}
        tiny = self.tiny_dir / "q4tiny-full.gguf"
        st, summary = self.contract(it, tiny)
        det = {"tiny": {"status": st, "summary": summary}}
        real = self.real_model()
        if real:
            rst, rsum = self.contract(it, real)
            det["real"] = {"status": rst, "summary": rsum}
            if rst == "fail" or (st == "pass" and rst != "pass"):
                st = rst  # every requested part must pass: a real-model contract not measured is no pass
            summary += f"; real: {rsum}"
        else:
            summary += "; real: not run (no --model)"
        return st, "tiny: " + summary, det

    def row_c(self, it, guard):
        self.ensure_tiny(it)
        why = self.probe(it)
        if why:
            return "not_available", why, {}
        det, problems, notes = {}, [], []
        goldens = None  # (status, summary) of the llama.cpp goldens when they did not simply pass
        if it.backend == "cpu":
            st, summary, cdet = self.ctest(it, r"q4_test_(oracle|ref)$")
            det["goldens"] = cdet
            if st == "fail":
                problems.append("llama.cpp goldens: " + summary)
            elif st != "pass":  # known_fail, or not_available / not_run (a prerequisite, not a measurement)
                goldens = (st, "llama.cpp goldens: " + summary)
        n = self.tokens(False)
        for m in self.tiny_files():
            one = self.greedy(it, it.backend, m, TINY_PROMPTS, n, two_in_session=True)
            chunked = self.greedy(it, it.backend, m, TINY_PROMPTS[1:2], n, extra=["--prefill-chunk", "3"])
            fd = {"tokens": [r["tokens"] for r in one]}
            ok, note = compare_tokens(one[1]["tokens"], chunked[0]["tokens"], one[1]["lps"])
            if not ok:
                problems.append(f"{m.name}: chunked != one-shot: {note}")
            for i, r in enumerate(one):
                ok, note = compare_tokens(r["tokens"], r["second"]["tokens"], r["lps"])
                if not ok:
                    problems.append(f"{m.name} prompt {i}: second request != fresh: {note}")
            if it.backend != "cpu":
                if self.need_exe("cpu"):
                    problems.append("no CPU engine binary to compare with (run build-cpu)")
                    break
                ref = self.greedy(it, "cpu", m, TINY_PROMPTS, n, env={})
                for i, (r, g) in enumerate(zip(ref, one)):
                    ok, note = compare_tokens(r["tokens"], g["tokens"], r["lps"])
                    if not ok:
                        problems.append(f"{m.name} prompt {i}: {it.backend} != cpu: {note}")
                    elif note:
                        notes.append(f"{m.name} prompt {i}: {note}")
            det[m.name] = fd
        if not self.tiny_files():
            return "not_run", f"no tiny GGUFs in {self.tiny_dir}", det
        if problems:
            return "fail", "; ".join(problems[:4]), det
        done = f"{len(self.tiny_files())} tiny GGUFs, {len(TINY_PROMPTS)} prompts, {n} tokens" + \
            (f" ({'; '.join(notes[:3])})" if notes else "")
        if goldens:  # the token checks passed, the goldens did not: the row is what the goldens are
            return goldens[0], f"{goldens[1]}; {done}", det
        return "pass", done, det

    def row_d(self, it, guard):
        real = self.real_model()
        if not real:
            return "not_run", "no --model given (or no .gguf in it)", {}
        if not real.is_file():
            return "not_run", f"{real} is not a file", {}
        miss = self.need_exe(it.backend)
        if miss:
            return "not_available", miss, {}
        if it.backend != "cpu":
            why = self.probe(it)
            if why:
                return "not_available", why, {}
        prompts, tok = self.real_prompts(real)
        n = self.tokens(True)
        got = self.greedy(it, it.backend, real, prompts, n)
        det = {"answers": [tok.decode(r["tokens"]) for r in got], "ready_s": [round(r["ready_s"], 1) for r in got]}
        empty = [i for i, r in enumerate(got) if not r["tokens"]]
        if empty:
            return "fail", f"no answer to prompt(s) {empty}", det
        if it.backend == "cpu":
            return self.real_goldens(it, real, n, len(prompts), det)
        miss = self.need_exe("cpu")
        if miss:
            return "not_run", "the CPU reference is needed: " + miss, det
        ref = self.greedy(it, "cpu", real, prompts, n, env={})
        problems, notes = [], []
        for i, (r, g) in enumerate(zip(ref, got)):
            ok, note = compare_tokens(r["tokens"], g["tokens"], r["lps"])
            if note:
                (notes if ok else problems).append(f"prompt {i}: {note}")
        det["reference"] = [tok.decode(r["tokens"]) for r in ref]
        if problems:
            return "fail", "; ".join(problems), det
        return "pass", f"{len(prompts)} prompts x {n} greedy tokens = the CPU reference's" + \
            (f" ({'; '.join(notes)})" if notes else ""), det

    def real_goldens(self, it, real, n, n_prompts, det):
        """Row d on the CPU: the llama.cpp c1ba741d goldens of the real file (tests/qwen4moe/real_oracle, plan 8.2a,
        teacher-forced logits) when they are of this file; loading and answering alone is never a pass."""
        answered = f"loaded and answered {n_prompts} prompts ({n} tokens greedy)"
        gdir = self.repo / "tests" / "qwen4moe" / "real_oracle"
        try:
            part1 = json.loads((gdir / "manifest.json").read_text(encoding="utf-8"))["model"]["parts"][0]
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            return "not_run", f"{answered}; not compared: no llama.cpp goldens of a real file in {gdir}", det
        name = Path(part1["path"]).name
        if real.name != name or real.stat().st_size != part1.get("size"):
            return "not_run", (f"{answered}; not compared: the llama.cpp goldens ({gdir.name}) are of {name}, "
                               f"{part1.get('size')} bytes, not of {real.name}"), det
        build = self.build_dir("cpu")
        if not any((build / f).is_file() for f in ("libq4_core.a", "q4_core.lib")):
            return "not_run", f"{answered}; not compared: no q4_core library in {build} (run row build)", det
        work = self.outdir / "real-compare"
        cmd = [sys.executable, gdir / "compare.py", "--model", real, "--build", build, "--work", work,
               "--json", self.outdir / "real-compare.json", "--threads", str(max(1, (os.cpu_count() or 2) // 2))]
        rc, text = self.runner.run(cmd, self.log_of(it), cwd=self.repo, timeout=self.args.timeout)
        det["goldens"] = tail(text, 2)
        shutil.rmtree(work, ignore_errors=True)  # about 1 MB a position: scratch only, the JSON keeps the numbers
        if rc != 0:
            return "fail", f"{answered}; against the llama.cpp goldens: " + tail(text, 2), det
        return "pass", f"{answered}; teacher-forced logits = the llama.cpp goldens (compare.py: pass)", det

    def row_f(self, it, guard):
        self.ensure_tiny(it)
        why = self.probe(it)
        if why:
            return "not_available", why, {}
        real = self.real_model()
        model = real if real and real.is_file() else self.tiny_dir / "q4tiny-full.gguf"
        prompts = self.real_prompts(model)[0] if model == real else list(TINY_PROMPTS)
        n = self.tokens(model == real)
        # the tiny models' MTP block is random weights: no draft reaches the default confidence floor (spec_min_p
        # 0.5, PROTOCOL.md 8), so the request asks for drafts whatever their confidence (spec_n_min) - every draft is
        # offered and checked; the real model drafts at the engine's own settings
        keys = {} if model == real else {"spec_n_min": 3}
        on = self.greedy(it, it.backend, model, prompts[:1], n, extra=["--drafting", "mtp"], keys=keys)
        if on[0]["info"].get("mtp") != "1":
            return "not_available", f"the engine drafts nothing on {it.backend} yet (INFO mtp=" \
                                    f"{on[0]['info'].get('mtp', '?')}, spec={on[0]['info'].get('spec', '?')})", {}
        on = on + self.greedy(it, it.backend, model, prompts[1:], n, extra=["--drafting", "mtp"], keys=keys)
        off = self.greedy(it, it.backend, model, prompts, n, extra=["--drafting", "off"])
        problems = []
        for i, (a, b) in enumerate(zip(off, on)):
            if a["tokens"] != b["tokens"]:
                problems.append(f"prompt {i}: {compare_tokens(a['tokens'], b['tokens'])[1]}")
        acc = sum(r["done"].get("drafts_accepted", 0) for r in on)
        offered = sum(r["done"].get("drafts_offered", 0) for r in on)
        det = {"drafts_accepted": acc, "drafts_offered": offered, "model": model.name, "keys": keys}
        if problems:
            return "fail", "MTP on != off: " + "; ".join(problems), det
        if offered == 0:
            return "fail", "MTP said on but offered no draft", det
        why = "; rejection path only (the tiny model's random MTP block keeps no draft; kept drafts: test_draft.cpp)" \
            if acc == 0 and model != real else ""
        return "pass", f"on = off on {len(prompts)} prompts; drafts accepted {acc}/{offered}{why}", det

    def row_j(self, it, guard):
        miss = self.need_exe(it.backend)
        if miss:
            return "not_available", miss, {}
        rc, text = self.runner.run([self.exe(it.backend), "--help"], self.log_of(it), timeout=60)
        if "--mmproj" not in text:
            return "not_available", "the engine takes no --mmproj yet (pictures)", {}
        if not self.args.mmproj:
            return "not_run", "no --mmproj given", {}
        self.ensure_tiny(it)
        why = self.probe(it)
        if why:
            return "not_available", why, {}
        orig = (Path(self.args.picture) if self.args.picture else self.write_picture()).resolve()
        pic = self.spaceless(orig)
        if pic is None:
            return "not_run", ("the picture's path holds a space and no folder without one was found (the GENI line "
                               "cannot carry it, PROTOCOL.md): give --picture or --out without spaces"), {}
        try:
            return self.picture_request(it, pic)
        finally:
            if pic != orig:
                try:
                    pic.unlink()
                except OSError:
                    pass

    def picture_request(self, it, pic):
        model = self.real_model() or self.tiny_dir / "q4tiny-full.gguf"
        with Engine(self.runner, self.exe(it.backend), model,
                    self.engine_args(it.backend) + ["--mmproj", self.args.mmproj], self.log_of(it),
                    env=self.gpu_env(it.backend)) as e:
            if e.info.get("vision") in (None, "none", "off"):
                return "fail", f"--mmproj given but INFO vision={e.info.get('vision')}", {}
            img = int(e.info.get("image_token", "-1"))
            if img < 0:
                return "fail", "no INFO image_token", dict(e.info)
            e.p.stdin.write(f"GENI 8 temperature=0 {pic} 1,2,{img},3\n")
            e.p.stdin.flush()
            toks, err = [], None
            while True:
                ln = e._line(e.line_s)
                if ln is None:
                    raise EngineError("the engine exited during a picture request: " + e.last_err())
                if ln.startswith("T "):
                    toks.append(int(ln.split()[1]))
                elif ln.startswith("ERR"):
                    err = ln
                elif ln.startswith("DONE"):
                    break
        if err:
            return "fail", "picture request refused: " + err, {}
        return ("pass" if toks else "fail"), f"picture answered with {len(toks)} tokens", {"tokens": toks}

    def spaceless(self, pic):
        """The picture at a path without whitespace (a GENI line splits on spaces): itself, or a copy."""
        pic = pic.resolve()
        if not re.search(r"\s", str(pic)):
            return pic
        for d in (Path(tempfile.gettempdir()), Path(pic.anchor or "/") / "tmp"):
            try:
                d = d.resolve()
                if re.search(r"\s", str(d)) or not d.is_dir():
                    continue
                copy = d / f"q4hw-{os.getpid()}{pic.suffix}"
                shutil.copy2(pic, copy)
                return copy
            except OSError:
                continue
        return None

    def write_picture(self):
        """A 24x16 RGB PPM (non-square) the harness writes itself."""
        p = self.outdir / "picture.ppm"
        w, h = 24, 16
        px = bytes(v for y in range(h) for x in range(w) for v in ((x * 10) % 256, (y * 15) % 256, ((x + y) * 7) % 256))
        p.write_bytes(f"P6 {w} {h} 255\n".encode() + px)
        return p

    def row_api(self, it, guard):
        server = self.repo / "serve" / "server.py"
        if not server.is_file() or "qwen4moe" not in server.read_text(encoding="utf-8", errors="replace"):
            return "not_available", "serve/server.py does not wire maya-qwen4moe yet", {}
        miss = self.need_exe(it.backend)
        if miss:
            return "not_available", miss, {}
        self.ensure_tiny(it)
        import socket
        import urllib.request
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        model = self.real_model() or self.tiny_dir / "q4tiny-full.gguf"
        cfg = {"exe": str(self.exe(it.backend)), "args": ["--serve", "--model", str(model)]
               + self.engine_args(it.backend), "cwd": str(self.repo), "model_name": "qwen4moe-hw",
               "tokenizer": str(model), "log": str(self.outdir / "logs" / f"{it.key}-engine.log")}
        cdir = self.outdir / "api"
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        env = dict(self.gpu_env(it.backend), XDG_CONFIG_HOME=str(cdir / "xdg"))
        log = open(self.log_of(it), "ab")
        p = self.runner.popen([sys.executable, server, "--engine", "maya", "--config", cdir / "config.json",
                               "--host", "127.0.0.1", "--port", str(port)], cwd=self.repo, stdout=log,
                              stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=full_env(env))
        base = f"http://127.0.0.1:{port}"
        try:
            t0 = time.monotonic()
            while True:
                guard.check()
                if p.poll() is not None:
                    return "fail", f"the server exited ({p.returncode}) before it answered", {}
                try:
                    with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                if time.monotonic() - t0 > 900:
                    return "fail", "the server did not answer /v1/models in 900 s", {}
                time.sleep(2)
            body = json.dumps({"model": "qwen4moe-hw", "max_tokens": 8, "temperature": 0,
                               "messages": [{"role": "user", "content": "Hello"}]}).encode()
            req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                ans = json.loads(r.read().decode())
            text = ans["choices"][0]["message"].get("content")
            usage = ans.get("usage", {})
            if not usage.get("completion_tokens"):
                return "fail", "the chat answer carried no tokens", {"answer": ans}
            return "pass", f"/v1/chat/completions answered ({usage.get('completion_tokens')} tokens)", \
                {"text": text, "usage": usage}
        finally:
            self.runner.kill(p)
            p.wait()
            self.runner.forget(p)
            log.close()

    def row_speed(self, it, guard):
        self.ensure_tiny(it)
        why = self.probe(it)
        if why:
            return "not_available", why, {}
        lines, det = [], {}
        runs = [("tiny", self.tiny_dir / "q4tiny-full.gguf", [list(TINY_PROMPTS[1]) * 4], 64, 2)]
        real = self.real_model()
        if real and real.is_file():
            runs.append(("real", real, self.real_prompts(real)[0][:1], 256, 3))
        for name, model, prompts, n, reps in runs:
            with Engine(self.runner, self.exe(it.backend), model, self.engine_args(it.backend), self.log_of(it),
                        env=self.gpu_env(it.backend)) as e:
                e.gen(prompts[0], 8)  # warm-up
                pp, tg = [], []
                for k in range(reps):
                    # a different first token each time: the conversation cache cannot reuse the prompt
                    d = e.gen([k + 1] + list(prompts[0][1:]), n)["done"]
                    if d["prompt_ms"] > 0:
                        pp.append(d["prompt_tokens"] / d["prompt_ms"] * 1000)
                    if d["decode_ms"] > 0 and d["generated"] > 1:
                        tg.append((d["generated"] - 1) / d["decode_ms"] * 1000)
            med = lambda xs: sorted(xs)[len(xs) // 2] if xs else 0.0  # noqa: E731
            det[name] = {"prompt_tok_s": round(med(pp), 1), "decode_tok_s": round(med(tg), 1),
                         "prompt_tokens": len(prompts[0]), "ready_s": round(e.ready_s, 1)}
            if not pp or not tg:
                return "fail", (f"{name}: no speed measured (DONE reported prompt_ms, decode_ms or generated of 0 "
                                f"in every run: {len(pp)} prompt and {len(tg)} decode measurements)"), det
            lines.append(f"{name}: prompt {med(pp):.1f} tok/s ({len(prompts[0])} tokens), decode {med(tg):.1f} tok/s")
        if real is None:
            lines.append("real: not run (no --model)")
        return "pass", "; ".join(lines), det

    # the report --------------------------------------------------------------------------------------------------------
    def write_report(self, restored, aborted):
        rep = {"commit": self.commit, "machine": self.machine_record(), "backends": self.backends,
               "rows": self.args.rows, "aborted": aborted, "restored": restored,
               "finished": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "items": [self.results[k] for k in sorted(self.results)]}
        counts = {}
        for r in rep["items"]:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        rep["counts"] = counts
        (self.outdir / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        md = [f"# qwen4moe hardware validation: {self.args.label}", "",
              f"- commit: `{self.commit}`", f"- OS: {rep['machine']['os']}; CPU: {rep['machine']['cpu']}",
              "- GPUs: " + (", ".join(f"{g['vendor']} #{g['index']} {g.get('name', '?')}" for g in
                                      rep["machine"]["gpus"]) or "none"),
              "- toolchains: " + (", ".join(f"{k} {v}" for k, v in self.tc.items() if v) or "none"),
              "- result: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
              + (f"; STOPPED: {aborted}" if aborted else ""), ""]
        bks = [b for b in BACKENDS if b in self.backends]
        md.append("| Row | " + " | ".join(bks) + " |")
        md.append("|---|" + "---|" * len(bks))
        for row in self.args.rows:
            cells = []
            for b in bks:
                r = self.results.get(f"{row}-{b}")
                cells.append(r["status"] if r else "-")
            md.append(f"| {row} | " + " | ".join(cells) + " |")
        md += ["", "## Items", ""]
        for r in rep["items"]:
            md.append(f"- **{r['item']}** {r['status']}: {r['reason']}".rstrip(": "))
        if restored:
            md += ["", "## Restored", ""] + [f"- {x}" for x in restored]
        (self.outdir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        self.say(f"report: {self.outdir / 'report.md'} ({', '.join(f'{k} {v}' for k, v in sorted(counts.items()))})")


def main(argv=None):
    args = parse_args(argv)
    h = Harness(args)
    if args.dry_run:
        return h.dry_run()
    return h.run()


if __name__ == "__main__":
    sys.exit(main())
