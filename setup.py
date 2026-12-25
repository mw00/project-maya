#!/usr/bin/env python3
"""The helpers Project Maya's installer (maya.py) uses, from Strata's setup (MIT): the PC checks (GPUs, CPU,
RAM, the page file), the Python packages, llama.cpp's source at the pinned commit, resumable downloads, the
engine's source hash, the shards check and the console messages.  Importing it runs nothing; ./setup.sh and
START-MAYA.bat start maya.py."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import http.client
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WIN = os.name == "nt"
ARM = platform.machine().lower() in ("aarch64", "arm64")
PPC = platform.machine().lower() in ("ppc64le", "ppc64")   # AC922 POWER9: no AVX, ggml-cpu VSX
# The machine's own architecture, which is not what a process on Windows on ARM is told.  An x64 Python there
# runs under emulation, and platform.machine() answers "ARM64" for it too - while everything pip installs into
# .venv is x64, CMake above all.  An x64 CMake is itself x64, so it reports the CPU as AMD64, ggml picks its
# x86 family and builds AVX-512 and AVX2 kernels for a CPU that has neither, and the compile stops in a
# hundred files with one line:  immintrin.h(14,2): error: "This header is only meant to be used on x86 and x64
# architecture".  Nothing here is wrong with Visual Studio, CUDA or the source: it is one install mistake, and
# it is worth saying so before a download.  maya.py's step 1 asks (x64_on_arm64).
X64_MACHINE, ARM64_MACHINE = 0x8664, 0xAA64      # (a PE file's Machine field: IMAGE_FILE_MACHINE_*)


def pe_machine(path) -> int | None:
    """The Machine field of a PE file's COFF header, where an ARM64 build and an x64 build of the same program
    differ and emulation cannot hide it.  None when the file is not a PE, or cannot be read."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096)
        pe = struct.unpack_from("<I", head, 60)[0]              # (e_lfanew: where the PE header starts)
        return struct.unpack_from("<H", head, pe + 4)[0] if head[pe:pe + 4] == b"PE\0\0" else None
    except (OSError, ValueError, struct.error):
        return None


def arm64_host() -> bool:
    """Whether this is a Windows on ARM PC - also when the question comes from an x64 process running under
    emulation, where kernel32's IsWow64Process2 still names the machine and platform.machine() does not."""
    if not WIN:
        return False
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        fn = k32.IsWow64Process2          # (Windows 10 2004 and newer: it names BOTH the process's machine
        fn.restype = ctypes.c_bool        #  and the host's, which is the one question emulation answers
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16)]
        proc, host = ctypes.c_uint16(), ctypes.c_uint16()      # (a native process is answered 0 there)
        if fn(k32.GetCurrentProcess(), ctypes.byref(proc), ctypes.byref(host)):
            return host.value == ARM64_MACHINE
    except (AttributeError, OSError, ctypes.Error):
        pass                                        # (Windows older than 10 2004 has no IsWow64Process2)
    return ARM                                      # (the best answer left: the one emulation does hide)


def x64_on_arm64() -> str | None:
    """This Python's path when it is an x64 build on a Windows on ARM PC, else None.  Asked after maya.py has
    re-executed into .venv, so what it names is the interpreter that will build here - not whichever one the
    .bat happened to start, which may already have handed the work over."""
    if not (WIN and arm64_host()):
        return None
    return sys.executable if pe_machine(sys.executable) == X64_MACHINE else None


# What step 1 says when that happens (maya.check_pc): the error they will see if they don't, and the fix.
X64_ON_ARM64 = (
    "this Python is an x64 build, running under emulation on this ARM64 PC\n"
    "    {py}\n"
    "    It makes pip install an x64 CMake into .venv, and an x64 CMake tells the build the CPU is x86, so the\n"
    "    compile stops in a hundred files with one error:\n"
    '        immintrin.h(14,2): error: "This header is only meant to be used on x86 and x64 architecture"\n'
    "    Visual Studio, CUDA and the source are fine.  Install the ARM64 build of Python 3.12 or newer\n"
    '    (python.org\'s downloads: "Windows installer (ARM64)"), delete .venv and build, and start the setup\n'
    "    with it - an x64 .venv cannot be repaired in place, it has to be made again:\n"
    "        py -3.14-arm64 -m venv .venv")
LLAMA_CPP_COMMIT = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
LLAMA_CPP_ZIP = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.zip"

PY_PACKAGES = ["numpy", "jinja2", "regex", "pyyaml", "tqdm", "requests", "cmake", "ninja", "pillow", "psutil", "jsonschema>=4.18,<5"]


# ------------------------------------------------------------------------------------------------ output
# A screen of the setup's own while it runs (Project Maya's tools/setup_tui.py): these functions hand it what they
# would print, ask and run.  Each of its methods returns something false when it did not take it (the screen has
# closed): then it is printed as without it.
UI = None


def say(msg=""):
    if UI is not None and UI.say(msg):
        return
    print(msg, flush=True)


def step(n, title):
    if UI is not None and UI.step(n, title):
        return
    say()
    say(f"=== Step {n}: {title} ===")


def model_named(name):
    """The model being set up (or started), once it is known: the setup's screen names it under its logo.  Nothing is
    printed without the screen."""
    if UI is not None and hasattr(UI, "model"):
        UI.model(name)


def ok(msg):
    if UI is not None and UI.ok(msg):
        return
    say(f"  [ok] {msg}")


def warn(msg):
    if UI is not None and UI.warn(msg):
        return
    say(f"  [!]  {msg}")


STOPPED = "Setup stopped. Fix the item above and run it again - everything already done is kept and skipped."


def fail(msg, hint=None, end=STOPPED):
    if UI is not None:
        UI.fail(msg, hint)             # shown until it is read; the setup ends there (the lines below follow it)
    say(f"\n  [X]  {msg}")
    if hint:
        say(f"       {hint}")
    if end:
        say("\n" + end)
    sys.exit(1)


def progress(msg=None, frac=None):
    """A line that rewrites itself (a download's progress; frac: the share done, when known); None ends it."""
    if UI is not None and UI.progress(msg, frac):
        return
    print("\n" if msg is None else f"\r  {msg}   ", end="", flush=True)


def ask(question, choices, default, yes):
    if yes:
        return default
    if UI is not None:
        answer = UI.ask(question, choices, default)
        if answer is not None:
            return answer
    while True:
        try:
            a = input(f"{question} [{default}]: ").strip()
        except EOFError:
            return default
        if not a:
            return default
        if a.lower() in [c.lower() for c in choices]:
            return next(c for c in choices if c.lower() == a.lower())
        say(f"  please answer one of: {', '.join(choices)}")


def run(cmd, cwd=None, env=None, check=True, quiet=False, echo=True):
    if echo:
        say("  > " + " ".join(str(c) for c in cmd))
    # the setup's screen shows the output as it comes (all of it: a quiet command's too) and returns no stdout
    r = UI.run([str(c) for c in cmd], cwd=cwd, env=env) if UI is not None else None
    if r is None:
        r = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env,
                           stdout=subprocess.PIPE if quiet else None, stderr=subprocess.STDOUT if quiet else None,
                           text=True, errors="replace")
    if check and r.returncode != 0:
        if quiet and r.stdout:
            say(r.stdout[-4000:])
        fail(f"command failed (exit {r.returncode}): {Path(str(cmd[0])).name}")
    return r


def full_build_output() -> bool:
    """MAYA_BUILD_OUTPUT=full (or --full-build-output): every line of a compile on the screen, as before v1.1.78."""
    return os.environ.get("MAYA_BUILD_OUTPUT", "").strip().lower() in ("full", "all", "1")


def clock(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d} min" if seconds >= 60 else f"{seconds} s"


class BuildLog:
    """One compile step of the setup (CMake's configure and its build): ONE line that rewrites itself - what is being
    built, files done of all, time so far - while every line the tools print goes to a log file in the install
    folder.  When the step stops, the log's last lines and its path are printed."""
    COUNT = re.compile(r"^\[\s*(\d+)\s*/\s*(\d+)\]")      # ninja's [12/208]
    PERCENT = re.compile(r"^\[\s*(\d+)%\]")                # make's [ 12%]
    TAIL = 30

    def __init__(self, path: Path, what: str):
        from collections import deque
        self.path, self.what = Path(path), what
        self.file = open(self.path, "w", encoding="utf-8", errors="replace", buffering=1)
        self.tail = deque(maxlen=self.TAIL)
        self.t0 = time.time()
        self.done = self.total = 0
        self.frac = None
        self.shown = 0.0
        # a terminal's line rewrites itself each second; a file or a pipe gets a line a minute (and the last one)
        self.live = UI is not None or sys.stdout.isatty()

    def line(self, text: str) -> None:
        self.file.write(text + "\n")
        if text.strip():
            self.tail.append(text)
        m = self.COUNT.match(text)
        if m and int(m.group(2)) > 0:
            self.done, self.total = int(m.group(1)), int(m.group(2))
            self.frac = self.done / self.total
        elif (m := self.PERCENT.match(text)):
            self.frac = int(m.group(1)) / 100
        self.show()

    def text(self) -> str:
        if self.total:
            at = f"{self.done} of {self.total} files ({self.frac:.0%})"
        else:
            at = f"{self.frac:.0%}" if self.frac is not None else "getting ready"
        return f"{self.what}: {at}, {clock(time.time() - self.t0)}"

    def show(self) -> None:
        now = time.time()
        if now - self.shown < (1 if self.live else 60):
            return
        self.shown = now
        if self.live:
            progress(self.text(), self.frac)
        elif now - self.t0 >= 60:
            say("  " + self.text())

    def run(self, cmd, env=None) -> int:
        """`cmd` with its output into the log; its exit code."""
        cmd = [str(c) for c in cmd]
        self.file.write("> " + " ".join(cmd) + "\n")
        r = UI.run(cmd, env=env, sink=self.line) if UI is not None else None
        if r is not None:
            return r.returncode
        import queue
        import threading
        lines: queue.SimpleQueue = queue.SimpleQueue()
        with subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as p:
            def read():
                for raw in p.stdout:
                    lines.put(raw)
                lines.put(None)
            threading.Thread(target=read, daemon=True).start()
            while True:
                try:
                    raw = lines.get(timeout=1)
                except queue.Empty:
                    self.show()                        # (a long file: the time goes on)
                    continue
                if raw is None:
                    break
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:             # (MSVC writes in the console's code page)
                    text = raw.decode("oem" if os.name == "nt" else "latin-1", "replace")
                self.line(text.rstrip("\r\n"))
        return p.returncode

    def close(self, stopped: str | None = None) -> None:
        """The step's last line: what was compiled and where its output is - or, when it `stopped`, the log's last
        lines and its path."""
        self.file.close()
        if self.live:
            progress(None)
        took = clock(time.time() - self.t0)
        if stopped is None:
            ok(f"{self.what}: " + (f"{self.total} files, " if self.total else "") + f"{took} (the compilers' output: "
               f"{self.path})")
            return
        say(f"  {self.what}: stopped while {stopped} after {took} - the last lines of {self.path}:")
        for text in self.tail:
            say("    " + text)
        say(f"  (all of it: {self.path}; MAYA_BUILD_OUTPUT=full shows every line as it comes)")


def _decode_out(raw) -> str:
    if not raw:
        return ""
    if isinstance(raw, str):
        return raw
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:             # (Windows tools may write in the console's code page)
        text = raw.decode("oem" if os.name == "nt" else "latin-1", "replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def out(cmd):
    try:
        return _decode_out(subprocess.run(cmd, capture_output=True, timeout=60).stdout)
    except (OSError, subprocess.TimeoutExpired):
        return ""


_JOBS = []     # (Windows) the job objects of end_with_me: open while this process runs, closed by Windows when it ends


def end_with_me(proc) -> bool:
    """Windows: `proc` - and every process it starts (Maya's server: its engine, its vision encoder) - ends when this
    process ends, however it ends: Task Manager or taskkill /F, the console window closed, a crash.  A job object
    that kills its processes when its last handle - this process's, never closed here - closes.  Elsewhere nothing
    to do (POSIX: the server's --parent-pipe).  False when it could not be set up."""
    if not WIN:
        return False
    from ctypes import wintypes

    class Basic(ctypes.Structure):                          # JOBOBJECT_BASIC_LIMIT_INFORMATION
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):                       # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        job =k32.CreateJobObjectW(None, None)
        if not job:
            return False
        info = Extended()
        info.Basic.LimitFlags = 0x2000                      # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) or \
                not k32.AssignProcessToJobObject(job, int(proc._handle)):   # (9: JobObjectExtendedLimitInformation)
            k32.CloseHandle(job)
            return False
        _JOBS.append(job)
        return True
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def done(path: Path) -> bool:
    """A step's finish mark: <path>.done exists (written only after the step completed)."""
    return path.with_name(path.name + ".done").exists()


def mark(path: Path, text=""):
    path.with_name(path.name + ".done").write_text(text or time.strftime("%Y-%m-%d %H:%M"), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ the PC
def _memory_status():
    """Windows' GlobalMemoryStatusEx: RAM, and the commit limit (ullTotalPageFile = RAM + page file)."""
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m


def ram_gb():
    if WIN:
        return _memory_status().ullTotalPhys / 2**30
    if sys.platform == "darwin":
        return int(out(["sysctl", "-n", "hw.memsize"]).strip() or 0) / 2**30
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal"):
            return int(line.split()[1]) * 1024 / 2**30
    return 0.0


def page_file_gb():
    """The page file's current size (GB) on Windows, None elsewhere.  The graphics card's memory needs room there
    too: under Windows' driver model every allocation on the card is also charged to the commit (RAM + page file),
    so with the page file off or tiny the engine cannot use the free VRAM (issue #60)."""
    if not WIN:
        return None
    m = _memory_status()
    return max(0.0, (m.ullTotalPageFile - m.ullTotalPhys) / 2**30)


def arm_cpu_arch():
    """ggml-cpu's -march value for this ARM CPU (aarch64 Linux), from the kernel's HWCAP feature list: the GB10
    has dotprod, i8mm and bf16, which is armv8.6-a.  Empty when it cannot be read (ggml's own default is used)."""
    if not ARM:
        return ""
    try:
        txt = open("/proc/cpuinfo").read()
        m = re.search(r"^Features\s*:\s*(.*)$", txt, re.M)
        feats = set(m.group(1).split()) if m else set()
        if {"asimddp", "i8mm", "bf16"} <= feats:
            return "armv8.6-a+dotprod+i8mm+fp16"
        if "asimddp" in feats:
            return "armv8.2-a+dotprod+fp16"
    except OSError:
        pass
    return ""


def cuda_integrated_pci():
    """{PCI id (as sysfs names it): True if CUDA calls the device integrated (its memory is the system's)} for the
    NVIDIA GPUs the driver shows (cuDeviceGetAttribute CU_DEVICE_ATTRIBUTE_INTEGRATED, the attribute the engine asks
    too).  Empty when the driver cannot be asked (Windows, no libcuda, a failing init): the caller falls back."""
    res = {}
    if WIN or sys.platform == "darwin":
        return res
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        if cu.cuInit(0) != 0:
            return res
        n = ctypes.c_int(0)
        if cu.cuDeviceGetCount(ctypes.byref(n)) != 0:
            return res
        for i in range(n.value):
            dev, buf, integrated = ctypes.c_int(0), ctypes.create_string_buffer(32), ctypes.c_int(0)
            if cu.cuDeviceGet(ctypes.byref(dev), i) != 0 or cu.cuDeviceGetPCIBusId(buf, 32, dev) != 0:
                continue
            if cu.cuDeviceGetAttribute(ctypes.byref(integrated), 18, dev) != 0:     # 18 = INTEGRATED
                continue
            res[_pci_key(buf.value.decode("ascii", "replace"))] = bool(integrated.value)
    except (OSError, AttributeError, ValueError):
        return {}
    return res


def unified_memory_pci_ids():
    """PCI ids (as sysfs names them) of the GPUs that might have the system's RAM for memory (Grace/GB10, Jetson): the
    device has no memory BAR of its own (only a tiny register window), unlike a discrete card's prefetchable BAR.
    A candidate list only - a discrete card on a PC without Resizable BAR has a 256 MiB BAR1 too (issue #671); gpus()
    decides with what the driver says."""
    ids = set()
    if WIN:
        return ids
    try:
        for d in Path("/sys/bus/pci/devices").iterdir():
            try:
                if not (d / "class").read_text().strip().startswith("0x03"):
                    continue
                if (d / "vendor").read_text().strip() != "0x10de":
                    continue
                sizes = []
                for line in (d / "resource").read_text().splitlines():
                    parts = line.split()
                    if len(parts) >= 2:
                        sizes.append(int(parts[1], 16) - int(parts[0], 16) + 1)
                if not any(x >= 1 << 30 for x in sizes):
                    ids.add(d.name.lower())
            except OSError:
                continue
    except OSError:
        pass
    return ids


def _pci_key(bus_id: str) -> str:
    return bus_id.strip().lower()[-12:]


def cpu_info():
    """(name, avx2, avx512): avx512 means everything Strata's fast AVX-512 kernels use (F, BW, VL, VNNI, VBMI),
    the same test the engine makes (cpu_avx512_ok), not just AVX-512F."""
    name, avx2, avx512 = platform.processor() or "unknown CPU", False, False
    if PPC and not WIN:
        # POWER (ppc64le): /proc/cpuinfo has "cpu" / "facilities" and no "flags" line, so the x86 probe below
        # would raise AttributeError; the expert lane falls back to ggml-cpu's VSX/portable kernels
        try:
            txt = open("/proc/cpuinfo").read()
            m = re.search(r"^(?:cpu|model name|Processor|machine)\s*:\s*(.*)$", txt, re.M)
            name = (m.group(1).strip() if m else (platform.machine() or name))
        except OSError:
            name = platform.machine() or name
        return name, False, False
    if ARM and not WIN:
        try:
            txt = open("/proc/cpuinfo").read()
            m = re.search(r"^(?:model name|Hardware|Processor)\s*:\s*(.*)$", txt, re.M)
            if m:
                name = m.group(1).strip()
            else:
                part = re.search(r"^CPU part\s*:\s*(.*)$", txt, re.M)
                name = (f"ARM (CPU part {part.group(1).strip()})" if part else (platform.machine() or name))
        except OSError:
            name = platform.machine() or name
        return name, False, False
    if WIN:
        pf = ctypes.windll.kernel32.IsProcessorFeaturePresent
        avx2 = bool(pf(40)) or _cpuid_avx2()      # PF_AVX2_INSTRUCTIONS_AVAILABLE, else the CPU itself (#159)
        n = out(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]).strip()
        name = n or name
        avx512 = bool(pf(41)) and _cpuid_avx512_full()
    elif sys.platform == "darwin":
        name = out(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or name
    else:
        try:
            txt = open("/proc/cpuinfo").read()
            flags = set(re.search(r"^flags\s*:\s*(.*)$", txt, re.M).group(1).split())
            avx2 = "avx2" in flags
            avx512 = {"avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512vbmi"} <= flags
            m = re.search(r"^model name\s*:\s*(.*)$", txt, re.M)
            name = m.group(1) if m else name
        except OSError:
            pass
    return name, avx2, avx512


def _cpuid_avx512_full() -> bool:
    """Windows has no feature bit for VNNI / VBMI: ask the CPU (CPUID leaf 7) through a tiny machine-code stub."""
    try:
        code = bytes([0x53, 0x49, 0x89, 0xC8, 0xB8, 0x07, 0x00, 0x00, 0x00, 0x31, 0xC9, 0x0F, 0xA2,   # push rbx; r8=rcx; cpuid(7,0)
                      0x41, 0x89, 0x18, 0x41, 0x89, 0x48, 0x04, 0x5B, 0xC3])                   # [r8]=ebx,[r8+4]=ecx; pop rbx
        k32 = ctypes.windll.kernel32
        k32.VirtualAlloc.restype = ctypes.c_void_p
        buf = k32.VirtualAlloc(None, len(code), 0x3000, 0x40)
        if not buf:
            return False
        ctypes.memmove(buf, code, len(code))
        regs = (ctypes.c_uint32 * 2)()
        ctypes.CFUNCTYPE(None, ctypes.c_void_p)(buf)(ctypes.addressof(regs))
        ebx, ecx = regs[0], regs[1]
        need_ebx = (1 << 16) | (1 << 30) | (1 << 31)                   # F, BW, VL
        need_ecx = (1 << 1) | (1 << 11)                                # VBMI, VNNI
        return (ebx & need_ebx) == need_ebx and (ecx & need_ecx) == need_ecx
    except Exception:
        return False


def _run_stub(code: bytes, *args) -> None:
    """Runs a few bytes of x64 machine code (Windows calling convention: the arguments in rcx, rdx)."""
    k32 = ctypes.windll.kernel32
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualFree.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32)
    buf = k32.VirtualAlloc(None, len(code), 0x3000, 0x40)
    if not buf:
        raise OSError("VirtualAlloc failed")
    try:
        ctypes.memmove(buf, code, len(code))
        ctypes.CFUNCTYPE(None, *[ctypes.c_void_p] * len(args))(buf)(*args)
    finally:
        k32.VirtualFree(buf, 0, 0x8000)


def _cpuid_avx2() -> bool:
    """AVX2 asked from the CPU (CPUID leaf 7 EBX bit 5), with the OS saving the YMM registers (OSXSAVE + XCR0):
    Windows' IsProcessorFeaturePresent(PF_AVX2) says no on some PCs whose CPU has it (a Ryzen 9 3950X, #159)."""
    try:
        def cpuid(leaf):
            regs = (ctypes.c_uint32 * 4)()
            _run_stub(bytes([0x53, 0x49, 0x89, 0xC8, 0x89, 0xD0, 0x31, 0xC9, 0x0F, 0xA2,      # push rbx; r8=rcx; eax=edx; ecx=0; cpuid
                             0x41, 0x89, 0x00, 0x41, 0x89, 0x58, 0x04, 0x41, 0x89, 0x48, 0x08,  # [r8]=eax, [r8+4]=ebx, [r8+8]=ecx
                             0x41, 0x89, 0x50, 0x0C, 0x5B, 0xC3]),                             # [r8+12]=edx; pop rbx
                      ctypes.addressof(regs), leaf)
            return list(regs)
        if cpuid(0)[0] < 7:
            return False
        ecx1 = cpuid(1)[2]
        if not (ecx1 >> 27) & 1 or not (ecx1 >> 28) & 1:             # OSXSAVE, AVX
            return False
        xcr0 = (ctypes.c_uint32 * 2)()
        _run_stub(bytes([0x49, 0x89, 0xC8, 0x31, 0xC9, 0x0F, 0x01, 0xD0,                        # r8=rcx; ecx=0; xgetbv
                         0x41, 0x89, 0x00, 0x41, 0x89, 0x50, 0x04, 0xC3]), ctypes.addressof(xcr0))
        if xcr0[0] & 6 != 6:                                           # the OS saves XMM and YMM
            return False
        return bool((cpuid(7)[1] >> 5) & 1)
    except Exception:
        return False


def win_simd_features() -> list:
    """What ggml-cpu's Windows build checks (FindSIMD.cmake: AVX, AVX2 + FMA, AVX-512 F/CD/BW/DQ/VL), asked from the
    CPU itself (CPUID + XGETBV through the stubs above) instead of by running freshly built test programs, which
    Windows Smart App Control can block - a blocked check reads as "the CPU lacks it" and ggml-cpu is silently built
    for AVX only.  ['avx', 'avx2', 'fma', 'f16c', 'avx512'] or a part of it; [] when the CPU cannot be asked."""
    try:
        def cpuid(leaf):
            regs = (ctypes.c_uint32 * 4)()
            _run_stub(bytes([0x53, 0x49, 0x89, 0xC8, 0x89, 0xD0, 0x31, 0xC9, 0x0F, 0xA2,
                             0x41, 0x89, 0x00, 0x41, 0x89, 0x58, 0x04, 0x41, 0x89, 0x48, 0x08,
                             0x41, 0x89, 0x50, 0x0C, 0x5B, 0xC3]), ctypes.addressof(regs), leaf)
            return list(regs)
        top = cpuid(0)[0]
        ecx1 = cpuid(1)[2]
        if not (ecx1 >> 27) & 1 or not (ecx1 >> 28) & 1:             # OSXSAVE, AVX
            return []
        xcr0 = (ctypes.c_uint32 * 2)()
        _run_stub(bytes([0x49, 0x89, 0xC8, 0x31, 0xC9, 0x0F, 0x01, 0xD0,
                         0x41, 0x89, 0x00, 0x41, 0x89, 0x50, 0x04, 0xC3]), ctypes.addressof(xcr0))
        if xcr0[0] & 6 != 6:                                           # the OS saves XMM and YMM
            return []
        found = ["avx"]
        ebx7 = cpuid(7)[1] if top >= 7 else 0
        if (ebx7 >> 5) & 1:
            found.append("avx2")
        if (ecx1 >> 12) & 1:
            found.append("fma")
        if (ecx1 >> 29) & 1:
            found.append("f16c")
        need = (1 << 16) | (1 << 17) | (1 << 28) | (1 << 30) | (1 << 31)  # AVX-512 F, DQ, CD, BW, VL (/arch:AVX512)
        if ebx7 & need == need and xcr0[0] & 0xE0 == 0xE0:             # and the OS saves the ZMM / mask state
            found.append("avx512")
        return found
    except Exception:
        return []


def gpus():
    """Every NVIDIA GPU, numbered as nvidia-smi numbers them (by PCI bus, the order the engine is told to use)."""
    s = out(["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap,driver_version,pci.bus_id",
             "--format=csv,noheader,nounits"])
    umem = unified_memory_pci_ids()
    integrated = cuda_integrated_pci() if umem else {}     # (only a card that might be unified needs the question)
    found = []
    for line in s.strip().splitlines():
        try:
            idx, name, mem, cc, drv, bus = [x.strip() for x in line.split(",")]
            key = _pci_key(bus)
            try:
                vram, reported = float(mem) / 1024.0, True
            except ValueError:
                vram, reported = 0.0, False                # (a unified device: nvidia-smi says "[N/A]" or "Not Supported")
            # Unified memory: what CUDA says (integrated) when it can be asked, else a card with no big memory BAR
            # whose memory nvidia-smi cannot report.  A discrete card reports its VRAM - however small its BAR1 is
            # without Resizable BAR (an RTX A4000 with 256 MiB, issue #671).
            unified = integrated[key] if key in integrated else (key in umem and not reported)
            if not reported:
                vram = ram_gb() if unified else 0.0
            if not cc.replace(".", "").isdigit():
                # (not a CUDA device: on a Windows-on-ARM PC with an NVIDIA Spark, nvidia-smi also lists the "NVIDIA
                # NPU" beside the GPU, with compute_cap "[N/A]".  Everything downstream reads arch as a number
                # (int(g["arch"]) >= 70 and friends), so a device without one is left out here - as the AMD list is
                # (amd_gpus: `found if g["arch"]`); a card whose driver names no compute capability cannot run CUDA.)
                continue
            found.append({"index": int(idx), "name": name, "vram_gb": vram, "arch": cc.replace(".", ""),
                          "driver": drv, "pci": bus, "unified_memory": unified})
        except ValueError:
            continue
    return found


GPU_PICK = None                                         # --gpu N (issue #51); None: the card with the most VRAM
                                                        # prompt buffers too


def gpu_info(pick=None):
    """The GPU Strata runs on: `pick` (nvidia-smi's number) if given, else the one with the most VRAM (ties: the
    lower number).  None when there is no NVIDIA GPU.  The dict also says how many there are ("count")."""
    found = gpus()
    if not found:
        return None
    pick = GPU_PICK if pick is None else pick
    if pick is not None:
        g = next((x for x in found if x["index"] == pick), None)
        if g is None:
            fail(f"there is no GPU {pick}: " + ", ".join(f"{x['index']} = {x['name']}" for x in found))
    else:
        g = max(found, key=lambda x: (round(x["vram_gb"]), -x["index"]))
    return {**g, "count": len(found)}


VS2026_MIN_CUDA = (13, 2)       # NVIDIA's Windows install guide first lists VS 2026's toolset (MSVC 195x) in CUDA 13.2


def nvcc_version(nvcc):
    """(major, minor) from `nvcc --version` ('... release 13.2, V13.2.51'), or None when it cannot be run or read."""
    if not nvcc:
        return None
    m = re.search(r"release (\d+)\.(\d+)", out([str(nvcc), "--version"]))
    return (int(m.group(1)), int(m.group(2))) if m else None


def nvcc_takes_vs2026(nvcc):
    """True when that toolkit takes VS 2026's C++ toolset, so a 2026-only PC is usable with it.  NVIDIA's Windows
    install guide names the supported MSVC per release: MSVC 195x / Visual Studio 2026 appears from CUDA 13.2 on,
    while 13.1, 13.0 and every 12.x stop at 193x / VS 2022 - so the toolkit's own release says it."""
    v = nvcc_version(nvcc)
    return v is not None and v >= VS2026_MIN_CUDA    # unknown toolkit: False, the same requirement as CUDA 12.x


def _vs_version(s) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", str(s or ""))]
    return tuple(nums) if nums else (0,)


# Visual Studio's C++ tools component and environment script per architecture.  A Windows-on-ARM PC (a Snapdragon X
# or NVIDIA Spark laptop) is built ARM64 there: CUDA's nvcc is an ARM64 program, the engine links ARM64 objects and
# ggml-cpu takes its NEON paths, while vcvars64.bat puts the x64 compiler and the x64 clang-cl on PATH.  CMake then
# compiles its C check for x64 and the ARM64 linker refuses it - "lld-link: error: ... machine type x64 conflicts
# with arm64" - which shows up as the compiler test program not building at enable_language(C).
VC_TOOLS = {"x64": ("Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "vcvars64.bat"),
            "arm64": ("Microsoft.VisualStudio.Component.VC.Tools.ARM64", "vcvarsarm64.bat")}


def vcvars_arch() -> str:
    """The architecture to build for here: arm64 on Windows on ARM, x64 everywhere else."""
    return "arm64" if ARM else "x64"


def find_vcvars(cuda=True, nvcc=None):
    """Visual Studio's vcvars script for a build (vcvars64.bat on an x64 PC, vcvarsarm64.bat on Windows on ARM:
    VC_TOOLS/vcvars_arch), highest compatible version first (VS 2022 before VS 2026 when allowed, and VS 2019 last).
    vswhere -latest sorts by install/update timestamp rather than version, which picks VS 2019 over VS 2022 when 2019
    was touched more recently (#1678).  We query -all -format json and sort by installationVersion, falling back to
    per-range -latest queries if JSON output is unavailable.
    CUDA (the default) takes VS 2022 (17.x) and VS 2019 (16.x), excluding VS 2026 (18.x) unless `nvcc` is CUDA 13.2
    or newer; even then VS 2022 stays preferred over VS 2026 because a PC often has a CUDA 12.x toolkit beside 13.2+.
    ROCm's clang (the HIP build: cuda=False) takes VS 2026 too, after VS 2022.  On ARM the PC's own architecture comes
    first and the x64 tools are the fallback - a Build Tools install without the ARM64 component still builds there,
    under Windows' x64 emulation.  A standalone vswhere on PATH is used when the Visual Studio Installer's copy is
    missing; both use the same component and version filters."""
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not vswhere.is_file():
        located = shutil.which("vswhere.exe")
        if not located:
            return None
        vswhere = Path(located)
    component, script = VC_TOOLS[vcvars_arch()]   # the JSON pass only sees installs carrying this
    req = ["-prerelease", "-products", "*", "-requires", component]   #  component, so on Windows on ARM an
                                                     #  x64-only install is found by the per-range fallback

    def pick_from(entries):
        by_bucket = {17: [], 18: [], 16: []}
        for e in entries:
            if not isinstance(e, dict):
                continue
            p = str(e.get("installationPath") or "").strip()
            if not p:
                continue
            v = Path(p) / "VC/Auxiliary/Build" / script
            if not v.exists():
                continue
            ver = _vs_version(e.get("installationVersion"))
            major = ver[0]
            if major == 17:
                by_bucket[17].append((ver, v))
            elif major >= 18:
                by_bucket[18].append((ver, v))
            elif major == 16:
                by_bucket[16].append((ver, v))
        if by_bucket[17]:
            by_bucket[17].sort(key=lambda x: x[0], reverse=True)
            return by_bucket[17][0][1]
        if by_bucket[18] and (not cuda or nvcc_takes_vs2026(nvcc)):
            by_bucket[18].sort(key=lambda x: x[0], reverse=True)
            return by_bucket[18][0][1]
        if by_bucket[16]:
            by_bucket[16].sort(key=lambda x: x[0], reverse=True)
            return by_bucket[16][0][1]
        return None

    raw = out([str(vswhere), "-all", *req, "-utf8", "-format", "json"]).strip()
    if raw:
        try:
            entries = json.loads(raw)
        except ValueError:
            entries = None
        if isinstance(entries, list):
            found = pick_from(entries)
            if found or entries:
                return found                        # a non-empty JSON list is the answer, as upstream intends. An EMPTY
                                                    #  one means no install carries the component the query asked
                                                    #  for - on Windows on ARM the ARM64 tools - and that is not a
                                                    #  reason to give up: fall through to the per-range queries,
                                                    #  which ask for x64 as well

    ranges = [["-version", "[17.0,18.0)"]]
    if not cuda or nvcc_takes_vs2026(nvcc):
        ranges.append(["-version", "[18.0,)"])
    ranges.append(["-version", "[16.0,17.0)"])
    archs = ["arm64", "x64"] if vcvars_arch() == "arm64" else ["x64"]
    for versions in ranges:
        for arch in archs:                       # (a VS instance is asked per component: the same version can have one and not the other)
            component, script = VC_TOOLS[arch]
            p = out([str(vswhere), "-latest", "-prerelease", "-products", "*", *versions, "-requires",
                     component, "-property", "installationPath"]).strip()
            v = Path(p) / "VC/Auxiliary/Build" / script if p else None
            if v and v.exists():
                return v
    return None


BAD_MSVC_CUDA = ((14, 52), (13, 3))     # MSVC toolset 14.52 or newer with CUDA 13.3 or newer: nvcc's cudafe++ dies with
                                        # 0xC0000005 (issue #992; Build Tools 18.12.0).  14.50 and 14.44 build fine.


def msvc_toolsets(vcvars) -> list[tuple[int, int]]:
    """The (major, minor) of each MSVC toolset installed beside that vcvars64.bat (VC/Tools/MSVC/14.44.35207 ->
    (14, 44)), oldest first."""
    try:
        root = Path(vcvars).parents[2] / "Tools" / "MSVC"
        names = [d.name for d in root.iterdir() if d.is_dir()]
    except (OSError, IndexError):
        return []
    found = set()
    for n in names:
        m = re.match(r"(\d+)\.(\d+)\.", n)
        if m:
            found.add((int(m.group(1)), int(m.group(2))))
    return sorted(found)


def vcvars_args(vcvars, nvcc) -> tuple[str, str | None]:
    """(what to put after the vcvars64.bat call, one line for the screen or None): vcvars64.bat takes the newest
    MSVC toolset, and CUDA 13.3 with 14.52 or newer crashes in cudafe++ (BAD_MSVC_CUDA).  Where that pair would be
    built, the newest toolset that is not part of it is asked for (` -vcvars_ver=14.50`); where there is none, the
    default stays and the line names the fix.  Anything else (no nvcc, an older CUDA, an older toolset): "", None."""
    v = nvcc_version(nvcc)
    if v is None or v < BAD_MSVC_CUDA[1]:
        return "", None
    sets = msvc_toolsets(vcvars)
    if not sets or sets[-1] < BAD_MSVC_CUDA[0]:
        return "", None
    good = [t for t in sets if t < BAD_MSVC_CUDA[0]]
    bad = f"{sets[-1][0]}.{sets[-1][1]}"
    if good:
        t = f"{good[-1][0]}.{good[-1][1]}"
        return f" -vcvars_ver={t}", f"MSVC {bad} crashes CUDA {v[0]}.{v[1]}'s compiler: building with the MSVC {t} toolset"
    return "", (f"MSVC {bad} crashes CUDA {v[0]}.{v[1]}'s compiler (cudafe++ 0xC0000005) and no older toolset is "
                "installed: in the Visual Studio Installer add the 'MSVC v143 - VS 2022 C++ x64/x86 build tools' "
                "component (toolset 14.44), then run this again")

# The arm64 build's C and C++ compiler: ggml's arm64 CPU backend refuses MSVC ("MSVC is not supported for ARM, use
# clang", ggml-cpu/CMakeLists.txt), while CMake's own search inside Visual Studio's environment finds its cl.exe -
# so on Windows on ARM the build names Visual Studio's own clang-cl: the LLVM of the "C++ Clang Compiler for
# Windows" component, in the build's architecture (VC/Tools/Llvm/ARM64/bin there).
CLANG_COMPONENT = "Microsoft.VisualStudio.Component.VC.Llvm.Clang"


def find_clang_cl():
    """Visual Studio's clang-cl for the build's architecture (VC_TOOLS/vcvars_arch), or None when no Visual Studio
    with that C++ toolset has the clang component.  Only the arm64 build asks for it: an x64 Windows build takes
    cl.exe, which every source here is written to compile with."""
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not vswhere.exists():
        return None
    arch = vcvars_arch()
    p = out([str(vswhere), "-latest", "-prerelease", "-products", "*", "-requires", VC_TOOLS[arch][0],
             "-requires", CLANG_COMPONENT, "-property", "installationPath"]).strip()
    c = Path(p) / "VC/Tools/Llvm" / ("ARM64" if arch == "arm64" else "x64") / "bin/clang-cl.exe" if p else None
    return c if c and c.exists() else None


# ------------------------------------------------------------------------------------------------ downloads
def download(url, dst: Path, what=None, headers=None):
    """Resumable HTTP(S) download with a progress line; `file://` and plain paths are copied (tests, mirrors).
    A finished file gets a <name>.done mark, so a later run skips it without asking the server.  headers: sent to
    url's host only (a gated repo's token: not to the host it redirects to)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and done(dst):
        ok(f"{what or dst.name} already downloaded")
        return
    if not url.startswith(("http://", "https://")):
        src = Path(url[7:] if url.startswith("file://") else url)
        if not src.exists():
            fail(f"not found: {src}")
        shutil.copyfile(src, dst)
        mark(dst)
        ok(f"{what or dst.name} copied")
        return
    part = dst.with_name(dst.name + ".part")
    total = 0
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "maya-setup"})
            for k, v in (headers or {}).items():
                req.add_unredirected_header(k, v)
            total = int(urllib.request.urlopen(req, timeout=60).headers.get("Content-Length", 0))
            break
        except OSError as e:
            if attempt == 4:
                fail(f"cannot reach {url.split('/')[2]} ({e})", "check your internet connection and run it again")
            time.sleep(5)
    if dst.exists() and total and dst.stat().st_size == total:    # finished by an older setup (no mark yet)
        mark(dst)
        ok(f"{what or dst.name} already downloaded")
        return
    have = part.stat().st_size if part.exists() else 0
    for attempt in range(30):
        if total and have >= total:                    # killed between the last byte and the rename: no 416 loop
            break
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "maya-setup", "Range": f"bytes={have}-"})
            for k, v in (headers or {}).items():
                req.add_unredirected_header(k, v)
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:                     # the server ignored the range: start over
                    f.seek(0)
                    f.truncate()
                    have = 0
                last = 0.0
                while True:
                    b = r.read(8 << 20)
                    if not b:
                        break
                    f.write(b)
                    have += len(b)
                    if time.time() - last > 2:
                        last = time.time()
                        size = f"{have / 1e9:6.2f} / {total / 1e9:.2f} GB ({100 * have / total:.0f}%)" if total \
                            else f"{have / 1e6:7.1f} MB"
                        progress(f"{what or dst.name}: {size}", have / total if total else None)
            progress()
            if not total or have >= total:
                break
        except (OSError, http.client.HTTPException) as e:     # IncompleteRead: the connection cut mid-body
            progress()
            warn(f"download interrupted ({e}); retrying in 10 s ...")
            time.sleep(10)
    if total and part.stat().st_size != total:
        fail(f"could not finish downloading {dst.name}: {part.stat().st_size:,} bytes on disk, the server says {total:,}",
             "check your internet connection and run it again (the download resumes where it stopped)")
    part.replace(dst)
    mark(dst)
    ok(f"{what or dst.name} downloaded")


def check_shards(shards):
    """Every shard present and whole, or setup stops naming the file and the numbers.  Whole means as long as
    its own tensor directory says (the header is read, the data is not): a truncated copy (--gguf-dir, a .part
    renamed by hand, a download finished by an older setup) otherwise passes as a model file and the engine
    fails much later, at the first tensor that runs past the end."""
    sys.path.insert(0, str(ROOT / "tools"))
    from gguf_reader import GGUFFile
    for s in shards:
        if not s.exists():
            fail(f"missing {s}")
        try:
            g = GGUFFile(s)
        except (ValueError, struct.error) as e:
            fail(f"{s.name} is not a whole GGUF shard ({e})", "delete it and run setup again")
        need = g.data_start + max((t.offset + (t.expected_bytes() or 0) for t in g.tensors), default=0)
        have = s.stat().st_size
        if have < need:
            fail(f"{s.name} is short: {have:,} of {need:,} bytes ({need - have:,} missing)",
                 "delete it and run setup again (or copy the whole file into --gguf-dir)")


def long_path(p: Path) -> Path:
    """p in Windows' extended form (two backslashes, a question mark, a backslash, then the drive), which a path longer
    than 260 characters needs; p itself on other systems."""
    if os.name != "nt":
        return p
    s = os.path.abspath(str(p))
    ext = "\\\\?\\"
    if s.startswith(ext):
        return Path(s)
    return Path(ext + "UNC" + s[1:] if s.startswith("\\\\") else ext + s)


def get_llama_cpp():
    """llama.cpp at the pinned commit (ggml for the build, gguf-py for the tools, mtmd for images), as a zip: no git."""
    llama = ROOT / "third_party" / "llama.cpp"
    if (llama / "ggml" / "CMakeLists.txt").exists() and (llama / "gguf-py").is_dir():
        return llama
    if (llama / ".git").exists():                       # someone's own checkout: never deleted
        fail(f"{llama} is a git checkout without ggml/CMakeLists.txt or gguf-py",
             f"check out llama.cpp {LLAMA_CPP_COMMIT[:7]} there, or move the folder away")
    z = ROOT / "third_party" / f"llama.cpp-{LLAMA_CPP_COMMIT[:7]}.zip"
    download(LLAMA_CPP_ZIP, z, "llama.cpp source")
    # Windows: llama.cpp's longest file name is 161 characters, and under third_party/_unpack/llama.cpp-<40 hex>/ the
    # whole path passes Windows' 260 from a folder as short as a 6-letter user's project-maya (FileNotFoundError in the
    # middle of the unpack).  The unpack, its move and its clean-up use Windows' extended form, which has no such limit.
    tmp = long_path(ROOT / "third_party" / "_unpack")
    llama_to = long_path(llama)
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        with zipfile.ZipFile(z) as f:
            f.extractall(tmp)
    except zipfile.BadZipFile:                          # cut short with no Content-Length: never mark it done
        z.unlink(missing_ok=True)
        z.with_name(z.name + ".done").unlink(missing_ok=True)
        fail(f"{z.name} is damaged (the download was cut short)", "run the setup again: it downloads it anew")
    top = next(tmp.iterdir())
    shutil.rmtree(llama_to, ignore_errors=True)
    # PR #63: on Windows a rename can fail with PermissionError while an antivirus scanner still holds a file of the
    # fresh unpack; shutil.move falls back to copy-and-delete, and a few retries let the scanner finish.  The target
    # is `llama` itself - moving into its parent would keep the zip's `llama.cpp-<sha>` folder name.
    for attempt in range(5):
        try:
            shutil.move(str(top), str(llama_to))
            break
        except PermissionError:
            if attempt == 4:
                raise
            shutil.rmtree(llama_to, ignore_errors=True)   # a partial copy from the failed attempt
            time.sleep(2)
    shutil.rmtree(tmp, ignore_errors=True)
    z.unlink(missing_ok=True)
    z.with_name(z.name + ".done").unlink(missing_ok=True)
    return llama


def pip_command(need, machine=None, system=None, which=None) -> list:
    """The install command for `need`: pip, as always - and uv in its place on Linux ppc64le (IBM POWER9, the AC922)
    only, when uv is on PATH: pip resolves and builds the packages there sdist by sdist, uv does the same work much
    faster.  Any other OS or CPU installs with pip even when uv is on PATH."""
    machine = (platform.machine() if machine is None else machine).lower()
    system = sys.platform if system is None else system
    uv = (which or shutil.which)("uv") if machine == "ppc64le" and system.startswith("linux") else None
    if uv:
        return [uv, "pip", "install", "--python", sys.executable, "--quiet", *need]
    return [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *need]


def pip_install(packages, what):
    """pip (uv on Linux ppc64le, pip_command) into .venv, skipped when the same list was installed before."""
    stamp = Path(sys.prefix) / ".strata-pip.json"
    try:
        have = json.loads(stamp.read_text()) if stamp.exists() else []
    except ValueError:                                  # half written (power loss): install again
        have = []
    need = [p for p in packages if p not in have]
    if not need:
        ok(f"{what} already installed")
        return
    say(f"  Installing {what} ...")
    run(pip_command(need))
    stamp.write_text(json.dumps(sorted(set(have) | set(need)), indent=0))
    ok(f"{what} installed")


AMD_NAMES = {"gfx1100": "AMD Radeon RX 7900 series (gfx1100)",
             "gfx1200": "AMD Radeon RX 9060 XT (gfx1200)",
             "gfx1201": "AMD Radeon RX 9070 / AI PRO R9700 (gfx1201)",
             "gfx1030": "AMD Radeon RX 6800 / 6900 / PRO V620 / W6800 (gfx1030)",
             "gfx1031": "AMD Radeon RX 6700 XT (gfx1031)"}   # when sysfs has no product name
# Windows without ROCm's hipInfo yet: the architecture from the adapter's PCI device ID (Navi 31, Navi 44, Navi 48,
# the Strix Halo / Gorgon Halo APU, Navi 21, Navi 22), else from its name ("AMD Radeon(TM) 8060S Graphics", ...)
AMD_DEVICE_ARCHS = {"744c": "gfx1100", "7550": "gfx1201", "7551": "gfx1201", "7590": "gfx1200", "1586": "gfx1151",
                    "73a1": "gfx1030", "73a3": "gfx1030", "73a5": "gfx1030", "73af": "gfx1030", "73bf": "gfx1030",
                    "73da": "gfx1031", "73db": "gfx1031", "73dc": "gfx1031", "73dd": "gfx1031", "73de": "gfx1031",
                    "73df": "gfx1031"}
AMD_NAME_ARCHS = ((r"Radeon(?:\s*\(TM\))?\s+80[4-6]\dS", "gfx1151"), (r"RX\s*7900|PRO\s*W7[89]00", "gfx1100"),
                  (r"RX\s*9070|R9700", "gfx1201"),
                  (r"RX\s*9060", "gfx1200"),
                  (r"RX\s*6[89][05]0(?:\s*XT)?\b|PRO\s*V620|PRO\s*W6800", "gfx1030"),   # (not the 6800M / 6800S: Navi 22 / 23)
                  (r"RX\s*67[05]0(?:\s*XT)?\b", "gfx1031"))


def parse_hipinfo(text: str) -> list:
    """ROCm's hipInfo output as amd_gpus() lists GPUs, in HIP's order (its "device#" lines)."""
    found = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("device#"):
            num = re.search(r"\d+", s)
            found.append({"index": int(num.group()) if num else len(found), "name": "", "vram_gb": 0.0, "arch": "",
                          "driver": "windows", "vendor": "amd"})
            continue
        key, _, val = s.partition(":")
        key, val = key.strip(), val.strip()
        if not found or not val:
            continue
        g = found[-1]
        if key == "Name":
            g["name"] = val
        elif key == "gcnArchName":
            g["arch"] = val.split(":")[0]               # gfx1151, or gfx90a:sramecc+:xnack- -> gfx90a
        elif key == "totalGlobalMem":
            m = re.match(r"([\d.]+)\s*([KMGT]?B)?", val, re.I)
            if m:
                scale = {"KB": 2**-20, "MB": 2**-10, "GB": 1, "TB": 2**10}.get((m.group(2) or "").upper(), 2**-30)
                g["vram_gb"] = float(m.group(1)) * scale
        elif key in ("isIntegrated", "integrated"):
            g["integrated"] = val not in ("0", "false", "False")
    for g in found:
        g["name"] = g["name"] or f"AMD Radeon ({g['arch'] or 'unknown'})"
    return [g for g in found if g["arch"]]


def parse_display_adapters(text: str) -> list:
    """Windows' AMD display adapters (the registry's display class as JSON, from windows_amd_adapters), numbered in
    its order - HIP's own with one AMD GPU."""
    try:
        rows = json.loads(text) if text.strip() else []
    except ValueError:
        return []
    found = []
    for r in rows if isinstance(rows, list) else [rows]:
        if not isinstance(r, dict):
            continue
        name = str(r.get("DriverDesc") or "AMD Radeon")
        dev = re.search(r"dev_([0-9a-f]{4})", str(r.get("MatchingDeviceId") or ""), re.I)
        arch = AMD_DEVICE_ARCHS.get(dev.group(1).lower(), "") if dev else ""
        arch = arch or next((a for pat, a in AMD_NAME_ARCHS if re.search(pat, name, re.I)), "unknown")
        try:
            vram = int(r.get("HardwareInformation.qwMemorySize") or 0) / 2**30
        except (TypeError, ValueError):
            vram = 0.0
        found.append({"index": len(found), "name": name, "vram_gb": vram, "arch": arch,
                      "driver": str(r.get("DriverVersion") or "windows"), "vendor": "amd", "source": "registry"})
    return found


def windows_amd_adapters() -> list:
    # the registry's display class has each adapter's full memory size (WMI's AdapterRAM stops at 4 GB)
    ps = ("Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}"
          "\\0*' -ErrorAction SilentlyContinue | Where-Object { $_.MatchingDeviceId -match 'ven_1002' } | "
          "Select-Object DriverDesc, MatchingDeviceId, DriverVersion, 'HardwareInformation.qwMemorySize' | "
          "ConvertTo-Json -Compress")
    return parse_display_adapters(out(["powershell", "-NoProfile", "-Command", ps]))


def amd_gpus(hipinfo=None):
    """AMD GPUs from the kernel's KFD topology (the amdgpu driver; no ROCm needed), numbered as HIP numbers them:
    the GPU nodes in order, the CPU nodes skipped.  Integrated GPUs are listed too (not supported).  On Windows:
    ROCm's hipInfo (`hipinfo`, its path), else Windows' AMD display adapters (windows_amd_adapters)."""
    if WIN:
        return (parse_hipinfo(out([str(hipinfo)])) if hipinfo else []) or windows_amd_adapters()
    base = Path("/sys/class/kfd/kfd/topology/nodes")
    found = []
    if not base.is_dir():
        return found
    for node in sorted((p for p in base.iterdir() if p.name.isdigit()), key=lambda p: int(p.name)):
        try:
            props = {}
            for line in (node / "properties").read_text().splitlines():
                k, _, v = line.partition(" ")
                props[k] = v.strip()
            ver = int(props.get("gfx_target_version") or 0)
            if ver == 0 or int(props.get("simd_count") or 0) == 0:
                continue
        except (OSError, ValueError):
            continue
        arch = f"gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x}"
        dev = Path(f"/sys/class/drm/renderD{props.get('drm_render_minor', '')}/device")
        try:
            vram = int((dev / "mem_info_vram_total").read_text()) / 2 ** 30
        except (OSError, ValueError):
            vram = 0.0
        try:
            name = (dev / "product_name").read_text().strip() or f"AMD Radeon ({arch})"
        except (OSError, UnicodeDecodeError):
            name = f"AMD Radeon ({arch})"
        if name == f"AMD Radeon ({arch})" and arch in AMD_NAMES:
            name = AMD_NAMES[arch]
        found.append({"index": len(found), "name": name, "vram_gb": vram, "arch": arch, "driver": "amdgpu",
                      "vendor": "amd"})
    return found


def amd_drm_cards(drm=None) -> list:
    """AMD GPUs visible under /sys/class/drm (vendor 0x1002), even when KFD (/sys/class/kfd) exposes no GPU node
    (e.g. the legacy radeon driver, a kernel without CONFIG_HSA_AMD, or a container without /sys/class/kfd)."""
    if WIN and drm is None:
        return []
    base = Path(drm or "/sys/class/drm")
    found = []
    if not base.is_dir():
        return found
    for card in sorted(p for p in base.iterdir() if re.fullmatch(r"card\d+", p.name)):
        dev = card / "device"
        try:
            if int((dev / "vendor").read_text().strip(), 16) != 0x1002:
                continue
            did = f"{int((dev / 'device').read_text().strip(), 16):04x}"
        except (OSError, ValueError):
            continue
        try:
            name = (dev / "product_name").read_text().strip()
        except OSError:
            name = ""
        try:
            drv = (dev / "driver").resolve().name
        except OSError:
            drv = ""
        arch = AMD_DEVICE_ARCHS.get(did, "")
        found.append({"card": card.name, "device": did, "arch": arch, "driver": drv,
                      "name": name or AMD_NAMES.get(arch) or (f"AMD Radeon ({arch})" if arch else f"AMD GPU (1002:{did})")})
    return found


# ------------------------------------------------------------------------------------------------ the engine
def driver_major(gpu):
    try:
        return int(gpu["driver"].split(".")[0])
    except (ValueError, KeyError):
        return 0


ENGINE_SOURCES = ("CMakeLists.txt", "cmake", "src", "include", "third_party/ggml")


def source_hash(parts) -> str:
    """A fingerprint of the files a compiled engine is built from, kept in engine/BUILD.json: when a `git pull`
    changes them, the engine is compiled again (issue #31)."""
    h = hashlib.sha256(LLAMA_CPP_COMMIT.encode())
    for part in parts:
        base = ROOT / part
        for f in [base] if base.is_file() else sorted(x for x in base.rglob("*") if x.is_file()):
            h.update(f.relative_to(ROOT).as_posix().encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def settings_path() -> Path:
    if WIN:
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Strata" / "settings.json"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "strata" / "settings.json"


def load_settings() -> dict:
    try:
        return json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(s: dict) -> None:
    try:
        settings_path().parent.mkdir(parents=True, exist_ok=True)
        settings_path().write_text(json.dumps(s, indent=1), encoding="utf-8")
    except OSError as e:
        warn(f"could not save {settings_path()} ({e})")


def is_wsl() -> bool:
    return sys.platform.startswith("linux") and "microsoft" in platform.uname().release.lower()


def wsl_windows_drive(path, mounts: str | None = None) -> bool:
    """Under WSL2: `path` is on a Windows drive (C:\\ as /mnt/c: a 9P / drvfs mount), which Linux reads through
    WSL's file-sharing layer - several times slower than its own disk.  False anywhere else.  mounts: /proc/mounts'
    text (tests)."""
    if mounts is None:
        if not is_wsl():
            return False
        try:
            mounts = Path("/proc/mounts").read_text()
        except OSError:
            return False
    p = str(path) if str(path).startswith("/") else os.path.abspath(str(path))
    best, kind = "", ""
    for line in mounts.splitlines():
        f = line.split()
        if len(f) < 3:
            continue
        mnt = f[1].replace("\\040", " ")
        if (p == mnt or p.startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best):
            best, kind = mnt, f[2]
    return kind in ("9p", "drvfs", "v9fs")


def wsl_host_ram_gb(exe: str = "powershell.exe") -> float:
    """Under WSL2: the Windows PC's RAM in GiB (WSL2 gives Linux part of it - half by default); 0.0 when unknown."""
    if not is_wsl() or not shutil.which(exe):
        return 0.0
    try:
        return int(out([exe, "-NoProfile", "-Command",
                        "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"]).strip()) / 2**30
    except (ValueError, TypeError):
        return 0.0


def hardware_key(cfg: dict) -> str:
    """What a calibration is valid for: this GPU, CPU and RAM, and the model with its context and images setting
    (the context's KV cache and the image encoder take VRAM from the expert cache)."""
    sel = cfg.get("gpu")
    gl = [gpu_info(i) or {} for i in sel] if isinstance(sel, list) else [gpu_info(sel) or {}]
    g = {"name": " + ".join(x.get("name", "?") for x in gl), "vram_gb": sum(x.get("vram_gb", 0) for x in gl)}
    a = cfg.get("args", [])
    ctx = a[a.index("--max-context") + 1] if "--max-context" in a else "?"
    return "|".join([g.get("name", "?"), f"{g.get('vram_gb', 0):.0f}GB", cpu_info()[0], f"{ram_gb():.0f}GB",
                     cfg.get("model_name", "?"), ctx, "images" if "--vision" in a else "text"])


def calibrate_config(cfg_path: Path) -> bool:
    """Measure the engine's hardware-dependent settings on this PC (tools/calibrate.py), write them into the run
    config and remember them per PC and model in the settings file, so an update or a reinstall keeps them."""
    sys.path.insert(0, str(ROOT / "tools"))
    import calibrate as CAL
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    say()
    say("  Tuning Maya for this PC: the output speed is measured with a few engine settings (the PCIe share, the")
    say("  draft depth, the CPU threads). It takes about 5-10 minutes; the PC is busy meanwhile.")
    try:
        res = CAL.run(cfg, say=say)
    except Exception as e:                             # never stops an install: the defaults stay
        warn(f"the tuning did not finish ({e}): the default settings stay")
        return False
    cfg["args"] = CAL.apply(cfg["args"], res["settings"])
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    st = load_settings()
    st.setdefault("calibration", {})[hardware_key(cfg)] = {"settings": res["settings"], "tok_s": res["report"].get("tok_s"),
                                                           "date": time.strftime("%Y-%m-%d")}
    save_settings(st)
    if res["settings"]:
        ok("tuned for this PC: " + ", ".join(f"{k} {v}" for k, v in res["settings"].items())
           + (f" ({res['report']['tok_s']} tok/s)" if res["report"].get("tok_s") else ""))
    else:
        ok("tuned for this PC: the default settings are already the fastest here"
           + (f" ({res['report']['tok_s']} tok/s)" if res["report"].get("tok_s") else ""))
    return True


def saved_calibration(cfg: dict) -> dict | None:
    """The settings an earlier calibration found for this PC and model, if any."""
    return (load_settings().get("calibration") or {}).get(hardware_key(cfg))


# ---- Intel GPUs (the SYCL engine, maya.py's --backend intel): which cards a PC has, and whether one can run it.
# Discrete Arc cards only: Alchemist (A-series, PCI device 56xx) and Battlemage (B-series, e20x .. e22x).  A PC whose
# only Intel GPU is the processor's own (UHD, Iris Xe, Arc Graphics of a Core Ultra) is told so in words.
INTEL_ARC_FAMILIES = (((0x5690, 0x56BF), "Alchemist"), ((0xE200, 0xE22F), "Battlemage"))
INTEL_MIN_VRAM_GB = 8.0   # (below it the dense weights and a useful share of the experts do not fit)


def intel_family(device_id: int):
    """The discrete Arc family of a PCI device id (vendor 8086), None for an integrated GPU or an unknown one."""
    for (lo, hi), name in INTEL_ARC_FAMILIES:
        if lo <= device_id <= hi:
            return name
    return None


def parse_intel_adapters(txt: str) -> list:
    """Windows' display class entries (windows_intel_adapters' JSON) as GPUs: name, device id, family, memory."""
    try:
        rows = json.loads(txt) if txt and txt.strip() else []
    except ValueError:
        return []
    found = []
    for r in rows if isinstance(rows, list) else [rows]:
        m = re.search(r"ven_8086&dev_([0-9a-f]{4})", str(r.get("MatchingDeviceId") or ""), re.I)
        if not m:
            continue
        dev = int(m.group(1), 16)
        try:
            vram = int(r.get("HardwareInformation.qwMemorySize") or 0) / 2 ** 30
        except (TypeError, ValueError):
            vram = 0.0
        fam = intel_family(dev)
        found.append({"index": len(found), "name": str(r.get("DriverDesc") or f"Intel GPU ({dev:04x})"),
                      "vram_gb": vram, "device": dev, "family": fam, "discrete": fam is not None,
                      "driver": str(r.get("DriverVersion") or ""), "vendor": "intel"})
    return found


def windows_intel_adapters(exe: str = "powershell") -> list:
    """Windows' display adapters of vendor 8086 (the registry's display class).  exe: WSL2 asks the Windows side's
    powershell.exe."""
    ps = ("Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}"
          "\\0*' -ErrorAction SilentlyContinue | Where-Object { $_.MatchingDeviceId -match 'ven_8086' } | "
          "Select-Object DriverDesc, MatchingDeviceId, DriverVersion, 'HardwareInformation.qwMemorySize' | "
          "ConvertTo-Json -Compress")
    return parse_intel_adapters(out([exe, "-NoProfile", "-Command", ps]))


def intel_gpus(drm=None) -> list:
    """Intel GPUs: Windows' display adapters, on Linux the kernel's DRM cards (i915 / xe; no oneAPI needed).  A
    card's memory on Linux is the size of its memory window (PCI resource 2), which a discrete Arc card with
    Resizable BAR on shows whole.  Under WSL2 the kernel shows no card: Windows' own list is asked there (its
    powershell.exe, where WSL runs Windows programs), else [] - the engine still finds the card."""
    if WIN and drm is None:
        return windows_intel_adapters()
    base = Path(drm or "/sys/class/drm")
    found = []
    if drm is None and is_wsl() and shutil.which("powershell.exe"):
        found = windows_intel_adapters("powershell.exe")
        if found:
            return found
    if not base.is_dir():
        return found
    # (by PCI address, then card number: SYCL enumerates the cards in PCI order, and --gpus names its ordinals)
    for card in sorted((p for p in base.iterdir() if re.fullmatch(r"card\d+", p.name)),
                       key=lambda p: (str(p.resolve()), p.name)):
        dev = card / "device"
        try:
            if int((dev / "vendor").read_text().strip(), 16) != 0x8086:
                continue
            did = int((dev / "device").read_text().strip(), 16)
        except (OSError, ValueError):
            continue
        vram = 0.0
        try:
            lo, hi, _ = (int(x, 16) for x in (dev / "resource").read_text().splitlines()[2].split())
            vram = (hi - lo + 1) / 2 ** 30 if hi > lo else 0.0
        except (OSError, ValueError, IndexError):
            pass
        fam = intel_family(did)
        found.append({"index": len(found), "name": f"Intel Arc ({fam}, {did:04x})" if fam else f"Intel GPU ({did:04x})",
                      "vram_gb": vram if fam else 0.0, "device": did, "family": fam, "discrete": fam is not None,
                      "driver": "", "vendor": "intel"})
    return found


def intel_verdict(gpus) -> tuple:
    """(usable cards, the message for a PC without one - None when a card is there)."""
    arc = [g for g in gpus if g["discrete"]]
    ok = [g for g in arc if not g["vram_gb"] or g["vram_gb"] >= INTEL_MIN_VRAM_GB]
    if ok:
        return ok, None
    if arc:
        return [], (f"{arc[0]['name']} has {arc[0]['vram_gb']:.0f} GB of memory: Maya's Intel engine needs a discrete "
                    f"Arc card with {INTEL_MIN_VRAM_GB:.0f} GB or more")
    if gpus:
        return [], (f"{gpus[0]['name']} is the processor's integrated GPU: not supported. Maya's Intel engine runs on "
                    "discrete Arc cards (A-series and B-series); an NVIDIA or AMD GPU works too "
                    "(--backend cuda / --backend hip)")
    return [], "no Intel GPU found"


def find_oneapi(roots=None):
    """Intel's oneAPI DPC++ compiler for the Intel engine's build: {"root", "setvars", "compiler" (icx on Windows,
    icpx on Linux), "lib_dirs" (the SYCL runtime the engine starts with)}, or None.  Looked for in ONEAPI_ROOT, then
    the installer's own folders."""
    if roots is None:
        roots = [os.environ.get("ONEAPI_ROOT")]
        if WIN:
            roots += [os.path.join(os.environ.get(k) or d, "Intel", "oneAPI")
                      for k, d in (("ProgramFiles(x86)", r"C:\Program Files (x86)"), ("ProgramFiles", r"C:\Program Files"))]
        else:
            roots += ["/opt/intel/oneapi", str(Path.home() / "intel" / "oneapi")]
    for r in [Path(x) for x in roots if x]:
        setvars = r / ("setvars.bat" if WIN else "setvars.sh")
        latest = r / "compiler" / "latest"
        comp = latest / "bin" / ("icx.exe" if WIN else "icpx")
        if setvars.is_file() and comp.is_file():
            libs = [latest / "bin"] if WIN else [latest / "lib"]
            return {"root": str(r), "setvars": str(setvars), "compiler": str(comp),
                    "lib_dirs": [str(d) for d in libs if d.is_dir()]}
    return None


def oneapi_env(one: dict, vcvars=None) -> dict:
    """The environment after oneAPI's setvars (on Windows after Visual Studio's vcvars64.bat first, whose linker and
    headers icx uses): the build's.  {} when the script gave nothing."""
    if WIN:
        with tempfile.TemporaryDirectory() as t:
            bat = Path(t) / "env.bat"
            bat.write_text("@echo off\r\n" + (f'call "{vcvars}" >nul 2>&1\r\n' if vcvars else "") +
                           f'call "{one["setvars"]}" >nul 2>&1\r\necho ==MAYA-ENV==\r\nset\r\n', encoding="utf-8")
            txt = out(["cmd", "/c", str(bat)])
    else:
        txt = out(["bash", "-c", f'. "{one["setvars"]}" >/dev/null 2>&1; echo ==MAYA-ENV==; env'])
    env = {}
    for line in txt.split("==MAYA-ENV==", 1)[-1].splitlines() if "==MAYA-ENV==" in txt else []:
        k, sep, v = line.partition("=")
        if sep and k and not k.startswith("=") and re.fullmatch(r"[A-Za-z_()][A-Za-z0-9_()]*", k):
            env[k] = v
    return env
