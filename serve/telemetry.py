"""serve/telemetry.py - hardware readings for the web app's Monitor tab (idea from PR #22 by code-martin).

A background thread samples once a second and keeps the last 60 readings of each series for the sparklines:
- GPU: NVIDIA's own NVML library (nvml.dll / libnvidia-ml.so.1, installed with every driver) through ctypes, so no
  pip package is needed: load, VRAM, temperature, power, PCIe link and throughput.  NVML is called in a child process
  of its own (this file run with --nvml-child), never in the server's: a call that crashes there - issue #136, a
  SIGSEGV inside nvmlDeviceGetCurrPcieLinkGeneration that took the whole server down - ends only that reader.  The
  server starts it again without that call (its reading stays empty), and gives the GPU readings up after
  _Reader.MAX_CRASHES crashes; a call that hangs is ended the same way after _Reader.TIMEOUT seconds in it.
- GPU (AMD, HIP backend): the amdgpu driver's sysfs files (Linux only, no extra library) - load, VRAM, temperature,
  power, PCIe link; see the _Amd class. Plain file reads, so read in the server's own process. Picked explicitly by
  the server (its backend) or by auto-detection when NVML finds no card.  On Windows the same AMD card is read from
  DXGI (name, memory size) and Windows' GPU performance counters in pdh.dll (load, memory used), as Task Manager does:
  the _WinGpu class (no temperature, power or PCIe link there).
- CPU, RAM, disk: `psutil` when it is installed (setup installs it); without it the CPU and RAM readings fall back to
  the OS (Windows GlobalMemoryStatusEx / GetSystemTimes, Linux /proc) and the disk rate is absent.  The CPU's
  temperature comes from the kernel's hwmon (k10temp, coretemp, zenpower, ...; Linux), from its thermal zone
  (x86_pkg_temp on many Intel servers), or from psutil's sensors when those are the only source (macOS).
  `MAYA_CPU_SENSOR_ROOT` looks in another sensor tree first, for a virtual machine whose host shares or simulates one.
- NVMe drives' temperatures (the Monitor's hardware card): Linux reads the kernel's sysfs (each controller's hwmon
  sensor under /class/nvme, else the hwmon chips named nvme); Windows asks WMI which disks are NVMe drives and each
  one's temperature with the storage stack's own IOCTL, which needs an elevated process - every SMART source on
  Windows does.  A drive's temperature is a command to the drive, so it is read at most every NVME_EVERY_S seconds,
  not with the once-a-second readings.
Anything that cannot be read is None; nothing here can stop the server.
"""
from __future__ import annotations

import collections
import ctypes
import json
import os
import platform
import queue
import re
import shutil
import struct
import subprocess
import sys
import threading
import time

HISTORY = 60
IDLE_S = 3.0      # the sampler's pause while no request runs and nothing has read the numbers lately (else 1 s)
WATCH_S = 15.0    # "lately": how long after a GET /metrics (or a request) the sampler keeps its once-a-second pace


# ------------------------------------------------------------------------------------------------ NVML (the server)
def gpu_pids():
    """Every process with a compute context on any NVIDIA GPU (NVML), or None when that can't be read (no NVIDIA driver,
    an AMD card, an old driver, a reader that crashed too often)."""
    r = _reader().call({"op": "pids"})
    return None if r is None or r.get("pids") is None else set(r["pids"])


class _Reader:
    """The NVML reader process, one per server (the sampler and gpu_pids() share it, one request at a time).  It
    names each NVML call on its stdout before making it ("@name") and once it returned ("~"), then answers with one
    line of JSON; a reader that ends while a call is open - or is silent for TIMEOUT seconds in one (INIT_TIMEOUT in
    nvmlInit, which can take a while on a box of many GPUs) - had that call crash (or hang): the next reader leaves it
    out (--skip), and the request is asked again once."""
    TIMEOUT = 20.0
    INIT_TIMEOUT = 120.0
    MAX_CRASHES = 5
    MAX_ERRORS = 64

    def __init__(self, argv=None, quiet=False):
        self.argv = list(argv) if argv else [sys.executable, "-I", "-u", os.path.abspath(__file__), "--nvml-child"]
        self.lock = threading.Lock()
        self.skip: set = set()        # the calls that crashed or hung a reader
        self.crashes = 0
        self.off = False              # no NVML here (no NVIDIA driver), or the reader crashed too often
        self.proc = None
        self.lines = None
        self.pump = None
        self.err_pump = None
        self.tail: collections.deque = collections.deque(maxlen=40)   # the reader's stderr: its last words
        self.errors: list = []        # the readings that raised in the reader ({gpu, name, reading, error}), said once
        self._said: set = set()
        self.quiet = quiet            # (--report's own reader: its lines kept in self.notes, not printed)
        self.notes: list = []

    def _say(self, msg):
        if self.quiet:
            self.notes.append(msg)
        else:
            print(msg, flush=True)

    def call(self, req: dict):
        """The reader's answer (a dict) to `req`, or None: no NVML, or the reader crashed on it."""
        with self.lock:
            for _ in range(2):
                if self.off:
                    return None
                try:
                    if self.proc is None:
                        self._start()
                    self.proc.stdin.write(json.dumps(req) + "\n")
                    self.proc.stdin.flush()
                except (OSError, ValueError) as e:
                    if self.proc is None:             # (it could not be started at all)
                        self.off = True
                        self._say(f"[maya] the GPU readings are off: their NVML reader did not start ({e})")
                        return None
                    # (it ended between two requests - with no call open: how it ended says why)
                    rep, culprit, why = None, None, f"its pipe broke ({e}): it had ended, {_ended(self._exit_code())}"
                else:
                    rep, culprit, why = self._answer()
                if rep is not None:
                    if not rep.get("ok"):             # no NVML: an AMD card, no NVIDIA driver - nothing to read
                        self.off = True
                        self._stop()
                        return None
                    self._failed(rep.pop("errors", None))
                    return rep
                self._crashed(culprit, why)
            return None

    def _failed(self, errors):
        """The readings the reader left out because they raised: each said once ("a GPU reading failed on GPU 1
        (Tesla P4): power - TypeError: ... - left out") and kept for --report."""
        for e in errors or []:
            if not isinstance(e, dict):
                continue
            key = (e.get("gpu"), e.get("reading"), e.get("error"))
            if key in self._said:
                continue
            self._said.add(key)
            if len(self.errors) < self.MAX_ERRORS:
                self.errors.append(e)
            where = "" if e.get("gpu") is None else f" on GPU {e['gpu']}" + (f" ({e['name']})" if e.get("name") else "")
            self._say(f"[maya] a GPU reading failed{where}: {e.get('reading')} - {e.get('error')} - left out, the "
                      "other readings go on")

    def _exit_code(self):
        try:
            code = self.proc.poll()
            return code if code is not None else self.proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            return None

    def _start(self):
        args = self.argv + (["--skip", ",".join(sorted(self.skip))] if self.skip else [])
        kw = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, encoding="utf-8", errors="replace", bufsize=1, **kw)
        q: queue.Queue = queue.Queue()
        self.tail.clear()

        def pump(f=self.proc.stdout):
            try:
                for line in f:
                    q.put(line.rstrip("\r\n"))
            except (OSError, ValueError):
                pass
            q.put(None)

        def pump_err(f=self.proc.stderr, tail=self.tail):    # (always drained: a full pipe would stall the reader)
            try:
                for line in f:
                    tail.append(line.rstrip("\r\n"))
            except (OSError, ValueError):
                pass
        self.pump = threading.Thread(target=pump, name="nvml-reader", daemon=True)
        self.pump.start()
        self.err_pump = threading.Thread(target=pump_err, name="nvml-reader-err", daemon=True)
        self.err_pump.start()
        self.lines = q

    def _answer(self):
        """(reply, None, None), or (None, the NVML call open at the end or None, what happened)."""
        cur, wait = None, self.TIMEOUT
        deadline = time.monotonic() + wait
        while True:
            try:
                line = self.lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                return None, cur, f"no answer in {wait:.0f} s"
            if line is None:
                try:
                    code = self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    code = None
                return None, cur, f"it ended, exit code {code}"
            if line.startswith("@"):                   # (each call has its own time)
                cur = line[1:]
                wait = self.INIT_TIMEOUT if cur.startswith("nvmlInit") else self.TIMEOUT
                deadline = time.monotonic() + wait
            elif line == "~":
                cur, wait = None, self.TIMEOUT
                deadline = time.monotonic() + wait
            else:
                try:
                    rep = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rep, dict):            # (anything else on its stdout - a library's own print - is not it)
                    return rep, None, None

    def _stop(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            p.kill()
            p.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
        for t in (self.pump, self.err_pump):         # (their pipes' ends once the process is gone)
            if t is not None:
                t.join(timeout=2)
        # (a pipe a pump thread still reads is left to that thread: close() on it waits for the reader's lock, which a
        # pump that got no CPU in the 2 s above still holds, so on a loaded machine that wait may not end)
        alive = {id(t) for t in (self.pump, self.err_pump) if t is not None and t.is_alive()}
        for f, t in ((p.stdin, None), (p.stdout, self.pump), (p.stderr, self.err_pump)):
            try:
                if f is not None and (t is None or id(t) not in alive):
                    f.close()
            except (OSError, ValueError):
                pass

    def _crashed(self, culprit, why):
        self._stop()
        words = _last_words(list(self.tail))
        if words:
            why = f"{why}; its last words: {words}"
        self.crashes += 1
        if culprit:
            self.skip.add(culprit)
        if self.crashes >= self.MAX_CRASHES:
            self.off = True
            self._say(f"[maya] the GPU readings are off: their NVML reader crashed {self.crashes} times ({why}) - the "
                      "server goes on without them")
        elif culprit:
            self._say(f"[maya] the GPU readings' NVML call {culprit} crashed their reader ({why}): that reading is "
                      "left out from now on - the server goes on")
        else:
            self._say(f"[maya] the GPU readings' NVML reader stopped ({why}); starting it again")


def _ended(code) -> str:
    """How a reader process ended, in words: its exit code, the signal that ended it (Linux), a crash (Windows)."""
    if code is None:
        return "its exit code not known"
    if code < 0 and os.name != "nt":
        try:
            import signal
            return f"killed by {signal.Signals(-code).name}" + (" (the system's out-of-memory killer, or another "
                                                                 "program)" if -code == 9 else "")
        except ValueError:
            return f"killed by signal {-code}"
    if os.name == "nt" and code & 0xFFFFFFFF >= 0xC0000000:
        return f"a crash (0x{code & 0xFFFFFFFF:08X})"
    return f"exit code {code}"


def _last_words(lines) -> str:
    """What a reader printed on stderr as it ended, in one line: a Python error (its last line, and where - the
    innermost frame), a native crash's fatal error (faulthandler: the frame it was in), else its last line."""
    lines = [s for s in lines if s.strip()]
    if not lines:
        return ""
    frame = re.compile(r'File "([^"]+)", line (\d+),? in (\S+)')    # (a traceback's frame; faulthandler's: no comma)

    def where(found):
        return f" (in {found.group(3)}, {os.path.basename(found.group(1))} line {found.group(2)})" if found else ""
    fatal = next((i for i, s in enumerate(lines) if s.startswith(("Fatal Python error", "Windows fatal exception"))),
                 None)
    if fatal is not None:                            # (faulthandler: the current thread's frames, innermost first)
        found = next((m for m in (frame.search(s) for s in lines[fatal + 1:]) if m), None)
        return lines[fatal].strip() + where(found)
    if any(s.startswith("Traceback") for s in lines):
        found = None
        for s in lines:
            found = frame.search(s) or found
        return lines[-1].strip()[:300] + where(found)
    return lines[-1].strip()[:300]


_READER = None
_READER_LOCK = threading.Lock()


def _reader() -> _Reader:
    global _READER
    with _READER_LOCK:
        if _READER is None:
            _READER = _Reader()
        return _READER


# ------------------------------------------------------------------------------------------------ NVML (the reader)
class _Nvml:
    """One GPU's readings through NVML (`lib`: the library, initialised - in the reader process only)."""

    class Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    class Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    class Proc1(ctypes.Structure):                       # nvmlProcessInfo_v1_t
        _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong)]

    class Proc2(ctypes.Structure):                       # nvmlProcessInfo_v2_t (the _v2 and _v3 calls: 24 bytes)
        _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong), ("gi", ctypes.c_uint), ("ci", ctypes.c_uint)]

    class Pci(ctypes.Structure):                         # nvmlPciInfo_t
        _fields_ = [("bus_legacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                    ("device", ctypes.c_uint), ("pci_device_id", ctypes.c_uint), ("pci_subsystem_id", ctypes.c_uint),
                    ("bus_id", ctypes.c_char * 32)]

    def __init__(self, lib, index=0):
        self.lib, self.dev = lib, None
        self.errors: list = []        # [(reading, "Type: message")]: the readings that raised, for the server (safe())
        if lib is None:
            return
        h = ctypes.c_void_p()
        try:
            get = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or lib.nvmlDeviceGetHandleByIndex
            if get(ctypes.c_uint(index), ctypes.byref(h)) == 0:
                self.dev = h
        except (AttributeError, OSError):
            pass
        except Exception as e:  # noqa: BLE001 - no handle: this GPU is not read (the error goes to the server)
            self._failed("the card's handle", e)

    def ok(self):
        return self.lib is not None and self.dev is not None

    def _failed(self, reading, e):
        self.errors.append((reading, f"{type(e).__name__}: {e}"[:300]))

    def safe(self, reading, fn, *args, default=None):
        """fn(*args) - one reading - or `default` when it raises (a TypeError from ctypes, a value it cannot convert,
        ...): that value is left out, the error kept in self.errors for the server, and the reader goes on.  Without
        this a Python error after an NVML call had returned ended the reader with no call open: the server could not
        tell what to leave out, started it again, and the same reading ended it again (a report's Tesla P4 + V100)."""
        try:
            return fn(*args)
        except Exception as e:  # noqa: BLE001 - one reading's failure must not end the others
            self._failed(reading, e)
            return default

    def _uint(self, fn, *args):
        v = ctypes.c_uint()
        try:
            return v.value if getattr(self.lib, fn)(self.dev, *args, ctypes.byref(v)) == 0 else None
        except (AttributeError, OSError):
            return None

    def _scaled(self, fn, scale, *args):
        v = self._uint(fn, *args)
        return v / scale if v is not None else None

    def procs(self):
        """{pid: bytes it holds on this GPU (None: NVML can't say, as on Windows)} of the processes with a compute
        context on it, or None when NVML can't list them."""
        for fn, st in (("nvmlDeviceGetComputeRunningProcesses_v3", self.Proc2),
                       ("nvmlDeviceGetComputeRunningProcesses_v2", self.Proc2),
                       ("nvmlDeviceGetComputeRunningProcesses", self.Proc1)):
            f = getattr(self.lib, fn, None)
            if f is None:
                continue
            # (room for 256 records of up to twice this size: a driver whose record is larger stays inside it)
            n, buf = ctypes.c_uint(256), (st * 512)()
            try:
                if f(self.dev, ctypes.byref(n), buf) == 0:      # (NVML_VALUE_NOT_AVAILABLE: all ones)
                    return {int(buf[i].pid): None if buf[i].used >= 2**63 else int(buf[i].used)
                            for i in range(min(int(n.value), 256))}
            except OSError:
                pass
        return None

    def pids(self):
        """The processes with a compute context on this GPU, or None when NVML can't say."""
        p = self.procs()
        return None if p is None else set(p)

    def pci(self):
        """The card's PCI address as "0000:01:00" (domain:bus:device; the engine's VRAM lines carry CUDA's), or None."""
        info = self.Pci()
        for fn in ("nvmlDeviceGetPciInfo_v3", "nvmlDeviceGetPciInfo_v2", "nvmlDeviceGetPciInfo"):
            f = getattr(self.lib, fn, None)
            try:
                if f is not None and f(self.dev, ctypes.byref(info)) == 0:
                    return f"{info.domain:04x}:{info.bus:02x}:{info.device:02x}"
            except OSError:
                pass
        return None

    def name(self):
        buf = ctypes.create_string_buffer(96)
        try:
            if self.lib.nvmlDeviceGetName(self.dev, buf, ctypes.c_uint(96)) == 0:
                return buf.value.decode(errors="replace")
        except (AttributeError, OSError):
            pass
        return None

    def _util(self):
        u = self.Util()
        try:
            return int(u.gpu) if self.lib.nvmlDeviceGetUtilizationRates(self.dev, ctypes.byref(u)) == 0 else None
        except (AttributeError, OSError):
            return None

    def _mem(self):
        m = self.Mem()
        try:
            if self.lib.nvmlDeviceGetMemoryInfo(self.dev, ctypes.byref(m)) == 0:
                return int(m.used), int(m.total)
        except (AttributeError, OSError):
            pass
        return None

    # the readings: (key, how) - each read on its own (safe): one that raises is None, the rest are read
    # (a passively cooled Tesla has no fan to read - not asked here; its power, PCIe link and throughput calls can be
    #  missing or answer NOT_SUPPORTED on an old board: None, as any call that does not answer 0)
    def _readings(self):
        return (("temp", lambda: self._uint("nvmlDeviceGetTemperature", ctypes.c_uint(0))),        # NVML_TEMPERATURE_GPU
                ("power", lambda: self._scaled("nvmlDeviceGetPowerUsage", 1000.0)),
                ("power_limit", lambda: self._scaled("nvmlDeviceGetEnforcedPowerLimit", 1000.0)),
                ("pcie_gen", lambda: self._uint("nvmlDeviceGetCurrPcieLinkGeneration")),        # drops at idle
                ("pcie_gen_max", lambda: self._uint("nvmlDeviceGetMaxPcieLinkGeneration")),
                ("pcie_width", lambda: self._uint("nvmlDeviceGetCurrPcieLinkWidth")),
                ("pcie_rx_mb", lambda: self._scaled("nvmlDeviceGetPcieThroughput", 1024.0, ctypes.c_uint(1))),  # KB/s
                ("pcie_tx_mb", lambda: self._scaled("nvmlDeviceGetPcieThroughput", 1024.0, ctypes.c_uint(0))))

    def read(self):
        out = {}
        util = self.safe("util", self._util)
        if util is not None:
            out["util"] = util
        mem = self.safe("mem", self._mem)
        if mem is not None:
            out["mem_used"], out["mem_total"] = mem
        for key, how in self._readings():
            out[key] = self.safe(key, how)
        return out


# every NVML call's arguments and result (nvml.h), declared once on the library: none is default-typed
_U, _PU, _D = ctypes.c_uint, ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p
_SIGS = {
    "nvmlInit_v2": [], "nvmlInit": [],
    "nvmlDeviceGetCount_v2": [_PU], "nvmlDeviceGetCount": [_PU],
    "nvmlDeviceGetHandleByIndex_v2": [_U, ctypes.POINTER(_D)], "nvmlDeviceGetHandleByIndex": [_U, ctypes.POINTER(_D)],
    "nvmlDeviceGetUtilizationRates": [_D, ctypes.POINTER(_Nvml.Util)],
    "nvmlDeviceGetMemoryInfo": [_D, ctypes.POINTER(_Nvml.Mem)],
    "nvmlDeviceGetTemperature": [_D, _U, _PU],
    "nvmlDeviceGetPowerUsage": [_D, _PU], "nvmlDeviceGetEnforcedPowerLimit": [_D, _PU],
    "nvmlDeviceGetCurrPcieLinkGeneration": [_D, _PU], "nvmlDeviceGetMaxPcieLinkGeneration": [_D, _PU],
    "nvmlDeviceGetCurrPcieLinkWidth": [_D, _PU], "nvmlDeviceGetPcieThroughput": [_D, _U, _PU],
    "nvmlDeviceGetComputeRunningProcesses_v3": [_D, _PU, _D],
    "nvmlDeviceGetComputeRunningProcesses_v2": [_D, _PU, _D],
    "nvmlDeviceGetComputeRunningProcesses": [_D, _PU, _D],
    "nvmlDeviceGetPciInfo_v3": [_D, ctypes.POINTER(_Nvml.Pci)], "nvmlDeviceGetPciInfo_v2": [_D, ctypes.POINTER(_Nvml.Pci)],
    "nvmlDeviceGetPciInfo": [_D, ctypes.POINTER(_Nvml.Pci)],
    "nvmlDeviceGetName": [_D, ctypes.c_char_p, _U],
}


def _open_nvml():
    """NVIDIA's NVML library with every call above declared, or None (no NVIDIA driver)."""
    names = ["nvml.dll", os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                                      "NVIDIA Corporation", "NVSMI", "nvml.dll")] if os.name == "nt" \
        else ["libnvidia-ml.so.1", "libnvidia-ml.so"]
    for n in names:
        try:
            lib = ctypes.CDLL(n)
        except OSError:
            continue
        for fn, args in _SIGS.items():
            try:
                f = getattr(lib, fn)
            except AttributeError:
                continue
            f.restype, f.argtypes = ctypes.c_int, args
        return lib
    return None


class _Marked:
    """The library as the reader calls it: each call named on stdout before it runs ("@name") and once it returned
    ("~"), so the server knows the call a crash came in; the calls in `skip` are missing (AttributeError, as a call an
    older driver lacks)."""

    def __init__(self, lib, skip, out):
        self._lib, self._skip, self._out, self._fns = lib, set(skip), out, {}

    def __getattr__(self, name):
        if name.startswith("_") or name in self._skip:
            raise AttributeError(name)
        f = self._fns.get(name)
        if f is None:
            real, out = getattr(self._lib, name), self._out

            def f(*args, _real=real, _name=name):
                out.write(f"@{_name}\n")
                out.flush()
                try:
                    return _real(*args)
                finally:
                    out.write("~\n")
                    out.flush()
            self._fns[name] = f
        return f


def _child_main(args, lib=None):
    """The reader process: one JSON request a line on stdin ({"op": "info" | "read", "idx": [GPU, ...]} or
    {"op": "pids"}), one JSON answer a line on stdout; {"ok": false} when there is no NVML.  `lib`: a stand-in for
    the library (tests)."""
    skip = set()
    if "--skip" in args and args.index("--skip") + 1 < len(args):
        skip = {s for s in args[args.index("--skip") + 1].split(",") if s}
    if os.name == "nt":       # a crash ends the process at once (no error dialog that would hold it)
        try:
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
        except (AttributeError, OSError):
            pass
    try:                      # a native crash here prints where it was (the server keeps the reader's last words)
        import faulthandler
        faulthandler.enable(file=sys.stderr)
    except (ImportError, OSError, ValueError, AttributeError, RuntimeError):
        pass
    out = sys.stdout
    real = lib if lib is not None else _open_nvml()
    nv = _Marked(real, skip, out) if real is not None else None
    ok = False
    if nv is not None:
        try:
            init = getattr(nv, "nvmlInit_v2", None) or nv.nvmlInit
            ok = init() == 0
        except (AttributeError, OSError):
            ok = False
    devs: dict = {}
    names: dict = {}
    sent: set = set()          # (each reading's error once per reader; the server says it once per server)
    errors: list = []

    def dev(i):
        if i not in devs:
            devs[i] = _Nvml(nv, i)
        return devs[i]

    def name(i):
        if i not in names:
            names[i] = dev(i).safe("name", dev(i).name) if dev(i).ok() else None
        return names[i]

    def take(i):
        """GPU i's new reading errors into `errors` (with the card's name)."""
        d = devs.get(i)
        if d is None or not d.errors:
            return
        nm = name(i)                           # (read first: its own error, if any, joins the list)
        got, d.errors = d.errors, []
        for reading, err in got:
            if (i, reading, err) not in sent:
                sent.add((i, reading, err))
                errors.append({"gpu": i, "name": nm, "reading": reading, "error": err})

    def reading(i):
        d = dev(i)
        if not d.ok():
            return None
        r = d.read()
        p = d.safe("procs", d.procs)
        r["procs"] = None if p is None else [[pid, used] for pid, used in p.items()]
        return r

    def info(i):
        d = dev(i)
        return {"index": i, "ok": d.ok(), "pci": d.safe("pci", d.pci) if d.ok() else None, "name": name(i)}

    def count():
        n = ctypes.c_uint()
        try:
            fn = getattr(nv, "nvmlDeviceGetCount_v2", None) or nv.nvmlDeviceGetCount
            return int(n.value) if fn(ctypes.byref(n)) == 0 else None
        except (AttributeError, OSError):
            return None

    def all_pids():
        n = count()
        if n is None:
            return None
        pids = set()
        for i in range(n):
            p = dev(i).safe("procs", dev(i).pids) if dev(i).ok() else None
            if p is None:
                return None
            pids |= p
        return sorted(pids)

    def probe():
        """--report: every GPU's readings, each one's value (None: not given) - the errors come with the answer."""
        return [dict(info(i), values=reading(i)) for i in range(count() or 0)]

    def answer(op, idx):
        if not ok:
            return {"ok": False}
        if op == "info":
            return {"ok": True, "gpus": [per_gpu(i, info) for i in idx]}
        if op == "read":
            return {"ok": True, "gpus": [per_gpu(i, reading) for i in idx]}
        if op == "pids":
            return {"ok": True, "pids": all_pids()}
        if op == "probe":
            return {"ok": True, "gpus": probe()}
        return {"ok": True}

    def per_gpu(i, how):
        try:
            return how(i)
        except Exception as e:  # noqa: BLE001 - this GPU's answer empty, the others go on
            dev(i)._failed(f"its {how.__name__}", e)
            return None

    while True:
        line = sys.stdin.readline()
        if not line:
            return
        try:
            req = json.loads(line)
            op, idx = req.get("op"), [int(i) for i in req.get("idx") or []]
        except (ValueError, TypeError, AttributeError):
            continue
        try:
            rep = answer(op, idx)
        except Exception as e:  # noqa: BLE001 - the request's own failure: an empty answer, never the reader's end
            rep = {"ok": True}
            errors.append({"gpu": None, "name": None, "reading": f"the {op} request", "error": f"{type(e).__name__}: {e}"[:300]})
        for i in list(devs):
            take(i)
        if errors:
            rep["errors"], errors = errors, []
        try:
            text = json.dumps(rep)
        except (TypeError, ValueError) as e:     # (a value JSON can't write: the answer without its readings)
            text = json.dumps({"ok": rep.get("ok", True), "errors": (rep.get("errors") or []) + [
                {"gpu": None, "name": None, "reading": f"the {op} answer", "error": f"{type(e).__name__}: {e}"[:300]}]})
        out.write(text + "\n")
        out.flush()


# ------------------------------------------------------------------------------------------------ AMD (Linux sysfs)
SYSFS = "/sys"


AMDGPU_IDS = ("/usr/share/libdrm/amdgpu.ids", "/opt/rocm/share/libdrm/amdgpu.ids")


def _amd_kfd_node(index, sysfs=None):
    """(node_dir, properties_dict) of the AMD GPU that HIP numbers `index`, or (None, {}).  HIP orders the cards as
    the KFD topology lists its GPU nodes (the CPU nodes skipped) - the same order setup's amd_gpus() and
    HIP_VISIBLE_DEVICES use."""
    base = os.path.join(sysfs or SYSFS, "class", "kfd", "kfd", "topology", "nodes")
    try:
        nodes = sorted((n for n in os.listdir(base) if n.isdigit()), key=int)
    except OSError:
        return None, {}
    gpus = []
    for n in nodes:
        node_dir = os.path.join(base, n)
        try:
            with open(os.path.join(node_dir, "properties"), encoding="utf-8") as f:
                props = dict(line.strip().partition(" ")[::2] for line in f if line.strip())
            if int(props.get("gfx_target_version") or 0) == 0 or int(props.get("simd_count") or 0) == 0:
                continue
            gpus.append((node_dir, props))
        except (OSError, ValueError):
            continue
    return gpus[index] if 0 <= index < len(gpus) else (None, {})


def amd_device_dir(index, sysfs=None):
    """The amdgpu sysfs folder (/sys/class/drm/renderD<N>/device) of the AMD GPU that HIP numbers `index`, or None
    when there is no such card (or no amdgpu).  KFD links each node to its render node by drm_render_minor, which is
    the bridge between the two numberings."""
    _, props = _amd_kfd_node(index, sysfs)
    if not props.get("drm_render_minor"):
        return None
    dev = os.path.join(sysfs or SYSFS, "class", "drm", "renderD" + props["drm_render_minor"].strip(), "device")
    return dev if os.path.isdir(dev) else None


def _amdgpu_id_name(dev_dir, id_files=AMDGPU_IDS):
    """Marketing name of an AMD GPU from libdrm's amdgpu.ids using its PCI device and revision IDs, or None."""
    try:
        with open(os.path.join(dev_dir, "device"), encoding="utf-8") as f:
            did = int(f.read().strip(), 16)
        with open(os.path.join(dev_dir, "revision"), encoding="utf-8") as f:
            rev = int(f.read().strip(), 16)
    except (OSError, ValueError, TypeError):
        return None
    for path in id_files:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.split("#", 1)[0].strip()
                    if not line:
                        continue
                    parts = line.split(",", 2)
                    if len(parts) != 3:
                        continue
                    try:
                        if int(parts[0].strip(), 16) == did and int(parts[1].strip(), 16) == rev:
                            name = parts[2].strip()
                            if name:
                                return name if name.startswith("AMD ") else f"AMD {name}"
                    except ValueError:
                        continue
        except OSError:
            continue
    return None


class _Amd:
    """An AMD card's readings from the amdgpu driver's sysfs files (Linux; no ROCm library needed), with _Nvml's
    interface: load (gpu_busy_percent), VRAM (mem_info_vram_used / _total, plus GTT on an integrated APU whose
    memory is shared), and from its hwmon folder the temperature (temp1_input, the edge sensor, m°C), power
    (power1_average or power1_input, µW) and its cap (power1_cap).
    Every read is tolerant: a file the driver or kernel version does not have leaves its value None."""

    def __init__(self, index=0, sysfs=None):
        self._sysfs = sysfs or SYSFS
        self._kfd_node, self._kfd_props = _amd_kfd_node(index, sysfs)
        self.dev = amd_device_dir(index, sysfs)
        self.hwmon = None
        if self.dev:
            try:
                hw = sorted(os.listdir(os.path.join(self.dev, "hwmon")))
                self.hwmon = os.path.join(self.dev, "hwmon", hw[0]) if hw else None
            except OSError:
                pass
        self._integrated = self._is_integrated()

    def ok(self):
        return self.dev is not None

    @staticmethod
    def _int(path):
        try:
            with open(path, encoding="utf-8") as f:
                return int(f.read().strip())
        except (OSError, ValueError, TypeError):
            return None

    def _kfd_bank_bytes(self):
        """Size of the GPU's primary KFD memory bank (mem_banks/0/properties size_in_bytes), or None."""
        if not self._kfd_node:
            return None
        try:
            with open(os.path.join(self._kfd_node, "mem_banks", "0", "properties"), encoding="utf-8") as f:
                for line in f:
                    k, _, v = line.strip().partition(" ")
                    if k == "size_in_bytes":
                        return int(v.strip())
        except (OSError, ValueError):
            pass
        return None

    def _is_integrated(self):
        """True for a built-in AMD APU sharing system memory (UMA / GTT), False for a discrete card."""
        if not self.dev:
            return False
        # discrete cards with physical GDDR/HBM chips expose mem_info_vram_vendor; APUs do not
        if os.path.isfile(os.path.join(self.dev, "mem_info_vram_vendor")):
            return False
        # Linux 6.18+/7.0 exposes the UMA carve-out sysfs folder on AMD APUs regardless of carve-out size
        if os.path.isdir(os.path.join(self.dev, "uma")):
            return True
        vram_total = self._int(os.path.join(self.dev, "mem_info_vram_total"))
        gtt_total = self._int(os.path.join(self.dev, "mem_info_gtt_total"))
        # on APUs, KFD's GPU memory bank is the unified pool (larger than the VRAM carve-out); on dGPUs it matches VRAM
        bank = self._kfd_bank_bytes()
        if bank is not None and vram_total is not None and bank > vram_total:
            return True
        # AMD Ryzen APUs sit directly behind the SoC's internal GPP fabric bridge (0000:00:08.1, vendor 0x1022)
        hops = self._hops()
        if len(hops) == 2 and os.path.basename(hops[0]).endswith(":00:08.1"):
            if (self._read(hops[0], "vendor") or "").lower() == "0x1022":
                return True
        # fallback (matches serve/server.py amd_gpu_free_bytes): small carve-out (< 8 GiB) beside a larger GTT pool
        if vram_total is not None and vram_total < (8 << 30) and gtt_total is not None and gtt_total > vram_total:
            return True
        return False

    def name(self):
        try:
            with open(os.path.join(self.dev, "product_name"), encoding="utf-8") as f:
                n = f.read().strip()
                if n:
                    return n
        except (OSError, TypeError, UnicodeDecodeError):
            pass
        id_name = _amdgpu_id_name(self.dev)
        if id_name:
            return id_name
        if self._integrated and self._sysfs == SYSFS:
            cpu = _cpu_name() or ""
            m = re.search(r"\bw/\s+(Radeon\b.+)$", cpu)
            if m:
                return "AMD " + m.group(1).strip()
        try:
            ver = int(self._kfd_props.get("gfx_target_version") or 0)
            if ver > 0:
                return f"AMD Radeon (gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x})"
        except ValueError:
            pass
        return "AMD Radeon"

    def pci(self):
        """The card's own PCI address as _Nvml's "0000:03:00" (domain:bus:device, what the GPU map matches the engine's
        VRAM lines by), or None: the last device of the sysfs path - the ones before it are the bridges above it."""
        try:
            bdfs = [part for part in os.path.realpath(self.dev or "").split("/") if self._bdf(part)]
            return bdfs[-1][:10] if bdfs else None
        except OSError:
            return None

    @staticmethod
    def _gen(text):
        """The PCIe generation of a link-speed file's contents ("16.0 GT/s PCIe" -> 4), or None."""
        try:
            return {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}[float(str(text).split()[0])]
        except (ValueError, TypeError, IndexError, KeyError):
            return None

    @staticmethod
    def _bdf(s):
        """True for a sysfs pci device name ("0000:03:00.0"); nothing is imported for it."""
        return (len(s) == 12 and s[4] == ":" and s[7] == ":" and s[10] == "." and s[11] in "01234567"
                and all(c in "0123456789abcdef" for c in s[0:4] + s[5:7] + s[8:10]))

    @staticmethod
    def _read(d, name):
        try:
            with open(os.path.join(d, name), encoding="utf-8") as f:
                return f.read().strip()
        except (OSError, TypeError):
            return None

    def _hops(self):
        """The PCIe devices between the root port and this card, the card last: the sysfs path names every
        hop (a card behind a bridge chain has more than one; a directly attached card has one)."""
        out, prefix = [], []
        for part in os.path.realpath(self.dev or "").split("/"):
            prefix.append(part)
            if self._bdf(part):
                out.append("/".join(prefix))
        return out

    @classmethod
    def _is_tb_nhi(cls, path):
        """True if `path` is a Thunderbolt / USB4 Native Host Interface PCI device."""
        if not path or not os.path.isdir(path):
            return False
        try:
            drv = os.path.join(path, "driver")
            if os.path.islink(drv) and os.path.basename(os.path.realpath(drv)) == "thunderbolt":
                return True
        except OSError:
            pass
        if (cls._read(path, "class") or "").lower().startswith("0x0c0340"):
            return True
        try:
            if any(e.startswith("domain") and e[6:].isdigit() and os.path.isdir(os.path.join(path, e))
                   for e in os.listdir(path)):
                return True
        except OSError:
            pass
        return False

    def _tb_nhi(self, hop_dir):
        """If `hop_dir` is a Thunderbolt/USB4 PCIe tunnel downstream port, return its NHI directory (or "" if known to
        be Thunderbolt without a readable NHI path); otherwise None."""
        try:
            entries = os.listdir(hop_dir)
        except OSError:
            return None
        # 1. Linux kernel device link from the PCIe tunnel downstream port to its Thunderbolt/USB4 NHI
        for e in sorted(entries):
            if not e.startswith("supplier:pci:"):
                continue
            cand = os.path.join(hop_dir, e, "supplier")
            if os.path.isdir(cand):
                target = os.path.realpath(cand)
            else:
                bdf = e[len("supplier:pci:"):]
                target = os.path.realpath(os.path.join(self._sysfs, "bus", "pci", "devices", bdf))
            if self._is_tb_nhi(target):
                return target
        # 2. Fallback (older kernels without supplier devlink): a PCIe bridge reporting the 2.5 GT/s placeholder whose
        #    parent switch also hosts a Thunderbolt/USB4 NHI (e.g. JHL9580 25:00.0 -> 26:00.0 -> 27:00.0)
        cls = (self._read(hop_dir, "class") or "").lower()
        is_bridge = not cls or cls.startswith("0x0604")
        if is_bridge and self._gen(self._read(hop_dir, "max_link_speed")) == 1:
            parent = os.path.dirname(hop_dir)
            me = os.path.basename(hop_dir)
            try:
                for sib in sorted(os.listdir(parent)):
                    if sib == me or not self._bdf(sib):
                        continue
                    sib_dir = os.path.join(parent, sib)
                    if self._is_tb_nhi(sib_dir):
                        return sib_dir
                    try:
                        for sub in sorted(os.listdir(sib_dir)):
                            if self._bdf(sub) and self._is_tb_nhi(os.path.join(sib_dir, sub)):
                                return os.path.join(sib_dir, sub)
                    except OSError:
                        pass
            except OSError:
                pass
            # 3. External-facing bridge reporting 2.5 GT/s when the Thunderbolt bus is present
            if (self._read(hop_dir, "external_facing") == "1"
                    and os.path.isdir(os.path.join(self._sysfs, "bus", "thunderbolt", "devices"))):
                return ""
        return None

    @classmethod
    def _tb_dev_gen(cls, dev_dir):
        """Thunderbolt generation (1..5) of a /sys/bus/thunderbolt/devices/<id> router, or None.  Linux reports
        generation=4 for all USB4 routers (both USB4 v1 / Thunderbolt 4 at 40 Gb/s and USB4 v2 / Thunderbolt 5 at
        80+ Gb/s), so USB4_VERSION=2.x or >= 80 Gb/s negotiated link speed distinguishes Thunderbolt 5."""
        gen = cls._int(os.path.join(dev_dir, "generation"))
        if gen is None:
            return None
        if gen != 4:
            return gen
        uevent = cls._read(dev_dir, "uevent") or ""
        for line in uevent.splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "USB4_VERSION":
                try:
                    if float(v.strip()) >= 2.0:
                        return 5
                except ValueError:
                    pass
        for side in ("rx", "tx"):
            sp = cls._read(dev_dir, f"{side}_speed")
            lanes = cls._int(os.path.join(dev_dir, f"{side}_lanes"))
            if sp and lanes:
                try:
                    if float(sp.split()[0]) * lanes >= 80.0:
                        return 5
                except (ValueError, IndexError):
                    pass
        return 4

    def _tb_generation(self, nhi_dir, port_bdf):
        """Read the Thunderbolt generation for this tunnel from /sys/bus/thunderbolt/devices, or None if unreadable."""
        tb_dir = os.path.join(self._sysfs, "bus", "thunderbolt", "devices")
        try:
            entries = sorted(os.listdir(tb_dir))
        except OSError:
            return None
        domains = []
        if nhi_dir:
            try:
                domains = sorted(e[6:] for e in os.listdir(nhi_dir)
                                 if e.startswith("domain") and e[6:].isdigit()
                                 and os.path.isdir(os.path.join(nhi_dir, e)))
            except OSError:
                pass
        prefixes = tuple(f"{d}-" for d in domains)
        routers = [e for e in entries if re.fullmatch(r"\d+-\d+(?:-\d+)*", e)
                   and (not prefixes or e.startswith(prefixes))]
        peripherals = [e for e in routers if not e.endswith("-0")]
        hosts = [e for e in routers if e.endswith("-0")]
        # prefer the router matching the tunnel port's PCI device number (e.g. 0000:26:03.0 -> 0-3)
        if port_bdf and self._bdf(port_bdf) and domains:
            port_num = int(port_bdf[8:10], 16)
            preferred = [f"{d}-{port_num}" for d in domains if f"{d}-{port_num}" in peripherals]
            peripherals = preferred + [e for e in peripherals if e not in preferred]
        for name in peripherals + hosts:
            gen = self._tb_dev_gen(os.path.join(tb_dir, name))
            if gen is not None:
                return gen
        return None

    def link(self):
        """The PCIe link the card actually gets: the **narrowest/slowest real hop** between the root port and the card,
        from each hop's `max_link_speed` / `max_link_width` (the capability, so a power-saving downgrade or a Gen3
        slot cannot make it read low).  A card that is Gen4 on its own hop but sits behind a Gen3 root port really
        runs at Gen3, and that is the number a PCIe bandwidth budget needs.
        `pcie_own_gen` keeps the card's own hop aside: the gap between the two is what a user has to see.

        Built-in APUs (integrated GPUs behind an internal fabric bridge) have no external PCIe link and return
        `integrated: True` with None link fields.

        Thunderbolt/USB4 PCIe tunnel port pairs report a fixed 2.5 GT/s placeholder speed rather than a real PCIe link;
        those tunnel hops are recognised and skipped when finding the slowest real PCIe hop, while `pcie_tb` /
        `pcie_tb_gen` record the tunnel so the Monitor labels it (e.g. "Thunderbolt 5 · Gen4 x4").

        The bottleneck is only claimed when **every** real hop of the path could be read; `pcie_path` reports how many
        of them were ("4/4").  A kernel or a container that hides part of /sys/devices would otherwise drop the
        unreadable hops in silence and report the card's own Gen4 hop as the whole path - i.e. be optimistic
        exactly where it matters.  When the walk is incomplete the reading falls back to the card's own negotiated
        link and pcie_path says so."""
        if self._integrated:
            return {"pcie_gen": None, "pcie_gen_max": None, "pcie_own_gen": None,
                    "pcie_width": None, "pcie_path": None, "integrated": True}
        hops = self._hops()
        tunnel = set()
        tb_nhi, tb_port = None, None
        for i, d in enumerate(hops):
            if i in tunnel:
                continue
            nhi = self._tb_nhi(d)
            if nhi is not None:
                tunnel.add(i)
                if tb_nhi is None:
                    tb_nhi, tb_port = nhi, os.path.basename(d)
                # the peer upstream tunnel port on the far end of the TB cable (a bridge, never the GPU endpoint)
                if i + 1 < len(hops) - 1:
                    cls = (self._read(hops[i + 1], "class") or "").lower()
                    if not cls or cls.startswith("0x0604"):
                        tunnel.add(i + 1)
        real_hops = [d for i, d in enumerate(hops) if i not in tunnel]
        gens, widths, read = [], [], 0
        for d in real_hops:
            g = self._gen(_Amd._read(d, "max_link_speed"))
            w = self._int(os.path.join(d, "max_link_width"))
            read += 1 if (g is not None or w is not None) else 0
            if g:
                gens.append(g)
            if w:
                widths.append(w)
        own = self.dev or ""
        own_gen = self._gen(_Amd._read(own, "current_link_speed"))
        whole = bool(real_hops) and read == len(real_hops)
        gen = min(gens) if (whole and gens) else own_gen
        width = min(widths) if (whole and widths) else self._int(os.path.join(own, "current_link_width"))
        out = {"pcie_gen": gen, "pcie_gen_max": gen, "pcie_own_gen": own_gen, "pcie_width": width,
               "pcie_path": "%d/%d" % (read, len(real_hops))}
        if tunnel:
            out["pcie_tb"] = True
            out["pcie_tb_gen"] = self._tb_generation(tb_nhi or None, tb_port)
        return out

    def read(self):
        vram_used = self._int(os.path.join(self.dev, "mem_info_vram_used"))
        vram_total = self._int(os.path.join(self.dev, "mem_info_vram_total"))
        if self._integrated:
            gtt_used = self._int(os.path.join(self.dev, "mem_info_gtt_used"))
            gtt_total = self._int(os.path.join(self.dev, "mem_info_gtt_total"))
            if gtt_total is not None:
                mem_total = (vram_total or 0) + gtt_total
                mem_used = None if (vram_used is None and gtt_used is None) else (vram_used or 0) + (gtt_used or 0)
            else:
                mem_used, mem_total = vram_used, vram_total
        else:
            mem_used, mem_total = vram_used, vram_total
        out = {"util": self._int(os.path.join(self.dev, "gpu_busy_percent")),
               "mem_used": mem_used,
               "mem_total": mem_total}
        if self.hwmon:
            t = self._int(os.path.join(self.hwmon, "temp1_input"))
            out["temp"] = t / 1000.0 if t is not None else None
            p = self._int(os.path.join(self.hwmon, "power1_average"))
            if p is None:
                p = self._int(os.path.join(self.hwmon, "power1_input"))
            out["power"] = p / 1e6 if p is not None else None
            cap = self._int(os.path.join(self.hwmon, "power1_cap"))
            out["power_limit"] = cap / 1e6 if cap is not None else None
        out.update(self.link())
        return out


# ------------------------------------------------------------------------------------------------ AMD (Windows)
def _dxgi_adapters():
    """[(name, vendor_id, dedicated_bytes, luid_high, luid_low)] of the hardware graphics adapters, in DXGI's order
    (CreateDXGIFactory1 + IDXGIFactory1::EnumAdapters1 + IDXGIAdapter1::GetDesc1 through COM vtables; software
    adapters skipped); [] when DXGI cannot be asked."""
    class Desc1(ctypes.Structure):                       # DXGI_ADAPTER_DESC1
        _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint),
                    ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint), ("DedicatedVideoMemory", ctypes.c_size_t),
                    ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                    ("LuidLow", ctypes.c_uint32), ("LuidHigh", ctypes.c_int32), ("Flags", ctypes.c_uint)]

    class Guid(ctypes.Structure):
        _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]

    def method(obj, slot, *argtypes):
        vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[slot])

    out = []
    try:
        iid = Guid(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
        factory = ctypes.c_void_p()
        if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0 or not factory:
            return []
        try:
            for i in range(64):
                adapter = ctypes.c_void_p()
                if method(factory, 12, ctypes.c_uint, ctypes.c_void_p)(factory, i, ctypes.byref(adapter)) != 0:
                    break                                # DXGI_ERROR_NOT_FOUND: the last one
                try:
                    d = Desc1()
                    if method(adapter, 10, ctypes.c_void_p)(adapter, ctypes.byref(d)) == 0 and not d.Flags & 2:
                        out.append((d.Description, d.VendorId, int(d.DedicatedVideoMemory),
                                    d.LuidHigh & 0xFFFFFFFF, d.LuidLow))
                finally:
                    method(adapter, 2)(adapter)          # Release
        finally:
            method(factory, 2)(factory)
    except (OSError, AttributeError, ValueError):
        return []
    return out


class _Pdh:
    """Windows' GPU performance counters (pdh.dll, what Task Manager shows): one query with the GPU Engine
    utilisation and the GPU Adapter Memory usage of every adapter; values() -> {counter: [(instance, value)]}."""
    COUNTERS = {"engine": r"\GPU Engine(*)\Utilization Percentage",
                "dedicated": r"\GPU Adapter Memory(*)\Dedicated Usage",
                "shared": r"\GPU Adapter Memory(*)\Shared Usage"}

    class Item(ctypes.Structure):                        # PDH_FMT_COUNTERVALUE_ITEM_W (the value as a double)
        _fields_ = [("name", ctypes.c_wchar_p), ("status", ctypes.c_uint32), ("value", ctypes.c_double)]

    def __init__(self):
        self.query, self.counters = ctypes.c_void_p(), {}
        try:
            self.lib = ctypes.windll.pdh
            if self.lib.PdhOpenQueryW(None, None, ctypes.byref(self.query)) != 0:
                self.query = None
                return
            for key, path in self.COUNTERS.items():
                c = ctypes.c_void_p()
                if self.lib.PdhAddEnglishCounterW(self.query, path, None, ctypes.byref(c)) == 0:
                    self.counters[key] = c
            self.lib.PdhCollectQueryData(self.query)     # (a rate counter needs two collections)
        except (OSError, AttributeError):
            self.query = None

    def ok(self):
        return bool(self.query) and "dedicated" in self.counters

    def values(self):
        out = {}
        if not self.ok() or self.lib.PdhCollectQueryData(self.query) != 0:
            return out
        for key, c in self.counters.items():
            size, count = ctypes.c_uint32(0), ctypes.c_uint32(0)
            fmt = 0x200 | 0x8000                         # PDH_FMT_DOUBLE | PDH_FMT_NOCAP100
            if self.lib.PdhGetFormattedCounterArrayW(c, fmt, ctypes.byref(size), ctypes.byref(count), None) \
                    != ctypes.c_long(0x800007D2).value:  # PDH_MORE_DATA: the size it needs
                continue
            buf = (ctypes.c_byte * size.value)()
            if self.lib.PdhGetFormattedCounterArrayW(c, fmt, ctypes.byref(size), ctypes.byref(count), buf) != 0:
                continue
            items = ctypes.cast(buf, ctypes.POINTER(self.Item))
            out[key] = [(items[i].name or "", items[i].value) for i in range(count.value)
                        if items[i].status in (0, 1)]    # PDH_CSTATUS_VALID_DATA / _NEW_DATA
        return out


def win_gpu_reading(values, luid):
    """The readings of the adapter `luid` ("luid_0x00000000_0x0000d1a3") from _Pdh.values(): the load is the busiest
    engine's (each engine's processes summed, as Task Manager counts it - not Linux's whole-card busy percent), the
    memory its dedicated (the VRAM, or an APU's carve-out) and shared usage in bytes; None where nothing was read."""
    luid = luid.lower()
    engines = {}
    for name, v in values.get("engine", ()):
        name = name.lower()
        at = name.find(luid)
        key = name[at:].split("_engtype")[0]            # luid_..._phys_0_eng_3: one engine, any process
        if at < 0 or "_eng_" not in key:
            continue
        engines[key] = engines.get(key, 0.0) + v
    out = {"util": round(min(100.0, max(engines.values())), 1) if engines else None}
    for key, field in (("dedicated", "mem_used"), ("shared", "mem_shared")):
        vals = [v for name, v in values.get(key, ()) if name.lower().startswith(luid)]
        out[field] = int(sum(vals)) if vals else None
    return out


HIP_BIN_DIRS: list = []   # the engine's ROCm DLL folders (the config's lib_dirs): the server sets them for HIP


def parse_hipinfo_buses(text: str) -> dict:
    """{HIP device index: PCI bus number} from ROCm's hipInfo output (its "device#" and "pciBusID" lines)."""
    found, dev = {}, None
    for line in text.splitlines():
        key, _, val = line.strip().partition(":")
        if key.startswith("device#"):
            m = re.search(r"\d+", line)
            dev = int(m.group()) if m else None
        elif key.strip() == "pciBusID" and dev is not None and val.strip().isdigit():
            found[dev] = int(val.strip())
    return found


_HIP_BUSES = None


def _hip_buses():
    """{HIP device index: PCI bus} from the hipInfo of the ROCm the engine runs on (HIP_BIN_DIRS), every GPU visible:
    the numbering of the config's "gpu" and HIP_VISIBLE_DEVICES. {} without one. Asked once (once there is one)."""
    global _HIP_BUSES
    if _HIP_BUSES is None:
        exe = next((os.path.join(d, "hipInfo.exe") for d in HIP_BIN_DIRS
                    if os.path.isfile(os.path.join(d, "hipInfo.exe"))), None)
        if not exe:
            return {}
        env = {k: v for k, v in os.environ.items()
               if k not in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")}
        env["PATH"] = os.pathsep.join(HIP_BIN_DIRS + [env.get("PATH", "")])
        try:
            text = subprocess.run([exe], capture_output=True, text=True, timeout=60, env=env,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout or ""
        except (OSError, subprocess.SubprocessError):
            text = ""
        _HIP_BUSES = parse_hipinfo_buses(text)
    return _HIP_BUSES


def _adapter_bus(luid_high, luid_low):
    """The PCI bus number of the display adapter with this LUID (D3DKMTOpenAdapterFromLuid, then
    D3DKMTQueryAdapterInfo with KMTQAITYPE_ADAPTERADDRESS); None when it cannot be asked."""
    class Open(ctypes.Structure):                        # D3DKMT_OPENADAPTERFROMLUID
        _fields_ = [("LuidLow", ctypes.c_uint32), ("LuidHigh", ctypes.c_int32), ("hAdapter", ctypes.c_uint32)]

    class Query(ctypes.Structure):                       # D3DKMT_QUERYADAPTERINFO
        _fields_ = [("hAdapter", ctypes.c_uint32), ("Type", ctypes.c_int), ("pPrivateDriverData", ctypes.c_void_p),
                    ("PrivateDriverDataSize", ctypes.c_uint)]

    class Address(ctypes.Structure):                     # D3DKMT_ADAPTERADDRESS
        _fields_ = [("BusNumber", ctypes.c_uint), ("DeviceNumber", ctypes.c_uint), ("FunctionNumber", ctypes.c_uint)]

    try:
        gdi = ctypes.windll.gdi32
        o = Open(luid_low & 0xFFFFFFFF, ctypes.c_int32(luid_high).value, 0)
        if gdi.D3DKMTOpenAdapterFromLuid(ctypes.byref(o)) != 0:
            return None
        try:
            a = Address()
            q = Query(o.hAdapter, 6, ctypes.cast(ctypes.byref(a), ctypes.c_void_p), ctypes.sizeof(a))  # 6: ADAPTERADDRESS
            return a.BusNumber if gdi.D3DKMTQueryAdapterInfo(ctypes.byref(q)) == 0 else None
        finally:
            gdi.D3DKMTCloseAdapter(ctypes.byref(ctypes.c_uint32(o.hAdapter)))
    except (OSError, AttributeError, ValueError):
        return None


class _WinGpu:
    """An AMD card on Windows (the HIP backend), with _Amd's interface: the name and total memory from DXGI, the load
    and memory used from Windows' GPU performance counters (_Pdh). No temperature, power or PCIe link (Windows has no
    such counters for it). `index` is HIP's number (the config's "gpu", as HIP_VISIBLE_DEVICES takes it): the card is
    the AMD adapter on the PCI bus that hipInfo gives that number, as HIP's and DXGI's orders can differ (a card HIP
    does not run on - a gfx906 next to gfx1030 under ROCm 7 - is still a DXGI adapter); DXGI's order when hipInfo
    cannot be asked or Windows gives no AMD adapter's bus. Every failure leaves ok() False."""
    VENDOR_AMD = 0x1002

    def __init__(self, index=0, adapters=None, pdh=None, buses=None, bus_of=None):
        amd = [a for a in (_dxgi_adapters() if adapters is None else adapters) if a[1] == self.VENDOR_AMD]
        buses = (_hip_buses() if adapters is None else {}) if buses is None else buses
        # (the adapters' buses: when Windows gives none of them - a driver that refuses the address query - DXGI's
        #  order, as before, rather than no card at all)
        bus_of = bus_of or _adapter_bus
        on_bus = [(a, bus_of(a[3], a[4])) for a in amd] if buses else []
        if any(b is not None for _, b in on_bus):
            bus = buses.get(index)
            self.card = next((a for a, b in on_bus if bus is not None and b == bus), None)
        else:
            self.card = amd[index] if 0 <= index < len(amd) else None
        self.pdh = pdh if pdh is not None or self.card is None else _Pdh()
        self.luid = "luid_0x%08x_0x%08x" % (self.card[3], self.card[4]) if self.card else None

    def ok(self):
        return self.card is not None and self.pdh is not None and self.pdh.ok()

    def name(self):
        return (self.card[0] if self.card else "") or "AMD Radeon"

    def pci(self):
        return None

    def read(self):
        out = win_gpu_reading(self.pdh.values(), self.luid) if self.ok() else {}
        out["mem_total"] = self.card[2] if self.card and self.card[2] else None
        return out


WINDOWS = os.name == "nt"


class _WinIntelGpu(_WinGpu):
    """A discrete Intel Arc card on Windows (the Intel backend), with _Amd's interface: the name and total memory
    from DXGI, the load and memory used from Windows' GPU performance counters.  `index` is the setup's number among
    Windows' Intel adapters; the card is the Intel adapter with the most dedicated memory at or after it in DXGI's
    list of discrete ones (a processor's own Intel GPU has next to no dedicated memory).  No temperature or power."""
    VENDOR_INTEL = 0x8086
    DISCRETE_BYTES = 3 << 30

    def __init__(self, index=0, adapters=None, pdh=None):
        seen, cards = set(), []
        for a in (_dxgi_adapters() if adapters is None else adapters):
            if a[1] == self.VENDOR_INTEL and a[2] >= self.DISCRETE_BYTES and (a[3], a[4]) not in seen:
                seen.add((a[3], a[4]))
                cards.append(a)
        self.card = (cards[index] if 0 <= index < len(cards) else cards[0]) if cards else None
        self.pdh = pdh if pdh is not None or self.card is None else _Pdh()
        self.luid = "luid_0x%08x_0x%08x" % (self.card[3], self.card[4]) if self.card else None

    def name(self):
        return (self.card[0] if self.card else "") or "Intel Arc"


class _IntelDrm:
    """A discrete Intel Arc card on Linux (the kernel's DRM card, xe / i915): its name and memory size only - the
    kernel gives no plain file for the memory in use or the load.  Under WSL2 there is no card: ok() False."""
    FAMILIES = (((0x5690, 0x56BF), "Alchemist"), ((0xE200, 0xE22F), "Battlemage"))

    def __init__(self, index=0, drm="/sys/class/drm"):
        self.card = None
        found = []
        try:
            names = sorted(n for n in os.listdir(drm) if n.startswith("card") and n[4:].isdigit())
        except OSError:
            names = []
        for n in names:
            dev = os.path.join(drm, n, "device")
            try:
                with open(os.path.join(dev, "vendor")) as f:
                    if int(f.read().strip(), 16) != 0x8086:
                        continue
                with open(os.path.join(dev, "device")) as f:
                    did = int(f.read().strip(), 16)
                fam = next((name for (lo, hi), name in self.FAMILIES if lo <= did <= hi), None)
                if fam is None:
                    continue
                with open(os.path.join(dev, "resource")) as f:
                    lo, hi, _ = (int(x, 16) for x in f.read().splitlines()[2].split())
                found.append(("Intel Arc (%s, %04x)" % (fam, did), hi - lo + 1 if hi > lo else 0))
            except (OSError, ValueError, IndexError):
                continue
        if found:
            self.card = found[index] if 0 <= index < len(found) else found[0]

    def ok(self):
        return self.card is not None

    def name(self):
        return self.card[0] if self.card else "Intel Arc"

    def pci(self):
        return None

    def read(self):
        return {"mem_total": self.card[1] or None} if self.card else {}


def intel_card(index=0):
    """A discrete Intel Arc card's reader for the Intel backend: Windows' counters, on Linux the DRM card."""
    return _WinIntelGpu(index) if WINDOWS else _IntelDrm(index)


def amd_card(index=0):
    """An AMD card's reader for the HIP backend: the amdgpu sysfs files (Linux), else Windows' counters (_WinGpu)."""
    g = _Amd(index)
    return g if g.ok() or not WINDOWS else _WinGpu(index)


class _NvmlCard:
    """One NVIDIA card through the NVML reader process (_Reader), with _Amd's interface (gpu_reader)."""

    def __init__(self, index=0, reader=None):
        self.index, self.nv = index, reader or _reader()
        g = ((self.nv.call({"op": "info", "idx": [index]}) or {}).get("gpus") or [None])[0] or {}
        self._ok, self._pci, self._name = bool(g.get("ok")), g.get("pci"), g.get("name")

    def ok(self):
        return self._ok

    def pci(self):
        return self._pci

    def name(self):
        return self._name

    def _reading(self):
        r = ((self.nv.call({"op": "read", "idx": [self.index]}) or {}).get("gpus") or [None])[0]
        return r if isinstance(r, dict) else {}

    def read(self):
        return {k: v for k, v in self._reading().items() if k != "procs"}

    def procs(self):
        p = self._reading().get("procs")
        return None if p is None else {int(pid): b for pid, b in p}


def gpu_reader(index=0, amd=False):
    """The card's readings: NVML through the reader process (NVIDIA), or with the AMD/HIP backend the amdgpu sysfs
    files (Linux, plain file reads) or Windows' GPU counters (amd_card), read here."""
    return amd_card(index) if amd else _NvmlCard(index)


def free_vram_mib(index=0, amd=False):
    """Free VRAM of a card in MiB, or None when it cannot be read.  `amd`: an AMD card on the HIP backend, read from
    the sysfs files (see gpu_reader)."""
    g = gpu_reader(index, amd)
    if not g.ok():
        return None
    r = g.read()
    if r.get("mem_total") is None or r.get("mem_used") is None:
        return None
    return int((r["mem_total"] - r["mem_used"]) >> 20)


# the Monitor's readings of a card, as the reader gives them (mem: mem_used and mem_total; procs: the processes on it)
READINGS = ("util", "mem_used", "temp", "power", "power_limit", "pcie_gen", "pcie_gen_max", "pcie_width",
            "pcie_rx_mb", "pcie_tx_mb", "procs")


def readings_report(reader: _Reader | None = None) -> str:
    """--report: what the Monitor's NVML reader gives on every NVIDIA GPU here - a reader of its own (the server's
    may be running), each GPU's readings given or not, and any reading that failed or crashed the reader, with the
    error - so a report names the reading behind a reader that kept stopping."""
    r = reader or _Reader()
    r.quiet = True
    try:
        rep = r.call({"op": "probe"})
    finally:
        r._stop()
    lines = []
    if rep is None and not r.notes:
        return "no NVML here (no NVIDIA driver): nothing to read"
    for g in (rep or {}).get("gpus") or []:
        vals = g.get("values") or {}
        i = g.get("index")
        head = f"GPU {i} {g.get('name') or '?'}" + (f" ({g['pci']})" if g.get("pci") else "")
        if not g.get("ok"):
            lines.append(f"{head}: no NVML handle - not read")
            continue
        missing = [k for k in READINGS if vals.get(k) is None]
        failed = [f"{e.get('reading')} ({e.get('error')})" for e in r.errors if e.get("gpu") == i]
        lines.append(f"{head}: {len(READINGS) - len(missing)} of {len(READINGS)} readings given" +
                     (f"; not given: {', '.join(missing)}" if missing else "") +
                     (f"; FAILED: {'; '.join(failed)}" if failed else ""))
    lines += [f"{e.get('reading')}: {e.get('error')}" for e in r.errors if e.get("gpu") is None]
    lines += [n.replace("[maya] ", "") for n in r.notes if "a GPU reading failed" not in n]
    if r.skip:
        lines.append("left out by the reader (crashed or hung it): " + ", ".join(sorted(r.skip)))
    return "\n".join(lines) or "the reader gave no GPU"


# ------------------------------------------------------------------------------------------------ CPU / RAM
def _cpu_name():
    if os.name == "nt":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=5).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            pass
    elif os.path.exists("/proc/cpuinfo"):
        for line in open("/proc/cpuinfo", encoding="utf-8", errors="replace"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


# the hwmon chips that carry the CPU's own sensors (a board's Super I/O chip is not one: its "CPU" reading is a
# thermistor near the socket, not the die).  acpitz is only a fallback: an ACPI thermal zone is not always the CPU's.
# MAYA_CPU_SENSOR_ROOT can point at a host-provided sensor tree in a VM.  It may have class/hwmon and class/thermal,
# or the two folders directly beneath it; the normal /sys remains the fallback.  Values read from it are trusted.
CPU_SENSOR_ROOT = os.environ.get("MAYA_CPU_SENSOR_ROOT", "").strip()
CPU_TEMP_CHIPS = frozenset(("k10temp", "coretemp", "zenpower", "cpu_thermal", "soc_thermal"))
CPU_TEMP_FALLBACK = frozenset(("acpitz",))
# Intel's DTS and common ARM CPU thermal zones, used when no hwmon chip is present (x86_pkg_temp is typical on Xeons)
CPU_TEMP_THERMAL = frozenset(("x86_pkg_temp", "pkg_temp_thermal", "core_temp_thermal", "Package id 0",
                              "cpu_thermal", "cpu-thermal", "cpu0-thermal", "cpu-thermal-zone",
                              "cpu0-thermal-zone", "soc_thermal", "soc-thermal"))


def _cpu_sensor_dir(root, kind):
    """The sensor folder under a sysfs-like root, accepting both `<root>/class/<kind>` and `<root>/<kind>`."""
    for path in (os.path.join(root, "class", kind), os.path.join(root, kind)):
        if os.path.isdir(path):
            return path
    return None


def _cpu_temp_of(chips, found):
    vals = [found[c] for c in chips if c in found]
    return max(vals) if vals else None


def _cpu_temp_hwmon(root):
    """The CPU's temperature from an hwmon root (the hottest of its own chips), or None."""
    hwmon = _cpu_sensor_dir(root, "hwmon")
    if hwmon is None:
        return None
    try:
        dirs = sorted(os.listdir(hwmon))
    except OSError:
        return None
    found = {}
    for n in dirs:
        # (only a CPU chip's temperatures are read: the name is a plain attribute, while another chip's temperature -
        #  an NVMe drive's is a command to the drive - can take long in the kernel)
        for d in (os.path.join(hwmon, n), os.path.join(hwmon, n, "device")):   # (older kernels: in device/)
            try:
                with open(os.path.join(d, "name"), encoding="utf-8") as f:
                    chip = f.read().strip()
            except (OSError, TypeError):
                continue
            if chip not in CPU_TEMP_CHIPS and chip not in CPU_TEMP_FALLBACK:
                continue
            try:
                files = sorted(f for f in os.listdir(d) if f.startswith("temp") and f.endswith("_input"))
            except OSError:
                continue
            for name in files:
                try:
                    with open(os.path.join(d, name), encoding="utf-8") as f:
                        t = int(f.read().strip())
                except (OSError, ValueError, TypeError):
                    continue
                if t > 0:
                    found[chip] = max(found.get(chip, 0), t / 1000.0)
    best = _cpu_temp_of(CPU_TEMP_CHIPS, found)
    return best if best is not None else _cpu_temp_of(CPU_TEMP_FALLBACK, found)


def _cpu_temp_thermal(root):
    """The CPU's temperature from its kernel thermal zone (Intel's x86_pkg_temp DTS, common ARM CPU zones), or None."""
    zones = _cpu_sensor_dir(root, "thermal")
    if zones is None:
        return None
    try:
        names = sorted(os.listdir(zones))
    except OSError:
        return None
    best = None
    acpi = None                                         # (an ACPI zone: the board's, used when no CPU zone answers)
    for n in names:
        d = os.path.join(zones, n)
        try:
            with open(os.path.join(d, "type"), encoding="utf-8") as f:
                kind = f.read().strip()
            if kind not in CPU_TEMP_THERMAL and kind not in CPU_TEMP_FALLBACK:
                continue
            with open(os.path.join(d, "temp"), encoding="utf-8") as f:
                t = int(f.read().strip())
        except (OSError, TypeError, ValueError):
            continue
        if t <= 0:
            continue
        if kind in CPU_TEMP_THERMAL:
            best = t if best is None else max(best, t)
        else:
            acpi = t if acpi is None else max(acpi, t)
    best = best if best is not None else acpi
    return best / 1000.0 if best is not None else None


def cpu_temp(roots=None):
    """The CPU's temperature in °C: the hottest sensor of its own hwmon chip (k10temp / coretemp / zenpower), else its
    kernel thermal zone (x86_pkg_temp and common ARM CPU zones), else the board's ACPI zone, else psutil's sensors
    (only where there is no /sys to read: on Linux psutil reads the same files, and every other device's as well).  MAYA_CPU_SENSOR_ROOT puts another, host-provided or test sensor tree before /sys.  None when this
    machine does not report the CPU's temperature to user space (Windows, a server whose sensors only reach IPMI, or a
    kernel module such as coretemp that is not loaded)."""
    if roots is None:
        roots = [SYSFS]
        if CPU_SENSOR_ROOT and CPU_SENSOR_ROOT != SYSFS:
            roots.insert(0, CPU_SENSOR_ROOT)
    for root in roots:
        best = _cpu_temp_hwmon(root)
        if best is None:
            best = _cpu_temp_thermal(root)
        if best is not None:
            return best
    if any(_cpu_sensor_dir(root, kind) for root in roots for kind in ("hwmon", "thermal")):
        # sysfs is there and holds no CPU sensor: psutil reads these same folders - every other chip's temperature too,
        # each second, and a device's (an NVMe drive's: a command to the drive) can take long in the kernel, where the
        # process cannot end until it returns (on a CI runner with many samplers the server ended minutes after SIGTERM)
        return None
    try:
        import psutil
        sensors = psutil.sensors_temperatures()
    except (ImportError, OSError, AttributeError, RuntimeError):
        return None
    found = {}
    for chip, rows in sensors.items():
        vals = [s.current for s in rows if s.current and s.current > 0]
        if vals:
            found[chip] = max(vals)
    best = _cpu_temp_of(CPU_TEMP_CHIPS, found)
    return best if best is not None else _cpu_temp_of(CPU_TEMP_FALLBACK, found)


# The NVMe drives' temperatures: a drive's temperature is a command to the drive (its SMART health log), so the
# sampler reads it at most every NVME_EVERY_S seconds, not with the once-a-second readings - the notes above
# cpu_temp: reads queued up in the kernel once ended a server minutes after SIGTERM (v1.1.82's CI).  Windows reads
# WMI for the drives' names and the storage stack's IOCTL for their temperatures: the IOCTL's CreateFile on a
# physical drive is refused to a process that is not elevated - every SMART source on Windows is - so an ordinary
# user's Maya lists the drives without temperatures and the Monitor says "no NVMe sensor".
NVME_EVERY_S = 5.0
NVME_WIN_EVERY_S = 15.0
NVME_HWMON_CHIP = "nvme"     # (the hwmon chip the nvme driver registers; its temp1 is the drive's composite sensor)


def _nvme_temp_of(d):
    """A drive's temperature in °C from an hwmon folder: the hottest of its sensors (a drive's side sensors run
    hotter than its composite one, and the hot ones are what matters).  None when the folder has none."""
    temps = []
    try:
        files = sorted(f for f in os.listdir(d) if f.startswith("temp") and f.endswith("_input"))
    except OSError:
        return None
    for name in files:
        try:
            with open(os.path.join(d, name), encoding="utf-8") as f:
                t = int(f.read().strip())
        except (OSError, ValueError, TypeError):
            continue
        if t > 0:
            temps.append(t / 1000.0)
    return max(temps) if temps else None


def _nvme_hwmon_of(d):
    """The hwmon folders under a device folder (the nvme driver's are <dev>/hwmonN; older kernels: in device/)."""
    out = []
    for base in (d, os.path.join(d, "device")):
        try:
            names = sorted(os.listdir(base))
        except OSError:
            continue
        out = [os.path.join(base, n) for n in names
               if n.startswith("hwmon") and os.path.isdir(os.path.join(base, n))]
        if out:
            break
    return out


def _nvme_sysfs(root):
    """[(name, temp °C or None)] of a sysfs-like root's NVMe controllers (/class/nvme: each controller's hwmon
    temperature and the model file's name), or [] when the root has none."""
    nvme = _cpu_sensor_dir(root, "nvme")
    if nvme is None:
        return []
    try:
        ctrls = sorted(os.listdir(nvme))
    except OSError:
        return []
    out = []
    for c in ctrls:
        d = os.path.join(nvme, c)
        if not os.path.isdir(d):
            continue
        name = None
        try:
            with open(os.path.join(d, "model"), encoding="utf-8") as f:
                name = f.read().strip() or None
        except (OSError, TypeError):
            pass
        temp = None
        for h in _nvme_hwmon_of(d):
            temp = _nvme_temp_of(h)
            if temp is not None:
                break
        out.append((name or c, temp))
    return out


def _nvme_hwmon(root):
    """The fallback for a root whose /class/nvme has none (or no such folder): the hwmon chips named nvme, scanned
    as _cpu_temp_hwmon scans for the CPU's (only their names are read: their temperatures are commands to the
    drives, and a chip that is not an NVMe drive's is left alone)."""
    hwmon = _cpu_sensor_dir(root, "hwmon")
    if hwmon is None:
        return []
    try:
        dirs = sorted(os.listdir(hwmon))
    except OSError:
        return []
    out = []
    for n in dirs:
        for d in (os.path.join(hwmon, n), os.path.join(hwmon, n, "device")):   # (older kernels: in device/)
            try:
                with open(os.path.join(d, "name"), encoding="utf-8") as f:
                    chip = f.read().strip()
            except (OSError, TypeError):
                continue
            if chip == NVME_HWMON_CHIP:
                out.append((None, _nvme_temp_of(d)))
            break
    return out


def _nvme_wmi_disks():
    """[(PhysicalDrive number, name)] of this machine's NVMe disks, from WMI (Root\\Microsoft\\Windows\\Storage's
    MSFT_PhysicalDisk: BusType 17 is NVMe, and its DeviceId is the PhysicalDrive number - verified against
    Win32_DiskDrive's Index).  One PowerShell query, readable by any user; a query that fails, times out or answers
    nothing is []."""
    ps = shutil.which("powershell") or shutil.which("pwsh")
    if ps is None:
        return []
    script = ("try { [Console]::OutputEncoding=[Text.Encoding]::UTF8;"
              " Get-CimInstance -Namespace root\\Microsoft\\Windows\\Storage -ClassName MSFT_PhysicalDisk"
              " -ErrorAction Stop | Where-Object { $_.BusType -eq 17 } | ForEach-Object"
              " { '{0};{1}' -f $_.DeviceId, $_.FriendlyName } } catch { }")
    try:
        p = subprocess.run([ps, "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True,
                           text=True, timeout=10.0, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for line in (p.stdout or "").splitlines():
        num, _, name = line.partition(";")
        try:
            n = int(num.strip())
        except ValueError:
            continue
        out.append((n, name.strip() or None))
    return out


def _parse_temp_descriptor(raw):
    """(critical °C, warning °C, [(sensor index, temp °C or None)]) from a STORAGE_TEMPERATURE_DATA_DESCRIPTOR's
    bytes (winioctl.h: two DWORDs, two SHORTs, a WORD count, six reserved bytes, then 16-byte
    STORAGE_TEMPERATURE_INFOs - index 0 is the drive's composite sensor).  The sentinels the driver writes for
    "none" (-32768, -274) come back as None."""
    if len(raw) < 24:
        return None, None, []
    crit, warn = struct.unpack_from("<hh", raw, 8)
    count = struct.unpack_from("<H", raw, 12)[0]
    ok = lambda v: v if -100 < v < 200 else None   # noqa: E731 - (a reading outside that is a sentinel, not a temperature)
    infos = []
    for i in range(count):
        off = 24 + i * 16
        if off + 16 > len(raw):
            break
        idx, temp = struct.unpack_from("<Hh", raw, off)
        infos.append((idx, ok(temp)))
    return ok(crit), ok(warn), infos


def _nvme_ioctl_temp(n):
    """PhysicalDrive n's temperature in °C - the hottest of its sensors (a drive's side sensors run hotter than its
    composite one) - asked with IOCTL_STORAGE_QUERY_PROPERTY's StorageDeviceTemperatureProperty (0x2D1400;
    winioctl.h).  The CreateFileW on a physical drive is refused to a process that is not elevated - every SMART
    source on Windows is - so an ordinary user's Maya reads no temperatures.  None whenever the drive does not
    answer."""
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.restype = ctypes.c_void_p
        k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
        k32.DeviceIoControl.restype = ctypes.c_int
        k32.DeviceIoControl.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
                                        ctypes.c_void_p, ctypes.c_uint32,
                                        ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        h = k32.CreateFileW(f"\\\\.\\PhysicalDrive{n}", 0x80000000, 3, None, 3, 0, None)
        if not h or h == -1:
            return None
        try:
            class _Query(ctypes.Structure):        # (STORAGE_PROPERTY_QUERY: the property id, the query type, parameters)
                _fields_ = [("PropertyId", ctypes.c_uint32), ("QueryType", ctypes.c_uint32),
                            ("AdditionalParameters", ctypes.c_byte * 4)]
            q = _Query(52, 0, (ctypes.c_byte * 4)())   # (StorageDeviceTemperatureProperty, PropertyStandardQuery)
            buf = ctypes.create_string_buffer(2048)
            ret = ctypes.c_uint32()
            ok = k32.DeviceIoControl(h, 0x2D1400, ctypes.byref(q), ctypes.sizeof(q), buf, 2048,
                                     ctypes.byref(ret), None)
        finally:
            k32.CloseHandle(h)
        if not ok:
            return None
        _crit, _warn, infos = _parse_temp_descriptor(buf.raw[: ret.value])
        temps = [t for _i, t in infos if t is not None]
        return max(temps) if temps else None
    except Exception:  # noqa: BLE001 - a drive's temperature is never worth taking the server down
        return None


def _nvme_windows():
    """[(name, temp °C or None)] of this machine's NVMe drives: WMI says which disks are NVMe drives and what they
    are called (its reliability counters are empty on many machines - Samsung NVMe drives on the Microsoft driver
    expose nothing through them), and the storage stack's IOCTL has each one's temperature.  The IOCTL needs the
    process to be elevated, so an ordinary user's Maya lists the drives without temperatures and the Monitor says
    "no NVMe sensor".  Nothing here can raise."""
    return [(name, _nvme_ioctl_temp(n)) for n, name in _nvme_wmi_disks()]


def nvme_drives(roots=None):
    """[(name, temp °C or None)] of this machine's NVMe drives, hottest first: Linux reads the kernel's sysfs
    (/sys/class/nvme's controllers, else the hwmon chips named nvme); Windows asks WMI for the drives' names and the
    storage stack's IOCTL for their temperatures.  macOS and the rest read nothing ([]).  Never raises: a drive's
    temperature is never worth taking the server down."""
    try:
        if WINDOWS:
            out = _nvme_windows()
        else:
            if roots is None:
                roots = [SYSFS]
            out = []
            for root in roots:
                out = _nvme_sysfs(root) or _nvme_hwmon(root)
                if out:
                    break
        return sorted(out, key=lambda d: (d[1] is None, -(d[1] or 0.0)))
    except Exception:  # noqa: BLE001 - telemetry must never take the server down
        return []


class _CpuRamFallback:
    """CPU load and RAM without psutil."""

    def __init__(self):
        self.prev = self._times()

    def _times(self):
        if os.name == "nt":
            idle, kern, user = (ctypes.c_ulonglong() for _ in range(3))
            if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                return idle.value, kern.value + user.value           # kernel time includes idle
            return None
        try:
            f = [int(x) for x in open("/proc/stat").readline().split()[1:]]
            return f[3] + f[4], sum(f)
        except (OSError, ValueError):
            return None

    def cpu(self):
        cur = self._times()
        prev, self.prev = self.prev, cur
        if not cur or not prev or cur[1] == prev[1]:
            return None
        return max(0.0, min(100.0, 100.0 * (1 - (cur[0] - prev[0]) / (cur[1] - prev[1]))))

    @staticmethod
    def ram():
        if os.name == "nt":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullTotalPhys - m.ullAvailPhys, m.ullTotalPhys
            return None, None
        try:
            info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
            total = int(info["MemTotal"].split()[0]) * 1024
            avail = int(info["MemAvailable"].split()[0]) * 1024
            return total - avail, total
        except (OSError, KeyError, ValueError):
            return None, None


# ------------------------------------------------------------------------------------------------ the sampler
class Telemetry:
    def __init__(self, extra=None, gpu_index=0, gpu_indices=None, amd=False, reader: _Reader | None = None,
                 start=True, busy=None, intel=False):
        """`extra()` -> dict of more series to record each second (the server's tok/s).  `gpu_index`: the card the
        engine runs on, numbered as nvidia-smi and NVML number them (by PCI bus); `gpu_indices`: all of them when
        the model is split across several (issue #112) - the gpu_* readings are then their total (memory, power,
        PCIe traffic), mean (load) or hottest (temperature), and "gpus" has each card's own.  `amd`: the cards are
        AMD ones read from the sysfs files (the HIP backend); when False and NVML finds no card at all, AMD is
        tried anyway (auto-detection), so the Monitor works on a HIP setup that runs this file's older caller.
        `reader`: the NVML reader process (the server's own by default); `start`: sample in a thread of its own
        (else sample() only); `busy()` -> whether a request is running: while none is and nobody has read the numbers
        for WATCH_S, the sampler pauses IDLE_S between readings instead of 1 s (issue #685: every reading wakes the
        server and the NVML process - for numbers nobody looks at); a reader of the numbers (snapshot) or touch()
        returns it to once a second at once."""
        self.extra = extra
        self.busy = busy
        self.watched_at = time.monotonic()           # (starts watched: the first readings come at the usual pace)
        self._wake = threading.Event()
        self._stopped = threading.Event()
        self._slow = False
        self.lock = threading.Lock()
        self.now: dict = {}
        self.hist = collections.defaultdict(lambda: collections.deque(maxlen=HISTORY))
        idx = list(gpu_indices) if gpu_indices and len(gpu_indices) > 1 else [gpu_index]
        self.nv = None
        self.amd = None                              # [(index, _Amd / _WinGpu)]: AMD cards (sysfs / Windows counters)
        cards = []
        if intel:   # (the Intel backend: an Arc card, read as an AMD one is - no NVML asked)
            self.amd = [(i, intel_card(i)) for i in idx]
        elif amd:
            self.amd = [(i, amd_card(i)) for i in idx]
        else:
            self.nv = reader or _reader()
            info = self.nv.call({"op": "info", "idx": idx}) or {}
            cards = [g for g in info.get("gpus") or [] if g and g.get("ok")]
            if not cards:
                # auto-detect: NVML found no card at all - try the amdgpu sysfs (a HIP setup that does not say so)
                found = [(i, amd_card(i)) for i in idx]
                if any(g.ok() for _, g in found):
                    self.amd = found
        if self.amd is not None:
            self.amd = [(i, g) for i, g in self.amd if g.ok()]
            cards = [{"index": i, "pci": g.pci(), "name": g.name()} for i, g in self.amd]
        self.idx = [int(g["index"]) for g in cards]
        self.cards = [(int(g["index"]), g.get("pci"), g.get("name")) for g in cards]   # (the GPU map's)
        try:
            import psutil  # noqa: F401
            self.ps = sys.modules["psutil"]
        except ImportError:
            self.ps = None
        self.fallback = _CpuRamFallback()
        self.static = {
            "gpu_name": " + ".join(g.get("name") or "?" for g in cards) if cards else None,
            "gpu_count": len(cards) or 1,
            "gpu_backend": "intel" if intel else ("hip" if self.amd is not None else ("cuda" if cards else None)),
            "cpu_name": _cpu_name(),
            "cores": (self.ps.cpu_count(logical=False) if self.ps else None) or None,
            "threads": os.cpu_count(),
            "psutil": self.ps is not None,
        }
        self._disk_prev = None
        self._nvme_at = time.monotonic()      # (the drives' temperatures are read at most every few seconds: a
        self._nvme_every = NVME_WIN_EVERY_S if WINDOWS else NVME_EVERY_S   # drive's temperature is a command to it)
        self._nvme = []
        if start:
            threading.Thread(target=self._loop, daemon=True).start()

    def _disk(self):
        if not self.ps:
            return None, None
        try:
            c = self.ps.disk_io_counters()
        except (OSError, RuntimeError):
            return None, None
        t = time.time()
        prev, self._disk_prev = self._disk_prev, (t, c.read_bytes, c.write_bytes)
        if prev is None or t <= prev[0]:
            return None, None
        dt = t - prev[0]
        return (c.read_bytes - prev[1]) / dt / 2**20, (c.write_bytes - prev[2]) / dt / 2**20

    def _gpu_reads(self):
        """[(index, readings)] of the cards that answered (the reader's, or the sysfs files'; [] when nothing).  An AMD
        card's processes are not listed (procs None: amdgpu's fdinfo names them, in a layout not read here)."""
        if not self.idx:
            return []
        if self.amd is not None:
            return [(i, dict(g.read(), procs=None)) for i, g in self.amd]
        rep = self.nv.call({"op": "read", "idx": self.idx}) or {}
        return [(i, r) for i, r in zip(self.idx, rep.get("gpus") or []) if isinstance(r, dict)]

    def sample(self):
        s = {}
        reads = self._gpu_reads()
        if reads:
            g = {k: v for k, v in reads[0][1].items() if k != "procs"}
            if len(reads) > 1:
                def vals(k):
                    return [r[k] for _, r in reads if r.get(k) is not None]
                for k in ("mem_used", "mem_total", "power", "power_limit", "pcie_rx_mb", "pcie_tx_mb"):
                    v = vals(k)
                    g[k] = sum(v) if v else None
                u = vals("util")
                g["util"] = sum(u) / len(u) if u else None
                t = vals("temp")
                g["temp"] = max(t) if t else None
                # if GPU 0 is a built-in APU with no PCIe link, let the top-level PCIe summary show the first
                # discrete card's link (e.g. a Thunderbolt eGPU paired with a built-in APU)
                if g.get("integrated"):
                    ext = next((r for _, r in reads if not r.get("integrated")
                                and (r.get("pcie_gen_max") or r.get("pcie_gen"))), None)
                    if ext is not None:
                        for k in ("pcie_gen", "pcie_gen_max", "pcie_own_gen", "pcie_width", "pcie_path",
                                  "pcie_tb", "pcie_tb_gen"):
                            if k in ext:
                                g[k] = ext[k]
                            else:
                                g.pop(k, None)
                        g.pop("integrated", None)
                s["gpus"] = []
                for i, r in reads:
                    entry = {"index": i, "util": r.get("util"), "mem_used": r.get("mem_used"),
                             "mem_total": r.get("mem_total"), "temp": r.get("temp"), "power": r.get("power"),
                             "power_limit": r.get("power_limit"), "pcie_gen": r.get("pcie_gen"),
                             "pcie_gen_max": r.get("pcie_gen_max"), "pcie_width": r.get("pcie_width"),
                             "pcie_rx_mb": r.get("pcie_rx_mb")}
                    if r.get("pcie_tb"):
                        entry["pcie_tb"] = True
                        entry["pcie_tb_gen"] = r.get("pcie_tb_gen")
                    if r.get("integrated"):
                        entry["integrated"] = True
                    s["gpus"].append(entry)
            s.update({f"gpu_{k}": v for k, v in g.items()})
            # each card's memory and the processes holding it, for the Monitor's map of a GPU (serve/gpu_map.py)
            by = dict(reads)
            s["vram"] = [{"index": i, "pci": pci, "name": name, "used": by[i].get("mem_used"),
                          "total": by[i].get("mem_total"),
                          "procs": None if by[i].get("procs") is None else {int(p): b for p, b in by[i]["procs"]}}
                         for i, pci, name in self.cards if i in by]
        if self.ps:
            try:
                s["cpu"] = self.ps.cpu_percent(interval=None)
                vm = self.ps.virtual_memory()
                s["ram_used"], s["ram_total"] = vm.total - vm.available, vm.total
            except (OSError, RuntimeError):
                pass
        else:
            s["cpu"] = self.fallback.cpu()
            s["ram_used"], s["ram_total"] = self.fallback.ram()
        s["disk_read_mb"], s["disk_write_mb"] = self._disk()
        s["cpu_temp"] = cpu_temp()
        now = time.monotonic()
        if now - self._nvme_at >= self._nvme_every:
            self._nvme_at = now
            self._nvme = nvme_drives()
        hot = next(((n, t) for n, t in self._nvme if t is not None), None)
        s["nvme_temp"] = hot[1] if hot else None
        s["nvme_name"] = hot[0] if hot else None
        s["nvme_count"] = len(self._nvme) or None
        if self.extra:
            try:
                s.update(self.extra())
            except Exception:  # noqa: BLE001 - telemetry must never take the server down
                pass
        return s

    def touch(self) -> None:
        """Someone looks at the numbers, or a request starts: back to once a second, now."""
        self.watched_at = time.monotonic()
        if self._slow:
            self._wake.set()

    def stop(self) -> None:
        """The sampler thread ends (its server stopped): no more readings."""
        self._stopped.set()
        self._wake.set()

    def pause(self) -> float:
        """The seconds to the next reading."""
        quiet = self.busy is not None and time.monotonic() - self.watched_at > WATCH_S
        try:
            return IDLE_S if quiet and not self.busy() else 1.0
        except Exception:  # noqa: BLE001 - not known: the usual pace
            return 1.0

    def _loop(self):
        last = time.monotonic()
        while not self._stopped.is_set():
            try:
                s = self.sample()
            except Exception:  # noqa: BLE001 - a reading that fails is empty this second; the sampler goes on
                s = {}
            now = time.monotonic()
            # (a reading after a long pause stands for each of its seconds: the series stay a second apart)
            held = max(1, min(int(IDLE_S) + 1, int(round(now - last))))
            last = now
            with self.lock:
                self.now = s
                for k in ("gpu_util", "gpu_mem_used", "gpu_temp", "gpu_power", "gpu_pcie_rx_mb", "cpu", "cpu_temp",
                          "nvme_temp", "ram_used", "disk_read_mb", "tok_s", "prefill_tok_s_mean"):
                    v = s.get(k)
                    for _ in range(held):
                        self.hist[k].append(round(v, 2) if isinstance(v, float) else v)
            wait = self.pause()
            self._slow = wait > 1.0
            if self._slow:
                self._wake.wait(wait)
                self._wake.clear()
                self._slow = False
            else:
                self._stopped.wait(wait)

    def snapshot(self):
        self.touch()                                 # (somebody reads the numbers)
        with self.lock:
            return {"now": dict(self.now), "history": {k: list(v) for k, v in self.hist.items()},
                    "static": dict(self.static)}


if __name__ == "__main__" and sys.argv[1:2] == ["--nvml-child"]:
    _child_main(sys.argv[2:])
