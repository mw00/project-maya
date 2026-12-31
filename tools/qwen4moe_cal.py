# SPDX-License-Identifier: Apache-2.0
# Project Maya - qwen4moe
"""The calibration store, from Python's side (maya-core/q4_cal.h, docs/QWEN4MOE_PLAN.md 3A).

One text file a model quant, beside the model (<model folder>/maya-qwen4moe/qwen4moe-calibration[-<quant>].txt), one
record a line. A line is a kind and then key=value fields; the key is what a record was measured for - this PC
(host=), the engine version, the model file (name:bytes) and the backend - and a record whose key is not this one is
stale. The engine reads and writes the same file (threads, prompt chunk, the drafting choice); the setup reads it to
pass what this PC measured into the config (tools/qwen4moe_setup.py), and tools/calibrate_qwen4moe.py measures and
writes it. The expert profile a backend learns at run time goes beside it (profile_path).

    KEY = cal.host_key()                       # 16 hex digits: this PC, as the engine computes them
    cal.find(path, "run", model_key, "cpu", engine)          # one record, or None
    cal.put(path, "run", {"model": ..., "cpu_threads": "8"})  # atomic replace of the same key

Nothing here is machine-specific: the host key is read from /proc on Linux and from the registry and
GlobalMemoryStatusEx on Windows (the engine reads the same two calls, so the two agree); it is "unknown" where neither
says. Only the standard library is imported.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

DIR_NAME = "maya-qwen4moe"                 # in the model folder (tools/qwen4moe_setup.py DIR)
CAL_NAME = "qwen4moe-calibration.txt"      # a GGUF of the user's own; one file a quant, -<quant>.txt
PROFILE_NAME = "expert-profile.bin"        # the expert profile a backend learns, beside the store

KEY_FIELDS = ("model", "backend", "engine", "host")
KIND_RUN = "run"
KIND_DRAFTING = "drafting"


# ----------------------------------------------------------------------------------------------- the PC's part of the key
def slug(text: str) -> str:
    """A field of the key: no space, tab, '=' or '|' (each would end the field or split the host's parts)."""
    return re.sub(r"[ \t=|]", "_", str(text))


def cpu_name(proc_cpuinfo: Path = Path("/proc/cpuinfo")) -> str:
    """The CPU's model name (the first), else busybox's Hardware line; on Windows the registry's
    ProcessorNameString; else "unknown" - as q4_cal.cpp reads it, so the two keys agree."""
    try:
        text = proc_cpuinfo.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return windows_cpu_name()
    hardware = None
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key, value = key.strip(), value.strip()
        if key == "model name" and value:
            return value
        if key == "Hardware" and hardware is None and value:
            hardware = value
    return hardware or "unknown"


def windows_cpu_name() -> str:
    """Windows: `HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0`'s ProcessorNameString (what q4_cal.cpp reads);
    "unknown" on a system without it."""
    if os.name != "nt":
        return "unknown"
    try:
        import winreg  # noqa: PLC0415  (Windows only: the module is not there elsewhere)

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0])
        return name.strip(" \t\r") or "unknown"
    except (ImportError, OSError):
        return "unknown"


def ram_gib(meminfo: Path = Path("/proc/meminfo")) -> str:
    """MemTotal in whole GiB, as text; on Windows GlobalMemoryStatusEx's total physical memory; "unknown" where the
    system does not say."""
    try:
        text = meminfo.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return windows_ram_gib()
    for line in text.splitlines():
        if not line.startswith("MemTotal:"):
            continue
        try:
            kb = int(line.split(":", 1)[1].split()[0])
        except (IndexError, ValueError):
            break
        if kb > 0:
            return str(kb // (1024 * 1024))
        break
    return "unknown"


def windows_ram_gib() -> str:
    """Windows: GlobalMemoryStatusEx's ullTotalPhys in whole GiB (the number q4_cal.cpp reads); "unknown" elsewhere."""
    if os.name != "nt":
        return "unknown"
    try:
        import ctypes  # noqa: PLC0415  (Windows only)

        # the fields up to ullTotalPhys, then the rest of MEMORYSTATUSEX as padding: the call writes all 64 bytes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("rest", ctypes.c_ulonglong * 6)]

        ms = MemoryStatus()
        ms.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)) and ms.ullTotalPhys > 0:
            return str(ms.ullTotalPhys // (1024 ** 3))
    except (AttributeError, ImportError, OSError, ValueError):
        pass
    return "unknown"


def host_text(gpu: str = "", driver: str = "") -> str:
    """`cpu=<cpu> ram=<n>GiB gpu=<gpu> driver=<driver>`: the text the host key hashes and a log line shows."""
    return (f"cpu={slug(cpu_name())} ram={slug(ram_gib())}GiB "
            f"gpu={slug(gpu or 'none')} driver={slug(driver or 'none')}")


def host_key(gpu: str = "", driver: str = "") -> str:
    """FNV-1a-64 of host_text, 16 lowercase hex digits - the same key the engine computes (q4_cal.cpp).

    gpu and driver are a GPU backend's devices and driver version; the CPU path passes neither ("none"). Until a GPU
    backend passes them (the hook in q4_cal.h), the CPU's key is the one every backend on this PC matches.
    """
    return fnv1a(host_text(gpu, driver))


def fnv1a(text: str) -> str:
    h = 0xCBF29CE484222325
    for byte in str(text).encode("utf-8"):
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def model_key(path) -> str:
    """A model file's part of the key: `name.gguf:<bytes>` with ' ', '=' and '|' as '_' (q4_cal.cpp's cal_model_key).
    A model named by its folder (FITQ: the folder holds one *.fitq file) is keyed on that file."""
    p = Path(path)
    try:
        if p.is_dir():
            found = [f for f in p.iterdir() if f.suffix == ".fitq" and f.is_file()]
            if len(found) == 1:
                p = found[0]
        size = p.stat().st_size if p.is_file() else 0
    except OSError:
        size = 0
    return f"{slug(p.name)}:{int(size)}"


# ----------------------------------------------------------------------------------------------- the file
def store_path(model_dir, key=None) -> Path:
    """Where a config's measurements are kept: <model folder>/maya-qwen4moe/, one file a quant."""
    k = str(key or "").lower()
    name = CAL_NAME if not k else CAL_NAME.replace(".txt", f"-{k}.txt")
    return Path(model_dir) / DIR_NAME / name


def profile_path(cal_file) -> Path:
    """The expert profile a backend learns for this store: beside it, one file a store, so removing a calibration
    removes what was learned for it and not what another quant's store learned (`expert-profile.bin` for the store of
    a GGUF of the user's own, `expert-profile-<quant>.bin` for a quant's)."""
    p = Path(cal_file)
    base = Path(CAL_NAME).stem                                   # (qwen4moe-calibration)
    quant = p.stem[len(base) + 1:] if p.stem.startswith(base + "-") else ""
    return p.with_name(f"expert-profile-{quant}.bin" if quant else PROFILE_NAME)


def parse_line(line: str):
    """(kind, {field: value}) for a record line; None for a comment, an empty line or a damaged one."""
    words = line.split()
    if not words or words[0].startswith("#"):
        return None
    kind, fields = words[0], {}
    for word in words[1:]:
        if "=" not in word:
            return None
        name, value = word.split("=", 1)
        if not name:
            return None
        fields[name] = value
    return kind, fields


def lines(path) -> list[str]:
    """The store's lines (the file's text); [] when it is not there. A '\\r' before the newline is not part of a line."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out = text.split("\n")
    if out and out[-1] == "":
        out.pop()
    return [line[:-1] if line.endswith("\r") else line for line in out]


def find(path, kind: str, model: str, backend: str, engine: str, host: str | None = None) -> dict | None:
    """The last record of `kind` for this model, backend, engine and PC (`host` defaults to this PC's key)."""
    want = {"model": model, "backend": backend, "engine": engine, "host": host_key() if host is None else host}
    found = None
    for line in lines(path):
        parsed = parse_line(line)
        if parsed is None or parsed[0] != kind:
            continue
        fields = parsed[1]
        if all(fields.get(k) == v for k, v in want.items()):
            found = fields           # (the last one wins, as the engine reads it)
    return found


def put(path, kind: str, fields: dict, host: str | None = None) -> Path:
    """Adds or replaces the record with this key; every other line stays, in order. The write is atomic (a temporary
    file beside it, os.replace). Creates the folder. Returns the path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    key = {k: str(fields.get(k, "")) for k in KEY_FIELDS[:3]}
    if not kind or not all(key.values()):
        raise ValueError("a record needs a kind, model=, backend= and engine=")
    key["host"] = host_key() if host is None else host
    keep = []
    for line in lines(p):
        parsed = parse_line(line)
        if parsed is not None and parsed[0] == kind and all(parsed[1].get(k) == v for k, v in key.items()):
            continue                  # replaced
        keep.append(line)
    rec = [kind] + [f"{k}={key[k]}" for k in KEY_FIELDS]
    rec += [f"{k}={slug(v)}" for k, v in fields.items() if k not in KEY_FIELDS and "=" not in str(k)]
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            for line in keep:
                f.write(line + "\n")
            f.write(" ".join(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return p


def clear(path) -> bool:
    """Removes the store and what a backend learned for it (profile_path; the user asked to measure again); False when
    there was neither."""
    p = Path(path)
    gone = False
    for f in (p, profile_path(p)):
        try:
            f.unlink()
            gone = True
        except FileNotFoundError:
            pass
    return gone
