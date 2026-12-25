"""serve/gpu_limits.py - the power and temperature limits an NVIDIA card's driver accepts, read and set through
nvidia-smi (Settings > GPU limits' sliders).  nvidia-smi ships with every NVIDIA driver (Windows and Linux), so one
code path covers both: the readings are the driver's own (power.limit and its min/max/default; the supported GPU
target temperature range, which many cards do not have), and a set is `nvidia-smi -i <n> -pl <watts>` or
`-gtt <celsius>` - which needs the server's own rights (root on Linux; an elevated process or a service on Windows:
a plain user's nvidia-smi is refused, and its refusal is passed on as the error).  Nothing here raises for a card
that cannot answer: a missing nvidia-smi, no NVIDIA card, or a driver without one of the limits is an empty answer
or None for the page to hide."""
from __future__ import annotations

import re
import shutil
import subprocess

SMI_TIMEOUT = 10.0     # (a set or a query that takes longer than this is a failure: the sliders are human-paced)


def _run(args, timeout=SMI_TIMEOUT):
    """nvidia-smi's output (stdout and stderr joined) and its return code, or (None, None) when it cannot run."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None, None
    try:
        p = subprocess.run([smi] + [str(a) for a in args], capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None, None
    return ((p.stdout or "") + "\n" + (p.stderr or "")).strip(), p.returncode


def _num(text):
    """The number in nvidia-smi's output ("390.00", "65 C", "N/A"), or None."""
    m = re.search(r"-?\d+(?:\.\d+)?", text or "")
    return float(m.group()) if m else None


def _query(fields):
    """--query-gpu's rows as {field: text}, or [] (no nvidia-smi, no NVIDIA card, a failure)."""
    out, rc = _run(["--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"])
    if out is None or rc:
        return []
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == len(fields):
            rows.append(dict(zip(fields, parts)))
    return rows


def _temp_range(index):
    """The GPU target temperature a card's driver accepts ({"min_c", "max_c", "current_c"}), or None when it does
    not support one (nvidia-smi answers N/A on many cards - the page then hides the temperature slider)."""
    out, rc = _run(["-i", index, "-q", "-d", "TEMPERATURE,SUPPORTED_GPU_TARGET_TEMP"])
    if out is None or rc:
        return None
    lo = hi = cur = None
    for line in out.splitlines():
        k, _, v = line.partition(":")
        k = k.strip()
        if k == "Min":
            lo = _num(v)
        elif k == "Max":
            hi = _num(v)
        elif k == "GPU Target Temperature Specification":
            cur = _num(v)
    return {"min_c": lo, "max_c": hi, "current_c": cur} if lo is not None and hi is not None and hi > lo else None


def limits():
    """What Settings > GPU limits needs, per NVIDIA card: {"gpus": [{"index", "name", "power": {...} or None,
    "temp": {...} or None}], "nvidia": bool}.  A card whose driver reports no power range has "power": None; one
    without a supported target temperature range has "temp": None."""
    rows = _query(["index", "name", "power.limit", "power.min_limit", "power.max_limit", "power.default_limit"])
    if not rows:
        return {"gpus": [], "nvidia": False}
    gpus = []
    for r in rows:
        try:
            i = int(_num(r["index"]) or 0)
        except (TypeError, ValueError):
            continue
        power = {"current_w": _num(r["power.limit"]), "min_w": _num(r["power.min_limit"]),
                 "max_w": _num(r["power.max_limit"]), "default_w": _num(r["power.default_limit"])}
        if power["min_w"] is None or power["max_w"] is None or power["max_w"] <= power["min_w"]:
            power = None
        gpus.append({"index": i, "name": (r["name"] or "").strip() or None, "power": power, "temp": _temp_range(i)})
    return {"gpus": gpus, "nvidia": True}


def _set(index, flag, value):
    """One nvidia-smi set: the error string for the page, or None when the card took it."""
    out, rc = _run(["-i", index, flag, value])
    if rc == 0:
        # (-gtt on a card without the feature exits 0 with "not supported ... treating as warning and moving on":
        # the warning is the answer, not a success - measured on an RTX 5090, driver 621.47)
        if "not supported" in (out or "").lower():
            return f"the driver does not support {flag} on this card"
        return None
    text = (out or "").strip()
    if "permission" in text.lower():
        return ("nvidia-smi refused: run Maya elevated (as root on Linux, as administrator or a service on "
                "Windows) to set the card's limits")
    return text or f"nvidia-smi exited with {rc}"


def set_power(index, watts):
    """Set a card's power management limit in watts, validated against the driver's own range first (a value
    outside it - or a card whose range is not readable - is a ValueError, the page's 400)."""
    w = float(watts)
    rows = _query(["index", "power.min_limit", "power.max_limit"])
    row = None
    for r in rows:                                   # (index 0 is a number, not a falsy no-index)
        v = _num(r.get("index"))
        if v is not None and int(v) == index:
            row = r
            break
    lo, hi = (_num(row["power.min_limit"]), _num(row["power.max_limit"])) if row else (None, None)
    if lo is None or hi is None or hi <= lo:
        raise ValueError("the card's power limit range is not readable")
    if not lo <= w <= hi:
        raise ValueError(f"the power limit must be between {lo:g} and {hi:g} W")
    return _set(index, "-pl", f"{w:g}")


def set_temp(index, celsius):
    """Set a card's GPU target temperature in degrees Celsius, validated against the range its driver supports."""
    c = float(celsius)
    tp = _temp_range(index)
    if tp is None:
        raise ValueError("this card's driver does not support a GPU target temperature")
    lo, hi = tp["min_c"], tp["max_c"]
    if not lo <= c <= hi:
        raise ValueError(f"the GPU target temperature must be between {lo:g} and {hi:g} °C")
    return _set(index, "-gtt", f"{c:g}")


def apply(req):
    """POST /api/gpu/limits' body: {"index"?: n, "power_limit_w"?: w, "temp_limit_c"?: c}.  Each limit given is
    set - on `index`, or the first card when it is not - and the answer is the fresh limits() for the page to
    re-sync its sliders with.  A value outside a card's range (or a refused set) is a ValueError."""
    if not isinstance(req, dict):
        raise ValueError("a JSON object was expected")
    gpus = limits().get("gpus") or []
    if not gpus:
        raise ValueError("no NVIDIA card with readable limits was found")
    index = req.get("index")
    if index is None:
        index = gpus[0]["index"]
    try:
        index = int(index)
    except (TypeError, ValueError):
        raise ValueError("index must be a number") from None
    if not any(g["index"] == index for g in gpus):
        raise ValueError(f"there is no card {index}")
    err = None
    if req.get("power_limit_w") is not None:
        err = set_power(index, req["power_limit_w"])
    if err is None and req.get("temp_limit_c") is not None:
        err = set_temp(index, req["temp_limit_c"])
    if err:
        raise ValueError(err)
    return limits()