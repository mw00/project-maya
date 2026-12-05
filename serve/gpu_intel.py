"""A discrete Intel card on Linux (the xe or the i915 driver) as the kernel's files show it: the memory its processes
hold, the time its engines give them, its temperature and power, and the link the card gets to the host."""
from __future__ import annotations

import os
import time
from typing import Any

PRODUCTS = {0xE211: "Pro B60", 0xE212: "Pro B60"}
TEMP_LABELS = ("GPU Core", "pkg", "core", "Package id 0")
GENS = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}


def product(device_id: int, family: str) -> str:
    return "Intel Arc " + PRODUCTS[device_id] if device_id in PRODUCTS else "Intel " + family


def _text(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except (OSError, TypeError, ValueError):
        return None


def _int(path):
    try:
        with open(path, encoding="utf-8") as f:
            return int(f.read().strip())
    except (OSError, ValueError, TypeError):
        return None


def _bdf(s) -> bool:
    return (len(s) == 12 and s[4] == ":" and s[7] == ":" and s[10] == "." and s[11] in "01234567"
            and all(c in "0123456789abcdef" for c in s[0:4] + s[5:7] + s[8:10]))


def _hops(dev) -> list[str]:
    out, prefix = [], []
    for part in os.path.realpath(dev or "").split("/"):
        prefix.append(part)
        if _bdf(part):
            out.append("/".join(prefix))
    return out


def pci_of(dev) -> str | None:
    hops = _hops(dev)
    return hops[-1].rsplit("/", 1)[-1][:10] if hops else None


def _gen(text) -> int | None:
    try:
        return GENS[float(str(text).split()[0])]
    except (ValueError, TypeError, IndexError, KeyError):
        return None


def link(dev) -> dict[str, int | str | None]:
    """The link the card gets to the host: the slowest and the narrowest of the hops from the root port to the card's
    own upstream port, each by what it can do (max_link_speed / max_link_width), so a power-saving downgrade cannot
    make it read low.  Below the card's upstream port sits what is the card's own (an Arc Pro B60 has a switch), not
    the host's link; a port with a `slot` file marks where the card begins.  `pcie_own_gen` is the card's upstream
    port's capability.  The bottleneck is claimed only when every hop could be read (pcie_path says how many were):
    else the card's upstream port's negotiated link stands."""
    hops = _hops(dev)
    if len(hops) < 2:
        return {}
    slot = next((k for k in range(len(hops) - 2, -1, -1) if os.path.exists(hops[k] + "/slot")), 0)
    host = hops[:slot + 2]
    gens = [_gen(_text(os.path.join(d, "max_link_speed"))) for d in host]
    widths = [_int(os.path.join(d, "max_link_width")) for d in host]
    read = sum(g is not None or w is not None for g, w in zip(gens, widths))
    own = host[-1]
    if read == len(host):
        gen, width = min((g for g in gens if g), default=None), min((w for w in widths if w), default=None)
    else:
        gen, width = _gen(_text(os.path.join(own, "current_link_speed"))), _int(os.path.join(own, "current_link_width"))
    return {"pcie_gen": gen, "pcie_gen_max": gen, "pcie_own_gen": gens[-1], "pcie_width": width,
            "pcie_path": "%d/%d" % (read, len(host))}


def hwmon_dir(dev) -> str | None:
    try:
        hw = sorted(os.listdir(os.path.join(dev, "hwmon")))
    except (OSError, TypeError):
        return None
    return os.path.join(dev, "hwmon", hw[0]) if hw else None


def temperature(hw) -> float | None:
    """The card's temperature in degrees from its hwmon folder: the core's or the package's sensor by its label, else
    the first; None without one."""
    try:
        names = sorted(n for n in os.listdir(hw) if n.startswith("temp") and n.endswith("_input"))
    except (OSError, TypeError):
        return None
    labels = {n: _text(os.path.join(hw, n[:-6] + "_label")) for n in names}
    name = next((n for want in TEMP_LABELS for n, label in labels.items() if label == want),
                names[0] if names else None)
    t = _int(os.path.join(hw, name)) if name else None
    return t / 1000.0 if t is not None else None


def energy(hw):
    """The card's energy counter in microjoules from its hwmon folder (the input labelled "card", else the first), or
    None."""
    try:
        names = sorted(n for n in os.listdir(hw) if n.startswith("energy") and n.endswith("_input"))
    except (OSError, TypeError):
        return None
    if not names:
        return None
    card = [n for n in names if _text(os.path.join(hw, n[:-6] + "_label")) == "card"]
    return _int(os.path.join(hw, (card or names)[0]))


def scan(proc="/proc") -> dict[str, dict[str, Any]]:
    """{PCI address: {"vram": bytes, "cycles": {engine: ns}, "total": {engine: ns}}}: what the processes hold on the
    cards, from their open DRM file descriptors (/proc/<pid>/fdinfo/<fd>: drm-pdev, drm-total-vram*, drm-cycles-
    <engine> and drm-total-cycles-<engine>, xe's and i915's lines)."""
    out: dict[str, dict[str, Any]] = {}
    try:
        pids = [p for p in os.listdir(proc) if p.isdigit()]
    except OSError:
        return out
    for pid in pids:
        fds = os.path.join(proc, pid, "fd")
        try:
            names = os.listdir(fds)
        except OSError:
            continue
        for fd in names:
            try:
                if not os.readlink(os.path.join(fds, fd)).startswith("/dev/dri/"):
                    continue
                with open(os.path.join(proc, pid, "fdinfo", fd), encoding="utf-8") as f:
                    lines = f.read().splitlines()
            except OSError:
                continue
            row = None
            for line in lines:
                k, _, v = line.partition(":")
                parts = v.split()
                if k == "drm-pdev":
                    row = out.setdefault(parts[0][:10], {"vram": 0, "cycles": {}, "total": {}}) if parts else None
                    continue
                if row is None or not parts or not parts[0].isdigit():
                    continue
                n = int(parts[0])
                if k.startswith("drm-total-vram"):
                    row["vram"] += n << 10
                elif k.startswith("drm-total-cycles-"):
                    row["total"][k[17:].rstrip("0123456789")] = n
                elif k.startswith("drm-cycles-"):
                    engine = k[11:].rstrip("0123456789")
                    row["cycles"][engine] = row["cycles"].get(engine, 0) + n
    return out


class Live:
    """The card's readings that need the one before them: the engines' time and the power by difference, beside the
    memory the processes hold, the temperature and the link."""

    def __init__(self, dev: str, proc: str = "/proc"):
        self.dev, self.proc = dev, proc
        self.hw = hwmon_dir(dev)
        self.pci = pci_of(dev)
        self.prev: tuple[float, dict[str, int], dict[str, int], int | None] | None = None

    def read(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(link(self.dev))
        row = scan(self.proc).get(self.pci or "")
        if row:
            out["mem_used"] = row["vram"]
        now, e = time.time(), energy(self.hw)
        p = self.prev
        if row and p and p[1] and now > p[0]:
            share = {}
            for engine, cycles in row["cycles"].items():
                total = row["total"].get(engine, 0) - p[2].get(engine, 0)
                if engine in p[1] and total > 0:
                    share[engine] = (cycles - p[1][engine]) / total
            compute = [s for engine, s in share.items() if engine != "bcs"]
            out["util"] = round(100 * min(1.0, max(compute))) if compute else None
            out["copy_busy"] = round(100 * min(1.0, share["bcs"]), 1) if "bcs" in share else None
            if e is not None and p[3] is not None and e >= p[3]:
                out["power"] = (e - p[3]) / 1e6 / (now - p[0])
        if self.hw:
            out["temp"] = temperature(self.hw)
            cap = _int(os.path.join(self.hw, "power1_cap"))
            out["power_limit"] = cap / 1e6 if cap is not None else None
        self.prev = (now, row["cycles"] if row else {}, row["total"] if row else {}, e)
        return out
