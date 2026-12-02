"""Hy4-Flash with an AMD GPU beside the card it runs on (Linux): both GPUs as one model ("mixed_gpus": true).

The config's own card leads as always - every layer, the caches, the head, the drafts and the routed experts its
VRAM holds, in its own build of maya-hy4 (an NVIDIA card's CUDA build, or a Radeon card's HIP build).  A second
maya-hy4, the HIP build, is the helper on the AMD GPU beside it (the lead starts it: HY4_LINK_EXE): it holds the
routed experts its memory takes - a Ryzen AI Max's unified memory all of them, a Radeon card what its VRAM holds -
and computes the ones the lead's VRAM does not hold, which the CPU computed before.  src/hy4/hy4_link.hpp has the
engine's side.

A config's "mixed_gpus": true - both GPUs; false - the card alone, as before; not set - the card alone until the
setup's measurement (maya.py's link_calibration: reading and writing, both ways, on this PC) writes true or false, so
it is on only where it measured faster.  `--mixed-gpus on|off` sets it.  "mixed_gpu": the helper's GPU as HIP numbers
it (./maya.sh --backend hip --check; not set: the first AMD GPU that is not the config's own, a unified-memory one
first); "mixed_exe": the helper's program (not set: build-hip/maya-hy4 beside the config's build).  A start that
cannot use both (no helper build, no such GPU) runs on the card alone and says why; a helper that fails later leaves
the engine on its CPU lane, said in its log.  Configs without the key, and every other PC, start exactly as before.

Answers on both GPUs differ from the card alone in the last bits (the helper's GPU rounds as the lead's GPU does,
the CPU lane its own way), and repeat from run to run."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

UNIFIED = ("gfx1150", "gfx1151")   # APUs whose GPU memory is the system's RAM (Strix Point / Strix Halo, Gorgon Halo)


def is_hy4(cfg: dict) -> bool:
    """A Hy4-Flash config (maya-hy4 and its --pack)."""
    name = Path(str(cfg.get("exe") or "")).name
    return name.startswith("maya-hy4") and "--pack" in (cfg.get("args") or [])[:-1]


def linux() -> bool:
    return os.name != "nt" and sys.platform.startswith("linux")


def helper_exe(cfg: dict) -> Path:
    """The helper's program: "mixed_exe", else the HIP build of maya-hy4 beside the config's own build folder (the
    config's own program when that is the HIP build)."""
    if cfg.get("mixed_exe"):
        return Path(cfg["mixed_exe"])
    return Path(cfg["exe"]).resolve().parent.parent / "build-hip" / "maya-hy4"


def helper_libs(cfg: dict) -> list[str]:
    """The folders of the helper's GPU runtime: the HIP build's own record (MAYA-BUILD.json's lib_dirs - its ROCm)."""
    try:
        meta = json.loads((helper_exe(cfg).parent / "MAYA-BUILD.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [str(d) for d in meta.get("lib_dirs") or []]


def amd_gpus() -> list[dict]:
    """The AMD GPUs as HIP numbers them (the kernel's KFD topology, read by the setup's own reader; none: [])."""
    try:
        import setup   # (the installer's module beside maya.py: nothing runs on import)
        return list(setup.amd_gpus())
    except Exception:  # noqa: BLE001 - no reader, no KFD: none
        return []


def helper_gpu(cfg: dict, found: list | None = None) -> dict | None:
    """The AMD GPU that helps: "mixed_gpu" (its HIP number) where the config names one, else the first that is not the
    config's own card - a unified-memory one before a Radeon card, a card of more VRAM before one of less."""
    found = amd_gpus() if found is None else found
    own = set(cfg.get("gpu") or []) if cfg.get("backend") == "hip" else set()
    cand = [g for g in found if g.get("index") not in own]
    want = cfg.get("mixed_gpu")
    if want is not None:
        return next((g for g in cand if g.get("index") == want), None)
    cand.sort(key=lambda g: (g.get("arch") not in UNIFIED, -float(g.get("vram_gb") or 0), g.get("index") or 0))
    return cand[0] if cand else None


def why_not(cfg: dict, found: list | None = None) -> str | None:
    """Why this config cannot run on both GPUs here (None: it can).  `found`: amd_gpus() (asked when None)."""
    if not linux():
        return "Linux only"
    if not is_hy4(cfg):
        return "a Hy4-Flash config only"
    if cfg.get("backend") == "metal":
        return "not on a Mac"
    if len(cfg.get("gpu") or [0]) != 1:
        return "one card leads (not a layer split or tensor parallel over several)"
    if not helper_exe(cfg).is_file():
        return f"no AMD build of maya-hy4 at {helper_exe(cfg)} (the setup builds it: ./maya.sh --setup)"
    if helper_gpu(cfg, found) is None:
        return "no AMD GPU beside the card (./maya.sh --backend hip --check lists them)"
    return None


def link_config(cfg: dict, found: list | None = None) -> dict:
    """The config as the lead runs it on both GPUs: the helper's program, its GPU and its runtime's libraries in the
    engine's environment (a value the config's own "env" sets is kept)."""
    out = dict(cfg)
    gpu = helper_gpu(cfg, found)
    env = dict(cfg.get("env") or {})
    env.setdefault("HY4_LINK_EXE", str(helper_exe(cfg)))
    if gpu is not None:
        env.setdefault("HY4_LINK_DEVICE", str(gpu["index"]))
    libs = helper_libs(cfg)
    if libs:
        env.setdefault("HY4_LINK_LIBS", os.pathsep.join(libs))
    out["env"] = env
    out["mixed_gpus_active"] = True
    return out


def at_start(cfg: dict) -> tuple[dict, str]:
    """(the config to start, the line the server prints): unchanged unless "mixed_gpus" is true."""
    if cfg.get("mixed_gpus") is not True or not is_hy4(cfg):
        return cfg, ""
    found = amd_gpus()
    why = why_not(cfg, found)
    if why:
        return cfg, f"[maya] both GPUs (mixed_gpus): not this start - {why}; the model runs on its card alone"
    gpu = helper_gpu(cfg, found) or {}
    return link_config(cfg, found), (
        f"[maya] both GPUs ON (mixed_gpus): the card leads, {gpu.get('name') or 'the AMD GPU'} computes the experts its "
        "VRAM does not hold; answers can be worded slightly differently from the card alone (--mixed-gpus off turns it "
        "off)")
