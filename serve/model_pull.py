"""Downloading models from the Models page and the API (/api/pull).  Nothing here downloads or verifies a file
itself: the download is the setup's own (`maya.py --setup --model <id> --download-model --yes --plain --no-start`: curl
with resume, sha256 check, the pack, the config), run as a child process whose output is read for its progress line.
One download at a time."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import maya_quants as Q  # noqa: E402  (tools/) the quants the setup offers

from serve import models  # noqa: E402
from serve import glm_dsa_product as G53  # noqa: E402  GLM-5.3 (744B, glm-dsa)

# the setup's progress line: "12.3 / 96.5 GB (13%) · 40 MB/s · 4 files at once"
PROGRESS = re.compile(r"([\d.]+) / ([\d.]+) GB(?: \((\d+)%\))?(?: · ([\d.]+) MB/s)?")


# The other files the setup offers, each asked for by its own flag (maya.py: --ds4-quant, --mm3-quant, a GLM download
# by its name): (catalog id, family, the setup's key, who made them).  The Models page lists them under "Other quants".
# Left out of /api/catalog as the setup's picker leaves them out: other publishers' DeepSeek-V4.1-Flash-1017 GGUFs
# (maya.DS4_1017_RETIRED), unsloth's low-bit DeepSeek-V4.1-Flash-1214 GGUFs (maya.DS4_1214_RETIRED), and GLM's
# EXL3-sc_4.10bpw (maya.MODELS_BY_HAND).  /api/pull still accepts DS4_MANUAL when asked for by exact id.
DS4_1214_UD_ORDER = ("1214-gguf-iq1_s", "1214-gguf-iq1_m", "1214-gguf-iq2_xxs", "1214-gguf-q2_k_xl",
                     "1214-gguf-iq3_xxs", "1214-gguf-iq3_s", "1214-gguf-q3_k_xl", "1214-gguf-q4", "1214-gguf-q8")
DS4_OTHER = (("exl3-2.25", "turboderp"),
             # (unsloth's listed GGUFs and LibertAIDAI's EXL3 quants of DeepSeek-V4.1-Flash-1214, smallest first:
             #  maya.DS4_1214_UD_LISTED, maya.DS4_1214_EXL3)
             *((k, "unsloth") for k in DS4_1214_UD_ORDER if k not in Q.DS4_1214_RETIRED),
             ("1214-exl3", "LibertAIDAI"), ("1214-exl3-3.5", "LibertAIDAI"))
DS4_MANUAL = (("exl3", "LibertAIDAI"), ("exl3-3.5", "LibertAIDAI"),
              ("gguf-q8", "unsloth"), ("gguf-q4", "unsloth"),
              ("gguf-iq1_s", "unsloth"), ("gguf-iq1_m", "unsloth"), ("gguf-iq2_xxs", "unsloth"),
              ("gguf-q2_k_xl", "unsloth"), ("gguf-iq3_xxs", "unsloth"), ("gguf-iq3_s", "unsloth"),
              ("gguf-q3_k_xl", "unsloth"),
              ("abliterated-128g", "orcarouter"), ("abliterated-256g", "orcarouter"),
              *((k, "unsloth") for k in DS4_1214_UD_ORDER if k in Q.DS4_1214_RETIRED))
GLM_EXL3 = ("EXL3-3.05bpw", "EXL3-4.05bpw")
# (Qwen3.8-Flash-Next itself: unsloth's UD-IQ2_XS only - its other UD quants run on the same code but are not listed;
#  the setup id: maya_quants.QWEN_UD_IDS[0])
QWEN_OTHER = (("qwen-ud-iq2_xs", "qwen", "ud-iq2_xs", "unsloth"),)
# (Inkling-2-Mini on maya-ik2: Maya's Maya-L among Maya's (IK2_MAYA), unsloth's UD-Q4_K_XL - the setup's file before
#  v1.1.82 - here; the setup ids: maya_quants.IK2_FILE_IDS)
IK2_MAYA = ("inkling-2-mini-maya-l", "ik2", Q.IK2_QUANT, "Maya")
IK2_OTHER = (("inkling-2-mini-ud-q4_k_xl", "ik2", Q.IK2_UNSLOTH, "unsloth"),)
# (Inkling-2-Small on the same engine: its GGUF, peasantsmith/Inkling-2-Small-GGUF - the setup id maya_quants.IK2_SMALL_IDS[0])
IK2_SMALL = (Q.IK2_SMALL_IDS[0], "ik2", Q.IK2_SMALL_QUANT, "peasantsmith")
# (its smaller GGUF, IQ1_S-mix, 129.7 GB - the setup's where the IQ2_XXS-mix does not fit: its own row, its own id)
IK2_SMALL_IQ1S = ("inkling-2-small-iq1_s-mix", "ik2", Q.IK2_SMALL_IQ1S, "peasantsmith")
# DeepSeek-V4.1-Flash-1214's rows: a section of their own on the page (the owner, 15 Dec 2026: its own option wherever
# a model is picked), Maya's Maya-XS first and recommended, unsloth's GGUFs below it - ids the setup's own --model ids
DS4_1214_SECTION = "deepseek-1214"
# Mistral 5 Flash's rows (maya_quants.NEMOCHONK_FLASH_QUANTS): a section of their own - a large model with its own needs
# (two GPUs of 24 GB or more and a helper) and a pack the setup makes on the machine; offered once the manifest pins
# every file (maya.nemochonk_flash_published), on Linux with AMD HIP or NVIDIA from V100 on
NEMOCHONK_FLASH_SECTION = "nemochonk-flash"
NEMOCHONK_FLASH_BY = {"flash-exl3-3.0": "Mia-AiLab"}
OTHER = tuple([(Q.setup_id("deepseek", k) if k in Q.DS4_1214_QUANTS else f"deepseek-{k}", "deepseek", k, by)
               for k, by in DS4_OTHER] + [("minimax-exl3", "minimax", "exl3", "Mia-AiLab")] +
              [(f"glm-{k.lower()}", "glm", k, "turboderp") for k in GLM_EXL3] + list(QWEN_OTHER) + list(IK2_OTHER))
MANUAL_OTHER = tuple((Q.setup_id("deepseek", k) if k in Q.DS4_1214_QUANTS else f"deepseek-{k}", "deepseek", k, by)
                     for k, by in DS4_MANUAL)
GATED = ()                                           # (no gated repos currently listed in OTHER)
EXL3_MIN_CC = 70                                     # (maya.DS4_MIN_CC / mm3_min_cc: the EXL3 quants from V100 on)
QWEN_MIN_CC = 70                                     # (maya.QWEN_MIN_CC: the Qwen path from V100 on)
IK2_MIN_CC = 70                                      # (maya.IK2_MIN_CC: maya-ik2's kernels, V100 / RTX 20 on)
QWEN4_MIN_CC = 60                                    # (maya-qwen4moe's CUDA kernels: sm_60/61 Pascal-only and sm_70+, cmake/qwen4moe.cmake)


def _offered(fam: str, key: str, backend: str, ccs: list) -> bool:
    """Whether the setup offers these files on this PC (maya.py's own checks): DeepSeek and MiniMax not on Metal; an
    EXL3 quant and DeepSeek's GGUFs on NVIDIA from V100 on (no GPU readable: offered, the setup's PC check says) and on
    AMD; GLM's EXL3 quants anywhere but Metal; Qwen4-35B-A3B on NVIDIA from V100 on, AMD and Intel, Linux and Windows
    (docs/QWEN4MOE_PLAN.md, decision 2)."""
    if backend == "metal":
        return False
    if fam == Q.QWEN4:                                 # (maya-qwen4moe: CUDA, HIP and SYCL; not on the Mac)
        return (sys.platform.startswith("linux") or sys.platform == "win32") and \
            (backend in ("hip", "intel") or not ccs or max(ccs) >= QWEN4_MIN_CC)
    if backend == "intel":                             # (the Intel backend: Qwen4, Inkling-2-Mini, Hy4, GLM Maya-XS)
        return (fam == "ik2" and not Q.ik2_small_key(key)) or fam == "hy4" or (fam == "glm" and key == "Maya-XS-IQ1_S")
    if fam in ("deepseek", "minimax") and backend != "hip" and ccs:   # (their EXL3 quants and DeepSeek's GGUFs:
        return max(ccs) >= EXL3_MIN_CC                                  # maya-ds4's / maya-mm3's kernels, V100 on)
    if fam == "qwen" and backend != "hip" and ccs:                     # (unsloth's Qwen GGUF: the setup's check_pc)
        return max(ccs) >= QWEN_MIN_CC
    if fam == "ik2":                                   # (Inkling-2-Mini / Small: NVIDIA Linux/Win; AMD Linux)
        return (backend == "hip" and sys.platform.startswith("linux")) or backend == "cuda" and \
            (sys.platform.startswith("linux") or sys.platform == "win32") and (not ccs or max(ccs) >= IK2_MIN_CC)
    return True


def _note(fam: str, key: str, backend: str) -> str:
    out = []
    if key in GATED:
        out.append("gated repo: needs your Hugging Face token (HF_TOKEN or `hf auth login`)")
    if fam == "ik2" and Q.ik2_small_key(key):
        out.append("reads pictures; about 150 GB of VRAM and RAM together: one or more NVIDIA GPUs of 12 GB or more "
                   "(Linux; one on Windows), an AMD one (Linux) or a Ryzen AI Max with 192 GB")
    elif fam == "ik2":
        out.append(("text only; " if backend == "intel" else "reads pictures; ") +
                   "an NVIDIA GPU of 8 GB or more (Linux or Windows), an AMD one of 12 GB or more (Linux), "
                   "or a discrete Intel Arc GPU (Windows or WSL2)")
    elif fam == Q.QWEN4:                               # (unsloth's GGUF of Qwen4-35B-A3B, read in place)
        if Q.QWEN4_NAMES.get(key) in Q.QWEN4_FITQ_BITS:   # (a FITQ quant: one file with its drafter and table)
            out.append("FITQ format: its MTP layer and n-gram table are in the one model file")
        out.append(f"{Q.qwen4_bits(key):.2f} bits a weight in its experts" +
                   ("" if _qwen4_pictures(backend) else "; text only") + "; one answer at a time" +
                   ("; computed on the CPU for now (its GPU kernels are on the way)" if _qwen4_on_cpu(backend) else
                    "; an experiment on Intel GPUs for now (plain decoding)" if backend == "intel" else ""))
    return "; ".join(out)


def _qwen4_on_cpu(backend: str) -> bool:
    """Whether the setup runs maya-qwen4moe on the CPU on this backend: its kernels for it not in yet
    (tools/qwen4moe_setup.py engine_backend / ENGINE_BACKENDS)."""
    try:
        import qwen4moe_setup as S                     # (tools/; nothing runs on import)
        return S.engine_backend(backend) == "cpu"
    except Exception:  # noqa: BLE001 - a note is a nicety
        return False


_q4_help: dict = {}


def _qwen4_pictures(backend: str) -> bool:
    """Whether maya-qwen4moe reads pictures on this backend: the built engine's --help lists --mmproj (read once per
    build), and never on Intel for now (plan D3)."""
    if backend == "intel":
        return False
    try:
        sys.path.insert(0, str(ROOT))
        import maya                                    # (the setup; nothing runs on import)
        exe = maya.QWEN4_EXE
        key = (str(exe), exe.stat().st_mtime_ns)
        if key not in _q4_help:
            _q4_help.clear()
            _q4_help[key] = maya.Q4S.MMPROJ_FLAG in maya.qwen4_engine_flags()
        return _q4_help[key]
    except (Exception, SystemExit):  # noqa: BLE001 - not built, or not readable: text only, as today
        return False


def _other_name(fam: str, key: str) -> str:
    if fam == "glm":                                   # ("EXL3-3.05bpw" -> "GLM-5.3-Flash · EXL3 3.05 bpw")
        m = re.match(r"EXL3-([\d.]+)bpw$", key)
        return Q.SHOWN["glm"] + Q.SEP + (f"EXL3 {m.group(1)} bpw" if m else key)
    return Q.shown(fam, key)


_ccs_cache: list = []


def _nvidia_ccs(backend: str) -> list:
    """This PC's NVIDIA compute capabilities (70 = V100), asked once a minute; [] on AMD or when none is readable."""
    if backend in ("hip", "metal", "intel"):
        return []
    if _ccs_cache and time.time() - _ccs_cache[0] < 60:
        return _ccs_cache[1]
    found = []
    try:
        sys.path.insert(0, str(ROOT))
        import setup as SU                             # (the project's setup.py: nvidia-smi)
        found = [int(g["arch"]) for g in SU.gpus() or []]
    except Exception:  # noqa: BLE001 - no NVIDIA tools: the setup's PC check says
        found = []
    _ccs_cache[:] = [time.time(), found]
    return found


def _qwen4_fitq_runs(cfg: dict | None = None) -> tuple:
    """(whether the setup's one recommendation rule recommends the FITQ quant on this PC, its reason), asked as the
    setup asks it - maya.qwen4_recommend with maya.qwen4_host's figures (each GPU's memory, the RAM, the free disk of
    the models folder) - so the page and the setup never disagree.  (False, "") when they cannot be read."""
    try:
        sys.path.insert(0, str(ROOT))
        import maya                                    # (the setup; nothing runs on import)
        import qwen4moe_setup as S                     # (tools/)
        rec = maya.qwen4_recommend(S.load_manifest(), model_dir=maya.qwen4_models_dir(cfg))
        return bool(rec["fitq_runs"]), rec["why"]
    except (Exception, SystemExit):  # noqa: BLE001 - no figures: not recommended, nothing said
        return False, ""


def catalog(root: Path, glm_sizes: dict | None = None, cfg: dict | None = None, ccs: list | None = None,
            other_sizes: dict | None = None, fitq_runs: tuple | None = None) -> list:
    """The models the setup can download: [{"id" (the setup's --model id, or one of OTHER's), "family", "name" (as
    users see it), "group" ("maya": Maya's own quants and CYBER-FROST; "other": the other files the setup offers, by
    their makers), "by", "note", "installed" (a config here runs it), "size_gb" (None when the setup tells it at its
    start)}].  cfg: the running model's config (its backend picks the other files offered); ccs: the NVIDIA GPUs'
    compute capabilities (None: read).  The FITQ quant of Qwen4-35B-A3B, once offered, is the FIRST row ("top": True)
    and carries "recommended": whether this PC runs it (fitq_runs: (bool, why), None: _qwen4_fitq_runs reads the PC) -
    the setup's one rule, so the page and the setup never disagree."""
    have = set()
    for p in models.config_paths(root):
        c = models.read(p)
        if isinstance(c.get("installer"), dict):
            have.add((Q.family_of(c), str(Q.config_key(c))))
    sizes = glm_sizes if glm_sizes is not None else _glm_sizes()
    backend = (cfg or {}).get("backend") or "cuda"
    ccs = _nvidia_ccs(backend) if ccs is None else ccs
    # Hy4-Flash (maya-hy4): the sizes that are uploaded, on NVIDIA from V100 on, AMD HIP and Intel Arc (not Metal)
    hy4 = _hy4_downloads() if backend != "metal" and (
        backend in ("hip", "intel") or not ccs or max(ccs) >= HY4_MIN_CC) else {}
    # Ling-3.2-air (maya-ling): the sizes the setup can download - on NVIDIA from V100 on under Linux or Windows, and
    # on AMD under Linux (the setup's own check says which AMD GPUs)
    lin, win = sys.platform.startswith("linux"), sys.platform == "win32"
    ling = _ling_downloads() if (backend == "hip" and lin) or (
        backend == "cuda" and (lin or win) and (not ccs or max(ccs) >= LING_MIN_CC)) else {}
    # NemoChonk-Nano-95B-A7B-Preview (maya-nemochonk): lossless Maya-L on CUDA (V100+), AMD HIP, and Intel Arc SYCL
    nc = _nemochonk_downloads() if backend != "metal" and (
        backend in ("hip", "intel") or ((lin or win) and (not ccs or max(ccs) >= NEMOCHONK_MIN_CC))) else {}
    # Mistral 5 Flash (the same engine): Linux, AMD HIP or NVIDIA from V100 on (its EXL3 kernels)
    flash = _nemochonk_flash_downloads() if lin and (
        backend == "hip" or (backend == "cuda" and (not ccs or max(ccs) >= EXL3_MIN_CC))) else {}
    # Qwen4-35B-A3B (maya-qwen4moe): unsloth's and ISTA-DASLab's quants the download manifest lists, once the setup
    # sets the model up - by their makers, under "Other quants" (none is Maya's own, Q.QWEN4_QUANTS)
    q4 = _qwen4_downloads() if _offered(Q.QWEN4, "", backend, ccs) else {}
    out = []
    for fam, key, _tier, ident in (*Q.QUANTS, *Q.QWEN4_QUANTS):
        if fam == Q.QWEN4:                             # (not listed by the manifest, or no setup for it yet: no row)
            if key in q4:
                row = {"id": ident, "family": fam, "name": Q.shown(fam, key), "group": "other",
                       "by": Q.qwen4_by(key), "note": _note(fam, key, backend), "installed": (fam, key) in have,
                       "size_gb": round(float(q4[key]["download_gb"]), 1) if q4[key].get("download_gb") else None}
                if Q.QWEN4_NAMES.get(key) in Q.QWEN4_FITQ_BITS:   # (FITQ: the first row, recommended where it runs)
                    runs, why = fitq_runs if fitq_runs is not None else _qwen4_fitq_runs(cfg)
                    row.update(top=True, recommended=bool(runs))
                    if not runs and why:
                        row["note"] = "; ".join(x for x in (why, row["note"]) if x)
                    out.insert(0, row)
                else:
                    out.append(row)
            continue
        if fam == "ling":                              # (a size not uploaded, or not made yet: no row)
            if key in ling:
                out.append({"id": ident, "family": fam, "name": Q.shown(fam, key), "group": "maya", "by": "Maya",
                            "note": ("AMD, Linux" if backend == "hip" else "NVIDIA") + "; one answer at a time",
                            "installed": (fam, key) in have,
                            "size_gb": round(float(ling[key]["download_gb"]), 1)})
            continue
        if fam == "nemochonk":
            if key in nc:
                hw = ("Intel Arc" if backend == "intel" else "AMD" if backend == "hip"
                      else "CPU" if backend == "cpu" else "NVIDIA")
                kind = {"maya-l": "MXFP4 + BF16", "maya-m": "IQ3_S experts", "maya-s": "IQ2 experts"}.get(key, "GGUF")
                note = f"{hw}; {kind}, MTP built in; reads pictures; one answer at a time"
                out.append({"id": ident, "family": fam, "name": Q.shown(fam, key), "group": "maya", "by": "Maya",
                            "note": note, "installed": (fam, key) in have,
                            "size_gb": round(float(nc[key]["download_gb"]), 1)})
            continue
        if fam == "hy4":
            if key in hy4:
                out.append({"id": ident, "family": fam, "name": Q.shown(fam, key), "group": "maya", "by": "Maya",
                            "note": "experimental on Intel GPUs; text only" if backend == "intel" else "reads pictures",
                            "installed": (fam, key) in have,
                            "size_gb": round(float(hy4[key]["download_gb"]), 1) if hy4[key].get("download_gb") else None})
            continue
        if backend == "intel" and not (fam == "glm" and key == "Maya-XS-IQ1_S"):
            continue
        if fam == "deepseek" and key in Q.DS4_1214_QUANTS:
            ds1214 = _ds4_1214_download(key)
            if ds1214 is not None and _offered(fam, key, backend, ccs):
                note = ("reads pictures; ~172 GB of weights in memory" if key == "1214-maya-m" else
                        "reads pictures; ~149 GB of weights in memory" if key == "1214-maya-s" else "reads pictures")
                out.append({"id": ident, "family": fam, "name": Q.shown(fam, key), "group": "maya", "by": "Maya",
                            "note": note, "installed": (fam, key) in have,
                            "size_gb": round(float(ds1214["download_gb"]), 1), "section": DS4_1214_SECTION,
                            "recommended": key == "1214-maya-xs"})
            continue
        out.append({"id": ident, "family": fam, "name": Q.shown(fam, key), "group": "maya", "by": "Maya",
                    "note": "experimental on Intel GPUs; text only" if backend == "intel" else "",
                    "installed": (fam, key) in have, "size_gb": sizes.get(key)})
    for fam, key, _n, ident in Q.NEMOCHONK_FLASH_QUANTS:
        if key in flash:                               # (not pinned yet, or not offered on this PC: no row)
            f = flash[key]
            out.append({"id": ident, "family": fam, "name": Q.shown(fam, key), "group": "other",
                        "by": NEMOCHONK_FLASH_BY.get(key, "Mia-AiLab"), "note": _nemochonk_flash_note(f),
                        "installed": (fam, key) in have, "size_gb": round(float(f["total_gb"]), 1),
                        "section": NEMOCHONK_FLASH_SECTION})
    if backend != "intel":
        out.append({"id": "cyber-frost", "family": "qwen", "name": Q.shown("qwen", "q5_k_m"), "group": "maya",
                    "by": "peasantsmith", "note": "", "installed": ("qwen", "q5_k_m") in have, "size_gb": None})
    extra = other_sizes if other_sizes is not None else (_other_sizes() if glm_sizes is None else {})
    ident, fam, key, by = IK2_MAYA                     # (Inkling-2-Mini in Maya's GGUF: where the setup offers it)
    if _offered(fam, key, backend, ccs):
        out.append({"id": ident, "family": fam, "name": Q.shown(fam, key), "group": "maya", "by": by,
                    "note": _note(fam, key, backend), "installed": (fam, key) in have, "size_gb": extra.get(ident)})
    for ident, fam, key, by in (IK2_SMALL, IK2_SMALL_IQ1S):   # (Inkling-2-Small: the owner's GGUFs, beside CYBER-FROST's kind)
        if _offered(fam, key, backend, ccs):
            out.append({"id": ident, "family": fam, "name": Q.shown(fam, key), "group": "maya", "by": by,
                        "note": _note(fam, key, backend), "installed": (fam, key) in have, "size_gb": extra.get(ident)})
    for ident, fam, key, by in OTHER:
        if not _offered(fam, key, backend, ccs):
            continue
        out.append({"id": ident, "family": fam, "name": _other_name(fam, key), "group": "other", "by": by,
                    "note": _note(fam, key, backend), "installed": (fam, key) in have,
                    "size_gb": sizes.get(key) if fam == "glm" else extra.get(ident),
                    **({"section": DS4_1214_SECTION} if fam == "deepseek" and key in Q.DS4_1214_QUANTS else {})})
    # GLM-5.3 (744B, glm-dsa): its downloads (maya.G53_MODELS) - NVIDIA from V100 on and AMD, not
    # on Metal; the id is the setup's --model name in lower case (Puller.start lowers what it is given); Maya's own
    # quant of it ("maya": GLM-5.3-Maya-XS) among Maya's, the others by their makers
    if backend not in ("metal", "intel") and (backend == "hip" or not ccs or max(ccs) >= G53_MIN_CC):
        for key, m in _g53_downloads().items():
            own = bool(m.get("maya"))
            out.append({"id": key.lower(), "family": "glm", "name": G53.LABEL + Q.SEP + Q.glm53_quant(key),
                        "group": "maya" if own else "other", "by": "Maya" if own else m["repo"].split("/")[0],
                        "note": "text only",
                        "installed": ("glm", key) in have, "size_gb": m.get("download_gb")})
    return out


G53_MIN_CC = 70                                      # (GLM-5.3's kernels: V100 on - the owner's scope, 2026-11-07)


def _g53_downloads() -> dict:
    """GLM-5.3's downloads (maya.G53_MODELS)."""
    try:
        sys.path.insert(0, str(ROOT))
        import maya                                    # (the setup's own table; nothing runs on import)
        return dict(maya.G53_MODELS)
    except Exception:  # noqa: BLE001 - a catalog entry is a nicety
        return {}


HY4_MIN_CC = 70                                      # (maya.HY4_MIN_CC: maya-hy4's kernels, V100 on)


def _ds4_1214_download(key: str) -> dict | None:
    """DeepSeek-V4.1-Flash-1214 Maya quant download info when pinned (maya.ds4_maya_published), else None."""
    try:
        sys.path.insert(0, str(ROOT))
        import maya
        return maya.ds4_gguf_model(key) if maya.ds4_maya_published(key) else None
    except (Exception, SystemExit):  # noqa: BLE001
        return None


def _hy4_downloads() -> dict:
    """Hy4-Flash's downloads, by the setup's key ("maya-xs"): the sizes whose files are uploaded (maya.hy4_published),
    each as maya.hy4_entry says it - a size is listed the day its files are, by the setup's data alone."""
    try:
        sys.path.insert(0, str(ROOT))
        import maya                                    # (the setup's own table; nothing runs on import)
        return {k: maya.hy4_entry(k) for k in maya.HY4_QUANTS if maya.hy4_published(k)}
    except (Exception, SystemExit):  # noqa: BLE001 - a manifest not readable: not offered
        return {}


def _qwen4_downloads() -> dict:
    """Qwen4-35B-A3B's downloads, by the setup's key ("ud-q4_k_xl"): the quants whose files the download manifest
    (maya_quants.QWEN4_MANIFEST) pins at a published commit, each with the GB of its files - read by the setup's own
    reader (tools/qwen4moe_setup.py), so a row is listed the day the setup can download it; none until maya.py sets
    the model up (its set_up_qwen4moe)."""
    try:
        sys.path.insert(0, str(ROOT))
        import maya                                    # (the setup; nothing runs on import)
        if not callable(getattr(maya, "set_up_qwen4moe", None)):
            return {}
        import qwen4moe_setup as S                     # (tools/: the manifest's one reader)
        man = S.load_manifest()
        if not S.published(man):
            return {}
        return {n.lower(): {"name": n, "download_gb": S.download_gb(man, n)} for n in S.listed(man)}
    except (Exception, SystemExit):  # noqa: BLE001 - the setup or its manifest not readable: not offered
        return {}


LING_MIN_CC = 70                                     # (tools/ling_fit.py MIN_CC: maya-ling's kernels, V100 / RTX 20 on)
NEMOCHONK_MIN_CC = 60                                # (maya-nemochonk CUDA kernels: Pascal-only rigs build sm_6x SIMT paths; sm_70+ adds WMMA)


def _ling_downloads() -> dict:
    """Ling-3.2-air's downloads, by the setup's key ("maya-s"): the sizes whose files are uploaded
    (maya.ling_published), each as maya.ling_entry says it - listed the day the setup's table names them."""
    try:
        sys.path.insert(0, str(ROOT))
        import maya                                    # (the setup's own table; nothing runs on import)
        return {k: maya.ling_entry(k) for k in maya.LING_QUANTS if maya.ling_published(k)}
    except (Exception, SystemExit):  # noqa: BLE001 - a manifest not readable: not offered
        return {}


def _nemochonk_downloads() -> dict:
    """NemoChonk-Nano-95B-A7B-Preview's downloads, by the setup's key ("maya-l"), from tools/nemochonk/download.json."""
    try:
        sys.path.insert(0, str(ROOT))
        import maya
        return {k: maya.nemochonk_entry(k) for k in maya.NEMOCHONK_QUANTS if maya.nemochonk_published(k)}
    except (Exception, SystemExit):  # noqa: BLE001 - a manifest not readable: not offered
        return {}


def _nemochonk_flash_downloads() -> dict:
    """Mistral 5 Flash's downloads, by the setup's key ("flash-exl3-3.0"): the ones whose manifest pins every file
    (maya.nemochonk_flash_published), each as maya.nemochonk_flash_entry says it, with total_gb = all the setup
    downloads for it (the quant, the drafter's base and its EXL3 experts)."""
    try:
        sys.path.insert(0, str(ROOT))
        import maya
        out = {}
        for k in maya.NEMOCHONK_FLASH_MANIFESTS:
            if maya.nemochonk_flash_published(k):
                e = maya.nemochonk_flash_entry(k)
                out[k] = {**e, "total_gb": e["download_gb"] + e["mtp_base"]["download_gb"] +
                          e["mtp_experts"]["download_gb"]}
        return out
    except (Exception, SystemExit):  # noqa: BLE001 - a manifest not readable: not offered
        return {}


def _nemochonk_flash_note(f: dict) -> str:
    """The row's note: what it needs and what the setup does with the download."""
    n = f.get("needs") or {}
    return (f"needs {n.get('gpus', 2)} GPUs of {float(n.get('gpu_gb', 24)):.0f} GB or more and a helper (a Ryzen AI Max "
            f"APU, or RAM for the experts that do not fit); ~{float(f.get('weights_gb') or 0):.0f} GB of weights; the "
            "setup converts the download into Maya's pack on this machine (time, and "
            f"~{float(f.get('pack_spare_gb') or 30):.0f} GB of temporary disk); "
            "text only; one answer at a time")


_other_gb: dict = {}


def _other_sizes() -> dict:
    """GB each of OTHER's downloads takes, as the setup's list says them (its manifests; Maya's n-gram tables in
    place of unsloth's table shard, with orcarouter's too); read once - an entry not readable is left out."""
    if _other_gb:
        return _other_gb
    try:
        sys.path.insert(0, str(ROOT))
        import maya                                    # (the setup's own tables; nothing runs on import)
    except Exception:  # noqa: BLE001 - a size is a nicety
        return {}
    for ident, fam, key, _by in (*OTHER, IK2_MAYA, IK2_SMALL, IK2_SMALL_IQ1S):
        try:
            if fam == "deepseek" and key == "exl3":
                gb = 414                               # (the setup's own figure for it)
            elif fam == "deepseek" and key in maya.DS4_EXL3:
                gb = maya.ds4_model(key)["download_gb"]
            elif fam == "deepseek" and key in maya.DS4_ABL:
                gb = maya.ds4_gguf_model(key)["download_gb"] + maya.ds4_abl_engram_gb()
            elif fam == "deepseek":
                mk, t = maya.ds4_gguf_model(key), maya.ds4_own_table(key)
                tables = maya.ds4_1214_tables_gb() if maya.ds4_1214_ud(key) else maya.ds4_abl_engram_gb()
                gb = mk["download_gb"] - mk["files"].get(t, 0) / 1e9 + tables if t else mk["download_gb"]
            elif fam == "minimax":
                gb = maya.mm3_models()[0]["download_gb"]
            elif fam == "qwen":                        # (its files and the vision tower the setup fetches with them)
                vision = maya.qwen_vision_model()
                gb = maya.qwen_entry(key)["download_gb"] + (vision["download_gb"] if vision else 0)
            elif fam == "ik2":                         # (the GGUF, the vision tower and the drafter the setup fetches)
                small = Q.ik2_small_key(key)
                vision, drafter = maya.ik2_vision_model(small), maya.ik2_drafter_model(small=small)
                gb = maya.ik2_entry(key)["download_gb"] + sum(x["download_gb"] for x in (vision, drafter) if x)
            else:
                continue                               # (GLM's: the MODELS table, as Maya's own)
            _other_gb[ident] = round(float(gb), 1)
        except (Exception, SystemExit):  # noqa: BLE001 - a manifest not readable: no size shown
            continue
    return _other_gb


def _glm_sizes() -> dict:
    try:
        sys.path.insert(0, str(ROOT))
        import maya                                    # (the setup's own table; nothing runs on import)
        return {k: m.get("download_gb") for k, m in maya.MODELS.items()}
    except Exception:  # noqa: BLE001 - a size is a nicety
        return {}


def setup_command(model_id: str, cfg: dict | None) -> list:
    """The setup run that downloads `model_id` the way this install was set up (its models folder and backend)."""
    inst = (cfg or {}).get("installer") or {}
    other = next(((fam, key) for i, fam, key, _ in (*OTHER, *MANUAL_OTHER) if i == model_id), None)
    if other is None:
        which = ["--model", model_id]
    elif other[0] == "glm":                            # (a GLM download by its name)
        which = ["--model", other[1]]
    elif other[0] in ("qwen", "ik2"):                  # (their setup ids: maya_quants.QWEN_UD_IDS, IK2_IDS)
        which = ["--model", model_id]
    elif other[0] == "deepseek" and other[1] in Q.DS4_1214_QUANTS:   # (DeepSeek-V4.1-Flash-1214's: its setup id)
        which = ["--model", model_id]
    else:                                              # (the model, its files by --ds4-quant / --mm3-quant)
        which = ["--model", Q.MODEL[other[0]], "--ds4-quant" if other[0] == "deepseek" else "--mm3-quant", other[1]]
    cmd = [sys.executable, str(ROOT / "maya.py"), "--setup", *which, "--download-model", "--yes",
           "--plain", "--no-start"]
    if inst.get("models_dir"):
        cmd += ["--models-dir", str(inst["models_dir"])]
    if (cfg or {}).get("backend") in ("hip", "metal", "intel"):
        cmd += ["--backend", cfg["backend"]]
    return cmd


class Pull:
    """One download: its child process, the last progress and the last lines of the setup's output."""

    def __init__(self, model_id: str, command: list, cwd: Path = ROOT):
        self.id = model_id
        self.started = time.time()
        self.state = "starting"                        # starting, downloading, success, error, cancelled
        self.completed = self.total = 0
        self.speed = None
        self.error = None
        self.log: list = []
        self._lock = threading.Lock()
        self.proc = subprocess.Popen(command, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        threading.Thread(target=self._read, daemon=True).start()

    def _line(self, text: str):
        text = text.strip()
        if not text:
            return
        m = PROGRESS.search(text)
        with self._lock:
            if m:
                self.state = "downloading"
                self.completed, self.total = int(float(m.group(1)) * 1e9), int(float(m.group(2)) * 1e9)
                self.speed = float(m.group(4)) * 1e6 if m.group(4) else None
            else:
                self.log = (self.log + [text])[-40:]

    def _read(self):
        buf = b""
        while True:
            b = self.proc.stdout.read(1)               # (the setup rewrites its progress line with \r)
            if not b:
                break
            if b in (b"\r", b"\n"):
                self._line(buf.decode("utf-8", "replace"))
                buf = b""
            else:
                buf += b
        self._line(buf.decode("utf-8", "replace"))
        rc = self.proc.wait()
        with self._lock:
            if self.state == "cancelled":
                return
            if rc == 0:
                self.state = "success"
            else:
                self.state = "error"
                self.error = next((ln for ln in reversed(self.log) if ln.strip()), f"the setup stopped (code {rc})")

    def cancel(self):
        with self._lock:
            if self.state in ("success", "error", "cancelled"):
                return
            self.state = "cancelled"
        self.proc.terminate()

    def snapshot(self) -> dict:
        with self._lock:
            pct = int(100 * self.completed / self.total) if self.total else None
            return {"model": self.id, "state": self.state, "completed": self.completed, "total": self.total,
                    "percent": pct, "bytes_per_s": self.speed, "error": self.error, "started": self.started,
                    "message": self.log[-1] if self.log else "", "log": list(self.log[-12:])}

    def active(self) -> bool:
        return self.state in ("starting", "downloading")


class Puller:
    """The server's one download slot."""

    def __init__(self, root: Path, command=None):
        self.root = Path(root)
        self.command = command                         # tests: a function (model_id, cfg) -> argv
        self.current: Pull | None = None
        self._lock = threading.Lock()

    def start(self, ident: str, cfg: dict | None) -> Pull:
        known = {c["id"] for c in catalog(self.root, {}, cfg, other_sizes={})}
        backend = (cfg or {}).get("backend") or "cuda"
        ccs = _nvidia_ccs(backend)
        manual = {i for i, fam, key, _ in MANUAL_OTHER if _offered(fam, key, backend, ccs)}
        ident = str(ident or "").strip().lower()
        ident = ident.removesuffix(":latest")
        if ident not in known and ident not in manual:
            raise ValueError(f"{ident!r} is not in Maya's catalog (GET /api/catalog lists the ids)")
        with self._lock:
            if self.current is not None and self.current.active():
                raise ValueError(f"{self.current.id} is downloading; wait for it or cancel it")
            self.current = Pull(ident, (self.command or setup_command)(ident, cfg))
            return self.current

    def snapshot(self) -> dict | None:
        return self.current.snapshot() if self.current is not None else None

    def busy(self) -> bool:
        return self.current is not None and self.current.active()

    def cancel(self) -> bool:
        if self.busy():
            self.current.cancel()
            return True
        return False


def ndjson_events(pull: Pull, poll: float = 1.0):
    """The /api/pull stream for `pull`: {"status": ...} lines, with total / completed while it downloads, then
    "success" (or an {"error": ...} line)."""
    yield {"status": "pulling " + pull.id}
    last = None
    while True:
        s = pull.snapshot()
        if s["state"] == "downloading" and s["total"]:
            ev = {"status": f"downloading {pull.id}", "digest": pull.id, "total": s["total"], "completed": s["completed"]}
        elif s["state"] in ("starting", "downloading"):
            ev = {"status": s["message"] or "preparing"}
        elif s["state"] == "success":
            if s["total"]:                              # (a fast one finishes between two polls: the full bar anyway)
                yield {"status": f"downloading {pull.id}", "digest": pull.id, "total": s["total"], "completed": s["total"]}
            yield {"status": "verifying sha256 digest"}
            yield {"status": "success"}
            return
        else:
            yield {"error": s["error"] or s["state"]}
            return
        if ev != last:
            yield ev
            last = ev
        time.sleep(poll)
