# Project Maya - qwen4moe
"""Qwen4-35B-A3B's setup, for maya.py (the "qwen4moe" family, engine maya-qwen4moe, docs/QWEN4MOE_PLAN.md 3B).

maya.py runs the steps (the PC, the choices, the build, the download, the config) with its own helpers; this module
holds what is Qwen4's own, without importing maya.py, so that it is tested on a fake install (tools/
test_setup_qwen4moe.py):

  - the 22 GGUF quants of unsloth's repo the setup offers (NOT_OFFERED: BF16 is known but not offered) and the names
    Maya takes for them: the setup id "qwen4-ud-q4_k_xl", the quant's name "UD-Q4_K_XL" (--qwen4moe-quant),
    "Qwen4-35B-A3B-UD-Q4_K_XL"; tools/maya_quants.py's ids,
    names on screen and config names ("Qwen4-35B-A3B · UD-Q4_K_XL", maya-qwen4-ud-q4_k_xl.json) are the
    ones used - this module's own only where that module does not know the family;
  - the files, from the download manifest (MANIFEST, plan 8.1) with their sizes and sha256: a quant's numbered parts
    (its last part holds only the engram table, per_layer_token_embd.weight), the four engram tables of the repo's
    engram/ folder, the MTP file, the vision files (mmproj);
  - the options: another engram table instead of the quant's own last file (loaded with --ple; the quant's own table
    file is then not downloaded), the updated Q8_0 MTP file from Maya's repo (default) or the MTP block built into
    every main file, pictures with mmproj-F16 (the default, plan D9), BF16, F32 or none;
  - the quant suggested for a PC (plan D7), how a quant runs there (the fit planner's verdict: resident, hybrid,
    unified memory or drive - a quant is never refused as too big, it runs from the drive, slower - with the cache's
    memory at each context of the menu, 8K to the native 1M at 128K by default), the Q8_0 cache by default with F16
    the option (owner, 4 Dec 2026), an integrated-memory PC's budget, the disk space a download needs, the groups
    maya.py's offer_download downloads (one a folder of the repo), the tokenizer (serve/qwen4_tokenizer.py) and the
    config's arguments;
  - the calibration store (tools/qwen4moe_cal.py, src/qwen4moe/q4_cal.h): its path in the model folder, what this PC
    measured for the file (cal_summary, for the setup's output), and the expert profile a backend learned beside it -
    the numbers themselves stay the engine's, read at every start, so a recalibration needs no setup again.

A model folder mirrors the repo: <folder>/UD-Q4_K_XL/<parts>, <folder>/engram/, <folder>/MTP/, <folder>/mmproj-*.gguf,
so a folder that `hf download --local-dir` filled is used in place; a quant's parts straight in the folder are found
too.  The engine reads the GGUF files in place (--model, the first part): nothing is converted.

The manifest's form (tools/qwen/download_unsloth.json's conventions; any of these is read): "repo", "revision",
"license"; "files": {path in the repo: [bytes, sha256]}; "quants": {"UD-Q4_K_XL": {"folder"?, "files": {name or path:
[bytes, sha256]}, "table"?: "IQ4_NL"}}; "engram" / "mtp" / "vision": {"repo"?, "revision"?, "folder"?, "files": {...}}.
A file is told by its path: the quant's folder, engram-<TYPE>.gguf_file, mtp-*.gguf, mmproj-<TYPE>.gguf."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:      # (this module's folder: qwen4moe_cal.py)
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import qwen4moe_cal as cal_store  # noqa: E402  (the calibration store, src/qwen4moe/q4_cal.h)


# Maya's quant table (tools/maya_quants.py) is handed in by the Maya side: maya_quants registers itself here when it
# is imported (use_names), so this module imports nothing of Maya's (clean room, plan section 4).
_NAMES = None


def use_names(table) -> None:
    """Maya's quant table (tools/maya_quants.py): its names win where it knows the family."""
    global _NAMES
    _NAMES = table


def _q():
    """Maya's quant table if the Maya side has handed it in (use_names), else None."""
    return _NAMES


FAMILY = "qwen4moe"                       # maya.py's family, the config's installer.family
ENGINE = "maya-qwen4moe"                  # the build target and the engine binary's name
MODEL = "Qwen4-35B-A3B"                   # the model, the model folder's name, the files' prefix
SHOWN = "Qwen4-35B-A3B"                   # on screen, before the quant: "Qwen4-35B-A3B · UD-Q4_K_XL"
SEP = " · "
MODEL_NAME = "qwen4-35b-a3b"              # what the API reports
REPO = "unsloth/Qwen4-35B-A3B-GGUF"
LICENSE = "Apache-2.0"
# the download manifest (plan 8.1): every file the setup downloads, pinned by the repo's commit, size and sha256 -
# tools/maya_quants.py's QWEN4_MANIFEST, the one name the setup and the Models page's catalog read it by
MANIFEST = ROOT / "tools" / "qwen4" / "download.json"   # (tools/maya_quants.py QWEN4_MANIFEST names the same file)
TEMPLATE = ROOT / "tools" / "qwen4" / "chat_template.jinja"   # the model's own template, when a GGUF has none
PROFILE = ROOT / "data" / "expert-profile-qwen4moe.bin"         # the engine's starting expert profile, once shipped
DIR = cal_store.DIR_NAME                   # in the model folder: tokenizer/, the calibration store
CAL_NAME = cal_store.CAL_NAME
SOURCES = "sources.json"                  # beside tokenizer/: what it was made from

# the engine's flags for the optional files (the setup writes one only where the built engine lists it in --help)
PLE_FLAG, MTP_FLAG, MMPROJ_FLAG = "--ple", "--mtp", "--mmproj"
# The compute backends maya-qwen4moe is built with: the CPU reference always, and the GPU backends its build carries
# (src/qwen4moe/q4_main.cpp: --backend cuda / hip / sycl, one of them a build).  A build asks
# the built program itself (engine_backends, its --backends line); ENGINE_BACKENDS stands for a build not made yet.
ENGINE_BACKENDS = ("cpu", "cuda", "hip", "sycl")
GPU_BACKENDS = ("cuda", "hip", "sycl")     # what a --backend may name; the engine's own list is ENGINE_BACKENDS
BACKEND_OF = {"cuda": "cuda", "hip": "hip", "intel": "sycl"}    # maya.py's backend -> the engine's --backend
# the flags a user sets by hand in the config: a setup again keeps them (each takes one value)
KEPT_FLAGS = ("--cpu-threads", "--reserve-gb", "--prefill-chunk", "--eos", "--layer-split")

# unsloth's 22 offered quants (smallest first), ISTA-DASLab's 4 GSQ-RCO quants (smallest first, owner 7 Dec 2026),
# and BF16 (NOT_OFFERED).
ISTA_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
ISTA_QUANTS = ("GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")
SEPARATE_TABLE = frozenset(ISTA_QUANTS)   # weight shard only in its repo; n-gram table loaded via --ple from Maya's repo
# FITQ quants (FITQ 1.0, a trellis quant format; docs/qwen4moe/FITQ.md): one model.fitq a folder of Maya's own repo,
# holding the trunk, its MTP layer and the n-gram table - no --ple, and --mtp by fitq_mtp's VRAM rule (or when asked);
# pictures from the same mmproj file as the GGUF quants.  The manifest's "fitq" section pins them (repo, revision,
# every file's size and sha256).
FITQ_REPO = "peasantsmith/Qwen4-35B-A3B-FITQ"
FITQ_QUANTS = ("FITQ-4.0bpw",)
FITQ_MODEL_FILE = "model.fitq"
# The separate Q8_0 MTP drafter file (the GGUF quants' default, mtp_drafter) for a FITQ model too, in place of the MTP
# layer inside model.fitq: the engine takes --mtp beside a .fitq file (same tokens).  True: a FITQ setup defaults to
# it where the whole model fits in VRAM with it (fitq_mtp; owner, 9 Dec 2026) and takes the layer inside model.fitq
# otherwise (any expert outside VRAM on any card count, or no GPU info), while honouring an explicit --qwen4moe-mtp
# q8|builtin; False: never.
FITQ_MTP_FILE = True
QUANT_NAMES = ("UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ2_S", "UD-IQ2_M", "UD-Q2_K_XL",
               "UD-IQ3_XXS", "UD-IQ3_S", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-IQ4_NL", "UD-Q4_K_S", "UD-Q4_K_M",
               "UD-Q4_K_XL", "UD-Q5_K_S", "UD-Q5_K_M", "UD-Q5_K_XL", "UD-Q6_K", "UD-Q6_K_XL", "Q8_0", "UD-Q8_K_XL",
               *ISTA_QUANTS, "BF16", *FITQ_QUANTS)
# The quants of the repo the setup does not offer, and why.  The owner's decision of 4 Dec 2026: BF16 (113 GB to
# download, three parts) is not offered - the biggest quant Maya offers is UD-Q8_K_XL, and Q8_0 stays.  They stay in
# QUANT_NAMES: a name still parses (key_of, name_of, --qwen4moe-quant BF16 by hand), and a BF16 GGUF of a user's own
# still loads (--model qwen4 --model-dir <folder>).  OFFERED is what the setup's picker and download, the launcher's
# list and the Models page's catalog offer - tools/maya_quants.py reads this dict for its QWEN4_QUANTS.
NOT_OFFERED = {"BF16": "the owner's decision of 4 Dec 2026: the biggest quant offered is UD-Q8_K_XL - BF16 costs "
                       "113 GB to download and keeps nothing the Q8 files lose.  Not listed anywhere (no picker row, "
                       "no download offer); its files are still fetched when it is asked for by name"}
# The FITQ quants are live in every list (the picker, the download offer, the launcher's list, the Models page's
# catalog): FITQ_LIVE is the one switch (True: offered like the GGUF quants).  MAYA_QWEN4_FITQ=1 in the environment
# keeps working if FITQ_LIVE is turned off on a branch; held or not, a FITQ quant is set up when asked by its name
# (--model qwen4-fitq-4.0bpw, --qwen4moe-quant FITQ-4.0bpw), as BF16 is.
FITQ_LIVE = True
HELD = {} if FITQ_LIVE or os.environ.get("MAYA_QWEN4_FITQ", "").strip() == "1" else \
    {n: "held back until the owner's go: set up by its name only (MAYA_QWEN4_FITQ=1 lists it)" for n in FITQ_QUANTS}
# The order every list offers them in: the FITQ quants FIRST (owner, 8 Dec 2026: "we will add this new fitq quant to
# the top of the model picker and recommend it ahead of anything else"), then the GGUF quants smallest first.  Which
# one is pre-selected is recommend()'s - the one rule.
OFFERED = tuple([n for n in FITQ_QUANTS if n not in NOT_OFFERED and n not in HELD] +
                [n for n in QUANT_NAMES if n not in FITQ_QUANTS and n not in NOT_OFFERED and n not in HELD])
# the engram table each quant carries in its last part (unsloth: engram/README.md) or pairs with (ISTA-DASLab: Q8_0)
TABLES = ("IQ4_NL", "Q5_1", "Q8_0", "BF16")
BUNDLED_TABLE = {**{n: "IQ4_NL" for n in QUANT_NAMES[:15]}, "UD-Q5_K_S": "Q5_1", "UD-Q5_K_M": "Q5_1",
                 "UD-Q5_K_XL": "Q5_1", "UD-Q6_K": "Q8_0", "UD-Q6_K_XL": "Q8_0", "Q8_0": "Q8_0", "UD-Q8_K_XL": "Q8_0",
                 **{n: "Q8_0" for n in ISTA_QUANTS}, "BF16": "BF16", **{n: "FITQ" for n in FITQ_QUANTS}}
MTP_CHOICES = ("builtin", "q8")           # the block inside the main file, or the updated Q8_0 MTP file (default)
DEFAULT_MTP = "q8"                        # updated MTP weights (2026-12-07) from Maya's repo: the GGUF quants' default
#                                           (a FITQ quant's default is fitq_mtp: the file where the whole model fits in
#                                            VRAM with it, else fitq_default_mtp - the layer inside model.fitq)
VISION_CHOICES = ("F16", "BF16", "F32", "off")
DEFAULT_VISION = "F16"                    # (plan D9: Volta has no BF16, F32 doubles the size for no gain)
# Pictures in a --serve config: the engine reads the vision projector there (--mmproj, the Qwen3-VL tower on its CPU,
# src/qwen4moe/q4_serve.cpp) and the server sends a chat's pictures as GENI (serve/qwen4moe_vision.py).  The setup
# downloads the projector (mmproj-F16.gguf by default, plan D9) and writes --mmproj into the config; without the file
# a served model reads text only.  False would take the flag out of the configs again (--no-vision, or a setup that
# finds a projector it cannot use).
SERVE_VISION = True
DEFAULT_QUANT = "UD-Q4_K_XL"
SUGGESTED_TOP = "UD-Q8_K_XL"              # (the largest the setup suggests, and offers: not BF16, NOT_OFFERED)
# the room beside the main file in the GPUs' memory at the default context (plan D7's starting points: one V100 32 GB
# takes UD-Q4_K_XL, 24.7 GB, not UD-Q5_K_S, 25.9 GB), and what each further 32K tokens of context adds - until the
# fit planner (tools/qwen4moe_fit.py) and Step 9's measurements replace them
ROOM_GB = 5.8                             # runtime, work buffers and the vision tower's room beside the main file
KV_PER_32K = {"f16": 0.71, "q8": 0.39}    # GiB a 32K context's cache takes (GPU_DESIGN 2.5: 22.7 / 12.3 KB a token)
CONTEXT_FLOOR = 262144                    # (plan D7: the quant suggested leaves room for a 256K context)
RAM_HEADROOM_GB = 6.0                     # (the RAM left to the OS when experts are kept in RAM)
APU_RAM_SHARE = 0.08                      # an integrated-memory PC keeps max(8 GiB, 8% of the RAM) (owner, 4 Dec 2026)
# (owner, 4 Dec 2026: the context menu - 8K to the model's native 1M - with 128K the default)
CONTEXTS = (8192, 32768, 65536, 131072, 262144, 524288, 1048576)
DEFAULT_CONTEXT = 131072
# (owner, 4 Dec 2026: int8 / Q8_0 rows are the default cache for qwen4moe; F16 stays the option)
DEFAULT_KV = "q8"
KV_CHOICES = ("q8", "f16")
# sampling and effort when tools/maya_quants.py has none for the family: Qwen/Qwen4-35B-A3B's card, thinking mode
# (temperature 1.0, top_p 0.95, top_k 20, min_p 0); the template's default effort, high
DEFAULTS = ({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}, "high")

SPLIT_RX = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
TABLE_RX = re.compile(r"engram-([A-Za-z0-9_]+)\.gguf(?:_file)?$")
MMPROJ_RX = re.compile(r"^mmproj-([A-Za-z0-9_]+)\.gguf$")
FLAG_RX = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")


class Refused(Exception):
    """A setup that cannot go on: why, and what to do (maya.py's fail)."""

    def __init__(self, why: str, hint: str | None = None):
        super().__init__(why)
        self.why, self.hint = why, hint


class Pin(NamedTuple):
    size: int
    sha256: str | tuple[str, ...]
    repo: str
    revision: str


class Want(NamedTuple):
    """A file the setup needs: its path in the repo, its place on this PC, its pin; role: part, table, mtp, mmproj."""
    role: str
    hub: str
    local: Path
    pin: Pin


def _known():
    """tools/maya_quants.py when it knows the family (its names win), else None."""
    Q = _q()
    return Q if Q is not None and FAMILY in getattr(Q, "FAMILIES", ()) else None


# ---------------------------------------------------------------------------------------------------- names
def key_of(text) -> str | None:
    """A quant's key ("ud-q4_k_xl") from any name Maya takes for it, or None: the key, the quant's name
    ("UD-Q4_K_XL"), the setup id ("qwen4-ud-q4_k_xl"), the file prefix ("Qwen4-35B-A3B-UD-Q4_K_XL"), any case."""
    low = str(text or "").strip().lower()
    Q = _known()
    got = Q.qwen4_key(low) if Q is not None and hasattr(Q, "qwen4_key") else None
    if got:                                            # (also unsloth's Hugging Face name, repo:quant)
        return got
    for prefix in (MODEL.lower() + "-", "qwen4moe-", "qwen4-"):
        if low.startswith(prefix):
            low = low[len(prefix):]
            break
    return low if low in {n.lower() for n in QUANT_NAMES} else None


def name_of(key) -> str | None:
    """The quant's name in the repo ("UD-Q4_K_XL", "GSQ-RCO-IQ2_S") for its key, or None."""
    return next((n for n in QUANT_NAMES if n.lower() == str(key or "").lower()), None)


def maker_of(key) -> str:
    """Who published a Qwen4 quant ("ISTA-DASLab" for GSQ-RCO-*, "peasantsmith" for the FITQ quants in Maya's own
    repo, else "unsloth")."""
    n = name_of(key)
    return "ISTA-DASLab" if n in ISTA_QUANTS else "peasantsmith" if n in FITQ_QUANTS else "unsloth"


def is_fitq(key) -> bool:
    """Whether a quant (any of its names) is a FITQ one."""
    return name_of(key) in FITQ_QUANTS or name_of(key_of(key)) in FITQ_QUANTS


def fitq_folder(name: str) -> str:
    """A FITQ quant's folder in its repo (and under the model folder): Qwen4-35B-A3B-FITQ-4.0bpw."""
    return f"{MODEL}-{name}"


MODEL_IDS = ("qwen4", "qwen4moe", MODEL.lower(), "qwen4-35b", "qwen4-a3b")


def resolve(text) -> tuple | None:
    """(FAMILY, key) for a name on maya.py's command line (key None: the model, its files then asked), or None."""
    low = str(text or "").strip().lower()
    Q = _known()
    hit = Q.resolve(low) if Q is not None else None
    if hit and hit[0] == FAMILY:
        return hit
    if low in MODEL_IDS:
        return FAMILY, None
    k = key_of(low) if low.startswith(("qwen4-", "qwen4moe-")) else None
    return (FAMILY, k) if k else None


def setup_id(key) -> str:
    """The quant's setup id (--model): tools/maya_quants.py's, else "qwen4-<key>"."""
    Q = _known()
    got = Q.setup_id(FAMILY, str(key).lower()) if Q is not None else None
    return got or f"qwen4-{str(key).lower()}"


def config_stem(key) -> str:
    """The config's file name without .json: tools/maya_quants.py's, else "maya-qwen4-<key>" (a GGUF of the user's
    own: "maya-qwen4")."""
    Q = _known()
    got = Q.config_stem(FAMILY, str(key).lower() if key else None) if Q is not None else None
    return got or (f"maya-qwen4-{str(key).lower()}" if key else "maya-qwen4")


def shown(key=None, gb: float | None = None) -> str:
    """The files as users see them, "Qwen4-35B-A3B · UD-Q4_K_XL (37 GB)" (tools/maya_quants.py's shown, else this
    module's own); no key: the model."""
    Q = _known()
    if Q is not None:
        return Q.shown(FAMILY, str(key).lower() if key else None, gb)
    what = name_of(key) if key else None
    return (SHOWN + SEP + what if what else SHOWN) + (f" ({gb:.0f} GB)" if gb else "")


def ids() -> list:
    """Every offered quant's setup id, the smallest first (NOT_OFFERED: none of those)."""
    return [setup_id(n.lower()) for n in OFFERED]


def defaults(inst: dict) -> tuple:
    """(sampling, reasoning_effort) for the config: tools/maya_quants.py's for the family once it has them, else the
    model card's (DEFAULTS); copies."""
    Q = _known()
    if Q is not None and FAMILY in getattr(Q, "MODEL_DEFAULTS", {}):
        return Q.model_defaults({"installer": inst, "exe": ENGINE})
    return dict(DEFAULTS[0]), DEFAULTS[1]


# ---------------------------------------------------------------------------------------------------- the manifest
def load_manifest(path=None) -> dict:
    """The download manifest ({} when it is not there yet or cannot be read)."""
    try:
        data = json.loads(Path(path or MANIFEST).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def published(man: dict) -> bool:
    """Whether the setup may download from the manifest: it names the repo and the commit (40 hex digits)."""
    return bool(man.get("repo")) and bool(re.fullmatch(r"[0-9a-f]{40}", str(man.get("revision") or "")))


def _pin(value, repo: str, revision: str) -> Pin | None:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        size, sha = value[0], value[1]
    elif isinstance(value, dict):
        size, sha = value.get("size", value.get("bytes")), value.get("sha256", value.get("sha"))
    else:
        return None
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        return None
    if isinstance(sha, str):
        if not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
            return None
        norm: str | tuple[str, ...] = sha.lower()
    elif isinstance(sha, (list, tuple)) and sha and all(isinstance(x, str) and re.fullmatch(r"[0-9a-fA-F]{64}", x) for x in sha):
        norm = sha[0].lower() if len(sha) == 1 else tuple(x.lower() for x in sha)
    else:
        return None
    return Pin(size, norm, repo, revision)


def pinned(man: dict) -> dict:
    """{path in the repo: Pin} for every file the manifest pins with a size and a sha256.  "side" names the files
    that come from another repo than the weights' (Maya's own copy of the side files: the engram tables, the MTP
    file, the vision files): its repo and revision are the ones the setup downloads those files from."""
    repo, rev = str(man.get("repo") or REPO), str(man.get("revision") or "")
    out: dict = {}

    def take(files, folder: str, r: str, v: str):
        for name, value in (files or {}).items() if isinstance(files, dict) else ():
            p = _pin(value, r, v)
            if p is not None:
                out[name if "/" in name or not folder else f"{folder}/{name}"] = p
    sources = man.get("sources") if isinstance(man.get("sources"), dict) else {}
    for name, value in (man.get("files") or {}).items() if isinstance(man.get("files"), dict) else ():
        src = sources.get(name) if isinstance(sources.get(name), dict) else {}
        take({name: value}, str(src.get("folder", man.get("folder") or "")), str(src.get("repo") or repo),
             str(src.get("revision") or rev))
    for qname, q in (man.get("quants") or {}).items() if isinstance(man.get("quants"), dict) else ():
        if isinstance(q, dict):
            take(q.get("files"), str(q.get("folder", qname)), str(q.get("repo") or repo), str(q.get("revision") or rev))
    for section, folder in (("engram", "engram"), ("mtp", "MTP"), ("vision", "")):
        s = man.get(section)
        if isinstance(s, dict):
            take(s.get("files"), str(s.get("folder", folder)), str(s.get("repo") or repo),
                 str(s.get("revision") or rev))
    side = man.get("side")
    if isinstance(side, dict) and re.fullmatch(r"[0-9a-f]{40}", str(side.get("revision") or "")):
        take(side.get("files"), "", str(side.get("repo") or repo), str(side["revision"]))
    drafter = man.get("mtp_drafter")
    if isinstance(drafter, dict) and re.fullmatch(r"[0-9a-f]{40}", str(drafter.get("revision") or "")):
        take(drafter.get("files"), str(drafter.get("folder", "MTP")), str(drafter.get("repo") or repo),
             str(drafter["revision"]))
    fitq = man.get("fitq")
    if isinstance(fitq, dict) and re.fullmatch(r"[0-9a-f]{40}", str(fitq.get("revision") or "")):
        for qname, q in (fitq.get("quants") or {}).items() if isinstance(fitq.get("quants"), dict) else ():
            if isinstance(q, dict) and qname in FITQ_QUANTS:
                take(q.get("files"), str(q.get("folder", fitq_folder(qname))), str(q.get("repo") or fitq.get("repo")
                                                                                     or FITQ_REPO),
                     str(q.get("revision") or fitq["revision"]))
    return out


def fitq_default_mtp() -> str:
    """A FITQ setup's fallback MTP choice when the PC cannot be weighed (no GPU memory information, or a FITQ model
    with no planner row): the layer inside model.fitq.  Where the PC can be weighed, fitq_mtp() picks the Q8_0 drafter
    file when the whole model fits in VRAM with it and the layer inside model.fitq otherwise (owner, 9 Dec 2026)."""
    return "builtin"


def _fitq_outside_vram(plan: dict, n_expert: int) -> int:
    """How many routed experts stay outside VRAM in a fit planner result (0 when every layer is resident)."""
    return sum((g["layers"][1] - g["layers"][0] + 1) * max(0, n_expert - int(g.get("experts_per_layer", 0)))
               for g in (plan.get("gpus") or []) if not g.get("unused") and g.get("layers"))


def fitq_mtp(name: str, vrams: list, ram_gb: float, ctx: int = DEFAULT_CONTEXT, kv: str = DEFAULT_KV,
             unified: bool = False, ram_total_gb: float | None = None, asked: str | None = None) -> tuple:
    """(the MTP choice for a FITQ quant on this PC, why).  Default (asked None; owner, 9 Dec 2026): the Q8_0 drafter
    file where the whole model fits in VRAM (or unified memory) with it, and the layer inside model.fitq otherwise
    (any routed expert outside VRAM on any card count, or no GPU information to weigh).  Asked "builtin": the layer
    inside model.fitq.  Asked "q8": the Q8_0 drafter file wherever the planner places the model with it in VRAM and
    RAM (a small card included: its expert layer goes through the same tiers), saying so when it changes the mode, or
    the layer when the file would leave part of the model on the drive.  FITQ_MTP_FILE off: always the layer."""
    if asked == "builtin":
        return "builtin", "the MTP layer inside model.fitq, as asked"
    if not FITQ_MTP_FILE:
        return "builtin", "the MTP layer inside model.fitq"
    if asked is None and not any(float(v or 0) > 0 for v in (vrams or [])):
        return fitq_default_mtp(), "the MTP layer inside model.fitq: no GPU memory information to weigh"
    try:
        import qwen4moe_fit as QF
        hw = _fitq_hw(vrams, ram_gb, unified, ram_total_gb)
        filed = QF.fit(hw, name, int(ctx), kv=kv_of(kv), mtp="file")
        inside = QF.fit(hw, name, int(ctx), kv=kv_of(kv), mtp="main") if asked == "q8" else None
    except (ValueError, OSError, KeyError) as e:
        if asked == "q8":
            return "q8", f"the Q8_0 MTP file, as asked (not planned: {e})"
        return fitq_default_mtp(), f"the MTP layer inside model.fitq (not planned: {e})"
    if asked == "q8":
        if not filed["fits"] and inside["fits"]:
            return "builtin", ("the MTP layer inside model.fitq: the Q8_0 MTP file asked for would leave part of the "
                               "model on the drive on this PC")
        if filed["mode"] != inside["mode"]:
            return "q8", (f"the Q8_0 MTP file, as asked: it makes it {filed['mode_name']} instead of "
                          f"{inside['mode_name']} on this PC (the layer inside model.fitq needs about 0.9 GB less VRAM)")
        return "q8", f"the Q8_0 MTP file, as asked ({filed['mode_name']} with it)"
    if filed["fits"] and filed["mode"] == "gpu":
        return "q8", "the Q8_0 MTP file: the whole model fits in VRAM with it"
    if filed["fits"] and filed["mode"] == "unified":
        return "q8", "the Q8_0 MTP file: the whole model fits in unified memory with it"
    out_exp = _fitq_outside_vram(filed, QF.load_table()["geometry"]["n_expert"])
    if out_exp > 0:
        return "builtin", (f"the MTP layer inside model.fitq: {out_exp} "
                           f"{'expert' if out_exp == 1 else 'experts'} would stay outside VRAM")
    if filed["mode"] == "cpu":
        return "builtin", "the MTP layer inside model.fitq: the model runs on the CPU, not in VRAM"
    pool = "unified memory" if unified else "VRAM"
    return "builtin", f"the MTP layer inside model.fitq: the whole model does not fit in {pool} with the Q8_0 MTP file"


def fitq_entry(man: dict, name: str) -> dict:
    """A FITQ quant's record in the manifest's "fitq" section ({} when there is none)."""
    q = ((man.get("fitq") or {}).get("quants") or {}).get(name) if isinstance(man.get("fitq"), dict) else None
    return q if isinstance(q, dict) else {}


def fitq_files(pins: dict, name: str) -> list:
    """A FITQ quant's files in its repo, model.fitq first and its tokenizer and config files after it ([] when the
    manifest does not pin model.fitq)."""
    folder = fitq_folder(name)
    main = f"{folder}/{FITQ_MODEL_FILE}"
    if main not in pins:
        return []
    return [main] + sorted(p for p in pins if p.rpartition("/")[0] == folder and p != main)


def quant_parts(pins: dict, name: str) -> list:
    """A quant's files in the repo, part 1 first ([] when the manifest does not pin all of them).
    Quants in SEPARATE_TABLE (ISTA-DASLab GSQ-RCO) ship only parts 1..count-1 at the repo root and pair with a separate
    n-gram table in pins (from Maya's repo)."""
    if name in FITQ_QUANTS:                         # (model.fitq alone: its folder's other files are not parts)
        files = fitq_files(pins, name)
        return files[:1]
    stem = f"{MODEL}-{name}"
    mine = [p for p in pins if p.endswith(".gguf") and (
        p.rpartition("/")[0] == name or
        (not p.rpartition("/")[0] and (p == f"{stem}.gguf" or (p.startswith(f"{stem}-") and SPLIT_RX.search(p[len(stem):])))))]
    if len(mine) == 1 and not SPLIT_RX.search(mine[0]):
        return mine
    numbered = {}
    for p in mine:
        m = SPLIT_RX.search(p)
        if m:
            numbered[(int(m.group(1)), int(m.group(2)))] = p
    counts = {c for _, c in numbered}
    if len(counts) != 1:
        return []
    count = counts.pop()
    have = sorted(n for n, _ in numbered)
    if have == list(range(1, count + 1)):
        return [numbered[(i, count)] for i in range(1, count + 1)]
    if name in SEPARATE_TABLE and count > 1 and have == list(range(1, count)):
        if table_path(pins, BUNDLED_TABLE.get(name, "")) is None:
            return []
        return [numbered[(i, count)] for i in range(1, count)]
    return []


def listed(man: dict) -> list:
    """The quants the setup offers whose files the manifest pins (NOT_OFFERED: none of those)."""
    pins = pinned(man)
    return [n for n in OFFERED if quant_parts(pins, n)]


def bundled_table(man: dict, name: str) -> str | None:
    """The engram table type a quant's last part carries (or pairs with, for SEPARATE_TABLE)."""
    q = (man.get("quants") or {}).get(name) if isinstance(man.get("quants"), dict) else None
    return (q or {}).get("table") or (q or {}).get("ngram_type") or BUNDLED_TABLE.get(name)


def table_path(pins: dict, table: str) -> str | None:
    """The engram table file of a type in the repo (engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file), or None."""
    return next((p for p in pins if (m := TABLE_RX.search(p.rpartition("/")[2])) and m.group(1) == table), None)


def mtp_drafter_pending(man: dict) -> bool:
    """Whether the updated MTP drafter section has a file entry whose HF revision is still a placeholder."""
    drafter = man.get("mtp_drafter") if isinstance(man, dict) else None
    if not isinstance(drafter, dict) or not drafter.get("files"):
        return False
    return not re.fullmatch(r"[0-9a-f]{40}", str(drafter.get("revision") or ""))


def mtp_path(pins: dict, man: dict | None = None) -> str | None:
    """The MTP file to draft with: the updated drafter (MTP/mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf) first, then Q8_0."""
    drafter = man.get("mtp_drafter") if isinstance(man, dict) else None
    if isinstance(drafter, dict) and isinstance(drafter.get("files"), dict) and not mtp_drafter_pending(man):
        folder = str(drafter.get("folder", "MTP"))
        for name in drafter["files"]:
            hub = name if "/" in name or not folder else f"{folder}/{name}"
            if hub in pins:
                return hub
    found = sorted(p for p in pins if p.rpartition("/")[2].startswith("mtp-") and p.endswith(".gguf"))
    for tag in ("20261207", "Q8_0"):
        hit = next((p for p in found if tag in p), None)
        if hit is not None:
            return hit
    return found[0] if found else None


def mmproj_path(pins: dict, kind: str) -> str | None:
    """The vision file of a type (mmproj-F16.gguf), or None."""
    return next((p for p in pins if (m := MMPROJ_RX.match(p.rpartition("/")[2])) and m.group(1) == kind), None)


def main_gb(man: dict, name: str) -> float | None:
    """A quant's main files without its table (what sits in the GPUs), GB."""
    pins = pinned(man)
    parts = quant_parts(pins, name)
    if not parts:
        return None
    if name in FITQ_QUANTS:                         # (model.fitq less its n-gram table: the table stays on the host)
        table = int((fitq_entry(man, name).get("bytes") or {}).get("table") or 0)
        return (pins[parts[0]].size - table) / 1e9
    if name in SEPARATE_TABLE:
        return sum(pins[p].size for p in parts) / 1e9
    return sum(pins[p].size for p in parts[:-1]) / 1e9 if len(parts) > 1 else pins[parts[0]].size / 1e9


def download_gb(man: dict, name: str) -> float | None:
    """A quant's files, its table included, GB."""
    pins = pinned(man)
    parts = quant_parts(pins, name)
    if not parts:
        return None
    if name in FITQ_QUANTS:                         # (model.fitq and its small files; the table is inside)
        return sum(pins[p].size for p in fitq_files(pins, name)) / 1e9
    total = sum(pins[p].size for p in parts)
    if name in SEPARATE_TABLE:
        hub = table_path(pins, bundled_table(man, name) or "")
        if hub is None:
            return None
        total += pins[hub].size
    return total / 1e9


# ---------------------------------------------------------------------------------------------------- choices
def kv_of(value, prev=None) -> str:
    """The cache format a setup runs and writes: "q8" (int8 / Q8_0 rows, the default - owner, 4 Dec 2026) or "f16"
    (the option).  None: `prev`, else the default."""
    v = str(value if value not in (None, "") else (prev or DEFAULT_KV)).lower()
    if v in ("q8", "q8_0", "int8", "8bit", "8-bit"):
        return "q8"
    if v in ("f16", "fp16", "half"):
        return "f16"
    raise Refused(f"the cache's format {value!r}: Q8 (int8, the default) or F16",
                  "Q8 is smaller (about half the memory of F16), F16 the sharper one")


# These engine options form one profile. A format override replaces the whole group,
# including per-side overrides which would otherwise take precedence over --kv.
KV_PROFILE_FLAGS = ("--kv", "--k", "-k", "--v", "-v", "--kv-tail", "--kv-tail-tokens", "--kv-kvarn-iters",
                    "--kv-streaming", "--kv-resident", "--kv-prefetch", "--kv-host-dma", "--kv-host-register")
KV_FORMAT_FLAGS = ("--kv", "--k", "-k", "--v", "-v")


def custom_kv_args(args) -> list:
    """Engine-only profile in its original order, or [] for the setup's ordinary Q8/F16 settings."""
    a = [str(x) for x in args or []]
    pairs = []
    i = 0
    while i < len(a):
        if a[i] in KV_PROFILE_FLAGS and i + 1 < len(a):
            pairs.append((a[i], a[i + 1]))
            i += 2
        else:
            i += 1
    streaming_off = False
    for f, v in pairs:
        if f == "--kv-streaming":
            streaming_off = v.lower() == "off"

    def is_custom(flag: str, val: str) -> bool:
        lv = val.lower()
        if flag == "--kv":
            return lv in ("f32", "q4_0", "q4", "k8v4") or bool(re.fullmatch(r"kvarn[2-8]", lv))
        if flag == "--kv-streaming" and lv == "off":
            return False
        if flag == "--kv-resident" and (streaming_off or lv == "0"):
            return False
        return True

    if any(is_custom(f, v) for f, v in pairs):
        return [x for pair in pairs for x in pair]
    return []


def kv_in_args(args, default: str = DEFAULT_KV) -> str:
    """Planner format. Use the default as a reference for an engine-only profile."""
    if custom_kv_args(args):
        return kv_of(default)
    a = [str(x) for x in args or []]
    return kv_of(a[a.index("--kv") + 1], default) if "--kv" in a[:-1] else kv_of(default)


def room_gb(ctx: int, kv: str = DEFAULT_KV) -> float:
    """The GPU memory the context and the engine's buffers take beside the main file (D7's room): the cache grows with
    the context, 0.71 GiB a 32K in F16 rows and 0.39 in Q8_0 (GPU_DESIGN 2.5)."""
    return ROOM_GB + KV_PER_32K[kv_of(kv)] * max(1, int(ctx)) / 32768


def apu_margin_gb(ram_gb: float) -> float:
    """What an integrated-memory PC keeps for the OS and the other programs: max(8 GiB, 8% of the RAM)
    (owner, 4 Dec 2026)."""
    return max(8.0, APU_RAM_SHARE * float(ram_gb or 0))


def apu_budget_gb(gpu_free_gb, ram_gb: float) -> float:
    """An integrated-memory PC's budget (owner, 4 Dec 2026): min(the GPU's free memory, the RAM free less
    max(8 GiB, 8% of the RAM)) - one pool, and one copy of the experts in it."""
    return max(0.0, min(float(gpu_free_gb or 0), float(ram_gb or 0) - apu_margin_gb(ram_gb)))


def hw_of(vrams, ram_gb: float, unified: bool = False):
    """The fit planner's hardware record (tools/qwen4moe_fit.py) from the figures the setup has: each GPU's free
    memory and the RAM - no second reserve taken (ling_memory and apu_budget_gb already took it)."""
    import qwen4moe_fit as QF
    gpus = [{"vram_gib": max(float(v or 0), 0.0), "vendor": "amd" if unified else "nvidia", "reserve_mib": 0,
             "name": ""} for v in (vrams or [])]
    return QF.make_hw(gpus, ram_gb, unified=unified, os_name="linux", reserve_mib=0)


def engine_cards(vrams) -> list:
    """The graphics memory the engine's GPU backend plans on: every selected card (src/qwen4moe/q4_dev_backend.cpp
    splits the model's layers across 1..N cards and keeps any overflow experts in RAM).  Integrated-memory PCs count
    one budget already (fit_verdict's unified branch)."""
    return [float(v or 0) for v in (vrams or [])]


def cache_bytes(ctx: int, kv: str = DEFAULT_KV, quant: str | None = None, parallel: int = 1, table=None) -> int:
    """The cache a context of ctx tokens asks for, bytes: 10 attention layers x 2 KV heads x 256 x 2 (K and V) x the
    format, the indexer's keys and the fixed DeltaNet state, plus the MTP layer's cache (docs/qwen4moe/GPU_DESIGN.md
    2.5, the CPU backend's count) - from the fit planner, which counts them layer by layer."""
    import qwen4moe_fit as QF
    try:
        g = (QF.load_model(quant, table) if quant else
             {"geometry": (QF.load_table(table) if table else QF.load_table())["geometry"]})["geometry"]
        return QF.engine_cache_bytes(g, int(ctx), max(1, int(parallel)), kv_of(kv))["total"]
    except (ValueError, OSError, KeyError):
        return int(KV_PER_32K[kv_of(kv)] * (1 << 30) * max(1, int(ctx)) / 32768) + 66 * (1 << 20)


def fit_verdict(key, vrams, ram_gb: float, ctx: int, kv: str = DEFAULT_KV, unified: bool = False,
                ram_total_gb: float | None = None, parallel: int = 1, table=None, mtp: str = "main") -> dict:
    """How the quant runs on this PC, as the setup and the Models page say it (owner, 4 Dec 2026): the mode's name -
    resident, hybrid, unified memory or drive - with a rough speed note, and the memory the context needs.  A quant
    that fits neither the VRAM nor the RAM is never refused: it runs in "drive" mode, slower (its experts read from
    the disk).  The cards are engine_cards' - every card the setup picked (the GPU backend splits layers across them).
    unified: an integrated-memory PC, whose budget is apu_budget_gb.  Returns {"mode", "mode_name",
    "speed", "cache_bytes", "cache_gb", "ssd_gb", "line", "fits", "runs", "quant"}."""
    import qwen4moe_fit as QF
    name = name_of(key) or str(key)
    if unified:
        budget = apu_budget_gb(max([float(v or 0) for v in vrams] or [0.0]),
                               float(ram_total_gb if ram_total_gb is not None else ram_gb))
        hw = hw_of([budget], budget, unified=True)
        hw["ram_gib"] = float(ram_total_gb if ram_total_gb is not None else ram_gb)
    else:
        hw = hw_of(engine_cards(vrams), ram_gb)
    try:
        p = QF.fit(hw, name, int(ctx), parallel=parallel, kv=kv_of(kv), table=table, mtp=mtp)
    except (ValueError, OSError) as e:      # (a GGUF of the user's own: the planner has no table row for it)
        cache = cache_bytes(ctx, kv, None, parallel, table)
        return {"quant": name, "mode": None, "mode_name": None, "speed": "", "cache_bytes": cache,
                "cache_gb": cache / 1e9, "ssd_gb": 0.0, "fits": None, "runs": None, "line": "", "why": str(e)}
    cache = p["cache"]["total"] if p["cache"] else 0
    line = f"{p['mode_name']}, {p['speed']}"
    return {"quant": p["quant"], "mode": p["mode"], "mode_name": p["mode_name"], "speed": p["speed"],
            "cache_bytes": cache, "cache_gb": cache / 1e9, "ssd_gb": p["ssd_bytes"] / 1e9, "fits": p["fits"],
            "runs": p["runs"], "line": line, "why": p["why"], "plan": p}


def context_note(vrams, ram_gb: float, key, ctx: int, kv: str = DEFAULT_KV, unified: bool = False,
                 ram_total_gb: float | None = None, parallel: int = 1, table=None) -> str:
    """The context menu's note for one context: the memory its cache needs, and how the quant runs there (the mode's
    name) where a quant is known - "1.82 GB cache" for a GGUF of the user's own, which has no table row to plan with
    (review, 4 Dec 2026: the note used to end ", None")."""
    v = fit_verdict(key, vrams, ram_gb, ctx, kv, unified, ram_total_gb, parallel=parallel, table=table)
    gb, mode = v["cache_gb"], v["mode_name"]
    return f"{gb:.2f} GB cache, {mode}" if gb and mode else f"{gb:.2f} GB cache" if gb else (mode or "")


def context_notes(vrams, ram_gb: float, key=None, kv: str = DEFAULT_KV, unified: bool = False,
                  ram_total_gb: float | None = None, table=None) -> dict:
    """The context menu's note for each context: the memory its cache needs and how the quant runs there (context_note)
    - owner, 4 Dec 2026."""
    return {n: context_note(vrams, ram_gb, key, n, kv, unified, ram_total_gb, table=table) for n in CONTEXTS}


def where_text(mode: str | None, gpus: bool = True) -> str:
    """Where a quant runs, in the words the picker and the setup's lines use ("runs " + this): on the GPU, on the GPU +
    RAM (the experts the VRAM does not hold in RAM), in unified memory, on the CPU where the PC has no GPU the engine
    computes on - and from the drive, slower, where neither memory holds it (owner, 4 Dec 2026: a quant is never
    refused as too big).  mode: the fit planner's (fit_verdict's "mode")."""
    if mode == "drive":
        return "from the drive, slower"
    if not gpus:
        return "on the CPU"
    return {"gpu": "on the GPU", "gpu+ram": "on the GPU + RAM", "unified": "in unified memory",
            "cpu": "on the CPU"}.get(str(mode or ""), "")


def page_data(cfg: dict, fam: str, cur: dict, picked, machine_gpus, ram_gb, apu_gib=None) -> dict:
    """The Models page's Qwen4 figures for a config - {"qwen4moe_kv_bytes" (the cache's bytes a context token, by
    format), "qwen4moe_fit" (at each context the page offers, how the model runs there: the mode's name and its speed
    note - owner, 4 Dec 2026)} - and {} for a config of any other family, so serve/models.py asks Qwen4's own module
    without a branch of its own.  picked: the config's GPU indices; machine_gpus(backend): the PC's cards (serve/
    models.py's); ram_gb(): this PC's RAM in GiB; apu_gib(cards): a unified-memory card's figure for the model
    (maya.hy4_apu_gib, optional).  The PC's own backend is asked, not the engine's: a config whose engine computes on
    the CPU (its build has no backend for this card, or the PC has no GPU) must not hide the card the fit is about
    (review, 4 Dec 2026).  A quant is never shown as too big: "drive" says the experts are read from the disk, slower."""
    if fam != FAMILY:
        return {}
    import qwen4moe_fit as QF
    back = str(cfg.get("backend") or "cuda").lower()   # (what Maya's setup would use on this PC)
    cards = [g for g in machine_gpus(back) if g.get("index") in picked]
    ram = float(ram_gb() or 0.0)
    unified = any(QF.is_unified(g) for g in cards)
    vrams = []
    for g in cards:
        if not QF.is_unified(g):
            vrams.append(float(g.get("vram_gb") or 0))
            continue
        # (a unified card: the PC's one memory less the margin, inside the driver's limit - maya.hy4_apu_gib; its
        #  sysfs carve-out, 0.5-2 GiB on a Strix Halo, is no figure for the model - review, 4 Dec 2026)
        fig = float(apu_gib([g]) or 0.0) if apu_gib else 0.0
        vrams.append(fig or apu_budget_gb(max(float(g.get("vram_gb") or 0), ram), ram))
    vrams = vrams or [0.0] * len(picked)
    ctxs = sorted({*CONTEXTS, int(cur.get("context") or 0)} - {0})
    key = config_key(cfg)
    fits = {}
    for k in KV_CHOICES:
        fits[k] = {}
        for c in ctxs:
            v = fit_verdict(key, vrams, ram, c, k, unified=unified, ram_total_gb=ram)
            fits[k][str(c)] = {kk: v[kk] for kk in ("mode", "mode_name", "speed", "cache_gb", "fits", "runs")}
    tab = QF.load_table()
    rates = {k: QF.engine_cache_bytes(tab["geometry"], 4096, 1, k)["per_token"] for k in KV_CHOICES}
    out = {"qwen4moe_kv_bytes": rates}
    if key:                          # (a GGUF of the user's own: no table row to plan with, the page says nothing)
        out["qwen4moe_fit"] = fits
    return out


def config_key(cfg: dict):
    """The setup's key of a config's files (tools/maya_quants.py's config_key when Maya handed its table in), else the
    installer record's own."""
    q = _q()
    if q is not None and hasattr(q, "config_key"):
        return q.config_key(cfg)
    return ((cfg.get("installer") or {}).get("qwen4moe_quant") or None)


def _fitq_hw(vrams: list, ram_gb: float, unified: bool, ram_total_gb):
    """The fit planner's hardware record, as suggested() builds it from the host's own figures."""
    if unified:
        tot = ram_total_gb or ram_gb
        return hw_of([apu_budget_gb(max([float(v or 0) for v in vrams] or [0.0]), tot)], tot, unified=True)
    return hw_of(engine_cards(vrams), ram_gb)


def fitq_need_gb(man: dict, name: str, model_dir=None) -> float:
    """GB a FITQ quant's download still needs on this PC: its pinned files not whole in model_dir (all of them
    without a folder)."""
    pins = pinned(man)
    files = fitq_files(pins, name)
    if model_dir is None:
        return sum(pins[h].size for h in files) / 1e9
    return sum(pins[h].size for h in files if not part_here(pins, h, model_dir)) / 1e9


def recommend(man: dict, vrams: list, ram_gb: float, ctx: int = DEFAULT_CONTEXT, kv: str = DEFAULT_KV,
              unified: bool = False, ram_total_gb: float | None = None, disk_free_gb: float | None = None,
              model_dir=None) -> dict:
    """THE recommendation rule - the one place every list asks (the setup's quant and model questions, --check, the
    Models page).  Owner, 8 Dec 2026: the FITQ quant is listed first and recommended ahead of anything else; my reading,
    asked of the owner: never recommend a model that cannot load.  So:
      1. a FITQ quant the setup offers (OFFERED: FITQ_LIVE, or MAYA_QWEN4_FITQ=1) is the recommendation wherever the fit
         planner places it in this PC's memory - VRAM and RAM, one unified pool, or the CPU's RAM - with nothing left
         to the drive (its verdict "fits", at the largest context it finds, at least the smallest of the menu), and the
         disk holds what is still to download (disk_free_gb, when the caller knows it, with SPARE_GB to spare);
      2. else suggested_gguf(): the largest GGUF quant that fits (plan D7).
    Every figure is the host's own (vrams, ram_gb, unified, the disk): no constants of any PC.
    Returns {"quant" (None: the manifest lists none), "fitq" (the FITQ quant weighed, or None), "fitq_runs" (bool),
    "why" (one line: why FITQ is or is not the recommendation)}."""
    names = listed(man)
    fitq = next((n for n in names if n in FITQ_QUANTS), None)
    out = {"quant": None, "fitq": fitq, "fitq_runs": False, "why": ""}
    if fitq is not None:
        try:
            import qwen4moe_fit as QF
            v = QF.fit(_fitq_hw(vrams, ram_gb, unified, ram_total_gb), fitq, None, kv=kv_of(kv))
            fits = bool(v["fits"])
            out["why"] = (f"{fitq}: {v['mode_name']} on this PC" if fits else
                          f"{fitq}: this PC's VRAM and RAM do not hold it (it would read from the drive)")
        except (ValueError, OSError, KeyError) as e:
            fits = False
            out["why"] = f"{fitq}: not planned ({e})"
        need = fitq_need_gb(man, fitq, model_dir)
        if fits and disk_free_gb is not None and need + SPARE_GB > float(disk_free_gb):
            fits = False
            out["why"] = f"{fitq}: {need:.0f} GB to download, {float(disk_free_gb):.0f} GB free on the disk"
        out["fitq_runs"] = fits
        if fits:
            out["quant"] = fitq
            return out
    out["quant"] = suggested_gguf(man, vrams, ram_gb, ctx, kv, unified, ram_total_gb)
    return out


SPARE_GB = 3.0                            # (what a download keeps free beside it: disk_shortfall's spare)


def suggested(man: dict, vrams: list, ram_gb: float, ctx: int = DEFAULT_CONTEXT, kv: str = DEFAULT_KV,
              unified: bool = False, ram_total_gb: float | None = None, disk_free_gb: float | None = None,
              model_dir=None) -> str | None:
    """The quant pre-selected for this PC: recommend()'s (FITQ first where it runs here, else the GGUF that fits)."""
    return recommend(man, vrams, ram_gb, ctx, kv, unified, ram_total_gb, disk_free_gb, model_dir)["quant"]


def suggested_gguf(man: dict, vrams: list, ram_gb: float, ctx: int = DEFAULT_CONTEXT, kv: str = DEFAULT_KV,
                   unified: bool = False, ram_total_gb: float | None = None) -> str | None:
    """Plan D7: the largest quant (up to UD-Q8_K_XL) whose main file fits the GPUs with room for the context; none
    fits: UD-Q4_K_XL with part of its experts in RAM where VRAM and RAM hold it, else the largest they hold, else the
    smallest the repo has (owner, 4 Dec 2026: a quant is never refused - it runs from the drive).  The engram table
    stays in RAM (16 of its rows are read a token).  unified: an integrated-memory PC - the budget is
    apu_budget_gb(the GPU's share, the RAM), one copy of the experts.  None: the manifest lists no quant."""
    names = [n for n in listed(man) if n not in FITQ_QUANTS]   # (FITQ: recommend()'s first step)
    if not names:
        return None
    try:
        import qwen4moe_fit as QF
    except (ImportError, OSError):
        QF = None
    if QF is not None:
        # the fit planner settles it layer by layer (cache, vision, MTP, the n-gram table in RAM); its own table must
        # know every quant the manifest lists, else the room arithmetic below stands
        try:
            t = QF.load_table()
            if all(n in t["quants"] for n in names):
                hw = hw_of([apu_budget_gb(max([float(v or 0) for v in vrams] or [0.0]), ram_total_gb or ram_gb)]
                           if unified else engine_cards(vrams),
                           (ram_total_gb or ram_gb) if unified else ram_gb, unified=unified)
                best = QF.suggest(hw, kv=kv_of(kv), table=t)   # (its floor: room for a 256K context, D7)
                if best["quant"] in names:
                    return best["quant"]
        except (ValueError, OSError, KeyError):
            pass
    if unified:
        budget = apu_budget_gb(max([float(v or 0) for v in vrams] or [0.0]),
                               float(ram_total_gb if ram_total_gb is not None else ram_gb))
        gpu = budget - room_gb(ctx, kv)
        both = gpu
    else:
        gpu = sum(engine_cards(vrams)) - room_gb(ctx, kv)     # (one card: the engine's device 0)
        both = gpu + max(0.0, float(ram_gb or 0) - RAM_HEADROOM_GB)
    by_size = sorted(names, key=lambda n: main_gb(man, n))
    fits = [n for n in by_size if main_gb(man, n) <= gpu]
    if fits:
        return fits[-1]
    if DEFAULT_QUANT in names and main_gb(man, DEFAULT_QUANT) <= both:
        return DEFAULT_QUANT
    held = [n for n in by_size if main_gb(man, n) <= both]
    return held[-1] if held else by_size[0]


def drafting_of(how, prev_args: list) -> str:
    """The engine's --drafting from maya.py's: off by hand; mtp / on by hand (the MTP block, not measured); else auto
    (the engine measures at its first start whether drafting pays).  Nothing given: what the config before says."""
    if how is None and "--drafting" in prev_args[:-1]:
        how = prev_args[prev_args.index("--drafting") + 1]
    how = str(how or "auto").lower()
    return "off" if how in ("off", "none", "0", "false") else "mtp" if how in ("mtp", "on", "1", "true") else "auto"


def built_backends(exe=None) -> tuple | None:
    """The backends the built engine carries, from the program itself: `exe --backends` prints one line ("cpu cuda"),
    no model and a few milliseconds.  None when it gives no answer - nothing built yet, or a build from before that
    line - so that the caller reads ENGINE_BACKENDS instead."""
    if exe is None:
        return None
    try:
        r = subprocess.run([str(Path(exe)), "--backends"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    said = tuple(w for w in (r.stdout or "").split() if w in ENGINE_BACKENDS + GPU_BACKENDS)
    return said if "cpu" in said else None


def engine_backends(exe=None) -> tuple:
    """The backends this engine build computes on: the built program's own answer (built_backends), else
    ENGINE_BACKENDS (nothing built yet, or a build from before --backends)."""
    return built_backends(exe) or ENGINE_BACKENDS


def engine_backend(backend: str | None, exe=None) -> str:
    """The engine's --backend for maya.py's backend (cuda, hip, intel): its GPU backend when this build carries one
    for it, else "cpu" - every quant computes on the CPU too, slower.  exe: the built program (engine_backends)."""
    b = BACKEND_OF.get(str(backend or ""))
    return b if b in engine_backends(exe) else "cpu"


def cpu_note(backend: str | None, exe=None) -> str:
    """Why a config runs on the CPU, in one clause for the setup's line: the PC's backend is not in the engine's build
    (a build from another PC, or one made without that backend), or the PC has no GPU.
    exe: the built program - its own --backends line words the last clause after the build that was read; a build
    from before that line answers nothing (built_backends: None) and the clause is as it was."""
    b = BACKEND_OF.get(str(backend or ""))
    if b is None:
        return "this PC has no GPU the engine computes on"
    said = built_backends(exe)                     # (the program's own answer: the backends this build carries)
    if said is not None:
        if b in said:                              # (it carries it: this config runs on the CPU as it asks)
            return f"the config asks for the CPU (this build carries {b.upper()})"
        return f"this build has no {b.upper()} backend (--backends: {' '.join(said)})"
    return f"this build has no {b.upper()} backend (built without it, or on another PC)"


def flags_in_help(text: str) -> frozenset:
    """The flags an engine's --help lists."""
    return frozenset(FLAG_RX.findall(text or ""))


def serves_pictures(engine_flags) -> bool:
    """Whether the built engine reads pictures in a --serve config: the vision projector (--mmproj) with the server
    (SERVE_VISION: pictures in a chat, INFO vision=qwen4moe).  --help lists the flag in either mode, so the flag alone
    would not say it."""
    return SERVE_VISION and MMPROJ_FLAG in engine_flags


# ---------------------------------------------------------------------------------------------------- the files
def local_path(model_dir: Path, hub: str) -> Path:
    """Where a file of the repo is (or goes) on this PC: the repo's layout under the model folder; a file already
    straight in the folder (a quant's parts copied there) is used where it is."""
    d = Path(model_dir)
    flat = d / hub.rpartition("/")[2]
    return flat if not (d / hub).exists() and flat.exists() and "/" in hub else d / hub


def part_here(pins: dict, hub: str, model_dir) -> bool:
    """Whether a part of a quant is in the model folder already, whole (by size): an install from before, which
    keeps that file and downloads nothing again."""
    w = local_path(Path(model_dir), hub)
    return w.is_file() and w.stat().st_size == pins[hub].size


def stale_part(p: dict):
    """The quant's own table part that the engram file stands in for and that is here only in part (a download an
    earlier setup left half done): the plan does not ask for it, and the engine opens it beside part 1 and fails on
    its truncated bytes, so the setup removes it - its bytes are the table the engram file replaces.  None: no such
    file."""
    w = p.get("skipped")
    return w if w is not None and w.local.is_file() and w.local.stat().st_size < w.pin.size else None


def find_quant(man: dict, model_dir: Path) -> str | None:
    """The pinned quant whose first part is in the folder (the repo's layout or straight in it), or None - the ones
    the setup does not offer too (NOT_OFFERED: a user's own BF16 folder is still the repo's BF16 quant)."""
    pins = pinned(man)
    for n in reversed(QUANT_NAMES):
        parts = quant_parts(pins, n)
        if parts and n in FITQ_QUANTS:              # (a model.fitq of this size: the pinned one; another FITQ model
            if part_here(pins, parts[0], model_dir):    # is a model of the user's own - own_model reads it)
                return n
            continue
        if parts and (local_path(model_dir, parts[0]).is_file() or
                      ("/" not in parts[0] and (Path(model_dir) / n / parts[0]).is_file())):
            return n
    return None


def mtp_want(man: dict, model_dir: Path):
    """The pinned updated Q8_0 MTP drafter Want for `model_dir`, or None when unpinned/placeholder."""
    if mtp_drafter_pending(man):
        return None
    pins = pinned(man)
    hub = mtp_path(pins, man)
    if hub is None or hub not in pins:
        return None
    return Want("mtp", hub, local_path(Path(model_dir), hub), pins[hub])


def plan(man: dict, key, model_dir: Path, table: str | None = None, mtp: str = DEFAULT_MTP,
         vision: str = DEFAULT_VISION, drafting: str = "auto", backend: str = "cuda",
         engine_flags=frozenset()) -> dict:
    """The files of a quant and its options:
    {"name", "first" (part 1: --model), "wants" (every file to have), "table" / "mtp" / "mmproj" (the option's file or
    None), "table_type" (the engram table the engine reads: the table/file's type, or None for the quant's own part),
    "bundled" (the table type its last part holds), "skipped" (the quant's own table part, when another table replaces
    it), "notes" (lines to say)}.
    table: None takes the quant's own type from the repo's engram/ folder where the manifest gives it from another repo
    than the weights' (Maya's copy of it), "own" takes its last part, a type (TABLES) that file.
    An option the built engine cannot take (its flag is not in engine_flags) is said and left out - pictures need
    serves_pictures(), and on Intel there are no pictures and no MTP file (plan D3: not there yet)."""
    name = name_of(key)
    if name is None:
        raise Refused(f"{key!r} is not a quant of {MODEL}", "one of: " + ", ".join(ids()))
    pins = pinned(man)
    parts = quant_parts(pins, name)
    if not parts:
        raise Refused(f"{MANIFEST.name} pins no files for {shown(key)}",
                      f"the manifest ({MANIFEST}) is not there yet or lists no {name}")
    d = Path(model_dir)
    notes: list = []
    if name in FITQ_QUANTS:
        return _plan_fitq(man, name, pins, d, table, mtp, vision, backend, engine_flags, drafting)
    if table and table not in TABLES and table != "own":
        raise Refused(f"the engram table {table} is not one of the repo's: " + ", ".join(TABLES))
    bundled = bundled_table(man, name)
    separate = name in SEPARATE_TABLE
    # The table the engine reads.  A split quant with a bundled table keeps it in its last part; the manifest may also
    # give it as a file of its own from another repo than the weights' (Maya's copy in engram/): that file is then
    # downloaded instead of the part, and the engine reads it with --ple.  Quants in SEPARATE_TABLE (ISTA-DASLab
    # GSQ-RCO) ship only the weight shard and always read the table via --ple from Maya's repo.
    use_table = None
    if separate:
        if table == "own":
            raise Refused(f"{name} has no bundled engram table part of its own",
                          "omit --qwen4moe-engram (uses Q8_0 from Maya's repo) or pick one of: " + ", ".join(TABLES))
        want = table or bundled or ""
        hub = table_path(pins, want) if want else None
        if hub is None:
            raise Refused(f"{MANIFEST.name} pins no {want or 'default'} engram table",
                          "pick another table: " + ", ".join(TABLES))
        if PLE_FLAG not in engine_flags:
            raise Refused(f"{name} needs {PLE_FLAG} to load its separate {want} engram table, and this {ENGINE} "
                          f"does not take {PLE_FLAG} yet", "rebuild the engine from this tree")
        use_table = want
    elif len(parts) > 1 and table != "own":
        want = table or bundled or ""
        hub = table_path(pins, want) if want else None
        if hub is None:
            if table:
                raise Refused(f"{MANIFEST.name} pins no {table} engram table", "pick another table, or the quant's own")
        elif want != bundled or (pins[hub].repo != pins[parts[-1]].repo and not part_here(pins, parts[-1], d)):
            use_table = want
    if not separate and table and table != "own" and len(parts) < 2:
        notes.append(f"the engram table {table}: {name} keeps its table in its one file - its own is used")
    if use_table and not separate and PLE_FLAG not in engine_flags:
        notes.append(f"the engram table {use_table}: this {ENGINE} takes no {PLE_FLAG} yet - the quant's own "
                     f"{bundled} table is used")
        use_table = None
    first_local = local_path(d, parts[0])
    if separate and not first_local.exists() and "/" not in parts[0] and (d / name / parts[0]).is_file():
        first_local = d / name / parts[0]
    out = {"name": name, "key": name.lower(), "first": first_local, "table": None, "mtp": None,
           "mmproj": None, "skipped": None, "notes": notes, "bundled": bundled, "table_type": use_table}
    wants = [Want("part", p, first_local if i == 0 else local_path(d, p), pins[p]) for i, p in enumerate(parts)]
    if use_table:
        hub = table_path(pins, use_table)
        if hub is None:
            raise Refused(f"{MANIFEST.name} pins no {use_table} engram table", "pick another table, or the quant's own")
        if not separate:
            out["skipped"] = wants.pop()               # (its own table: not downloaded, the engine takes the other)
            kind = f"{bundled} " if bundled else ""
            notes.append(f"{out['skipped'].local.name} (part {len(parts)} of {len(parts)}, the quant's own "
                         f"{kind}n-gram table) is skipped: {local_path(d, hub).name} replaces it via {PLE_FLAG}")
        out["table"] = Want("table", hub, local_path(d, hub), pins[hub])
        wants.append(out["table"])
    if mtp == "q8" and drafting == "off":
        notes.append("the MTP file: drafting is off, so it is not downloaded")
    elif mtp == "q8" and backend == "intel":
        notes.append("the MTP file: drafting is not on Intel GPUs yet - not downloaded")
    elif mtp == "q8" and MTP_FLAG not in engine_flags:
        notes.append(f"the MTP file: this {ENGINE} takes no {MTP_FLAG} yet - the MTP block in the main file drafts")
    elif mtp == "q8" and mtp_drafter_pending(man):
        notes.append(f"the MTP file: pending Hugging Face upload/pin (placeholder revision in {MANIFEST.name}) - "
                     "the MTP block in the main file drafts")
    elif mtp == "q8":
        hub = mtp_path(pins, man)
        if hub is None:
            raise Refused(f"{MANIFEST.name} pins no MTP file", "set it up with the MTP block of the main file")
        out["mtp"] = Want("mtp", hub, local_path(d, hub), pins[hub])
        wants.append(out["mtp"])
    hub = _vision_want(pins, vision, backend, engine_flags, notes)
    if hub is not None:
        out["mmproj"] = Want("mmproj", hub, local_path(d, hub), pins[hub])
        wants.append(out["mmproj"])
    out["wants"] = wants
    return out


def _vision_want(pins: dict, vision: str, backend: str, engine_flags, notes: list):
    """The vision file's Want for a plan, or None (said in notes): the same rules for every quant."""
    if vision != "off" and backend == "intel":
        notes.append("pictures are not on Intel GPUs yet: text only")
    elif vision != "off" and not serves_pictures(engine_flags):
        notes.append(f"pictures: this {ENGINE} reads no pictures in --serve yet (no {MMPROJ_FLAG} with --serve) - "
                     f"text only")
    elif vision != "off":
        hub = mmproj_path(pins, vision)
        if hub is None:
            raise Refused(f"{MANIFEST.name} pins no mmproj-{vision}.gguf", "--no-vision sets it up without pictures")
        return hub
    return None


def _plan_fitq(man: dict, name: str, pins: dict, d: Path, table, mtp: str, vision: str, backend: str,
               engine_flags, drafting: str = "auto") -> dict:
    """plan() for a FITQ quant: model.fitq (the engine reads it in place with --model; it holds the MTP layer and the
    n-gram table) and its tokenizer and config files in its own folder, Qwen4-35B-A3B-FITQ-4.0bpw/, and the vision
    file as for the GGUF quants.  No engram table option (said, never refused); the Q8_0 MTP file for mtp "q8"
    (fitq_mtp: default where the whole model fits in VRAM with it, or asked by hand), as for the GGUF quants."""
    notes: list = []
    if table and table != "own":
        notes.append(f"the engram table {table}: {name} carries its own n-gram table inside {FITQ_MODEL_FILE} - "
                     "that one is used")
    files = fitq_files(pins, name)
    wants = [Want("part" if i == 0 else "side", hub, local_path(d, hub), pins[hub]) for i, hub in enumerate(files)]
    out = {"name": name, "key": name.lower(), "first": wants[0].local, "table": None, "mtp": None, "mmproj": None,
           "skipped": None, "notes": notes, "bundled": BUNDLED_TABLE.get(name), "table_type": None, "format": "fitq"}
    if mtp == "q8" and not FITQ_MTP_FILE:
        notes.append(f"the MTP file: {name} drafts with the MTP layer inside {FITQ_MODEL_FILE} - no MTP file")
    elif mtp == "q8" and drafting == "off":
        notes.append("the MTP file: drafting is off, so it is not downloaded")
    elif mtp == "q8" and backend == "intel":
        notes.append("the MTP file: drafting is not on Intel GPUs yet - not downloaded")
    elif mtp == "q8" and (MTP_FLAG not in engine_flags or mtp_drafter_pending(man)):
        notes.append(f"the MTP file: not usable with this {ENGINE} or manifest - the layer inside {FITQ_MODEL_FILE} "
                     "drafts")
    elif mtp == "q8":
        hub = mtp_path(pins, man)
        if hub is None:
            raise Refused(f"{MANIFEST.name} pins no MTP file", "set it up with --qwen4moe-mtp builtin")
        out["mtp"] = Want("mtp", hub, local_path(d, hub), pins[hub])
        wants.append(out["mtp"])
    hub = _vision_want(pins, vision, backend, engine_flags, notes)
    if hub is not None:
        out["mmproj"] = Want("mmproj", hub, local_path(d, hub), pins[hub])
        wants.append(out["mmproj"])
    out["wants"] = wants
    return out


def missing(p: dict) -> list:
    """The plan's files that are not whole on this PC (by size)."""
    return [w for w in p["wants"] if not w.local.is_file() or w.local.stat().st_size != w.pin.size]


def need_bytes(p: dict) -> int:
    """What the plan still downloads (a file partly there: the rest of it)."""
    have = lambda w: w.local.stat().st_size if w.local.is_file() and w.local.stat().st_size <= w.pin.size else 0  # noqa
    return sum(w.pin.size - have(w) for w in missing(p))


def disk_shortfall(p: dict, free_bytes: int, spare_gb: float = 3.0) -> float:
    """GB short of what the download needs (0: it fits), checked before anything is downloaded."""
    return max(0.0, (need_bytes(p) + spare_gb * 1e9 - free_bytes) / 1e9)


def groups(p: dict, about: str) -> list:
    """What is still to download, as maya.py's offer_download takes it: one entry a folder of the repo (and repo,
    commit) that has a file missing - [(the local folder, [its files], {"about", "repo", "revision", "folder",
    "files", "sha256", "download_gb"})]; the first one also with "also_gb", the rest, so that its disk check covers
    the whole download."""
    out: dict = {}
    todo = {id(w) for w in missing(p)}
    for w in p["wants"]:
        folder = w.hub.rpartition("/")[0]
        g = out.setdefault((str(w.local.parent), w.pin.repo, w.pin.revision, folder),
                           {"files": [], "todo": [], "m": {"about": about, "repo": w.pin.repo,
                                                           "revision": w.pin.revision, "folder": folder, "files": {},
                                                           "sha256": {}, "download_gb": 0.0}})
        g["files"].append(w.local)
        if id(w) in todo:
            g["todo"].append(w)
        g["m"]["files"][w.local.name] = w.pin.size
        g["m"]["sha256"][w.local.name] = w.pin.sha256
        g["m"]["download_gb"] += w.pin.size / 1e9
    result = [(Path(k[0]), g["files"], g["m"], g["todo"]) for k, g in out.items() if g["todo"]]
    if len(result) > 1:
        result[0][2]["also_gb"] = sum(need_bytes({"wants": r[3]}) for r in result[1:]) / 1e9
        result[0][2]["also_what"] = "the model's files in its other folders"
    return [r[:3] for r in result]


def own_model(where) -> Path | None:
    """A Qwen4 MoE GGUF of the user's own in a folder (or the file): its first part, by tools/qwen4moe_detect.py; a
    FITQ model folder of the user's own: its .fitq file."""
    import qwen4moe_detect as QD
    if not where or not Path(where).exists():
        return None
    found = [d for d in QD.scan(where) if d.kind == QD.QWEN4MOE]
    return Path(found[0].path) if found else None


def mmproj_beside(where: Path) -> Path | None:
    """A vision file beside a model of the user's own (mmproj-F16 first)."""
    d = Path(where) if Path(where).is_dir() else Path(where).parent
    found = sorted(d.glob("mmproj-*.gguf"))
    return next((f for f in found if f.name == f"mmproj-{DEFAULT_VISION}.gguf"), found[0] if found else None)


# ---------------------------------------------------------------------------------------------------- tokenizer
def tokenizer_hash() -> str:
    """The tokenizer module's text: a change makes the setup write the tokenizer again."""
    try:
        return hashlib.sha256((ROOT / "serve" / "qwen4_tokenizer.py").read_bytes()).hexdigest()[:16]
    except OSError:
        return ""


def is_fitq_file(path) -> bool:
    """Whether a model file is a FITQ one (by its name, or its first bytes)."""
    p = Path(path)
    if p.suffix.lower() == ".fitq":
        return True
    try:
        with open(p, "rb") as f:
            return f.read(4) == b"FITQ"
    except OSError:
        return False


def tokenizer(first: Path, out: Path, own_template: Path | None = None, again: bool = False) -> tuple:
    """<model folder>/maya-qwen4moe/tokenizer from the GGUF (serve/qwen4_tokenizer.py: tokenizer.json with pre
    "qwen4", vocab.json, merges.txt, the chat template) - a FITQ model's from the tokenizer.json beside its .fitq
    file, as the engine reads it: (its folder, a line to say).  The template: a
    chat_template.jinja beside the model wins, else the GGUF's own, else tools/qwen4/chat_template.jinja.  Written
    again only when the GGUF, the template or the tokenizer module changed."""
    tdir = Path(out) / "tokenizer"
    fitq = is_fitq_file(first)
    sig = {"name": Path(first).name, "size": Path(first).stat().st_size, "tokenizer": tokenizer_hash(),
           "template": hashlib.sha256(own_template.read_bytes()).hexdigest()[:16] if own_template else None}
    if fitq:                                        # (its vocabulary is tokenizer.json beside it: a change shows)
        tj = Path(first).parent / "tokenizer.json"
        sig["tokenizer_json"] = tj.stat().st_size if tj.is_file() else None
    try:
        rec = json.loads((Path(out) / SOURCES).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rec = {}
    if not again and rec == sig and (tdir / "vocab.json").is_file() and (tdir / "tokenizer.json").is_file():
        return tdir, f"tokenizer already written: {tdir}"
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from serve.qwen4_tokenizer import Qwen4Tokenizer, write_pack_dir
    tok = Qwen4Tokenizer.from_hf_dir(Path(first).parent) if fitq else Qwen4Tokenizer.from_gguf(first)
    write_pack_dir(tok, tdir)
    embedded = tok.chat_template
    if own_template is not None:
        (tdir / "chat_template.jinja").write_text(own_template.read_text(encoding="utf-8"), encoding="utf-8")
        said = "the chat template beside the model"
    elif embedded:
        said = "the model's own chat template" if fitq else "the GGUF's own chat template"
        if TEMPLATE.is_file() and TEMPLATE.read_text(encoding="utf-8").strip() != embedded.strip():
            said += f" (it differs from {TEMPLATE.relative_to(ROOT)}; the GGUF's is used, as llama.cpp does)"
    else:
        (tdir / "chat_template.jinja").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
        said = f"the model's chat template ({TEMPLATE.relative_to(ROOT)}: the GGUF has none)"
    (Path(out) / SOURCES).write_text(json.dumps(sig, indent=1), encoding="utf-8")
    return tdir, f"tokenizer: {tdir} (pre {tok.pre}, {tok.n_vocab} tokens; {said})"


# ---------------------------------------------------------------------------------------------------- the config
def engine_args(first: Path, ctx: int, kv: str, gpus, drafting: str, cal_file: Path,
                reserve_gb: float | None = None, table: Path | None = None, mtp: Path | None = None,
                mmproj: Path | None = None, backend: str = "cpu") -> list:
    """The config's engine arguments (docs/qwen4moe/PROTOCOL.md 10.1): the GGUF read in place, the context, the
    cache, the backend (none: the engine's default, the CPU), the GPU ordinals (0..N-1 for CUDA/HIP because
    serve/server.py exposes the selected cards via CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES; raw ids for SYCL),
    the reserve, drafting, the options' files, the calibration store, and the expert profile - the
    one a backend learned beside the store first, the shipped starting one otherwise."""
    args = ["--serve", "--model", str(first), "--max-context", str(int(ctx)),
            "--kv", kv_of(kv)]
    if isinstance(gpus, int):
        gpus = list(range(max(0, gpus)))
    gpus = [int(g) for g in (gpus or [])]
    if backend and backend != "cpu":
        args += ["--backend", backend]
    if len(gpus) > 1:
        dev_ids = gpus if backend in ("intel", "sycl") else list(range(len(gpus)))
        args += ["--gpus", ",".join(str(i) for i in dev_ids)]
    if reserve_gb is not None:
        args += ["--reserve-gb", f"{reserve_gb:.1f}"]
    args += ["--drafting", drafting]
    for flag, f in ((PLE_FLAG, table), (MTP_FLAG, mtp), (MMPROJ_FLAG, mmproj)):
        if f is not None:
            args += [flag, str(f)]
    args += ["--cal-file", str(cal_file)]
    prof = profile_beside(cal_file) or (PROFILE if PROFILE.is_file() else None)   # (the learned profile first)
    if prof is not None:
        args += ["--profile", str(prof)]
    return args


def reserve_flag(mib: int) -> tuple:
    """maya.py's --vram-reserve-mib as the engine's flag: ("--reserve-gb", GiB as text)."""
    return "--reserve-gb", f"{mib / 1024:.3f}".rstrip("0").rstrip(".")


def installer(key, quant: str, drafting: str, table: str | None, mtp: str, vision: str,
              mtp_explicit: bool = False) -> dict:
    """The config's installer record of the choices (maya.py adds the folders and the date)."""
    return {"family": FAMILY, "quant": quant, **({"qwen4moe_quant": key} if key else {}), "drafting": drafting,
            "engram": table, "mtp": mtp, **({"mtp_explicit": True} if mtp_explicit else {}), "vision": vision}


def is_config(cfg: dict) -> bool:
    """A qwen4moe config: its installer record, or its engine."""
    inst = cfg.get("installer") if isinstance(cfg.get("installer"), dict) else {}
    return inst.get("family") == FAMILY or Path(str(cfg.get("exe") or "")).name.startswith(ENGINE)


def engine_version(exe) -> str | None:
    """The built engine's version (`<exe> --version` prints `maya-qwen4moe <version>`); None when it cannot be run (not
    built yet, another build machine): nothing measured is then used."""
    if not exe or not Path(exe).is_file():
        return None
    try:
        r = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    words = (r.stdout or "").strip().split()
    return words[1] if r.returncode == 0 and len(words) >= 2 and words[0].startswith(ENGINE) else None


def cal_tuning(cal_file, first: Path, engine: str | None, backend: str = "cpu") -> dict:
    """What this PC measured for this model file, as the engine reads it (src/qwen4moe/q4_cal.h, PROTOCOL.md 8): the
    store's `run` record for this model file, backend, engine version and PC - {"cpu_threads", "prefill_chunk", "when",
    "drafting"} with the values that will be used, or {} (no store, no record, another PC or build, a value that is not
    a number)."""
    if not cal_file or not engine:
        return {}
    rec = cal_store.find(cal_file, cal_store.KIND_RUN, cal_store.model_key(first), backend, engine)
    if not rec:
        return {}
    out = {}
    for field, lo, hi in (("cpu_threads", 1, 4096), ("prefill_chunk", 1, 1 << 20)):
        try:
            v = int(rec.get(field, ""))
        except (TypeError, ValueError):
            continue
        if lo <= v <= hi:
            out[field] = v
    if rec.get("when"):
        out["when"] = rec["when"]
    draft = cal_store.find(cal_file, cal_store.KIND_DRAFTING, cal_store.model_key(first), backend, engine)
    if draft and draft.get("choice") in ("off", "mtp", "lookup", "mtp+lookup"):
        out["drafting"] = draft["choice"]
    return out


def cal_summary(cal_file, first: Path, exe, backend: str = "cpu") -> str:
    """What this PC measured for this model file, as the config's engine reads it at every start (the store stays the
    engine's: a recalibration is used without a setup again, and a stale record is never pinned into the config): one
    line for the setup's output."""
    version = engine_version(exe)
    if version is None:
        return "the engine is not built here: a start reads the store itself"
    got = cal_tuning(cal_file, first, version, backend)
    if not got:
        return ("nothing measured for this PC and build yet: the engine's defaults "
                "(tools/calibrate_qwen4moe.py measures and keeps them)")
    parts = ([f"{got['cpu_threads']} cpu threads"] if "cpu_threads" in got else []) + \
            ([f"prompt chunks of {got['prefill_chunk']}"] if "prefill_chunk" in got else []) + \
            ([f"drafting {got['drafting']}"] if "drafting" in got else [])
    return ", ".join(parts) + (f" (measured {got['when']})" if got.get("when") else "")


def profile_beside(cal_file) -> Path | None:
    """The expert profile a backend learned for this store: beside it (src/qwen4moe/q4_cal.h), None when there is
    none yet."""
    p = cal_store.profile_path(cal_file)
    return p if p.is_file() else None


def cal_path(model_dir, key=None) -> Path:
    """Where a config's engine keeps what it measured on this PC: <model folder>/maya-qwen4moe/, one file a quant (a
    folder can hold several quants; a GGUF of the user's own: CAL_NAME)."""
    return cal_store.store_path(model_dir, key)


def cal_file(cfg: dict) -> Path | None:
    """The config's calibration file (installer.cal_file, else its --cal-file)."""
    cf = (cfg.get("installer") or {}).get("cal_file")
    args = [str(x) for x in cfg.get("args") or []]
    if not cf and "--cal-file" in args[:-1]:
        cf = args[args.index("--cal-file") + 1]
    return Path(cf) if cf else None


def model_files(cfg: dict) -> list:
    """The files a config's engine opens: part 1 (--model) and its numbered parts beside it (a part the --ple table
    stands in for may be missing), the --ple table, the MTP file, the vision file."""
    args = [str(x) for x in cfg.get("args") or []]
    val = lambda f: Path(args[args.index(f) + 1]) if f in args[:-1] else None  # noqa: E731
    first, out = val("--model"), []
    if first is not None and first.suffix.lower() == ".fitq":    # (FITQ: the file and the small files it reads)
        out.append(first)
        out += [first.parent / n for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
                if (first.parent / n).is_file()]
        first = None
    if first is not None:
        out.append(first)
        m = SPLIT_RX.search(first.name)
        if m:
            count = int(m.group(2))
            parts = [first.with_name(first.name[:m.start()] + f"-{i:05d}-of-{count:05d}.gguf")
                     for i in range(2, count + 1)]
            out += parts[:-1] if val(PLE_FLAG) is not None else parts
    out += [p for p in (val(PLE_FLAG), val(MTP_FLAG), val(MMPROJ_FLAG)) if p is not None]
    return out


def thinking_off(question: str) -> str:
    """The model's chat template rendered for one user turn with thinking off (the effort system turn first): what
    --bench sends when the server's template environment cannot render the file itself."""
    return ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n" + question +
            "<|im_end|>\n<|im_start|>assistant\n<think></think>")


def load_line(cfg: dict) -> list:
    """The start's lines about loading (maya.py's server_command)."""
    args = [str(x) for x in cfg.get("args") or []]
    pictures = MMPROJ_FLAG in args[:-1]
    backend = args[args.index("--backend") + 1] if "--backend" in args[:-1] else "cpu"
    where = "on the CPU (this PC has no GPU the engine computes on, or its build has none for it)" \
        if backend == "cpu" else "on the GPU (" + backend.upper() + ")"
    model = args[args.index("--model") + 1] if "--model" in args[:-1] else ""
    what = "the FITQ file" if model.lower().endswith(".fitq") else "the GGUF files"
    return [f"{SHOWN}: the engine reads {what} in place (no pack) and computes {where};",
            "loading takes seconds to a minute, the engram table stays in RAM; one answer at a time" +
            (", pictures read by the vision file." if pictures else ", text only.")]
