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
    file is then not downloaded), the MTP block built into every main file (the default, plan D8) or the Q8_0 MTP
    file, pictures with mmproj-F16 (the default, plan D9), BF16, F32 or none;
  - the quant suggested for a PC (plan D7), how a quant runs there (the fit planner's verdict: resident, hybrid,
    unified memory or drive - a quant is never refused as too big, it runs from the drive, slower - with the cache's
    memory at each context of the menu, 8K to the native 1M at 128K by default), the Q8_0 cache by default with F16
    the option (owner, 4 Dec 2026), an integrated-memory PC's budget, the disk space a download needs, the groups
    maya.py's offer_download downloads (one a folder of the repo), the tokenizer (serve/qwen4_tokenizer.py) and the
    config's arguments;
  - the calibration store (tools/qwen4moe_cal.py, src/qwen4moe/q4_cal.h): its path in the model folder, what this PC
    measured for the file (cal_summary, for the setup's output), and the expert profile a backend learned beside it -
    the numbers themselves stay the engine's, read at every start, so a recalibration needs no setup again;
  - needmorevramog's EXL3 quant of the same model (EXL3_QUANTS, the manifest's "exl3"): offered beside the GGUFs
    (choices), never suggested; its folder read in place (--model <folder>) with its own n-gram table and MTP block,
    pictures from the GGUFs' projector; its fit from the manifest's byte figures (exl3_facts);
  - the FITQ quant likewise (FITQ_QUANTS, the manifest's "fitq", peasantsmith/Qwen4-35B-A3B-FITQ): one .fitq file in its
    folder that holds the n-gram table and the MTP block too (fitq_facts: its "table_bytes" are the engram part of the file).

A model folder mirrors the repo: <folder>/UD-Q4_K_XL/<parts>, <folder>/engram/, <folder>/MTP/, <folder>/mmproj-*.gguf,
so a folder that `hf download --local-dir` filled is used in place; a quant's parts straight in the folder are found
too.  The engine reads the GGUF files in place (--model, the first part): nothing is converted.  An EXL3 quant's repo
is mirrored into a folder of its own, <folder>/EXL3-4.0bpw/ (or the folder given is that quant's folder itself).

The manifest's form (tools/qwen/download_unsloth.json's conventions; any of these is read): "repo", "revision",
"license"; "files": {path in the repo: [bytes, sha256]}; "quants": {"UD-Q4_K_XL": {"folder"?, "files": {name or path:
[bytes, sha256]}, "table"?: "IQ4_NL"}}; "engram" / "mtp" / "vision": {"repo"?, "revision"?, "folder"?, "files": {...}}.
A file is told by its path: the quant's folder, engram-<TYPE>.gguf_file, mtp-*.gguf, mmproj-<TYPE>.gguf.  "exl3":
{"quants": {"EXL3-4.0bpw": {"repo", "revision", "folder" (in the model folder), "bits", "main" (the model files),
"ngram" (its n-gram table), "not_downloaded" {path: why}, "files" {path in its repo: [bytes, sha256]}, "bytes" (the
model files' bytes by part), "layers" ([routed experts, the rest] a trunk layer)}}}."""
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
KEPT_FLAGS = ("--cpu-threads", "--reserve-gb", "--prefill-chunk", "--eos", "--layer-split",
              # a GPU backend's, set by hand: tensor parallel, KV streaming, the hot cache (--adapt-every 0: off)
              "--tp", "--kv-streaming", "--kv-resident", "--adapt-every", "--adapt-swaps")

# unsloth's quants at the pinned revision, the smallest main file first; each is the folder of the same name
QUANT_NAMES = ("UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ2_S", "UD-IQ2_M", "UD-Q2_K_XL",
               "UD-IQ3_XXS", "UD-IQ3_S", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-IQ4_NL", "UD-Q4_K_S", "UD-Q4_K_M",
               "UD-Q4_K_XL", "UD-Q5_K_S", "UD-Q5_K_M", "UD-Q5_K_XL", "UD-Q6_K", "UD-Q6_K_XL", "Q8_0", "UD-Q8_K_XL",
               "BF16")
# The quants of the repo the setup does not offer, and why.  The owner's decision of 4 Dec 2026: BF16 (113 GB to
# download, three parts) is not offered - the biggest quant Maya offers is UD-Q8_K_XL, and Q8_0 stays.  They stay in
# QUANT_NAMES: a name still parses (key_of, name_of, --qwen4moe-quant BF16 by hand), and a BF16 GGUF of a user's own
# still loads (--model qwen4 --model-dir <folder>).  OFFERED is what the setup's picker and download, the launcher's
# list and the Models page's catalog offer - tools/maya_quants.py reads this dict for its QWEN4_QUANTS.
NOT_OFFERED = {"BF16": "the owner's decision of 4 Dec 2026: the biggest quant offered is UD-Q8_K_XL - BF16 costs "
                       "113 GB to download and keeps nothing the Q8 files lose.  Not listed anywhere (no picker row, "
                       "no download offer); its files are still fetched when it is asked for by name"}
OFFERED = tuple(n for n in QUANT_NAMES if n not in NOT_OFFERED)
# the engram table each quant carries in its last part (the repo's engram/README.md)
TABLES = ("IQ4_NL", "Q5_1", "Q8_0", "BF16")
BUNDLED_TABLE = {**{n: "IQ4_NL" for n in QUANT_NAMES[:15]}, "UD-Q5_K_S": "Q5_1", "UD-Q5_K_M": "Q5_1",
                 "UD-Q5_K_XL": "Q5_1", "UD-Q6_K": "Q8_0", "UD-Q6_K_XL": "Q8_0", "Q8_0": "Q8_0", "UD-Q8_K_XL": "Q8_0",
                 "BF16": "BF16"}
# needmorevramog's EXL3 quant (exllamav3's format; the manifest's "exl3" pins its repo, commit and files): read in place
# by maya-qwen4moe --model <its folder>, whose config.json says quant_method "exl3" - its own n-gram table
# (ngram_embedding.safetensors) and its MTP block are in that folder, so no --ple, no MTP file and no split parts.
# Offered beside unsloth's GGUFs (choices), never suggested: plan D7's rule picks among the GGUFs, UD-Q4_K_XL stays the
# default.  Its name has the form of GLM's EXL3 downloads ("EXL3-3.05bpw"); tools/maya_quants.py names it on screen
EXL3_QUANTS = ("EXL3-4.0bpw",)
EXL3_READS = ("config.json", "tokenizer.json", "tokenizer_config.json")   # (the engine's, beside every *.safetensors)
EXL3_TABLE = "ngram_embedding.safetensors"
EXL3_MODEL_TYPE = "qwen4_moe"             # (config.json's model_type: Qwen4-35B-A3B; 40 layers, 256 experts)
# FITQ quant (Morrowmake's FITQ format; the manifest's "fitq" pins its repo, commit, optional hub_folder and files): read in
# place by maya-qwen4moe --model <its folder>, a folder with one *.fitq file - its n-gram table and its MTP block are in
# that file, so no --ple and no MTP file. Offered beside the GGUFs and the EXL3 quant (choices), never suggested.
FITQ_QUANTS = ("FITQ-4.0bpw",)
FITQ_READS = ("config.json", "tokenizer.json", "tokenizer_config.json")   # (the engine's, beside the .fitq file)
FITQ_FILE = "model.fitq"
MTP_CHOICES = ("builtin", "q8")           # the block inside the main file (plan D8), or the Q8_0 MTP file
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
    sha256: str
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
    return low if low in {n.lower() for n in QUANT_NAMES + EXL3_QUANTS + FITQ_QUANTS} else None


def name_of(key) -> str | None:
    """The quant's name ("UD-Q4_K_XL", "EXL3-4.0bpw", "FITQ-4.0bpw") for its key, or None."""
    return next((n for n in QUANT_NAMES + EXL3_QUANTS + FITQ_QUANTS if n.lower() == str(key or "").lower()), None)


def is_exl3(key) -> bool:
    """Whether a quant (its key or name) is an EXL3 one (EXL3_QUANTS) rather than one of unsloth's GGUFs."""
    return name_of(key) in EXL3_QUANTS


def is_fitq(key) -> bool:
    """Whether a quant (its key or name) is a FITQ one (FITQ_QUANTS)."""
    return name_of(key) in FITQ_QUANTS


def is_folder_quant(key) -> bool:
    """Whether a quant is read from a folder of its own (EXL3, FITQ) rather than from GGUF files."""
    return is_exl3(key) or is_fitq(key)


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
    """Every offered quant's setup id, unsloth's GGUFs the smallest first (NOT_OFFERED: none of those), then the EXL3
    ones."""
    return [setup_id(n.lower()) for n in OFFERED + EXL3_QUANTS + FITQ_QUANTS]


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
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
        return None
    return Pin(size, sha.lower(), repo, revision)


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
    return out


def quant_parts(pins: dict, name: str) -> list:
    """A quant's files in the repo, part 1 first ([] when the manifest does not pin all of them)."""
    mine = [p for p in pins if p.rpartition("/")[0] == name and p.endswith(".gguf")]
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
    if sorted(n for n, _ in numbered) != list(range(1, count + 1)):
        return []
    return [numbered[(i, count)] for i in range(1, count + 1)]


def listed(man: dict) -> list:
    """The quants the setup offers whose files the manifest pins, the smallest first (NOT_OFFERED: none of those)."""
    pins = pinned(man)
    return [n for n in OFFERED if quant_parts(pins, n)]


def bundled_table(man: dict, name: str) -> str | None:
    """The engram table type a quant's last part carries (the manifest's "table", else the repo's README)."""
    q = (man.get("quants") or {}).get(name) if isinstance(man.get("quants"), dict) else None
    return (q or {}).get("table") or BUNDLED_TABLE.get(name)


def table_path(pins: dict, table: str) -> str | None:
    """The engram table file of a type in the repo (engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file), or None."""
    return next((p for p in pins if (m := TABLE_RX.search(p.rpartition("/")[2])) and m.group(1) == table), None)


def mtp_path(pins: dict) -> str | None:
    """The MTP file in the repo (MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf), the Q8_0 one first, or None."""
    found = sorted(p for p in pins if p.rpartition("/")[2].startswith("mtp-") and p.endswith(".gguf"))
    return next((p for p in found if "Q8_0" in p), found[0] if found else None)


def mmproj_path(pins: dict, kind: str) -> str | None:
    """The vision file of a type (mmproj-F16.gguf), or None."""
    return next((p for p in pins if (m := MMPROJ_RX.match(p.rpartition("/")[2])) and m.group(1) == kind), None)


def main_gb(man: dict, name: str) -> float | None:
    """A quant's main files without its table (what sits in the GPUs), GB."""
    if name in EXL3_QUANTS:
        pins = exl3_pins(man, name)
        return sum(pins[p].size for p in exl3_entry(man, name)["main"]) / 1e9 if exl3_files(man, name) else None
    if name in FITQ_QUANTS:  # (the .fitq file less its n-gram table)
        pins = fitq_pins(man, name)
        return (pins[FITQ_FILE].size - fitq_table_bytes(man, name)) / 1e9 if fitq_files(man, name) else None
    pins = pinned(man)
    parts = quant_parts(pins, name)
    return sum(pins[p].size for p in parts[:-1]) / 1e9 if len(parts) > 1 else \
        (pins[parts[0]].size / 1e9 if parts else None)


def download_gb(man: dict, name: str) -> float | None:
    """A quant's files, its table included, GB (an EXL3 quant: every file of its folder the setup downloads)."""
    if name in EXL3_QUANTS:
        pins = exl3_pins(man, name)
        return sum(pins[p].size for p in exl3_files(man, name)) / 1e9 or None
    if name in FITQ_QUANTS:
        pins = fitq_pins(man, name)
        return sum(pins[p].size for p in fitq_files(man, name)) / 1e9 or None
    pins = pinned(man)
    parts = quant_parts(pins, name)
    return sum(pins[p].size for p in parts) / 1e9 if parts else None


def table_gb(man: dict, name: str) -> float | None:
    """A quant's n-gram (engram) table, GB: a GGUF quant's last part, an EXL3 quant's ngram_embedding.safetensors -
    what stays in RAM."""
    if name in EXL3_QUANTS:
        return exl3_pins(man, name)[EXL3_TABLE].size / 1e9 if exl3_files(man, name) else None
    if name in FITQ_QUANTS:  # (inside the .fitq file: the manifest gives its bytes)
        return fitq_table_bytes(man, name) / 1e9 if fitq_files(man, name) else None
    pins = pinned(man)
    parts = quant_parts(pins, name)
    return pins[parts[-1]].size / 1e9 if len(parts) > 1 else None


# ---------------------------------------------------------------------------------------------------- EXL3 quants
def exl3_entry(man: dict, name: str) -> dict:
    """The manifest's record of an EXL3 quant ("exl3" / "quants" / name), {} when it has none."""
    sec = man.get("exl3") if isinstance(man.get("exl3"), dict) else {}
    quants = sec.get("quants") if isinstance(sec.get("quants"), dict) else {}
    e = quants.get(name)
    return e if isinstance(e, dict) else {}


def exl3_pins(man: dict, name: str) -> dict:
    """{path in its repo: Pin} for an EXL3 quant's files, at its repo's commit; {} unless the manifest names the repo
    and pins it to a commit (40 hex digits)."""
    e = exl3_entry(man, name)
    repo, rev = str(e.get("repo") or ""), str(e.get("revision") or "")
    if not repo or not re.fullmatch(r"[0-9a-f]{40}", rev) or not isinstance(e.get("files"), dict):
        return {}
    pins = {path: _pin(value, repo, rev) for path, value in e["files"].items()}
    return {path: p for path, p in pins.items() if p is not None}


def exl3_files(man: dict, name: str) -> list:
    """The files of an EXL3 quant the setup downloads, by their path in its repo: every pinned one but those the
    manifest leaves out ("not_downloaded"); [] when it does not pin all the engine reads (EXL3_READS, the model files,
    the n-gram table)."""
    e, pins = exl3_entry(man, name), exl3_pins(man, name)
    skip = set(e.get("not_downloaded") or ())
    main = e.get("main") if isinstance(e.get("main"), list) else []
    need = [*EXL3_READS, *main, e.get("ngram")]
    if not main or e.get("ngram") != EXL3_TABLE or any(n not in pins or n in skip for n in need):
        return []
    return [p for p in pins if p not in skip]


def exl3_listed(man: dict) -> list:
    """The EXL3 quants whose files the manifest pins (EXL3_QUANTS' order)."""
    return [n for n in EXL3_QUANTS if exl3_files(man, n)]


def choices(man: dict) -> list:
    """What the setup's picker and the Models page offer: unsloth's GGUF quants the manifest pins (listed, the
    smallest first), then the EXL3 ones (exl3_listed) and the FITQ ones (fitq_listed).  suggested() picks among the
    GGUFs alone."""
    return listed(man) + exl3_listed(man) + fitq_listed(man)


def maker(man: dict, key) -> str:
    """Who made a quant's files, by its repo's owner: "unsloth" for the GGUFs, the EXL3 / FITQ repo's owner."""
    repo = exl3_entry(man, name_of(key)).get("repo") if is_exl3(key) else \
        fitq_entry(man, name_of(key)).get("repo") if is_fitq(key) else (man.get("repo") or REPO)
    return str(repo or REPO).split("/")[0]


def made_by(man: dict, key) -> str:
    """The quant's kind and maker in words: "unsloth's GGUF quant", "needmorevramog's EXL3 quant", "...'s FITQ quant"."""
    return f"{maker(man, key)}'s {'EXL3' if is_exl3(key) else 'FITQ' if is_fitq(key) else 'GGUF'} quant"


def exl3_facts(man: dict, name: str) -> dict | None:
    """An EXL3 quant as the fit planner's table holds a quant (tools/qwen4/quant_table.json's form: tools/qwen4/
    make_quant_table.py quant_facts) from the manifest's figures: the model files' bytes by part and by trunk layer,
    the token embedding on the host, the n-gram table's file.  The vision tower's tensors (which the engine does not
    upload) and the files' headers are counted with the head, on the GPU - so main_bytes is the model files' size, a
    conservative figure.  None when the figures are missing or do not add up to the files."""
    e, pins, files = exl3_entry(man, name), exl3_pins(man, name), exl3_files(man, name)
    b, layers = e.get("bytes"), e.get("layers")
    if not files or not isinstance(b, dict) or not isinstance(layers, list):
        return None
    try:
        layers = [[int(x), int(o)] for x, o in layers]
        need = ("routed_experts", "trunk_other", "mtp_experts", "mtp_rest", "token_embd", "output", "vision", "headers")
        v = {k: int(b[k]) for k in need}
    except (KeyError, TypeError, ValueError):
        return None
    main = [[f"{e.get('folder') or name}/{p}", pins[p].size] for p in e["main"]]
    if sum(v.values()) != sum(s for _, s in main) or sum(x for x, _ in layers) != v["routed_experts"] or \
            sum(o for _, o in layers) != v["trunk_other"]:
        return None
    table = pins[EXL3_TABLE].size
    return {"main": main, "engram": [f"{e.get('folder') or name}/{EXL3_TABLE}", table, "EXL3"],
            "main_bytes": sum(s for _, s in main), "token_embd": [v["token_embd"], "BF16"],
            "output": v["output"] + v["vision"] + v["headers"], "tied": False, "layers": layers,
            "mtp": [v["mtp_experts"], v["mtp_rest"]], "engram_bytes": table, "types": {}}


def fit_table(man: dict | None = None, table: dict | None = None) -> dict:
    """The fit planner's table (tools/qwen4/quant_table.json, or `table`) with the EXL3 quants the manifest pins
    added (exl3_facts): what fit_verdict plans an EXL3 quant with.  suggested() keeps the planner's own table, so an
    EXL3 quant is never suggested."""
    import qwen4moe_fit as QF
    man = load_manifest() if man is None else man
    t = table if table is not None else QF.load_table()
    extra = {n: f for n in exl3_listed(man) if (f := exl3_facts(man, n)) is not None}
    extra.update({n: f for n in fitq_listed(man) if (f := fitq_facts(man, n)) is not None})
    return {**t, "quants": {**t["quants"], **extra}} if extra else t


def exl3_config(folder) -> dict | None:
    """A folder's config.json when it is an EXL3 model's (quantization_config.quant_method "exl3": the engine's own
    test, src/qwen4moe/q4_exl3.h is_exl3_model), else None."""
    try:
        conf = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(conf, dict) or not isinstance(conf.get("quantization_config"), dict):
        return None
    return conf if conf["quantization_config"].get("quant_method") == "exl3" else None


def exl3_problem(folder) -> str | None:
    """Why a folder is not Qwen4-35B-A3B in EXL3 - its config.json says another model, or no EXL3 quant at all - or None
    when it is (model_type qwen4_moe, 40 layers, 256 experts, quant_method exl3)."""
    conf = exl3_config(folder)
    if conf is None:
        return f"{Path(folder)}: no EXL3 model there (its config.json does not say quant_method \"exl3\")"
    text = conf.get("text_config") if isinstance(conf.get("text_config"), dict) else conf
    got = (conf.get("model_type"), text.get("num_hidden_layers"), text.get("num_experts"))
    if got != (EXL3_MODEL_TYPE, 40, 256):
        return (f"{Path(folder) / 'config.json'}: an EXL3 quant of another model (model_type {got[0]!r}, {got[1]} "
                f"layers, {got[2]} experts), not {MODEL}'s")
    return None


def exl3_bits(folder) -> float | None:
    """The bits a weight an EXL3 folder's config.json gives (quantization_config.bits), or None."""
    conf = exl3_config(folder)
    try:
        return float(conf["quantization_config"]["bits"]) if conf else None
    except (KeyError, TypeError, ValueError):
        return None


def exl3_folder(where) -> Path | None:
    """A Qwen4-35B-A3B EXL3 folder in `where`, any bits: the folder itself, else one of its subfolders one level down
    (a model folder the setup filled: <folder>/EXL3-4.0bpw), the setup's own folder names first; None: none there.
    A file is no EXL3 model, but its config.json stands for its folder (as the engine takes it)."""
    if not where:
        return None
    p = Path(where).expanduser()
    p = p.parent if p.is_file() and p.name == "config.json" else p
    if not p.is_dir():
        return None
    if exl3_problem(p) is None:
        return p
    try:
        subs = sorted((d for d in p.iterdir() if d.is_dir()), key=lambda d: (d.name not in EXL3_QUANTS, d.name))
    except OSError:
        return None
    return next((d for d in subs if exl3_problem(d) is None), None)


def exl3_home(model_dir, name: str, man: dict | None = None) -> Path:
    """Where an EXL3 quant's files are (or go): the folder given when it is an EXL3 folder itself (one of the user's,
    --model-dir), else its own folder in the model folder (the manifest's "folder": <folder>/EXL3-4.0bpw) - or, where
    that is not there, a folder a level down that holds this quant under another name (exl3_folder, at the bits the
    manifest pins): files already there are used in place."""
    d = Path(model_dir)
    if exl3_config(d) is not None:
        return d
    e = exl3_entry(man or {}, name)
    own = d / str(e.get("folder") or name)
    if exl3_config(own) is None:
        found = exl3_folder(d)
        if found is not None and e.get("bits") is not None and exl3_bits(found) == e.get("bits"):
            return found
    return own


def exl3_trained_context(folder) -> int | None:
    """The context an EXL3 folder's model was trained for (config.json: max_position_embeddings, its text_config's
    first; Qwen4-35B-A3B: 1,048,576), or None - the Models page's Context size, as a GGUF's header gives it."""
    conf = exl3_config(folder)
    if conf is None:
        return None
    text = conf.get("text_config") if isinstance(conf.get("text_config"), dict) else conf
    n = text.get("max_position_embeddings", conf.get("max_position_embeddings"))
    return int(n) if isinstance(n, int) and not isinstance(n, bool) and n > 0 else None


# ---------------------------------------------------------------------------------------------------- FITQ quants
def fitq_entry(man: dict, name: str) -> dict:
    """The manifest's record of a FITQ quant ("fitq" / "quants" / name), {} when it has none."""
    sec = man.get("fitq") if isinstance(man.get("fitq"), dict) else {}
    quants = sec.get("quants") if isinstance(sec.get("quants"), dict) else {}
    e = quants.get(name)
    return e if isinstance(e, dict) else {}


def fitq_pins(man: dict, name: str) -> dict:
    """{path in its repo: Pin} for a FITQ quant's files, at its repo's commit; {} unless the manifest names the repo
    and pins it to a commit (40 hex digits)."""
    e = fitq_entry(man, name)
    repo, rev = str(e.get("repo") or ""), str(e.get("revision") or "")
    if not repo or not re.fullmatch(r"[0-9a-f]{40}", rev) or not isinstance(e.get("files"), dict):
        return {}
    pins = {path: _pin(value, repo, rev) for path, value in e["files"].items()}
    return {path: p for path, p in pins.items() if p is not None}


def fitq_table_bytes(man: dict, name: str) -> int:
    """The bytes of a FITQ quant's n-gram table, inside its .fitq file (the manifest's "table_bytes"; 0: not given)."""
    try:
        return max(0, int(fitq_entry(man, name).get("table_bytes") or 0))
    except (TypeError, ValueError):
        return 0


def fitq_files(man: dict, name: str) -> list:
    """The files of a FITQ quant the setup downloads, by their path in its repo: every pinned one but those the
    manifest leaves out ("not_downloaded"); [] when it does not pin all the engine reads (FITQ_READS, the .fitq file)."""
    e, pins = fitq_entry(man, name), fitq_pins(man, name)
    skip = set(e.get("not_downloaded") or ())
    if e.get("main") != [FITQ_FILE] or any(n not in pins or n in skip for n in (*FITQ_READS, FITQ_FILE)):
        return []
    return [p for p in pins if p not in skip]


def fitq_listed(man: dict) -> list:
    """The FITQ quants whose files the manifest pins (FITQ_QUANTS' order)."""
    return [n for n in FITQ_QUANTS if fitq_files(man, n)]


def fitq_facts(man: dict, name: str) -> dict | None:
    """A FITQ quant as the fit planner's table holds a quant (exl3_facts' form) from the manifest's figures: the .fitq
    file's parts by role and by trunk layer; its n-gram table (inside the file) as the engram, kept on the host. None
    when the figures are missing or do not add up to the file."""
    e, pins, files = fitq_entry(man, name), fitq_pins(man, name), fitq_files(man, name)
    b, layers, table = e.get("bytes"), e.get("layers"), fitq_table_bytes(man, name)
    if not files or not isinstance(b, dict) or not isinstance(layers, list) or table <= 0:
        return None
    try:
        layers = [[int(x), int(o)] for x, o in layers]
        need = ("routed_experts", "trunk_other", "mtp_experts", "mtp_rest", "token_embd", "output", "vision", "headers")
        v = {k: int(b[k]) for k in need}
    except (KeyError, TypeError, ValueError):
        return None
    size = pins[FITQ_FILE].size
    if sum(v.values()) + table != size or sum(x for x, _ in layers) != v["routed_experts"] or \
            sum(o for _, o in layers) != v["trunk_other"]:
        return None
    path = f"{e.get('folder') or name}/{FITQ_FILE}"
    return {"main": [[path, size - table]], "engram": [path, table, "FITQ"], "main_bytes": size - table,
            "token_embd": [v["token_embd"], "Q8_0"], "output": v["output"] + v["vision"] + v["headers"],
            "tied": False, "layers": layers, "mtp": [v["mtp_experts"], v["mtp_rest"]], "engram_bytes": table,
            "types": {}}


def fitq_config(folder) -> dict | None:
    """A folder's config.json when the folder is a FITQ model's - one *.fitq file beside it (the engine's own test,
    src/qwen4moe/q4_fitq.h is_fitq_model) - else None."""
    d = Path(folder)
    try:
        if len([p for p in d.glob("*.fitq") if p.is_file()]) != 1:
            return None
        conf = json.loads((d / "config.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return conf if isinstance(conf, dict) else None


def fitq_problem(folder) -> str | None:
    """Why a folder is not Qwen4-35B-A3B in FITQ - no .fitq file, or its config.json says another model - or None."""
    conf = fitq_config(folder)
    if conf is None:
        return f"{Path(folder)}: no FITQ model there (one *.fitq file beside its config.json)"
    text = conf.get("text_config") if isinstance(conf.get("text_config"), dict) else conf
    got = (conf.get("model_type"), text.get("num_hidden_layers"), text.get("num_experts"))
    if got != (EXL3_MODEL_TYPE, 40, 256):
        return (f"{Path(folder) / 'config.json'}: a FITQ quant of another model (model_type {got[0]!r}, {got[1]} "
                f"layers, {got[2]} experts), not {MODEL}'s")
    return None


def fitq_file(folder) -> Path | None:
    """The .fitq file of a FITQ folder, or None."""
    found = [p for p in Path(folder).glob("*.fitq") if p.is_file()] if Path(folder).is_dir() else []
    return found[0] if len(found) == 1 else None


def fitq_folder(where) -> Path | None:
    """A Qwen4-35B-A3B FITQ folder in `where`: the folder itself (or the folder of a .fitq file or config.json given),
    else one of its subfolders one level down (a model folder the setup filled: <folder>/FITQ-4.0bpw), the setup's own
    folder names first; None: none there."""
    if not where:
        return None
    p = Path(where).expanduser()
    p = p.parent if p.is_file() and (p.suffix == ".fitq" or p.name == "config.json") else p
    if not p.is_dir():
        return None
    if fitq_problem(p) is None:
        return p
    try:
        subs = sorted((d for d in p.iterdir() if d.is_dir()), key=lambda d: (d.name not in FITQ_QUANTS, d.name))
    except OSError:
        return None
    return next((d for d in subs if fitq_problem(d) is None), None)


def fitq_is(folder, man: dict, name: str) -> bool:
    """Whether a FITQ folder holds this quant's file: its .fitq file is the size the manifest pins."""
    f, pins = fitq_file(folder), fitq_pins(man, name)
    return f is not None and FITQ_FILE in pins and f.stat().st_size == pins[FITQ_FILE].size


def fitq_home(model_dir, name: str, man: dict | None = None) -> Path:
    """Where a FITQ quant's files are (or go): the folder given when it is a FITQ folder itself, else its own folder in
    the model folder (the manifest's "folder": <folder>/FITQ-4.0bpw) - or, where that is not there, a folder a level
    down that holds this quant's file (fitq_is): files already there are used in place."""
    d = Path(model_dir)
    if fitq_config(d) is not None:
        return d
    e = fitq_entry(man or {}, name)
    own = d / str(e.get("folder") or name)
    if fitq_config(own) is None:
        found = fitq_folder(d)
        if found is not None and fitq_is(found, man or {}, name):
            return found
    return own


def fitq_reads(folder) -> list:
    """The files maya-qwen4moe reads in a FITQ folder: config.json and the tokenizer's (FITQ_READS) and the .fitq file."""
    d = Path(folder)
    f = fitq_file(d)
    return [d / n for n in FITQ_READS] + ([f] if f is not None else [d / FITQ_FILE])


def folder_trained_context(folder) -> int | None:
    """The context an EXL3 or FITQ folder's model was trained for (config.json: max_position_embeddings, its
    text_config's first), or None."""
    conf = exl3_config(folder) or fitq_config(folder)
    if conf is None:
        return None
    text = conf.get("text_config") if isinstance(conf.get("text_config"), dict) else conf
    n = text.get("max_position_embeddings", conf.get("max_position_embeddings"))
    return int(n) if isinstance(n, int) and not isinstance(n, bool) and n > 0 else None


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


def kv_in_args(args, default: str = DEFAULT_KV) -> str:
    """The cache format a config's arguments say (--kv: "q8" - int8, Q8_0 - or "f16"), else the default."""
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
    """The graphics memory the engine's GPU backend really plans on: one card.  The backend computes on a single
    device (src/qwen4moe/q4_dev_backend.cpp: "one device"; q4_main.cpp opens the first id of --gpus and nothing
    else), so the fit counts that card alone - two 16 GB cards are 16 GB for every tensor of the model, not 32.
    A model whose weights do not fit the card is not resident there: the plan keeps its hottest routed experts on the
    GPU and the rest in RAM (q4_dev_tiers.cpp), which is the fit planner's gpu+ram mode.  The card is vrams[0]: the
    engine's device 0, and maya.py starts the engine with CUDA_DEVICE_ORDER=PCI_BUS_ID, so that is the first card
    the setup picked.  Integrated-memory PCs count one budget already (fit_verdict's unified branch)."""
    cards = [float(v or 0) for v in (vrams or [])]
    return cards[:1]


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
                ram_total_gb: float | None = None, parallel: int = 1, table=None, man: dict | None = None) -> dict:
    """How the quant runs on this PC, as the setup and the Models page say it (owner, 4 Dec 2026): the mode's name -
    resident, hybrid, unified memory or drive - with a rough speed note, and the memory the context needs.  A quant
    that fits neither the VRAM nor the RAM is never refused: it runs in "drive" mode, slower (its experts read from
    the disk).  The cards are engine_cards' - the one the engine's GPU backend computes on (a second card does not
    make a bigger model resident: what does not fit the card goes to RAM, the "gpu+ram" mode; #1559).
    unified: an integrated-memory PC, whose budget is apu_budget_gb.  An EXL3 quant is planned with its
    manifest's figures (fit_table; man: the manifest, None: read).  Returns {"mode", "mode_name", "speed",
    "cache_bytes", "cache_gb", "ssd_gb", "line", "fits", "runs", "quant"}."""
    import qwen4moe_fit as QF
    name = name_of(key) or str(key)
    plan_table = fit_table(man) if table is None and name in EXL3_QUANTS + FITQ_QUANTS else table
    if unified:
        budget = apu_budget_gb(max([float(v or 0) for v in vrams] or [0.0]),
                               float(ram_total_gb if ram_total_gb is not None else ram_gb))
        hw = hw_of([budget], budget, unified=True)
        hw["ram_gib"] = float(ram_total_gb if ram_total_gb is not None else ram_gb)
    else:
        hw = hw_of(engine_cards(vrams), ram_gb)
    try:
        p = QF.fit(hw, name, int(ctx), parallel=parallel, kv=kv_of(kv), table=plan_table)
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


def suggested(man: dict, vrams: list, ram_gb: float, ctx: int = DEFAULT_CONTEXT, kv: str = DEFAULT_KV,
              unified: bool = False, ram_total_gb: float | None = None) -> str | None:
    """Plan D7: the largest quant (up to UD-Q8_K_XL) whose main file fits the GPUs with room for the context; none
    fits: UD-Q4_K_XL with part of its experts in RAM where VRAM and RAM hold it, else the largest they hold, else the
    smallest the repo has (owner, 4 Dec 2026: a quant is never refused - it runs from the drive).  The engram table
    stays in RAM (16 of its rows are read a token).  unified: an integrated-memory PC - the budget is
    apu_budget_gb(the GPU's share, the RAM), one copy of the experts.  None: the manifest lists no quant."""
    names = [n for n in listed(man) if QUANT_NAMES.index(n) <= QUANT_NAMES.index(SUGGESTED_TOP)]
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
    fits = [n for n in names if main_gb(man, n) <= gpu]
    if fits:
        return fits[-1]
    if DEFAULT_QUANT in names and main_gb(man, DEFAULT_QUANT) <= both:
        return DEFAULT_QUANT
    held = [n for n in names if main_gb(man, n) <= both]
    return held[-1] if held else names[0]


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
    the setup does not offer too (NOT_OFFERED: a user's own BF16 folder is still the repo's BF16 quant).  An EXL3
    quant: the folder is its EXL3 folder, or holds it as <folder>/EXL3-4.0bpw - Qwen4-35B-A3B's at the bits the manifest
    pins (another EXL3 of the model is not that quant's files)."""
    pins = pinned(man)
    for n in reversed(QUANT_NAMES):
        parts = quant_parts(pins, n)
        if parts and local_path(model_dir, parts[0]).is_file():
            return n
    for n in exl3_listed(man):
        home = exl3_home(model_dir, n, man)
        if exl3_problem(home) is None and exl3_bits(home) == exl3_entry(man, n).get("bits"):
            return n
    for n in fitq_listed(man):  # (a FITQ folder holding the file this quant pins)
        home = fitq_home(model_dir, n, man)
        if fitq_problem(home) is None and fitq_is(home, man, n):
            return n
    return None


def plan(man: dict, key, model_dir: Path, table: str | None = None, mtp: str = "builtin",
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
    if name in EXL3_QUANTS:
        return exl3_plan(man, name, model_dir, table, mtp, vision, backend, engine_flags)
    if name in FITQ_QUANTS:
        return fitq_plan(man, name, model_dir, table, mtp, vision, backend, engine_flags)
    pins = pinned(man)
    parts = quant_parts(pins, name)
    if not parts:
        raise Refused(f"{MANIFEST.name} pins no files for {shown(key)}",
                      f"the manifest ({MANIFEST}) is not there yet or lists no {name}")
    d = Path(model_dir)
    notes: list = []
    if table and table not in TABLES and table != "own":
        raise Refused(f"the engram table {table} is not one of the repo's: " + ", ".join(TABLES))
    bundled = bundled_table(man, name)
    # The table the engine reads.  A split quant keeps it in its last part; the manifest may also give it as a file of
    # its own from another repo than the weights' (the repo's engram/ folder as Maya's copy of it): that file is then
    # downloaded instead of the part, and the engine reads it with --ple.  The part stays when the engram file holds
    # the table the part already has and is of the same repo (a second download of the same bytes), and for an install
    # from before, whose part is here already (nothing is downloaded again).  "own" asks for the part on a new install.
    use_table = None
    if len(parts) > 1 and table != "own":
        want = table or bundled or ""
        hub = table_path(pins, want) if want else None
        if hub is None:
            if table:
                raise Refused(f"{MANIFEST.name} pins no {table} engram table", "pick another table, or the quant's own")
        elif want != bundled or (pins[hub].repo != pins[parts[-1]].repo and not part_here(pins, parts[-1], d)):
            use_table = want
    if table and table != "own" and len(parts) < 2:
        notes.append(f"the engram table {table}: {name} keeps its table in its one file - its own is used")
    if use_table and PLE_FLAG not in engine_flags:
        notes.append(f"the engram table {use_table}: this {ENGINE} takes no {PLE_FLAG} yet - the quant's own "
                     f"{bundled} table is used")
        use_table = None
    out = {"name": name, "key": name.lower(), "first": local_path(d, parts[0]), "table": None, "mtp": None,
           "mmproj": None, "skipped": None, "notes": notes, "bundled": bundled, "table_type": use_table}
    wants = [Want("part", p, local_path(d, p), pins[p]) for p in parts]
    if use_table:
        hub = table_path(pins, use_table)
        if hub is None:
            raise Refused(f"{MANIFEST.name} pins no {use_table} engram table", "pick another table, or the quant's own")
        out["skipped"] = wants.pop()                   # (its own table: not downloaded, the engine takes the other)
        out["table"] = Want("table", hub, local_path(d, hub), pins[hub])
        wants.append(out["table"])
    if mtp == "q8" and drafting == "off":
        notes.append("the MTP file: drafting is off, so it is not downloaded")
    elif mtp == "q8" and backend == "intel":
        notes.append("the MTP file: drafting is not on Intel GPUs yet - not downloaded")
    elif mtp == "q8" and MTP_FLAG not in engine_flags:
        notes.append(f"the MTP file: this {ENGINE} takes no {MTP_FLAG} yet - the MTP block in the main file drafts")
    elif mtp == "q8":
        hub = mtp_path(pins)
        if hub is None:
            raise Refused(f"{MANIFEST.name} pins no MTP file", "set it up with the MTP block of the main file")
        out["mtp"] = Want("mtp", hub, local_path(d, hub), pins[hub])
        wants.append(out["mtp"])
    out["mmproj"] = vision_want(pins, d, vision, backend, engine_flags, notes)
    out["wants"] = wants + ([out["mmproj"]] if out["mmproj"] else [])
    return out


def vision_want(pins: dict, d: Path, vision: str, backend: str, engine_flags, notes: list) -> Want | None:
    """The vision file a plan downloads (mmproj-<vision>.gguf in the model folder), or None - off, on Intel (text
    only there yet), or an engine that reads no pictures in --serve - with the reason added to notes."""
    if vision == "off":
        return None
    if backend == "intel":
        notes.append("pictures are not on Intel GPUs yet: text only")
        return None
    if not serves_pictures(engine_flags):
        notes.append(f"pictures: this {ENGINE} reads no pictures in --serve yet (no {MMPROJ_FLAG} with --serve) - "
                     f"text only")
        return None
    hub = mmproj_path(pins, vision)
    if hub is None:
        raise Refused(f"{MANIFEST.name} pins no mmproj-{vision}.gguf", "--no-vision sets it up without pictures")
    return Want("mmproj", hub, local_path(d, hub), pins[hub])


def exl3_plan(man: dict, name: str, model_dir, table: str | None = None, mtp: str = "builtin",
              vision: str = DEFAULT_VISION, backend: str = "cuda", engine_flags=frozenset()) -> dict:
    """plan() for an EXL3 quant: its folder (exl3_home) is "first", what --model names, and every file of its repo the
    setup downloads is a "part" of it, mirrored into that folder (the n-gram table and the MTP block among them: no
    table, MTP or split options - asked for, they are said and left out); the vision file is the GGUF quants' own, in
    the model folder (vision_want).  The same keys as plan()'s, and "exl3": True."""
    files = exl3_files(man, name)
    if not files:
        raise Refused(f"{MANIFEST.name} pins no files for {shown(name.lower())}",
                      f"the manifest ({MANIFEST}) is not there yet or lists no {name}")
    if table and table not in TABLES and table != "own":
        raise Refused(f"the engram table {table} is not one of the repo's: " + ", ".join(TABLES))
    d, pins, notes = Path(model_dir), exl3_pins(man, name), []
    home = exl3_home(d, name, man)
    if table and table != "own":
        notes.append(f"the engram table {table}: {name} reads its own n-gram table ({EXL3_TABLE}) - the GGUF tables "
                     "are for the GGUF quants")
    if mtp == "q8":
        notes.append(f"the MTP file: {name} drafts with the MTP block in its own files - the Q8_0 MTP file is for the "
                     "GGUF quants")
    hub_folder = str(fitq_entry(man, name).get("hub_folder") or "").strip("/")
    wants = [Want("part", f"{hub_folder}/{p}" if hub_folder else p, home / p, pins[p]) for p in files]
    mmproj = vision_want(pinned(man), d, vision, backend, engine_flags, notes)
    return {"name": name, "key": name.lower(), "first": home, "table": None, "mtp": None, "mmproj": mmproj,
            "skipped": None, "notes": notes, "bundled": None, "table_type": None, "exl3": True,
            "wants": wants + ([mmproj] if mmproj else [])}


def fitq_plan(man: dict, name: str, model_dir, table: str | None = None, mtp: str = "builtin",
              vision: str = DEFAULT_VISION, backend: str = "cuda", engine_flags=frozenset()) -> dict:
    """plan() for a FITQ quant, as exl3_plan: its folder (fitq_home) is "first" and --model, every file of its repo the
    setup downloads is a "part" mirrored into it (the n-gram table and the MTP block are inside its .fitq file: no
    table or MTP options), the vision file the GGUF quants' own.  The same keys as plan()'s, and "fitq": True."""
    files = fitq_files(man, name)
    if not files:
        raise Refused(f"{MANIFEST.name} pins no files for {shown(name.lower())}",
                      f"the manifest ({MANIFEST}) is not there yet or lists no {name}")
    if table and table not in TABLES and table != "own":
        raise Refused(f"the engram table {table} is not one of the repo's: " + ", ".join(TABLES))
    d, pins, notes = Path(model_dir), fitq_pins(man, name), []
    home = fitq_home(d, name, man)
    if table and table != "own":
        notes.append(f"the engram table {table}: {name} reads its own n-gram table (inside {FITQ_FILE}) - the GGUF "
                     "tables are for the GGUF quants")
    if mtp == "q8":
        notes.append(f"the MTP file: {name} drafts with the MTP block in its own file - the Q8_0 MTP file is for the "
                     "GGUF quants")
    hub_folder = str(fitq_entry(man, name).get("hub_folder") or "").strip("/")
    wants = [Want("part", f"{hub_folder}/{p}" if hub_folder else p, home / p, pins[p]) for p in files]
    mmproj = vision_want(pinned(man), d, vision, backend, engine_flags, notes)
    return {"name": name, "key": name.lower(), "first": home, "table": None, "mtp": None, "mmproj": mmproj,
            "skipped": None, "notes": notes, "bundled": None, "table_type": None, "fitq": True,
            "wants": wants + ([mmproj] if mmproj else [])}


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
    """A Qwen4 MoE GGUF of the user's own in a folder (or the file): its first part, by tools/qwen4moe_detect.py."""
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


def source_size(first: Path) -> int:
    """The size the tokenizer's record keeps of its source: the GGUF's, or an EXL3 folder's tokenizer files'
    (EXL3_READS) - a change of either writes the tokenizer again."""
    p = Path(first)
    if not p.is_dir():
        return p.stat().st_size
    return sum((p / n).stat().st_size for n in EXL3_READS if (p / n).is_file())


def tokenizer(first: Path, out: Path, own_template: Path | None = None, again: bool = False) -> tuple:
    """<model folder>/maya-qwen4moe/tokenizer from the GGUF (serve/qwen4_tokenizer.py: tokenizer.json with pre
    "qwen4", vocab.json, merges.txt, the chat template): (its folder, a line to say).  The template: a
    chat_template.jinja beside the model wins, else the GGUF's own, else tools/qwen4/chat_template.jinja.  Written
    again only when the GGUF, the template or the tokenizer module changed.  An EXL3 or FITQ folder (first a folder): its
    tokenizer.json read as the converter reads it (from_hf_dir: the GGUFs' vocabulary, merges and end ids), and the
    template the GGUFs carry (tools/qwen4/chat_template.jinja, the one the server is checked with) unless one is beside
    the model - the folder's own chat_template.jinja is another version of it (it opens <think> itself)."""
    tdir = Path(out) / "tokenizer"
    exl3 = Path(first).is_dir()
    sig = {"name": Path(first).name, "size": source_size(first), "tokenizer": tokenizer_hash(),
           "template": hashlib.sha256(own_template.read_bytes()).hexdigest()[:16] if own_template else None}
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
    tok = Qwen4Tokenizer.from_hf_dir(first) if exl3 else Qwen4Tokenizer.from_gguf(first)
    write_pack_dir(tok, tdir)
    embedded = None if exl3 else tok.chat_template
    if own_template is not None:
        (tdir / "chat_template.jinja").write_text(own_template.read_text(encoding="utf-8"), encoding="utf-8")
        said = "the chat template beside the model"
    elif embedded:
        said = "the GGUF's own chat template"
        if TEMPLATE.is_file() and TEMPLATE.read_text(encoding="utf-8").strip() != embedded.strip():
            said += f" (it differs from {TEMPLATE.relative_to(ROOT)}; the GGUF's is used, as llama.cpp does)"
    else:
        (tdir / "chat_template.jinja").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
        if exl3:
            theirs = tok.chat_template or ""
            said = f"the chat template unsloth's GGUFs carry ({TEMPLATE.relative_to(ROOT)}" + (
                "; the EXL3 folder's own differs, and is not used)" if theirs.replace("\r\n", "\n").strip() !=
                TEMPLATE.read_text(encoding="utf-8").replace("\r\n", "\n").strip() and theirs else ")")
        else:
            said = f"the model's chat template ({TEMPLATE.relative_to(ROOT)}: the GGUF has none)"
    (Path(out) / SOURCES).write_text(json.dumps(sig, indent=1), encoding="utf-8")
    return tdir, f"tokenizer: {tdir} (pre {tok.pre}, {tok.n_vocab} tokens; {said})"


# ---------------------------------------------------------------------------------------------------- the config
def engine_args(first: Path, ctx: int, kv: str, gpus, drafting: str, cal_file: Path,
                reserve_gb: float | None = None, table: Path | None = None, mtp: Path | None = None,
                mmproj: Path | None = None, backend: str = "cpu") -> list:
    """The config's engine arguments (docs/qwen4moe/PROTOCOL.md 10.1): the GGUF read in place, the context, the
    cache, the backend (none: the engine's default, the CPU), the GPU ids (the PC's own, which the engine opens with
    CUDA_DEVICE_ORDER=PCI_BUS_ID - maya.py - so that --gpus 0 is the first card the setup picked; a count 0..N-1 is
    taken as the ids), the reserve, drafting, the options' files, the calibration store, and the expert profile - the
    one a backend learned beside the store first, the shipped starting one otherwise."""
    args = ["--serve", "--model", str(first), "--max-context", str(int(ctx)),
            "--kv", kv_of(kv)]
    if isinstance(gpus, int):
        gpus = list(range(max(0, gpus)))
    gpus = [int(g) for g in (gpus or [])]
    if backend and backend != "cpu":
        args += ["--backend", backend]
    if len(gpus) > 1:
        args += ["--gpus", ",".join(str(i) for i in gpus)]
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


def installer(key, quant: str, drafting: str, table: str | None, mtp: str, vision: str) -> dict:
    """The config's installer record of the choices (maya.py adds the folders and the date)."""
    return {"family": FAMILY, "quant": quant, **({"qwen4moe_quant": key} if key else {}), "drafting": drafting,
            "engram": table, "mtp": mtp, "vision": vision}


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
    stands in for may be missing), the --ple table, the MTP file, the vision file.  An EXL3 quant: its folder (--model)
    and the files the engine reads in it (exl3_reads); a FITQ quant's likewise (fitq_reads)."""
    args = [str(x) for x in cfg.get("args") or []]
    val = lambda f: Path(args[args.index(f) + 1]) if f in args[:-1] else None  # noqa: E731
    first, out = val("--model"), []
    if first is not None:
        out.append(first)
        m = SPLIT_RX.search(first.name)
        if first.is_dir():                         # (an EXL3 or FITQ folder: the files the engine reads in it)
            out += fitq_reads(first) if fitq_config(first) is not None else exl3_reads(first)
        elif m:
            count = int(m.group(2))
            parts = [first.with_name(first.name[:m.start()] + f"-{i:05d}-of-{count:05d}.gguf")
                     for i in range(2, count + 1)]
            out += parts[:-1] if val(PLE_FLAG) is not None else parts
    out += [p for p in (val(PLE_FLAG), val(MTP_FLAG), val(MMPROJ_FLAG)) if p is not None]
    return out


def exl3_reads(folder) -> list:
    """The files maya-qwen4moe reads in an EXL3 folder: config.json and the tokenizer's (EXL3_READS), the model files
    its model.safetensors.index.json names (every model*.safetensors there without one) and the n-gram table."""
    d = Path(folder)
    try:
        index = json.loads((d / "model.safetensors.index.json").read_text(encoding="utf-8-sig"))
        shards = sorted({str(v) for v in (index.get("weight_map") or {}).values()})
    except (OSError, ValueError, AttributeError):
        shards = sorted(p.name for p in d.glob("model*.safetensors"))
    return [d / n for n in (*EXL3_READS, *shards, EXL3_TABLE)]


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
    model = Path(args[args.index("--model") + 1]) if "--model" in args[:-1] else None
    kind = ("FITQ" if fitq_config(model) is not None else "EXL3") if model is not None and model.is_dir() else "GGUF"
    return [f"{SHOWN}: the engine reads the {kind} files in place (no pack) and computes {where};",
            "loading takes seconds to a minute, the engram table stays in RAM; one answer at a time" +
            (", pictures read by the vision file." if pictures else ", text only.")]
