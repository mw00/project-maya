"""tools/local_model.py - inspect, discover and pick user-supplied local models (GGUF and EXL3) across every family
Project Maya runs, without reading whole files or requiring CLI flags.

- `inspect_path(path)`: fast header-only inspection of a file or folder (milliseconds, no SHA-256) that detects model
  family, format (GGUF or EXL3), shard completeness, size, companion vision mmproj, and known Maya/manifest quant id.
- `discover_local_models(dirs, configs)`: scans Maya's models folders (and optional extra folders) for ready-to-use
  local models, noting which ones already have a maya-*.json config.
- `pick_native_path(kind, initial_dir, title)`: opens a native OS folder or .gguf file picker in an isolated child
  process (on Windows: high-DPI tkinter filedialog, falling back to PowerShell Windows Forms if tkinter is absent).
"""
from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIN = os.name == "nt"
MAC = sys.platform == "darwin"

# GGUF header types (matching tools/gguf_reader.py)
GGUF_MAGIC = 0x46554747  # b"GGUF"
GGUF_SCALAR = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
GGUF_STR = 8
GGUF_ARR = 9

SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)

# GGUF general.architecture -> (family, display label, sub-family)
GGUF_ARCH_MAP = {
    "glm5-next": ("glm", "GLM-5.3-Flash", "flash"),
    "glm5next": ("glm", "GLM-5.3-Flash", "flash"),
    "glm-dsa": ("glm", "GLM-5.3 (744B)", "glm53"),
    "deepseek41": ("deepseek", "DeepSeek-V4.1-Flash-1017", None),
    "minimax-m3": ("minimax", "MiniMax-M3.1-Flash", None),
    "qwen4exp": ("qwen", "Qwen-3.8-Flash-Next", None),
    "hy_v4_flash": ("hy4", "Hy4-Flash", None),
    "inkling2": ("ik2", "Inkling 2", None),
    "bailingmoe3": ("ling", "Ling-3.2-air", None),
}

# EXL3 config.json model_type -> (family, display label, sub-family)
EXL3_MODEL_TYPE_MAP = {
    "glm5_next": ("glm", "GLM-5.3-Flash", "exl3"),
    "minimax_m3_vl": ("minimax", "MiniMax-M3.1-Flash", "exl3"),
    "deepseek_v41": ("deepseek", "DeepSeek-V4.1-Flash-1017", "exl3"),
}

# Auxiliary GGUF architectures/types that are companions, never standalone models
AUX_GGUF_ARCHS = frozenset({
    "clip", "controlvector", "dflash", "deepseek41-engram", "hy_v4_flash_dfly", "inkling2-mtp",
})
AUX_GGUF_TYPES = frozenset({"mmproj", "drafter", "mtp"})
AUX_NAME_PARTS = ("mmproj", "refusal-direction", "maya-indexers", "vocab.gguf")
SKIP_SCAN_DIRS = frozenset({
    "pack", "tokenizer", "vision", "dspark", "mtp", "refusal-directions",
    "maya-ds4", "maya-mm3", "maya-hy4", "maya-ik2", "maya-ling",
    "Engram-Q6_K", "GLM-5.3-Flash-DFlash2",
})


def clean_path(raw: str | os.PathLike) -> Path:
    """Normalize a path typed, pasted, or dragged by the user (strips whitespace and matching quotes)."""
    s = str(raw or "").strip()
    if s.startswith("& ") and len(s) > 2:
        s = s[2:].strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    elif s.startswith('"') and s.endswith('\\"'):
        # Windows C-runtime quoting quirk when someone passes "D:\dir\"
        s = s[1:-2] + "\\"
    return Path(s).expanduser()


def _read_u32(f) -> int:
    b = f.read(4)
    if len(b) < 4:
        raise ValueError("short header")
    return struct.unpack("<I", b)[0]


def _read_u64(f) -> int:
    b = f.read(8)
    if len(b) < 8:
        raise ValueError("short header")
    return struct.unpack("<Q", b)[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    if n > (1 << 20):
        raise ValueError("string too large")
    b = f.read(n)
    if len(b) < n:
        raise ValueError("short string")
    return b.decode("utf-8", "replace")


def _read_scalar(f, vtype: int):
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[vtype]
    sz = GGUF_SCALAR[vtype]
    b = f.read(sz)
    if len(b) < sz:
        raise ValueError("short scalar")
    return struct.unpack(fmt, b)[0]


def read_gguf_info(path: Path) -> dict | None:
    """Fast header-only read of a GGUF file's identity metadata (architecture, type, name, blocks, experts, splits).
    Returns None if the file is not a readable GGUF."""
    try:
        with open(path, "rb") as f:
            hdr = f.read(24)
            if len(hdr) < 24:
                return None
            magic, _ver, n_tensors, n_kv = struct.unpack("<IIQQ", hdr)
            if magic != GGUF_MAGIC:
                return None
            meta: dict = {}
            wanted_suffixes = (".block_count", ".expert_count", ".context_length")
            wanted_exact = {"general.architecture", "general.type", "general.name", "general.basename",
                            "general.size_label", "split.no", "split.count", "clip.projector_type"}
            for _ in range(min(n_kv, 96)):
                key = _read_str(f)
                vtype = _read_u32(f)
                if vtype == GGUF_STR:
                    val = _read_str(f)
                    if key in wanted_exact or key.endswith(wanted_suffixes):
                        meta[key] = val
                elif vtype == GGUF_ARR:
                    etype = _read_u32(f)
                    count = _read_u64(f)
                    if etype == GGUF_STR:
                        # String arrays (e.g. tokenizer vocab) come after architecture/geometry keys; stop fast
                        break
                    esize = GGUF_SCALAR.get(etype)
                    if esize is None:
                        break
                    f.seek(esize * count, 1)
                elif vtype in GGUF_SCALAR:
                    val = _read_scalar(f, vtype)
                    if key in wanted_exact or key.endswith(wanted_suffixes):
                        meta[key] = val
                else:
                    break
            arch = str(meta.get("general.architecture") or "")
            return {
                "arch": arch,
                "type": str(meta.get("general.type") or ""),
                "name": str(meta.get("general.name") or ""),
                "n_tensors": n_tensors,
                "block_count": meta.get(f"{arch}.block_count") if arch else None,
                "expert_count": meta.get(f"{arch}.expert_count") if arch else None,
                "context_length": meta.get(f"{arch}.context_length") if arch else None,
                "split_no": meta.get("split.no"),
                "split_count": meta.get("split.count"),
                "projector_type": str(meta.get("clip.projector_type") or ""),
            }
    except (OSError, ValueError, KeyError, struct.error):
        return None


def _is_aux_gguf(path: Path, info: dict) -> bool:
    low = path.name.lower()
    if low == "maya-exl3.gguf" or any(tok in low for tok in AUX_NAME_PARTS):
        return True
    if info.get("arch") in AUX_GGUF_ARCHS or info.get("type") in AUX_GGUF_TYPES:
        return True
    # Pure vocab / metadata file with 0 tensors and not shard 1 of a split set
    if info.get("n_tensors", 0) == 0 and not SHARD_RE.search(path.name):
        return True
    return False


def _shard_group(first: Path) -> tuple[list[Path], int, list[str]]:
    """Return (present_shards, expected_total, missing_names) for a GGUF file (single or split)."""
    m = SHARD_RE.search(first.name)
    if not m:
        return [first], 1, []
    total = int(m.group(2))
    prefix = first.name[:m.start()]
    present, missing = [], []
    for i in range(1, total + 1):
        p = first.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf"
        if p.is_file():
            present.append(p)
        else:
            missing.append(p.name)
    return present, total, missing


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _manifest_match_quant(family: str, fmt: str, folder: Path, file_names: set[str],
                          file_sizes: dict[str, int], root: Path = ROOT,
                          bits: float | None = None) -> str | None:
    """Fast match (by filename or size, never SHA-256) of a local folder against Maya's download manifests."""
    tools = root / "tools"
    names_lower = {n.lower() for n in file_names}

    def _matches_files(files_map: dict, was: list | None = None) -> bool:
        expected = [Path(k).name.lower() for k in files_map if k.lower().endswith(".gguf")]
        if any(e in names_lower for e in expected):
            return True
        if was and any(Path(w).name.lower() in names_lower for w in was):
            return True
        # Match by shard-stripped stem (handles re-sharded splits like -00001-of-00009 vs -00001-of-00010)
        exp_stems = {SHARD_RE.sub("", e) for e in expected}
        have_stems = {SHARD_RE.sub("", n) for n in names_lower if n.endswith(".gguf")}
        if exp_stems and (exp_stems & have_stems):
            return True
        # Match by exact size for large model files (> 100 MB) even if renamed
        big_expected = {v[0] if isinstance(v, list) else v for v in files_map.values()
                        if isinstance(v, (int, list)) and (v[0] if isinstance(v, list) else v) > (100 << 20)}
        if big_expected and any(sz in big_expected for sz in file_sizes.values()):
            return True
        return False

    if family == "deepseek":
        if fmt == "exl3":
            for qk, mf in (("exl3-2.25", "download-2.25bpw.json"), ("exl3", "download.json"),
                           ("exl3-3.5", "download-3.5bpw.json")):
                data = _read_json(tools / "ds4" / mf)
                fmap = data.get("files") or {}
                if fmap and _matches_files(fmap):
                    return qk
            if bits is not None:
                if abs(bits - 2.25) < 0.25:
                    return "exl3-2.25"
                if abs(bits - 3.5) < 0.25:
                    return "exl3-3.5"
                return "exl3"
            return "exl3"
        data = _read_json(tools / "ds4" / "download_gguf.json")
        # Map manifest quant section names to maya.py's DS4_QUANTS keys
        ds4_name_map = {
            "UD-Q8_K_XL": "gguf-q8",
            "UD-Q4_K_XL": "gguf-q4",
            "UD-IQ1_S": "gguf-iq1_s",
            "UD-IQ1_M": "gguf-iq1_m",
            "UD-IQ2_XXS": "gguf-iq2_xxs",
            "UD-Q2_K_XL": "gguf-q2_k_xl",
            "UD-IQ3_XXS": "gguf-iq3_xxs",
            "UD-IQ3_S": "gguf-iq3_s",
            "UD-Q3_K_XL": "gguf-q3_k_xl",
            "DeepSeek-V4.1-Flash-1017-Maya-S": "maya-s",
            "DeepSeek-V4.1-Flash-1017-Maya-M": "maya-m",
            "DeepSeek-V4.1-Flash-1017-Maya-XS": "maya-xs",
            "Maya-S": "maya-s",
            "Maya-M": "maya-m",
            "Maya-XS": "maya-xs",
            "Mix-128G": "abliterated-128g",
            "Mix-256G": "abliterated-256g",
        }
        quants = data.get("quants") or {}
        for section, entry in quants.items():
            if not isinstance(entry, dict):
                continue
            qk = ds4_name_map.get(section)
            if not qk:
                continue
            if _matches_files(entry.get("files") or {}):
                return qk
            for earlier in entry.get("earlier") or []:
                if isinstance(earlier, dict) and _matches_files(earlier.get("files") or {}):
                    return qk
        # Also check nested maya / abliterated sections in download_gguf.json
        for sub_key in ("maya", "abliterated"):
            sub = data.get(sub_key) or {}
            for section, entry in (sub.get("quants") or sub).items():
                if not isinstance(entry, dict) or not entry.get("files"):
                    continue
                qk = ds4_name_map.get(section)
                if qk and _matches_files(entry.get("files") or {}, entry.get("was")):
                    return qk
        return None

    if family == "minimax":
        if fmt == "exl3":
            return "exl3"
        data = _read_json(tools / "mm3" / "download_gguf.json")
        mm3_map = {"MiniMax-M3.1-Flash-Maya-XS": "gguf-xs", "MiniMax-M3.1-Flash-Maya-S": "gguf-s"}
        for section, entry in (data.get("quants") or {}).items():
            qk = mm3_map.get(section)
            if qk and isinstance(entry, dict) and _matches_files(entry.get("files") or {}, entry.get("was")):
                return qk
        return None

    if family == "hy4":
        data = _read_json(tools / "hy4" / "download.json")
        hy4_map = {"Hy4-Flash-Maya-XS": "maya-xs", "Hy4-Flash-Maya-S": "maya-s",
                   "Hy4-Flash-Maya-M": "maya-m", "Hy4-Flash-Maya-L": "maya-l", "Q4_K_M": "q4_k_m", "q4_k_m": "q4_k_m"}
        was = data.get("was") or {}
        sections = list((data.get("quants") or {}).items()) + list((data.get("others") or {}).items())
        for section, entry in sections:
            qk = hy4_map.get(section) or section.lower()
            if not isinstance(entry, dict):
                continue
            fmaps = [entry.get("files") or {}] + [lay.get("files") or {} for lay in (entry.get("layouts") or {}).values()
                                                  if isinstance(lay, dict)]
            for fmap in fmaps:
                alt = [w for k in fmap for w in (was.get(Path(k).name) or [])]
                if _matches_files(fmap, alt):
                    return qk
        return None

    if family == "qwen":
        for qk, mf in (("q5_k_m", "download.json"), ("ud-iq2_xs", "download_unsloth.json")):
            data = _read_json(tools / "qwen" / mf)
            if _matches_files(data.get("files") or {}):
                return qk
        return None

    if family == "ik2":
        data = _read_json(tools / "ik2" / "download.json")
        if _matches_files(data.get("files") or {}):
            return data.get("quant") or "maya-l"
        for qk, entry in (data.get("earlier") or {}).items():
            if isinstance(entry, dict) and _matches_files(entry.get("files") or {}):
                return qk
        small = data.get("small") or {}
        if _matches_files(small.get("files") or {}):
            return small.get("quant") or "iq2_xxs-mix"
        for qk, entry in (small.get("sizes") or {}).items():
            if isinstance(entry, dict) and _matches_files(entry.get("files") or {}):
                return qk
        return None

    if family == "ling":
        data = _read_json(tools / "ling" / "download.json")
        ling_map = {"Ling-3.2-air-Maya-S": "maya-s", "Ling-3.2-air-Maya-M": "maya-m", "Ling-3.2-air-Maya-L": "maya-l"}
        for section, entry in (data.get("quants") or {}).items():
            qk = ling_map.get(section)
            if qk and isinstance(entry, dict) and _matches_files(entry.get("files") or {}):
                return qk
        return None

    return None


def _display_quant(family: str, fmt: str, first: Path | None, folder: Path, quant: str | None,
                   bits: float | None = None) -> str:
    if fmt == "exl3":
        if bits is not None:
            return f"EXL3 {bits:g} bpw"
        return folder.name
    if quant:
        return quant
    if first is not None:
        stem = SHARD_RE.sub("", first.name)
        stem = stem[:-5] if stem.lower().endswith(".gguf") else stem
        # Trim redundant family prefix for cleaner display
        for prefix in ("GLM-5.3-Flash-", "GLM-5.3-", "DeepSeek-V4.1-Flash-1017-", "MiniMax-M3.1-Flash-",
                       "Hy4-Flash-", "Ling-3.2-air-", "Inkling-2-Small-", "Inkling-2-Mini-"):
            if stem.lower().startswith(prefix.lower()) and len(stem) > len(prefix):
                return stem[len(prefix):]
        return stem
    return folder.name


def _has_mmproj_beside(folder: Path) -> bool:
    try:
        if any("mmproj" in p.name.lower() for p in folder.glob("*.gguf")):
            return True
        vis = folder / "vision"
        if vis.is_dir() and any("mmproj" in p.name.lower() for p in vis.glob("*.gguf")):
            return True
    except OSError:
        pass
    return False


def _inspect_exl3_dir(folder: Path, root: Path = ROOT) -> dict | None:
    conf = _read_json(folder / "config.json")
    qcfg = conf.get("quantization_config") or {}
    if not isinstance(qcfg, dict) or qcfg.get("quant_method") != "exl3":
        return None
    mtype = str(conf.get("model_type") or "")
    mapped = EXL3_MODEL_TYPE_MAP.get(mtype)
    if mapped is None:
        return {
            "unsupported": True,
            "reason": f"{folder.name} is an EXL3 {mtype!r} model, which Project Maya does not run",
        }
    family, label, sub = mapped
    bits = qcfg.get("bits")
    try:
        bits = float(bits) if bits is not None else None
    except (TypeError, ValueError):
        bits = None
    idx = _read_json(folder / "model.safetensors.index.json")
    wmap = idx.get("weight_map") if isinstance(idx.get("weight_map"), dict) else {}
    if wmap:
        expected = sorted(set(wmap.values()))
        present = [folder / n for n in expected if (folder / n).is_file()]
        missing = [n for n in expected if not (folder / n).is_file()]
        extra = [p for p in sorted(folder.glob("*.safetensors")) if p.name not in expected]
        all_files = present + extra
        total_shards = len(expected)
        have_shards = len(present)
    else:
        all_files = sorted(folder.glob("*.safetensors"))
        missing = [] if all_files else ["model.safetensors.index.json"]
        total_shards = len(all_files)
        have_shards = len(all_files)
    file_sizes = {}
    size_bytes = 0
    for p in all_files:
        try:
            sz = p.stat().st_size
            file_sizes[p.name] = sz
            size_bytes += sz
        except OSError:
            pass
    quant = _manifest_match_quant(family, "exl3", folder, set(file_sizes), file_sizes, root=root, bits=bits)
    dquant = _display_quant(family, "exl3", None, folder, quant, bits=bits)
    return _make_entry(
        family=family, sub=sub, fmt="exl3", label=label, quant=quant, display_quant=dquant,
        path=folder, folder=folder, first_file=folder / "config.json",
        shards_have=have_shards, shards_total=total_shards, missing_shards=missing,
        size_bytes=size_bytes, has_mmproj=False, arch=mtype, bits=bits,
    )


def _inspect_gguf_file(file_path: Path, root: Path = ROOT, multi_in_dir: bool = False) -> dict | None:
    info = read_gguf_info(file_path)
    if info is None:
        return None
    if _is_aux_gguf(file_path, info):
        return None
    arch = info["arch"]
    mapped = GGUF_ARCH_MAP.get(arch)
    if mapped is None:
        return {
            "unsupported": True,
            "reason": f"{file_path.name} has GGUF architecture {arch or '(unknown)'!r}, which Project Maya does not run",
        }
    family, label, sub = mapped
    # Resolve shard 1 if user pointed at shard 2..N
    m = SHARD_RE.search(file_path.name)
    first = file_path
    if m and int(m.group(1)) != 1:
        cand = file_path.parent / f"{file_path.name[:m.start()]}-00001-of-{m.group(2)}.gguf"
        if cand.is_file():
            first = cand
            info = read_gguf_info(first) or info
    present, total, missing = _shard_group(first)
    # Inkling 2: distinguish Mini (24 layers, 128 experts) vs Small (48 layers, 384 experts)
    if family == "ik2":
        blocks = info.get("block_count") or 0
        experts = info.get("expert_count") or 0
        is_small = (blocks >= 40) or (experts >= 256) or ("small" in first.name.lower())
        sub = "small" if is_small else "mini"
        label = "Inkling 2 Small" if is_small else "Inkling 2 Mini"
    file_sizes = {}
    size_bytes = 0
    for p in present:
        try:
            sz = p.stat().st_size
            file_sizes[p.name] = sz
            size_bytes += sz
        except OSError:
            pass
    quant = _manifest_match_quant(family, "gguf", first.parent, set(file_sizes), file_sizes, root=root)
    dquant = _display_quant(family, "gguf", first, first.parent, quant)
    target_path = first if multi_in_dir else first.parent
    return _make_entry(
        family=family, sub=sub, fmt="gguf", label=label, quant=quant, display_quant=dquant,
        path=target_path, folder=first.parent, first_file=first,
        shards_have=len(present), shards_total=total, missing_shards=missing,
        size_bytes=size_bytes, has_mmproj=_has_mmproj_beside(first.parent), arch=arch,
    )


def _make_entry(*, family: str, sub: str | None, fmt: str, label: str, quant: str | None,
                display_quant: str, path: Path, folder: Path, first_file: Path | None,
                shards_have: int, shards_total: int, missing_shards: list[str],
                size_bytes: int, has_mmproj: bool, arch: str, bits: float | None = None) -> dict:
    size_gb = size_bytes / 1e9
    parts = [fmt.upper()]
    if shards_total > 1:
        parts.append(f"{shards_have}/{shards_total} shards" if missing_shards else f"{shards_total} shards")
    if size_gb >= 0.05:
        parts.append(f"{size_gb:.1f} GB")
    summary = f"{label} · {display_quant} ({', '.join(parts)})"
    return {
        "family": family,
        "sub": sub,
        "format": fmt,
        "label": label,
        "quant": quant,
        "display_quant": display_quant,
        "path": path,
        "dir": folder,
        "first_file": first_file,
        "shards_have": shards_have,
        "shards_total": shards_total,
        "missing_shards": missing_shards,
        "complete": not missing_shards,
        "size_bytes": size_bytes,
        "size_gb": size_gb,
        "has_mmproj": has_mmproj,
        "arch": arch,
        "bits": bits,
        "summary": summary,
    }


def _scan_single_dir(folder: Path, root: Path = ROOT) -> tuple[list[dict], list[str]]:
    """Inspect a single directory (non-recursive) for EXL3 or GGUF models. Returns (models, unsupported_reasons)."""
    models, reasons = [], []
    exl3 = _inspect_exl3_dir(folder, root=root)
    if exl3 is not None:
        if exl3.get("unsupported"):
            reasons.append(exl3["reason"])
        else:
            models.append(exl3)
            return models, reasons
    try:
        ggufs = sorted(p for p in folder.glob("*.gguf") if p.is_file())
    except OSError:
        ggufs = []
    # Deduplicate split sets so we only inspect shard 1 (or the first available shard if shard 1 is missing)
    seen_prefixes: set[str] = set()
    candidates: list[Path] = []
    for p in ggufs:
        m = SHARD_RE.search(p.name)
        if m:
            pref = p.name[:m.start()].lower()
            if pref in seen_prefixes:
                continue
            seen_prefixes.add(pref)
        candidates.append(p)
    found_raw = []
    for p in candidates:
        res = _inspect_gguf_file(p, root=root, multi_in_dir=False)
        if res is None:
            continue
        if res.get("unsupported"):
            reasons.append(res["reason"])
        else:
            found_raw.append(res)
    if len(found_raw) > 1:
        # Multiple distinct GGUF models share this directory: point each entry at its specific first shard
        for item in found_raw:
            item["path"] = item["first_file"]
    models.extend(found_raw)
    return models, reasons


def inspect_path(raw_path: str | os.PathLike, root: Path = ROOT, max_depth: int = 2) -> dict:
    """Inspect a user-supplied file or folder.
    Returns {"ok": bool, "models": [model_dict, ...], "error": str | None}."""
    p = clean_path(raw_path)
    if not str(p):
        return {"ok": False, "models": [], "error": "No path was given."}
    try:
        p = p.resolve()
    except OSError:
        pass
    if not p.exists():
        return {"ok": False, "models": [], "error": f"Path does not exist: {p}"}

    if p.is_file():
        if p.name.lower() in ("config.json", "model.safetensors.index.json") or p.suffix.lower() == ".safetensors":
            exl3 = _inspect_exl3_dir(p.parent, root=root)
            if exl3 and not exl3.get("unsupported"):
                return {"ok": True, "models": [exl3], "error": None}
            if exl3 and exl3.get("unsupported"):
                return {"ok": False, "models": [], "error": exl3["reason"]}
            return {"ok": False, "models": [], "error": f"{p.parent} is not a supported EXL3 model folder."}
        if p.suffix.lower() == ".gguf":
            siblings, _ = _scan_single_dir(p.parent, root=root)
            multi = len(siblings) > 1
            res = _inspect_gguf_file(p, root=root, multi_in_dir=multi)
            if res is None:
                return {"ok": False, "models": [],
                        "error": f"{p.name} is not a standalone model GGUF (it may be a vision mmproj, drafter, or damaged file)."}
            if res.get("unsupported"):
                return {"ok": False, "models": [], "error": res["reason"]}
            return {"ok": True, "models": [res], "error": None}
        return {"ok": False, "models": [],
                "error": f"{p.name}: expected a .gguf file or a folder containing GGUF / EXL3 model files."}

    # Directory: check directly first, then scan up to max_depth subdirectories if empty
    models, reasons = _scan_single_dir(p, root=root)
    if not models and max_depth > 0:
        queue_dirs = [(p, 0)]
        while queue_dirs:
            cur, depth = queue_dirs.pop(0)
            if depth >= max_depth:
                continue
            try:
                children = sorted(c for c in cur.iterdir()
                                  if c.is_dir() and not c.name.startswith(".") and c.name not in SKIP_SCAN_DIRS)
            except OSError:
                continue
            for child in children:
                sub_models, sub_reasons = _scan_single_dir(child, root=root)
                models.extend(sub_models)
                reasons.extend(sub_reasons)
                if not sub_models:
                    queue_dirs.append((child, depth + 1))

    if models:
        return {"ok": True, "models": models, "error": None}
    if reasons:
        return {"ok": False, "models": [], "error": reasons[0]}
    return {"ok": False, "models": [], "error": f"No supported GGUF or EXL3 model files found in {p}."}


def _config_target_dirs(cfg_path: Path) -> set[str]:
    """Normalized folders/files that a maya-*.json config already runs from."""
    out: set[str] = set()
    cfg = _read_json(cfg_path)
    inst = cfg.get("installer") or {}
    for k in ("gguf_dir", "model_dir"):
        if inst.get(k):
            try:
                out.add(os.path.normcase(str(Path(inst[k]).resolve())))
            except OSError:
                pass
    args = [str(x) for x in (cfg.get("args") or [])]
    for flag in ("--glm-pack", "--pack", "--model", "--gguf", "-m"):
        if flag in args[:-1]:
            val = Path(args[args.index(flag) + 1])
            try:
                res = val.resolve()
                out.add(os.path.normcase(str(res)))
                out.add(os.path.normcase(str(res.parent)))
            except OSError:
                pass
    return out


def match_existing_config(model: dict, config_paths: list[Path]) -> Path | None:
    """Return the existing maya-*.json config that already runs `model`, or None."""
    m_dir = os.path.normcase(str(model["dir"].resolve()))
    m_first = os.path.normcase(str(model["first_file"].resolve())) if model.get("first_file") else None
    for cp in config_paths:
        targets = _config_target_dirs(cp)
        if m_first and m_first in targets:
            return cp
        # If multiple models live in the same folder, only match by exact file; otherwise folder match is enough
        if model["path"] == model["dir"] and m_dir in targets:
            return cp
    return None


def discover_local_models(search_dirs: list[Path], config_paths: list[Path] | None = None,
                          root: Path = ROOT, max_depth: int = 2) -> list[dict]:
    """Scan `search_dirs` for supported local models. Annotates each with `config` (Path | None) if already set up.
    Unconfigured models come first."""
    configs = list(config_paths or [])
    seen_keys: set[tuple[str, str]] = set()
    found: list[dict] = []
    for base in search_dirs:
        try:
            d = Path(base).expanduser().resolve()
        except OSError:
            continue
        if not d.is_dir():
            continue
        res = inspect_path(d, root=root, max_depth=max_depth)
        for m in res["models"]:
            key = (os.path.normcase(str(m["dir"].resolve())),
                   os.path.normcase(str(m["first_file"].resolve())) if m.get("first_file") else "")
            if key in seen_keys:
                continue
            seen_keys.add(key)
            cfg = match_existing_config(m, configs)
            m["config"] = cfg
            found.append(m)
    found.sort(key=lambda m: (m["config"] is not None, m["label"].lower(), m["display_quant"].lower()))
    return found


# ------------------------------------------------------------------------------------------------ native OS picker
def native_picker_available() -> bool:
    """Whether a native graphical folder/file picker can be opened on this machine."""
    if WIN or MAC:
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


_TK_PICKER = r"""
import os, sys
if os.name == "nt":
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
import tkinter as tk
from tkinter import filedialog
kind, initial, title = sys.argv[1], sys.argv[2], sys.argv[3]
root = tk.Tk()
root.withdraw()
try:
    root.attributes("-topmost", True)
except Exception:
    pass
root.update()
kw = {"title": title}
if initial and os.path.isdir(initial):
    kw["initialdir"] = initial
if kind == "file":
    path = filedialog.askopenfilename(
        filetypes=[("GGUF model files", "*.gguf"), ("All files", "*.*")], **kw)
else:
    path = filedialog.askdirectory(mustexist=True, **kw)
root.destroy()
if path:
    sys.stdout.write(path)
"""

_PS_FOLDER_PICKER = r"""
Add-Type -AssemblyName System.Windows.Forms | Out-Null
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$owner.StartPosition = 'CenterScreen'
$dlg = New-Object System.Windows.Forms.FolderBrowserDialog
$dlg.Description = $env:MAYA_PICK_TITLE
$dlg.UseDescriptionForTitle = $true
if ($env:MAYA_PICK_INIT -and (Test-Path -LiteralPath $env:MAYA_PICK_INIT)) { $dlg.SelectedPath = $env:MAYA_PICK_INIT }
if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {
    [Console]::Out.Write($dlg.SelectedPath)
}
$owner.Dispose()
"""

_PS_FILE_PICKER = r"""
Add-Type -AssemblyName System.Windows.Forms | Out-Null
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$owner.StartPosition = 'CenterScreen'
$dlg = New-Object System.Windows.Forms.OpenFileDialog
$dlg.Title = $env:MAYA_PICK_TITLE
$dlg.Filter = 'GGUF model files (*.gguf)|*.gguf|All files (*.*)|*.*'
if ($env:MAYA_PICK_INIT -and (Test-Path -LiteralPath $env:MAYA_PICK_INIT)) { $dlg.InitialDirectory = $env:MAYA_PICK_INIT }
if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {
    [Console]::Out.Write($dlg.FileName)
}
$owner.Dispose()
"""


def pick_native_path(kind: str = "folder", initial_dir: Path | str | None = None,
                     title: str | None = None) -> str | None:
    """Open a native OS folder or .gguf file picker in a child process (safe alongside Textual's event loop).
    Returns the chosen path string, or None if cancelled or unavailable."""
    if not native_picker_available():
        return None
    title = title or ("Select a .gguf model file" if kind == "file" else "Select a model folder")
    init = str(initial_dir) if initial_dir and Path(initial_dir).is_dir() else ""

    # 1. Try tkinter in an isolated subprocess (fast, modern Explorer dialog on Windows, cross-platform)
    try:
        r = subprocess.run([sys.executable, "-c", _TK_PICKER, kind, init, title],
                           capture_output=True, text=True, timeout=600)
        if r.returncode == 0:
            picked = r.stdout.strip()
            return picked or None
    except (OSError, subprocess.SubprocessError):
        pass

    # 2. Windows fallback: PowerShell + System.Windows.Forms (built into Windows 10/11)
    if WIN:
        script = _PS_FILE_PICKER if kind == "file" else _PS_FOLDER_PICKER
        env = dict(os.environ, MAYA_PICK_INIT=init, MAYA_PICK_TITLE=title)
        try:
            r = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", script],
                capture_output=True, text=True, timeout=600, env=env,
            )
            if r.returncode == 0:
                picked = r.stdout.strip()
                return picked or None
        except (OSError, subprocess.SubprocessError):
            pass

    # 3. macOS fallback: AppleScript
    if MAC:
        expr = f'POSIX path of (choose file with prompt "{title}")' if kind == "file" else \
            f'POSIX path of (choose folder with prompt "{title}")'
        try:
            r = subprocess.run(["osascript", "-e", expr], capture_output=True, text=True, timeout=600)
            if r.returncode == 0:
                picked = r.stdout.strip()
                return picked or None
        except (OSError, subprocess.SubprocessError):
            pass

    return None
