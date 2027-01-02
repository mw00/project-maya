# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
"""Idempotent, non-destructive MayaEngine v1.2.x to v2.0.0 upgrade importer.

Imports legacy ``<repo_root>/maya-*.json`` configurations into ``maya_app``'s
canonical per-user layout (``<config_dir>/models/<model_id>.json``,
``<data_dir>/library.json``, ``<config_dir>/selected_model.json``) without
ever editing, moving, or deleting legacy configs, packs, or model weights.

Also manages the one-off ``<config_dir>/v2_upgrade_notice.json`` state so the
v2.0.0 retired-model warning modal displays once only on upgrades detected over
an existing v1.2.x installation, stays permanently dismissed once acknowledged,
never shows on fresh v2.0.0 installs, and never shows on v2.0.1+.

Standard-library only, Python 3.10+.
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from . import config_store, registry
from .install.crypto import sha256_bytes, strict_json_loads
from .install.manager import (
    InstallError,
    InstallManager,
    LIBRARY_SCHEMA_VERSION,
    ModelImportError,
    _GGUF_SHARD_RE,
    _exclusive_install_lock,
    _has_gguf_magic,
    _json_file_bytes,
    atomic_write_json,
    resolve_model_shard_group,
    shared_install_lock_path,
)
from .paths import MayaPaths

LEGACY_FALLBACK_TAG = "v1.2.48"
LEGACY_FALLBACK_RELEASE_URL = "https://github.com/mw00/MayaEngine/releases/tag/v1.2.48"
LEGACY_ROLLBACK_COMMAND = "git checkout v1.2.48"
UPGRADE_NOTICE_FILENAME = "v2_upgrade_notice.json"
UPGRADE_OPERATIONAL_RETRY_FILENAME = "v2_operational_retry.json"
UPGRADE_IMPORT_MARKER_FILENAME = "v2_upgrade_import.json"
BLOCKED_SELECTION_FILENAME = "blocked_selection.json"
UPGRADE_REPO_MARKER_FILENAME = ".maya-upgraded-from-v1"
UPGRADE_NOTICE_SCHEMA = 1
UPGRADE_IMPORT_MARKER_SCHEMA = 2
MAX_LEGACY_CONFIG_BYTES = 1024 * 1024
MAX_SOURCES_JSON_BYTES = 1024 * 1024
MAX_DS4_TXT_BYTES = 64 * 1024

QWEN4_MISSING_FINAL_SHARD_COPY = (
    "MayaEngine 2.0.0 requires every numbered Qwen4 part. "
    "A separate PLE table cannot replace the last part in this release. "
    "Select a complete supported set, or keep using v1.2.48 with these files."
)

RETIRED_MODELS_INFO: Tuple[Dict[str, str], ...] = (
    {"id": "mm3", "name": "MiniMax-M3.1-Flash"},
    {"id": "ling", "name": "Ling-3.2-Air"},
    {"id": "qwen38", "name": "Qwen-3.8-Flash-Next"},
    {"id": "glm53-744b", "name": "GLM-5.3 (744B)"},
    {"id": "ik2-small", "name": "Inkling-2-Small (594B)"},
)

RETIRED_MODEL_DISPLAY_NAMES: Mapping[str, str] = {
    item["id"]: item["name"] for item in RETIRED_MODELS_INFO
}

IN_SCOPE_DISPLAY_NAMES: Mapping[str, str] = {
    "qwen4moe": "Qwen4-35B-A3B",
    "ik2": "Inkling 2 Mini",
    "nemochonk": "Mistral 5 Nano",
    "glm53": "GLM-5.3-Flash",
    "ds4": "DeepSeek-V4.1-Flash",
    "hy4": "Hy4.1-Flash",
}

_IN_SCOPE_SET = frozenset(registry.IN_SCOPE_MODEL_IDS)
_OUT_OF_SCOPE_SET = frozenset(registry.OUT_OF_SCOPE_MODEL_IDS)

_NON_MODEL_MAYA_JSON_NAMES = frozenset({
    "maya-build.json",
    "maya-instance.json",
    "maya-report.json",
    "maya-bench.json",
})

_VISION_ARG_FLAGS = frozenset({"--mmproj", "--vision", "--vision-model"})
_DRAFTER_VALUE_FLAGS = frozenset({"--draft-model", "--dspark", "--dflash", "--drafter"})
_DRAFTER_OPTIONAL_VALUE_FLAGS = frozenset({"--dfly2", "--mtp"})
_DRAFT_MODE_TOKENS = frozenset({"dflash2", "auto", "on", "off", "mtp", "lookup", "mtp+lookup", "none", "dfly2"})
_ENGRAM_ARG_FLAGS = frozenset({"--engram", "--engram-table"})
_PLE_ARG_FLAGS = frozenset({"--ple"})
_WEIGHT_ARG_FLAGS = frozenset({"--model", "-m", "--gguf"})
_PACK_ARG_FLAGS = frozenset({"--pack", "--glm-pack"})

_ALL_ALWAYS_VALUE_EXTRACTED_FLAGS = (
    _VISION_ARG_FLAGS
    | _DRAFTER_VALUE_FLAGS
    | _ENGRAM_ARG_FLAGS
    | _PLE_ARG_FLAGS
    | _WEIGHT_ARG_FLAGS
    | _PACK_ARG_FLAGS
)

# Legacy v1.2.48 engine flags that take a value token and are obsolete in maya-core.
_OBSOLETE_LEGACY_VALUE_FLAGS = frozenset({
    "--tp",
    "--cache-gb",
    "--dspark-conf",
    "--suffix-draft",
    "--mmap-experts",
    "--ssd-cache",
    "--ssd-policy",
    "--expert-profile",
    "--expert-profile-save",
    "--vram-experts",
    "--main-gpu",
    "--chunk",
    "--reserve-mib",
})

_SAFE_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_ASCII_INT_RE = re.compile(r"^[0-9]+$")


@dataclass
class LegacyImportResult:
    """Structured summary of an idempotent v1.2.x to v2.0.0 legacy import."""

    detected_legacy: bool = False
    imported_count: int = 0
    linked_models: List[Dict[str, Any]] = field(default_factory=list)
    detected_retired: List[Dict[str, Any]] = field(default_factory=list)
    missing_weight_warnings: List[Dict[str, Any]] = field(default_factory=list)
    skipped_configs: List[Dict[str, Any]] = field(default_factory=list)
    migration_notes: List[Dict[str, Any]] = field(default_factory=list)
    active_model_id: Optional[str] = None
    active_config_file: Optional[str] = None
    active_is_retired: bool = False
    active_retired_id: Optional[str] = None
    active_retired_name: Optional[str] = None
    active_config_failed: bool = False
    no_matching_backend: bool = False
    requested_backend: Optional[str] = None
    active_selection_status: str = ""
    notice_created: bool = False
    notice_path: Optional[Path] = None
    selected_written: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detected_legacy": self.detected_legacy,
            "imported_count": self.imported_count,
            "linked_models": list(self.linked_models),
            "detected_retired": list(self.detected_retired),
            "missing_weight_warnings": list(self.missing_weight_warnings),
            "skipped_configs": list(self.skipped_configs),
            "migration_notes": list(self.migration_notes),
            "active_model_id": self.active_model_id,
            "active_config_file": self.active_config_file,
            "active_is_retired": self.active_is_retired,
            "active_retired_id": self.active_retired_id,
            "active_retired_name": self.active_retired_name,
            "active_config_failed": self.active_config_failed,
            "no_matching_backend": self.no_matching_backend,
            "requested_backend": self.requested_backend,
            "active_selection_status": self.active_selection_status,
            "notice_created": self.notice_created,
            "notice_path": str(self.notice_path) if self.notice_path is not None else None,
            "selected_written": self.selected_written,
        }


def _current_app_version() -> str:
    """Return authoritative maya_app.__version__ dynamically so version bumps propagate everywhere."""
    from . import __version__ as _app_ver

    return str(_app_ver or "2.0.0").strip() or "2.0.0"


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _write_private_json(
    path: Path, payload: Mapping[str, Any], *, on_replaced: Optional[Callable[[], None]] = None,
) -> None:
    """Atomically write JSON with real POSIX 0o600 creation mode (propagating any errors)."""
    atomic_write_json(path, payload, mode=0o600, on_replaced=on_replaced)


def _slugify(text: str) -> str:
    s = _SAFE_SLUG_RE.sub("-", str(text or "").strip().lower()).strip("-_")
    return s[:48] or "model"


def _norm_config_key(name: str) -> str:
    """Normalize a legacy config filename using platform filesystem case rules (case-sensitive on POSIX, P1-2)."""
    return os.path.normcase(str(name or "").strip())


def _resolve_upgrade_lock_path(
    paths_or_config_dir: Union[MayaPaths, Path, str],
    *,
    data_dir: Optional[Union[Path, str]] = None,
) -> Path:
    """Resolve the shared install lock path consistently across MayaPaths and config_dir callers (R3-2)."""
    if isinstance(paths_or_config_dir, MayaPaths):
        return shared_install_lock_path(paths_or_config_dir.data_dir)
    if data_dir is not None and str(data_dir).strip():
        return shared_install_lock_path(Path(data_dir))
    cfg_dir = Path(paths_or_config_dir)
    if cfg_dir.name == "config":
        return shared_install_lock_path(cfg_dir.parent)
    return shared_install_lock_path(cfg_dir)


def _normalize_semver(version: Optional[str]) -> str:
    raw = str(version or "").strip()
    if raw.startswith(("v", "V")):
        raw = raw[1:].strip()
    return raw


def is_upgrade_notice_version_eligible(maya_version: Optional[str] = None) -> bool:
    """Strictly gate one-off v2.0.0 upgrade notice creation and display to version 2.0.0 only."""
    eff = _current_app_version() if maya_version is None else maya_version
    return _normalize_semver(eff) == "2.0.0"


def upgrade_notice_path(paths_or_config_dir: Union[MayaPaths, Path, str]) -> Path:
    """Return ``<config_dir>/v2_upgrade_notice.json``."""
    if isinstance(paths_or_config_dir, MayaPaths):
        return paths_or_config_dir.config_dir / UPGRADE_NOTICE_FILENAME
    return Path(paths_or_config_dir) / UPGRADE_NOTICE_FILENAME


def upgrade_operational_retry_path(paths_or_config_dir: Union[MayaPaths, Path, str]) -> Path:
    """Return ``<config_dir>/v2_operational_retry.json`` (separate from one-off migration notice)."""
    if isinstance(paths_or_config_dir, MayaPaths):
        return paths_or_config_dir.config_dir / UPGRADE_OPERATIONAL_RETRY_FILENAME
    return Path(paths_or_config_dir) / UPGRADE_OPERATIONAL_RETRY_FILENAME


def upgrade_import_marker_path(paths_or_config_dir: Union[MayaPaths, Path, str]) -> Path:
    """Return ``<config_dir>/v2_upgrade_import.json``."""
    if isinstance(paths_or_config_dir, MayaPaths):
        return paths_or_config_dir.config_dir / UPGRADE_IMPORT_MARKER_FILENAME
    return Path(paths_or_config_dir) / UPGRADE_IMPORT_MARKER_FILENAME


def blocked_selection_path(paths_or_config_dir: Union[MayaPaths, Path, str]) -> Path:
    """Return ``<config_dir>/blocked_selection.json`` (persisted refusal guard across launches, P1-1)."""
    if isinstance(paths_or_config_dir, MayaPaths):
        return paths_or_config_dir.config_dir / BLOCKED_SELECTION_FILENAME
    return Path(paths_or_config_dir) / BLOCKED_SELECTION_FILENAME


def _selected_model_file_digest(paths_or_config_dir: Union[MayaPaths, Path, str]) -> Optional[str]:
    import hashlib

    cfg_dir = paths_or_config_dir.config_dir if isinstance(paths_or_config_dir, MayaPaths) else Path(paths_or_config_dir)
    sel_p = cfg_dir / "selected_model.json"
    raw = _safe_read_regular_bytes(sel_p, max_bytes=MAX_LEGACY_CONFIG_BYTES)
    if raw is None:
        return None
    return hashlib.sha256(raw).hexdigest()


def read_blocked_selection(paths_or_config_dir: Union[MayaPaths, Path, str]) -> Optional[Dict[str, Any]]:
    """Return the persisted blocked-selection record when still active (P1-1), else None.

    Automatically yields when a newer ``selected_model.json`` has been written by explicit
    setup or repair since the block was recorded.
    """
    bp = blocked_selection_path(paths_or_config_dir)
    if not bp.exists() or bp.is_symlink():
        return None
    doc = _safe_read_json_dict(bp, max_bytes=MAX_LEGACY_CONFIG_BYTES)
    if not isinstance(doc, Mapping) or doc.get("blocked") is not True:
        return None
    cur_sel_digest = _selected_model_file_digest(paths_or_config_dir)
    rec_sel_digest = doc.get("selected_model_sha256")
    if cur_sel_digest is not None and cur_sel_digest != rec_sel_digest:
        return None
    return dict(doc)


def _write_blocked_selection(
    paths: MayaPaths,
    *,
    reason: str,
    message: str,
    source_root: Optional[Path] = None,
    active_config: Optional[str] = None,
    backend: Optional[str] = None,
    retired_id: Optional[str] = None,
    retired_name: Optional[str] = None,
) -> None:
    bp = blocked_selection_path(paths)
    if bp.is_symlink():
        raise config_store.ConfigStoreError(f"blocked selection file cannot be a symlink: {bp}")
    payload: Dict[str, Any] = {
        "schema": 1,
        "blocked": True,
        "reason": str(reason),
        "message": str(message),
        "source_root": str(source_root.resolve()) if source_root is not None else None,
        "active_config": str(active_config) if active_config else None,
        "backend": str(backend) if backend else None,
        "retired_id": str(retired_id) if retired_id else None,
        "retired_name": str(retired_name) if retired_name else None,
        "selected_model_sha256": _selected_model_file_digest(paths),
        "recorded_at": _utc_now_iso(),
    }
    bp.parent.mkdir(parents=True, exist_ok=True)
    _write_private_json(bp, payload)


def _blocked_selection_superseded_by_selection(paths_or_config_dir: Union[MayaPaths, Path, str]) -> bool:
    """Return True when ``blocked_selection.json`` exists but a newer ``selected_model.json``
    has durably replaced the selection recorded at refusal time (P1-1)."""
    bp = blocked_selection_path(paths_or_config_dir)
    if not bp.exists() or bp.is_symlink():
        return False
    doc = _safe_read_json_dict(bp, max_bytes=MAX_LEGACY_CONFIG_BYTES)
    if not isinstance(doc, Mapping) or doc.get("blocked") is not True:
        return False
    cur_sel_digest = _selected_model_file_digest(paths_or_config_dir)
    rec_sel_digest = doc.get("selected_model_sha256")
    return cur_sel_digest is not None and cur_sel_digest != rec_sel_digest


def _is_repair_of_blocked_selection(
    pre_blk: Optional[Mapping[str, Any]],
    *,
    root: Path,
    chosen_src_path: Optional[Path],
    chosen_backend: Optional[str],
) -> bool:
    """Return True iff the resolved selection repairs the exact refused root/config/backend in ``pre_blk`` (P1-1)."""
    if not isinstance(pre_blk, Mapping):
        return True
    blk_root_raw = str(pre_blk.get("source_root") or "").strip()
    blk_active_raw = str(pre_blk.get("active_config") or "").strip()
    blk_backend_raw = str(pre_blk.get("backend") or "").strip()
    if blk_root_raw:
        try:
            if Path(blk_root_raw).resolve() != root.resolve():
                return False
        except OSError:
            return False
    if blk_backend_raw:
        want_be = _canonical_legacy_backend(blk_backend_raw)
        if not want_be or chosen_backend != want_be:
            return False
    if blk_active_raw:
        if chosen_src_path is None:
            return False
        base_dir = Path(blk_root_raw) if blk_root_raw else root
        blk_p = Path(blk_active_raw)
        if not blk_p.is_absolute():
            blk_p = base_dir / blk_p
        try:
            blk_cmp = _norm_config_key(str(blk_p.resolve()))
            chosen_cmp = _norm_config_key(str(chosen_src_path.resolve()))
        except OSError:
            blk_cmp = _norm_config_key(os.path.normpath(str(blk_p)))
            chosen_cmp = _norm_config_key(os.path.normpath(str(chosen_src_path)))
        if blk_cmp != chosen_cmp:
            return False
    return True


def clear_blocked_selection(paths_or_config_dir: Union[MayaPaths, Path, str]) -> None:
    """Remove any persisted blocked-selection record after an explicit selection or repair."""
    bp = blocked_selection_path(paths_or_config_dir)
    if bp.is_symlink() or not bp.exists():
        return
    try:
        bp.unlink()
    except OSError:
        pass


def reconcile_explicit_selection_override(
    paths: MayaPaths,
    *,
    model_id: str,
    config_file: str,
    quant_id: str = "",
    expected_config: Optional[Mapping[str, Any]] = None,
) -> None:
    """Durably commit an explicit verified selection override, clearing any active block and
    superseding any unfinished legacy migration plan so follow-up unqualified launches honor it (P1-1)."""
    paths.ensure_dirs()
    with _exclusive_install_lock(shared_install_lock_path(paths.data_dir)):
        InstallManager(paths.data_dir)._reconcile_pending_commit_locked()
        if expected_config is not None:
            target = paths.managed_configs_dir / config_file
            if target.is_symlink() or config_store.read_config(target, strict_scope=True).config != expected_config:
                raise InstallError("managed configuration changed while verifying the loaded model")
        sel_file = paths.config_dir / "selected_model.json"
        if sel_file.is_symlink():
            raise config_store.ConfigStoreError(f"selected_model.json cannot be a symlink: {sel_file}")
        norm_mid = registry.normalize_model_key(str(model_id or "")) or str(model_id or "").strip()
        sel_payload = {
            "schema": 1,
            "model_id": norm_mid,
            "config_file": str(config_file).strip(),
            "quant_id": str(quant_id or "").strip(),
        }
        if expected_config and expected_config.get("library_id"):
            sel_payload["library_id"] = expected_config["library_id"]
        _write_private_json(sel_file, sel_payload)
        clear_blocked_selection(paths)
        marker_p = upgrade_import_marker_path(paths)
        if marker_p.exists() and not marker_p.is_symlink():
            marker_doc = _safe_read_json_dict(marker_p, max_bytes=MAX_LEGACY_CONFIG_BYTES)
            if isinstance(marker_doc, Mapping):
                st = str(marker_doc.get("status") or "").strip().lower()
                if st in ("in_progress", "failed"):
                    updated = copy.deepcopy(dict(marker_doc))
                    updated["status"] = "superseded"
                    updated["superseded_at"] = _utc_now_iso()
                    updated["superseded_by_model_id"] = norm_mid
                    updated["superseded_by_config"] = str(config_file).strip()
                    _write_private_json(marker_p, updated)


def read_in_progress_migration_plan(paths_or_config_dir: Union[MayaPaths, Path, str]) -> Optional[Dict[str, Any]]:
    """Return the persisted migration plan when an import is ``in_progress`` or ``failed`` (P1-2), else None."""
    if _blocked_selection_superseded_by_selection(paths_or_config_dir):
        return None
    marker_p = upgrade_import_marker_path(paths_or_config_dir)
    if not marker_p.exists() or marker_p.is_symlink():
        return None
    doc = _safe_read_json_dict(marker_p, max_bytes=MAX_LEGACY_CONFIG_BYTES)
    if not isinstance(doc, Mapping):
        return None
    if str(doc.get("status") or "").strip().lower() not in ("in_progress", "failed"):
        return None
    return dict(doc)


def _safe_read_regular_bytes(path: Path, *, max_bytes: int) -> Optional[bytes]:
    """Read a local regular non-symlink file safely up to ``max_bytes``."""
    try:
        if path.is_symlink():
            return None
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode):
            return None
        if st.st_size <= 0 or st.st_size > max_bytes:
            return None
    except OSError:
        return None
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    try:
        fd = os.open(str(path), flags)
    except OSError:
        return None
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or fst.st_size <= 0 or fst.st_size > max_bytes:
            return None
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                return None
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError:
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _safe_read_json_dict(path: Path, *, max_bytes: int = MAX_LEGACY_CONFIG_BYTES) -> Optional[Dict[str, Any]]:
    raw = _safe_read_regular_bytes(path, max_bytes=max_bytes)
    if raw is None:
        return None
    try:
        text = raw.decode("utf-8-sig", errors="strict")
        obj = strict_json_loads(text)
    except (UnicodeDecodeError, ValueError):
        return None
    return dict(obj) if isinstance(obj, Mapping) else None


def _resolve_local_path(raw: Any, *, base_dir: Path) -> Optional[Path]:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or "\x00" in text:
        return None
    if text.startswith("\\\\") or text.startswith("//"):
        return None
    p = Path(text).expanduser()
    if not p.is_absolute():
        p = base_dir / p
    return p


def _is_safe_existing_file(path: Path) -> bool:
    try:
        if path.is_symlink():
            return False
        st = path.lstat()
        return stat.S_ISREG(st.st_mode) and st.st_size > 0
    except OSError:
        return False


def _is_safe_existing_dir(path: Path) -> bool:
    try:
        if path.is_symlink():
            return False
        st = path.lstat()
        return stat.S_ISDIR(st.st_mode)
    except OSError:
        return False


def _is_companion_gguf_name(name: str) -> bool:
    low = name.lower()
    return (
        "mmproj" in low
        or "drafter" in low
        or low.startswith(("dfly2", "dflash", "dspark", "mtp-"))
        or ".dfly2." in low
        or low.endswith(".dfly2")
    )


def discover_legacy_configs(repo_root: Path | str) -> List[Path]:
    """Return regular non-symlink ``<repo_root>/maya-*.json`` model configs sorted newest-first."""
    root = Path(repo_root)
    if not _is_safe_existing_dir(root):
        return []
    found: List[Tuple[int, str, Path]] = []
    try:
        with os.scandir(root) as it:
            for dirent in it:
                name = dirent.name
                low = name.lower()
                if not (low.startswith("maya-") and low.endswith(".json")):
                    continue
                if low.endswith(".shared-settings.json") or low in _NON_MODEL_MAYA_JSON_NAMES:
                    continue
                if dirent.is_symlink():
                    continue
                try:
                    st = dirent.stat(follow_symlinks=False)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                if st.st_size <= 0 or st.st_size > MAX_LEGACY_CONFIG_BYTES:
                    continue
                found.append((int(st.st_mtime_ns), name, Path(dirent.path)))
    except OSError:
        return []
    found.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in found]


def _canonical_legacy_backend(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    low = str(raw).strip().lower()
    if not low or low == "auto":
        return None
    norm = registry.normalize_backend(low) or low
    if norm in ("cuda", "cuda12", "cuda13"):
        return "cuda"
    if norm in ("hip", "rocm", "hip-win") or norm.startswith("hip-rocm"):
        return "hip"
    if norm in ("sycl", "intel"):
        return "sycl"
    return norm


@dataclass(frozen=True)
class ActiveLegacySelection:
    """Explicit result of v1 mtime + backend-filter active config resolution (P1-1)."""

    status: str  # "matched" | "no_configs" | "no_matching_backend" | "explicit_missing" | "explicit_backend_mismatch"
    path: Optional[Path] = None
    requested_backend: Optional[str] = None
    actual_backend: Optional[str] = None


def resolve_active_legacy_selection(
    repo_root: Path | str,
    *,
    explicit_config: Optional[Path | str] = None,
    backend: Optional[str] = None,
) -> ActiveLegacySelection:
    """Resolve the active v1.2.48 config ONCE matching v1 mtime + backend filter convention,
    distinguishing 'no configs' from 'no config matched backend filter' explicitly (P1-1)."""
    root = Path(repo_root)
    want_be = _canonical_legacy_backend(backend)
    if explicit_config is not None:
        cand = Path(explicit_config).expanduser()
        if not cand.is_absolute():
            cand = root / cand
        if not _is_safe_existing_file(cand):
            return ActiveLegacySelection(
                status="explicit_missing",
                path=cand,
                requested_backend=want_be,
            )
        if want_be is not None:
            raw = _safe_read_json_dict(cand, max_bytes=MAX_LEGACY_CONFIG_BYTES)
            if isinstance(raw, Mapping):
                cfg_be = _canonical_legacy_backend(str(raw.get("backend") or "cuda")) or "cuda"
                if cfg_be != want_be:
                    return ActiveLegacySelection(
                        status="explicit_backend_mismatch",
                        path=cand.resolve(),
                        requested_backend=want_be,
                        actual_backend=cfg_be,
                    )
        return ActiveLegacySelection(
            status="matched",
            path=cand.resolve(),
            requested_backend=want_be,
        )

    discovered = discover_legacy_configs(root)
    if not discovered:
        return ActiveLegacySelection(status="no_configs", path=None, requested_backend=want_be)
    if want_be is None:
        return ActiveLegacySelection(status="matched", path=discovered[0].resolve())
    for cand in discovered:
        raw = _safe_read_json_dict(cand, max_bytes=MAX_LEGACY_CONFIG_BYTES)
        if not isinstance(raw, Mapping):
            continue
        cfg_be = _canonical_legacy_backend(str(raw.get("backend") or "cuda")) or "cuda"
        if cfg_be == want_be:
            return ActiveLegacySelection(
                status="matched",
                path=cand.resolve(),
                requested_backend=want_be,
                actual_backend=cfg_be,
            )
    return ActiveLegacySelection(
        status="no_matching_backend",
        path=None,
        requested_backend=want_be,
    )


def resolve_active_legacy_config(
    repo_root: Path | str,
    *,
    explicit_config: Optional[Path | str] = None,
    backend: Optional[str] = None,
) -> Optional[Path]:
    """Resolve the exact active v1.2.48 config ONCE matching v1 mtime + backend filter convention (P1-1)."""
    sel = resolve_active_legacy_selection(repo_root, explicit_config=explicit_config, backend=backend)
    return sel.path if sel.status == "matched" else None


def _extract_args_flags(args: Any) -> Tuple[Dict[str, List[str]], List[str], Set[str]]:
    """Extract known legacy/companion flags from ``args`` while returning remaining args and bare booleans.

    Preserves mode values such as ``--dspark none`` / ``--dspark on`` and ``--vision off``
    instead of discarding them, handles Hy4 bare boolean ``--dfly2`` / ``--mtp`` without
    swallowing a following flag, preserves Qwen4 valued ``--mtp <FILE>``, and handles
    Inkling-2-Mini's ``--draft <path>`` distinctly from GLM-5.3's ``--draft dflash2``.
    """
    extracted: Dict[str, List[str]] = {}
    remaining: List[str] = []
    bool_flags: Set[str] = set()
    if not isinstance(args, list):
        return extracted, remaining, bool_flags
    tokens = [str(a) for a in args]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        matched_flag: Optional[str] = None
        matched_val: Optional[str] = None

        if tok in _DRAFTER_OPTIONAL_VALUE_FLAGS:
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                matched_flag = tok
                matched_val = tokens[i + 1]
                i += 2
            else:
                bool_flags.add(tok)
                i += 1
                continue
        elif tok == "--draft":
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                nxt = tokens[i + 1].strip()
                if nxt.lower() in _DRAFT_MODE_TOKENS:
                    remaining.append(tok)
                    remaining.append(tokens[i + 1])
                else:
                    matched_flag = "--draft"
                    matched_val = nxt
                i += 2
            else:
                i += 1
                continue
        elif tok.startswith("--draft="):
            nxt = tok.split("=", 1)[1].strip()
            if nxt.lower() in _DRAFT_MODE_TOKENS:
                remaining.append(tok)
            else:
                matched_flag = "--draft"
                matched_val = nxt
            i += 1
        elif tok in _ALL_ALWAYS_VALUE_EXTRACTED_FLAGS and i + 1 < len(tokens):
            matched_flag = tok
            matched_val = tokens[i + 1]
            i += 2
        elif tok.startswith("--") and "=" in tok:
            fl, val = tok.split("=", 1)
            if fl in _ALL_ALWAYS_VALUE_EXTRACTED_FLAGS or fl in _DRAFTER_OPTIONAL_VALUE_FLAGS:
                matched_flag = fl
                matched_val = val
                i += 1
            else:
                remaining.append(tok)
                i += 1
        else:
            remaining.append(tok)
            i += 1

        if matched_flag is not None and matched_val is not None:
            val_s = matched_val.strip()
            if val_s:
                extracted.setdefault(matched_flag, []).append(val_s)
    return extracted, remaining, bool_flags


def _classify_config_hint(
    cfg: Mapping[str, Any],
    cfg_path: Path,
    extracted_flags: Mapping[str, List[str]],
) -> Tuple[Optional[str], bool, bool]:
    """Return ``(canonical_or_retired_id, is_retired_hint, is_strong_metadata)``.

    Uses token/boundary matching for filename hints so ``maya-inkling-2-mini.json``
    NEVER falsely matches ``ling`` (P2-1). ``is_strong_metadata`` is True when
    explicit family/exe/variant metadata established the classification, and False
    when only a filename stem hint matched (so callers can let positive weight
    header evidence take precedence over an ambiguous filename).
    """
    inst = cfg.get("installer") if isinstance(cfg.get("installer"), Mapping) else {}
    exe_name = Path(str(cfg.get("exe") or cfg.get("core_exe") or "")).stem.lower()
    raw_args = [str(a) for a in (cfg.get("args") if isinstance(cfg.get("args"), list) else ())]
    stem_low = cfg_path.stem.lower()
    stem_parts = [p for p in _TOKEN_SPLIT_RE.split(stem_low) if p]
    stem_part_set = set(stem_parts)
    model_name_low = str(cfg.get("model_name") or cfg.get("display_name") or cfg.get("name") or "").strip().lower()
    quant_low = str(cfg.get("quant") or inst.get("quant") or "").strip().lower()
    ik2_quant_low = str(inst.get("ik2_quant") or "").strip().lower()

    # Check explicit retired variant signals first (glm53-744b / ik2-small / mm3 / ling / qwen38).
    if (
        bool(inst.get("glm_dsa"))
        or "glm-dsa" in quant_low
        or "glm_dsa" in quant_low
        or "744b" in quant_low
        or "744b" in model_name_low
        or "744b" in stem_part_set
        or "glm-dsa" in stem_low
    ):
        return "glm53-744b", True, True

    if (
        "small" in ik2_quant_low
        or "ik2-small" in stem_low
        or "ik2_small" in stem_low
        or "inkling-2-small" in model_name_low
        or "inkling2-small" in model_name_low
        or ("inkling" in model_name_low and "small" in model_name_low)
        or ("inkling" in stem_part_set and "small" in stem_part_set)
    ):
        return "ik2-small", True, True

    if "--ple-gguf" in raw_args:
        return "qwen38", True, True

    # Check explicit model_id / family keys in priority order.
    raw_family_candidates: List[str] = []
    for k in ("model_id", "core_family", "model_family", "family", "core_module", "engine_module", "module"):
        val = cfg.get(k)
        if isinstance(val, str) and val.strip():
            raw_family_candidates.append(val.strip())
    if isinstance(inst.get("family"), str) and inst["family"].strip():
        raw_family_candidates.append(inst["family"].strip())
    if isinstance(cfg.get("core_engine"), Mapping):
        ce_mod = cfg["core_engine"].get("module")
        if isinstance(ce_mod, str) and ce_mod.strip():
            raw_family_candidates.append(ce_mod.strip())

    for cand in raw_family_candidates:
        norm = registry.normalize_model_key(cand)
        if norm in _OUT_OF_SCOPE_SET:
            return norm, True, True
        if norm in _IN_SCOPE_SET:
            if norm == "glm53" and ("744" in stem_low or "744" in model_name_low or "glm-dsa" in stem_low):
                return "glm53-744b", True, True
            if norm == "ik2" and ("small" in stem_part_set or "small" in model_name_low or "small" in ik2_quant_low):
                return "ik2-small", True, True
            return norm, False, True

    # Check legacy executable basename.
    exe_map = {
        "maya-qwen4moe": ("qwen4moe", False),
        "maya-nemochonk": ("nemochonk", False),
        "maya-hy4": ("hy4", False),
        "maya-ik2": ("ik2", False),
        "maya-ds4": ("ds4", False),
        "maya-glm": ("glm53", False),
        "maya-mm3": ("mm3", True),
        "maya-ling": ("ling", True),
    }
    if exe_name in exe_map:
        fam, is_ret = exe_map[exe_name]
        if fam == "ik2" and ("small" in stem_part_set or "small" in model_name_low or "small" in ik2_quant_low):
            return "ik2-small", True, True
        if fam == "glm53" and ("744" in stem_low or "744" in model_name_low):
            return "glm53-744b", True, True
        return fam, is_ret, True

    # Token/boundary filename stem patterns (P2-1: whole tokens only so 'inkling' NEVER matches 'ling').
    if "inkling" in stem_part_set or "inkling2" in stem_part_set or "ik2" in stem_part_set:
        if "small" in stem_part_set:
            return "ik2-small", True, False
        return "ik2", False, False
    if "mm3" in stem_part_set or "minimax" in stem_part_set:
        return "mm3", True, False
    if "ling" in stem_part_set or "ling32" in stem_part_set:
        return "ling", True, False
    if "cyber-frost" in stem_low or "qwen38" in stem_part_set or "qwen3-8" in stem_low:
        return "qwen38", True, False
    if "qwen4" in stem_part_set or "qwen4moe" in stem_part_set or any(p.startswith("qwen4") for p in stem_parts):
        return "qwen4moe", False, False
    if "nemochonk" in stem_part_set or "mistral" in stem_part_set:
        return "nemochonk", False, False
    if "hy4" in stem_part_set or "hy41" in stem_part_set or any(p.startswith("hy4") for p in stem_parts):
        return "hy4", False, False
    if "ds4" in stem_part_set or "deepseek" in stem_part_set:
        return "ds4", False, False
    if "glm" in stem_part_set or "glm53" in stem_part_set or any(p.startswith("glm") for p in stem_parts):
        return "glm53", False, False

    if "--pack" in extracted_flags:
        return "ds4", False, False
    if "--glm-pack" in extracted_flags:
        return "glm53", False, False

    return None, False, False


def _is_non_model_gguf_type(path: Path) -> bool:
    """Return True when GGUF header metadata explicitly declares a companion type (drafter/mmproj/mtp)."""
    try:
        fmt, meta = registry.inspect_model_file_identity(path)
        if fmt != "gguf" or not isinstance(meta, Mapping):
            return False
        gtype = str(meta.get("general.type") or "").strip().lower()
        return gtype in ("drafter", "mmproj", "mtp")
    except Exception:
        return False


def _is_unnumbered_ple_name(path: Path) -> bool:
    """Return True for separate unnumbered PLE/Engram table GGUF files (never numbered shards)."""
    if _GGUF_SHARD_RE.match(path.name) is not None:
        return False
    low = path.name.lower()
    parent_low = path.parent.name.lower()
    return (
        "engram" in low
        or parent_low in ("engram", "ple")
        or low.startswith("ple-")
        or low.startswith("ple_")
    )


def _classify_incomplete_shard_group(
    cand: Path,
    grp: Optional[Mapping[str, Any]],
    *,
    family_hint: Optional[str],
) -> Dict[str, Any]:
    """Classify an incomplete sharded GGUF, preserving Qwen4 omitted-final-shard diagnostics (P0-3)."""
    if isinstance(grp, Mapping) and not grp.get("duplicate_indices"):
        tot = int(grp.get("total") or 0)
        indices = set(grp.get("indices") or ())
        files = grp.get("files") or []
        if tot >= 2 and indices == set(range(1, tot)) and files:
            primary = Path(files[0])
            hdr = registry.inspect_gguf_header_metadata(primary)
            v_fam = ""
            if isinstance(hdr, Mapping):
                try:
                    v_fam = registry.validate_model_variant(
                        metadata=hdr,
                        file_path=primary,
                        require_positive_evidence=True,
                    )
                except Exception:
                    v_fam = ""
            if v_fam == "qwen4moe":
                return {
                    "reason_code": "unsupported_config",
                    "sub_reason": "qwen4_missing_final_shard",
                    "model_id": "qwen4moe",
                    "file": cand.name,
                    "message": QWEN4_MISSING_FINAL_SHARD_COPY,
                    "technical_detail": f"missing numbered Qwen4 shard {tot} of {tot} for {cand.name}",
                }
    return {
        "reason_code": "incomplete_shards",
        "sub_reason": None,
        "model_id": family_hint or "",
        "file": cand.name,
        "message": f"multi-shard GGUF set for {cand.name} is incomplete",
        "technical_detail": f"incomplete GGUF shard set for {cand.name}",
    }


def _collect_explicit_companion_raws(
    cfg: Mapping[str, Any],
    extracted_flags: Mapping[str, List[str]],
) -> List[str]:
    """Collect explicit companion file strings (--ple, --mtp, --mmproj, --dspark, --dfly2, etc.)
    so directory weight scans never mistake a neutrally named companion table for a primary model (P0-3)."""
    inst = cfg.get("installer") if isinstance(cfg.get("installer"), Mapping) else {}
    settings_in = cfg.get("settings") if isinstance(cfg.get("settings"), Mapping) else {}
    raw_items: List[Any] = [
        cfg.get("ple"),
        settings_in.get("ple"),
        inst.get("ple"),
        cfg.get("engram_path"),
        cfg.get("engram"),
        cfg.get("engram_table"),
        settings_in.get("engram_table"),
        inst.get("engram"),
        cfg.get("mtp_path"),
        cfg.get("mtp"),
        settings_in.get("mtp"),
        inst.get("mtp"),
        cfg.get("mmproj_path"),
        cfg.get("vision_path"),
        cfg.get("mmproj"),
        cfg.get("vision"),
        settings_in.get("mmproj"),
        settings_in.get("vision"),
        inst.get("mmproj"),
        inst.get("vision"),
        cfg.get("dspark"),
        settings_in.get("dspark"),
        inst.get("dspark"),
        cfg.get("dfly2"),
        settings_in.get("dfly2"),
        inst.get("dfly2"),
        cfg.get("dflash"),
        settings_in.get("dflash"),
        inst.get("dflash"),
        cfg.get("draft_model_path"),
        cfg.get("drafter_path"),
        cfg.get("draft_model"),
        cfg.get("drafter"),
        settings_in.get("draft_model"),
        inst.get("draft_model"),
        inst.get("drafter"),
    ]
    for fl in (
        "--ple",
        "--engram",
        "--engram-table",
        "--mtp",
        "--mmproj",
        "--vision",
        "--vision-model",
        "--dspark",
        "--dfly2",
        "--dflash",
        "--draft",
        "--draft-model",
        "--drafter",
    ):
        raw_items.extend(extracted_flags.get(fl, ()))

    out: List[str] = []
    seen: Set[str] = set()
    for item in raw_items:
        if isinstance(item, Mapping):
            nested = item.get("mmproj") or item.get("mmproj_path") or item.get("path")
            if isinstance(nested, str) and nested.strip():
                item = nested
            else:
                continue
        if not isinstance(item, str):
            continue
        s = item.strip()
        if not s or s.lower() in _MODE_ONLY_TOKENS or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _resolve_excluded_paths(
    raws: Sequence[str],
    base_dirs: Sequence[Optional[Path]],
) -> Set[Path]:
    excluded: Set[Path] = set()
    for raw in raws:
        for base in base_dirs:
            if base is None:
                continue
            cand = _resolve_local_path(raw, base_dir=base)
            if cand is not None and _is_safe_existing_file(cand):
                try:
                    excluded.add(cand.resolve())
                except OSError:
                    pass
    return excluded


def _pick_gguf_from_dir(
    directory: Path,
    *,
    family_hint: Optional[str],
    diagnostics: Optional[List[Dict[str, Any]]] = None,
    excluded_raws: Sequence[str] = (),
    repo_root: Optional[Path] = None,
) -> Optional[Path]:
    """Select the primary GGUF weight file (shard 1 if sharded) from ``directory``."""
    if not _is_safe_existing_dir(directory):
        return None
    excluded_paths = _resolve_excluded_paths(excluded_raws, (repo_root, directory))
    ggufs: List[Path] = []
    try:
        for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
            if not _is_safe_existing_file(entry):
                continue
            if excluded_paths:
                try:
                    if entry.resolve() in excluded_paths:
                        continue
                except OSError:
                    pass
            low = entry.name.lower()
            if not (low.endswith(".gguf") or low.endswith(".gguf_file")):
                continue
            if _is_companion_gguf_name(entry.name) or _is_unnumbered_ple_name(entry):
                continue
            if _has_gguf_magic(entry) and not _is_non_model_gguf_type(entry):
                ggufs.append(entry)
    except OSError:
        return None
    if not ggufs:
        return None

    allow_hy41 = family_hint == "hy4"
    for cand in ggufs:
        if _GGUF_SHARD_RE.match(cand.name):
            try:
                grp = resolve_model_shard_group(
                    cand,
                    allow_hy41_engram=allow_hy41,
                    strict=True,
                )
            except (ModelImportError, OSError):
                grp = None
            if grp is not None and grp.get("complete") and not grp.get("duplicate_indices"):
                files = grp.get("files") or []
                if files:
                    return Path(files[0]).resolve()
            if diagnostics is not None:
                diagnostics.append(_classify_incomplete_shard_group(cand, grp, family_hint=family_hint))
    for cand in ggufs:
        if not _GGUF_SHARD_RE.match(cand.name):
            return cand.resolve()
    return None


def _pick_exl3_dir(directory: Path) -> Optional[Path]:
    """Return resolved ``directory`` when it is a valid non-symlink EXL3/safetensors directory."""
    if not _is_safe_existing_dir(directory):
        return None
    has_st = False
    try:
        for entry in directory.iterdir():
            if entry.is_symlink():
                return None
            if entry.is_file() and entry.suffix.lower() == ".safetensors" and entry.stat().st_size > 0:
                has_st = True
    except OSError:
        return None
    if not has_st:
        return None
    ident = registry.inspect_safetensors_identity(directory)
    if ident is None:
        if registry.declares_deepseek_exl3(directory):
            raise registry.DeepSeekEXL3Error()
        return None
    return directory.resolve()


def _pick_fitq_from_dir(directory: Path) -> Optional[Path]:
    if not _is_safe_existing_dir(directory):
        return None
    try:
        for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
            if not _is_safe_existing_file(entry):
                continue
            low = entry.name.lower()
            if low.endswith(".fitq.json"):
                continue
            if low.endswith(".fitq") or low.endswith(".fitq.bin"):
                return entry.resolve()
    except OSError:
        return None
    return None


def _resolve_from_candidate_path(
    cand: Path,
    *,
    family_hint: Optional[str],
    diagnostics: Optional[List[Dict[str, Any]]] = None,
    excluded_raws: Sequence[str] = (),
    repo_root: Optional[Path] = None,
) -> Optional[Tuple[Path, str]]:
    """Resolve a candidate file or directory into ``(resolved_model_path, format)``."""
    if _is_safe_existing_file(cand):
        low = cand.name.lower()
        if (low.endswith(".gguf") or low.endswith(".gguf_file")) and _has_gguf_magic(cand):
            allow_hy41 = family_hint == "hy4"
            if _GGUF_SHARD_RE.match(cand.name):
                try:
                    grp = resolve_model_shard_group(
                        cand,
                        allow_hy41_engram=allow_hy41,
                        strict=True,
                    )
                except (ModelImportError, OSError):
                    grp = None
                if grp is None or not grp.get("complete") or grp.get("duplicate_indices"):
                    if diagnostics is not None:
                        diagnostics.append(_classify_incomplete_shard_group(cand, grp, family_hint=family_hint))
                    return None
                files = grp.get("files") or []
                return (Path(files[0]).resolve(), "gguf") if files else None
            return cand.resolve(), "gguf"
        if low.endswith(".fitq") or low.endswith(".fitq.bin"):
            return cand.resolve(), "fitq"
        if low.endswith(".safetensors"):
            exl3_dir = _pick_exl3_dir(cand.parent)
            if exl3_dir is not None:
                return exl3_dir, "safetensors"
            return cand.resolve(), "safetensors"
        return None

    if _is_safe_existing_dir(cand):
        exl3_dir = _pick_exl3_dir(cand)
        if exl3_dir is not None:
            return exl3_dir, "safetensors"
        gguf_file = _pick_gguf_from_dir(
            cand,
            family_hint=family_hint,
            diagnostics=diagnostics,
            excluded_raws=excluded_raws,
            repo_root=repo_root,
        )
        if gguf_file is not None:
            return gguf_file, "gguf"
        fitq_file = _pick_fitq_from_dir(cand)
        if fitq_file is not None:
            return fitq_file, "fitq"
    return None


def _resolve_from_pack_dir(
    pack_dir: Path,
    *,
    family_hint: Optional[str],
    diagnostics: Optional[List[Dict[str, Any]]] = None,
    excluded_raws: Sequence[str] = (),
    repo_root: Optional[Path] = None,
) -> Tuple[Optional[Tuple[Path, str]], bool]:
    """Attempt to locate real raw weights referenced by a legacy pack directory.

    Returns ``(resolved_pair_or_None, sources_listed_missing_weights)``.
    NEVER returns the pack directory itself as a model weight path.
    """
    if not _is_safe_existing_dir(pack_dir):
        return None, False

    sources_listed_missing = False

    sources_path = pack_dir / "sources.json"
    src_doc = _safe_read_json_dict(sources_path, max_bytes=MAX_SOURCES_JSON_BYTES)
    if src_doc is not None:
        for dir_key in ("model_dir", "source_dir", "gguf_dir", "dir"):
            raw_d = src_doc.get(dir_key)
            if isinstance(raw_d, str) and raw_d.strip():
                d_cand = _resolve_local_path(raw_d, base_dir=pack_dir)
                if d_cand is not None and d_cand.resolve() != pack_dir.resolve():
                    hit = _resolve_from_candidate_path(
                        d_cand,
                        family_hint=family_hint,
                        diagnostics=diagnostics,
                        excluded_raws=excluded_raws,
                        repo_root=repo_root,
                    )
                    if hit is not None:
                        return hit, False

        files_list = src_doc.get("files")
        if isinstance(files_list, list) and files_list:
            any_listed = False
            excl_pack = _resolve_excluded_paths(excluded_raws, (repo_root, pack_dir.parent, pack_dir))
            for item in files_list:
                if isinstance(item, Mapping):
                    raw_ref = str(item.get("path") or item.get("name") or "").strip()
                elif isinstance(item, str):
                    raw_ref = item.strip()
                else:
                    continue
                if not raw_ref:
                    continue
                any_listed = True
                ref_p = Path(raw_ref).expanduser()
                search_cands: List[Path] = []
                if ref_p.is_absolute():
                    search_cands.append(ref_p)
                else:
                    search_cands.append(pack_dir.parent / ref_p)
                    search_cands.append(pack_dir / ref_p)
                for sc in search_cands:
                    if excl_pack and _is_safe_existing_file(sc):
                        try:
                            if sc.resolve() in excl_pack:
                                continue
                        except OSError:
                            pass
                    sc_diags: List[Dict[str, Any]] = []
                    hit = _resolve_from_candidate_path(
                        sc,
                        family_hint=family_hint,
                        diagnostics=sc_diags,
                        excluded_raws=excluded_raws,
                        repo_root=repo_root,
                    )
                    if hit is not None:
                        return hit, False
                    if sc_diags:
                        if diagnostics is not None:
                            diagnostics.extend(sc_diags)
                        if _is_safe_existing_file(sc) and any(
                            d.get("sub_reason") == "qwen4_missing_final_shard"
                            or d.get("reason_code") == "incomplete_shards"
                            for d in sc_diags
                        ):
                            return None, False
            if any_listed:
                sources_listed_missing = True

    ds4_txt = pack_dir / "ds4.txt"
    ds4_raw = _safe_read_regular_bytes(ds4_txt, max_bytes=MAX_DS4_TXT_BYTES)
    if ds4_raw is not None:
        try:
            for line in ds4_raw.decode("utf-8", errors="replace").splitlines():
                k, _, v = line.strip().partition(" ")
                if k == "model_dir" and v.strip():
                    d_cand = _resolve_local_path(v.strip(), base_dir=pack_dir.parent)
                    if d_cand is not None:
                        hit = _resolve_from_candidate_path(
                            d_cand,
                            family_hint=family_hint,
                            diagnostics=diagnostics,
                            excluded_raws=excluded_raws,
                            repo_root=repo_root,
                        )
                        if hit is not None:
                            return hit, False
        except registry.DeepSeekEXL3Error:
            raise
        except Exception:
            pass

    if not sources_listed_missing and _is_safe_existing_dir(pack_dir.parent):
        hit = _resolve_from_candidate_path(
            pack_dir.parent,
            family_hint=family_hint,
            diagnostics=diagnostics,
            excluded_raws=excluded_raws,
            repo_root=repo_root,
        )
        if hit is not None:
            return hit, False

    return None, sources_listed_missing


def _resolve_legacy_weights(
    cfg: Mapping[str, Any],
    *,
    repo_root: Path,
    extracted_flags: Mapping[str, List[str]],
    family_hint: Optional[str],
) -> Tuple[Optional[Tuple[Path, str]], bool, Optional[str], Optional[str], Optional[Dict[str, Any]]]:
    """Resolve real maya-core-readable weights from a legacy config.

    Returns ``(resolved_pair_or_None, had_pack_without_raw_weights, missing_reason, reason_code, detail_diag)``.
    """
    inst = cfg.get("installer") if isinstance(cfg.get("installer"), Mapping) else {}
    # P0-3: Try explicit model/file flags BEFORE directory fallbacks so an explicit incomplete split
    # is never shadowed by top-level or installer model_dir scans!
    file_raws: List[str] = []
    for k in ("model_path", "gguf"):
        v = cfg.get(k)
        if isinstance(v, str) and v.strip():
            file_raws.append(v.strip())
    for fl in ("--model", "-m", "--gguf"):
        for v in extracted_flags.get(fl, ()):
            file_raws.append(v)
    for k in ("model_path", "gguf"):
        v = inst.get(k)
        if isinstance(v, str) and v.strip():
            file_raws.append(v.strip())
    if isinstance(cfg.get("core_engine"), Mapping):
        ce_m = cfg["core_engine"].get("model")
        if isinstance(ce_m, str) and ce_m.strip():
            file_raws.append(ce_m.strip())
    dir_raws: List[str] = []
    for k in ("gguf_dir", "model_dir"):
        v = cfg.get(k)
        if isinstance(v, str) and v.strip():
            dir_raws.append(v.strip())
    for k in ("gguf_dir", "model_dir"):
        v = inst.get(k)
        if isinstance(v, str) and v.strip():
            dir_raws.append(v.strip())
    dir_bases: List[Path] = []
    for d_raw in dir_raws:
        d_cand = _resolve_local_path(d_raw, base_dir=repo_root)
        if d_cand is not None and _is_safe_existing_dir(d_cand):
            d_res = d_cand.resolve()
            if d_res not in dir_bases:
                dir_bases.append(d_res)
    direct_raws: List[str] = [*file_raws, *dir_raws]

    pack_raws: List[str] = []
    for k in ("pack", "glm_pack"):
        v = cfg.get(k)
        if isinstance(v, str) and v.strip():
            pack_raws.append(v.strip())
    for fl in ("--pack", "--glm-pack"):
        for v in extracted_flags.get(fl, ()):
            pack_raws.append(v)
    for k in ("pack", "pack_dir"):
        v = inst.get(k)
        if isinstance(v, str) and v.strip():
            pack_raws.append(v.strip())

    excluded_companion_raws = _collect_explicit_companion_raws(cfg, extracted_flags)
    diagnostics: List[Dict[str, Any]] = []
    seen_direct: set[str] = set()
    file_raw_set = set(file_raws)
    for raw in direct_raws:
        if raw in seen_direct:
            continue
        seen_direct.add(raw)
        cands_for_raw: List[Path] = []
        base_list = [repo_root, *dir_bases] if raw in file_raw_set else [repo_root]
        seen_cand_paths: Set[Path] = set()
        for base_d in base_list:
            cand_p = _resolve_local_path(raw, base_dir=base_d)
            if cand_p is not None and cand_p not in seen_cand_paths:
                seen_cand_paths.add(cand_p)
                cands_for_raw.append(cand_p)
        for cand in cands_for_raw:
            cand_diags: List[Dict[str, Any]] = []
            hit = _resolve_from_candidate_path(
                cand,
                family_hint=family_hint,
                diagnostics=cand_diags,
                excluded_raws=excluded_companion_raws,
                repo_root=repo_root,
            )
            if hit is not None:
                return hit, False, None, None, None
            # P0-3: When an explicit model file resolves to an incomplete shard group (especially Qwen4
            # omitted final shard), that refusal is TERMINAL immediately; NEVER fall back to scanning
            # installer.model_dir=D or pack directories to substitute another quant!
            if cand_diags and _is_safe_existing_file(cand):
                for diag in cand_diags:
                    if diag.get("sub_reason") == "qwen4_missing_final_shard":
                        return None, False, str(diag["message"]), "unsupported_config", diag
                for diag in cand_diags:
                    if diag.get("reason_code") == "incomplete_shards":
                        return None, False, str(diag["message"]), "incomplete_shards", diag
            diagnostics.extend(cand_diags)

    had_pack = False
    sources_missing = False
    seen_pack: set[str] = set()
    for raw in pack_raws:
        if raw in seen_pack:
            continue
        seen_pack.add(raw)
        p_cand = _resolve_local_path(raw, base_dir=repo_root)
        if p_cand is None:
            continue
        if _is_safe_existing_dir(p_cand):
            had_pack = True
            hit, listed_missing = _resolve_from_pack_dir(
                p_cand,
                family_hint=family_hint,
                diagnostics=diagnostics,
                excluded_raws=excluded_companion_raws,
                repo_root=repo_root,
            )
            if hit is not None:
                return hit, False, None, None, None
            if listed_missing:
                sources_missing = True
        else:
            had_pack = True

    # P0-3: Carry structured Qwen4 omitted-final-shard and incomplete-shard refusals cleanly
    # instead of losing them to generic weights_not_found!
    for diag in diagnostics:
        if diag.get("sub_reason") == "qwen4_missing_final_shard":
            return None, False, str(diag["message"]), "unsupported_config", diag
    for diag in diagnostics:
        if diag.get("reason_code") == "incomplete_shards":
            return None, False, str(diag["message"]), "incomplete_shards", diag

    if had_pack:
        if sources_missing:
            return (
                None,
                True,
                "raw GGUF/EXL3 weight files listed in legacy pack sources.json are missing on disk",
                "pack_sources_missing",
                None,
            )
        return (
            None,
            True,
            "legacy pack directory found without raw GGUF/EXL3 weight files (maya-core requires raw weights)",
            "pack_without_raw_weights",
            None,
        )
    return None, False, "configured model weight file or directory was not found on disk", "weights_not_found", None


_MODE_ONLY_TOKENS = frozenset({"none", "off", "false", "on", "auto", "true", "builtin"})
_MTP_PREFERENCE_TOKENS = _MODE_ONLY_TOKENS | frozenset({
    "q8",
    "q8_0",
    "q4",
    "q4_0",
    "fp16",
    "f16",
    "bf16",
    "q6_k",
    "q5_k",
    "q4_k",
    "default",
})
_DISABLE_TOKENS = frozenset({"none", "off", "false"})
_ENABLE_TOKENS = frozenset({"on", "auto", "true"})


def _looks_like_explicit_file_path(raw: str) -> bool:
    """Return True when a string looks like an explicit file path rather than a setup preference token."""
    s = raw.strip()
    if not s or s.lower() in _MTP_PREFERENCE_TOKENS:
        return False
    low = s.lower()
    return (
        "/" in s
        or "\\" in s
        or low.endswith((".gguf", ".gguf_file", ".dfly2", ".safetensors", ".json", ".bin"))
    )


def _is_dspark_xs2_pair(path: Path) -> Tuple[bool, Optional[Path]]:
    """Return ``(True, sibling_aux_path)`` when ``path`` is a valid DSpark XS2 .json/.bin pair."""
    low = path.name.lower()
    if low.endswith(".json"):
        sib = path.with_suffix(".bin")
        if _is_safe_existing_file(sib):
            return True, sib.resolve()
    elif low.endswith(".bin"):
        sib = path.with_suffix(".json")
        if _is_safe_existing_file(sib):
            return True, sib.resolve()
    return False, None


def _inspect_hy4_dfly2_drafter(path: Path) -> Tuple[str, str]:
    """Inspect exact raw GGUF ``(general.type, general.architecture)`` for BOTH ``.dfly2`` and ``.gguf`` files (P0-3).

    Preserves exact case and whitespace literally (matching maya-core external_drafter.cpp).
    """
    if not _is_safe_existing_file(path) or not _has_gguf_magic(path):
        return "", ""
    try:
        fmt, meta = registry.inspect_model_file_identity(path)
        if fmt != "gguf" or not isinstance(meta, Mapping):
            return "", ""
        raw_type = meta.get("general.type")
        raw_arch = meta.get("general.architecture")
        gtype = raw_type if isinstance(raw_type, str) else ""
        garch = raw_arch if isinstance(raw_arch, str) else ""
        return gtype, garch
    except Exception:
        return "", ""


def _is_gguf_drafter_type(path: Path) -> bool:
    """Return True when ``path`` is a valid GGUF/DFly2 whose ``general.type`` is ``drafter``."""
    gtype, _garch = _inspect_hy4_dfly2_drafter(path)
    return gtype == "drafter"


def _read_pack_model_dir(pack_dir: Path, meta_filename: str) -> Optional[Path]:
    raw = _safe_read_regular_bytes(pack_dir / meta_filename, max_bytes=MAX_DS4_TXT_BYTES)
    if raw is None:
        return None
    for line in raw.decode("utf-8", errors="replace").splitlines():
        k, _, v = line.strip().partition(" ")
        if k == "model_dir" and v.strip():
            cand = _resolve_local_path(v.strip(), base_dir=pack_dir.parent)
            if cand is not None and _is_safe_existing_dir(cand):
                return cand.resolve()
    return None


def _read_pack_tensor_files(pack_dir: Path) -> Tuple[List[str], bool]:
    """Return ``(file_paths, has_mtp_tensors)`` parsed from ``<pack_dir>/tensors.txt``."""
    t_path = pack_dir / "tensors.txt"
    if not _is_safe_existing_file(t_path):
        return [], False
    files: List[str] = []
    has_mtp = False
    try:
        with t_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line_idx, line in enumerate(fh):
                if line_idx > 200000:
                    break
                if line.startswith("file "):
                    parts = line.split(None, 2)
                    if len(parts) == 3 and parts[2].strip():
                        files.append(parts[2].strip())
                elif line.startswith("t mtp.") or line.startswith("t dspark."):
                    has_mtp = True
    except OSError:
        return [], False
    return files, has_mtp


def _find_ds4_pack_dspark_asset(
    import_root: Path,
    pack_dirs: Sequence[Path],
) -> Tuple[Optional[Path], Optional[Path]]:
    """Resolve an external DSpark asset (GGUF or XS2 .json/.bin pair) for a v1 ``--dspark on`` DS4 config.

    Returns ``(primary_path, aux_path_or_None)``. For XS2 pairs, ``primary_path`` is the ``.json`` manifest
    and ``aux_path`` is the paired ``.bin`` weight file.
    """
    # 1. Inspect pack metadata (tensors.txt + ds4.txt) first.
    for pack_dir in pack_dirs:
        if not _is_safe_existing_dir(pack_dir):
            continue
        pack_model_dir = _read_pack_model_dir(pack_dir, "ds4.txt")
        tensor_files, _has_mtp = _read_pack_tensor_files(pack_dir)
        base_dirs = [d for d in (pack_model_dir, import_root, pack_dir.parent, pack_dir) if d is not None]
        for rel in tensor_files:
            low = rel.lower()
            if not ("dspark" in low or "drafter" in low):
                continue
            for base in base_dirs:
                cand = _resolve_local_path(rel, base_dir=base)
                if cand is None or not _is_safe_existing_file(cand):
                    continue
                if _has_gguf_magic(cand):
                    return cand.resolve(), None
                ok_xs2, sib = _is_dspark_xs2_pair(cand)
                if ok_xs2 and sib is not None:
                    prim = cand.resolve() if cand.suffix.lower() == ".json" else sib
                    aux = sib if cand.suffix.lower() == ".json" else cand.resolve()
                    return prim, aux

    # 2. Check standard v1 DS4 DSpark directories (<model>/../dspark, <model>/dspark, <model>, packs).
    cand_dirs: List[Path] = [
        import_root / "dspark",
        import_root.parent / "dspark",
        import_root,
        *pack_dirs,
    ]
    seen_dirs: set[Path] = set()
    for directory in cand_dirs:
        if not _is_safe_existing_dir(directory):
            continue
        d_res = directory.resolve()
        if d_res in seen_dirs:
            continue
        seen_dirs.add(d_res)
        for jname in ("dspark-xs2.json", "dspark.json"):
            jp = d_res / jname
            if _is_safe_existing_file(jp):
                ok_xs2, sib = _is_dspark_xs2_pair(jp)
                if ok_xs2 and sib is not None:
                    return jp.resolve(), sib
        try:
            entries = sorted(d_res.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for entry in entries:
            if not _is_safe_existing_file(entry):
                continue
            low = entry.name.lower()
            if low.endswith(".gguf") and ("dspark" in low or "drafter" in low) and _has_gguf_magic(entry):
                return entry.resolve(), None
        for entry in entries:
            if not _is_safe_existing_file(entry):
                continue
            low = entry.name.lower()
            if low.endswith(".json") and "dspark" in low:
                ok_xs2, sib = _is_dspark_xs2_pair(entry)
                if ok_xs2 and sib is not None:
                    return entry.resolve(), sib
    return None, None


def _select_hy4_drafter_from_entries(
    entries: Sequence[Path],
    *,
    in_drafter_dir: bool = False,
) -> Tuple[Optional[Path], Optional[str], Optional[str], str]:
    """Select a Hy4 DFly2 drafter strictly by literal compatible GGUF metadata (P0-3).

    Requires exact literal ``general.type == 'drafter'`` AND ``general.architecture == 'hy_v4_flash_dfly'``
    across ``.dfly2`` and ``.gguf`` candidates (no lowercasing or whitespace stripping). Never falls back
    to filename-only matches or wrong-case/padded/wrong-type drafters, and distinguishes recognizable
    invalid candidates from absent ones.

    Returns ``(selected_path, err_sub_reason, err_detail, err_file)``.
    """
    exact_typed: List[Path] = []
    incompatible_cands: List[Path] = []
    seen_files: Set[Path] = set()

    for entry in entries:
        if not _is_safe_existing_file(entry):
            continue
        low = entry.name.lower()
        if not (low.endswith(".dfly2") or low.endswith(".gguf")):
            continue
        if not _has_gguf_magic(entry):
            continue
        e_res = entry.resolve()
        if e_res in seen_files:
            continue
        seen_files.add(e_res)
        gtype, garch = _inspect_hy4_dfly2_drafter(e_res)
        if gtype == "drafter" and garch == "hy_v4_flash_dfly":
            exact_typed.append(e_res)
            continue
        drafter_by_name = (
            low.endswith(".dfly2")
            or ".dfly2." in low
            or low.startswith("dfly2")
            or "drafter" in low
        )
        drafter_by_meta = (
            gtype.strip().lower() == "drafter"
            or garch.strip().lower() == "hy_v4_flash_dfly"
        )
        if in_drafter_dir or drafter_by_name or drafter_by_meta:
            incompatible_cands.append(e_res)
            continue
        if gtype.strip().lower() in ("model", "mmproj", "mtp"):
            continue

    if len(exact_typed) == 1:
        return exact_typed[0], None, None, ""
    if len(exact_typed) > 1:
        names = ", ".join(p.name for p in exact_typed)
        return (
            None,
            "drafter_conflict",
            f"ambiguous Hy4 DFly2 drafter files ({names}); specify --dfly2 explicitly",
            "",
        )
    if incompatible_cands:
        names = ", ".join(p.name for p in incompatible_cands)
        return (
            None,
            "unsupported_drafter_format",
            f"incompatible Hy4 DFly2 drafter candidate(s) ({names}); automatic selection requires "
            "general.type='drafter' and general.architecture='hy_v4_flash_dfly'",
            incompatible_cands[0].name,
        )
    return None, None, None, ""


def _find_sibling_dfly2_file(
    import_root: Path,
    pack_dirs: Sequence[Path],
) -> Tuple[Optional[Path], Optional[str], Optional[str], str]:
    """Locate the DFly2 GGUF drafter for Hy4 bare ``--dfly2`` configs with strict metadata verification.

    Priority matches real v1 Hy4 layout:
      1. Pack metadata (``hy4.txt`` ``dfly_layers`` + ``tensors.txt`` ``file`` entry) verified
         for ``general.type == 'drafter'`` and ``general.architecture == 'hy_v4_flash_dfly'``.
      2. Dedicated ``drafter/`` subdirectories (strict metadata across ``.dfly2`` and ``.gguf``).
      3. Direct siblings (strict metadata across ``.dfly2`` and ``.gguf``).
    """
    first_incompat: Optional[Tuple[str, str, str]] = None

    # 1. Pack metadata FIRST (mirrors v1:maya.py:14632-14647 hy4_pack_dfly2_file), requiring strict metadata.
    for pack_dir in pack_dirs:
        if not _is_safe_existing_dir(pack_dir):
            continue
        hy4_raw = _safe_read_regular_bytes(pack_dir / "hy4.txt", max_bytes=MAX_DS4_TXT_BYTES)
        if hy4_raw is None:
            continue
        hy4_lines = hy4_raw.decode("utf-8", errors="replace").splitlines()
        if not any(ln.split()[:1] == ["dfly_layers"] for ln in hy4_lines):
            continue
        pack_model_dir = _read_pack_model_dir(pack_dir, "hy4.txt")
        tensor_files, _ = _read_pack_tensor_files(pack_dir)
        base_dirs = [d for d in (pack_model_dir, import_root, pack_dir.parent, pack_dir) if d is not None]
        for rel in tensor_files:
            low_n = Path(rel).name.lower()
            if not (low_n.endswith(".dfly2") or "dfly2" in low_n or "drafter" in low_n):
                continue
            for base in base_dirs:
                cand = _resolve_local_path(rel, base_dir=base)
                if cand is not None and _is_safe_existing_file(cand) and _has_gguf_magic(cand):
                    gtype, garch = _inspect_hy4_dfly2_drafter(cand)
                    if gtype == "drafter" and garch == "hy_v4_flash_dfly":
                        return cand.resolve(), None, None, ""
                    if first_incompat is None:
                        first_incompat = (
                            "unsupported_drafter_format",
                            f"incompatible Hy4 DFly2 drafter candidate {cand.name!r} referenced by pack metadata "
                            "(expected general.type='drafter' and general.architecture='hy_v4_flash_dfly')",
                            cand.name,
                        )

    search_dirs: List[Path] = [import_root, *pack_dirs]

    # 2. Dedicated drafter/ subdirectory (strict metadata across BOTH .dfly2 and .gguf).
    seen_drafter_dirs: set[Path] = set()
    for base_d in search_dirs:
        if not _is_safe_existing_dir(base_d):
            continue
        dd = base_d / "drafter"
        if not _is_safe_existing_dir(dd):
            continue
        dd_res = dd.resolve()
        if dd_res in seen_drafter_dirs:
            continue
        seen_drafter_dirs.add(dd_res)
        try:
            entries = sorted(dd_res.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        hit, err_sub, err_det, err_file = _select_hy4_drafter_from_entries(entries, in_drafter_dir=True)
        if err_sub == "drafter_conflict":
            return None, err_sub, err_det, err_file
        if hit is not None:
            return hit, None, None, ""
        if err_sub is not None and first_incompat is None:
            first_incompat = (err_sub, str(err_det or ""), err_file)

    # 3. Direct siblings: strict metadata verification across BOTH .dfly2 and .gguf.
    seen: set[Path] = set()
    sibling_entries: List[Path] = []
    for directory in search_dirs:
        if not _is_safe_existing_dir(directory):
            continue
        d_res = directory.resolve()
        if d_res in seen:
            continue
        seen.add(d_res)
        try:
            sibling_entries.extend(sorted(d_res.iterdir(), key=lambda p: p.name.lower()))
        except OSError:
            continue
    hit, err_sub, err_det, err_file = _select_hy4_drafter_from_entries(sibling_entries)
    if hit is not None or err_sub is not None:
        return hit, err_sub, err_det, err_file
    if first_incompat is not None:
        return None, first_incompat[0], first_incompat[1], first_incompat[2]
    return None, None, None, ""


def _resolve_companions(
    cfg: Mapping[str, Any],
    *,
    repo_root: Path,
    import_root: Path,
    extracted_flags: Mapping[str, List[str]],
    bool_flags: Set[str],
    family: str,
    pack_dirs: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Resolve optional companion files (mmproj/vision, drafter by native kind, mtp, engram, ple) non-destructively.

    Also surfaces structured pre-link errors (``unsupported_sub_reason`` / ``unsupported_detail``)
    for incompatible formats such as Inkling-2 legacy ``mtp.safetensors``, non-Qwen4 explicit
    Engram overrides, Qwen4 PLE+Engram conflicts, missing explicit Qwen4 ``--mtp <FILE>``, or
    multiple incompatible external drafters.
    """
    inst = cfg.get("installer") if isinstance(cfg.get("installer"), Mapping) else {}
    settings_in = cfg.get("settings") if isinstance(cfg.get("settings"), Mapping) else {}

    unsupported_sub_reason: Optional[str] = None
    unsupported_detail: str = ""
    unsupported_file: str = ""

    def _set_unsupported(sub_reason: str, detail: str, *, file_name: str = "") -> None:
        nonlocal unsupported_sub_reason, unsupported_detail, unsupported_file
        if unsupported_sub_reason is None:
            unsupported_sub_reason = sub_reason
            unsupported_detail = detail
            unsupported_file = file_name

    def _extract_non_mode_strings(raws: Sequence[Any]) -> List[str]:
        out: List[str] = []
        for raw in raws:
            if isinstance(raw, Mapping):
                nested_mm = raw.get("mmproj") or raw.get("mmproj_path") or raw.get("path")
                if isinstance(nested_mm, str) and nested_mm.strip():
                    raw = nested_mm
                else:
                    continue
            if not isinstance(raw, str) or not raw.strip():
                continue
            s = raw.strip()
            if s.lower() in _MODE_ONLY_TOKENS:
                continue
            out.append(s)
        return out

    def _find_first(raws: Sequence[Any], *, allow_dir: bool = False) -> Optional[Path]:
        for s in _extract_non_mode_strings(raws):
            for base in (repo_root, import_root):
                cand = _resolve_local_path(s, base_dir=base)
                if cand is None:
                    continue
                if _is_safe_existing_file(cand):
                    return cand.resolve()
                if allow_dir and _is_safe_existing_dir(cand):
                    return cand.resolve()
        return None

    # Check explicit --vision off / vision="off" so it is preserved and never silently dropped.
    vision_flag_vals = [v.strip().lower() for v in extracted_flags.get("--vision", ()) if v.strip()]
    vision_disabled = bool(vision_flag_vals and vision_flag_vals[-1] in _DISABLE_TOKENS)
    if not vision_disabled:
        raw_v_top = cfg.get("vision")
        raw_v_set = settings_in.get("vision")
        if (isinstance(raw_v_top, str) and raw_v_top.strip().lower() in _DISABLE_TOKENS) or (
            isinstance(raw_v_set, str) and raw_v_set.strip().lower() in _DISABLE_TOKENS
        ):
            vision_disabled = True

    vision_cands: List[Any] = [
        cfg.get("mmproj_path"),
        cfg.get("vision_path"),
        cfg.get("mmproj"),
        cfg.get("vision"),
        settings_in.get("mmproj"),
        settings_in.get("vision"),
        inst.get("mmproj"),
        inst.get("vision"),
    ]
    for fl in ("--mmproj", "--vision", "--vision-model"):
        vision_cands.extend(extracted_flags.get(fl, ()))

    # Inspect --dspark mode tokens (real v1 ds4 configs write `--dspark on` or `--dspark none`).
    dspark_flag_vals = [v.strip() for v in extracted_flags.get("--dspark", ()) if v.strip()]
    dspark_mode: Optional[str] = None
    if dspark_flag_vals:
        last_ds = dspark_flag_vals[-1].lower()
        if last_ds in _DISABLE_TOKENS:
            dspark_mode = "none"
        elif last_ds in _ENABLE_TOKENS:
            dspark_mode = "on"

    # Separate drafter candidates by native flag kind: dspark vs dfly2 vs dflash2 (GLM-5.3) vs mtp (Qwen4).
    dspark_cands: List[Any] = [
        cfg.get("dspark"),
        settings_in.get("dspark"),
        inst.get("dspark"),
        *extracted_flags.get("--dspark", ()),
    ]
    dfly2_cands: List[Any] = [
        cfg.get("dfly2"),
        settings_in.get("dfly2"),
        inst.get("dfly2"),
        *extracted_flags.get("--dfly2", ()),
    ]
    dflash_cands: List[Any] = [
        cfg.get("dflash"),
        settings_in.get("dflash"),
        inst.get("dflash"),
        *extracted_flags.get("--dflash", ()),
    ]
    # R3-1: Separate explicit CLI --mtp <path> from fallback mtp_path / settings / installer preferences
    # so unused fallback metadata (e.g. stale old.safetensors) is NEVER screened or substituted when
    # explicit CLI --mtp is present!
    mtp_flag_vals = [v.strip() for v in extracted_flags.get("--mtp", ()) if v.strip()]
    mtp_disabled = bool(mtp_flag_vals and mtp_flag_vals[-1].lower() in _DISABLE_TOKENS)
    cli_mtp_strs = [
        s
        for s in _extract_non_mode_strings(extracted_flags.get("--mtp", ()))
        if s.lower() not in _MTP_PREFERENCE_TOKENS
    ]
    fallback_mtp_cands: List[Any] = [cfg.get("mtp_path")]
    for raw_mtp_setting in (cfg.get("mtp"), settings_in.get("mtp")):
        if isinstance(raw_mtp_setting, str) and raw_mtp_setting.strip():
            if raw_mtp_setting.strip().lower() not in _MTP_PREFERENCE_TOKENS:
                fallback_mtp_cands.append(raw_mtp_setting.strip())
    raw_inst_mtp = inst.get("mtp")
    if isinstance(raw_inst_mtp, str) and _looks_like_explicit_file_path(raw_inst_mtp):
        fallback_mtp_cands.append(raw_inst_mtp.strip())
    selected_mtp_cands: List[Any] = (
        list(cli_mtp_strs)
        if cli_mtp_strs
        else ([] if mtp_disabled else list(fallback_mtp_cands))
    )
    generic_drafter_cands: List[Any] = [
        cfg.get("draft_model_path"),
        cfg.get("drafter_path"),
        cfg.get("draft_model"),
        cfg.get("drafter"),
        settings_in.get("draft_model"),
        inst.get("draft_model"),
        inst.get("drafter"),
        *extracted_flags.get("--draft-model", ()),
        *extracted_flags.get("--draft", ()),
        *extracted_flags.get("--drafter", ()),
    ]

    # Route family-specific legacy drafter flags to the exact native flag accepted by maya-core/q4_main.cpp!
    if family == "ik2":
        dspark_cands.extend(extracted_flags.get("--draft", ()))
    elif family == "glm53":
        dflash_cands.extend(extracted_flags.get("--draft-model", ()))
        dflash_cands.extend(generic_drafter_cands)

    # Check explicit .safetensors drafters BEFORE resolution (catches ik2 legacy mtp.safetensors!),
    # limiting MTP extension screening strictly to the selected MTP source (R3-1).
    for raw_cand in (
        _extract_non_mode_strings(dspark_cands)
        + _extract_non_mode_strings(dfly2_cands)
        + _extract_non_mode_strings(dflash_cands)
        + _extract_non_mode_strings(selected_mtp_cands)
        + _extract_non_mode_strings(generic_drafter_cands)
    ):
        if raw_cand.lower().endswith(".safetensors"):
            bn = Path(raw_cand).name
            if family == "ik2" or bn.lower() == "mtp.safetensors":
                _set_unsupported(
                    "ik2_mtp_safetensors",
                    f"legacy safetensors drafter {bn!r} is not supported by maya-core --dspark "
                    "(replace with dspark-Inkling-2-Mini-Q8_0.gguf or remove --draft)",
                    file_name=bn,
                )
            else:
                _set_unsupported(
                    "unsupported_drafter_format",
                    f"external drafter {bn!r} uses .safetensors format, which maya-core cannot load",
                    file_name=bn,
                )

    dspark_path: Optional[Path] = None if dspark_mode == "none" else _find_first(dspark_cands, allow_dir=False)
    dspark_aux_path: Optional[Path] = None
    dspark_on_missing_asset = False
    if dspark_path is not None:
        ok_xs2, sib = _is_dspark_xs2_pair(dspark_path)
        if ok_xs2 and sib is not None:
            if dspark_path.suffix.lower() == ".bin":
                dspark_aux_path = dspark_path
                dspark_path = sib
            else:
                dspark_aux_path = sib
        elif not _has_gguf_magic(dspark_path):
            _set_unsupported(
                "unsupported_drafter_format",
                f"DSpark drafter {dspark_path.name!r} is neither a valid GGUF nor a DSpark XS2 .json/.bin pair",
                file_name=dspark_path.name,
            )
    elif dspark_mode == "on":
        found_ds, found_aux = _find_ds4_pack_dspark_asset(import_root, pack_dirs)
        if found_ds is not None:
            dspark_path = found_ds
            dspark_aux_path = found_aux
        else:
            dspark_on_missing_asset = True

    dfly2_path = _find_first(dfly2_cands, allow_dir=False)
    if dfly2_path is not None and not _has_gguf_magic(dfly2_path):
        _set_unsupported(
            "unsupported_drafter_format",
            f"DFly2 drafter {dfly2_path.name!r} is not a valid GGUF file",
            file_name=dfly2_path.name,
        )

    dflash_path = _find_first(dflash_cands, allow_dir=False)
    if dflash_path is not None and not _has_gguf_magic(dflash_path):
        _set_unsupported(
            "unsupported_drafter_format",
            f"DFlash2 drafter {dflash_path.name!r} is not a valid GGUF file",
            file_name=dflash_path.name,
        )

    # R3-1: Validate explicit CLI --mtp <FILE> independently BEFORE considering fallback mtp_path metadata!
    mtp_path: Optional[Path] = None
    if cli_mtp_strs:
        resolved_cli_mtps: List[Path] = []
        for raw_m in cli_mtp_strs:
            hit_m = _find_first([raw_m], allow_dir=False)
            if hit_m is None:
                miss_name = Path(raw_m).name
                _set_unsupported(
                    "missing_companion",
                    f"explicit --mtp drafter file {miss_name!r} was not found on disk",
                    file_name=miss_name,
                )
            else:
                if not _has_gguf_magic(hit_m):
                    _set_unsupported(
                        "unsupported_drafter_format",
                        f"MTP drafter {hit_m.name!r} is not a valid GGUF file",
                        file_name=hit_m.name,
                    )
                if all(hit_m != prev for prev in resolved_cli_mtps):
                    resolved_cli_mtps.append(hit_m)
        if len(resolved_cli_mtps) > 1:
            _set_unsupported(
                "drafter_conflict",
                f"conflicting --mtp drafter files ({', '.join(p.name for p in resolved_cli_mtps)})",
            )
        elif len(resolved_cli_mtps) == 1 and unsupported_sub_reason is None:
            mtp_path = resolved_cli_mtps[0]
    elif not mtp_disabled:
        explicit_fb_mtp_strs = _extract_non_mode_strings(fallback_mtp_cands)
        mtp_path = _find_first(fallback_mtp_cands, allow_dir=False)
        if explicit_fb_mtp_strs and mtp_path is None:
            miss_name = Path(explicit_fb_mtp_strs[0]).name
            _set_unsupported(
                "missing_companion",
                f"explicit --mtp drafter file {miss_name!r} was not found on disk",
                file_name=miss_name,
            )
        elif mtp_path is not None and not _has_gguf_magic(mtp_path):
            _set_unsupported(
                "unsupported_drafter_format",
                f"MTP drafter {mtp_path.name!r} is not a valid GGUF file",
                file_name=mtp_path.name,
            )

    # Hy4 bare boolean --dfly2 -> strict metadata lookup across pack / drafter/ / direct siblings (P0-3).
    if dfly2_path is None and family == "hy4" and "--dfly2" in bool_flags:
        dfly2_path, dfly2_sub, dfly2_err, dfly2_file = _find_sibling_dfly2_file(import_root, pack_dirs)
        if dfly2_sub is not None:
            _set_unsupported(dfly2_sub, str(dfly2_err or dfly2_sub), file_name=dfly2_file)

    # Fallback generic drafter resolution when no family-specific flag matched (and --dspark none was not set).
    if dspark_path is None and dfly2_path is None and dflash_path is None and mtp_path is None and dspark_mode != "none":
        generic_path = _find_first(generic_drafter_cands, allow_dir=False)
        if generic_path is not None:
            low_n = generic_path.name.lower()
            if family == "glm53" or "dflash" in low_n:
                dflash_path = generic_path
                if not _has_gguf_magic(dflash_path):
                    _set_unsupported(
                        "unsupported_drafter_format",
                        f"DFlash2 drafter {dflash_path.name!r} is not a valid GGUF file",
                        file_name=dflash_path.name,
                    )
            elif family == "hy4" or "dfly2" in low_n:
                dfly2_path = generic_path
                if not _has_gguf_magic(dfly2_path):
                    _set_unsupported(
                        "unsupported_drafter_format",
                        f"DFly2 drafter {dfly2_path.name!r} is not a valid GGUF file",
                        file_name=dfly2_path.name,
                    )
            else:
                dspark_path = generic_path
                ok_xs2, sib = _is_dspark_xs2_pair(dspark_path)
                if ok_xs2 and sib is not None:
                    if dspark_path.suffix.lower() == ".bin":
                        dspark_aux_path = dspark_path
                        dspark_path = sib
                    else:
                        dspark_aux_path = sib
                elif not _has_gguf_magic(dspark_path):
                    _set_unsupported(
                        "unsupported_drafter_format",
                        f"DSpark drafter {dspark_path.name!r} is neither a valid GGUF nor a DSpark XS2 .json/.bin pair",
                        file_name=dspark_path.name,
                    )

    # P0-3: Enforce native single-external-drafter exclusivity before linking!
    active_drafter_kinds = [
        kind
        for kind, val in (
            ("dspark", dspark_path),
            ("dfly2", dfly2_path),
            ("dflash2", dflash_path),
            ("mtp", mtp_path),
        )
        if val is not None
    ]
    if len(active_drafter_kinds) > 1:
        _set_unsupported(
            "drafter_conflict",
            f"multiple incompatible external drafters configured ({', '.join(active_drafter_kinds)})",
        )

    # Primary drafter path and kind for metadata & native wiring.
    drafter_kind: Optional[str] = None
    drafter_path: Optional[Path] = None
    if family == "glm53" and dflash_path is not None:
        drafter_kind = "dflash2"
        drafter_path = dflash_path
    elif dfly2_path is not None:
        drafter_kind = "dfly2"
        drafter_path = dfly2_path
    elif dspark_path is not None:
        drafter_kind = "dspark"
        drafter_path = dspark_path
    elif mtp_path is not None:
        drafter_kind = "mtp"
        drafter_path = mtp_path
    elif dflash_path is not None:
        drafter_kind = "dflash2"
        drafter_path = dflash_path

    engram_cands: List[Any] = [
        cfg.get("engram_path"),
        cfg.get("engram"),
        cfg.get("engram_table"),
        settings_in.get("engram_table"),
    ]
    raw_inst_engram = inst.get("engram")
    if isinstance(raw_inst_engram, str) and _looks_like_explicit_file_path(raw_inst_engram):
        engram_cands.append(raw_inst_engram.strip())
    for fl in ("--engram", "--engram-table"):
        engram_cands.extend(extracted_flags.get(fl, ()))

    ple_cands: List[Any] = [
        cfg.get("ple"),
        settings_in.get("ple"),
        inst.get("ple"),
    ]
    for fl in ("--ple",):
        ple_cands.extend(extracted_flags.get(fl, ()))

    mmproj = None if vision_disabled else _find_first(vision_cands, allow_dir=True)
    explicit_engram_strs = _extract_non_mode_strings(engram_cands)
    explicit_ple_strs = _extract_non_mode_strings(ple_cands)

    def _resolve_all_table_paths(raw_strs: Sequence[str]) -> List[Tuple[str, Optional[Path], str]]:
        resolved_items: List[Tuple[str, Optional[Path], str]] = []
        for s in raw_strs:
            hit_p = _find_first([s], allow_dir=False)
            if hit_p is not None:
                resolved_items.append((os.path.normcase(str(hit_p.resolve())), hit_p, s))
            else:
                loc = _resolve_local_path(s, base_dir=repo_root)
                norm_k = os.path.normcase(os.path.normpath(str(loc if loc is not None else s)))
                resolved_items.append((norm_k, None, s))
        return resolved_items

    engram_items = _resolve_all_table_paths(explicit_engram_strs)
    ple_items = _resolve_all_table_paths(explicit_ple_strs)
    engram = next((p for _k, p, _r in engram_items if p is not None), None)
    ple = next((p for _k, p, _r in ple_items if p is not None), None)

    # P1-12: Preserve and compare ALL explicit --ple and --engram/--engram-table occurrences
    # (both cross-flag AND repeated same-flag conflicts) before writing any migrated config!
    if family != "qwen4moe" and (engram is not None or explicit_engram_strs):
        eng_name = engram.name if engram is not None else Path(explicit_engram_strs[0]).name
        _set_unsupported(
            "engram_override",
            f"explicit external Engram override {eng_name!r} is not supported natively for {family!r} "
            "(maya-core --ple is Qwen4-only; keep split shards beside the model or roll back to v1.2.48)",
            file_name=eng_name,
        )
    elif family != "qwen4moe" and (ple is not None or explicit_ple_strs):
        ple_name = ple.name if ple is not None else Path(explicit_ple_strs[0]).name
        _set_unsupported(
            "invalid_command",
            f"--ple companion {ple_name!r} is only supported for 'qwen4moe' (not {family!r})",
            file_name=ple_name,
        )
    elif family == "qwen4moe":
        if len(ple_items) > 1:
            k0, _p0, r0 = ple_items[0]
            for ki, _pi, ri in ple_items[1:]:
                if ki != k0:
                    _set_unsupported(
                        "ple_engram_conflict",
                        f"conflicting --ple paths ({Path(r0).name!r} vs {Path(ri).name!r}) cannot both be applied",
                        file_name=Path(ri).name,
                    )
                    break
        if len(engram_items) > 1:
            k0, _p0, r0 = engram_items[0]
            for ki, _pi, ri in engram_items[1:]:
                if ki != k0:
                    _set_unsupported(
                        "ple_engram_conflict",
                        f"conflicting --engram-table paths ({Path(r0).name!r} vs {Path(ri).name!r}) cannot both be applied",
                        file_name=Path(ri).name,
                    )
                    break
        if ple_items and engram_items:
            for kp, _pp, rp in ple_items:
                for ke, _pe, re_s in engram_items:
                    if kp != ke:
                        _set_unsupported(
                            "ple_engram_conflict",
                            f"conflicting --ple ({Path(rp).name!r}) and --engram-table ({Path(re_s).name!r}) "
                            "paths cannot both be applied on qwen4moe",
                            file_name=Path(re_s).name,
                        )
                        break
                if unsupported_sub_reason is not None:
                    break
        if unsupported_sub_reason is None:
            for _kp, pp, rp in ple_items:
                if pp is None:
                    _set_unsupported(
                        "missing_companion",
                        f"explicit --ple file {Path(rp).name!r} was not found on disk",
                        file_name=Path(rp).name,
                    )
                    break
        if unsupported_sub_reason is None:
            for _ke, pe, re_s in engram_items:
                if pe is None:
                    _set_unsupported(
                        "missing_companion",
                        f"explicit --engram-table file {Path(re_s).name!r} was not found on disk",
                        file_name=Path(re_s).name,
                    )
                    break

    comp_list: List[str] = []
    lib_companions: List[Dict[str, Any]] = []
    root_res = import_root.resolve()

    def _add_comp(p: Optional[Path], kind: str) -> None:
        if p is None:
            return
        p_str = str(p)
        if p_str not in comp_list:
            comp_list.append(p_str)
        try:
            rel_str = p.relative_to(root_res).as_posix()
        except ValueError:
            rel_str = p_str
        size = 0
        try:
            if p.is_file():
                size = int(p.stat().st_size)
        except OSError:
            size = 0
        lib_companions.append({"path": rel_str, "size": size, "kind": kind})

    _add_comp(mmproj, "mmproj")
    _add_comp(drafter_path, drafter_kind or "drafter")
    _add_comp(dspark_aux_path, "dspark_aux")
    _add_comp(engram, "engram")
    _add_comp(ple, "ple")

    return {
        "mmproj": str(mmproj) if mmproj is not None else None,
        "vision_disabled": vision_disabled,
        "drafter": str(drafter_path) if drafter_path is not None else None,
        "drafter_kind": drafter_kind,
        "dspark": str(dspark_path) if dspark_path is not None else None,
        "dspark_aux": str(dspark_aux_path) if dspark_aux_path is not None else None,
        "dspark_mode": dspark_mode,
        "dspark_on_missing_asset": dspark_on_missing_asset,
        "dfly2": str(dfly2_path) if dfly2_path is not None else None,
        "dflash": str(dflash_path) if dflash_path is not None else None,
        "mtp": str(mtp_path) if mtp_path is not None else None,
        "engram": str(engram) if engram is not None else None,
        "ple": str(ple) if ple is not None else None,
        "companion_paths": comp_list,
        "library_companions": lib_companions,
        "unsupported_sub_reason": unsupported_sub_reason,
        "unsupported_detail": unsupported_detail,
        "unsupported_file": unsupported_file,
    }


def _parse_cfg_gpu_list(raw_gpu: Any) -> List[int]:
    if isinstance(raw_gpu, list):
        out: List[int] = []
        for x in raw_gpu:
            if isinstance(x, int) and not isinstance(x, bool) and x >= 0:
                out.append(int(x))
        return out
    if isinstance(raw_gpu, int) and not isinstance(raw_gpu, bool) and raw_gpu >= 0:
        return [int(raw_gpu)]
    if isinstance(raw_gpu, str) and raw_gpu.strip():
        out = []
        for part in raw_gpu.split(","):
            ps = part.strip()
            if _ASCII_INT_RE.fullmatch(ps):
                out.append(int(ps, 10))
        return out
    return []


def _translate_legacy_args(
    remaining_args: Sequence[str],
    *,
    family: str,
    raw_cfg: Mapping[str, Any],
    settings_map: Dict[str, Any],
    bool_flags: Set[str],
    companions: Mapping[str, Any],
) -> Tuple[List[str], Optional[List[int]], List[str]]:
    """Translate v1.2.48 producer args for all 6 families into maya-core-compatible args.

    Normalizes GPU precedence ONCE using the producer's backend convention (CUDA/HIP
    physical top-level ``gpu`` vs local cmdline ordinals ``0..N-1`` or count ``N``; SYCL
    raw IDs) and strips ``--gpus`` from extra args so structured GPUs always win cleanly.

    Returns ``(clean_args, resolved_gpus_override, notes)``.
    """
    from . import cli as _maya_cli

    clean: List[str] = []
    notes: List[str] = []
    resolved_gpus_override: Optional[List[int]] = None
    cfg_gpu_list = _parse_cfg_gpu_list(raw_cfg.get("gpu") if raw_cfg.get("gpu") is not None else raw_cfg.get("gpus"))

    # Determine producer backend once (top-level cfg["backend"] or --backend in remaining_args).
    raw_be = raw_cfg.get("backend")
    if not isinstance(raw_be, str) or not raw_be.strip():
        for idx_t, tok_t in enumerate(remaining_args):
            ts = str(tok_t)
            if ts == "--backend" and idx_t + 1 < len(remaining_args):
                raw_be = str(remaining_args[idx_t + 1])
                break
            if ts.startswith("--backend="):
                raw_be = ts.split("=", 1)[1]
                break
    norm_be = _canonical_legacy_backend(str(raw_be or "cuda")) or "cuda"
    is_sycl = norm_be == "sycl"
    is_cpu = norm_be == "cpu"

    # Handle DS4 real v1 `--dspark none` and `--dspark on` modes (P0-3).
    if companions.get("dspark_mode") == "none":
        settings_map["drafting"] = "off"
        notes.append("mapped legacy --dspark none to settings.drafting='off'")
    elif companions.get("dspark_on_missing_asset"):
        notes.append(
            "legacy --dspark on had no external DSpark GGUF or XS2 .json/.bin pair on disk; "
            "omitted bare --dspark flag"
        )

    # Preserve explicit --vision off (P0-3).
    if companions.get("vision_disabled"):
        settings_map["vision"] = "off"
        notes.append("preserved legacy --vision off in settings.vision")

    # Handle Hy4 bare boolean --mtp / --dfly2.
    if "--mtp" in bool_flags:
        settings_map.setdefault("drafting", "mtp")
        notes.append("mapped bare legacy --mtp switch to settings.drafting='mtp'")
    if "--dfly2" in bool_flags and not companions.get("dfly2"):
        notes.append("skipped bare legacy --dfly2 switch because no valid sibling DFly2 GGUF file was found")

    # Normalize legacy --kv int8 inside existing settings.
    if isinstance(settings_map.get("kv"), str) and settings_map["kv"].strip().lower() == "int8":
        settings_map["kv"] = "q8"
        notes.append("normalized legacy kv='int8' to 'q8'")

    tokens = [str(a) for a in remaining_args]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        flag = tok
        val: Optional[str] = None
        step = 1
        if tok.startswith("--") and "=" in tok:
            flag, val = tok.split("=", 1)
            step = 1
        elif tok.startswith("-") and i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
            val = tokens[i + 1]
            step = 2

        # 1. Strip obsolete legacy flags with clear migration notes (DS4 --tp, IK2 --cache-gb, Hy4 --main-gpu, etc.).
        if flag in _OBSOLETE_LEGACY_VALUE_FLAGS:
            if flag == "--reserve-mib" and val is not None and _ASCII_INT_RE.fullmatch(val.strip()):
                settings_map.setdefault("vram_reserve_mib", int(val.strip(), 10))
                notes.append(f"mapped legacy {flag} {val.strip()} to settings.vram_reserve_mib")
            elif flag == "--chunk" and val is not None and _ASCII_INT_RE.fullmatch(val.strip()):
                settings_map.setdefault("prefill_chunk", int(val.strip(), 10))
                notes.append(f"mapped legacy {flag} {val.strip()} to settings.prefill_chunk")
            else:
                notes.append(f"removed obsolete v1.2.x flag {flag}")
            i += step
            continue

        # 2. DS4 / legacy non-numeric --threads on|auto|off -> strip cleanly instead of failing integer validation!
        if flag in ("--threads", "--cpu-threads"):
            if val is not None:
                v_s = val.strip()
                if not _ASCII_INT_RE.fullmatch(v_s):
                    notes.append(f"removed non-numeric legacy {flag} {v_s!r}")
                    i += step
                    continue
                n_thr = int(v_s, 10)
                if 1 <= n_thr <= 4096:
                    settings_map.setdefault("cpu_threads", n_thr)
                else:
                    notes.append(f"removed out-of-range legacy {flag} {v_s!r}")
                i += step
                continue
            notes.append(f"removed valueless legacy {flag}")
            i += 1
            continue

        # 3. Legacy --kv int8 -> q8 (especially GLM-5.3 Maya-XS).
        if flag == "--kv" and val is not None:
            kv_low = val.strip().lower()
            if kv_low == "int8":
                kv_low = "q8"
                notes.append("normalized legacy --kv int8 to --kv q8")
            settings_map.setdefault("kv", kv_low)
            i += step
            continue

        # 4. Normalize --gpus ONCE using producer backend convention and ALWAYS strip --gpus from extra args (P0-3)!
        if flag == "--gpus":
            if is_cpu:
                notes.append("removed legacy --gpus flag on CPU backend")
                i += step
                continue
            if val is not None:
                v_s = val.strip()
                arg_gpu_list = _parse_cfg_gpu_list(v_s)
                if "," not in v_s and _ASCII_INT_RE.fullmatch(v_s):
                    n_val = int(v_s, 10)
                    if n_val >= 2 and len(cfg_gpu_list) >= n_val and (family == "ik2" or n_val not in cfg_gpu_list):
                        resolved_gpus_override = list(cfg_gpu_list[:n_val])
                        notes.append(
                            f"resolved count-form legacy --gpus {n_val} against saved gpu list {cfg_gpu_list} "
                            f"to {','.join(str(g) for g in resolved_gpus_override)}"
                        )
                        i += step
                        continue
                if is_sycl:
                    # SYCL uses raw device IDs directly in args.
                    if arg_gpu_list:
                        resolved_gpus_override = list(arg_gpu_list)
                        notes.append(
                            f"promoted SYCL legacy --gpus {','.join(str(g) for g in resolved_gpus_override)} to structured gpus"
                        )
                else:
                    # CUDA/HIP v1 sets CUDA_VISIBLE_DEVICES/HIP_VISIBLE_DEVICES to physical cfg["gpu"]
                    # and puts local ordinals 0..N-1 in args --gpus (qwen4moe, nemochonk).
                    if (
                        cfg_gpu_list
                        and arg_gpu_list
                        and arg_gpu_list == list(range(len(cfg_gpu_list)))
                    ):
                        resolved_gpus_override = list(cfg_gpu_list)
                        if cfg_gpu_list != arg_gpu_list:
                            notes.append(
                                f"resolved CUDA/HIP local ordinals --gpus {v_s} to physical gpus "
                                f"{','.join(str(g) for g in resolved_gpus_override)}"
                            )
                    elif arg_gpu_list:
                        resolved_gpus_override = list(arg_gpu_list)
                        notes.append(
                            f"promoted legacy --gpus {','.join(str(g) for g in resolved_gpus_override)} to structured gpus"
                        )
                i += step
                continue
            i += 1
            continue

        # 5. Legacy --draft <mode> when not dflash2.
        if flag == "--draft" and val is not None:
            d_low = val.strip().lower()
            if d_low == "dflash2":
                if family == "glm53":
                    settings_map.setdefault("draft", "dflash2")
                else:
                    notes.append(f"removed --draft dflash2 not supported for model {family!r}")
            elif d_low in ("auto", "on", "off", "mtp", "lookup", "mtp+lookup"):
                settings_map.setdefault("drafting", d_low)
                notes.append(f"mapped legacy --draft {d_low} to settings.drafting")
            else:
                notes.append(f"removed unsupported legacy --draft {val!r}")
            i += step
            continue

        # 6. Check whether flag is accepted by maya-core --serve; strip unknown legacy flags with note.
        if flag.startswith("-"):
            if flag == "--mcp-config":
                # Preserve security invariant: let config_store reject app-only --mcp-config!
                clean.append(tok)
                if step == 2 and val is not None:
                    clean.append(val)
                i += step
                continue
            if flag not in _maya_cli.NATIVE_SERVE_COMPATIBLE_OPTIONS:
                notes.append(f"removed unsupported legacy flag {flag}")
                i += step
                continue
            # Native boolean flags MUST NOT consume a following positional token.
            if flag in _maya_cli._NATIVE_BOOLEAN_FLAGS and "=" not in tok:
                clean.append(flag)
                i += 1
                continue
            if flag == "--control-vector-layer-range" and "=" not in tok and i + 2 < len(tokens):
                clean.extend([tokens[i], tokens[i + 1], tokens[i + 2]])
                i += 3
                continue
            if "=" in tok and val is not None:
                clean.extend([flag, val])
                i += 1
                continue
            if step == 2 and val is not None:
                clean.extend([flag, val])
                i += 2
                continue
            clean.append(tok)
            i += 1
            continue

        # Drop stray non-flag tokens left over from legacy scripts with a note.
        notes.append(f"removed stray legacy argument {tok!r}")
        i += 1

    if resolved_gpus_override is None and cfg_gpu_list and not is_cpu:
        resolved_gpus_override = list(cfg_gpu_list)

    return clean, resolved_gpus_override, notes


def _safe_quant_for_filename(model_id: str, model_path: str, raw_quant: Optional[str]) -> Optional[str]:
    """Keep a quant string only when it satisfies strict filename quant verification."""
    q = str(raw_quant or "").strip()
    if not q:
        return None
    from .install.bootstrap import BootstrapRunner
    from .install.catalog import resolve_catalog_model

    try:
        cat_entry = resolve_catalog_model(model_id)
    except Exception:
        cat_entry = None
    if BootstrapRunner._filename_matches_exact_quant(model_path, q, selected_entry=cat_entry):
        return q
    return None


def _stable_file_identity(weight_path: Path, fmt: str, shards: Sequence[Path]) -> Tuple[str, ...]:
    """Return a canonical, stable file/shard-set identity tuple for a model weight."""
    wp_res = weight_path.resolve()
    if fmt == "gguf" and shards:
        return tuple(sorted(str(Path(p).resolve()) for p in shards))
    if fmt == "safetensors" and wp_res.is_dir():
        st_files = sorted(
            str(p.resolve())
            for p in wp_res.iterdir()
            if _is_safe_existing_file(p) and p.suffix.lower() == ".safetensors"
        )
        return (str(wp_res), *st_files)
    return (str(wp_res),)


def _library_entry_file_identity(entry: Mapping[str, Any]) -> Tuple[str, ...]:
    """Reconstruct the stable file identity tuple for an existing library.json entry."""
    raw_ident = entry.get("file_identity")
    if isinstance(raw_ident, list) and raw_ident:
        vals = [str(x).strip() for x in raw_ident if isinstance(x, str) and x.strip()]
        if vals:
            return tuple(vals)

    ep_raw = str(entry.get("path") or "").strip()
    if not ep_raw:
        return ()
    try:
        root_p = Path(ep_raw).resolve()
    except OSError:
        return ()

    fmt = str(entry.get("format") or "").strip().lower()
    if fmt == "safetensors":
        st_items = entry.get("safetensors_files") if isinstance(entry.get("safetensors_files"), list) else []
        st_paths = sorted(
            str((root_p / str(it.get("path") or "")).resolve())
            for it in st_items
            if isinstance(it, Mapping) and str(it.get("path") or "").strip()
        )
        return (str(root_p), *st_paths) if st_paths else (str(root_p),)

    list_key = "gguf_files" if fmt == "gguf" else ("fitq_files" if fmt == "fitq" else "gguf_files")
    items = entry.get(list_key) if isinstance(entry.get(list_key), list) else []
    paths_out: List[str] = []
    for it in items:
        if isinstance(it, Mapping) and str(it.get("path") or "").strip():
            rel = str(it["path"]).strip()
            p_obj = Path(rel)
            try:
                paths_out.append(str((p_obj if p_obj.is_absolute() else (root_p / p_obj)).resolve()))
            except OSError:
                paths_out.append(rel)
    if paths_out:
        return tuple(sorted(paths_out))
    pm = str(entry.get("primary_model_path") or "").strip()
    return (str(Path(pm).resolve()),) if pm else ()


def _config_file_identity(doc: Mapping[str, Any]) -> Tuple[str, ...]:
    """Reconstruct the stable file identity tuple for a managed config JSON doc."""
    raw_ident = doc.get("file_identity")
    if isinstance(raw_ident, list) and raw_ident:
        vals = [str(x).strip() for x in raw_ident if isinstance(x, str) and x.strip()]
        if vals:
            return tuple(vals)
    mp_raw = str(doc.get("model_path") or "").strip()
    if not mp_raw:
        return ()
    try:
        mp = Path(mp_raw).resolve()
    except OSError:
        return (mp_raw,)
    fmt = str(doc.get("format") or "").strip().lower()
    raw_shards = doc.get("shards") if isinstance(doc.get("shards"), list) else []
    if raw_shards:
        try:
            return tuple(sorted(str(Path(str(s)).resolve()) for s in raw_shards if str(s).strip()))
        except OSError:
            pass
    if (fmt == "safetensors" or mp.is_dir()) and _is_safe_existing_dir(mp):
        return _stable_file_identity(mp, "safetensors", ())
    return (str(mp),)


def _normalize_library_companions(companions: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Return a deduplicated, canonically sorted list of library companion records (R2-1)."""
    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for comp in companions:
        if not isinstance(comp, Mapping):
            continue
        cpath = str(comp.get("path") or "").strip()
        if not cpath:
            continue
        ckind = str(comp.get("kind") or "companion").strip()
        try:
            csize = max(0, int(comp.get("size") or 0))
        except (TypeError, ValueError):
            csize = 0
        key = (cpath, ckind)
        prev = by_key.get(key)
        if prev is None or csize > int(prev.get("size") or 0):
            by_key[key] = {"path": cpath, "size": csize, "kind": ckind}
    return [by_key[k] for k in sorted(by_key.keys())]


def _build_library_entry(
    *,
    lib_id: str,
    model_id: str,
    model_path: Path,
    fmt: str,
    import_root: Path,
    model_identity: Mapping[str, Any],
    shards: Sequence[Path],
    shard_group: Optional[Mapping[str, Any]],
    library_companions: Sequence[Mapping[str, Any]],
    display_name: str,
    file_identity: Tuple[str, ...],
) -> Dict[str, Any]:
    root_res = import_root.resolve()
    gguf_files: List[Dict[str, Any]] = []
    fitq_files: List[Dict[str, Any]] = []
    safetensors_files: List[Dict[str, Any]] = []
    shard_groups: List[Dict[str, Any]] = []
    total_bytes = 0

    def _rel(p: Path) -> str:
        try:
            return p.resolve().relative_to(root_res).as_posix()
        except ValueError:
            return str(p.resolve())

    if fmt == "gguf":
        weight_paths = list(shards) if shards else [model_path]
        for wp in weight_paths:
            try:
                sz = int(wp.stat().st_size)
            except OSError:
                sz = 0
            total_bytes += sz
            rec: Dict[str, Any] = {"path": _rel(wp), "size": sz, "gguf_magic": True}
            m = _GGUF_SHARD_RE.match(wp.name)
            if m:
                rec["shard_index"] = int(m.group("index"))
                rec["shard_total"] = int(m.group("total"))
            gguf_files.append(rec)
        if shard_group is not None:
            shard_groups.append(dict(shard_group))
    elif fmt == "fitq":
        try:
            sz = int(model_path.stat().st_size)
        except OSError:
            sz = 0
        total_bytes += sz
        fitq_files.append({"path": _rel(model_path), "size": sz})
    elif fmt == "safetensors":
        if model_path.is_dir():
            st_paths = sorted(
                p for p in model_path.iterdir()
                if _is_safe_existing_file(p) and p.suffix.lower() == ".safetensors"
            )
        else:
            st_paths = [model_path]
        for sp in st_paths:
            try:
                sz = int(sp.stat().st_size)
            except OSError:
                sz = 0
            total_bytes += sz
            safetensors_files.append({"path": _rel(sp), "size": sz})

    norm_companions = _normalize_library_companions(library_companions)
    seen_comp_paths_bytes: Set[str] = set()
    for comp in norm_companions:
        cpath = str(comp.get("path") or "")
        if cpath and cpath not in seen_comp_paths_bytes:
            seen_comp_paths_bytes.add(cpath)
            try:
                total_bytes += int(comp.get("size") or 0)
            except (TypeError, ValueError):
                pass

    return {
        "id": lib_id,
        "name": display_name,
        "path": str(root_res),
        "primary_model_path": str(model_path.resolve()),
        "file_identity": list(file_identity),
        "format": fmt,
        "formats": [fmt],
        "model_identity": dict(model_identity),
        "gguf_files": gguf_files,
        "fitq_files": fitq_files,
        "safetensors_files": safetensors_files,
        "companion_files": norm_companions,
        "shard_groups": shard_groups,
        "total_bytes": total_bytes,
        "imported_at": _utc_now_iso(),
        "imported_from_legacy": True,
    }


def _normalized_weight_file_records(
    entry: Mapping[str, Any],
    list_key: str,
) -> List[Tuple[str, int, Optional[int], Optional[int]]]:
    raw_items = entry.get(list_key)
    if not isinstance(raw_items, list):
        return []
    out: List[Tuple[str, int, Optional[int], Optional[int]]] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        rel = str(item.get("path") or "").strip()
        if not rel:
            continue
        try:
            sz = max(0, int(item.get("size") or 0))
        except (TypeError, ValueError):
            sz = 0
        si = item.get("shard_index")
        st = item.get("shard_total")
        s_idx = int(si) if isinstance(si, int) and not isinstance(si, bool) else None
        s_tot = int(st) if isinstance(st, int) and not isinstance(st, bool) else None
        out.append((rel, sz, s_idx, s_tot))
    out.sort()
    return out


def _library_entry_weight_files_equal(existing: Mapping[str, Any], fresh: Mapping[str, Any]) -> bool:
    """Return True when root path, format, file identity, and weight file records match (R5-1)."""
    ep_raw = str(existing.get("path") or "").strip()
    fp_raw = str(fresh.get("path") or "").strip()
    try:
        ep_cmp = str(Path(ep_raw).resolve()) if ep_raw else ""
        fp_cmp = str(Path(fp_raw).resolve()) if fp_raw else ""
    except OSError:
        ep_cmp, fp_cmp = ep_raw, fp_raw
    if ep_cmp != fp_cmp:
        return False
    if str(existing.get("format") or "").strip().lower() != str(fresh.get("format") or "").strip().lower():
        return False
    if _library_entry_file_identity(existing) != _library_entry_file_identity(fresh):
        return False
    for list_key in ("gguf_files", "fitq_files", "safetensors_files"):
        if _normalized_weight_file_records(existing, list_key) != _normalized_weight_file_records(fresh, list_key):
            return False
    return True


def _library_entry_inventory_equal(existing: Mapping[str, Any], fresh: Mapping[str, Any]) -> bool:
    """Return True when all material inventory fields match, including manager-built entries lacking
    importer-only ``primary_model_path`` / ``file_identity`` fields (R5-1)."""
    if not _library_entry_weight_files_equal(existing, fresh):
        return False
    ex_comps = _normalize_library_companions(
        existing.get("companion_files") if isinstance(existing.get("companion_files"), list) else ()
    )
    fr_comps = _normalize_library_companions(
        fresh.get("companion_files") if isinstance(fresh.get("companion_files"), list) else ()
    )
    if ex_comps != fr_comps:
        return False
    try:
        ex_bytes = int(existing.get("total_bytes") or 0)
        fr_bytes = int(fresh.get("total_bytes") or 0)
    except (TypeError, ValueError):
        return False
    return ex_bytes == fr_bytes


def _verify_library_entry_hashes_on_disk(entry: Mapping[str, Any]) -> Tuple[bool, str]:
    """Verify every file recorded in ``entry['verified_revisions']`` against actual on-disk SHA-256 digests (R5-1)."""
    import hashlib

    revs_map = entry.get("verified_revisions")
    if not isinstance(revs_map, Mapping) or not revs_map:
        return False, "library entry lacks verified_revisions required for reconciliation"
    root_raw = str(entry.get("path") or "").strip()
    if not root_raw:
        return False, "library entry lacks root path for revision verification"
    root_p = Path(root_raw)
    if root_p.is_symlink() or not root_p.is_dir():
        return False, f"library entry root path {root_raw!r} is missing or invalid"
    for rel_key, expected_raw in sorted(revs_map.items()):
        rel = str(rel_key or "").strip()
        expected = str(expected_raw or "").strip().lower()
        if not rel or not expected:
            return False, "library entry contains an empty verified_revisions record"
        cand = Path(rel) if Path(rel).is_absolute() else (root_p / rel)
        if cand.is_symlink() or not cand.is_file():
            return False, f"verified weight file {rel!r} is missing or invalid on disk"
        h = hashlib.sha256()
        try:
            with cand.open("rb") as fh:
                while True:
                    chunk = fh.read(1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
        except OSError as exc:
            return False, f"could not read weight file {rel!r} for revision verification: {exc}"
        if h.hexdigest().lower() != expected:
            return (
                False,
                f"on-disk SHA-256 for {rel!r} disagrees with verified_revisions; "
                "restore the original verified file or re-approve explicitly",
            )
    return True, ""


def _check_existing_revision_fit(
    existing: Mapping[str, Any],
    fresh: Mapping[str, Any],
) -> Tuple[bool, str]:
    """Verify whether existing revision metadata still fits refreshed weight files (R5-1).

    Returns ``(fits_cleanly, detail_if_reconciliation_required)``.
    When ``revision_reconciliation_required`` is already flagged on ``existing``, it stays
    binding across retries until on-disk files match ``verified_revisions`` by SHA-256 or a
    new approval replaces the library record.
    """
    has_revs = isinstance(existing.get("verified_revisions"), Mapping) and bool(existing.get("verified_revisions"))
    req_checked = bool(existing.get("approved_revisions_checked"))
    reconcile_flagged = bool(existing.get("revision_reconciliation_required"))
    if not has_revs and not req_checked and not reconcile_flagged:
        return True, ""
    if (req_checked or reconcile_flagged) and not has_revs:
        return False, "library entry requires verified_revisions reconciliation"
    if not _library_entry_weight_files_equal(existing, fresh):
        return (
            False,
            "existing verified_revisions no longer fit changed weight files; explicit reconciliation is required",
        )
    revs_map = existing.get("verified_revisions")
    rev_keys = {str(k).strip() for k in revs_map.keys() if isinstance(k, str) and k.strip()} if isinstance(revs_map, Mapping) else set()
    fresh_rels = {
        rec[0]
        for fk in ("gguf_files", "fitq_files", "safetensors_files")
        for rec in _normalized_weight_file_records(fresh, fk)
    }
    missing_cov = sorted(fresh_rels - rev_keys)
    if missing_cov:
        return (
            False,
            f"existing verified_revisions do not cover weight file(s) {', '.join(missing_cov[:5])}; "
            "explicit reconciliation is required",
        )
    if reconcile_flagged:
        # Binding until original verified hashes are reverified on disk or a new approval is recorded!
        hashes_ok, hash_detail = _verify_library_entry_hashes_on_disk(existing)
        if not hashes_ok:
            return False, hash_detail
    return True, ""


def _merge_library_entry_refresh(
    existing: Mapping[str, Any],
    fresh: Mapping[str, Any],
    *,
    revision_reconciliation_required: bool = False,
) -> Dict[str, Any]:
    """Selectively merge refreshed inventory/companion fields into a copy of rightful owner ``existing``,
    preserving ALL unrelated metadata (``verified_revisions``, ``approved_revisions_checked``, custom
    ``name``, ``gguf_file_pointer``, per-file hashes, etc., R5-1)."""
    merged: Dict[str, Any] = copy.deepcopy(dict(existing))
    if not str(merged.get("name") or "").strip():
        merged["name"] = fresh["name"]
    merged["id"] = str(existing.get("id") or fresh["id"])
    merged["path"] = fresh["path"]
    merged["primary_model_path"] = fresh["primary_model_path"]
    merged["file_identity"] = list(fresh["file_identity"])
    merged["format"] = fresh["format"]

    ex_formats = [str(f) for f in existing.get("formats", []) if isinstance(f, str) and f.strip()] if isinstance(existing.get("formats"), list) else []
    for f in fresh.get("formats", ()):
        if isinstance(f, str) and f.strip() and f not in ex_formats:
            ex_formats.append(f)
    merged["formats"] = ex_formats or list(fresh.get("formats") or [fresh["format"]])

    merged_ident = copy.deepcopy(dict(existing.get("model_identity") or {})) if isinstance(existing.get("model_identity"), Mapping) else {}
    for ik, iv in (fresh.get("model_identity") or {}).items():
        if ik not in merged_ident or merged_ident[ik] in (None, ""):
            merged_ident[ik] = iv
    merged["model_identity"] = merged_ident

    weights_unchanged = _library_entry_weight_files_equal(existing, fresh)
    weight_bytes = 0
    for list_key in ("gguf_files", "fitq_files", "safetensors_files"):
        ex_list = existing.get(list_key) if isinstance(existing.get(list_key), list) else []
        ex_by_path_size: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for rec in ex_list:
            if isinstance(rec, Mapping) and str(rec.get("path") or "").strip():
                try:
                    rsz = max(0, int(rec.get("size") or 0))
                except (TypeError, ValueError):
                    rsz = 0
                ex_by_path_size[(str(rec["path"]).strip(), rsz)] = copy.deepcopy(dict(rec))
        merged_list: List[Dict[str, Any]] = []
        for frec in (fresh.get(list_key) if isinstance(fresh.get(list_key), list) else ()):
            if not isinstance(frec, Mapping):
                continue
            fpath = str(frec.get("path") or "").strip()
            try:
                fsz = max(0, int(frec.get("size") or 0))
            except (TypeError, ValueError):
                fsz = 0
            weight_bytes += fsz
            prev_rec = ex_by_path_size.get((fpath, fsz))
            if prev_rec is not None:
                for fk, fv in frec.items():
                    prev_rec.setdefault(fk, fv)
                merged_list.append(prev_rec)
            else:
                merged_list.append(copy.deepcopy(dict(frec)))
        merged[list_key] = merged_list

    if not (weights_unchanged and isinstance(existing.get("shard_groups"), list) and existing.get("shard_groups")):
        merged["shard_groups"] = copy.deepcopy(list(fresh.get("shard_groups") or []))

    # For manager-built records (not imported_from_legacy), preserve any still-existing manager-discovered
    # companions whose path is not already represented in the live preset union; for legacy-imported records,
    # reflect the exact live-preset union (R2-1 / R5-1).
    fr_comps = _normalize_library_companions(
        fresh.get("companion_files") if isinstance(fresh.get("companion_files"), list) else ()
    )
    if not existing.get("imported_from_legacy") and isinstance(existing.get("companion_files"), list):
        root_p = Path(str(merged["path"]))
        fr_paths = {str(c.get("path") or "") for c in fr_comps}
        combined_comps: List[Dict[str, Any]] = [dict(c) for c in fr_comps]
        for ex_c in existing["companion_files"]:
            if not isinstance(ex_c, Mapping):
                continue
            ec_path = str(ex_c.get("path") or "").strip()
            if not ec_path or ec_path in fr_paths:
                continue
            cand_c = Path(ec_path) if Path(ec_path).is_absolute() else (root_p / ec_path)
            if _is_safe_existing_file(cand_c) or _is_safe_existing_dir(cand_c):
                combined_comps.append(dict(ex_c))
        final_comps = _normalize_library_companions(combined_comps)
    else:
        final_comps = fr_comps
    merged["companion_files"] = final_comps

    total_bytes = weight_bytes
    seen_comp_paths: Set[str] = set()
    for comp in final_comps:
        cp = str(comp.get("path") or "")
        if cp and cp not in seen_comp_paths:
            seen_comp_paths.add(cp)
            try:
                total_bytes += max(0, int(comp.get("size") or 0))
            except (TypeError, ValueError):
                pass
    merged["total_bytes"] = total_bytes

    if not merged.get("imported_at"):
        merged["imported_at"] = fresh["imported_at"]
    if revision_reconciliation_required:
        merged["revision_reconciliation_required"] = True
    return merged


def _load_or_init_library(paths: MayaPaths) -> Dict[str, Any]:
    """Load existing ``library.json`` strictly, failing visibly on corruption (NEVER wiping)."""
    if paths.library_file.is_symlink():
        raise config_store.ConfigStoreError(f"library file cannot be a symlink: {paths.library_file}")
    if paths.library_file.exists():
        try:
            raw = paths.library_file.read_bytes()
            doc = strict_json_loads(raw.decode("utf-8-sig"))
        except Exception as exc:
            raise config_store.ConfigStoreError(
                f"existing library file is unreadable or corrupt ({paths.library_file}): {exc}"
            ) from exc
        if not isinstance(doc, Mapping) or not isinstance(doc.get("models"), Mapping):
            raise config_store.ConfigStoreError(
                f"existing library file has invalid structure: {paths.library_file}"
            )
        out = dict(doc)
        out["models"] = dict(doc["models"])
        return out
    return {"schema": LIBRARY_SCHEMA_VERSION, "models": {}}


def _assign_library_id(
    models_map: Mapping[str, Any],
    model_id: str,
    file_identity: Tuple[str, ...],
    *,
    preferred_id: Optional[str] = None,
    reserved_ids: Optional[Set[str]] = None,
) -> str:
    """Key library entries by ``(family, stable_file_identity)`` honoring durable plan/disk IDs (P1-1 / P1-2)."""
    taken = set(models_map.keys())
    if reserved_ids:
        taken |= reserved_ids
    for existing_id, existing in models_map.items():
        if not isinstance(existing, Mapping):
            continue
        efam = str(
            (existing.get("model_identity") or {}).get("canonical_family")
            if isinstance(existing.get("model_identity"), Mapping)
            else ""
        ).strip().lower()
        if efam != model_id:
            continue
        if _library_entry_file_identity(existing) == file_identity:
            return str(existing_id)
    if preferred_id:
        pref = str(preferred_id).strip()
        if pref:
            existing_pref = models_map.get(pref)
            if existing_pref is None and pref not in (reserved_ids or ()):
                return pref
            if isinstance(existing_pref, Mapping) and _library_entry_file_identity(existing_pref) == file_identity:
                return pref
    if model_id not in taken:
        return model_id
    idx = 2
    while f"{model_id}-{idx}" in taken:
        idx += 1
    return f"{model_id}-{idx}"


def _build_warning_entry(
    *,
    reason_code: str,
    model_id: str,
    display_name: str,
    config_file: str,
    pack_only: bool,
    message: str,
    params: Optional[Mapping[str, Any]] = None,
    sub_reason: Optional[str] = None,
    technical_detail: Optional[str] = None,
) -> Dict[str, Any]:
    out_params: Dict[str, str] = {
        "model": display_name,
        "config": config_file,
    }
    if params:
        for k, v in params.items():
            out_params[str(k)] = str(v)
    entry: Dict[str, Any] = {
        "reason_code": reason_code,
        "params": out_params,
        "model_id": model_id,
        "display_name": display_name,
        "config_file": config_file,
        "pack_only": bool(pack_only),
        "message": message,
    }
    if sub_reason:
        entry["sub_reason"] = str(sub_reason)
    if technical_detail:
        entry["technical_detail"] = str(technical_detail)
    return entry


def _build_notice_payload(
    *,
    detected_retired: Sequence[Mapping[str, Any]],
    linked_models: Sequence[Mapping[str, Any]],
    missing_weight_warnings: Sequence[Mapping[str, Any]],
    from_version: str = "1.2.x",
    to_version: Optional[str] = None,
) -> Dict[str, Any]:
    by_retired_id: Dict[str, List[str]] = {}
    for item in detected_retired:
        rid = str(item.get("model_id") or "").strip()
        cfg_f = str(item.get("config_file") or "").strip()
        if rid:
            bucket = by_retired_id.setdefault(rid, [])
            if cfg_f and cfg_f not in bucket:
                bucket.append(cfg_f)

    retired_summary: List[Dict[str, Any]] = []
    for info in RETIRED_MODELS_INFO:
        rid = info["id"]
        cfgs = by_retired_id.get(rid, [])
        retired_summary.append({
            "id": rid,
            "name": info["name"],
            "detected": bool(cfgs),
            "configs": list(cfgs),
        })

    eff_to_version = _normalize_semver(to_version if to_version is not None else _current_app_version()) or "2.0.0"

    return {
        "schema": UPGRADE_NOTICE_SCHEMA,
        "from_version": from_version,
        "to_version": eff_to_version,
        "dismissed": False,
        "dismissed_at": None,
        "detected_at": _utc_now_iso(),
        "files_untouched": True,
        "rollback_tag": LEGACY_FALLBACK_TAG,
        "rollback_url": LEGACY_FALLBACK_RELEASE_URL,
        "rollback_command": LEGACY_ROLLBACK_COMMAND,
        "retired_models": retired_summary,
        "detected_retired": [dict(x) for x in detected_retired],
        "linked_models": [
            {
                "model_id": str(x.get("model_id") or ""),
                "display_name": str(x.get("display_name") or ""),
                "config_file": str(x.get("config_file") or ""),
                "managed_config": str(x.get("managed_config") or ""),
                "format": str(x.get("format") or ""),
            }
            for x in linked_models
        ],
        "missing_weight_warnings": [dict(x) for x in missing_weight_warnings],
    }


def read_operational_retry_seq(paths_or_config_dir: Union[MayaPaths, Path, str]) -> int:
    """Return the current monotonic sequence number of ``v2_operational_retry.json`` (0 if absent, R3-2)."""
    retry_p = upgrade_operational_retry_path(paths_or_config_dir)
    if retry_p.is_symlink() or not retry_p.exists():
        return 0
    doc = _safe_read_json_dict(retry_p, max_bytes=MAX_LEGACY_CONFIG_BYTES)
    if not isinstance(doc, Mapping):
        return 0
    raw_seq = doc.get("seq")
    if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) and raw_seq >= 0:
        return int(raw_seq)
    max_w = 0
    raw_ws = doc.get("warnings")
    if isinstance(raw_ws, list):
        for w in raw_ws:
            if isinstance(w, Mapping):
                ws = w.get("seq")
                if isinstance(ws, int) and not isinstance(ws, bool) and ws > max_w:
                    max_w = int(ws)
    return max_w


def _record_operational_retry_warning(
    paths: MayaPaths,
    warning_entry: Mapping[str, Any],
) -> int:
    """Persist an operational retry warning separately from ``v2_upgrade_notice.json`` (P1-3 / R3-2).

    NEVER invents a brand-new ``v2_upgrade_notice.json`` when there is no legacy upgrade
    evidence, and stays visible even if the one-off migration notice was previously dismissed.
    Returns the monotonic sequence number assigned to the recorded warning.
    """
    retry_p = upgrade_operational_retry_path(paths)
    if retry_p.is_symlink():
        return 0
    with _exclusive_install_lock(_resolve_upgrade_lock_path(paths)):
        InstallManager(paths.data_dir)._reconcile_pending_commit_locked()
        doc = _safe_read_json_dict(retry_p, max_bytes=MAX_LEGACY_CONFIG_BYTES)
        prev_seq = 0
        existing_w: List[Dict[str, Any]] = []
        if isinstance(doc, Mapping):
            raw_s = doc.get("seq")
            if isinstance(raw_s, int) and not isinstance(raw_s, bool) and raw_s >= 0:
                prev_seq = int(raw_s)
            if isinstance(doc.get("warnings"), list):
                for w in doc["warnings"]:
                    if isinstance(w, Mapping):
                        ws = w.get("seq")
                        if isinstance(ws, int) and not isinstance(ws, bool) and ws > prev_seq:
                            prev_seq = int(ws)
                if doc.get("dismissed") is not True:
                    existing_w = [
                        dict(w)
                        for w in doc["warnings"]
                        if isinstance(w, Mapping) and w.get("dismissed") is not True
                    ]
        next_seq = prev_seq + 1
        stamped = dict(warning_entry)
        stamped["seq"] = next_seq
        stamped["dismissed"] = False
        rc = str(stamped.get("reason_code") or "")
        w_mid = registry.normalize_model_key(str(stamped.get("model_id") or "").strip())
        w_cfg = str(stamped.get("config_file") or "").strip()
        replaced = False
        for idx, prev in enumerate(existing_w):
            p_rc = str(prev.get("reason_code") or "")
            p_mid = registry.normalize_model_key(str(prev.get("model_id") or "").strip())
            p_cfg = str(prev.get("config_file") or "").strip()
            if rc and p_rc == rc and p_mid == w_mid and p_cfg == w_cfg:
                existing_w[idx] = stamped
                replaced = True
                break
        if not replaced:
            existing_w.append(stamped)
        payload = {
            "schema": 1,
            "seq": next_seq,
            "active": True,
            "dismissed": False,
            "updated_at": _utc_now_iso(),
            "warnings": existing_w,
        }
        retry_p.parent.mkdir(parents=True, exist_ok=True)
        _write_private_json(retry_p, payload)
        return next_seq


def _warning_matches_recovery(
    w: Mapping[str, Any],
    *,
    recovered_model_id: Optional[str],
    recovered_config_file: Optional[str],
    max_seq: Optional[int],
) -> bool:
    """Return True ONLY when warning ``w`` is older than ``max_seq`` AND resolved by the recovered preset (R3-2)."""
    if max_seq is not None:
        w_seq = w.get("seq")
        if isinstance(w_seq, int) and not isinstance(w_seq, bool) and w_seq > max_seq:
            return False
    w_cfg = str(w.get("config_file") or "").strip()
    w_mid = registry.normalize_model_key(str(w.get("model_id") or "").strip())
    rec_cfg = str(recovered_config_file or "").strip()
    rec_mid = registry.normalize_model_key(str(recovered_model_id or "").strip())
    if w_cfg:
        return bool(rec_cfg and rec_cfg == w_cfg)
    if w_mid:
        return bool(rec_mid and rec_mid == w_mid)
    return True


def clear_operational_retry_warnings(
    paths: MayaPaths,
    *,
    recovered_model_id: Optional[str] = None,
    recovered_config_file: Optional[str] = None,
    model_loaded: bool = False,
    max_seq: Optional[int] = None,
) -> bool:
    """Clear matching operational retry warnings ONLY upon verified loaded recovery (R3-2).

    - NEVER clears on an unloaded empty lazy UI (``model_loaded=False``).
    - NEVER clears unrelated presets or newer warnings recorded after ``max_seq``.
    - NEVER touches ``v2_upgrade_notice.json`` or its dismissal state.
    """
    if not model_loaded:
        return False
    retry_p = upgrade_operational_retry_path(paths)
    if retry_p.is_symlink() or not retry_p.exists():
        return False
    try:
        with _exclusive_install_lock(_resolve_upgrade_lock_path(paths)):
            InstallManager(paths.data_dir)._reconcile_pending_commit_locked()
            if not retry_p.exists() or retry_p.is_symlink():
                return False
            doc = _safe_read_json_dict(retry_p, max_bytes=MAX_LEGACY_CONFIG_BYTES)
            if not isinstance(doc, Mapping):
                return False
            raw_ws = doc.get("warnings")
            if not isinstance(raw_ws, list) or not raw_ws:
                return False
            cur_seq = 0
            raw_s = doc.get("seq")
            if isinstance(raw_s, int) and not isinstance(raw_s, bool) and raw_s >= 0:
                cur_seq = int(raw_s)
            doc_dismissed = doc.get("dismissed") is True
            kept: List[Dict[str, Any]] = []
            removed_any = False
            for w in raw_ws:
                if not isinstance(w, Mapping):
                    continue
                ws = w.get("seq")
                if isinstance(ws, int) and not isinstance(ws, bool) and ws > cur_seq:
                    cur_seq = int(ws)
                if _warning_matches_recovery(
                    w,
                    recovered_model_id=recovered_model_id,
                    recovered_config_file=recovered_config_file,
                    max_seq=max_seq,
                ):
                    removed_any = True
                else:
                    kept_item = dict(w)
                    if doc_dismissed and "dismissed" not in kept_item:
                        kept_item["dismissed"] = True
                    kept.append(kept_item)
            if not removed_any:
                return False
            # R3-2: NEVER unlink v2_operational_retry.json when the last warning clears; persist an
            # inactive empty record carrying the latest monotonic seq so overlapping reuses cannot
            # reset seq back to 1, and preserve existing dismissed state on surviving rows!
            if not kept:
                updated = {
                    "schema": int(doc.get("schema") or 1),
                    "seq": cur_seq,
                    "active": False,
                    "dismissed": False,
                    "updated_at": _utc_now_iso(),
                    "warnings": [],
                }
                _write_private_json(retry_p, updated)
                return True
            any_visible = any(w.get("dismissed") is not True for w in kept)
            updated = dict(doc)
            updated["seq"] = cur_seq
            updated["active"] = bool(any_visible)
            updated["dismissed"] = not any_visible
            updated["updated_at"] = _utc_now_iso()
            updated["warnings"] = kept
            _write_private_json(retry_p, updated)
            return True
    except (InstallError, OSError):
        return False


def _append_notice_warning(
    paths: MayaPaths,
    warning_entry: Mapping[str, Any],
    *,
    maya_version: Optional[str] = None,
) -> None:
    """Backward-compatible helper delegating strictly to separate operational retry state (P1-3).

    NEVER creates ``v2_upgrade_notice.json`` without legacy upgrade evidence.
    """
    _ = maya_version
    _record_operational_retry_warning(paths, warning_entry)


def load_upgrade_notice(
    paths_or_config_dir: Optional[Union[MayaPaths, Path, str]],
    *,
    maya_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Load the persisted upgrade notice and separate operational retry state."""
    eff_version = _current_app_version() if maya_version is None else maya_version
    norm_ver = _normalize_semver(eff_version) or "2.0.0"
    eligible = is_upgrade_notice_version_eligible(eff_version)
    base_hidden: Dict[str, Any] = {
        "schema": UPGRADE_NOTICE_SCHEMA,
        "show": False,
        "exists": False,
        "dismissed": False,
        "version_eligible": eligible,
        "from_version": "1.2.x",
        "to_version": norm_ver,
        "files_untouched": True,
        "rollback_tag": LEGACY_FALLBACK_TAG,
        "rollback_url": LEGACY_FALLBACK_RELEASE_URL,
        "rollback_command": LEGACY_ROLLBACK_COMMAND,
        "retired_models": [
            {"id": item["id"], "name": item["name"], "detected": False, "configs": []}
            for item in RETIRED_MODELS_INFO
        ],
        "detected_retired": [],
        "linked_models": [],
        "missing_weight_warnings": [],
        "operational_retry_active": False,
        "operational_warnings": [],
    }
    if paths_or_config_dir is None:
        return base_hidden

    op_warnings: List[Dict[str, Any]] = []
    retry_p = upgrade_operational_retry_path(paths_or_config_dir)
    retry_doc = _safe_read_json_dict(retry_p, max_bytes=MAX_LEGACY_CONFIG_BYTES)
    if isinstance(retry_doc, Mapping) and retry_doc.get("dismissed") is not True:
        raw_op = retry_doc.get("warnings")
        if isinstance(raw_op, list):
            op_warnings = [
                dict(w)
                for w in raw_op
                if isinstance(w, Mapping) and w.get("dismissed") is not True
            ]
    op_active = bool(op_warnings)

    notice_p = upgrade_notice_path(paths_or_config_dir)
    doc = _safe_read_json_dict(notice_p, max_bytes=MAX_LEGACY_CONFIG_BYTES)
    if doc is None:
        base_hidden["operational_retry_active"] = op_active
        base_hidden["operational_warnings"] = list(op_warnings)
        return base_hidden

    dismissed = doc.get("dismissed") is True
    show = (not dismissed) and eligible

    stored_retired = doc.get("retired_models")
    stored_by_id: Dict[str, Mapping[str, Any]] = {}
    if isinstance(stored_retired, list):
        for entry in stored_retired:
            if isinstance(entry, Mapping) and isinstance(entry.get("id"), str):
                stored_by_id[entry["id"]] = entry
    retired_list: List[Dict[str, Any]] = []
    for info in RETIRED_MODELS_INFO:
        rid = info["id"]
        prev = stored_by_id.get(rid)
        cfgs = [str(c) for c in prev.get("configs", [])] if (prev and isinstance(prev.get("configs"), list)) else []
        retired_list.append({
            "id": rid,
            "name": info["name"],
            "detected": bool(prev.get("detected")) if prev is not None else bool(cfgs),
            "configs": cfgs,
        })

    merged_warnings: List[Dict[str, Any]] = (
        [dict(w) for w in doc.get("missing_weight_warnings", []) if isinstance(w, Mapping)]
        if isinstance(doc.get("missing_weight_warnings"), list)
        else []
    )
    for ow in op_warnings:
        ow_rc = str(ow.get("reason_code") or "")
        if not any(ow_rc and str(w.get("reason_code") or "") == ow_rc for w in merged_warnings):
            merged_warnings.append(dict(ow))

    return {
        "schema": int(doc.get("schema") or UPGRADE_NOTICE_SCHEMA),
        "show": show,
        "exists": True,
        "dismissed": dismissed,
        "dismissed_at": doc.get("dismissed_at"),
        "detected_at": doc.get("detected_at"),
        "version_eligible": eligible,
        "from_version": str(doc.get("from_version") or "1.2.x"),
        "to_version": norm_ver,
        "files_untouched": True,
        "rollback_tag": str(doc.get("rollback_tag") or LEGACY_FALLBACK_TAG),
        "rollback_url": str(doc.get("rollback_url") or LEGACY_FALLBACK_RELEASE_URL),
        "rollback_command": str(doc.get("rollback_command") or LEGACY_ROLLBACK_COMMAND),
        "retired_models": retired_list,
        "detected_retired": list(doc.get("detected_retired") or []) if isinstance(doc.get("detected_retired"), list) else [],
        "linked_models": list(doc.get("linked_models") or []) if isinstance(doc.get("linked_models"), list) else [],
        "missing_weight_warnings": merged_warnings,
        "operational_retry_active": op_active,
        "operational_warnings": list(op_warnings),
    }


def dismiss_upgrade_notice(
    paths_or_config_dir: Optional[Union[MayaPaths, Path, str]],
    *,
    data_dir: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    """Permanently mark ``v2_upgrade_notice.json`` (if present) and any active operational retry state dismissed.

    Snapshot both files under the install lock. Keep a durable undo record until
    both replacements and their directory syncs have completed.
    """
    if paths_or_config_dir is None:
        return {"ok": True, "show": False, "dismissed": True, "operational_retry_active": False}
    now_iso = _utc_now_iso()

    retry_p = upgrade_operational_retry_path(paths_or_config_dir)
    notice_p = upgrade_notice_path(paths_or_config_dir)

    def _validate_and_snapshot_dismiss_file(path: Path, label: str) -> Optional[bytes]:
        if path.is_symlink():
            raise config_store.ConfigStoreError(f"{label} cannot be a symlink: {path}")
        parent = path.parent
        if parent.is_symlink():
            raise config_store.ConfigStoreError(f"{label} parent directory cannot be a symlink: {parent}")
        if parent.exists() and not parent.is_dir():
            raise config_store.ConfigStoreError(f"{label} parent path is not a directory: {parent}")
        if not path.exists():
            return None
        try:
            st = path.lstat()
        except OSError as exc:
            raise config_store.ConfigStoreError(f"cannot stat {label} {path}: {exc}") from exc
        if not stat.S_ISREG(st.st_mode):
            raise config_store.ConfigStoreError(f"{label} must be a regular file: {path}")
        if st.st_size > MAX_LEGACY_CONFIG_BYTES:
            raise config_store.ConfigStoreError(f"{label} exceeds maximum size: {path}")
        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        try:
            fd = os.open(str(path), flags)
        except OSError as exc:
            raise config_store.ConfigStoreError(f"cannot read {label} {path}: {exc}") from exc
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode):
                raise config_store.ConfigStoreError(f"{label} must be a regular file: {path}")
            if fst.st_size > MAX_LEGACY_CONFIG_BYTES:
                raise config_store.ConfigStoreError(f"{label} exceeds maximum size: {path}")
            chunks: List[bytes] = []
            total = 0
            while True:
                blk = os.read(fd, 65536)
                if not blk:
                    break
                total += len(blk)
                if total > MAX_LEGACY_CONFIG_BYTES:
                    raise config_store.ConfigStoreError(f"{label} exceeds maximum size: {path}")
                chunks.append(blk)
            return b"".join(chunks)
        except OSError as exc:
            raise config_store.ConfigStoreError(f"failed reading {label} {path}: {exc}") from exc
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def _parse_json_dict_bytes(raw: Optional[bytes]) -> Optional[Dict[str, Any]]:
        if not raw:
            return None
        try:
            parsed = strict_json_loads(raw)
        except (ValueError, UnicodeDecodeError):
            return None
        return dict(parsed) if isinstance(parsed, Mapping) else None

    lock_p = _resolve_upgrade_lock_path(paths_or_config_dir, data_dir=data_dir)
    with _exclusive_install_lock(lock_p):
        manager = InstallManager(lock_p.parent)
        manager._reconcile_pending_commit_locked()
        # Validate and snapshot BOTH destinations BEFORE the first write!
        retry_prev_bytes = _validate_and_snapshot_dismiss_file(retry_p, "operational retry file")
        notice_prev_bytes = _validate_and_snapshot_dismiss_file(notice_p, "upgrade notice file")

        retry_doc = _parse_json_dict_bytes(retry_prev_bytes)
        notice_doc = _parse_json_dict_bytes(notice_prev_bytes)

        updated_retry: Optional[Dict[str, Any]] = None
        if isinstance(retry_doc, Mapping):
            updated_retry = dict(retry_doc)
            updated_retry["active"] = False
            updated_retry["dismissed"] = True
            updated_retry["dismissed_at"] = now_iso
            raw_ws = updated_retry.get("warnings")
            if isinstance(raw_ws, list):
                marked_ws: List[Dict[str, Any]] = []
                for w in raw_ws:
                    if isinstance(w, Mapping):
                        item = dict(w)
                        item["dismissed"] = True
                        marked_ws.append(item)
                updated_retry["warnings"] = marked_ws

        updated_notice: Optional[Dict[str, Any]] = None
        if notice_doc is not None:
            updated_notice = dict(notice_doc)
            updated_notice["dismissed"] = True
            updated_notice["dismissed_at"] = updated_notice.get("dismissed_at") or now_iso

        writes = [
            (path, previous, updated)
            for path, previous, updated in (
                (retry_p, retry_prev_bytes, updated_retry),
                (notice_p, notice_prev_bytes, updated_notice),
            )
            if updated is not None
        ]
        if writes:
            # A missing file is never created by dismissal. The rollback phase
            # is durable *before* the first replace, even if the disk fills.
            targets = [
                (path, previous, sha256_bytes(_json_file_bytes(updated)), 0o600)
                for path, previous, updated in writes
            ]
            replaced: List[Tuple[Any, ...]] = []
            manager._write_pending_commit_journal_locked(targets=targets, phase="rollback")
            try:
                for target, (path, _, updated) in zip(targets, writes):
                    _write_private_json(path, updated, on_replaced=lambda t=target: replaced.append(t))
                manager._clear_pending_commit_journal_locked(affected_parents=[notice_p.parent])
            except BaseException as write_error:
                try:
                    manager._rollback_owned_writes_locked(replaced, [])
                    manager._clear_pending_commit_journal_locked(affected_parents=[notice_p.parent])
                except (InstallError, OSError) as undo_error:
                    if not manager.pending_commit_path.exists():
                        manager._write_pending_commit_journal_locked(targets=targets, phase="rollback")
                    raise InstallError(
                        f"notice dismissal failed ({write_error}), rollback pending at "
                        f"{manager.pending_commit_path}: {undo_error}"
                    ) from undo_error
                raise

        if updated_notice is None:
            return {
                "ok": True,
                "show": False,
                "dismissed": True,
                "exists": False,
                "operational_retry_active": False,
            }

        return {
            "ok": True,
            "show": False,
            "dismissed": True,
            "dismissed_at": updated_notice["dismissed_at"],
            "exists": True,
            "operational_retry_active": False,
        }


def has_prior_v2_state(paths: MayaPaths) -> bool:
    """Return True when complete v2 per-user state already exists (False if an interrupted import must resume)."""
    if _blocked_selection_superseded_by_selection(paths):
        return True
    marker_p = upgrade_import_marker_path(paths)
    if marker_p.exists() and not marker_p.is_symlink():
        marker_doc = _safe_read_json_dict(marker_p, max_bytes=MAX_LEGACY_CONFIG_BYTES)
        if isinstance(marker_doc, Mapping):
            status = str(marker_doc.get("status") or "").strip().lower()
            if status in ("in_progress", "failed"):
                return False
            if status in ("complete", "superseded"):
                return True
        else:
            # Corrupt/truncated marker -> allow recovery.
            return False

    if upgrade_notice_path(paths).exists():
        return True
    if (paths.config_dir / "selected_model.json").exists():
        return True
    if paths.managed_configs_dir.is_dir() and not paths.managed_configs_dir.is_symlink():
        try:
            has_any_non_legacy = False
            has_incomplete_legacy = False
            for cand in paths.managed_configs_dir.glob("*.json"):
                if cand.is_symlink() or not cand.is_file():
                    continue
                doc = _safe_read_json_dict(cand, max_bytes=MAX_LEGACY_CONFIG_BYTES)
                inst = doc.get("installer") if isinstance(doc, Mapping) and isinstance(doc.get("installer"), Mapping) else {}
                if bool(inst.get("imported_from_legacy")):
                    has_incomplete_legacy = True
                else:
                    has_any_non_legacy = True
            if has_incomplete_legacy and not has_any_non_legacy:
                return False
            if has_any_non_legacy:
                return True
        except OSError:
            pass
    return False


def _effective_config_backend(doc: Mapping[str, Any]) -> str:
    """Return the canonical effective backend of a saved/migrated managed config (P1-1)."""
    from . import cli as _maya_cli

    eff_opts: Dict[str, Any] = {}
    eff_extra: List[str] = []
    try:
        eff_extra = _maya_cli._merge_saved_config_into_opts(eff_opts, doc)
    except Exception:
        eff_opts = dict(doc)
        eff_extra = []
    raw_be = eff_opts.get("backend") or doc.get("backend") or ""
    # Check effective CLI extra args in case an explicit --backend flag overrides doc['backend'].
    idx = 0
    while idx < len(eff_extra):
        tok = str(eff_extra[idx] or "").strip()
        if tok == "--backend" and idx + 1 < len(eff_extra):
            raw_be = str(eff_extra[idx + 1] or "").strip()
            idx += 2
            continue
        if tok.startswith("--backend="):
            raw_be = tok.split("=", 1)[1].strip()
        idx += 1
    return _canonical_legacy_backend(str(raw_be)) or ""


def _scan_existing_managed_configs(
    managed_dir: Path,
) -> Tuple[
    Dict[Tuple[str, str, Tuple[str, ...]], str],
    Dict[Tuple[str, Tuple[str, ...]], List[str]],
    Set[str],
    Dict[str, str],
    Dict[Tuple[str, Tuple[str, ...]], str],
    Dict[str, str],
    Dict[str, str],
]:
    """Index existing managed configs on disk by provenance ``(family, legacy_config_file, identity)``,
    ``(family, stable_file_identity)``, ``library_id``, and effective ``backend`` (R2-2 / P1-1 / P1-2)."""
    by_source_and_identity: Dict[Tuple[str, str, Tuple[str, ...]], str] = {}
    by_identity: Dict[Tuple[str, Tuple[str, ...]], List[str]] = {}
    occupied_names: Set[str] = set()
    owner_by_filename: Dict[str, str] = {}
    lib_id_by_identity: Dict[Tuple[str, Tuple[str, ...]], str] = {}
    lib_id_by_filename: Dict[str, str] = {}
    backend_by_filename: Dict[str, str] = {}
    if not managed_dir.is_dir() or managed_dir.is_symlink():
        return (
            by_source_and_identity,
            by_identity,
            occupied_names,
            owner_by_filename,
            lib_id_by_identity,
            lib_id_by_filename,
            backend_by_filename,
        )
    try:
        entries = sorted(managed_dir.glob("*.json"), key=lambda p: p.name.lower())
    except OSError:
        return (
            by_source_and_identity,
            by_identity,
            occupied_names,
            owner_by_filename,
            lib_id_by_identity,
            lib_id_by_filename,
            backend_by_filename,
        )
    for cand in entries:
        occupied_names.add(cand.name)
        if cand.is_symlink() or not cand.is_file():
            continue
        try:
            existing_res = config_store.read_config(cand, strict_scope=True)
            doc = existing_res.config
        except Exception:
            continue
        fam = registry.normalize_model_key(str(doc.get("model_id") or ""))
        ident = _config_file_identity(doc)
        inst = doc.get("installer") if isinstance(doc.get("installer"), Mapping) else {}
        src_cfg = _norm_config_key(str(inst.get("legacy_config_file") or ""))
        doc_lib_id = str(doc.get("library_id") or "").strip()
        owner_by_filename[cand.name] = src_cfg
        lib_id_by_filename[cand.name] = doc_lib_id
        backend_by_filename[cand.name] = _effective_config_backend(doc)
        if fam and ident:
            if src_cfg:
                by_source_and_identity.setdefault((fam, src_cfg, ident), cand.name)
            by_identity.setdefault((fam, ident), []).append(cand.name)
            if doc_lib_id:
                lib_id_by_identity.setdefault((fam, ident), doc_lib_id)
    return (
        by_source_and_identity,
        by_identity,
        occupied_names,
        owner_by_filename,
        lib_id_by_identity,
        lib_id_by_filename,
        backend_by_filename,
    )


def _is_library_id_compatible_for_identity(
    lib_id: str,
    verified_fam: str,
    file_identity: Tuple[str, ...],
    *,
    pre_import_models_map: Mapping[str, Any],
    pass_lib_owner: Mapping[str, Tuple[str, Tuple[str, ...]]],
) -> bool:
    """Return True ONLY when ``lib_id`` is free or already owned by ``(verified_fam, file_identity)`` (R4-1)."""
    lid = str(lib_id or "").strip()
    if not lid:
        return False
    existing = pre_import_models_map.get(lid)
    if isinstance(existing, Mapping):
        efam = str(
            (existing.get("model_identity") or {}).get("canonical_family")
            if isinstance(existing.get("model_identity"), Mapping)
            else ""
        ).strip().lower()
        eident = _library_entry_file_identity(existing)
        if not eident or efam != verified_fam or eident != file_identity:
            return False
    elif lid in pre_import_models_map:
        return False
    claimed = pass_lib_owner.get(lid)
    if claimed is not None and claimed != (verified_fam, file_identity):
        return False
    return True


def _allocate_target_config_name(
    *,
    verified_fam: str,
    file_identity: Tuple[str, ...],
    cfg_path: Path,
    weight_path: Path,
    existing_by_source_and_identity: Mapping[Tuple[str, str, Tuple[str, ...]], str],
    existing_by_identity: Mapping[Tuple[str, Tuple[str, ...]], List[str]],
    owner_by_filename: Mapping[str, str],
    lib_id_by_filename: Mapping[str, str],
    occupied_on_disk: Set[str],
    used_target_names: Set[str],
    planned_target_name: Optional[str] = None,
    pre_import_models_map: Optional[Mapping[str, Any]] = None,
    pass_lib_owner: Optional[Mapping[str, Tuple[str, Tuple[str, ...]]]] = None,
    desired_backend: Optional[str] = None,
    backend_by_filename: Optional[Mapping[str, str]] = None,
) -> Tuple[str, bool]:
    """Allocate a managed config filename deterministically matching provenance and backend first (R2-2 / P1-1 / P1-2 / R4-1).

    Matching priority:
      1. Durable migration plan assignment (if present, unused, and if on disk has a non-conflicting
         library_id AND compatible effective backend).
      2. Exact ``(family, installer.legacy_config_file, stable_file_identity)`` match (with non-conflicting
         library_id AND compatible effective backend).
      3. Unowned existing config with matching ``(family, stable_file_identity)``, compatible effective
         backend, AND a real non-conflicting persisted ``library_id`` (leaving unowned manual files lacking
         ``library_id``, presets carrying an occupied/conflicting ``library_id``, OR presets saved for a
         different backend untouched so user edits are preserved while allocating a distinct compatible target).
      4. Deterministic fresh slug allocation.

    Returns ``(target_name, reused_matching_existing)``.
    """
    src_low = _norm_config_key(cfg_path.name)
    pre_map = pre_import_models_map if pre_import_models_map is not None else {}
    cur_owner = pass_lib_owner if pass_lib_owner is not None else {}
    want_be = _canonical_legacy_backend(desired_backend) if desired_backend else None
    be_map = backend_by_filename if backend_by_filename is not None else {}

    def _can_reuse_existing(cand_name: str) -> bool:
        cand_lid = str(lib_id_by_filename.get(cand_name) or "").strip()
        if not cand_lid:
            return False
        if want_be is not None:
            cand_be = str(be_map.get(cand_name) or "").strip()
            if cand_be != want_be:
                return False
        return _is_library_id_compatible_for_identity(
            cand_lid,
            verified_fam,
            file_identity,
            pre_import_models_map=pre_map,
            pass_lib_owner=cur_owner,
        )

    if planned_target_name and planned_target_name not in used_target_names:
        if planned_target_name in occupied_on_disk:
            ident_matches = existing_by_identity.get((verified_fam, file_identity), ())
            if planned_target_name in ident_matches and _can_reuse_existing(planned_target_name):
                return planned_target_name, True
        else:
            return planned_target_name, False

    exact_src = existing_by_source_and_identity.get((verified_fam, src_low, file_identity))
    if exact_src and exact_src not in used_target_names and _can_reuse_existing(exact_src):
        return exact_src, True

    for cand_name in existing_by_identity.get((verified_fam, file_identity), ()):
        if cand_name in used_target_names:
            continue
        if not _can_reuse_existing(cand_name):
            # P1-1 / P1-2 / R4-1: Never reuse an unowned managed file lacking library_id, a preset carrying
            # a stale library_id occupied by a different weight, OR a preset saved for a different backend;
            # leave it untouched and allocate a distinct compatible target instead!
            continue
        owner_src = owner_by_filename.get(cand_name, "")
        if not owner_src or owner_src == src_low:
            return cand_name, True

    primary_name = f"{verified_fam}.json"
    if primary_name not in used_target_names and primary_name not in occupied_on_disk:
        return primary_name, False

    raw_stem = cfg_path.stem
    if raw_stem.lower().startswith("maya-"):
        raw_stem = raw_stem[5:]
    stem_slug = _slugify(raw_stem)
    if want_be and (stem_slug in ("", verified_fam)):
        be_slug = _slugify(want_be)
        be_target = f"{verified_fam}-{be_slug}.json"
        if be_target not in used_target_names and be_target not in occupied_on_disk:
            return be_target, False
    if stem_slug in ("", verified_fam):
        stem_slug = _slugify(weight_path.stem)

    target_name = f"{verified_fam}-{stem_slug}.json"
    suffix_n = 2
    while target_name in used_target_names or target_name in occupied_on_disk:
        target_name = f"{verified_fam}-{stem_slug}-{suffix_n}.json"
        suffix_n += 1
    return target_name, False


def _extract_on_disk_companions(
    doc: Mapping[str, Any],
    *,
    import_root: Path,
    require_existing: bool = True,
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    """Derive advertised companions and library companion metadata from the EFFECTIVE CLI command (P1-1 / R2-1 / R3-1).

    Uses the exact same launch precedence (``settings.*`` plus the single effective argument list
    ``args`` > ``extra_args`` > ``settings.args`` > ``settings.extra_args``) so argument-only
    companions such as ``args=["--mtp", M]``, ``--ple``, ``--mmproj``, ``--dspark``, ``--dfly2``,
    and ``--draft-model`` are always included in the shared library inventory and byte accounting.
    """
    from . import cli as _maya_cli

    eff_opts: Dict[str, Any] = {}
    eff_extra = _maya_cli._merge_saved_config_into_opts(eff_opts, doc)
    eff_cmd = _maya_cli.build_engine_command(
        Path("maya-core"),
        eff_opts,
        extra_engine_args=eff_extra,
        require_existing_companions=require_existing,
    )

    comp_map: Dict[str, str] = {}
    lib_comps: List[Dict[str, Any]] = []
    root_res = import_root.resolve()
    seen_path_kind: Set[Tuple[str, str]] = set()

    def _record(kind: str, raw_val: Any, *, key_name: Optional[str] = None, allow_dir: bool = False) -> None:
        if not isinstance(raw_val, str) or not raw_val.strip():
            return
        s = raw_val.strip()
        if s.lower() in (_MTP_PREFERENCE_TOKENS if kind == "mtp" else _MODE_ONLY_TOKENS):
            return
        p = Path(s)
        if require_existing:
            if p.is_symlink():
                raise config_store.ConfigStoreError(f"referenced {kind} companion cannot be a symlink: {p.name}")
            if not p.exists():
                raise config_store.ConfigStoreError(f"referenced {kind} companion file {p.name!r} was not found on disk")
            if p.is_dir():
                if not allow_dir:
                    raise config_store.ConfigStoreError(f"referenced {kind} companion {p.name!r} is a directory, expected a file")
            else:
                try:
                    if not p.is_file() or p.stat().st_size <= 0:
                        raise config_store.ConfigStoreError(
                            f"referenced {kind} companion file {p.name!r} is missing or empty on disk"
                        )
                except OSError as exc:
                    raise config_store.ConfigStoreError(
                        f"referenced {kind} companion file {p.name!r} cannot be accessed: {exc}"
                    ) from exc
        try:
            p_res = p.resolve() if p.exists() else p
        except OSError:
            p_res = p
        p_str = str(p_res)
        if key_name and key_name not in comp_map:
            comp_map[key_name] = p_str
        if (p_str, kind) in seen_path_kind:
            return
        seen_path_kind.add((p_str, kind))
        try:
            rel_str = p_res.relative_to(root_res).as_posix()
        except ValueError:
            rel_str = p_str
        size = 0
        try:
            if p_res.is_file():
                size = int(p_res.stat().st_size)
        except OSError:
            size = 0
        lib_comps.append({"path": rel_str, "size": size, "kind": kind})

    toks = eff_cmd[1:]
    ti = 0
    while ti < len(toks):
        tok = toks[ti]
        val = toks[ti + 1] if (ti + 1 < len(toks)) else ""
        if tok == "--mmproj" and val:
            _record("mmproj", val, key_name="mmproj", allow_dir=True)
            ti += 2
            continue
        if tok == "--dspark" and val:
            _record("dspark", val, key_name="drafter")
            try:
                ok_xs2, sib = _is_dspark_xs2_pair(Path(val))
                if ok_xs2 and sib is not None:
                    _record("dspark_aux", str(sib))
            except OSError:
                pass
            ti += 2
            continue
        if tok == "--dfly2" and val:
            _record("dfly2", val, key_name="drafter")
            ti += 2
            continue
        if tok == "--draft-model" and val:
            _record("dflash2", val, key_name="drafter")
            ti += 2
            continue
        if tok == "--mtp" and val:
            _record("mtp", val, key_name="mtp")
            if comp_map.get("mtp"):
                comp_map.setdefault("drafter", comp_map["mtp"])
            ti += 2
            continue
        if tok == "--ple" and val:
            _record("ple", val, key_name="ple")
            ti += 2
            continue
        if tok == "--engram-table" and val:
            _record("engram", val, key_name="engram")
            ti += 2
            continue
        ti += 1

    return comp_map, _normalize_library_companions(lib_comps)


def _classify_validation_sub_reason(exc_msg: str) -> str:
    low = str(exc_msg or "").lower()
    if "safetensors" in low:
        return "ik2_mtp_safetensors" if "mtp.safetensors" in low else "unsupported_drafter_format"
    if "multiple incompatible external drafter" in low or "ambiguous" in low:
        return "drafter_conflict"
    # P1-12: Classify BOTH cross-flag and repeated same-flag --ple / --engram-table conflicts!
    if "conflicting" in low and ("--ple" in low or "--engram" in low or ("ple" in low and "engram" in low)):
        return "ple_engram_conflict"
    if "engram" in low and ("qwen4" in low or "not supported" in low):
        return "engram_override"
    if "was not found" in low or "not found" in low or "missing" in low or "does not exist" in low:
        return "missing_companion"
    return "invalid_command"


def import_legacy_repo(
    repo_root: Path | str,
    paths: MayaPaths,
    *,
    active_config: Optional[Path | str] = None,
    active_selection_status: Optional[str] = None,
    no_matching_backend: bool = False,
    requested_backend: Optional[str] = None,
    post_update: bool = False,
    update_marker: bool = False,
    maya_version: Optional[str] = None,
    supersede_pending_plan: bool = False,
) -> LegacyImportResult:
    """Non-destructively import legacy ``<repo_root>/maya-*.json`` configs into ``paths``.

    - Never creates, edits, or deletes any file in ``repo_root``, packs, or model folders.
    - Persists a durable migration plan inside ``v2_upgrade_import.json`` BEFORE writing
      any config, carries forward prior plan obligations until reconciled or superseded,
      guards against occupied ``library_id`` collisions, and marks ``complete`` only after
      every obligation reconciles on disk.
    - Uses real POSIX ``0o600`` atomic writes for all private state files.
    - Matches ``(legacy_config_file, stable_file_identity)`` first so same-weight presets
      deterministically reuse their own configs without multiplying ``-2``/``-3`` suffixes.
    - Validates on-disk configs via ``build_engine_command`` + ``validate_assembled_engine_args``
      and derives shared library companion inventory from each preset's effective CLI command.
    - Persists ``blocked_selection.json`` whenever retirement, missing/failed active config,
      or backend mismatch refuses selection so subsequent ordinary launches never silently
      fall through to another managed preset.
    - Creates ``<paths.config_dir>/v2_upgrade_notice.json`` ONLY when real legacy
      evidence (discovered legacy configs or explicit update marker) exists AND
      the current application version is eligible (``2.0.0``).
    """
    from . import cli as _maya_cli

    eff_version = _current_app_version() if maya_version is None else maya_version
    result = LegacyImportResult()
    root = Path(repo_root)
    discovered = discover_legacy_configs(root)

    eff_sel_status = str(active_selection_status or "").strip()
    if no_matching_backend and not eff_sel_status:
        eff_sel_status = "no_matching_backend"
    result.active_selection_status = eff_sel_status
    eff_req_backend: Optional[str] = _canonical_legacy_backend(requested_backend) if requested_backend else None
    result.requested_backend = eff_req_backend
    is_backend_mismatch = eff_sel_status in ("no_matching_backend", "explicit_backend_mismatch")
    if is_backend_mismatch:
        result.no_matching_backend = True

    active_cfg_resolved: Optional[Path] = None
    recorded_active_str: Optional[str] = None
    active_requested = (active_config is not None) or (
        eff_sel_status in ("no_matching_backend", "explicit_missing", "explicit_backend_mismatch")
    )
    if active_config is not None:
        recorded_active_str = str(active_config).strip() or None
        cand_act = _resolve_local_path(str(active_config), base_dir=root)
        if cand_act is not None and _is_safe_existing_file(cand_act):
            recorded_active_str = str(cand_act.resolve())
            if not is_backend_mismatch:
                active_cfg_resolved = cand_act.resolve()
                if all(p.resolve() != active_cfg_resolved for p in discovered):
                    discovered.insert(0, active_cfg_resolved)

    has_repo_marker = (root / UPGRADE_REPO_MARKER_FILENAME).is_file() and not (root / UPGRADE_REPO_MARKER_FILENAME).is_symlink()
    has_pending_marker = read_in_progress_migration_plan(paths) is not None
    has_legacy_evidence = bool(discovered) or bool(update_marker) or bool(has_repo_marker) or bool(has_pending_marker)
    if not has_legacy_evidence:
        # P1-1: Persist an explicit missing/refused selection into blocked_selection.json independently
        # of the one-off upgrade notice evidence gate so subsequent unqualified launches never silently
        # fall through to an older managed preset or later-discovered config!
        if active_requested:
            paths.ensure_dirs()
            with _exclusive_install_lock(shared_install_lock_path(paths.data_dir)):
                if is_backend_mismatch:
                    result.no_matching_backend = True
                    be_label = eff_req_backend or requested_backend or "requested"
                    _write_blocked_selection(
                        paths,
                        reason="no_matching_backend",
                        message=(
                            f"No legacy v1.2.x config matched requested backend {be_label!r}; "
                            "refusing to silently launch a preset configured for another backend."
                        ),
                        source_root=root,
                        active_config=recorded_active_str,
                        backend=eff_req_backend,
                    )
                else:
                    result.active_config_failed = True
                    _write_blocked_selection(
                        paths,
                        reason="active_config_failed",
                        message=(
                            "Active legacy configuration could not be linked; refusing to silently fall back "
                            "to another managed model (repair the config, pass --model <id>, or use --allow-empty)."
                        ),
                        source_root=root,
                        active_config=recorded_active_str,
                        backend=eff_req_backend,
                    )
        return result

    result.detected_legacy = True
    paths.ensure_dirs()

    with _exclusive_install_lock(shared_install_lock_path(paths.data_dir)):
        InstallManager(paths.data_dir)._reconcile_pending_commit_locked()
        pre_blk_active = read_blocked_selection(paths)
        marker_p = upgrade_import_marker_path(paths)
        if marker_p.is_symlink():
            raise config_store.ConfigStoreError(f"upgrade marker file cannot be a symlink: {marker_p}")

        # Load any interrupted in_progress or failed migration plan BEFORE planning/writing (P1-2)!
        prior_plan_by_source: Dict[Tuple[str, str, Tuple[str, ...]], Tuple[str, str]] = {}
        prior_plan_lib_by_identity: Dict[Tuple[str, Tuple[str, ...]], str] = {}
        prior_plan_obligations: List[Dict[str, Any]] = []
        prior_plan_doc = read_in_progress_migration_plan(paths)
        if isinstance(prior_plan_doc, Mapping):
            plan_root_raw = str(prior_plan_doc.get("source_root") or prior_plan_doc.get("repo_root") or "").strip()
            same_root = True
            if plan_root_raw:
                try:
                    same_root = Path(plan_root_raw).resolve() == root.resolve()
                except OSError:
                    same_root = False
            if not same_root and not supersede_pending_plan:
                # P1-2: Keep an unresolved in_progress/failed plan for another (possibly unmounted/unavailable)
                # root intact; NEVER overwrite the sole migration marker from another legacy root without
                # reconciliation, explicit failure, or deliberate supersession!
                pending_msg = (
                    f"Pending legacy migration plan for source root {plan_root_raw!r} is still unresolved; "
                    f"refusing to overwrite it with {str(root.resolve())!r}."
                )
                result.active_config_failed = True
                result.active_selection_status = "pending_other_root"
                result.skipped_configs.append({
                    "config_file": "",
                    "reason": pending_msg,
                    "sub_reason": "pending_other_root",
                })
                result.missing_weight_warnings.append(
                    _build_warning_entry(
                        reason_code="unsupported_config",
                        sub_reason="pending_other_root",
                        technical_detail=pending_msg,
                        model_id="",
                        display_name="Legacy migration",
                        config_file="",
                        pack_only=False,
                        message=pending_msg,
                    )
                )
                return result
            if same_root:
                raw_plan_active = prior_plan_doc.get("active_config")
                if isinstance(raw_plan_active, str) and raw_plan_active.strip():
                    if recorded_active_str is None:
                        recorded_active_str = raw_plan_active.strip()
                    if active_cfg_resolved is None and not active_requested:
                        active_requested = True
                        cand_pa = _resolve_local_path(raw_plan_active.strip(), base_dir=root)
                        if cand_pa is not None and _is_safe_existing_file(cand_pa):
                            active_cfg_resolved = cand_pa.resolve()
                            recorded_active_str = str(active_cfg_resolved)
                            if all(p.resolve() != active_cfg_resolved for p in discovered):
                                discovered.insert(0, active_cfg_resolved)
                        else:
                            # P1-2: Missing recorded active source -> explicit_missing, NEVER silently pick B!
                            eff_sel_status = "explicit_missing"
                            result.active_selection_status = "explicit_missing"
                            result.active_config_failed = True
                raw_plan_be = prior_plan_doc.get("requested_backend")
                if (
                    isinstance(raw_plan_be, str)
                    and raw_plan_be.strip()
                    and eff_req_backend is None
                    and active_config is None
                    and not eff_sel_status
                ):
                    carried_be = _canonical_legacy_backend(raw_plan_be.strip())
                    if carried_be is not None:
                        eff_req_backend = carried_be
                        result.requested_backend = carried_be
                        re_sel = resolve_active_legacy_selection(
                            root,
                            explicit_config=(recorded_active_str if active_requested else None),
                            backend=carried_be,
                        )
                        eff_sel_status = re_sel.status
                        result.active_selection_status = eff_sel_status
                        active_requested = True
                        if re_sel.status == "matched" and re_sel.path is not None:
                            active_cfg_resolved = re_sel.path.resolve()
                            recorded_active_str = str(active_cfg_resolved)
                            if all(p.resolve() != active_cfg_resolved for p in discovered):
                                discovered.insert(0, active_cfg_resolved)
                        else:
                            is_backend_mismatch = re_sel.status in ("no_matching_backend", "explicit_backend_mismatch")
                            if is_backend_mismatch:
                                result.no_matching_backend = True
                                active_cfg_resolved = None
                raw_plan_items = prior_plan_doc.get("plan")
                if isinstance(raw_plan_items, list):
                    seen_obl_keys: Set[Tuple[str, str, str, Tuple[str, ...]]] = set()
                    for item in raw_plan_items:
                        if not isinstance(item, Mapping):
                            continue
                        p_cfg_raw = str(item.get("config_file") or "").strip()
                        p_cfg = _norm_config_key(p_cfg_raw)
                        p_mid = registry.normalize_model_key(str(item.get("model_id") or ""))
                        p_mc = str(item.get("managed_config") or "").strip()
                        p_lid = str(item.get("library_id") or "").strip()
                        raw_fid = item.get("file_identity")
                        if not (p_cfg and p_mc and p_lid and isinstance(raw_fid, list) and raw_fid):
                            continue
                        fid_tup = tuple(str(x).strip() for x in raw_fid if isinstance(x, str) and x.strip())
                        if not fid_tup:
                            continue
                        obl_key = (p_cfg, p_mc, p_lid, fid_tup)
                        if obl_key not in seen_obl_keys:
                            seen_obl_keys.add(obl_key)
                            prior_plan_obligations.append({
                                "config_file": p_cfg_raw,
                                "model_id": p_mid,
                                "managed_config": p_mc,
                                "library_id": p_lid,
                                "file_identity": list(fid_tup),
                            })
                        if p_mid:
                            prior_plan_by_source[(p_cfg, p_mid, fid_tup)] = (p_mc, p_lid)
                            prior_plan_lib_by_identity.setdefault((p_mid, fid_tup), p_lid)

        # Load existing library strictly BEFORE writing any state (never wipe corrupt library!).
        lib_doc = _load_or_init_library(paths)
        models_map: Dict[str, Any] = lib_doc.setdefault("models", {})
        # R4-1: Snapshot pre-import library.json BEFORE any writes so occupied library_id collisions
        # can NEVER replace another weight's live record!
        pre_import_models_map: Dict[str, Any] = copy.deepcopy(models_map)
        lib_dirty = False

        ordered_configs: List[Path] = list(discovered)
        if active_cfg_resolved is not None:
            ordered_configs = [
                p for p in ordered_configs if p.resolve() == active_cfg_resolved
            ] + [
                p for p in ordered_configs if p.resolve() != active_cfg_resolved
            ]

        (
            existing_by_source_and_identity,
            existing_by_identity,
            occupied_on_disk,
            owner_by_filename,
            disk_lib_id_by_identity,
            lib_id_by_filename,
            backend_by_filename,
        ) = _scan_existing_managed_configs(paths.managed_configs_dir)

        used_target_names: Set[str] = set()
        reserved_lib_ids: Set[str] = (
            set(pre_import_models_map.keys())
            | set(prior_plan_lib_by_identity.values())
            | set(disk_lib_id_by_identity.values())
            | {v for v in lib_id_by_filename.values() if v}
        )
        pass_lib_owner: Dict[str, Tuple[str, Tuple[str, ...]]] = {}
        assigned_lib_id_this_pass: Dict[Tuple[str, Tuple[str, ...]], str] = {}
        staged_entries: List[Dict[str, Any]] = []
        durable_plan_records: List[Dict[str, Any]] = []
        phase_a_failures_by_cfg: Dict[str, Dict[str, str]] = {}
        active_exl3_error = None
        retired_cfg_names: Set[str] = set()

        # Phase A: Inspect, validate, and deterministically plan EVERY config before writing configs or library.json.
        for cfg_path in ordered_configs:
            cfg_key = _norm_config_key(cfg_path.name)
            is_active_cfg = active_cfg_resolved is not None and cfg_path.resolve() == active_cfg_resolved
            raw_cfg = _safe_read_json_dict(cfg_path, max_bytes=MAX_LEGACY_CONFIG_BYTES)
            if raw_cfg is None:
                reason = "unreadable, oversized, symlinked, or malformed JSON"
                phase_a_failures_by_cfg[cfg_key] = {"reason": reason, "sub_reason": "malformed_json"}
                result.skipped_configs.append({
                    "config_file": cfg_path.name,
                    "reason": reason,
                    "sub_reason": "malformed_json",
                })
                result.missing_weight_warnings.append(
                    _build_warning_entry(
                        reason_code="unsupported_config",
                        sub_reason="malformed_json",
                        technical_detail=reason,
                        model_id="",
                        display_name=cfg_path.stem,
                        config_file=cfg_path.name,
                        pack_only=False,
                        message=f"{cfg_path.name}: {reason}. Your existing v1.2.48 files were not modified or deleted.",
                    )
                )
                continue

            extracted_flags, remaining_args, bool_flags = _extract_args_flags(raw_cfg.get("args"))
            fam_hint, is_retired_hint, is_strong_hint = _classify_config_hint(raw_cfg, cfg_path, extracted_flags)

            # Collect candidate pack dirs for sibling companion lookup (e.g. DS4 dspark, Hy4 .dfly2).
            pack_dirs: List[Path] = []
            for pk in ("pack", "glm_pack"):
                pv = raw_cfg.get(pk)
                if isinstance(pv, str) and pv.strip():
                    rp = _resolve_local_path(pv, base_dir=root)
                    if rp is not None and _is_safe_existing_dir(rp):
                        pack_dirs.append(rp.resolve())
            for fl in ("--pack", "--glm-pack"):
                for pv in extracted_flags.get(fl, ()):
                    if pv.lower() in _MODE_ONLY_TOKENS:
                        continue
                    rp = _resolve_local_path(pv, base_dir=root)
                    if rp is not None and _is_safe_existing_dir(rp):
                        pack_dirs.append(rp.resolve())

            if is_retired_hint and fam_hint is not None and is_strong_hint:
                disp_name = RETIRED_MODEL_DISPLAY_NAMES.get(fam_hint, fam_hint)
                retired_cfg_names.add(cfg_key)
                result.detected_retired.append({
                    "model_id": fam_hint,
                    "display_name": disp_name,
                    "config_file": cfg_path.name,
                })
                if is_active_cfg:
                    result.active_is_retired = True
                    result.active_retired_id = fam_hint
                    result.active_retired_name = disp_name
                continue

            try:
                resolved_pair, had_pack_only, missing_reason, missing_code, missing_diag = _resolve_legacy_weights(
                    raw_cfg,
                    repo_root=root,
                    extracted_flags=extracted_flags,
                    family_hint=fam_hint if (fam_hint in _IN_SCOPE_SET) else None,
                )
            except registry.DeepSeekEXL3Error as exc:
                resolved_pair, had_pack_only = None, False
                missing_reason, missing_code, missing_diag = str(exc), "deepseek_exl3_companions", None
            if resolved_pair is None:
                if is_retired_hint and fam_hint is not None:
                    disp_name = RETIRED_MODEL_DISPLAY_NAMES.get(fam_hint, fam_hint)
                    retired_cfg_names.add(cfg_key)
                    result.detected_retired.append({
                        "model_id": fam_hint,
                        "display_name": disp_name,
                        "config_file": cfg_path.name,
                    })
                    if is_active_cfg:
                        result.active_is_retired = True
                        result.active_retired_id = fam_hint
                        result.active_retired_name = disp_name
                    continue
                if isinstance(missing_diag, Mapping) and missing_diag.get("sub_reason") == "qwen4_missing_final_shard":
                    disp = IN_SCOPE_DISPLAY_NAMES["qwen4moe"]
                    tech_det = str(missing_diag.get("technical_detail") or QWEN4_MISSING_FINAL_SHARD_COPY)
                    f_name = str(missing_diag.get("file") or "")
                    phase_a_failures_by_cfg[cfg_key] = {
                        "reason": QWEN4_MISSING_FINAL_SHARD_COPY,
                        "sub_reason": "qwen4_missing_final_shard",
                    }
                    result.skipped_configs.append({
                        "config_file": cfg_path.name,
                        "reason": QWEN4_MISSING_FINAL_SHARD_COPY,
                        "sub_reason": "qwen4_missing_final_shard",
                    })
                    result.missing_weight_warnings.append(
                        _build_warning_entry(
                            reason_code="unsupported_config",
                            sub_reason="qwen4_missing_final_shard",
                            technical_detail=tech_det,
                            model_id="qwen4moe",
                            display_name=disp,
                            config_file=cfg_path.name,
                            pack_only=False,
                            message=f"{disp} ({cfg_path.name}): {QWEN4_MISSING_FINAL_SHARD_COPY}",
                            params=({"file": f_name} if f_name else None),
                        )
                    )
                    continue
                if isinstance(missing_diag, Mapping) and missing_diag.get("reason_code") == "incomplete_shards":
                    disp = IN_SCOPE_DISPLAY_NAMES.get(fam_hint or "", fam_hint or cfg_path.stem)
                    f_name = str(missing_diag.get("file") or "")
                    phase_a_failures_by_cfg[cfg_key] = {
                        "reason": str(missing_diag.get("message") or missing_reason or "incomplete shards"),
                        "sub_reason": "incomplete_shards",
                    }
                    result.missing_weight_warnings.append(
                        _build_warning_entry(
                            reason_code="incomplete_shards",
                            model_id=fam_hint or "",
                            display_name=disp,
                            config_file=cfg_path.name,
                            pack_only=False,
                            message=(
                                f"{cfg_path.name}: multi-shard GGUF set for {f_name or cfg_path.name} is incomplete. "
                                "Your existing v1.2.48 files were not modified or deleted."
                            ),
                            params=({"file": f_name} if f_name else None),
                        )
                    )
                    continue
                disp = IN_SCOPE_DISPLAY_NAMES.get(fam_hint or "", fam_hint or cfg_path.stem)
                if missing_code == "deepseek_exl3_companions":
                    if is_active_cfg or not active_requested:
                        active_exl3_error = missing_reason
                    result.skipped_configs.append({
                        "config_file": cfg_path.name, "reason": missing_reason, "sub_reason": missing_code,
                    })
                phase_a_failures_by_cfg[cfg_key] = {
                    "reason": str(missing_reason or "weights not found"),
                    "sub_reason": str(missing_code or "weights_not_found"),
                }
                warn_msg = (
                    f"{disp} ({cfg_path.name}): {missing_reason}. "
                    "Your existing v1.2.48 files were not modified or deleted."
                )
                result.missing_weight_warnings.append(
                    _build_warning_entry(
                        reason_code=missing_code or "weights_not_found",
                        model_id=fam_hint or "",
                        display_name=disp,
                        config_file=cfg_path.name,
                        pack_only=bool(had_pack_only),
                        message=warn_msg,
                    )
                )
                continue

            weight_path, fmt = resolved_pair

            inspected_fmt, hdr_meta = registry.inspect_model_file_identity(weight_path)
            if inspected_fmt in ("missing", "unsupported", "metadata") or not hdr_meta:
                disp = IN_SCOPE_DISPLAY_NAMES.get(fam_hint or "", cfg_path.stem)
                phase_a_failures_by_cfg[cfg_key] = {
                    "reason": f"weight file {weight_path.name} could not be verified",
                    "sub_reason": "unverifiable_weight_file",
                }
                result.missing_weight_warnings.append(
                    _build_warning_entry(
                        reason_code="unverifiable_weight_file",
                        model_id=fam_hint or "",
                        display_name=disp,
                        config_file=cfg_path.name,
                        pack_only=False,
                        message=(
                            f"{cfg_path.name}: weight file at {weight_path.name} could not be verified as a "
                            "supported GGUF, FITQ, or EXL3 model. Your existing v1.2.48 files were not modified or deleted."
                        ),
                        params={"file": weight_path.name},
                    )
                )
                continue

            try:
                verified_fam = registry.validate_model_variant(
                    model_id=(fam_hint if (fam_hint in _IN_SCOPE_SET and is_strong_hint) else None),
                    metadata=hdr_meta,
                    file_path=weight_path,
                    require_positive_evidence=True,
                )
            except registry.OutOfScopeModelError as exc:
                rid = exc.model_id
                disp_name = RETIRED_MODEL_DISPLAY_NAMES.get(rid, rid)
                retired_cfg_names.add(cfg_key)
                result.detected_retired.append({
                    "model_id": rid,
                    "display_name": disp_name,
                    "config_file": cfg_path.name,
                })
                if is_active_cfg:
                    result.active_is_retired = True
                    result.active_retired_id = rid
                    result.active_retired_name = disp_name
                continue
            except registry.RegistryError as exc:
                reason = str(exc)
                incomplete = isinstance(exc, registry.DeepSeekEXL3Error)
                sub_reason = "deepseek_exl3_companions" if incomplete else "registry_mismatch"
                phase_a_failures_by_cfg[cfg_key] = {"reason": reason, "sub_reason": sub_reason}
                result.skipped_configs.append({
                    "config_file": cfg_path.name,
                    "reason": reason,
                    "sub_reason": sub_reason,
                })
                result.missing_weight_warnings.append(
                    _build_warning_entry(
                        reason_code="unsupported_config",
                        sub_reason=sub_reason,
                        technical_detail=reason,
                        model_id=fam_hint or "",
                        display_name=IN_SCOPE_DISPLAY_NAMES.get(fam_hint or "", cfg_path.stem),
                        config_file=cfg_path.name,
                        pack_only=False,
                        message=f"{cfg_path.name}: {reason}",
                    )
                )
                if incomplete and (is_active_cfg or not active_requested):
                    active_exl3_error = reason
                continue

            if verified_fam not in _IN_SCOPE_SET:
                reason = f"model family {verified_fam!r} is not in v2.0.0 scope"
                phase_a_failures_by_cfg[cfg_key] = {"reason": reason, "sub_reason": "registry_mismatch"}
                result.skipped_configs.append({
                    "config_file": cfg_path.name,
                    "reason": reason,
                })
                continue

            # Resolve shard group for multi-shard GGUFs (P0-3: every numbered Qwen4 part required;
            # Hy4.1 numbered Engram sibling pairing preserved).
            shards_list: List[Path] = []
            shard_group_dict: Optional[Dict[str, Any]] = None
            if inspected_fmt == "gguf" and _GGUF_SHARD_RE.match(weight_path.name):
                try:
                    grp = resolve_model_shard_group(
                        weight_path,
                        allow_hy41_engram=(verified_fam == "hy4"),
                        strict=True,
                    )
                except (ModelImportError, OSError):
                    grp = None
                if grp is None or not grp.get("complete") or grp.get("duplicate_indices"):
                    diag_sh = _classify_incomplete_shard_group(weight_path, grp, family_hint=verified_fam)
                    disp = IN_SCOPE_DISPLAY_NAMES.get(verified_fam, verified_fam)
                    if diag_sh.get("sub_reason") == "qwen4_missing_final_shard":
                        phase_a_failures_by_cfg[cfg_key] = {
                            "reason": QWEN4_MISSING_FINAL_SHARD_COPY,
                            "sub_reason": "qwen4_missing_final_shard",
                        }
                        result.skipped_configs.append({
                            "config_file": cfg_path.name,
                            "reason": QWEN4_MISSING_FINAL_SHARD_COPY,
                            "sub_reason": "qwen4_missing_final_shard",
                        })
                        result.missing_weight_warnings.append(
                            _build_warning_entry(
                                reason_code="unsupported_config",
                                sub_reason="qwen4_missing_final_shard",
                                technical_detail=str(diag_sh.get("technical_detail") or QWEN4_MISSING_FINAL_SHARD_COPY),
                                model_id=verified_fam,
                                display_name=disp,
                                config_file=cfg_path.name,
                                pack_only=False,
                                message=f"{disp} ({cfg_path.name}): {QWEN4_MISSING_FINAL_SHARD_COPY}",
                                params={"file": weight_path.name},
                            )
                        )
                    else:
                        phase_a_failures_by_cfg[cfg_key] = {
                            "reason": str(diag_sh.get("message") or "incomplete shards"),
                            "sub_reason": "incomplete_shards",
                        }
                        result.missing_weight_warnings.append(
                            _build_warning_entry(
                                reason_code="incomplete_shards",
                                model_id=verified_fam,
                                display_name=disp,
                                config_file=cfg_path.name,
                                pack_only=False,
                                message=(
                                    f"{cfg_path.name}: multi-shard GGUF set for {weight_path.name} is incomplete. "
                                    "Your existing v1.2.48 files were not modified or deleted."
                                ),
                                params={"file": weight_path.name},
                            )
                        )
                    continue
                shards_list = [Path(f).resolve() for f in grp["files"]]
                weight_path = shards_list[0]
                shard_group_dict = {
                    "prefix": str(grp["prefix"]),
                    "total": int(grp["total"]),
                }

            file_identity = _stable_file_identity(weight_path, inspected_fmt, shards_list)
            import_root = weight_path.resolve() if weight_path.is_dir() else weight_path.parent.resolve()
            disp_name = IN_SCOPE_DISPLAY_NAMES.get(verified_fam, verified_fam)
            companions = _resolve_companions(
                raw_cfg,
                repo_root=root,
                import_root=import_root,
                extracted_flags=extracted_flags,
                bool_flags=bool_flags,
                family=verified_fam,
                pack_dirs=pack_dirs,
            )

            # Stop BEFORE linking when companion/format validation failed (ik2 mtp.safetensors,
            # non-Qwen4 explicit Engram override, PLE+Engram conflict, drafter conflict, missing --mtp).
            if companions.get("unsupported_sub_reason"):
                sub_rc = str(companions["unsupported_sub_reason"])
                tech_det = str(companions.get("unsupported_detail") or sub_rc)
                extra_p: Dict[str, Any] = {}
                if companions.get("unsupported_file"):
                    extra_p["file"] = str(companions["unsupported_file"])
                phase_a_failures_by_cfg[cfg_key] = {"reason": tech_det, "sub_reason": sub_rc}
                result.skipped_configs.append({
                    "config_file": cfg_path.name,
                    "reason": tech_det,
                    "sub_reason": sub_rc,
                })
                result.missing_weight_warnings.append(
                    _build_warning_entry(
                        reason_code="unsupported_config",
                        sub_reason=sub_rc,
                        technical_detail=tech_det,
                        model_id=verified_fam,
                        display_name=disp_name,
                        config_file=cfg_path.name,
                        pack_only=False,
                        message=f"{disp_name} ({cfg_path.name}): {tech_det}",
                        params=extra_p or None,
                    )
                )
                continue

            model_identity: Dict[str, Any] = dict(hdr_meta)
            model_identity["format"] = inspected_fmt
            model_identity["canonical_family"] = verified_fam
            if "architecture" not in model_identity and isinstance(hdr_meta.get("general.architecture"), str):
                model_identity["architecture"] = str(hdr_meta["general.architecture"])

            # Reconcile library_id deterministically against pre-import library, current-pass
            # reservations, prior plan, and on-disk configs (P1-2 / R4-1).
            planned_pair = prior_plan_by_source.get((cfg_key, verified_fam, file_identity))
            planned_target = planned_pair[0] if planned_pair is not None else None
            preferred_lib_id: Optional[str] = None
            for cand_pref_id in (
                assigned_lib_id_this_pass.get((verified_fam, file_identity)),
                (planned_pair[1] if planned_pair is not None else None),
                prior_plan_lib_by_identity.get((verified_fam, file_identity)),
                disk_lib_id_by_identity.get((verified_fam, file_identity)),
            ):
                if cand_pref_id and _is_library_id_compatible_for_identity(
                    cand_pref_id,
                    verified_fam,
                    file_identity,
                    pre_import_models_map=pre_import_models_map,
                    pass_lib_owner=pass_lib_owner,
                ):
                    preferred_lib_id = cand_pref_id
                    break
            if (verified_fam, file_identity) in assigned_lib_id_this_pass:
                lib_id = assigned_lib_id_this_pass[(verified_fam, file_identity)]
            else:
                lib_id = _assign_library_id(
                    pre_import_models_map,
                    verified_fam,
                    file_identity,
                    preferred_id=preferred_lib_id,
                    reserved_ids=reserved_lib_ids - ({preferred_lib_id} if preferred_lib_id else set()),
                )
                assigned_lib_id_this_pass[(verified_fam, file_identity)] = lib_id
                pass_lib_owner[lib_id] = (verified_fam, file_identity)
                reserved_lib_ids.add(lib_id)

            # Prepare sanitized legacy mapping for config_store.migrate_legacy_config().
            raw_for_migrate: Dict[str, Any] = copy.deepcopy(dict(raw_cfg))
            for drop_k in ("pack", "glm_pack", "gguf", "gguf_dir", "model_dir"):
                raw_for_migrate.pop(drop_k, None)
            if isinstance(raw_for_migrate.get("vision"), Mapping):
                raw_for_migrate.pop("vision", None)
            if isinstance(raw_for_migrate.get("settings"), Mapping) and isinstance(raw_for_migrate["settings"].get("vision"), Mapping):
                raw_for_migrate["settings"] = dict(raw_for_migrate["settings"])
                raw_for_migrate["settings"].pop("vision", None)
            raw_top_mtp = raw_for_migrate.get("mtp")
            if isinstance(raw_top_mtp, str) and raw_top_mtp.strip().lower() in (_MTP_PREFERENCE_TOKENS - _MODE_ONLY_TOKENS):
                raw_for_migrate.pop("mtp", None)

            settings_map = dict(raw_for_migrate.get("settings") or {}) if isinstance(raw_for_migrate.get("settings"), Mapping) else {}
            raw_set_mtp = settings_map.get("mtp")
            if isinstance(raw_set_mtp, str) and raw_set_mtp.strip().lower() in (_MTP_PREFERENCE_TOKENS - _MODE_ONLY_TOKENS):
                settings_map.pop("mtp", None)
            clean_args, gpus_override, arg_notes = _translate_legacy_args(
                remaining_args,
                family=verified_fam,
                raw_cfg=raw_cfg,
                settings_map=settings_map,
                bool_flags=bool_flags,
                companions=companions,
            )
            for note_txt in arg_notes:
                result.migration_notes.append({"config_file": cfg_path.name, "note": note_txt})

            raw_for_migrate["model_id"] = verified_fam
            raw_for_migrate["model_path"] = str(weight_path.resolve())
            raw_for_migrate["format"] = inspected_fmt
            raw_for_migrate["import_root"] = str(import_root)
            raw_for_migrate["library_id"] = lib_id
            raw_for_migrate["model_identity"] = model_identity
            raw_for_migrate["display_name"] = disp_name
            raw_for_migrate["file_identity"] = list(file_identity)
            raw_for_migrate["args"] = list(clean_args)

            if gpus_override is not None:
                raw_for_migrate["gpus"] = list(gpus_override)
                raw_for_migrate.pop("gpu", None)

            if shards_list:
                raw_for_migrate["shards"] = [str(p) for p in shards_list]
            else:
                raw_for_migrate.pop("shards", None)
            if shard_group_dict is not None:
                raw_for_migrate["shard_group"] = dict(shard_group_dict)
            else:
                raw_for_migrate.pop("shard_group", None)

            legacy_quant = raw_cfg.get("quant") or (
                raw_cfg.get("installer", {}).get("quant")
                if isinstance(raw_cfg.get("installer"), Mapping)
                else None
            )
            safe_quant = _safe_quant_for_filename(verified_fam, str(weight_path), legacy_quant)
            raw_for_migrate["quant"] = safe_quant

            if companions["mmproj"] and not companions.get("vision_disabled"):
                raw_for_migrate["mmproj_path"] = companions["mmproj"]
                settings_map.setdefault("mmproj", companions["mmproj"])

            # Wire drafter using the EXACT native flag kind (dspark vs dfly2 vs GLM-5.3 dflash2+draft_model vs Qwen4 mtp)!
            if companions.get("dspark_mode") == "none":
                settings_map.pop("dspark", None)
            elif companions["drafter"]:
                dkind = companions.get("drafter_kind")
                if dkind == "mtp":
                    raw_for_migrate["mtp_path"] = companions["drafter"]
                    settings_map["mtp"] = companions["drafter"]
                    settings_map.pop("draft_model", None)
                else:
                    raw_for_migrate["draft_model_path"] = companions["drafter"]
                    raw_for_migrate["drafter_path"] = companions["drafter"]
                    if dkind == "dflash2" and verified_fam == "glm53":
                        settings_map["draft"] = "dflash2"
                        settings_map["draft_model"] = companions["drafter"]
                    elif dkind == "dfly2":
                        settings_map["dfly2"] = companions["drafter"]
                        settings_map.pop("draft_model", None)
                    elif dkind == "dspark":
                        settings_map["dspark"] = companions["drafter"]
                        settings_map.pop("draft_model", None)
                    else:
                        if verified_fam == "glm53":
                            settings_map["draft"] = "dflash2"
                            settings_map["draft_model"] = companions["drafter"]
                        else:
                            settings_map["dspark"] = companions["drafter"]
                            settings_map.pop("draft_model", None)

            if companions["engram"] and verified_fam == "qwen4moe":
                raw_for_migrate["engram_path"] = companions["engram"]
                settings_map.setdefault("engram_table", companions["engram"])
            if companions["ple"]:
                settings_map.setdefault("ple", companions["ple"])
            if companions["companion_paths"]:
                raw_for_migrate["companion_files"] = list(companions["companion_paths"])
            raw_for_migrate["settings"] = settings_map

            try:
                mig = config_store.migrate_legacy_config(
                    raw_for_migrate,
                    model_id=verified_fam,
                    strict_scope=True,
                )
            except (config_store.ConfigStoreError, registry.RegistryError) as exc:
                reason = str(exc)
                phase_a_failures_by_cfg[cfg_key] = {"reason": reason, "sub_reason": "schema_invalid"}
                result.skipped_configs.append({
                    "config_file": cfg_path.name,
                    "reason": reason,
                    "sub_reason": "schema_invalid",
                })
                result.missing_weight_warnings.append(
                    _build_warning_entry(
                        reason_code="unsupported_config",
                        sub_reason="schema_invalid",
                        technical_detail=reason,
                        model_id=verified_fam,
                        display_name=disp_name,
                        config_file=cfg_path.name,
                        pack_only=False,
                        message=f"{disp_name} ({cfg_path.name}): {reason}",
                    )
                )
                continue

            migrated_doc = dict(mig.config)
            # A relative direction in a v1 preset belongs to the old checkout.
            if isinstance(raw_cfg.get("ablate"), Mapping):
                direction = _resolve_local_path(migrated_doc["settings"].get("ablate"), base_dir=cfg_path.parent)
                if direction is not None:
                    migrated_doc["settings"]["ablate"] = str(direction)
            migrated_doc.setdefault("installer", {})
            migrated_doc["installer"]["imported_from_legacy"] = True
            migrated_doc["installer"]["legacy_config_file"] = cfg_path.name
            if arg_notes:
                migrated_doc["installer"]["migration_notes"] = list(arg_notes)
            if legacy_quant and not safe_quant:
                migrated_doc["installer"]["legacy_quant"] = str(legacy_quant)
            migrated_doc["format"] = inspected_fmt
            migrated_doc["import_root"] = str(import_root)
            migrated_doc["library_id"] = lib_id
            migrated_doc["model_identity"] = model_identity
            migrated_doc["display_name"] = disp_name
            migrated_doc["file_identity"] = list(file_identity)
            if shards_list:
                migrated_doc["shards"] = [str(p) for p in shards_list]
            if shard_group_dict is not None:
                migrated_doc["shard_group"] = dict(shard_group_dict)

            # Validate EVERY composed config via cli.build_engine_command() + validate_assembled_engine_args()
            # BEFORE adding it to the migration plan or writing it (P0-3 / external drafter validation / P1-12)!
            try:
                test_opts: Dict[str, Any] = {}
                test_extra = _maya_cli._merge_saved_config_into_opts(test_opts, migrated_doc)
                built_cmd = _maya_cli.build_engine_command(
                    Path("maya-core"),
                    test_opts,
                    extra_engine_args=test_extra,
                    require_existing_companions=True,
                )
                _maya_cli.validate_assembled_engine_args(
                    built_cmd,
                    model_id=verified_fam,
                    require_existing_companions=True,
                )
            except Exception as exc:
                reason = f"assembled engine command validation failed: {exc}"
                sub_rc = _classify_validation_sub_reason(str(exc))
                phase_a_failures_by_cfg[cfg_key] = {"reason": reason, "sub_reason": sub_rc}
                result.skipped_configs.append({
                    "config_file": cfg_path.name,
                    "reason": reason,
                    "sub_reason": sub_rc,
                })
                result.missing_weight_warnings.append(
                    _build_warning_entry(
                        reason_code="unsupported_config",
                        sub_reason=sub_rc,
                        technical_detail=str(exc),
                        model_id=verified_fam,
                        display_name=disp_name,
                        config_file=cfg_path.name,
                        pack_only=False,
                        message=f"{disp_name} ({cfg_path.name}): {reason}",
                    )
                )
                continue

            other_prior_targets = {
                str(r["managed_config"])
                for r in prior_plan_obligations
                if (
                    _norm_config_key(str(r.get("config_file") or "")) != cfg_key
                    or str(r.get("model_id") or "") != verified_fam
                    or tuple(str(x) for x in (r.get("file_identity") or ())) != file_identity
                )
            }
            desired_be = _effective_config_backend(migrated_doc)
            target_name, reused_existing = _allocate_target_config_name(
                verified_fam=verified_fam,
                file_identity=file_identity,
                cfg_path=cfg_path,
                weight_path=weight_path,
                existing_by_source_and_identity=existing_by_source_and_identity,
                existing_by_identity=existing_by_identity,
                owner_by_filename=owner_by_filename,
                lib_id_by_filename=lib_id_by_filename,
                occupied_on_disk=occupied_on_disk | other_prior_targets,
                used_target_names=used_target_names,
                planned_target_name=planned_target,
                pre_import_models_map=pre_import_models_map,
                pass_lib_owner=pass_lib_owner,
                desired_backend=desired_be,
                backend_by_filename=backend_by_filename,
            )
            if reused_existing and lib_id_by_filename.get(target_name):
                reused_lid = lib_id_by_filename[target_name]
                if _is_library_id_compatible_for_identity(
                    reused_lid,
                    verified_fam,
                    file_identity,
                    pre_import_models_map=pre_import_models_map,
                    pass_lib_owner=pass_lib_owner,
                ):
                    if lib_id != reused_lid and pass_lib_owner.get(lib_id) == (verified_fam, file_identity):
                        pass_lib_owner.pop(lib_id, None)
                    lib_id = reused_lid
                    assigned_lib_id_this_pass[(verified_fam, file_identity)] = lib_id
                    pass_lib_owner[lib_id] = (verified_fam, file_identity)
                    reserved_lib_ids.add(lib_id)
                    migrated_doc["library_id"] = lib_id
            used_target_names.add(target_name)
            occupied_on_disk.add(target_name)
            existing_by_source_and_identity[(verified_fam, cfg_key, file_identity)] = target_name
            if target_name not in existing_by_identity.get((verified_fam, file_identity), []):
                existing_by_identity.setdefault((verified_fam, file_identity), []).append(target_name)
            owner_by_filename.setdefault(target_name, cfg_key)
            lib_id_by_filename.setdefault(target_name, lib_id)
            backend_by_filename.setdefault(target_name, desired_be)

            durable_plan_records.append({
                "config_file": cfg_path.name,
                "model_id": verified_fam,
                "managed_config": target_name,
                "library_id": lib_id,
                "file_identity": list(file_identity),
            })
            staged_entries.append({
                "cfg_path": cfg_path,
                "is_active_cfg": is_active_cfg,
                "verified_fam": verified_fam,
                "disp_name": disp_name,
                "weight_path": weight_path,
                "inspected_fmt": inspected_fmt,
                "import_root": import_root,
                "model_identity": model_identity,
                "shards_list": shards_list,
                "shard_group_dict": shard_group_dict,
                "file_identity": file_identity,
                "companions": companions,
                "safe_quant": safe_quant,
                "migrated_doc": migrated_doc,
                "target_name": target_name,
                "reused_existing": reused_existing,
                "lib_id": lib_id,
            })

        # P1-2: Carry forward EVERY prior plan obligation row (matching platform-exact config_file and full
        # (config_file, managed_config, library_id, file_identity) tuple so case-distinct POSIX sources never
        # collapse onto one row) when its source went missing, unreadable, or failed in Phase A!
        planned_obl_keys_now: Set[Tuple[str, str, str, Tuple[str, ...]]] = {
            (
                _norm_config_key(str(r["config_file"])),
                str(r["managed_config"]),
                str(r["library_id"]),
                tuple(str(x) for x in (r.get("file_identity") or ())),
            )
            for r in durable_plan_records
        }
        carried_failed_records: List[Dict[str, Any]] = []
        staged_by_src_fam_lid_fid: Dict[Tuple[str, str, str, Tuple[str, ...]], str] = {
            (
                _norm_config_key(st["cfg_path"].name),
                str(st["verified_fam"]),
                str(st["lib_id"]),
                tuple(st["file_identity"]),
            ): _effective_config_backend(st["migrated_doc"])
            for st in staged_entries
        }
        for prev_obl in prior_plan_obligations:
            prev_cfg_key = _norm_config_key(str(prev_obl["config_file"]))
            prev_fid_t = tuple(str(x) for x in (prev_obl.get("file_identity") or ()))
            prev_obl_key = (
                prev_cfg_key,
                str(prev_obl["managed_config"]),
                str(prev_obl["library_id"]),
                prev_fid_t,
            )
            if prev_obl_key in planned_obl_keys_now:
                continue
            # P1-1: If the same source file was repaired in place to a different backend while preserving
            # the old managed config untouched on disk, the obligation is legitimately fulfilled by the
            # newly allocated compatible target for the exact same (config_file, model_id, library_id, file_identity).
            replaced_be = staged_by_src_fam_lid_fid.get(
                (prev_cfg_key, str(prev_obl.get("model_id") or ""), str(prev_obl["library_id"]), prev_fid_t)
            )
            prev_mc_be = backend_by_filename.get(str(prev_obl["managed_config"]), "")
            if replaced_be and prev_mc_be and replaced_be != prev_mc_be:
                continue
            durable_plan_records.append(dict(prev_obl))
            if prev_cfg_key in phase_a_failures_by_cfg:
                fail_info = phase_a_failures_by_cfg[prev_cfg_key]
                fail_reason = fail_info["reason"]
                fail_sub = fail_info["sub_reason"]
            elif prev_cfg_key in retired_cfg_names:
                fail_reason = "prior planned legacy config refers to a retired model"
                fail_sub = "retired_model"
            else:
                fail_reason = "prior planned legacy config is missing or unreadable in source_root"
                fail_sub = "missing_source"
            carried_failed_records.append({
                "config_file": str(prev_obl["config_file"]),
                "managed_config": str(prev_obl["managed_config"]),
                "library_id": str(prev_obl["library_id"]),
                "file_identity": list(prev_obl["file_identity"]),
                "reason": fail_reason,
                "sub_reason": fail_sub,
            })

        # A rejected override must not shadow a working v2 selection with a
        # new refusal or a pending migration on next launch.
        if (active_exl3_error and (active_requested or not staged_entries)
                and _selected_model_file_digest(paths) and has_prior_v2_state(paths)):
            result.active_config_failed = True
            return result

        persisted_active_config_val = (
            str(active_cfg_resolved)
            if active_cfg_resolved is not None
            else recorded_active_str
        )

        # P1-1: Detect when an active blocked_selection.json exists and this import targets an
        # unrelated override (NOT a repair of the refused selection itself). Keep the refusal,
        # selected_model.json, and any pre-existing migration marker intact until verified loaded
        # readiness explicitly commits the override!
        deferred_block_override_early = False
        if pre_blk_active is not None:
            planned_act_item = next((it for it in staged_entries if it["is_active_cfg"]), None)
            if planned_act_item is None and not active_requested and staged_entries:
                planned_act_item = staged_entries[0]
            if planned_act_item is not None:
                deferred_block_override_early = not _is_repair_of_blocked_selection(
                    pre_blk_active,
                    root=root,
                    chosen_src_path=planned_act_item["cfg_path"],
                    chosen_backend=_effective_config_backend(planned_act_item["migrated_doc"]),
                )
            elif active_cfg_resolved is not None:
                deferred_block_override_early = not _is_repair_of_blocked_selection(
                    pre_blk_active,
                    root=root,
                    chosen_src_path=active_cfg_resolved,
                    chosen_backend=eff_req_backend,
                )

        # Persist the durable migration plan BEFORE writing any configs or modifying library.json (P1-2)!
        if not deferred_block_override_early:
            _write_private_json(
                marker_p,
                {
                    "schema": UPGRADE_IMPORT_MARKER_SCHEMA,
                    "status": "in_progress",
                    "started_at": _utc_now_iso(),
                    "version": _normalize_semver(eff_version) or "2.0.0",
                    "source_root": str(root.resolve()),
                    "repo_root": str(root.resolve()),
                    "active_config": persisted_active_config_val,
                    "requested_backend": eff_req_backend,
                    "post_update": bool(post_update),
                    "plan": durable_plan_records,
                },
            )

        # Phase B: Write planned configs, validate ACTUAL on-disk configs (including reused ones!),
        # reconcile library_id entries with order-independent effective-command companion unions,
        # verify persisted selected_model.json, and mark complete ONLY when EVERY planned entry reconciles.
        active_linked_entry: Optional[Dict[str, Any]] = None
        first_linked_entry: Optional[Dict[str, Any]] = None
        failed_plan_records: List[Dict[str, Any]] = list(carried_failed_records)
        lib_aggregates: Dict[str, Dict[str, Any]] = {}
        handled_managed_configs: Set[str] = set()

        for item in staged_entries:
            cfg_path = item["cfg_path"]
            is_active_cfg = item["is_active_cfg"]
            verified_fam = item["verified_fam"]
            disp_name = item["disp_name"]
            weight_path = item["weight_path"]
            inspected_fmt = item["inspected_fmt"]
            import_root = item["import_root"]
            model_identity = item["model_identity"]
            shards_list = item["shards_list"]
            shard_group_dict = item["shard_group_dict"]
            file_identity = item["file_identity"]
            companions = item["companions"]
            safe_quant = item["safe_quant"]
            migrated_doc = item["migrated_doc"]
            target_name = item["target_name"]
            reused_existing = item["reused_existing"]
            lib_id = item["lib_id"]
            target_cfg_path = paths.managed_configs_dir / target_name

            if not reused_existing:
                if target_cfg_path.is_symlink():
                    raise config_store.ConfigStoreError(f"managed config cannot be a symlink: {target_cfg_path}")
                _write_private_json(target_cfg_path, migrated_doc)
                result.imported_count += 1

            # Re-read AND assemble/validate the EXACT on-disk config (requiring existing companions!)
            # and extract effective-command companions uniformly for BOTH fresh and reused presets (P1-1 / R2-1)!
            try:
                verified_cfg_res = config_store.read_config(target_cfg_path, strict_scope=True)
                on_disk_doc = verified_cfg_res.config
                verified_mp = str(on_disk_doc.get("model_path") or "").strip()
                if not verified_mp or Path(verified_mp).resolve() != weight_path.resolve():
                    raise config_store.ConfigStoreError(
                        f"managed config {target_name} model_path disagrees with imported weight {weight_path.name}"
                    )
                advertised_companions, eff_lib_companions = _extract_on_disk_companions(
                    on_disk_doc,
                    import_root=import_root,
                    require_existing=True,
                )
                on_disk_be = _effective_config_backend(on_disk_doc)
                if is_active_cfg and eff_req_backend and on_disk_be != eff_req_backend:
                    result.no_matching_backend = True
                    raise config_store.ConfigStoreError(
                        f"managed config {target_name} uses backend {on_disk_be!r}, which does not match "
                        f"requested backend {eff_req_backend!r}"
                    )
            except Exception as exc:
                reason = str(exc)
                sub_rc = (
                    "no_matching_backend"
                    if (is_active_cfg and eff_req_backend and result.no_matching_backend)
                    else _classify_validation_sub_reason(reason)
                )
                failed_plan_records.append({
                    "config_file": cfg_path.name,
                    "managed_config": target_name,
                    "library_id": lib_id,
                    "reason": reason,
                    "sub_reason": sub_rc,
                })
                result.skipped_configs.append({
                    "config_file": cfg_path.name,
                    "reason": reason,
                    "sub_reason": sub_rc,
                })
                result.missing_weight_warnings.append(
                    _build_warning_entry(
                        reason_code="unsupported_config",
                        sub_reason=sub_rc,
                        technical_detail=reason,
                        model_id=verified_fam,
                        display_name=disp_name,
                        config_file=cfg_path.name,
                        pack_only=False,
                        message=f"{disp_name} ({cfg_path.name}): {reason}",
                    )
                )
                continue

            # R4-1: Verify on-disk library_id against pre-import library.json AND current-pass aggregates
            # before accepting or updating any aggregate entry!
            on_disk_lib_id = str(on_disk_doc.get("library_id") or "").strip()
            eff_lib_id = on_disk_lib_id if (reused_existing and on_disk_lib_id) else lib_id
            existing_agg_owner = lib_aggregates.get(eff_lib_id)
            agg_identity_conflict = (
                existing_agg_owner is not None
                and (
                    existing_agg_owner["model_id"] != verified_fam
                    or existing_agg_owner["file_identity"] != file_identity
                )
            )
            if agg_identity_conflict or not _is_library_id_compatible_for_identity(
                eff_lib_id,
                verified_fam,
                file_identity,
                pre_import_models_map=pre_import_models_map,
                pass_lib_owner=pass_lib_owner,
            ):
                reason = (
                    f"library_id {eff_lib_id!r} on {target_name} conflicts with an existing weight record "
                    "in library.json"
                )
                failed_plan_records.append({
                    "config_file": cfg_path.name,
                    "managed_config": target_name,
                    "library_id": eff_lib_id,
                    "reason": reason,
                    "sub_reason": "schema_invalid",
                })
                result.skipped_configs.append({
                    "config_file": cfg_path.name,
                    "reason": reason,
                    "sub_reason": "schema_invalid",
                })
                result.missing_weight_warnings.append(
                    _build_warning_entry(
                        reason_code="unsupported_config",
                        sub_reason="schema_invalid",
                        technical_detail=reason,
                        model_id=verified_fam,
                        display_name=disp_name,
                        config_file=cfg_path.name,
                        pack_only=False,
                        message=f"{disp_name} ({cfg_path.name}): {reason}",
                    )
                )
                continue
            handled_managed_configs.add(target_name)

            # R2-1: Aggregate effective-command companion_files across ALL live presets sharing eff_lib_id
            # so library.json is order-independent (A->B == B->A) and never drops another live preset's companions!
            agg = lib_aggregates.get(eff_lib_id)
            if agg is None:
                lib_aggregates[eff_lib_id] = {
                    "lib_id": eff_lib_id,
                    "model_id": verified_fam,
                    "model_path": weight_path,
                    "fmt": inspected_fmt,
                    "import_root": import_root,
                    "model_identity": model_identity,
                    "shards": shards_list,
                    "shard_group": shard_group_dict,
                    "display_name": disp_name,
                    "file_identity": file_identity,
                    "companions": list(eff_lib_companions),
                }
            else:
                agg["companions"].extend(eff_lib_companions)

            linked_info: Dict[str, Any] = {
                "model_id": verified_fam,
                "display_name": disp_name,
                "config_file": cfg_path.name,
                "managed_config": target_name,
                "library_id": eff_lib_id,
                "model_path": str(weight_path.resolve()),
                "format": inspected_fmt,
                "quant": str(on_disk_doc.get("quant") or safe_quant or ""),
                "companions": advertised_companions,
            }
            result.linked_models.append(linked_info)
            if first_linked_entry is None:
                first_linked_entry = linked_info
            if is_active_cfg:
                active_linked_entry = linked_info

        # Also include companions from any OTHER live managed configs on disk sharing the same library_id.
        if lib_aggregates and paths.managed_configs_dir.is_dir() and not paths.managed_configs_dir.is_symlink():
            try:
                for extra_mc in sorted(paths.managed_configs_dir.glob("*.json"), key=lambda p: p.name.lower()):
                    if extra_mc.name in handled_managed_configs or extra_mc.is_symlink() or not extra_mc.is_file():
                        continue
                    try:
                        extra_doc = config_store.read_config(extra_mc, strict_scope=True).config
                    except Exception:
                        continue
                    extra_lid = str(extra_doc.get("library_id") or "").strip()
                    agg_extra = lib_aggregates.get(extra_lid)
                    if agg_extra is None:
                        continue
                    if _config_file_identity(extra_doc) != agg_extra["file_identity"]:
                        continue
                    try:
                        _ex_map, ex_lib_comps = _extract_on_disk_companions(
                            extra_doc,
                            import_root=agg_extra["import_root"],
                            require_existing=True,
                        )
                        agg_extra["companions"].extend(ex_lib_comps)
                    except Exception:
                        continue
            except OSError:
                pass

        failed_rev_lib_ids: Set[str] = set()
        for eff_lib_id in sorted(lib_aggregates.keys()):
            agg = lib_aggregates[eff_lib_id]
            lib_entry = _build_library_entry(
                lib_id=agg["lib_id"],
                model_id=agg["model_id"],
                model_path=agg["model_path"],
                fmt=agg["fmt"],
                import_root=agg["import_root"],
                model_identity=agg["model_identity"],
                shards=agg["shards"],
                shard_group=agg["shard_group"],
                library_companions=agg["companions"],
                display_name=agg["display_name"],
                file_identity=agg["file_identity"],
            )
            existing_lib = models_map.get(eff_lib_id)
            if not isinstance(existing_lib, Mapping):
                models_map[eff_lib_id] = lib_entry
                lib_dirty = True
            else:
                # R5-1: Preserve manager-built metadata (verified_revisions, approved_revisions_checked,
                # custom display name, gguf_file_pointer, per-file hashes, etc.) when refreshing the
                # rightful owner record, avoid spurious rewrites when unchanged, NEVER overwrite the
                # trusted weight baseline on revision mismatch, and require explicit reconciliation
                # across subsequent retries until original hashes are reverified or a new approval lands!
                rev_fits, rev_detail = _check_existing_revision_fit(existing_lib, lib_entry)
                if not rev_fits:
                    failed_rev_lib_ids.add(eff_lib_id)
                    flagged_lib = copy.deepcopy(dict(existing_lib))
                    flagged_lib["revision_reconciliation_required"] = True
                    if flagged_lib != dict(existing_lib):
                        models_map[eff_lib_id] = flagged_lib
                        lib_dirty = True
                    failed_plan_records.append({
                        "config_file": "",
                        "managed_config": "",
                        "library_id": eff_lib_id,
                        "reason": rev_detail,
                        "sub_reason": "revision_reconciliation_required",
                    })
                    result.missing_weight_warnings.append(
                        _build_warning_entry(
                            reason_code="unsupported_config",
                            sub_reason="revision_reconciliation_required",
                            technical_detail=rev_detail,
                            model_id=agg["model_id"],
                            display_name=str(existing_lib.get("name") or agg["display_name"]),
                            config_file="",
                            pack_only=False,
                            message=f"{existing_lib.get('name') or agg['display_name']}: {rev_detail}",
                        )
                    )
                elif bool(existing_lib.get("revision_reconciliation_required")):
                    # Original hashes were reverified (or newly approved); clear the binding flag cleanly.
                    if _library_entry_inventory_equal(existing_lib, lib_entry):
                        cleared_lib = copy.deepcopy(dict(existing_lib))
                    else:
                        cleared_lib = _merge_library_entry_refresh(existing_lib, lib_entry)
                    cleared_lib.pop("revision_reconciliation_required", None)
                    if cleared_lib != dict(existing_lib):
                        models_map[eff_lib_id] = cleared_lib
                        lib_dirty = True
                elif not _library_entry_inventory_equal(existing_lib, lib_entry):
                    merged_lib = _merge_library_entry_refresh(existing_lib, lib_entry)
                    if merged_lib != dict(existing_lib):
                        models_map[eff_lib_id] = merged_lib
                        lib_dirty = True

        if lib_dirty:
            lib_doc["schema"] = LIBRARY_SCHEMA_VERSION
            lib_doc["updated_at"] = _utc_now_iso()
            _write_private_json(paths.library_file, lib_doc)

        # NEVER silently fall back to a different model family or backend when active selection failed/retired (P1-1)!
        if active_linked_entry is not None and active_linked_entry.get("library_id") in failed_rev_lib_ids:
            active_linked_entry = None
        if first_linked_entry is not None and first_linked_entry.get("library_id") in failed_rev_lib_ids:
            first_linked_entry = next(
                (lk for lk in result.linked_models if lk.get("library_id") not in failed_rev_lib_ids),
                None,
            )
        if active_requested:
            if active_linked_entry is not None and not result.no_matching_backend:
                chosen_active: Optional[Dict[str, Any]] = active_linked_entry
            else:
                chosen_active = None
                if not result.active_is_retired and not result.no_matching_backend:
                    result.active_config_failed = True
        else:
            chosen_active = None if (result.active_is_retired or result.no_matching_backend) else first_linked_entry

        chosen_eff_backend: Optional[str] = None
        if chosen_active is not None and (eff_req_backend or pre_blk_active is not None):
            # P1-1: Verify the final saved managed config's effective backend matches the carried/requested
            # backend BEFORE selecting it or clearing blocked_selection.json!
            try:
                chosen_cfg_path = paths.managed_configs_dir / str(chosen_active["managed_config"])
                chosen_doc = config_store.read_config(chosen_cfg_path, strict_scope=True).config
                chosen_eff_backend = _effective_config_backend(chosen_doc)
                if eff_req_backend and chosen_eff_backend != eff_req_backend:
                    chosen_active = None
                    result.no_matching_backend = True
            except Exception:
                chosen_active = None
                result.active_config_failed = True

        is_deferred_block_override = deferred_block_override_early
        if chosen_active is not None:
            result.active_model_id = str(chosen_active["model_id"])
            result.active_config_file = str(chosen_active["managed_config"])
            chosen_src_p = (
                (root / str(chosen_active["config_file"]))
                if chosen_active.get("config_file")
                else active_cfg_resolved
            )
            if pre_blk_active is not None and not _is_repair_of_blocked_selection(
                pre_blk_active,
                root=root,
                chosen_src_path=chosen_src_p,
                chosen_backend=chosen_eff_backend,
            ):
                # P1-1: Unrelated override B while refused selection A is still active: keep A refused
                # and leave selected_model.json untouched until verified loaded readiness commits B!
                is_deferred_block_override = True
            else:
                sel_file = paths.config_dir / "selected_model.json"
                if sel_file.is_symlink():
                    raise config_store.ConfigStoreError(f"selected_model.json cannot be a symlink: {sel_file}")
                if not sel_file.exists() or active_linked_entry is not None:
                    sel_payload = {
                        "schema": 1,
                        "model_id": result.active_model_id,
                        "config_file": result.active_config_file,
                        "quant_id": str(chosen_active.get("quant") or ""),
                    }
                    _write_private_json(sel_file, sel_payload)
                    result.selected_written = True

                # P1-1: Verify the persisted selected_model.json points to the exact resolved config/identity!
                sel_check = _safe_read_json_dict(sel_file, max_bytes=MAX_LEGACY_CONFIG_BYTES)
                if (
                    not isinstance(sel_check, Mapping)
                    or (
                        active_linked_entry is not None
                        and (
                            str(sel_check.get("config_file") or "") != result.active_config_file
                            or registry.normalize_model_key(str(sel_check.get("model_id") or "")) != result.active_model_id
                        )
                    )
                ):
                    result.active_config_failed = True
                    result.active_model_id = None
                    result.active_config_file = None
                else:
                    clear_blocked_selection(paths)
        else:
            # P1-1: Persist a blocked-selection record whenever retirement, no-matching-backend, or
            # a failed/missing active config refused selection so subsequent ordinary launches NEVER
            # silently fall through to an older managed preset (preserving any pre-existing refusal
            # untouched when an unrelated override attempt itself fails).
            if not is_deferred_block_override:
                if result.active_is_retired:
                    ret_name = result.active_retired_name or result.active_retired_id or "active model"
                    _write_blocked_selection(
                        paths,
                        reason="active_retired",
                        message=(
                            f"Active legacy model {ret_name!r} is retired in MayaEngine v2.0.0; "
                            "refusing to silently launch a different model family "
                            "(pass --model <id> to select another linked model, --allow-empty for standby UI, "
                            "or roll back to v1.2.48)."
                        ),
                        source_root=root,
                        active_config=persisted_active_config_val,
                        retired_id=result.active_retired_id,
                        retired_name=result.active_retired_name,
                    )
                elif result.no_matching_backend:
                    be_label = eff_req_backend or requested_backend or "requested"
                    _write_blocked_selection(
                        paths,
                        reason="no_matching_backend",
                        message=(
                            f"No legacy v1.2.x config matched requested backend {be_label!r}; "
                            "refusing to silently launch a preset configured for another backend."
                        ),
                        source_root=root,
                        active_config=persisted_active_config_val,
                        backend=eff_req_backend,
                    )
                elif result.active_config_failed:
                    _write_blocked_selection(
                        paths,
                        reason="active_config_failed",
                        message=active_exl3_error or (
                            "Active legacy configuration could not be linked; refusing to silently fall back "
                            "to another managed model (repair the config, pass --model <id>, or use --allow-empty)."
                        ),
                        source_root=root,
                        active_config=persisted_active_config_val,
                    )

        # Persist one-off upgrade notice ONLY when legacy evidence exists, version is eligible (2.0.0),
        # and no notice file exists yet (P1-3).
        notice_p = upgrade_notice_path(paths)
        result.notice_path = notice_p
        if notice_p.is_symlink():
            raise config_store.ConfigStoreError(f"upgrade notice file cannot be a symlink: {notice_p}")
        if (
            result.detected_legacy
            and is_upgrade_notice_version_eligible(eff_version)
            and not notice_p.exists()
        ):
            notice_payload = _build_notice_payload(
                detected_retired=result.detected_retired,
                linked_models=result.linked_models,
                missing_weight_warnings=result.missing_weight_warnings,
                from_version="1.2.x",
                to_version=eff_version,
            )
            _write_private_json(notice_p, notice_payload)
            result.notice_created = True

        # P1-2: Reconcile EVERY planned entry (including carried-forward prior obligations) before marking complete!
        # Require an affirmative, non-empty reconciled plan AND a resolved requested selection before completion;
        # NEVER mark an empty plan (plan=[], linked_count=0) or a retired/mismatched/failed active request 'complete'!
        active_cfg_base = Path(persisted_active_config_val).name if persisted_active_config_val else ""
        active_cfg_base_key = _norm_config_key(active_cfg_base)
        if result.active_config_failed:
            if not any(
                active_cfg_base_key and _norm_config_key(str(r.get("config_file") or "")) == active_cfg_base_key
                for r in failed_plan_records
            ):
                failed_plan_records.append({
                    "config_file": active_cfg_base,
                    "managed_config": "",
                    "library_id": "",
                    "reason": (
                        f"recorded active legacy config {active_cfg_base!r} is missing on disk"
                        if eff_sel_status == "explicit_missing"
                        else "active legacy configuration could not be linked"
                    ),
                    "sub_reason": ("explicit_missing" if eff_sel_status == "explicit_missing" else "active_config_failed"),
                })
        if result.active_is_retired:
            ret_name = result.active_retired_name or result.active_retired_id or "active model"
            failed_plan_records.append({
                "config_file": active_cfg_base,
                "managed_config": "",
                "library_id": "",
                "reason": f"active legacy model {ret_name!r} is retired in MayaEngine v2.0.0",
                "sub_reason": "retired_model",
            })
        if result.no_matching_backend:
            be_label = eff_req_backend or requested_backend or "requested"
            failed_plan_records.append({
                "config_file": active_cfg_base,
                "managed_config": "",
                "library_id": "",
                "reason": f"no legacy config matched requested backend {be_label!r}",
                "sub_reason": "no_matching_backend",
            })
        if not durable_plan_records or not result.linked_models:
            if not failed_plan_records:
                failed_plan_records.append({
                    "config_file": active_cfg_base,
                    "managed_config": "",
                    "library_id": "",
                    "reason": (
                        "prior planned targets could not be reconciled"
                        if prior_plan_obligations
                        else "no supported legacy models were linked; empty plan cannot be marked complete"
                    ),
                    "sub_reason": ("missing_source" if prior_plan_obligations else "empty_plan"),
                })

        linked_by_plan_key: Dict[Tuple[str, str], Dict[str, Any]] = {
            (_norm_config_key(str(lk["config_file"])), str(lk["managed_config"])): lk
            for lk in result.linked_models
        }
        unreconciled_records: List[Dict[str, Any]] = []
        for plan_rec in durable_plan_records:
            p_cfg_f = str(plan_rec["config_file"])
            p_mc = str(plan_rec["managed_config"])
            p_lid = str(plan_rec["library_id"]).strip()
            p_fid = tuple(str(x) for x in (plan_rec.get("file_identity") or ()))
            matched_linked = linked_by_plan_key.get((_norm_config_key(p_cfg_f), p_mc))
            if matched_linked is None:
                unreconciled_records.append({
                    "config_file": p_cfg_f,
                    "managed_config": p_mc,
                    "library_id": p_lid,
                    "reason": "planned target was skipped or failed validation",
                })
                continue
            mc_p = paths.managed_configs_dir / p_mc
            try:
                mc_doc = config_store.read_config(mc_p, strict_scope=True).config
                mc_lid = str(mc_doc.get("library_id") or "").strip()
                mc_fid = _config_file_identity(mc_doc)
                lib_rec = models_map.get(mc_lid) if mc_lid else None
                if (
                    not mc_lid
                    or mc_lid != p_lid
                    or mc_fid != p_fid
                    or not isinstance(lib_rec, Mapping)
                    or _library_entry_file_identity(lib_rec) != p_fid
                ):
                    unreconciled_records.append({
                        "config_file": p_cfg_f,
                        "managed_config": p_mc,
                        "library_id": p_lid,
                        "on_disk_library_id": mc_lid,
                        "reason": "planned target, library_id, or file_identity disagreed with disk/library.json",
                    })
            except Exception as exc:
                unreconciled_records.append({
                    "config_file": p_cfg_f,
                    "managed_config": p_mc,
                    "library_id": p_lid,
                    "reason": f"failed to re-read planned target: {exc}",
                })

        can_complete = (
            not failed_plan_records
            and not unreconciled_records
            and bool(durable_plan_records)
            and len(result.linked_models) > 0
            and not result.active_is_retired
            and not result.no_matching_backend
            and not result.active_config_failed
            and (not active_requested or (chosen_active is not None and bool(result.active_config_file)))
        )
        if not is_deferred_block_override:
            if can_complete:
                _write_private_json(
                    marker_p,
                    {
                        "schema": UPGRADE_IMPORT_MARKER_SCHEMA,
                        "status": "complete",
                        "completed_at": _utc_now_iso(),
                        "version": _normalize_semver(eff_version) or "2.0.0",
                        "source_root": str(root.resolve()),
                        "repo_root": str(root.resolve()),
                        "active_config": persisted_active_config_val,
                        "requested_backend": eff_req_backend,
                        "imported_count": result.imported_count,
                        "linked_count": len(result.linked_models),
                        "plan": durable_plan_records,
                    },
                )
            else:
                terminal_fail = bool(failed_plan_records)
                _write_private_json(
                    marker_p,
                    {
                        "schema": UPGRADE_IMPORT_MARKER_SCHEMA,
                        "status": "failed" if terminal_fail else "in_progress",
                        "updated_at": _utc_now_iso(),
                        "version": _normalize_semver(eff_version) or "2.0.0",
                        "source_root": str(root.resolve()),
                        "repo_root": str(root.resolve()),
                        "active_config": persisted_active_config_val,
                        "requested_backend": eff_req_backend,
                        "imported_count": result.imported_count,
                        "linked_count": len(result.linked_models),
                        "plan": durable_plan_records,
                        "failed_targets": failed_plan_records,
                        "unreconciled_targets": unreconciled_records,
                        "detail": (
                            f"{len(failed_plan_records)} planned target(s) failed validation"
                            if terminal_fail
                            else f"{len(unreconciled_records)} planned target(s) did not reconcile on disk"
                        ),
                    },
                )

    return result


_LEGACY_ONLY_MAYA_PY_FLAGS: frozenset[str] = frozenset({
    "-h",
    "--help",
    "--inspect",
    "--bench",
    "--export-bench",
    "--report",
    "--rebuild",
    "--repack",
    "--calibrate",
    "--speed-calibration",
    "--check",
    "--import-model",
    "--download-model",
    "--setup",
})


def should_handoff_from_maya_py(
    raw_argv: Sequence[str],
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """Return True when ``maya.py`` should hand off to ``maya_app`` (default and post-update restarts)."""
    eff_env = os.environ if env is None else env
    explicit_engine: Optional[str] = None
    i = 0
    while i < len(raw_argv):
        tok = str(raw_argv[i])
        if tok == "--":
            break
        if tok == "--engine" and i + 1 < len(raw_argv):
            explicit_engine = str(raw_argv[i + 1]).strip().lower()
            i += 2
            continue
        if tok.startswith("--engine="):
            explicit_engine = tok.split("=", 1)[1].strip().lower()
            i += 1
            continue
        head = tok.split("=", 1)[0]
        if head in _LEGACY_ONLY_MAYA_PY_FLAGS:
            return False
        i += 1

    # A model selector with --yes is a new launch, not a v1 config restart.
    heads = {arg.partition("=")[0] for arg in raw_argv[:i]}
    if ("--yes" in heads and "--config" not in heads
            and heads & {"--model", "--model-dir", "--quant", "--cpu", "--plain", "--gui"}):
        return False
    if explicit_engine == "legacy":
        return False
    if explicit_engine in ("core", "maya-core"):
        return True
    if str(eff_env.get("MAYA_APP", "")).strip().lower() in ("0", "false", "no", "off"):
        return False
    return True


def serve_standby_ui_until_stopped(
    paths: MayaPaths,
    *,
    host: str,
    port: int,
    api_key: Optional[str] = None,
    maya_version_str: Optional[str] = None,
    block: bool = True,
    say_fn: Optional[Any] = None,
    warn_fn: Optional[Any] = None,
) -> int:
    """Start MayaHTTPServer in safe standby/lazy UI mode without executing any engine binary."""
    import signal
    import sys
    import time
    from . import serve as _maya_serve

    eff_ver = _current_app_version() if maya_version_str is None else maya_version_str
    _say = say_fn if callable(say_fn) else print
    _warn = warn_fn if callable(warn_fn) else (lambda msg: print(f"warning: {msg}", file=sys.stderr))
    paths.ensure_dirs()
    placeholder_engine = _maya_serve.EngineProcess(["maya-core"], auto_serve_flag=False, auto_restart=False)
    http_srv: Optional[Any] = None
    stop_flag = False
    prev_sigterm = None

    def _on_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True
        raise KeyboardInterrupt

    try:
        try:
            http_srv = _maya_serve.create_server(
                placeholder_engine,
                host=host,
                port=port,
                model_id="maya-core",
                enable_web_ui=True,
                api_key=api_key,
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                lazy_load=True,
                maya_version=eff_ver,
                require_control_session=True,
                production=True,
            )
        except OSError as exc:
            _warn(f"could not bind MayaEngine v{eff_ver} standby UI on {host}:{port}: {exc}")
            return 1
        if hasattr(signal, "SIGTERM"):
            try:
                prev_sigterm = signal.signal(signal.SIGTERM, _on_sig)
            except ValueError:
                prev_sigterm = None
        try:
            bound_host, bound_port = http_srv.start_background()
        except OSError as exc:
            _warn(f"could not bind MayaEngine v{eff_ver} standby UI on {host}:{port}: {exc}")
            return 1
        _say(f"  MayaEngine v{eff_ver} standby UI listening on http://{bound_host}:{bound_port}")
        sys.stdout.flush()
        if not block:
            return 0
        while not stop_flag:
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except ValueError:
                pass
        if http_srv is not None:
            try:
                http_srv.stop()
            except Exception:
                pass
        try:
            placeholder_engine.close()
        except Exception:
            pass
    return 0


def _is_port_occupied_error(err: Optional[str]) -> bool:
    low = str(err or "").lower()
    return ("port" in low) and any(k in low for k in ("occupied", "in use", "busy", "already", "strict"))


def _is_unsupported_bind_host_error(err: Optional[str]) -> bool:
    low = str(err or "").lower()
    return "unsupported launch bind host" in low or ("bind host" in low and "loopback" in low)


def _safe_run_launch(launch_mod: Any, **kwargs: Any) -> Any:
    """Invoke ``launch.run_launch`` catching expected startup exceptions cleanly after cleanup (P0-2)."""
    from . import serve as _maya_serve

    try:
        return launch_mod.run_launch(**kwargs)
    except (
        config_store.MCPConfigError,
        InstallError,
        registry.RegistryError,
        _maya_serve.EngineError,
        RuntimeError,
        TimeoutError,
        OSError,
        ValueError,
    ) as exc:
        return launch_mod.LaunchOutcome(
            ok=False,
            action="error",
            host=str(kwargs.get("host") or "127.0.0.1"),
            port=int(kwargs["port"]) if kwargs.get("port") is not None else 8080,
            error=str(exc),
        )


def run_maya_py_handoff(
    raw_argv: Sequence[str],
    *,
    repo_root: Path | str,
    paths: Optional[MayaPaths] = None,
    block: bool = True,
    say_fn: Optional[Any] = None,
    warn_fn: Optional[Any] = None,
) -> int:
    """Import legacy v1.2.x configs non-destructively and hand off ``maya.py`` cleanly to ``maya_app``."""
    import argparse
    import signal
    import sys
    import time
    from . import cli as _maya_cli
    from . import launch as _maya_launch
    from . import paths as _maya_paths

    app_ver = _current_app_version()
    _say = say_fn if callable(say_fn) else print
    _warn = warn_fn if callable(warn_fn) else (lambda msg: print(f"warning: {msg}", file=sys.stderr))
    root = Path(repo_root)

    hp = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    _maya_cli._add_setup_options(hp)
    hp.set_defaults(host=None, cpu=False, model_dir=None)
    hp.add_argument("--backend", default=None)
    hp.add_argument("--strict-port", dest="strict_port", action="store_true")
    hp.add_argument("--config", default=None)
    hp.add_argument("--data-dir", dest="data_dir", default=None)
    hp.add_argument("--headless", action="store_true")
    hp.add_argument("--no-probe", dest="no_probe", action="store_true")
    hp.add_argument("--allow-dry-run-index", dest="allow_dry_run_index", action="store_true")
    hp.add_argument("--allow-loopback", dest="allow_loopback", action="store_true")
    hp.add_argument("--index", dest="index_url", default=None)
    hp.add_argument("--from", dest="from_bundle", default=None)
    hp.add_argument("--engine", default=None)
    try:
        ns = hp.parse_args(list(raw_argv))
        eff_paths = paths if paths is not None else _maya_paths.resolve_paths(data_dir=ns.data_dir)
        eff_paths = _maya_cli._setup_preferences(ns, eff_paths)
    except SystemExit as exc:
        return int(exc.code or 0)
    except ValueError as exc:
        _warn(str(exc))
        return 2
    if ns.check:
        return _maya_cli._check_pc(eff_paths)
    if ns.context_tokens:
        ns.model_settings["ctx_max"] = ns.context_tokens
    norm_backend: Optional[str] = None
    allow_cpu = False
    if ns.backend:
        norm_backend = registry.normalize_backend(ns.backend) or str(ns.backend).strip().lower()
        if norm_backend == "cpu":
            allow_cpu = True

    # P1-2 + P1-1: When resuming an in_progress/failed migration plan or active blocked selection and
    # CLI did NOT explicitly pass --config/--backend, carry forward the persisted active_config and
    # requested_backend so unqualified retries never undo a refusal or fall back to another file!
    plan_active_override: Optional[str] = None
    eff_requested_backend: Optional[str] = norm_backend
    pending_other_root = False
    pre_blk_h = read_blocked_selection(eff_paths)
    pending_plan = read_in_progress_migration_plan(eff_paths)
    if isinstance(pending_plan, Mapping):
        plan_root_raw = str(pending_plan.get("source_root") or pending_plan.get("repo_root") or "").strip()
        same_root = True
        if plan_root_raw:
            try:
                same_root = Path(plan_root_raw).resolve() == root.resolve()
            except OSError:
                same_root = False
        if not same_root:
            pending_other_root = True
        elif ns.config is None:
            raw_pa = pending_plan.get("active_config")
            if isinstance(raw_pa, str) and raw_pa.strip():
                plan_active_override = raw_pa.strip()
            if eff_requested_backend is None:
                raw_pbe = pending_plan.get("requested_backend")
                if isinstance(raw_pbe, str) and raw_pbe.strip():
                    eff_requested_backend = raw_pbe.strip()
    if ns.config is None and not pending_other_root and isinstance(pre_blk_h, Mapping):
        blk_root_raw = str(pre_blk_h.get("source_root") or "").strip()
        blk_same_root = True
        if blk_root_raw:
            try:
                blk_same_root = Path(blk_root_raw).resolve() == root.resolve()
            except OSError:
                blk_same_root = False
        if blk_same_root:
            if plan_active_override is None:
                raw_ba = pre_blk_h.get("active_config")
                if isinstance(raw_ba, str) and raw_ba.strip():
                    plan_active_override = raw_ba.strip()
            if eff_requested_backend is None:
                raw_bbe = pre_blk_h.get("backend")
                if isinstance(raw_bbe, str) and raw_bbe.strip():
                    eff_requested_backend = raw_bbe.strip()

    # P1-1: Resolve the actual v1 selection ONCE (matching v1 mtime + backend filter convention) and
    # keep explicit no-match/backend-mismatch/missing states AND their target paths intact!
    active_sel = resolve_active_legacy_selection(
        root,
        explicit_config=(ns.config if ns.config is not None else plan_active_override),
        backend=eff_requested_backend,
    )
    active_cfg_path = (
        active_sel.path
        if (active_sel.status == "matched" and not pending_other_root)
        else None
    )
    import_active_arg: Optional[Union[Path, str]] = (
        active_sel.path
        if active_sel.path is not None
        else (ns.config if ns.config is not None else plan_active_override)
    )

    legacy_host: Optional[str] = None
    legacy_port: Optional[int] = None
    legacy_api_key: Optional[str] = None
    if active_cfg_path is not None:
        raw_legacy = _safe_read_json_dict(active_cfg_path, max_bytes=MAX_LEGACY_CONFIG_BYTES)
        if isinstance(raw_legacy, Mapping):
            srv_sec = raw_legacy.get("server") if isinstance(raw_legacy.get("server"), Mapping) else {}
            raw_h = raw_legacy.get("host") or srv_sec.get("host")
            if isinstance(raw_h, str) and raw_h.strip():
                legacy_host = raw_h.strip()
            raw_p = raw_legacy.get("port") if raw_legacy.get("port") is not None else srv_sec.get("port")
            if isinstance(raw_p, int) and not isinstance(raw_p, bool) and 1 <= raw_p <= 65535:
                legacy_port = int(raw_p)
            raw_k = raw_legacy.get("api_key") or srv_sec.get("api_key")
            if isinstance(raw_k, str) and raw_k.strip():
                legacy_api_key = raw_k.strip()

    eff_host = ns.host or legacy_host or "127.0.0.1"
    eff_port = int(ns.port) if ns.port is not None else (legacy_port if legacy_port is not None else 8080)
    eff_api_key = ns.api_key or legacy_api_key or None
    explicit_update_marker = os.environ.get("MAYA_POST_UPDATE", "").strip() == "1"
    is_post_update = bool(explicit_update_marker)
    # Honor preserved port strictly whenever explicitly provided, preserved from legacy config, or post-update.
    eff_strict_port = bool(ns.strict_port or ns.port is not None or legacy_port is not None or is_post_update)
    open_browser = not (ns.no_browser or ns.yes or is_post_update)
    production = not bool(ns.allow_dry_run_index)
    probe_binary = not bool(ns.no_probe)

    eff_gpus_override = list(ns.gpus) if ns.gpus else None

    # P0-2: Catch early lock/library/store failures before import_legacy_repo can escape unhandled!
    # Preserve bad files untouched and NEVER assume the same failed lock is writable for a warning file!
    try:
        imp = import_legacy_repo(
            root,
            eff_paths,
            active_config=import_active_arg,
            active_selection_status=active_sel.status,
            requested_backend=eff_requested_backend,
            post_update=bool(is_post_update or ns.yes),
            update_marker=explicit_update_marker,
            maya_version=app_ver,
        )
    except (InstallError, config_store.ConfigStoreError, registry.RegistryError, OSError) as exc:
        _warn(
            f"MayaEngine v{app_ver} legacy migration could not complete ({exc}); "
            "existing files were preserved untouched. Inspect or repair the affected state file and retry."
        )
        return 1
    if imp.linked_models:
        names = ", ".join(f"{m['display_name']} ({m['config_file']})" for m in imp.linked_models)
        _say(f"  Linked existing v1.2.x model(s) without re-downloading weights: {names}")
    for warn_item in imp.missing_weight_warnings:
        _warn(str(warn_item.get("message") or ""))

    def _safe_record_retry_warning(entry: Mapping[str, Any]) -> None:
        try:
            _record_operational_retry_warning(eff_paths, entry)
        except (InstallError, config_store.ConfigStoreError, OSError):
            pass

    if imp.active_is_retired:
        _warn(
            f"{imp.active_retired_name or imp.active_retired_id} is retired in MayaEngine v{app_ver}. "
            "Your existing v1.2.48 model weights and config files were not modified or deleted."
        )
        _say(f"  To keep using this model, roll back to {LEGACY_FALLBACK_TAG}:")
        _say(f"    {LEGACY_ROLLBACK_COMMAND}")
        _say(f"    {LEGACY_FALLBACK_RELEASE_URL}")
        _say(f"  Starting MayaEngine v{app_ver} UI in safe standby mode so your browser can show the notice ...")
        sys.stdout.flush()
        active_rel_err_ret = _maya_launch._inspect_active_release_error(eff_paths, production=production)
        if active_rel_err_ret is not None:
            _warn(
                f"Active installation record is unreadable or corrupt ({active_rel_err_ret}); "
                "existing file preserved untouched. Starting standby UI."
            )
            verified = None
        else:
            try:
                verified = _maya_launch.verify_active_installation(eff_paths, probe_binary=probe_binary, production=production)
            except (InstallError, config_store.ConfigStoreError, OSError) as exc:
                _warn(f"Active installation verification failed ({exc}); existing file preserved untouched.")
                verified = None
        if verified is not None:
            outcome = _safe_run_launch(
                _maya_launch,
                paths=eff_paths,
                host=eff_host,
                port=eff_port,
                strict_port=eff_strict_port,
                open_browser=open_browser,
                headless=True,
                production=production,
                probe_binary=probe_binary,
                allow_empty_start=True,
                api_key=eff_api_key,
                repo_root=root,
                force_lazy_standby=True,
                block=block,
            )
            if outcome.ok:
                return 0
            if eff_strict_port and _is_port_occupied_error(outcome.error):
                _warn(f"could not bind preserved port {eff_host}:{eff_port}: {outcome.error}")
                return 1
            if _is_unsupported_bind_host_error(outcome.error):
                _warn(str(outcome.error))
                return 1
        return serve_standby_ui_until_stopped(
            eff_paths,
            host=eff_host,
            port=eff_port,
            api_key=eff_api_key,
            maya_version_str=app_ver,
            block=block,
            say_fn=_say,
            warn_fn=_warn,
        )

    # P1-1: If no legacy config matched the requested backend, or the active config failed,
    # NEVER silently forward a config from another backend or family!
    if imp.no_matching_backend:
        if active_sel.status == "explicit_backend_mismatch":
            _warn(
                f"Legacy config ({active_sel.path.name if active_sel.path else ns.config}) uses backend "
                f"{active_sel.actual_backend!r}, which does not match requested backend {active_sel.requested_backend!r}. "
                "Refusing to launch mismatched backend; starting standby UI."
            )
        else:
            _warn(
                f"No legacy v1.2.x config matched requested backend {active_sel.requested_backend or norm_backend!r}. "
                "Refusing to silently launch a preset from another backend; starting standby UI."
            )
        return serve_standby_ui_until_stopped(
            eff_paths,
            host=eff_host,
            port=eff_port,
            api_key=eff_api_key,
            maya_version_str=app_ver,
            block=block,
            say_fn=_say,
            warn_fn=_warn,
        )

    if imp.active_config_failed:
        _warn(
            f"Active legacy config ({active_cfg_path.name if active_cfg_path else (ns.config or plan_active_override)}) "
            "could not be linked. Refusing to silently fall back to a different model family; starting standby UI."
        )
        return serve_standby_ui_until_stopped(
            eff_paths,
            host=eff_host,
            port=eff_port,
            api_key=eff_api_key,
            maya_version_str=app_ver,
            block=block,
            say_fn=_say,
            warn_fn=_warn,
        )

    standby_only = os.environ.get("MAYA_UPGRADE_STANDBY_ONLY", "").strip() == "1"
    if standby_only or (imp.detected_legacy and not imp.active_config_file and not ns.from_bundle and not ns.index_url):
        return serve_standby_ui_until_stopped(
            eff_paths,
            host=eff_host,
            port=eff_port,
            api_key=eff_api_key,
            maya_version_str=app_ver,
            block=block,
            say_fn=_say,
            warn_fn=_warn,
        )

    # P0-2: Guard active_release.json corruption BEFORE verify_active_installation / auto-bootstrap!
    active_rel_err = _maya_launch._inspect_active_release_error(eff_paths, production=production)
    if active_rel_err is not None:
        _warn(
            f"Active installation record is unreadable or corrupt ({active_rel_err}); "
            "existing file preserved untouched. Inspect or repair active_release.json before retrying."
        )
        return 1

    try:
        verified = _maya_launch.verify_active_installation(eff_paths, probe_binary=probe_binary, production=production)
    except (InstallError, config_store.ConfigStoreError, OSError) as exc:
        _warn(
            f"Active installation verification failed ({exc}); "
            "existing files were preserved untouched."
        )
        return 1

    if verified is not None:
        outcome = _safe_run_launch(
            _maya_launch,
            paths=eff_paths,
            host=eff_host,
            port=eff_port,
            strict_port=eff_strict_port,
            open_browser=open_browser,
            headless=True,
            config_file=imp.active_config_file,
            explicit_target_override=bool(ns.config),
            backend=norm_backend,
            gpus=eff_gpus_override,
            **({"model_settings": ns.model_settings} if ns.model_settings else {}),
            allow_cpu=allow_cpu,
            index_url=ns.index_url,
            from_bundle=Path(ns.from_bundle) if ns.from_bundle else None,
            production=production,
            allow_loopback_urls=bool(ns.allow_loopback),
            probe_binary=probe_binary,
            allow_empty_start=False,
            api_key=eff_api_key,
            repo_root=root,
            block=block,
        )
        # R3-2: Do NOT perform a blanket late clear after run_launch returns; scoped clearing
        # already happened at verified loaded readiness before blocking so newer warnings stay intact!
        if outcome.ok:
            return 0
        if eff_strict_port and _is_port_occupied_error(outcome.error):
            _warn(f"could not bind preserved port {eff_host}:{eff_port}: {outcome.error}")
            return 1
        if _is_unsupported_bind_host_error(outcome.error):
            _warn(str(outcome.error))
            return 1
        _warn(
            f"maya_app launch did not complete ({outcome.error}); "
            "run 'maya setup' or 'maya launch' to retry. Starting standby UI."
        )
        _safe_record_retry_warning(
            _build_warning_entry(
                reason_code="bootstrap_failed",
                model_id=imp.active_model_id or "",
                display_name=IN_SCOPE_DISPLAY_NAMES.get(imp.active_model_id or "", imp.active_model_id or "MayaEngine"),
                config_file=imp.active_config_file or "",
                pack_only=False,
                message=f"Automatic launch did not complete ({outcome.error}). Run 'maya setup' to retry.",
                params={"command": "maya setup"},
                technical_detail=str(outcome.error or ""),
            ),
        )
        return serve_standby_ui_until_stopped(
            eff_paths,
            host=eff_host,
            port=eff_port,
            api_key=eff_api_key,
            maya_version_str=app_ver,
            block=block,
            say_fn=_say,
            warn_fn=_warn,
        )

    dev_bin = _maya_cli.find_maya_core_binary(
        repo_root=root,
        data_dir=eff_paths.data_dir,
        env=os.environ,
    )
    if dev_bin is not None and imp.active_config_file:
        managed_cfg_path = eff_paths.managed_configs_dir / imp.active_config_file
        if managed_cfg_path.is_file() and not managed_cfg_path.is_symlink():
            try:
                dev_retry_seq = read_operational_retry_seq(eff_paths)
                loaded_cfg = config_store.read_config(managed_cfg_path, strict_scope=True)
                opts: Dict[str, Any] = {}
                config_store.apply_setup_settings(loaded_cfg.config, ns.model_settings)
                extra_args = _maya_cli._merge_saved_config_into_opts(opts, loaded_cfg.config)
                if norm_backend:
                    opts["backend"] = norm_backend
                if opts.get("backend") == "cpu":
                    opts.pop("gpus", None)
                    extra_args = _maya_cli._strip_gpu_flags(extra_args)
                elif eff_gpus_override is not None:
                    opts["gpus"] = list(eff_gpus_override)
                    extra_args = _maya_cli._strip_gpu_flags(extra_args)
                http_srv, engine, _hs, _spec = _maya_cli.create_unified_runtime_server(
                    core_path=dev_bin,
                    opts=opts,
                    paths=eff_paths,
                    host=eff_host,
                    port=eff_port,
                    extra_engine_args=extra_args,
                    parallel=max(1, int(opts.get("parallel", 1) or 1)),
                    auto_restart=False,
                    lazy_load=False,
                    api_key=eff_api_key,
                    maya_version=app_ver,
                    active_config_file=imp.active_config_file,
                    active_config_doc=loaded_cfg.config,
                    explicit_cli_context=ns.context_tokens,
                    repo_root=root,
                    production=False,
                )
                stop_flag = False
                prev_sigterm = None

                def _on_sig_dev(_signum: int, _frame: Any) -> None:
                    nonlocal stop_flag
                    stop_flag = True
                    raise KeyboardInterrupt

                try:
                    if hasattr(signal, "SIGTERM"):
                        try:
                            prev_sigterm = signal.signal(signal.SIGTERM, _on_sig_dev)
                        except ValueError:
                            prev_sigterm = None
                    bound_host, bound_port = http_srv.start_background()
                    # R3-2: Clear ONLY when verified engine health confirms the active model loaded!
                    dev_eng_health = engine.health() if hasattr(engine, "health") else {}
                    dev_sup = http_srv.supervisor.status() if hasattr(http_srv, "supervisor") else None
                    dev_loaded = bool(
                        isinstance(dev_eng_health, Mapping)
                        and dev_eng_health.get("running")
                        and getattr(dev_sup, "loaded", False)
                    )
                    if dev_loaded:
                        clear_operational_retry_warnings(
                            eff_paths,
                            recovered_model_id=imp.active_model_id,
                            recovered_config_file=imp.active_config_file,
                            model_loaded=True,
                            max_seq=dev_retry_seq,
                        )
                        if bool(ns.config) and (
                            read_blocked_selection(eff_paths) is not None
                            or read_in_progress_migration_plan(eff_paths) is not None
                        ):
                            reconcile_explicit_selection_override(
                                eff_paths,
                                model_id=(imp.active_model_id or str(loaded_cfg.config.get("model_id") or "")),
                                config_file=imp.active_config_file,
                                quant_id=str(loaded_cfg.config.get("quant") or ""),
                            )
                    _say(f"  MayaEngine v{app_ver} serving {imp.active_model_id} on http://{bound_host}:{bound_port}")
                    sys.stdout.flush()
                    if not block:
                        return 0
                    while not stop_flag:
                        time.sleep(0.25)
                except KeyboardInterrupt:
                    pass
                finally:
                    if prev_sigterm is not None:
                        try:
                            signal.signal(signal.SIGTERM, prev_sigterm)
                        except ValueError:
                            pass
                    try:
                        http_srv.stop()
                    except Exception:
                        pass
                    try:
                        engine.close()
                    except Exception:
                        pass
                return 0
            except OSError as exc:
                if eff_strict_port:
                    _warn(f"could not bind preserved port {eff_host}:{eff_port}: {exc}")
                    return 1
                _warn(f"could not start imported model with local maya-core binary ({exc}); falling back to standby UI.")
                _safe_record_retry_warning(
                    _build_warning_entry(
                        reason_code="bootstrap_failed",
                        model_id=imp.active_model_id or "",
                        display_name=IN_SCOPE_DISPLAY_NAMES.get(imp.active_model_id or "", imp.active_model_id or "MayaEngine"),
                        config_file=imp.active_config_file or "",
                        pack_only=False,
                        message=f"Could not start imported model ({exc}). Run 'maya launch' to retry.",
                        params={"command": "maya launch"},
                        technical_detail=str(exc),
                    ),
                )
            except Exception as exc:
                _warn(f"could not start imported model with local maya-core binary ({exc}); falling back to standby UI.")
                _safe_record_retry_warning(
                    _build_warning_entry(
                        reason_code="bootstrap_failed",
                        model_id=imp.active_model_id or "",
                        display_name=IN_SCOPE_DISPLAY_NAMES.get(imp.active_model_id or "", imp.active_model_id or "MayaEngine"),
                        config_file=imp.active_config_file or "",
                        pack_only=False,
                        message=f"Could not start imported model ({exc}). Run 'maya launch' to retry.",
                        params={"command": "maya launch"},
                        technical_detail=str(exc),
                    ),
                )

    # P0-2: Normal v1.2.48 -> v2.0.0 upgrade with verified supported local weights and no installed
    # maya-core runtime yet MUST invoke the normal authenticated maya_app bootstrap/install path
    # automatically (unless explicit MAYA_UPGRADE_STANDBY_ONLY=1 is set or no weights were linked).
    can_auto_bootstrap = (not standby_only) and bool(
        imp.active_config_file or ns.from_bundle or ns.index_url
    )
    if can_auto_bootstrap:
        _say(f"  Installing MayaEngine v{app_ver} runtime and matching GPU backend pack ...")
        sys.stdout.flush()
        outcome = _safe_run_launch(
            _maya_launch,
            paths=eff_paths,
            host=eff_host,
            port=eff_port,
            strict_port=eff_strict_port,
            open_browser=open_browser,
            headless=True,
            config_file=imp.active_config_file,
            explicit_target_override=bool(ns.config),
            backend=norm_backend,
            gpus=eff_gpus_override,
            **({"model_settings": ns.model_settings} if ns.model_settings else {}),
            allow_cpu=allow_cpu,
            index_url=ns.index_url,
            from_bundle=Path(ns.from_bundle) if ns.from_bundle else None,
            production=production,
            allow_loopback_urls=bool(ns.allow_loopback),
            probe_binary=probe_binary,
            allow_empty_start=False,
            api_key=eff_api_key,
            repo_root=root,
            block=block,
        )
        # R3-2: Do NOT perform a blanket late clear after run_launch returns!
        if outcome.ok:
            return 0
        if eff_strict_port and _is_port_occupied_error(outcome.error):
            _warn(f"could not bind preserved port {eff_host}:{eff_port}: {outcome.error}")
            return 1
        if _is_unsupported_bind_host_error(outcome.error):
            _warn(str(outcome.error))
            return 1
        _warn(
            f"MayaEngine v{app_ver} automatic runtime bootstrap failed ({outcome.error}). "
            "Retry with 'maya setup' or 'maya launch'. Starting standby UI so you can review the upgrade notice."
        )
        _safe_record_retry_warning(
            _build_warning_entry(
                reason_code="bootstrap_failed",
                model_id=imp.active_model_id or "",
                display_name=IN_SCOPE_DISPLAY_NAMES.get(imp.active_model_id or "", imp.active_model_id or "MayaEngine"),
                config_file=imp.active_config_file or "",
                pack_only=False,
                message=f"Automatic runtime bootstrap failed ({outcome.error}). Run 'maya setup' to retry.",
                params={"command": "maya setup"},
                technical_detail=str(outcome.error or ""),
            ),
        )

    return serve_standby_ui_until_stopped(
        eff_paths,
        host=eff_host,
        port=eff_port,
        api_key=eff_api_key,
        maya_version_str=app_ver,
        block=block,
        say_fn=_say,
        warn_fn=_warn,
    )


__all__ = [
    "ActiveLegacySelection",
    "BLOCKED_SELECTION_FILENAME",
    "IN_SCOPE_DISPLAY_NAMES",
    "LEGACY_FALLBACK_RELEASE_URL",
    "LEGACY_FALLBACK_TAG",
    "LEGACY_ROLLBACK_COMMAND",
    "LegacyImportResult",
    "QWEN4_MISSING_FINAL_SHARD_COPY",
    "RETIRED_MODELS_INFO",
    "RETIRED_MODEL_DISPLAY_NAMES",
    "UPGRADE_IMPORT_MARKER_FILENAME",
    "UPGRADE_IMPORT_MARKER_SCHEMA",
    "UPGRADE_NOTICE_FILENAME",
    "UPGRADE_NOTICE_SCHEMA",
    "UPGRADE_OPERATIONAL_RETRY_FILENAME",
    "UPGRADE_REPO_MARKER_FILENAME",
    "blocked_selection_path",
    "clear_blocked_selection",
    "clear_operational_retry_warnings",
    "discover_legacy_configs",
    "dismiss_upgrade_notice",
    "has_prior_v2_state",
    "import_legacy_repo",
    "is_upgrade_notice_version_eligible",
    "load_upgrade_notice",
    "read_blocked_selection",
    "read_in_progress_migration_plan",
    "read_operational_retry_seq",
    "resolve_active_legacy_config",
    "resolve_active_legacy_selection",
    "run_maya_py_handoff",
    "serve_standby_ui_until_stopped",
    "should_handoff_from_maya_py",
    "upgrade_import_marker_path",
    "upgrade_notice_path",
    "upgrade_operational_retry_path",
]
