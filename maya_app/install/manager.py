# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
"""Atomic versioned installer, module verifier, rollback, model import, and offline bundle manager.

Install layout under ``<data>``:
- ``<data>/core/<ver>/`` with atomic active pointer ``<data>/core/current.json``
- ``<data>/modules/<id>/<ver>/`` with atomic active pointer ``<data>/modules/<id>/current.json``
- ``<data>/library.json`` for imported local ``--model-dir`` folders
- ``<data>/downloads/`` for resumable ``.part`` downloads and staging
"""

from __future__ import annotations

import base64
import collections
import datetime as _dt
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import zipfile
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from .crypto import (
    HashMismatchError,
    PublicKeyInput,
    SignatureError,
    active_ed25519_backend,
    canonical_json_bytes,
    normalize_sha256,
    sha256_bytes,
    sha256_file,
    strict_json_loads,
    verify_index_signature,
    verify_index_signature_with_backend,
    verify_sha256_file,
)
from .downloader import (
    DownloadCancelController,
    DownloadConfig,
    DownloadResult,
    SleepFn,
    download_file,
    fetch_json,
)
from . import release_index as _ri
from . import repo_identity as _repo_id
from ..runtime_parity import utf8_subprocess_env, verify_github_release_index

POINTER_SCHEMA_VERSION = 1
ACTIVE_RELEASE_SCHEMA_VERSION = 2
LIBRARY_SCHEMA_VERSION = 1
BUNDLE_SCHEMA_VERSION = 1
MANIFEST_SCHEMA_VERSION = 1
MANIFEST_MAX_BYTES = 1024 * 1024
INVENTORY_FILENAME = ".maya_inventory.json"

# N08: Single centralized transaction / receipt / purge naming shared by manager and uninstallers.
PENDING_COMMIT_FILENAME = ".pending_commit.json"
ACTIVATION_RECEIPT_FILENAME = "activation_receipt.json"
PREPARED_ACTIVATION_RECEIPT_FILENAME = ".prepared_activation_receipt.json"
TXN_PURGE_EXACT_NAMES: Tuple[str, ...] = (
    PENDING_COMMIT_FILENAME,
    PREPARED_ACTIVATION_RECEIPT_FILENAME,
    ACTIVATION_RECEIPT_FILENAME,
)
TXN_PURGE_TMP_GLOBS: Tuple[str, ...] = (
    ".pending_commit.json.tmp.*",
    "..pending_commit.json.tmp.*",
    ".prepared_activation_receipt.json.tmp.*",
    "..prepared_activation_receipt.json.tmp.*",
    ".activation_receipt.json.tmp.*",
    "activation_receipt.json.tmp.*",
)

_MODULE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
_GGUF_SHARD_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.(?:gguf|gguf_file)$",
    re.IGNORECASE,
)


def hub_to_local_gguf_name(hub_relpath: str) -> str:
    """Convert a Hub ``.gguf_file`` path to its local ``.gguf`` filename (Maya-XS-8GB / MTP)."""
    base = Path(str(hub_relpath).replace("\\", "/")).name
    if base.lower().endswith(".gguf_file"):
        return base[: -len(".gguf_file")] + ".gguf"
    return base


def load_hy4_catalog(catalog_path: Union[str, os.PathLike[str]]) -> Dict[str, Any]:
    """Load and validate a Hy4 / Hy4.1 catalog (``tools/hy4/download_41.json``)."""
    path = Path(catalog_path)
    data = _read_json_file(path, what="Hy4 catalog")
    if not isinstance(data, dict) or not isinstance(data.get("quants"), dict):
        raise InstallError(f"invalid Hy4 catalog {path}: missing 'quants' table")
    return data


def resolve_hy4_quant(
    catalog: Mapping[str, Any],
    quant_name: str,
    *,
    layout: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve a Hy4 / Hy4.1 quant (plus optional ``8gb`` layout, shared Q6_K DFly2.1, and 256K guidance)."""
    quants = catalog.get("quants")
    if not isinstance(quants, Mapping) or quant_name not in quants:
        raise InstallError(f"unknown Hy4 quant {quant_name!r} in catalog")
    qentry = quants[quant_name]
    if not isinstance(qentry, Mapping):
        raise InstallError(f"malformed quant entry for {quant_name!r}")

    source_entry: Mapping[str, Any] = qentry
    if layout:
        layouts = qentry.get("layouts")
        if not isinstance(layouts, Mapping) or layout not in layouts:
            raise InstallError(f"layout {layout!r} not found for Hy4 quant {quant_name!r}")
        source_entry = layouts[layout]

    raw_files = source_entry.get("files")
    if not isinstance(raw_files, Mapping):
        raise InstallError(f"quant {quant_name!r} missing 'files' map")

    resolved_files: List[Dict[str, Any]] = []
    for hub_path, meta in raw_files.items():
        size = int(meta[0]) if isinstance(meta, (list, tuple)) and len(meta) >= 1 else 0
        sha = str(meta[1]) if isinstance(meta, (list, tuple)) and len(meta) >= 2 else ""
        resolved_files.append({
            "hub_path": str(hub_path),
            "local_name": hub_to_local_gguf_name(str(hub_path)),
            "is_hub_gguf_file": str(hub_path).lower().endswith(".gguf_file"),
            "size": size,
            "sha256": sha,
        })

    # Shared Q6_K DFly2.1 drafter (Hy4.1) falls back to per-quant drafter (Hy4).
    drafter_info: Optional[Dict[str, Any]] = None
    top_drafter = catalog.get("drafter")
    if isinstance(top_drafter, Mapping) and top_drafter.get("shared"):
        dfiles = top_drafter.get("files") if isinstance(top_drafter.get("files"), Mapping) else {}
        drafter_info = {
            "shared": True,
            "family": str(top_drafter.get("family", "dfly2.1")),
            "quant_type": str(top_drafter.get("quant_type", "Q6_K")),
            "files": [
                {
                    "hub_path": str(hp),
                    "local_name": hub_to_local_gguf_name(str(hp)),
                    "size": int(m[0]) if isinstance(m, (list, tuple)) and len(m) >= 1 else 0,
                    "sha256": str(m[1]) if isinstance(m, (list, tuple)) and len(m) >= 2 else "",
                }
                for hp, m in dfiles.items()
            ],
        }
    elif isinstance(qentry.get("drafter"), Mapping):
        drafter_info = {
            "shared": False,
            "family": "dfly2",
            "quant_type": "per-quant",
            "files": [
                {
                    "hub_path": str(hp),
                    "local_name": hub_to_local_gguf_name(str(hp)),
                    "size": int(m[0]) if isinstance(m, (list, tuple)) and len(m) >= 1 else 0,
                    "sha256": str(m[1]) if isinstance(m, (list, tuple)) and len(m) >= 2 else "",
                }
                for hp, m in qentry["drafter"].items()
            ],
        }

    return {
        "name": str(catalog.get("name", "Hy4")),
        "repo": str(catalog.get("repo", "")),
        "quant": quant_name,
        "layout": layout,
        "files": resolved_files,
        "drafter": drafter_info,
        "plan": dict(source_entry.get("plan") or qentry.get("plan") or {}),
        "context_guidance": dict(catalog.get("context_guidance") or {}),
    }

_COMPANION_FILENAMES = frozenset({
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "processor_config.json",
    "preprocessor_config.json",
    "model.safetensors.index.json",
    "params.json",
    "tekken.json",
})


class InstallError(Exception):
    """Base error for Maya Fast Installer operations."""


class InstallIndexError(InstallError):
    """Raised when index.json is missing required entries or malformed."""


class ModuleCheckError(InstallError):
    """Raised when post-install ``--module-check`` verification fails."""


class RollbackError(InstallError):
    """Raised when rollback cannot locate or validate a previous version."""


class ModelImportError(InstallError):
    """Raised when ``--model-dir`` cannot be scanned or has no recognized model files."""


class BundleError(InstallError):
    """Raised when creating or installing from an offline bundle fails."""


class PendingTransactionError(InstallError):
    """Raised by non-mutating inspection when a pending installation/rollback transaction is present (N14)."""


ModuleCheckHook = Callable[[str, str, str, Path], Optional[bool]]


@dataclass(frozen=True)
class InstallResult:
    """Result of an atomic core or module installation."""

    kind: str
    item_id: str
    version: str
    install_dir: Path
    current_json: Path
    sha256: str
    previous_version: Optional[str]
    source: str
    download_result: Optional[DownloadResult] = None


@dataclass(frozen=True)
class RollbackResult:
    """Result of rolling back core or a module to a previous verified version."""

    kind: str
    item_id: str
    rolled_back_from: str
    active_version: str
    install_dir: Path
    current_json: Path


@dataclass(frozen=True)
class BundleInstallResult:
    """Result of an offline ``setup --from <zip>`` bundle installation."""

    bundle_path: Path
    core: Optional[InstallResult] = None
    packs: Tuple[InstallResult, ...] = ()
    modules: Tuple[InstallResult, ...] = ()
    release_version: Optional[str] = None
    activation_receipt: Optional[Dict[str, Any]] = None
    ed25519_backend: Optional[str] = None
    probe_results: Optional[Dict[str, Any]] = None
    builtin_models: Tuple[str, ...] = ()
    core_build_mode: str = _ri.CORE_BUILD_MODE_MODULAR


@dataclass(frozen=True)
class ReleaseSetResult:
    """Result of an atomic multi-component release-set installation or rollback."""

    version: str
    release_dir: Path
    active_release_json: Path
    core_binary: Optional[Path]
    packs: Tuple[str, ...]
    modules: Tuple[str, ...]
    previous_version: Optional[str]
    source: str
    probe_output: str = ""
    release_key: str = ""
    activation_receipt: Optional[Dict[str, Any]] = None
    ed25519_backend: Optional[str] = None
    probe_results: Optional[Dict[str, Any]] = None
    builtin_models: Tuple[str, ...] = ()
    core_build_mode: str = _ri.CORE_BUILD_MODE_MODULAR


def verify_sha256_any(
    path: Union[str, os.PathLike[str]],
    allowed_digests: Sequence[str],
    *,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Verify a model shard file against a non-empty set of approved SHA-256 revisions (P1-08).

    Does NOT weaken single-digest verification for signed release artifacts;
    used exclusively for versioned model weight catalogs with multiple approved
    upstream shard revisions.
    """
    if not allowed_digests:
        raise ValueError("allowed_digests must be non-empty")
    normalized = [normalize_sha256(d) for d in allowed_digests]
    actual = sha256_file(path, chunk_size=chunk_size)
    import hmac as _hmac

    for candidate in normalized:
        if _hmac.compare_digest(actual, candidate):
            return actual
    raise HashMismatchError(
        f"SHA-256 mismatch for {path}: actual {actual} is not in approved revision set ({len(normalized)} digests)",
        expected=normalized[0],
        actual=actual,
    )


class _AbsentSentinel:
    """Distinguishes explicit expected absence from an unconstrained write (A07)."""

    def __repr__(self) -> str:
        return "ABSENT"


ABSENT = _AbsentSentinel()
ABSENT_TOKEN = "__MAYA_ABSENT__"


def shared_install_lock_path(data_dir: Union[str, os.PathLike[str]]) -> Path:
    """Return the ONE canonical manager-owned lock file path shared by all writers and model deletion (A01)."""
    return Path(data_dir) / ".install.lock"


def _is_reparse_or_link_path(path: Path) -> bool:
    if path.is_symlink():
        return True
    if os.name == "nt":
        try:
            st = path.lstat()
            if getattr(st, "st_file_attributes", 0) & 0x0400:
                return True
        except OSError:
            pass
    return False


_QWEN4_MISSING_FINAL_SHARD_MSG = (
    "MayaEngine 2.0.0 requires every numbered Qwen4 part. "
    "A separate PLE table cannot replace the last part in this release. "
    "Select a complete supported set, or keep using v1.2.48 with these files."
)


def _is_unnumbered_ple_companion(rel_posix: str, lower_name: str) -> bool:
    """Return True for separate unnumbered PLE/Engram table GGUF files (never numbered shards)."""
    if _GGUF_SHARD_RE.match(lower_name) is not None:
        return False
    low_rel = rel_posix.lower()
    return (
        "engram" in low_rel
        or low_rel.startswith("ple/")
        or "/ple/" in low_rel
        or lower_name.startswith("ple-")
        or lower_name.startswith("ple_")
    )


def analyze_directory_shard_groups(
    directory: Union[str, os.PathLike[str]],
    *,
    allow_hy41_engram: bool = True,
    allow_qwen4_ple: bool = False,
    ple_file: Optional[Union[str, os.PathLike[str]]] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    """ONE unified shard-group & Hy4.1 Engram pairing resolver shared across import, bootstrap, reuse, and removal (A29).

    Groups GGUF shard files in ``directory`` by ``(prefix_lower, total)``, preserving link names.
    Auto-pairs a Hy4.1 Engram shard-2 (``hy4.1-flash-engram-00002-of-00002``) strictly 1:1
    ONLY when the directory contains EXACTLY ONE incomplete 2-part ``hy4.1-flash-maya-*``
    main group (missing part 2; NEVER pairing onto an already-complete 2-part main group!)
    AND EXACTLY ONE 2-part ``hy4.1-flash-engram`` part-2 group.

    In v2.0.0, every numbered Qwen4 shard is required; ``allow_qwen4_ple`` and ``ple_file``
    are retained only for call-site compatibility and never mark an omitted final shard complete.
    """
    _ = (allow_qwen4_ple, ple_file)
    dir_p = Path(directory)
    groups: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if not dir_p.is_dir():
        return {"groups": groups, "pairs": {}}
    for child in sorted(dir_p.iterdir(), key=lambda p: p.name):
        if not child.is_file():
            continue
        m = _GGUF_SHARD_RE.match(child.name)
        if m is None:
            continue
        prefix = m.group("prefix")
        prefix_low = prefix.lower()
        idx = int(m.group("index"))
        tot = int(m.group("total"))
        if tot < 1 or idx < 1 or idx > tot:
            if strict:
                raise ModelImportError(f"invalid GGUF shard index {idx} of {tot} for {child.name!r}")
            continue
        key = (prefix_low, tot)
        grp = groups.setdefault(
            key,
            {
                "prefix": prefix,
                "prefix_lower": prefix_low,
                "total": tot,
                "entries": [],
                "indices": [],
                "duplicate_indices": [],
                "complete": False,
            },
        )
        grp["entries"].append((idx, child.absolute()))
        if idx in grp["indices"]:
            if idx not in grp["duplicate_indices"]:
                grp["duplicate_indices"].append(idx)
        grp["indices"].append(idx)

    for grp in groups.values():
        grp["entries"].sort(key=lambda item: (item[0], item[1].name))
        grp["indices"].sort()
        grp["duplicate_indices"].sort()
        grp["complete"] = (
            not grp["duplicate_indices"]
            and set(grp["indices"]) == set(range(1, int(grp["total"]) + 1))
        )

    pairs: Dict[Tuple[str, int], Tuple[str, int]] = {}
    if allow_hy41_engram:
        # Pair strictly 1:1 ONLY between an INCOMPLETE main {1} group (missing part 2!) and an Engram {2} group.
        incomplete_hy4_mains = [
            key for key, grp in groups.items()
            if grp["prefix_lower"].startswith("hy4.1-flash-maya-")
            and grp["total"] == 2
            and not grp["duplicate_indices"]
            and grp["indices"] == [1]
        ]
        engram_groups = [
            key for key, grp in groups.items()
            if grp["prefix_lower"] == "hy4.1-flash-engram"
            and grp["total"] == 2
            and not grp["duplicate_indices"]
            and grp["indices"] == [2]
        ]
        if len(incomplete_hy4_mains) == 1 and len(engram_groups) == 1:
            mk = incomplete_hy4_mains[0]
            ek = engram_groups[0]
            pairs[mk] = ek
            pairs[ek] = mk
            groups[mk]["complete"] = True
            groups[ek]["complete"] = True

    return {"groups": groups, "pairs": pairs}


def resolve_model_shard_group(
    target_file: Union[str, os.PathLike[str]],
    *,
    allow_hy41_engram: bool = True,
    allow_qwen4_ple: bool = False,
    ple_file: Optional[Union[str, os.PathLike[str]]] = None,
    strict: bool = False,
) -> Optional[Dict[str, Any]]:
    """Resolve the exact unified shard group (including any 1:1 Hy4.1 Engram partner) for ``target_file`` (A29 / P0-3)."""
    _ = (allow_qwen4_ple, ple_file)
    p = Path(target_file)
    m = _GGUF_SHARD_RE.match(p.name)
    if m is None:
        return None
    if not p.parent.is_dir():
        return None
    analysis = analyze_directory_shard_groups(
        p.parent,
        allow_hy41_engram=allow_hy41_engram,
        strict=strict,
    )
    prefix_low = m.group("prefix").lower()
    tot = int(m.group("total"))
    key = (prefix_low, tot)
    grp = analysis["groups"].get(key)
    if grp is None:
        return None
    partner_key = analysis["pairs"].get(key)
    combined_entries: List[Tuple[int, Path]] = list(grp["entries"])
    paired_engram = False
    if partner_key is not None and partner_key in analysis["groups"]:
        combined_entries.extend(analysis["groups"][partner_key]["entries"])
        paired_engram = True
    combined_entries.sort(key=lambda item: (item[0], item[1].name))
    combined_indices = [idx for idx, _ in combined_entries]
    combined_files = [fp for _, fp in combined_entries]
    dup_indices = sorted({i for i in combined_indices if combined_indices.count(i) > 1})
    expected_set = set(range(1, tot + 1))
    is_complete = (not dup_indices and set(combined_indices) == expected_set)
    return {
        "prefix": str(grp["prefix"]),
        "prefix_lower": prefix_low,
        "total": tot,
        "files": combined_files,
        "indices": combined_indices,
        "duplicate_indices": dup_indices,
        "complete": is_complete,
        "paired_engram": paired_engram,
        "ple_replacement": False,
    }


class _ConcurrentActiveReleaseError(InstallError):
    """Internal signal that active_release.json changed concurrently during download (A08)."""


class _StageMembershipError(InstallError):
    """Raised when actual staged files/directories disagree with expected release membership (A19)."""


@contextmanager
def _exclusive_install_lock(lock_path: Path, *, timeout: float = 30.0) -> Iterator[None]:
    """Acquire a cross-platform exclusive file lock around install/activation/rollback/purge (N09).

    - POSIX: opens with O_NOFOLLOW (refusing symlink lock paths), acquires ``flock(LOCK_EX)``,
      and reverifies ``fstat(fd) == lstat(lock_path)`` in a retry loop so two openers can
      never hold locks on different inodes for the same data root.
    - Windows: aligns contention handling with ``uninstall.ps1`` using a bounded retry loop
      for shared-open + byte-0 locking (retrying sharing/lock violations cleanly).
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if _is_reparse_or_link_path(lock_path):
        raise InstallError(f"refusing symlink or reparse-point install lock: {lock_path}")

    if os.name == "nt":
        import msvcrt

        deadline = time.monotonic() + max(1.0, float(timeout))
        fh = None
        locked = False
        while True:
            try:
                if _is_reparse_or_link_path(lock_path):
                    raise InstallError(f"refusing symlink or reparse-point install lock: {lock_path}")
                fh = lock_path.open("a+b")
                try:
                    fh.seek(0, os.SEEK_END)
                    if fh.tell() == 0:
                        fh.write(b"\x00")
                        fh.flush()
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    fh.close()
                    fh = None
                    if time.monotonic() >= deadline:
                        raise InstallError(f"timed out waiting for exclusive install lock: {lock_path}")
                    time.sleep(0.05)
            except (PermissionError, OSError) as exc:
                if fh is not None:
                    try:
                        fh.close()
                    except OSError:
                        pass
                    fh = None
                if isinstance(exc, InstallError):
                    raise
                if time.monotonic() >= deadline:
                    raise InstallError(f"timed out waiting for exclusive install lock {lock_path}: {exc}") from exc
                time.sleep(0.05)
        try:
            yield
        finally:
            if fh is not None:
                try:
                    if locked:
                        fh.seek(0)
                        try:
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        except OSError:
                            pass
                finally:
                    fh.close()
        return

    import fcntl
    import stat as _stat

    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = -1
    while True:
        if _is_reparse_or_link_path(lock_path):
            raise InstallError(f"refusing symlink install lock: {lock_path}")
        fd = os.open(str(lock_path), flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            fd_st = os.fstat(fd)
            if not _stat.S_ISREG(fd_st.st_mode):
                raise InstallError(f"install lock is not a regular file: {lock_path}")
            try:
                path_st = os.lstat(str(lock_path))
            except FileNotFoundError:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
                fd = -1
                continue
            if _stat.S_ISLNK(path_st.st_mode):
                raise InstallError(f"refusing symlink install lock: {lock_path}")
            if (int(fd_st.st_dev), int(fd_st.st_ino)) != (int(path_st.st_dev), int(path_st.st_ino)):
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
                fd = -1
                continue
            break
        except BaseException:
            if fd >= 0:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = -1
            raise
    try:
        yield
    finally:
        if fd >= 0:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass


def _compute_dir_inventory(root: Path) -> Dict[str, Any]:
    """Build a deterministic per-file SHA-256 digest inventory over the immutable payload directory."""
    files: Dict[str, Dict[str, Any]] = {}
    for p in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        if p.is_symlink():
            raise InstallError(f"symlinks are disallowed inside immutable release payload: {p}")
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        files[rel] = {
            "sha256": sha256_file(p),
            "size": p.stat().st_size,
        }
    return {
        "schema": 2,
        "files": files,
    }


def _verify_dir_inventory(
    root: Path,
    *,
    expected_inventory: Optional[Mapping[str, Any]] = None,
    ignore_legacy_inventory_file: bool = False,
) -> Dict[str, Any]:
    """Revalidate every file in ``root`` against its authenticated digest inventory (fails closed)."""
    if root.is_symlink() or not root.is_dir():
        raise RollbackError(f"release payload directory is missing or symlink: {root}")
    if expected_inventory is None:
        inv_path = root / INVENTORY_FILENAME
        if not inv_path.is_file() or inv_path.is_symlink():
            raise RollbackError(f"missing retained digest inventory {inv_path}")
        loaded = _read_json_file(inv_path, what="digest inventory")
        if not isinstance(loaded, dict) or not isinstance(loaded.get("files"), dict):
            raise RollbackError(f"corrupt digest inventory at {inv_path}")
        expected_inventory = loaded
        ignore_legacy_inventory_file = True

    expected_files = expected_inventory.get("files")
    if not isinstance(expected_files, Mapping) or not expected_files:
        raise RollbackError(f"empty digest inventory in {root}")

    actual_rel_files: set[str] = set()
    for p in root.rglob("*"):
        if p.is_symlink():
            raise RollbackError(f"unexpected symlink found during verification in {root}: {p.relative_to(root).as_posix()}")
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if ignore_legacy_inventory_file and rel == INVENTORY_FILENAME and INVENTORY_FILENAME not in expected_files:
            continue
        actual_rel_files.add(rel)

    expected_rel_set = set(expected_files.keys())
    missing = sorted(expected_rel_set - actual_rel_files)
    if missing:
        raise RollbackError(f"installed files missing during verification in {root}: {', '.join(missing[:5])}")
    extras = sorted(actual_rel_files - expected_rel_set)
    if extras:
        raise RollbackError(f"unexpected extra files found during verification in {root}: {', '.join(extras[:5])}")

    for rel, meta in sorted(expected_files.items()):
        fpath = _safe_extract_member_path(root, rel)
        if fpath.is_symlink() or not fpath.is_file():
            raise RollbackError(f"tampered or missing file during verification ({rel})")
        exp_sha = str(meta.get("sha256", "")) if isinstance(meta, Mapping) else ""
        exp_size = meta.get("size") if isinstance(meta, Mapping) else None
        if isinstance(exp_size, int) and not isinstance(exp_size, bool):
            actual_size = fpath.stat().st_size
            if actual_size != exp_size:
                raise RollbackError(
                    f"tampered file size detected during verification ({rel}): expected {exp_size}, got {actual_size}"
                )
        try:
            verify_sha256_file(fpath, exp_sha)
        except (HashMismatchError, ValueError) as exc:
            raise RollbackError(f"tampered file detected during verification ({rel}): {exc}") from exc

    return dict(expected_inventory)


def _packs_probe_timeout(timeout: Optional[float]) -> float:
    if timeout is not None:
        return timeout
    return 45.0 if os.name == "nt" else 15.0


def _run_probe_process(
    binary: Path,
    args: Sequence[str],
    *,
    timeout: float,
    label: str,
    cancel_controller: Optional[DownloadCancelController],
) -> Tuple[int, str, str]:
    # Cold Windows DLL scans can delay both the manifest and installed pack probes.
    retry = os.name == "nt" and tuple(args) == ("--packs",)
    while True:
        if cancel_controller is not None and cancel_controller.is_cancelled:
            raise ModuleCheckError(f"{label} binary probe cancelled")
        try:
            proc = subprocess.Popen(
                [str(binary), *args],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=utf8_subprocess_env(),
            )
        except OSError as exc:
            raise ModuleCheckError(f"{label} binary probe failed to execute {binary}: {exc}") from exc

        if cancel_controller is not None and not cancel_controller.register_process(proc):
            raise ModuleCheckError(f"{label} binary probe cancelled")
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            return proc.returncode, stdout or "", stderr or ""
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            proc.communicate()
            if not retry:
                raise ModuleCheckError(f"{label} binary probe timed out after {timeout}s") from exc
            retry = False
        finally:
            if cancel_controller is not None:
                cancel_controller.unregister_process(proc)


def probe_native_binary(
    binary: Path,
    *,
    expected_packs: Sequence[str] = (),
    timeout: Optional[float] = None,
    cancel_controller: Optional[DownloadCancelController] = None,
) -> str:
    """Probe a real native ``maya-core`` binary via ``--packs`` (fails closed on error or missing pack)."""
    if not binary.is_file():
        raise ModuleCheckError(f"core binary not found: {binary}")
    returncode, stdout, stderr = _run_probe_process(
        binary, ["--packs"], timeout=_packs_probe_timeout(timeout), label="native", cancel_controller=cancel_controller,
    )
    combined = (stdout + "\n" + stderr).strip()
    if returncode != 0:
        raise ModuleCheckError(f"native binary probe (--packs) exited with code {returncode}: {combined}")
    tokens = {ln.strip().split()[0].lower() for ln in stdout.splitlines() if ln.strip()}
    if "cpu" not in tokens and "cpu" not in stdout.lower():
        raise ModuleCheckError(f"native binary probe (--packs) did not report cpu backend: {combined!r}")
    for pid in expected_packs:
        if pid.lower() not in tokens and pid.lower() not in stdout.lower():
            raise ModuleCheckError(
                f"native binary probe (--packs) did not load installed backend pack {pid!r}: {combined!r}"
            )
    return stdout.strip()


def probed_gpu_devices(output: str, packs: Sequence[str]) -> Dict[str, List[int]]:
    """Read only native device rows under their own installed --packs header."""
    devices: Dict[str, List[int]] = {}
    vendor = None
    for line in output.splitlines():
        if not line.strip():
            continue
        if not line[0].isspace():
            pack = line.strip()
            vendor = _ri.backend_vendor_for(pack) if pack in packs else None
            continue
        row = re.match(r"^\s+(cuda|hip|sycl|metal):(\d+)(?:\s|$)", line)
        if row and row[1] == vendor:
            devices.setdefault(vendor, []).append(int(row[2]))
    return devices


def bind_probed_devices(cfg: Dict[str, Any], packs: Sequence[str], output: str) -> None:
    """Resolve the model against native device rows before publishing any config."""
    from ..runtime_parity import parse_gpu_index_list, supports_multi_arc

    if cfg.get("backend") == "cpu":
        return
    devices = probed_gpu_devices(output, packs)
    backend = cfg.get("backend") or "auto"
    if backend == "auto":
        if len(devices) != 1:
            raise InstallError(
                f"cannot choose a GPU automatically (usable vendors: {sorted(devices)!r}); "
                "specify --backend for a usable device or pass --cpu"
            )
        backend = next(iter(devices))
    indices = devices.get(backend, [])
    requested = parse_gpu_index_list(cfg.get("gpus"))
    if not indices or not set(requested).issubset(indices):
        raise InstallError(
            f"GPU backend {backend!r} has no matching usable device (available indices: {indices!r}); "
            "check the driver, choose another --backend or pass --cpu"
        )
    cfg["backend"] = backend
    if not requested:
        usable = sorted(set(indices))
        cfg["gpus"] = usable[:1] if backend == "sycl" and not supports_multi_arc(cfg.get("model_id")) else usable


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _validate_module_id(module_id: str) -> str:
    if not isinstance(module_id, str) or not _MODULE_ID_RE.match(module_id):
        raise InstallIndexError(f"invalid module id: {module_id!r}")
    return module_id


def _validate_version(version: str) -> str:
    if not isinstance(version, str) or not _VERSION_RE.fullmatch(version) or ".." in version:
        raise InstallIndexError(f"invalid version string: {version!r}")
    return version


def _reject_duplicate_keys(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _strict_json_loads(text: Union[str, bytes]) -> Any:
    return strict_json_loads(text)


def _read_json_file(path: Path, *, max_bytes: int = MANIFEST_MAX_BYTES, what: str = "JSON") -> Any:
    if path.is_symlink() or not path.is_file():
        raise InstallError(f"{what} {path} is missing, symlinked, or not a regular file")
    try:
        with path.open("rb") as fh:
            raw = fh.read(max_bytes + 1)
    except OSError as exc:
        raise InstallError(f"failed to read {what} {path}: {exc}") from exc
    if not raw:
        raise InstallError(f"{what} {path} is empty")
    if len(raw) > max_bytes:
        raise InstallError(f"{what} {path} exceeds {max_bytes} bytes")
    try:
        return _strict_json_loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise InstallError(f"malformed {what} {path}: {exc}") from exc


def _fsync_dir_windows(path: Path, *, report_unsupported: Optional[List[str]] = None) -> bool:
    """Flush a Windows parent directory handle via CreateFileW(FILE_FLAG_BACKUP_SEMANTICS) + FlushFileBuffers (N08).

    NEVER suppresses ERROR_ACCESS_DENIED (error 5) on the second open or FlushFileBuffers!
    Only genuine unsupported-filesystem errors (1=INVALID_FUNCTION, 50=NOT_SUPPORTED, 87=INVALID_PARAMETER)
    use the explicitly reported fallback.
    """
    import ctypes
    from ctypes import wintypes

    FILE_LIST_DIRECTORY = 0x0001
    FILE_WRITE_ATTRIBUTES = 0x0100
    GENERIC_WRITE = 0x40000000
    FILE_SHARE_READ = 0x00000001
    FILE_SHARE_WRITE = 0x00000002
    FILE_SHARE_DELETE = 0x00000004
    OPEN_EXISTING = 3
    FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
    # N08: Genuine unsupported-filesystem errors ONLY (NEVER error 5 ERROR_ACCESS_DENIED!).
    _UNSUPPORTED_WIN_FS_ERRORS = {1, 50, 87}

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.FlushFileBuffers.argtypes = [wintypes.HANDLE]
    kernel32.FlushFileBuffers.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
    handle = kernel32.CreateFileW(
        str(path),
        GENERIC_WRITE,
        share,
        None,
        OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS,
        None,
    )
    if handle == INVALID_HANDLE_VALUE:
        err = ctypes.get_last_error()
        if err == 5:
            # Retry once with minimal directory flush rights; if error 5 persists, FAIL (never suppress!).
            handle = kernel32.CreateFileW(
                str(path),
                FILE_LIST_DIRECTORY | FILE_WRITE_ATTRIBUTES,
                share,
                None,
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS,
                None,
            )
            if handle == INVALID_HANDLE_VALUE:
                err2 = ctypes.get_last_error()
                if err2 in _UNSUPPORTED_WIN_FS_ERRORS:
                    if report_unsupported is not None:
                        report_unsupported.append(f"dir_fsync_unsupported:{path}:winerr={err2}")
                    return False
                raise ctypes.WinError(err2)
        elif err in _UNSUPPORTED_WIN_FS_ERRORS:
            if report_unsupported is not None:
                report_unsupported.append(f"dir_fsync_unsupported:{path}:winerr={err}")
            return False
        else:
            raise ctypes.WinError(err)
    try:
        if not kernel32.FlushFileBuffers(handle):
            ferr = ctypes.get_last_error()
            if ferr in _UNSUPPORTED_WIN_FS_ERRORS:
                if report_unsupported is not None:
                    report_unsupported.append(f"dir_fsync_unsupported:{path}:winerr={ferr}")
                return False
            raise ctypes.WinError(ferr)
        return True
    finally:
        kernel32.CloseHandle(handle)


def _fsync_dir(path: Path, *, report_unsupported: Optional[List[str]] = None) -> bool:
    """Fsync a parent directory descriptor on POSIX and Windows so atomic renames and unlinks are durable (A06 / N08 / P0-06).

    Returns True when durable sync succeeded, False ONLY on genuine unsupported-filesystem fallback
    (EINVAL/ENOTSUP/EOPNOTSUPP on POSIX; 1/50/87 on Windows), recording the fallback when
    ``report_unsupported`` is supplied. NEVER silently suppresses EACCES, ERROR_ACCESS_DENIED (5),
    EROFS, EBADF, EPERM, EIO, or ENOSPC.
    """
    if os.name == "nt":
        return _fsync_dir_windows(path, report_unsupported=report_unsupported)
    import errno as _errno

    _UNSUPPORTED_POSIX = {
        _errno.EINVAL,
        getattr(_errno, "ENOTSUP", _errno.EINVAL),
        getattr(_errno, "EOPNOTSUPP", _errno.EINVAL),
    }
    fd = None
    try:
        fd = os.open(path, os.O_RDONLY)
        os.fsync(fd)
        return True
    except OSError as exc:
        if exc.errno not in _UNSUPPORTED_POSIX:
            raise
        if report_unsupported is not None:
            report_unsupported.append(f"dir_fsync_unsupported:{path}:errno={exc.errno}")
        return False
    finally:
        if fd is not None:
            os.close(fd)


def _fsync_tree(root: Path) -> None:
    """Fsync every staged regular file and directory bottom-up before atomic promotion (A06 / P0-06)."""
    if not root.is_dir():
        return
    import errno as _errno

    _IGNORABLE = {
        _errno.EINVAL,
        getattr(_errno, "ENOTSUP", _errno.EINVAL),
        getattr(_errno, "EOPNOTSUPP", _errno.EINVAL),
    }
    dirs: List[Path] = []
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            continue
        if p.is_file():
            try:
                mode = "r+b" if os.name == "nt" else "rb"
                with p.open(mode) as fh:
                    os.fsync(fh.fileno())
            except OSError as exc:
                if exc.errno not in _IGNORABLE:
                    raise
        elif p.is_dir():
            dirs.append(p)
    for d in reversed(dirs):
        _fsync_dir(d)
    _fsync_dir(root)


def atomic_temp_path(target: Path) -> Path:
    """Return a single-leading-dot sibling temp filename (avoids double-dot '..pending_commit.json.tmp.*', N08)."""
    stem_prefix = target.name if target.name.startswith(".") else f".{target.name}"
    return target.with_name(f"{stem_prefix}.tmp.{os.getpid()}.{secrets.token_hex(6)}")


def atomic_write_bytes(
    path: Union[str, os.PathLike[str]],
    data: bytes,
    *,
    on_replaced: Optional[Callable[[], None]] = None,
    mode: Optional[int] = None,
) -> None:
    """Write ``data`` atomically via sibling temp file + fsync + os.replace + parent dir fsync (A06 / N08 / C7).

    ``on_replaced`` is invoked immediately after ``os.replace`` succeeds and BEFORE
    trailing parent-directory ``fsync``, so callers can track replacement separately
    from post-replace durability errors and roll back cleanly. When ``mode`` is given
    on POSIX, the temp file is opened with restrictive permissions before writing so
    secrets (such as preserved MCP config blocks) are never exposed via default umask.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = atomic_temp_path(target)
    replaced = False
    try:
        if mode is not None and os.name != "nt":
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, int(mode))
            with os.fdopen(fd, "wb") as fh:
                os.fchmod(fh.fileno(), int(mode))
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
        else:
            with tmp_path.open("wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        replaced = True
        if on_replaced is not None:
            on_replaced()
        _fsync_dir(target.parent)
    except BaseException:
        if not replaced:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _json_file_bytes(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def atomic_write_json(
    path: Union[str, os.PathLike[str]],
    payload: Mapping[str, Any],
    *,
    on_replaced: Optional[Callable[[], None]] = None,
    mode: Optional[int] = None,
) -> None:
    """Atomically write a UTF-8 JSON object to ``path``."""
    atomic_write_bytes(path, _json_file_bytes(payload), on_replaced=on_replaced, mode=mode)


MAX_ARCHIVE_MEMBERS: int = 4096
MAX_ARCHIVE_UNCOMPRESSED_BYTES: int = 2 * 1024 * 1024 * 1024
_WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
})


def _normalize_archive_member_parts(member_name: str) -> Tuple[str, ...]:
    if not member_name or "\x00" in member_name:
        raise InstallError(f"unsafe archive member name: {member_name!r}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in member_name):
        raise InstallError(f"control characters disallowed in archive member: {member_name!r}")
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise InstallError(f"absolute path in archive member: {member_name!r}")
    raw_parts = normalized.split("/")
    parts: List[str] = []
    for seg in raw_parts:
        if seg in ("", "."):
            continue
        if seg == "..":
            raise InstallError(f"path traversal in archive member: {member_name!r}")
        stem = seg.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES or seg.endswith(" ") or seg.endswith("."):
            raise InstallError(f"reserved/ambiguous platform name in archive member: {member_name!r}")
        parts.append(seg)
    return tuple(parts)


def _safe_extract_member_path(dest_dir: Path, member_name: str) -> Path:
    parts = _normalize_archive_member_parts(member_name)
    dest_resolved = dest_dir.resolve()
    target = (dest_resolved.joinpath(*parts)).resolve() if parts else dest_resolved
    if target != dest_resolved and dest_resolved not in target.parents:
        raise InstallError(f"archive member escapes extraction root: {member_name!r}")
    return target


def _preflight_archive_entries(
    entries: Sequence[Tuple[str, bool, int]],
    *,
    max_members: int = MAX_ARCHIVE_MEMBERS,
    max_bytes: int = MAX_ARCHIVE_UNCOMPRESSED_BYTES,
) -> None:
    """Validate member count, byte budget, duplicate/case collisions (files AND dirs), and file/dir conflicts."""
    if len(entries) > max_members:
        raise InstallError(f"archive exceeds maximum member count ({len(entries)} > {max_members})")
    seen_exact_files: set[str] = set()
    seen_ci_files: Dict[str, str] = {}
    seen_exact_dirs: set[str] = set()
    seen_ci_dirs: Dict[str, str] = {}
    file_paths_ci: set[str] = set()
    dir_paths_ci: set[str] = set()
    total_bytes = 0

    for raw_name, is_dir, declared_size in entries:
        if declared_size < 0:
            raise InstallError(f"negative member size in archive: {raw_name!r}")
        total_bytes += declared_size
        if total_bytes > max_bytes:
            raise InstallError(f"archive exceeds maximum uncompressed byte cap ({total_bytes} > {max_bytes})")
        parts = _normalize_archive_member_parts(raw_name)
        if not parts:
            continue
        rel = "/".join(parts)
        rel_ci = rel.lower()
        if not is_dir:
            if rel in seen_exact_files:
                raise InstallError(f"duplicate normalised archive entry: {rel!r}")
            if rel_ci in seen_ci_files:
                raise InstallError(f"case-colliding archive entries: {seen_ci_files[rel_ci]!r} vs {rel!r}")
            seen_exact_files.add(rel)
            seen_ci_files[rel_ci] = rel
            if rel_ci in dir_paths_ci:
                raise InstallError(f"file/directory conflict in archive: {rel!r}")
            file_paths_ci.add(rel_ci)
        else:
            if rel in seen_exact_dirs:
                raise InstallError(f"duplicate normalised directory entry in archive: {rel!r}")
            if rel_ci in seen_ci_dirs and seen_ci_dirs[rel_ci] != rel:
                raise InstallError(f"case-colliding directory entries in archive: {seen_ci_dirs[rel_ci]!r} vs {rel!r}")
            if rel_ci in file_paths_ci:
                raise InstallError(f"directory/file conflict in archive: {rel!r}")
            seen_exact_dirs.add(rel)
            seen_ci_dirs[rel_ci] = rel
            dir_paths_ci.add(rel_ci)
        for idx in range(1, len(parts)):
            anc = "/".join(parts[:idx])
            anc_ci = anc.lower()
            if anc_ci in file_paths_ci:
                raise InstallError(f"file/directory ancestor conflict in archive: {rel!r}")
            if anc_ci in seen_ci_dirs and seen_ci_dirs[anc_ci] != anc:
                raise InstallError(
                    f"case-colliding directory ancestor in archive: {seen_ci_dirs[anc_ci]!r} vs {anc!r}"
                )
            seen_ci_dirs[anc_ci] = anc
            dir_paths_ci.add(anc_ci)


@dataclass
class _ArchiveBudget:
    """Shared nested extraction budget (member count + expanded bytes) across outer and inner archives (P1-S4)."""

    max_members: int = MAX_ARCHIVE_MEMBERS
    max_bytes: int = MAX_ARCHIVE_UNCOMPRESSED_BYTES
    used_members: int = 0
    used_bytes: int = 0

    def remaining_members(self) -> int:
        return max(0, self.max_members - self.used_members)

    def remaining_bytes(self) -> int:
        return max(0, self.max_bytes - self.used_bytes)

    def charge_members(self, count: int) -> None:
        if count < 0 or self.used_members + count > self.max_members:
            raise InstallError(
                f"archive exceeds shared member budget ({self.used_members + count} > {self.max_members})"
            )
        self.used_members += count

    def charge_bytes(self, nbytes: int) -> None:
        if nbytes < 0 or self.used_bytes + nbytes > self.max_bytes:
            raise InstallError(
                f"archive exceeds shared uncompressed byte budget ({self.used_bytes + nbytes} > {self.max_bytes})"
            )
        self.used_bytes += nbytes


MAX_ZIP_CENTRAL_DIR_BYTES: int = 32 * 1024 * 1024


def _preflight_zip_eocd(
    path: Path,
    *,
    max_members: int = MAX_ARCHIVE_MEMBERS,
    max_cd_bytes: int = MAX_ZIP_CENTRAL_DIR_BYTES,
) -> None:
    """Inspect ZIP End-of-Central-Directory count AND central-directory byte size BEFORE ZipFile() allocates anything (P1-S4)."""
    import struct

    try:
        size = path.stat().st_size
    except OSError as exc:
        raise InstallError(f"cannot stat zip archive {path}: {exc}") from exc
    if size < 22:
        raise InstallError(f"truncated zip archive: {path}")
    tail_len = min(size, 65557 + 256)
    with path.open("rb") as fh:
        fh.seek(size - tail_len)
        tail = fh.read(tail_len)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0 or len(tail) - eocd_pos < 22:
        raise InstallError(f"malformed zip EOCD header: {path}")
    total_entries = struct.unpack_from("<H", tail, eocd_pos + 10)[0]
    cd_size = struct.unpack_from("<I", tail, eocd_pos + 12)[0]
    cd_offset = struct.unpack_from("<I", tail, eocd_pos + 16)[0]
    if total_entries == 0xFFFF or cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
        # Zip64 EOCD locator sits 20 bytes before EOCD.
        loc_pos = eocd_pos - 20
        if loc_pos >= 0 and tail[loc_pos:loc_pos + 4] == b"PK\x06\x07":
            z64_off = struct.unpack_from("<Q", tail, loc_pos + 8)[0]
            if z64_off + 56 <= size:
                with path.open("rb") as fh:
                    fh.seek(z64_off)
                    z64_hdr = fh.read(56)
                if len(z64_hdr) == 56 and z64_hdr[:4] == b"PK\x06\x06":
                    total_entries = struct.unpack_from("<Q", z64_hdr, 32)[0]
                    cd_size = struct.unpack_from("<Q", z64_hdr, 40)[0]
                    cd_offset = struct.unpack_from("<Q", z64_hdr, 48)[0]
    if total_entries > max_members:
        raise InstallError(
            f"zip archive exceeds maximum member count before central directory load ({total_entries} > {max_members})"
        )
    eff_cd_cap = min(max_cd_bytes, max(65536, max_members * 4096))
    if cd_size > eff_cd_cap:
        raise InstallError(
            f"zip archive central directory exceeds byte cap before load ({cd_size} > {eff_cd_cap})"
        )
    if cd_offset + cd_size > size:
        raise InstallError(
            f"zip archive central directory bounds exceed file size ({cd_offset}+{cd_size} > {size})"
        )


def _preflight_zip_file(
    zf: zipfile.ZipFile,
    *,
    max_members: int = MAX_ARCHIVE_MEMBERS,
    max_bytes: int = MAX_ARCHIVE_UNCOMPRESSED_BYTES,
    budget: Optional[_ArchiveBudget] = None,
    charge_budget: bool = True,
) -> List[zipfile.ZipInfo]:
    """Stream-check zip member limits and run full archive preflight BEFORE reading any member.

    Set ``charge_budget=False`` for validation-only preflight passes that are immediately followed
    by ``_safe_extract_archive`` on the same archive so members are never double-charged (N17).
    """
    eff_max_members = min(max_members, budget.remaining_members()) if budget is not None else max_members
    eff_max_bytes = min(max_bytes, budget.remaining_bytes()) if budget is not None else max_bytes
    infos: List[zipfile.ZipInfo] = []
    preflight_list: List[Tuple[str, bool, int]] = []
    for info in zf.infolist():
        if len(infos) >= eff_max_members:
            raise InstallError(f"archive exceeds maximum member count (>{eff_max_members})")
        unix_mode = (info.external_attr >> 16) & 0o170000
        if unix_mode == 0o120000:
            raise InstallError(f"symlinks are disallowed in installer archives: {info.filename!r}")
        if unix_mode in (0o020000, 0o060000, 0o010000, 0o140000):
            raise InstallError(f"special file entry disallowed in zip archive: {info.filename!r}")
        is_dir = info.is_dir() or info.filename.endswith("/")
        infos.append(info)
        preflight_list.append((info.filename, is_dir, 0 if is_dir else int(info.file_size)))
    _preflight_archive_entries(preflight_list, max_members=eff_max_members, max_bytes=eff_max_bytes)
    if budget is not None and charge_budget:
        budget.charge_members(len(infos))
    return infos


def _stream_copy_bounded(
    src: Any,
    dst: Any,
    *,
    remaining_budget: int,
    label: str,
    expected_exact_size: Optional[int] = None,
) -> int:
    written = 0
    cap = remaining_budget if expected_exact_size is None else min(remaining_budget, expected_exact_size)
    while True:
        chunk = src.read(65536)
        if not chunk:
            break
        written += len(chunk)
        if written > cap:
            raise InstallError(f"archive member {label!r} exceeded allowed byte budget ({written} > {cap})")
        dst.write(chunk)
    if expected_exact_size is not None and written != expected_exact_size:
        raise InstallError(
            f"archive member {label!r} size mismatch: expected {expected_exact_size} bytes, got {written}"
        )
    return written


def _safe_extract_archive(
    archive_path: Path,
    dest_dir: Path,
    *,
    max_members: int = MAX_ARCHIVE_MEMBERS,
    max_bytes: int = MAX_ARCHIVE_UNCOMPRESSED_BYTES,
    budget: Optional[_ArchiveBudget] = None,
) -> None:
    """Preflight and safely extract a ``.zip`` or ``.tar*`` archive into ``dest_dir`` under bounded shared budget (P1-S4)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    eff_max_members = min(max_members, budget.remaining_members()) if budget is not None else max_members
    eff_max_bytes = min(max_bytes, budget.remaining_bytes()) if budget is not None else max_bytes
    if zipfile.is_zipfile(archive_path):
        _preflight_zip_eocd(archive_path, max_members=eff_max_members)
        with zipfile.ZipFile(archive_path, "r") as zf:
            infos = _preflight_zip_file(zf, max_members=max_members, max_bytes=max_bytes, budget=budget)
            total_written = 0
            for info in infos:
                target = _safe_extract_member_path(dest_dir, info.filename)
                if info.is_dir() or info.filename.endswith("/"):
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                rem = budget.remaining_bytes() if budget is not None else (eff_max_bytes - total_written)
                with zf.open(info, "r") as src, target.open("xb") as dst:
                    wrote = _stream_copy_bounded(
                        src, dst, remaining_budget=rem, label=info.filename
                    )
                    total_written += wrote
                    if budget is not None:
                        budget.charge_bytes(wrote)
                perm = (info.external_attr >> 16) & 0o777
                if perm:
                    try:
                        os.chmod(target, perm & 0o755)
                    except OSError:
                        pass
        return

    if tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf:
            members: List[tarfile.TarInfo] = []
            preflight_list: List[Tuple[str, bool, int]] = []
            declared_sum = 0
            while True:
                member = tf.next()
                if member is None:
                    break
                if len(members) >= eff_max_members:
                    raise InstallError(f"archive exceeds maximum member count (>{eff_max_members})")
                if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                    raise InstallError(f"unsafe tar entry type in archive: {member.name!r}")
                if not (member.isdir() or member.isfile()):
                    raise InstallError(f"unsupported non-regular entry in tar archive: {member.name!r}")
                msize = 0 if member.isdir() else int(member.size)
                if msize < 0:
                    raise InstallError(f"negative tar member size: {member.name!r}")
                declared_sum += msize
                if declared_sum > eff_max_bytes:
                    raise InstallError(f"archive exceeds maximum uncompressed byte cap ({declared_sum} > {eff_max_bytes})")
                members.append(member)
                preflight_list.append((member.name, member.isdir(), msize))
            _preflight_archive_entries(preflight_list, max_members=eff_max_members, max_bytes=eff_max_bytes)
            if budget is not None:
                budget.charge_members(len(members))

            total_written = 0
            for member in members:
                target = _safe_extract_member_path(dest_dir, member.name)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(member)
                if extracted is None:
                    raise InstallError(f"cannot read tar member {member.name!r}")
                rem = budget.remaining_bytes() if budget is not None else (eff_max_bytes - total_written)
                with extracted, target.open("xb") as dst:
                    wrote = _stream_copy_bounded(
                        extracted, dst, remaining_budget=rem, label=member.name
                    )
                    total_written += wrote
                    if budget is not None:
                        budget.charge_bytes(wrote)
                if member.mode:
                    try:
                        os.chmod(target, member.mode & 0o755)
                    except OSError:
                        pass
        return

    raise InstallError(f"unsupported artifact archive format: {archive_path.name}")


def _version_sort_key(version: str) -> Tuple[Tuple[int, Union[int, str]], ...]:
    tokens = re.split(r"([0-9]+)", version)
    parts: List[Tuple[int, Union[int, str]]] = []
    for tok in tokens:
        if not tok:
            continue
        if tok.isdigit():
            parts.append((0, int(tok)))
        else:
            parts.append((1, tok))
    return tuple(parts)


def _extract_entry_urls(entry: Mapping[str, Any]) -> Tuple[str, ...]:
    urls: List[str] = []
    if "urls" in entry:
        raw_urls = entry["urls"]
        if not isinstance(raw_urls, list) or not raw_urls:
            raise InstallIndexError("index entry 'urls' must be a non-empty list")
        for u in raw_urls:
            if not isinstance(u, str) or not u.strip():
                raise InstallIndexError("index entry 'urls' contains an invalid URL")
            urls.append(u.strip())
    if "url" in entry:
        u = entry["url"]
        if not isinstance(u, str) or not u.strip():
            raise InstallIndexError("index entry 'url' must be a non-empty string")
        if u.strip() not in urls:
            urls.insert(0, u.strip())
    if not urls:
        raise InstallIndexError("index entry is missing 'url' or 'urls'")
    return tuple(urls)


def _entry_filename(entry: Mapping[str, Any], default_name: str) -> str:
    filename = entry.get("filename")
    if isinstance(filename, str) and filename.strip():
        clean = Path(filename.strip()).name
        if clean and clean not in (".", ".."):
            return clean
    urls = entry.get("urls") or ([entry["url"]] if "url" in entry else [])
    if urls and isinstance(urls[0], str):
        parsed = urllib.parse.urlparse(urls[0])
        base = Path(parsed.path).name
        if base and base not in (".", ".."):
            return base
    return default_name


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_module_manifest(
    module_dir: Union[str, os.PathLike[str]],
    *,
    expected_module_id: Optional[str] = None,
    engine_abi: Tuple[int, int] = (1, 0),
    require_build_id: bool = False,
    production: bool = False,
) -> Dict[str, Any]:
    """Validate ``manifest.json`` and module ABI compatibility inside ``module_dir`` (M2 native parity)."""
    from .. import registry as _reg

    root = Path(module_dir)
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ModuleCheckError(f"missing or non-regular manifest.json in {root}")
    try:
        data = _read_json_file(manifest_path, max_bytes=MANIFEST_MAX_BYTES, what="module manifest")
    except InstallError as exc:
        raise ModuleCheckError(str(exc)) from exc

    if not isinstance(data, dict):
        raise ModuleCheckError("manifest.json must be a JSON object")

    if production or require_build_id:
        try:
            _ri.validate_production_manifest_data(
                data,
                expected_module_id=expected_module_id,
                require_build_id=True,
                origin=str(manifest_path),
                engine_abi=engine_abi,
            )
        except (_ri.ReleaseIndexError, _reg.ManifestError) as exc:
            raise ModuleCheckError(str(exc)) from exc
    else:
        schema = data.get("schema")
        if not _is_int(schema) or schema != MANIFEST_SCHEMA_VERSION:
            raise ModuleCheckError(f"unsupported manifest schema {schema!r} (expected {MANIFEST_SCHEMA_VERSION})")

        mid = data.get("id")
        if not isinstance(mid, str) or not _MODULE_ID_RE.match(mid):
            raise ModuleCheckError(f"invalid module id in manifest.json: {mid!r}")
        if expected_module_id is not None and mid != expected_module_id:
            raise ModuleCheckError(f"manifest id {mid!r} does not match expected {expected_module_id!r}")

        display_name = data.get("display_name")
        if not isinstance(display_name, str) or not display_name.strip() or "\x00" in display_name:
            raise ModuleCheckError("manifest.json missing non-empty display_name")

        abi = data.get("module_abi")
        if not isinstance(abi, dict):
            raise ModuleCheckError("manifest.json missing module_abi object")
        major = abi.get("major")
        minor = abi.get("minor")
        if not _is_int(major) or major < 0 or not _is_int(minor) or minor < 0:
            raise ModuleCheckError(f"invalid module_abi values: {abi!r}")
        eng_major, eng_minor = engine_abi
        if major != eng_major or minor > eng_minor:
            raise ModuleCheckError(
                f"module {mid!r} requires ABI {major}.{minor}, incompatible with engine ABI {eng_major}.{eng_minor}"
            )

        formats = data.get("formats")
        if not isinstance(formats, list) or not formats or not all(isinstance(f, str) and f.strip() for f in formats):
            raise ModuleCheckError("manifest.json 'formats' must be a non-empty list of strings")

        gguf_arch = data.get("gguf_architecture") or []
        hf_types = data.get("hf_model_types") or []
        if not isinstance(gguf_arch, list) or not isinstance(hf_types, list):
            raise ModuleCheckError("manifest.json gguf_architecture and hf_model_types must be lists")
        if not gguf_arch and not hf_types:
            raise ModuleCheckError("manifest.json must declare gguf_architecture or hf_model_types")

        try:
            if "module_version" in data:
                _reg.validate_safe_version_token(data["module_version"], field_name="module_version")
            if "build_id" in data:
                _reg.validate_safe_version_token(data["build_id"], field_name="build_id")
        except _reg.ManifestError as exc:
            raise ModuleCheckError(f"module {mid!r} manifest.json: {exc}") from exc

    # Verify optional declared library / required files exist inside module_dir.
    declared_library = data.get("library")
    if declared_library is not None:
        if not isinstance(declared_library, str) or not declared_library.strip():
            raise ModuleCheckError("manifest.json 'library' must be a non-empty relative path")
        lib_path = _safe_extract_member_path(root, declared_library)
        if not lib_path.is_file():
            raise ModuleCheckError(f"declared module library missing: {declared_library!r}")

    declared_files = data.get("files")
    if declared_files is not None:
        if not isinstance(declared_files, list) or not all(isinstance(p, str) and p.strip() for p in declared_files):
            raise ModuleCheckError("manifest.json 'files' must be a list of relative paths")
        for rel in declared_files:
            fpath = _safe_extract_member_path(root, rel)
            if not fpath.is_file():
                raise ModuleCheckError(f"declared module file missing: {rel!r}")

    return data


def _run_binary_probe(
    binary: Path,
    args: Sequence[str],
    *,
    timeout: float,
    label: str,
    cancel_controller: Optional[DownloadCancelController] = None,
) -> str:
    if not binary.is_file():
        raise ModuleCheckError(f"{label} probe binary not found: {binary}")
    returncode, stdout, stderr = _run_probe_process(
        binary, args, timeout=timeout, label=label, cancel_controller=cancel_controller,
    )
    if returncode != 0:
        detail = (stderr or stdout).strip()
        raise ModuleCheckError(
            f"{label} binary probe exited with code {returncode}"
            + (f": {detail}" if detail else "")
        )
    return stdout


def _run_native_module_check_probe(
    binary: Path,
    module_dir: Path,
    *,
    expected_module_id: str,
    timeout: float,
    cancel_controller: Optional[DownloadCancelController] = None,
    allow_legacy_zero_arg: bool = False,
) -> Dict[str, Any]:
    """Run native ``--module-check`` matching the Phase 5B native CLI & JSON contract strictly (A23).

    Invokes ``<core> --module-check <module_dir> --expected-module <id> --json`` by default
    (and unconditionally in production), parses JSON stdout, verifies ``"ok": true`` AND that
    ``expected_module_id`` appears in ``modules`` with ``"ok": true`` (and matching ``verified_dir``
    when reported). Legacy zero-arg ``--module-check`` is used ONLY when explicitly opted in for
    non-production compatibility fixtures; parse error rc=2 is NEVER silently ignored.
    """
    if allow_legacy_zero_arg:
        args = ["--module-check"]
    else:
        args = ["--module-check", str(module_dir), "--expected-module", expected_module_id, "--json"]
    raw_out = _run_binary_probe(
        binary,
        args,
        timeout=timeout,
        label=f"module {expected_module_id}",
        cancel_controller=cancel_controller,
    )
    text = raw_out.strip()
    if not text:
        raise ModuleCheckError(f"module {expected_module_id} probe returned empty output (expected JSON)")
    try:
        payload = _strict_json_loads(text)
    except ValueError as exc:
        raise ModuleCheckError(
            f"module {expected_module_id} probe returned non-JSON output: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ModuleCheckError(f"module {expected_module_id} probe JSON must be an object")
    if payload.get("ok") is not True:
        err_msg = str(payload.get("error") or "module check returned ok=false")
        raise ModuleCheckError(f"module {expected_module_id} native check failed: {err_msg}")
    if not allow_legacy_zero_arg:
        mode_val = payload.get("mode")
        if mode_val != "installed_dir":
            raise ModuleCheckError(
                f"module {expected_module_id} probe JSON mode {mode_val!r} != expected 'installed_dir'"
            )
        vdir = payload.get("verified_dir")
        if not isinstance(vdir, str) or not vdir.strip():
            raise ModuleCheckError(
                f"module {expected_module_id} probe JSON missing required non-empty 'verified_dir'"
            )
        edir = payload.get("expected_dir")
        if not isinstance(edir, str) or not edir.strip():
            raise ModuleCheckError(
                f"module {expected_module_id} probe JSON missing required non-empty 'expected_dir'"
            )
        try:
            want_resolved = Path(module_dir).resolve()
            if Path(vdir).resolve() != want_resolved:
                raise ModuleCheckError(
                    f"module {expected_module_id} probe verified_dir {vdir!r} != expected {str(module_dir)!r}"
                )
            if Path(edir).resolve() != want_resolved:
                raise ModuleCheckError(
                    f"module {expected_module_id} probe expected_dir {edir!r} != expected {str(module_dir)!r}"
                )
        except OSError as exc:
            raise ModuleCheckError(
                f"module {expected_module_id} probe directory field invalid: {exc}"
            ) from exc
    mods = payload.get("modules")
    if not isinstance(mods, list) or not mods:
        raise ModuleCheckError(f"module {expected_module_id} probe JSON missing non-empty 'modules' list")
    if not allow_legacy_zero_arg:
        # A23: In direct single-module mode (--module-check <dir> --expected-module <id> --json),
        # Phase 5B inspect.cpp emits strictly ONE row. Reject any extra distinct row!
        if len(mods) != 1:
            raise ModuleCheckError(
                f"module {expected_module_id} direct probe JSON must contain strictly 1 module row (got {len(mods)})"
            )
        sole = mods[0]
        if not isinstance(sole, Mapping):
            raise ModuleCheckError(f"module {expected_module_id} probe JSON contains non-object module row")
        raw_mid = sole.get("id")
        if not isinstance(raw_mid, str) or raw_mid != expected_module_id:
            raise ModuleCheckError(
                f"module {expected_module_id} direct probe JSON sole row id {raw_mid!r} != expected {expected_module_id!r}"
            )
        if sole.get("ok") is not True:
            err_detail = str(sole.get("error") or "ok=false")
            raise ModuleCheckError(
                f"module {expected_module_id} probe reported failure for {raw_mid!r}: {err_detail}"
            )
        return payload

    # Explicit non-production legacy zero-arg full-root compatibility mode (strictly separate from direct mode).
    seen_ids: set[str] = set()
    matched: List[Mapping[str, Any]] = []
    for m in mods:
        if not isinstance(m, Mapping):
            raise ModuleCheckError(f"module {expected_module_id} probe JSON contains non-object module row")
        raw_mid = m.get("id")
        if not isinstance(raw_mid, str) or not raw_mid:
            raise ModuleCheckError(f"module {expected_module_id} probe JSON module row missing string 'id'")
        if raw_mid in seen_ids:
            raise ModuleCheckError(
                f"module {expected_module_id} probe JSON contains duplicate module row for {raw_mid!r}"
            )
        seen_ids.add(raw_mid)
        if m.get("ok") is not True:
            err_detail = str(m.get("error") or "ok=false")
            raise ModuleCheckError(
                f"module {expected_module_id} probe reported failure for {raw_mid!r}: {err_detail}"
            )
        if raw_mid == expected_module_id:
            matched.append(m)
    if len(matched) != 1:
        raise ModuleCheckError(
            f"module {expected_module_id} probe JSON must confirm exactly one exact row for {expected_module_id!r} (got {len(matched)})"
        )
    return payload


def run_native_stage_root_module_check(
    binary: Path,
    modules_stage_root: Path,
    *,
    expected_modules: Sequence[str],
    timeout: float = 30.0,
    cancel_controller: Optional[DownloadCancelController] = None,
) -> Dict[str, Any]:
    """Run native exact-stage-root ``--module-check <modules_dir> --json`` matching R4-P0-01 (inspect.cpp:3364-3521)."""
    args = ["--module-check", str(modules_stage_root), "--json"]
    raw_out = _run_binary_probe(
        binary,
        args,
        timeout=timeout,
        label="modules stage root",
        cancel_controller=cancel_controller,
    )
    text = raw_out.strip()
    if not text:
        raise ModuleCheckError("modules stage root probe returned empty output (expected JSON)")
    try:
        payload = _strict_json_loads(text)
    except ValueError as exc:
        raise ModuleCheckError(f"modules stage root probe returned non-JSON output: {exc}") from exc
    if not isinstance(payload, dict):
        raise ModuleCheckError("modules stage root probe JSON must be an object")
    if payload.get("ok") is not True:
        err_msg = str(payload.get("error") or "module stage check returned ok=false")
        raise ModuleCheckError(f"modules stage root native check failed: {err_msg}")
    if payload.get("mode") != "installed_dir":
        raise ModuleCheckError(
            f"modules stage root probe mode {payload.get('mode')!r} != expected 'installed_dir'"
        )
    vdir = payload.get("verified_dir")
    edir = payload.get("expected_dir")
    if not isinstance(vdir, str) or not vdir.strip() or not isinstance(edir, str) or not edir.strip():
        raise ModuleCheckError("modules stage root probe JSON missing verified_dir or expected_dir")
    want_resolved = Path(modules_stage_root).resolve()
    if Path(vdir).resolve() != want_resolved or Path(edir).resolve() != want_resolved:
        raise ModuleCheckError(
            f"modules stage root probe dir mismatch: verified={vdir!r} expected={edir!r} want={str(modules_stage_root)!r}"
        )
    mods = payload.get("modules")
    if not isinstance(mods, list) or not mods:
        raise ModuleCheckError("modules stage root probe JSON missing non-empty 'modules' list")
    seen_ids: set[str] = set()
    for row in mods:
        if not isinstance(row, Mapping):
            raise ModuleCheckError("modules stage root probe JSON contains non-object module row")
        rid = row.get("id")
        if not isinstance(rid, str) or not rid or rid in seen_ids:
            raise ModuleCheckError(f"modules stage root probe JSON invalid or duplicate module id {rid!r}")
        seen_ids.add(rid)
        if row.get("ok") is not True:
            raise ModuleCheckError(f"modules stage root probe reported failure for {rid!r}: {row.get('error')!r}")
    want_set = {str(m) for m in expected_modules}
    if seen_ids != want_set:
        raise ModuleCheckError(
            f"modules stage root probe verified IDs {sorted(seen_ids)!r} != expected {sorted(want_set)!r}"
        )
    return payload


def run_native_builtin_inventory_check(
    binary: Path,
    *,
    expected_builtin_models: Sequence[str],
    timeout: float = 30.0,
    cancel_controller: Optional[DownloadCancelController] = None,
) -> Dict[str, Any]:
    """Run native ``--module-check --json`` and verify ``builtin_inventory`` covers every signed built-in model (M1)."""
    want_set = {str(m).strip() for m in expected_builtin_models if str(m).strip()}
    if not want_set:
        raise ModuleCheckError("built-in inventory probe requires non-empty expected_builtin_models")
    args = ["--module-check", "--json"]
    raw_out = _run_binary_probe(
        binary,
        args,
        timeout=timeout,
        label="builtin module inventory",
        cancel_controller=cancel_controller,
    )
    text = raw_out.strip()
    if not text:
        raise ModuleCheckError("builtin inventory probe returned empty output (expected JSON)")
    try:
        payload = _strict_json_loads(text)
    except ValueError as exc:
        raise ModuleCheckError(f"builtin inventory probe returned non-JSON output: {exc}") from exc
    if not isinstance(payload, dict):
        raise ModuleCheckError("builtin inventory probe JSON must be an object")
    if payload.get("ok") is not True:
        err_msg = str(payload.get("error") or "builtin inventory check returned ok=false")
        raise ModuleCheckError(f"builtin inventory native check failed: {err_msg}")
    if payload.get("mode") != "builtin_inventory":
        raise ModuleCheckError(
            f"builtin inventory probe mode {payload.get('mode')!r} != expected 'builtin_inventory'"
        )
    if payload.get("verified_dir") != "builtin" or payload.get("expected_dir") != "builtin":
        raise ModuleCheckError(
            f"builtin inventory probe dir fields invalid: verified={payload.get('verified_dir')!r} expected={payload.get('expected_dir')!r}"
        )
    mods = payload.get("modules")
    if not isinstance(mods, list) or not mods:
        raise ModuleCheckError("builtin inventory probe JSON missing non-empty 'modules' list")
    seen_ids: set[str] = set()
    for row in mods:
        if not isinstance(row, Mapping):
            raise ModuleCheckError("builtin inventory probe JSON contains non-object module row")
        rid = row.get("id")
        if not isinstance(rid, str) or not rid or rid in seen_ids:
            raise ModuleCheckError(f"builtin inventory probe JSON invalid or duplicate module id {rid!r}")
        try:
            _ri.validate_in_scope_model_id(rid)
        except _ri.ReleaseIndexError as exc:
            raise ModuleCheckError(f"builtin inventory probe reported out-of-scope model {rid!r}: {exc}") from exc
        seen_ids.add(rid)
        if row.get("ok") is not True:
            raise ModuleCheckError(f"builtin inventory probe reported failure for {rid!r}: {row.get('error')!r}")
        if "in_scope" in row and row.get("in_scope") is not True:
            raise ModuleCheckError(f"builtin inventory probe reported in_scope!=true for {rid!r}")
        if "positive_probe_ok" in row and row.get("positive_probe_ok") is not True:
            raise ModuleCheckError(f"builtin inventory probe reported positive_probe_ok!=true for {rid!r}")
        if "negative_probe_ok" in row and row.get("negative_probe_ok") is not True:
            raise ModuleCheckError(f"builtin inventory probe reported negative_probe_ok!=true for {rid!r}")
    missing = sorted(want_set - seen_ids)
    if missing:
        raise ModuleCheckError(
            f"builtin inventory probe missing declared built-in model(s): {', '.join(missing)} (reported: {sorted(seen_ids)!r})"
        )
    return payload


def validate_staged_modules_root(
    modules_root: Path,
    *,
    expected_modules: Sequence[str],
    platform_id: Optional[str] = None,
    require_catalogue: bool = False,
    require_libraries: bool = False,
) -> Optional[Dict[str, Any]]:
    """Validate pinned direct-child ``modules/`` stage layout matching native R4-P0-01 (inspect.cpp:3364-3521).

    - Refuses symlinked or non-directory stage root.
    - Refuses direct ``manifest.json`` and double-nested ``modules/modules/``.
    - Allows ONLY regular ``production-catalogue.json`` as a non-directory child of ``modules/`` and validates it.
    - Requires every expected module directory to be an immediate child ``modules/<id>/`` with zero subdirectories,
      zero symlinks, valid ``manifest.json``, and exact direct-child library ``maya-model-<id><ext>`` when required.
    """
    exp_list = sorted(str(m) for m in expected_modules)
    if not exp_list:
        if modules_root.is_symlink():
            raise ModuleCheckError(f"modules stage root is a symlink: {modules_root}")
        if modules_root.exists():
            if not modules_root.is_dir():
                raise ModuleCheckError(f"modules stage root is not a directory: {modules_root}")
            if (modules_root / "manifest.json").exists() or (modules_root / "manifest.json").is_symlink():
                raise ModuleCheckError(f"ambiguous direct manifest.json inside modules stage root: {modules_root}")
            if (modules_root / "modules").exists() or (modules_root / "modules").is_symlink():
                raise ModuleCheckError(f"refusing double-nested modules/modules/ directory: {modules_root / 'modules'}")
            cat_file = modules_root / _ri.PRODUCTION_CATALOGUE_FILENAME
            if cat_file.is_symlink():
                raise ModuleCheckError(f"symlinked {_ri.PRODUCTION_CATALOGUE_FILENAME} in {modules_root}")
            if cat_file.is_file():
                try:
                    _raw_cat, doc = _ri.read_bounded_json_file(
                        cat_file,
                        max_bytes=MANIFEST_MAX_BYTES,
                        label=_ri.PRODUCTION_CATALOGUE_FILENAME,
                    )
                    return _ri.validate_production_catalogue_doc(doc)
                except Exception as exc:
                    raise ModuleCheckError(
                        f"invalid {_ri.PRODUCTION_CATALOGUE_FILENAME} in {modules_root}: {exc}"
                    ) from exc
        if require_catalogue:
            raise ModuleCheckError(
                f"staged modules root is missing required {_ri.PRODUCTION_CATALOGUE_FILENAME}: {modules_root}"
            )
        return None

    if modules_root.is_symlink() or not modules_root.is_dir():
        raise ModuleCheckError(f"modules stage root is missing, symlinked, or not a directory: {modules_root}")
    if (modules_root / "manifest.json").exists() or (modules_root / "manifest.json").is_symlink():
        raise ModuleCheckError(
            f"ambiguous modules stage root contains direct manifest.json: {modules_root}"
        )
    if (modules_root / "modules").exists() or (modules_root / "modules").is_symlink():
        raise ModuleCheckError(
            f"refusing double-nested modules/modules/ directory: {modules_root / 'modules'}"
        )

    catalogue_doc: Optional[Dict[str, Any]] = None
    found_dirs: List[str] = []
    for child in sorted(modules_root.iterdir(), key=lambda p: p.name):
        if child.is_symlink():
            raise ModuleCheckError(f"refusing symlink entry in modules stage root: {child}")
        if child.is_dir():
            if child.name.startswith("."):
                raise ModuleCheckError(f"refusing unexpected hidden directory in modules stage root: {child}")
            found_dirs.append(child.name)
        elif child.is_file() and child.name == _ri.PRODUCTION_CATALOGUE_FILENAME:
            try:
                _raw_cat, cat_doc_parsed = _ri.read_bounded_json_file(
                    child,
                    max_bytes=MANIFEST_MAX_BYTES,
                    label=_ri.PRODUCTION_CATALOGUE_FILENAME,
                )
                catalogue_doc = _ri.validate_production_catalogue_doc(cat_doc_parsed)
            except Exception as exc:
                raise ModuleCheckError(
                    f"invalid {_ri.PRODUCTION_CATALOGUE_FILENAME} in {modules_root}: {exc}"
                ) from exc
        else:
            raise ModuleCheckError(
                f"refusing unsafe or unexpected non-directory entry in modules stage root: {child}"
            )

    if require_catalogue and catalogue_doc is None:
        raise ModuleCheckError(
            f"staged modules root is missing required {_ri.PRODUCTION_CATALOGUE_FILENAME}: {modules_root}"
        )
    if found_dirs != exp_list:
        raise ModuleCheckError(
            f"staged modules root directories {found_dirs!r} != expected {exp_list!r}"
        )

    eff_plat = _ri.normalize_platform_id(platform_id) if platform_id else _ri.current_platform_id()
    lib_ext = ".dll" if eff_plat.startswith("windows") else (".dylib" if eff_plat.startswith(("macos", "darwin")) else ".so")
    for mid in exp_list:
        _ri.validate_in_scope_model_id(mid)
        mdir = modules_root / mid
        if mdir.parent != modules_root:
            raise ModuleCheckError(f"module directory {mdir} is not a direct child of {modules_root}")
        expected_lib = f"maya-model-{mid}{lib_ext}"
        allowed_files = {"manifest.json", expected_lib, "catalog.json"}
        saw_manifest = False
        saw_lib = False
        for mchild in sorted(mdir.iterdir(), key=lambda p: p.name):
            if mchild.is_symlink() or not mchild.is_file():
                raise ModuleCheckError(
                    f"refusing non-regular, symlinked, or subdirectory entry inside module directory {mid!r}: {mchild}"
                )
            if mchild.name == "manifest.json":
                saw_manifest = True
            elif mchild.name == expected_lib:
                saw_lib = True
            elif require_libraries and mchild.name not in allowed_files:
                raise ModuleCheckError(
                    f"unapproved extra file inside production module directory {mid!r}: {mchild.name!r}"
                )
        if not saw_manifest:
            raise ModuleCheckError(f"module directory {mid!r} missing direct-child manifest.json")
        if require_libraries:
            validate_module_manifest(mdir, expected_module_id=mid, require_build_id=True, production=True)
            if not saw_lib:
                raise ModuleCheckError(
                    f"module directory {mid!r} missing required direct-child library {expected_lib!r}"
                )
    return catalogue_doc


def _slugify_model_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-_")
    return slug or "model"


def _has_gguf_magic(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(4) == b"GGUF"
    except OSError:
        return False


def _normalize_module_stage_dir(
    stage_dir: Path,
    module_id: str,
    *,
    expected_library_name: Optional[str] = None,
    require_library: bool = False,
) -> None:
    """Validate ONE recognized manifest root and its exact direct-child library BEFORE flattening (L1 P0-05).

    - Rejects dual manifests (never letting a root manifest short-circuit detection of a second manifest).
    - Accepts ONLY ``manifest.json`` (root) OR ``modules/<id>/manifest.json`` (nested).
    - Rejects combining a nested ``modules/<id>/manifest.json`` with root-level files (e.g. root ``maya-model-<id>.so``).
    - Verifies the exact direct-child platform library under the selected root BEFORE flattening.
    """
    all_manifests = sorted(
        p.relative_to(stage_dir).as_posix()
        for p in stage_dir.rglob("manifest.json")
        if p.is_file() or p.is_symlink()
    )
    if not all_manifests:
        raise ModuleCheckError(f"module {module_id!r} archive missing manifest.json")
    if len(all_manifests) > 1:
        raise ModuleCheckError(
            f"module {module_id!r} archive contains multiple manifests: {all_manifests!r}"
        )
    sole_manifest = all_manifests[0]
    nested_rel = f"modules/{module_id}/manifest.json"
    if sole_manifest not in ("manifest.json", nested_rel):
        raise ModuleCheckError(
            f"module {module_id!r} manifest at unsupported path {sole_manifest!r} "
            f"(expected 'manifest.json' or '{nested_rel}')"
        )

    all_files = sorted(
        p.relative_to(stage_dir).as_posix()
        for p in stage_dir.rglob("*")
        if p.is_file() or p.is_symlink()
    )
    if sole_manifest == nested_rel:
        nested_prefix = f"modules/{module_id}/"
        stray_outside = [rel for rel in all_files if not rel.startswith(nested_prefix)]
        if stray_outside:
            raise ModuleCheckError(
                f"module {module_id!r} nested archive mixes files outside '{nested_prefix}': "
                f"{stray_outside[:4]!r}"
            )
        selected_root = stage_dir / "modules" / module_id
    else:
        nested_libs = [
            rel for rel in all_files
            if "/" in rel and rel.lower().endswith((".so", ".dll", ".dylib"))
        ]
        if require_library and nested_libs:
            raise ModuleCheckError(
                f"module {module_id!r} root archive contains nested library outside manifest root: {nested_libs[:4]!r}"
            )
        selected_root = stage_dir

    if require_library and expected_library_name:
        lib_cand = selected_root / expected_library_name
        if lib_cand.is_symlink() or not lib_cand.is_file():
            raise ModuleCheckError(
                f"module {module_id!r} archive missing direct-child library {expected_library_name!r} "
                f"under selected manifest root ({sole_manifest!r}) before flattening"
            )
        allowed_prod_files = {"manifest.json", expected_library_name, "catalog.json"}
        for child_entry in sorted(selected_root.iterdir(), key=lambda p: p.name):
            if child_entry.is_symlink() or not child_entry.is_file():
                raise ModuleCheckError(
                    f"module {module_id!r} archive contains disallowed non-regular or subdirectory entry "
                    f"{child_entry.name!r} under selected manifest root ({sole_manifest!r})"
                )
            if child_entry.name not in allowed_prod_files:
                raise ModuleCheckError(
                    f"module {module_id!r} archive contains unapproved extra file {child_entry.name!r} "
                    f"(allowed: manifest.json, {expected_library_name}, optional catalog.json)"
                )

    if selected_root != stage_dir:
        for child in list(selected_root.iterdir()):
            dest = stage_dir / child.name
            if dest.exists() or dest.is_symlink():
                raise ModuleCheckError(
                    f"module {module_id!r} archive collision flattening {child.name!r}"
                )
            shutil.move(str(child), str(dest))
        shutil.rmtree(stage_dir / "modules", ignore_errors=True)


def _find_core_entrypoint(core_dir: Path, declared_entrypoint: Optional[str] = None) -> Optional[Path]:
    """Locate the native ``maya-core`` executable inside an extracted core directory."""
    if declared_entrypoint:
        cand = _safe_extract_member_path(core_dir, declared_entrypoint)
        if cand.is_file():
            return cand
    exe_names = ("maya-core.exe", "maya-core") if os.name == "nt" else ("maya-core", "maya-core.exe")
    for rel_prefix in ("", "bin"):
        for name in exe_names:
            cand = (core_dir / rel_prefix / name) if rel_prefix else (core_dir / name)
            if cand.is_file():
                return cand
    return None


class InstallManager:
    """Manages atomic versioned Maya Core, Pack & Module installations, rollback, model import, and offline bundles."""

    def __init__(
        self,
        data_dir: Union[str, os.PathLike[str]],
        *,
        public_key: Optional[PublicKeyInput] = None,
        engine_abi: Tuple[int, int] = (1, 0),
        download_config: Optional[DownloadConfig] = None,
        module_check_hook: Optional[ModuleCheckHook] = None,
        core_binary: Optional[Union[str, os.PathLike[str]]] = None,
        probe_timeout: Optional[float] = None,
        sleep_fn: SleepFn = time.sleep,
        force_pure_python_crypto: bool = False,
        cancel_controller: Optional[DownloadCancelController] = None,
        expected_repo: Optional[str] = None,
        production: bool = False,
        expected_platform: Optional[str] = None,
        allow_loopback_urls: bool = False,
        repo_api_url: str = _repo_id.REPO_ID_API_URL,
        require_repo_discovery: Optional[bool] = True,
        allow_legacy_zero_arg_module_check: bool = False,
    ) -> None:
        if production and allow_legacy_zero_arg_module_check:
            raise InstallError("allow_legacy_zero_arg_module_check is forbidden in production mode")
        self.data_dir = Path(data_dir)
        self.public_key = public_key
        self.engine_abi = engine_abi
        self.download_config = download_config or DownloadConfig()
        self.module_check_hook = module_check_hook
        self.core_binary = Path(core_binary) if core_binary is not None else None
        self.probe_timeout = 15.0 if probe_timeout is None else probe_timeout
        self.packs_probe_timeout = _packs_probe_timeout(probe_timeout)
        self.sleep_fn = sleep_fn
        self.force_pure_python_crypto = force_pure_python_crypto
        self.cancel_controller = cancel_controller if cancel_controller is not None else DownloadCancelController()
        self.expected_repo = expected_repo
        self.production = production
        self.expected_platform = expected_platform
        self.allow_loopback_urls = allow_loopback_urls
        self.repo_api_url = repo_api_url
        self.require_repo_discovery = require_repo_discovery
        self.allow_legacy_zero_arg_module_check = bool(allow_legacy_zero_arg_module_check)
        self._verified_repo_discovery: bool = False
        self._instance_rlock: threading.RLock = threading.RLock()
        self._in_exclusive_lock: int = 0
        self.last_ed25519_backend: Optional[str] = None

    def cancel_downloads(self, *, wait: bool = True, timeout: float = 10.0) -> int:
        """Cancel active downloads and reap children cleanly while waiting for lock release (#2245)."""
        return self.cancel_controller.cancel(wait=wait, timeout=timeout)

    @property
    def lock_path(self) -> Path:
        return shared_install_lock_path(self.data_dir)

    @property
    def releases_root(self) -> Path:
        return self.data_dir / "releases"

    @property
    def release_meta_root(self) -> Path:
        """External authenticated release metadata & inventories kept outside immutable payload dirs."""
        return self.data_dir / "release_meta"

    @property
    def quarantine_root(self) -> Path:
        return self.data_dir / "quarantine"

    def release_meta_path(self, release_key: str) -> Path:
        clean_key = _validate_version(release_key)
        return self.release_meta_root / f"{clean_key}.json"

    @property
    def active_release_path(self) -> Path:
        return self.data_dir / "active_release.json"

    @property
    def pending_commit_path(self) -> Path:
        """Crash-durable transaction journal written & synced inside .install.lock before commits (A04 / A06 / N08)."""
        return self.data_dir / PENDING_COMMIT_FILENAME

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Thread-safe, re-entrant per-instance wrapper around the cross-process .install.lock (N07 / N09)."""
        with self._instance_rlock:
            if self._in_exclusive_lock > 0:
                self._in_exclusive_lock += 1
                try:
                    yield
                finally:
                    self._in_exclusive_lock -= 1
                return
            with _exclusive_install_lock(self.lock_path):
                self._in_exclusive_lock += 1
                try:
                    yield
                finally:
                    self._in_exclusive_lock -= 1

    @staticmethod
    def _new_publication_id() -> str:
        """Generate a unique monotonic-prefixed publication identifier for every active_release write (A04)."""
        return f"{time.time_ns()}-{secrets.token_hex(8)}"

    def _write_pending_commit_journal_locked(
        self,
        *,
        targets: Sequence[Tuple[Any, ...]],
        active_prev_bytes: Optional[bytes] = None,
        active_expected_sha: Optional[str] = None,
        phase: str = "commit",
        tx_id: Optional[str] = None,
        replaced_paths: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Persist crash-durable undo/commit record BEFORE modifying any live state (A04 / A06 / R7-3)."""
        target_entries: List[Dict[str, Any]] = []
        for item in targets:
            p = Path(item[0])
            prev = item[1]
            new_sha = str(item[2])
            target_mode = item[3] if len(item) >= 4 else None
            rec: Dict[str, Any] = {
                "path": str(p),
                "existed": prev is not None,
                "prev_b64": base64.b64encode(prev).decode("ascii") if prev is not None else None,
                "prev_sha256": sha256_bytes(prev) if prev is not None else None,
                "new_sha256": new_sha,
            }
            if target_mode is not None:
                rec["mode"] = int(target_mode) & 0o777
                if (int(target_mode) & 0o777) == 0o600:
                    rec["target_kind"] = "managed_config"
            target_entries.append(rec)
        journal = {
            "schema": 1,
            "tx_id": tx_id or secrets.token_hex(8),
            "phase": str(phase),
            "started_at": _utc_now_iso(),
            "active_release_path": str(self.active_release_path),
            "active_existed": active_prev_bytes is not None,
            "active_prev_b64": base64.b64encode(active_prev_bytes).decode("ascii") if active_prev_bytes is not None else None,
            "active_prev_sha256": sha256_bytes(active_prev_bytes) if active_prev_bytes is not None else None,
            "active_expected_sha256": active_expected_sha,
            "replaced_paths": [str(p) for p in replaced_paths],
            "targets": target_entries,
        }
        # R7-3: Journal embeds prior managed config bytes (which may include MCP secrets), so write 0o600 on POSIX.
        atomic_write_json(self.pending_commit_path, journal, mode=0o600)
        return journal

    def _mark_pending_commit_rollback_locked(
        self,
        journal_doc: Mapping[str, Any],
        *,
        replaced_paths: Sequence[str] = (),
    ) -> bool:
        """Persist intended rollback direction BEFORE reversing a combined commit (A06 / R7-3)."""
        updated = dict(journal_doc)
        updated["phase"] = "rollback"
        updated["replaced_paths"] = [str(p) for p in replaced_paths]
        updated["rollback_started_at"] = _utc_now_iso()
        try:
            atomic_write_json(self.pending_commit_path, updated, mode=0o600)
            return True
        except OSError:
            return False

    def _clear_pending_commit_journal_locked(self, *, affected_parents: Sequence[Path] = ()) -> None:
        """Sync ALL affected parent directories BEFORE removing .pending_commit.json (A06)."""
        parents_to_sync: List[Path] = []
        seen_p: set[str] = set()
        for p in affected_parents:
            key = str(p)
            if key not in seen_p and p.is_dir():
                seen_p.add(key)
                parents_to_sync.append(p)
        for p in sorted(parents_to_sync, key=lambda x: str(x)):
            _fsync_dir(p)
        if self.pending_commit_path.exists() or self.pending_commit_path.is_symlink():
            self.pending_commit_path.unlink()
            _fsync_dir(self.pending_commit_path.parent)

    @staticmethod
    def _inspect_reconcile_path_state(path: Path, *, label: str) -> Tuple[str, Optional[str]]:
        """Distinguish genuinely absent vs readable regular file vs unreadable/symlink error (A06)."""
        import stat as _stat

        try:
            st = path.lstat()
        except FileNotFoundError:
            return "absent", None
        except OSError as exc:
            raise InstallError(f"cannot stat {label} ({path}) during crash recovery: {exc}") from exc
        if _stat.S_ISLNK(st.st_mode) or not _stat.S_ISREG(st.st_mode):
            raise InstallError(f"refusing crash recovery on symlink or non-regular {label}: {path}")
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise InstallError(f"cannot read {label} ({path}) during crash recovery: {exc}") from exc
        return "present", sha256_bytes(raw)

    def _is_legacy_managed_config_target(self, target_path: Path, prev_raw: Optional[bytes]) -> bool:
        """Recognize managed model config paths in pre-R8 schema-1 journals that omitted mode/target_kind (R7-3)."""
        if target_path.suffix.lower() != ".json":
            return False
        if target_path.name in ("library.json", "selected_model.json", "active_release.json"):
            return False
        try:
            from ..paths import resolve_paths as _resolve_paths

            parent_res = target_path.parent.resolve()
            for candidate_dir in (
                _resolve_paths(data_dir=self.data_dir).managed_configs_dir,
                _resolve_paths().managed_configs_dir,
            ):
                try:
                    if parent_res == candidate_dir.resolve():
                        return True
                except OSError:
                    pass
        except Exception:
            pass
        if target_path.parent.name in ("models", "configs"):
            return True
        if prev_raw is not None:
            try:
                prev_doc = _strict_json_loads(prev_raw.decode("utf-8"))
                if isinstance(prev_doc, Mapping) and (
                    "model_path" in prev_doc
                    or any(k in prev_doc for k in ("mcp_servers", "mcp", "mcpServers"))
                ):
                    return True
            except Exception:
                pass
        return False

    def _reconcile_pending_commit_locked(self) -> bool:
        """Reconcile any crash-interrupted publication inside .install.lock (A04 / A06).

        - Respects persisted ``phase`` ('commit' vs 'rollback') so failed pointer undo +
          restored targets NEVER traps reopen in permanent inconsistency.
        - Distinguishes unreadable files from genuinely absent files (failing closed on I/O errors).
        - Verifies EVERY target hash in BOTH commit-complete and rollback branches.
        - Refuses to overwrite or unlink ANY target (or active_release.json) whose observed
          generation matches neither the pre-commit nor the target transaction.
        - Syncs EVERY affected parent directory on retry even when bytes or absence are already
          restored, BEFORE clearing ``.pending_commit.json``.
        - Preserves ``.pending_commit.json`` intact whenever recovery or syncing fails.
        """
        jp = self.pending_commit_path
        if not jp.exists() and not jp.is_symlink():
            return False
        if jp.is_symlink() or not jp.is_file():
            raise InstallError(f"corrupt or symlinked pending commit journal at {jp}")
        doc = _read_json_file(jp, max_bytes=16 * 1024 * 1024, what="pending commit journal")
        if not isinstance(doc, Mapping) or doc.get("schema") != 1:
            raise InstallError(f"malformed pending commit journal at {jp}")

        phase = str(doc.get("phase") or "commit").strip().lower()
        if phase not in ("commit", "rollback"):
            raise InstallError(f"unsupported pending commit journal phase {phase!r} at {jp}")

        raw_targets = doc.get("targets")
        if raw_targets is None:
            raw_targets = []
        if not isinstance(raw_targets, list):
            raise InstallError(f"malformed pending commit journal targets at {jp}")

        # Parse and validate all journal entries BEFORE inspecting or mutating disk.
        parsed_targets: List[Tuple[Path, bool, Optional[bytes], Optional[str], str, Optional[int]]] = []
        for rec in raw_targets:
            if not isinstance(rec, Mapping):
                raise InstallError(f"malformed target entry in pending commit journal at {jp}")
            raw_p = str(rec.get("path") or "").strip()
            nsha = str(rec.get("new_sha256") or "").strip().lower()
            if not raw_p or len(nsha) != 64:
                raise InstallError(f"incomplete target entry in pending commit journal at {jp}")
            existed = bool(rec.get("existed", False))
            prev_raw: Optional[bytes] = None
            psha: Optional[str] = None
            if existed:
                b64 = rec.get("prev_b64")
                psha = str(rec.get("prev_sha256") or "").strip().lower()
                if not isinstance(b64, str) or len(psha) != 64:
                    raise InstallError(f"missing prev_b64/prev_sha256 for {raw_p} in pending commit journal")
                try:
                    prev_raw = base64.b64decode(b64.encode("ascii"))
                except Exception as exc:
                    raise InstallError(f"corrupt prev_b64 for {raw_p} in pending commit journal: {exc}") from exc
                if sha256_bytes(prev_raw) != psha:
                    raise InstallError(f"journal prev_sha256 mismatch for {raw_p}")
            restore_mode: Optional[int] = None
            raw_mode = rec.get("mode")
            if isinstance(raw_mode, int) and not isinstance(raw_mode, bool) and 0 < raw_mode <= 0o777:
                restore_mode = int(raw_mode) & 0o777
            elif str(rec.get("target_kind") or "").strip() == "managed_config":
                restore_mode = 0o600
            elif self._is_legacy_managed_config_target(Path(raw_p), prev_raw):
                # Backward compatibility for pre-R8 journals whose managed config entry omitted mode/target_kind.
                restore_mode = 0o600
            parsed_targets.append((Path(raw_p), existed, prev_raw, psha, nsha, restore_mode))

        active_exp_sha = doc.get("active_expected_sha256")
        has_active_commit = isinstance(active_exp_sha, str) and len(active_exp_sha.strip()) == 64
        active_exp_norm = active_exp_sha.strip().lower() if has_active_commit else ""
        active_existed = bool(doc.get("active_existed", False))
        active_prev_raw: Optional[bytes] = None
        active_prev_sha: Optional[str] = None
        if has_active_commit and active_existed:
            ab64 = doc.get("active_prev_b64")
            apsha = str(doc.get("active_prev_sha256") or "").strip().lower()
            if not isinstance(ab64, str) or len(apsha) != 64:
                raise InstallError("missing active_prev_b64/active_prev_sha256 in pending commit journal")
            try:
                active_prev_raw = base64.b64decode(ab64.encode("ascii"))
            except Exception as exc:
                raise InstallError(f"corrupt active_prev_b64 in pending commit journal: {exc}") from exc
            if sha256_bytes(active_prev_raw) != apsha:
                raise InstallError("journal active_prev_sha256 mismatch")
            active_prev_sha = apsha

        affected_parents: List[Path] = []
        for tp, *_ in parsed_targets:
            affected_parents.append(tp.parent)
        if has_active_commit:
            affected_parents.append(self.active_release_path.parent)

        # Inspect observed disk state of EVERY target AND active_release.json (distinguishing unreadable from absent!).
        target_observations: List[Tuple[Path, bool, Optional[bytes], Optional[str], str, Optional[int], str, Optional[str], bool, bool]] = []
        for tp, existed, prev_raw, psha, nsha, restore_mode in parsed_targets:
            obs_state, obs_sha = self._inspect_reconcile_path_state(tp, label=f"target {tp.name}")
            matches_new = (obs_state == "present" and obs_sha == nsha)
            matches_prev = (
                (not existed and obs_state == "absent")
                or (existed and obs_state == "present" and obs_sha == psha)
            )
            target_observations.append((tp, existed, prev_raw, psha, nsha, restore_mode, obs_state, obs_sha, matches_prev, matches_new))

        active_matches_new = False
        active_matches_prev = False
        if has_active_commit:
            a_state, a_obs_sha = self._inspect_reconcile_path_state(self.active_release_path, label="active_release.json")
            active_matches_new = (a_state == "present" and a_obs_sha == active_exp_norm)
            active_matches_prev = (
                (not active_existed and a_state == "absent")
                or (active_existed and a_state == "present" and a_obs_sha == active_prev_sha)
            )

        all_targets_match_new = bool(target_observations) and all(item[9] for item in target_observations)

        def _ensure_committed_target_modes() -> None:
            if os.name == "nt":
                return
            for tp, _ex, _pr, _ps, _ns, r_mode, _os, _osha, _mp, _mn in target_observations:
                if r_mode is not None and tp.is_file() and not tp.is_symlink():
                    os.chmod(tp, r_mode)

        # Commit-complete branch (ONLY when phase == 'commit'): verify pointer + EVERY target hash + sync ALL parents!
        if phase == "commit":
            if has_active_commit:
                if active_matches_new:
                    if (not target_observations) or all_targets_match_new:
                        _ensure_committed_target_modes()
                        self._clear_pending_commit_journal_locked(affected_parents=affected_parents)
                        return True
                    # If any target is an UNRELATED generation, refuse; if all targets are in {prev, new},
                    # this represents a legacy/unpersisted interrupted rollback where targets were already
                    # rolled back while pointer undo had not yet completed, so fall through to rollback!
                    unrelated_in_commit = [
                        str(item[0]) for item in target_observations if not (item[8] or item[9])
                    ]
                    if unrelated_in_commit:
                        raise InstallError(
                            "pending commit journal inconsistent: active_release.json matches commit point, "
                            f"but target file(s) contain unrelated generation(s): {', '.join(unrelated_in_commit)}"
                        )
            elif all_targets_match_new:
                _ensure_committed_target_modes()
                self._clear_pending_commit_journal_locked(affected_parents=affected_parents)
                return True

        # Rollback branch: REFUSE to overwrite or unlink ANY file matching neither prev nor target generation!
        unrelated: List[str] = []
        if has_active_commit and not (active_matches_prev or active_matches_new):
            unrelated.append(str(self.active_release_path))
        for tp, _ex, _pr, _ps, _ns, _rm, _os, _osha, m_prev, m_new in target_observations:
            if not (m_prev or m_new):
                unrelated.append(str(tp))
        if unrelated:
            raise InstallError(
                "refusing crash-recovery overwrite of unrelated generation(s) matching neither pre-commit nor target: "
                + ", ".join(unrelated)
            )

        # All observed files strictly belong to {prev, new}; durably roll back active pointer first, then targets,
        # AND sync EVERY affected parent directory on retry even when bytes or absence are already restored (A06)!
        errors: List[str] = []
        if has_active_commit:
            if not active_matches_prev:
                if active_existed:
                    assert active_prev_raw is not None and active_prev_sha is not None
                    try:
                        atomic_write_bytes(self.active_release_path, active_prev_raw)
                    except OSError as exc:
                        errors.append(f"failed to durably restore active_release.json: {exc}")
                    else:
                        if not self.active_release_path.is_file() or sha256_bytes(self.active_release_path.read_bytes()) != active_prev_sha:
                            errors.append("restored active_release.json digest mismatch")
                else:
                    try:
                        if self.active_release_path.is_file() or self.active_release_path.is_symlink():
                            self.active_release_path.unlink()
                        _fsync_dir(self.active_release_path.parent)
                        if self.active_release_path.exists() or self.active_release_path.is_symlink():
                            errors.append("failed to unlink active_release.json")
                    except OSError as exc:
                        errors.append(f"failed to durably unlink active_release.json: {exc}")
            else:
                # Even if active_release.json bytes/absence are already restored, sync parent directory!
                try:
                    _fsync_dir(self.active_release_path.parent)
                except OSError as exc:
                    errors.append(f"failed to sync parent directory of active_release.json: {exc}")

        for tp, existed, prev_raw, psha, _nsha, restore_mode, obs_state, _obs_sha, m_prev, _m_new in reversed(target_observations):
            if m_prev:
                # A06 / R7-3: NEVER skip parent dir fsync or POSIX mode restoration on retry when bytes are already restored!
                try:
                    if existed and restore_mode is not None and os.name != "nt" and tp.is_file() and not tp.is_symlink():
                        os.chmod(tp, restore_mode)
                    if tp.parent.is_dir():
                        _fsync_dir(tp.parent)
                except OSError as exc:
                    errors.append(f"failed to sync parent directory of {tp}: {exc}")
                continue
            if existed:
                assert prev_raw is not None and psha is not None
                try:
                    atomic_write_bytes(tp, prev_raw, mode=restore_mode)
                except OSError as exc:
                    errors.append(f"failed to durably restore {tp}: {exc}")
                    continue
                if not tp.is_file() or sha256_bytes(tp.read_bytes()) != psha:
                    errors.append(f"restored digest verification failed for {tp}")
            else:
                try:
                    if obs_state != "absent" and (tp.is_file() or tp.is_symlink()):
                        tp.unlink()
                    if tp.parent.is_dir():
                        _fsync_dir(tp.parent)
                    if tp.exists() or tp.is_symlink():
                        errors.append(f"failed to unlink {tp}")
                except OSError as exc:
                    errors.append(f"failed to durably unlink {tp}: {exc}")

        if errors:
            # A06: NEVER delete .pending_commit.json if undo or parent sync failed!
            raise InstallError("incomplete crash-recovery reconciliation: " + "; ".join(errors))
        self._clear_pending_commit_journal_locked(affected_parents=affected_parents)
        return True

    def reconcile_pending_commit(self) -> bool:
        """Reconcile any leftover ``.pending_commit.json`` journal on reopen after interruption (A06 / N07)."""
        with self._instance_rlock:
            if not self.pending_commit_path.exists() and not self.pending_commit_path.is_symlink():
                return False
            with self._locked():
                return self._reconcile_pending_commit_locked()

    def rollback_activation_receipt(self, receipt: Mapping[str, Any]) -> Dict[str, Any]:
        """Conditionally roll back ``active_release.json`` under ``.install.lock`` ONLY if observed digest & publication_id match receipt (A04).

        - Schema >= 2 receipts REQUIRE BOTH non-empty ``publication_id`` AND 64-hex ``published_digest``
          to be present and BOTH to match live ``active_release.json``.
        - Explicit legacy digest-only handling is retained ONLY for legacy (schema absent or 1) receipts
          without a ``publication_id``.
        - Handles prepared-before-pointer-write receipts cleanly (``already_at_predecessor`` / ``skipped_absent``).
        - Preserves any newer concurrent generation untouched (``skipped_newer_generation``).
        """
        def _extract_strict_pub_id(doc: Mapping[str, Any]) -> Tuple[Optional[str], bool]:
            """Strictly extract JSON string ``publication_id`` without coercing booleans/numbers/containers (A04).

            Returns ``(cleaned_str_or_None, is_malformed)``.
            - Absent key -> ``(None, False)``
            - Non-empty string -> ``(cleaned, False)``
            - Explicit null, bool, int, float, list, dict, or blank string -> ``(None, True)``
            """
            if "publication_id" not in doc:
                return None, False
            raw_pid = doc["publication_id"]
            if not isinstance(raw_pid, str):
                return None, True
            cleaned = raw_pid.strip()
            if not cleaned:
                return None, True
            return cleaned, False

        if not isinstance(receipt, Mapping):
            raise RollbackError("activation receipt must be a JSON object")
        raw_pub_digest = receipt.get("published_digest")
        published_digest = raw_pub_digest.strip().lower() if isinstance(raw_pub_digest, str) else ""
        if len(published_digest) != 64 or any(c not in "0123456789abcdef" for c in published_digest):
            raise RollbackError("activation receipt missing valid 64-hex published_digest; refusing unconditional undo")
        # A04: Distinguish absent "schema" key from explicit JSON null!
        # Allow legacy digest-only receipt handling ONLY when "schema" key is absent or exact integer 1.
        if "schema" not in receipt:
            is_legacy_schema = True
            raw_schema = None
        else:
            raw_schema = receipt["schema"]
            if type(raw_schema) is int and raw_schema == 1:
                is_legacy_schema = True
            elif type(raw_schema) is int and raw_schema >= 2:
                is_legacy_schema = False
            else:
                raise RollbackError(
                    f"malformed or unsupported activation receipt schema {raw_schema!r} "
                    "(expected absent, 1, or integer >= 2)"
                )
        receipt_pub_id, receipt_pub_malformed = _extract_strict_pub_id(receipt)
        if receipt_pub_malformed:
            raise RollbackError(
                f"activation receipt has malformed publication_id {receipt.get('publication_id')!r} "
                "(must be a non-empty JSON string)"
            )
        expected_pub_id = receipt_pub_id or ""
        if not is_legacy_schema and not expected_pub_id:
            raise RollbackError(f"schema {raw_schema} activation receipt missing required non-empty publication_id")
        legacy_digest_only = is_legacy_schema and (not expected_pub_id)

        had_predecessor = bool(receipt.get("had_predecessor", False))
        pred_b64 = receipt.get("predecessor_bytes_b64")
        raw_pred_sha = receipt.get("predecessor_sha256")
        pred_sha = raw_pred_sha.strip().lower() if isinstance(raw_pred_sha, str) else ""
        pred_bytes: Optional[bytes] = None
        pred_pub_id = ""
        pred_pub_malformed = False
        if had_predecessor:
            if not isinstance(pred_b64, str) or not pred_b64 or len(pred_sha) != 64:
                raise RollbackError("activation receipt missing valid predecessor bytes or digest")
            try:
                pred_bytes = base64.b64decode(pred_b64.encode("ascii"))
            except Exception as exc:
                raise RollbackError(f"corrupt predecessor bytes in activation receipt: {exc}") from exc
            if sha256_bytes(pred_bytes) != pred_sha:
                raise RollbackError("activation receipt predecessor digest mismatch")
            try:
                pred_doc = _strict_json_loads(pred_bytes.decode("utf-8"))
            except Exception:
                pred_doc = None
            if not isinstance(pred_doc, Mapping):
                pred_pub_malformed = True
            else:
                p_pid, p_malformed = _extract_strict_pub_id(pred_doc)
                if p_malformed:
                    pred_pub_malformed = True
                    pred_pub_id = ""
                else:
                    pred_pub_id = p_pid or ""

        def _check_valid_supersession_locked(
            obs_digest: str,
            obs_pub_id: str = "",
            *,
            obs_pub_malformed: bool = False,
        ) -> Dict[str, Any]:
            """Authorize cleanup for a differing pointer ONLY when a distinct valid successor publication verifies cleanly (A04)."""
            if obs_pub_malformed:
                return {
                    "action": "unverified_replacement",
                    "restored": False,
                    "classified": False,
                    "cleanup_authorized": False,
                    "verified_supersession": False,
                    "observed_digest": obs_digest,
                    "expected_digest": published_digest,
                    "observed_publication_id": "",
                    "expected_publication_id": expected_pub_id,
                    "verification_error": "live active_release.json has malformed non-string or blank publication_id",
                    "legacy_digest_only": legacy_digest_only,
                }
            if not legacy_digest_only:
                if not obs_pub_id or obs_pub_id == expected_pub_id or (pred_pub_id and obs_pub_id == pred_pub_id):
                    return {
                        "action": "unverified_replacement",
                        "restored": False,
                        "classified": False,
                        "cleanup_authorized": False,
                        "verified_supersession": False,
                        "observed_digest": obs_digest,
                        "expected_digest": published_digest,
                        "observed_publication_id": obs_pub_id,
                        "expected_publication_id": expected_pub_id,
                        "verification_error": "live active_release.json lacks a distinct successor publication_id",
                        "legacy_digest_only": False,
                    }
            try:
                self.verify_active_release(probe_binary=False)
            except Exception as vexc:
                out_unv: Dict[str, Any] = {
                    "action": "unverified_replacement",
                    "restored": False,
                    "classified": False,
                    "cleanup_authorized": False,
                    "verified_supersession": False,
                    "observed_digest": obs_digest,
                    "expected_digest": published_digest,
                    "verification_error": str(vexc),
                    "legacy_digest_only": legacy_digest_only,
                }
                if obs_pub_id or not legacy_digest_only:
                    out_unv["observed_publication_id"] = obs_pub_id
                    out_unv["expected_publication_id"] = expected_pub_id
                return out_unv
            out_ok: Dict[str, Any] = {
                "action": "skipped_newer_generation",
                "restored": False,
                "classified": True,
                "cleanup_authorized": True,
                "verified_supersession": True,
                "observed_digest": obs_digest,
                "expected_digest": published_digest,
                "legacy_digest_only": legacy_digest_only,
            }
            if obs_pub_id or not legacy_digest_only:
                out_ok["observed_publication_id"] = obs_pub_id
                out_ok["expected_publication_id"] = expected_pub_id
            return out_ok

        with self._locked():
            self._reconcile_pending_commit_locked()
            if self.active_release_path.is_symlink():
                raise RollbackError(f"refusing rollback on symlinked active_release.json: {self.active_release_path}")
            if not self.active_release_path.is_file():
                if not had_predecessor:
                    return {
                        "action": "already_at_predecessor",
                        "restored": False,
                        "classified": True,
                        "cleanup_authorized": True,
                        "legacy_digest_only": legacy_digest_only,
                    }
                # A04: Pointer is absent while we hold a saved predecessor -> NEVER authorize cleanup!
                return {
                    "action": "skipped_absent",
                    "restored": False,
                    "classified": False,
                    "cleanup_authorized": False,
                    "legacy_digest_only": legacy_digest_only,
                }
            cur_bytes = self.active_release_path.read_bytes()
            cur_digest = sha256_bytes(cur_bytes)

            # A04: Strictly validate publication_id JSON type BEFORE comparing or calling _check_valid_supersession_locked!
            # NEVER coerce JSON booleans/numbers/lists/dicts/null with str(...).
            cur_doc: Optional[Mapping[str, Any]] = None
            try:
                parsed_cur = _strict_json_loads(cur_bytes.decode("utf-8"))
                if isinstance(parsed_cur, Mapping):
                    cur_doc = parsed_cur
            except Exception:
                cur_doc = None
            if cur_doc is None:
                obs_pub_id = ""
                obs_pub_malformed = True
            else:
                obs_pub_id_opt, obs_pub_malformed = _extract_strict_pub_id(cur_doc)
                obs_pub_id = obs_pub_id_opt or ""

            if not legacy_digest_only:
                if (not obs_pub_malformed) and obs_pub_id == expected_pub_id and cur_digest != published_digest:
                    return {
                        "action": "inconsistent_publication_digest",
                        "restored": False,
                        "classified": False,
                        "cleanup_authorized": False,
                        "verified_supersession": False,
                        "observed_digest": cur_digest,
                        "expected_digest": published_digest,
                        "observed_publication_id": obs_pub_id,
                        "expected_publication_id": expected_pub_id,
                        "legacy_digest_only": False,
                    }
                if cur_digest == published_digest and (obs_pub_malformed or obs_pub_id != expected_pub_id):
                    return {
                        "action": "inconsistent_publication_identity",
                        "restored": False,
                        "classified": False,
                        "cleanup_authorized": False,
                        "verified_supersession": False,
                        "observed_digest": cur_digest,
                        "expected_digest": published_digest,
                        "observed_publication_id": obs_pub_id,
                        "expected_publication_id": expected_pub_id,
                        "legacy_digest_only": False,
                    }

            if cur_digest != published_digest:
                if had_predecessor and cur_digest == pred_sha:
                    if pred_pub_malformed or obs_pub_malformed:
                        return {
                            "action": "malformed_predecessor_publication_id",
                            "restored": False,
                            "classified": False,
                            "cleanup_authorized": False,
                            "verified_supersession": False,
                            "observed_digest": cur_digest,
                            "expected_digest": published_digest,
                            "observed_publication_id": obs_pub_id,
                            "expected_publication_id": expected_pub_id,
                            "verification_error": "predecessor active_release.json has malformed non-string or blank publication_id",
                            "legacy_digest_only": legacy_digest_only,
                        }
                    return {
                        "action": "already_at_predecessor",
                        "restored": False,
                        "classified": True,
                        "cleanup_authorized": True,
                        "observed_digest": cur_digest,
                        "expected_digest": published_digest,
                        "legacy_digest_only": legacy_digest_only,
                    }
                return _check_valid_supersession_locked(
                    cur_digest,
                    obs_pub_id=obs_pub_id,
                    obs_pub_malformed=obs_pub_malformed,
                )
            if had_predecessor and pred_bytes is not None:
                atomic_write_bytes(self.active_release_path, pred_bytes)
                if not self.active_release_path.is_file() or sha256_bytes(self.active_release_path.read_bytes()) != pred_sha:
                    raise RollbackError("restored active_release.json digest verification failed")
                if pred_pub_malformed:
                    return {
                        "action": "restored_malformed_predecessor",
                        "restored": True,
                        "classified": False,
                        "cleanup_authorized": False,
                        "observed_digest": pred_sha,
                        "expected_digest": published_digest,
                        "verification_error": "restored predecessor active_release.json has malformed non-string or blank publication_id; retaining backups",
                        "legacy_digest_only": legacy_digest_only,
                    }
                return {
                    "action": "restored_predecessor",
                    "restored": True,
                    "classified": True,
                    "cleanup_authorized": True,
                    "legacy_digest_only": legacy_digest_only,
                }
            self.active_release_path.unlink()
            _fsync_dir(self.active_release_path.parent)
            if self.active_release_path.exists():
                raise RollbackError("failed to remove newly published active_release.json")
            return {
                "action": "removed_new",
                "restored": True,
                "classified": True,
                "cleanup_authorized": True,
                "legacy_digest_only": legacy_digest_only,
            }

    @property
    def active_discovery_dir(self) -> Path:
        """Derived discovery root pointing directly to the single authenticated active release's modules directory (P0-06 / M3)."""
        rel = self.get_active_release()
        if rel is not None:
            info = self.verify_active_release(probe_binary=False)
            return Path(info.get("active_modules_dir") or (Path(info["core_binary"]).parent / "modules"))
        return self.data_dir / "active"

    @property
    def core_root(self) -> Path:
        return self.data_dir / "core"

    @property
    def core_current_path(self) -> Path:
        return self.core_root.joinpath("current.json")

    @property
    def modules_root(self) -> Path:
        return self.data_dir / "modules"

    @property
    def library_path(self) -> Path:
        return self.data_dir / "library.json"

    @property
    def downloads_dir(self) -> Path:
        return self.data_dir / "downloads"

    def release_version_dir(self, version: str) -> Path:
        return self.releases_root / _validate_version(version)

    def get_active_release(self) -> Optional[Dict[str, Any]]:
        """Read ``active_release.json`` after reconciling any crash-interrupted commit journal (A06 / A18 / N07)."""
        with self._instance_rlock:
            self.reconcile_pending_commit()
            if self.active_release_path.is_symlink():
                raise InstallError(f"refusing symlinked active_release.json at {self.active_release_path}")
            if not self.active_release_path.exists():
                return None
            if not self.active_release_path.is_file():
                raise InstallError(f"active_release.json is not a regular file: {self.active_release_path}")
            data = _read_json_file(self.active_release_path, what="active_release.json")
            if not isinstance(data, dict):
                raise InstallError(f"corrupt active_release.json at {self.active_release_path}")
            return data

    def _resolve_core_build_mode_from_meta(
        self,
        meta_doc: Mapping[str, Any],
        *,
        signed_index: Optional[Mapping[str, Any]] = None,
        label: str = "release",
    ) -> str:
        """Resolve and cross-check verified core build mode (``modular`` or ``builtin``, M1)."""
        rel_ver = str(meta_doc.get("version") or "")
        idx_ref = signed_index if signed_index is not None else meta_doc.get("signed_index")
        signed_mode: Optional[str] = None
        if isinstance(idx_ref, Mapping) and rel_ver:
            try:
                signed_mode = _ri.extract_core_build_mode(idx_ref, rel_ver)
            except _ri.ReleaseIndexError as exc:
                raise InstallError(f"{label} signed_index invalid core_build_mode: {exc}") from exc
        raw_meta_mode = meta_doc.get("core_build_mode")
        meta_mode: Optional[str] = None
        if raw_meta_mode is not None:
            try:
                meta_mode = _ri.normalize_core_build_mode(raw_meta_mode)
            except _ri.ReleaseIndexError as exc:
                raise InstallError(f"{label} metadata invalid core_build_mode: {exc}") from exc
        if signed_mode is not None and meta_mode is not None and signed_mode != meta_mode:
            raise InstallError(
                f"{label} core_build_mode {meta_mode!r} disagrees with retained signed_index {signed_mode!r}"
            )
        if signed_mode is not None:
            return signed_mode
        if meta_mode is not None:
            return meta_mode
        return _ri.CORE_BUILD_MODE_MODULAR

    def _resolve_builtin_models_from_meta(
        self,
        meta_doc: Mapping[str, Any],
        *,
        signed_index: Optional[Mapping[str, Any]] = None,
        core_build_mode: Optional[str] = None,
        label: str = "release",
    ) -> Tuple[str, ...]:
        """Resolve and cross-check verified ``builtin_models`` against metadata and retained signed_index (M1)."""
        rel_ver = str(meta_doc.get("version") or "")
        idx_ref = signed_index if signed_index is not None else meta_doc.get("signed_index")
        eff_mode = (
            _ri.normalize_core_build_mode(core_build_mode)
            if core_build_mode is not None
            else self._resolve_core_build_mode_from_meta(meta_doc, signed_index=idx_ref, label=label)
        )
        is_builtin = eff_mode == _ri.CORE_BUILD_MODE_BUILTIN
        signed_bm: Optional[Tuple[str, ...]] = None
        if isinstance(idx_ref, Mapping) and rel_ver:
            try:
                signed_bm = _ri.extract_builtin_models(
                    idx_ref,
                    rel_ver,
                    require_for_builtin=(self.production and is_builtin),
                )
            except _ri.ReleaseIndexError as exc:
                raise InstallError(f"{label} signed_index invalid builtin_models: {exc}") from exc
        has_meta_bm = "builtin_models" in meta_doc and meta_doc.get("builtin_models") is not None
        meta_bm: Optional[Tuple[str, ...]] = None
        if has_meta_bm:
            try:
                meta_bm = _ri.normalize_builtin_models(
                    meta_doc.get("builtin_models"),
                    core_build_mode=eff_mode,
                    require_non_empty_for_builtin=(self.production and is_builtin),
                )
            except _ri.ReleaseIndexError as exc:
                raise InstallError(f"{label} metadata invalid builtin_models: {exc}") from exc
        if not is_builtin:
            return ()
        if signed_bm is not None and meta_bm is not None and signed_bm != meta_bm:
            raise InstallError(
                f"{label} builtin_models {list(meta_bm)!r} disagrees with retained signed_index {list(signed_bm)!r}"
            )
        if self.production and is_builtin and meta_bm is None and signed_bm is None:
            raise InstallError(f"{label} built-in production metadata is missing required builtin_models")
        if signed_bm is not None:
            if self.production and not has_meta_bm:
                raise InstallError(f"{label} built-in production metadata is missing retained builtin_models")
            return signed_bm
        if meta_bm is not None:
            return meta_bm
        return ()

    def _verify_core_manifest_mode_and_builtins(
        self,
        rel_dir: Path,
        *,
        version: str,
        core_build_mode: str,
        builtin_models: Sequence[str],
        label: str,
    ) -> None:
        """Verify extracted ``core_manifest.json`` agrees with verified mode and built-in model IDs (0 subprocesses, M1)."""
        manifest_path = rel_dir / "core_manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            if self.production:
                raise InstallError(f"{label} is missing regular core_manifest.json")
            return
        loaded = _read_json_file(manifest_path, what="core_manifest.json")
        if not isinstance(loaded, dict):
            raise InstallError(f"{label} core_manifest.json must be a JSON object")
        if "version" in loaded and str(loaded["version"]) != str(version):
            raise InstallError(f"{label} core_manifest.json version {loaded['version']!r} != {version!r}")
        raw_cm_mode = loaded.get("core_build_mode")
        if raw_cm_mode is not None:
            try:
                cm_mode = _ri.normalize_core_build_mode(raw_cm_mode)
            except _ri.ReleaseIndexError as exc:
                raise InstallError(f"{label} core_manifest.json invalid core_build_mode: {exc}") from exc
            if cm_mode != core_build_mode:
                raise InstallError(
                    f"{label} core_manifest.json core_build_mode {cm_mode!r} != {core_build_mode!r}"
                )
        elif self.production and core_build_mode == _ri.CORE_BUILD_MODE_BUILTIN:
            raise InstallError(f"{label} core_manifest.json must positively declare core_build_mode='builtin'")
        if core_build_mode == _ri.CORE_BUILD_MODE_BUILTIN:
            cm_bm_raw = loaded.get("builtin_models")
            if cm_bm_raw is None:
                if self.production:
                    raise InstallError(
                        f"{label} built-in core_manifest.json is missing required builtin_models"
                    )
            else:
                try:
                    cm_bm = _ri.normalize_builtin_models(
                        cm_bm_raw,
                        core_build_mode=core_build_mode,
                        require_non_empty_for_builtin=self.production,
                    )
                except _ri.ReleaseIndexError as exc:
                    raise InstallError(f"{label} core_manifest.json invalid builtin_models: {exc}") from exc
                want_bm = tuple(sorted(str(m) for m in builtin_models))
                if cm_bm != want_bm:
                    raise InstallError(
                        f"{label} core_manifest.json builtin_models {list(cm_bm)!r} != verified {list(want_bm)!r}"
                    )
        elif "builtin_models" in loaded and loaded.get("builtin_models"):
            raise InstallError(f"{label} modular core_manifest.json cannot declare builtin_models")

    def _revalidate_signed_index_for_meta(self, meta_doc: Mapping[str, Any], *, label: str) -> None:
        """Revalidate retained signed_index against the authenticated metadata and selected contents (P0-06 / M1)."""
        signed_idx = meta_doc.get("signed_index")
        if signed_idx is None:
            if self.production:
                raise InstallError(f"{label} metadata is missing required retained signed_index")
            return
        if not isinstance(signed_idx, Mapping):
            raise InstallError(f"{label} retained signed_index is malformed")
        key = self.public_key if self.public_key is not None else (
            _repo_id.get_trusted_public_keys() if self.production else None
        )
        if key is not None:
            verified = self.verify_index(signed_idx, public_key=key)
        else:
            verified = signed_idx
        rel_ver = str(meta_doc.get("version") or "")
        core_sec = verified.get("core")
        if not isinstance(core_sec, Mapping) or rel_ver not in core_sec or not isinstance(core_sec[rel_ver], Mapping):
            raise InstallError(f"{label} signed_index does not authorise version {rel_ver!r}")
        eff_build_mode = self._resolve_core_build_mode_from_meta(meta_doc, signed_index=verified, label=label)
        self._resolve_builtin_models_from_meta(
            meta_doc,
            signed_index=verified,
            core_build_mode=eff_build_mode,
            label=label,
        )
        core_entry = core_sec[rel_ver]
        signed_core_sha = normalize_sha256(str(core_entry.get("sha256") or ""))
        rec_core_sha = str(meta_doc.get("core_sha256") or "").strip()
        if not rec_core_sha:
            if self.production:
                raise InstallError(f"{label} metadata is missing required core_sha256")
        elif normalize_sha256(rec_core_sha) != signed_core_sha:
            raise InstallError(f"{label} core_sha256 does not match retained signed_index")
        signed_ep = core_entry.get("entrypoint")
        rec_ep = str(meta_doc.get("entrypoint") or "").strip()
        if isinstance(signed_ep, str) and signed_ep.strip():
            if rec_ep != signed_ep.strip():
                raise InstallError(
                    f"{label} entrypoint {rec_ep!r} does not match signed_index entrypoint {signed_ep!r}"
                )
        rel_sec = verified.get("releases")
        rel_meta = rel_sec.get(rel_ver) if isinstance(rel_sec, Mapping) and isinstance(rel_sec.get(rel_ver), Mapping) else None
        rec_packs = [str(p) for p in (meta_doc.get("packs") or []) if isinstance(p, str)]
        rec_pack_shas = meta_doc.get("pack_sha256s") if isinstance(meta_doc.get("pack_sha256s"), Mapping) else {}
        packs_sec = verified.get("packs") if isinstance(verified.get("packs"), Mapping) else {}
        for bid in rec_packs:
            if rel_meta is not None and isinstance(rel_meta.get("packs"), list) and bid not in rel_meta["packs"]:
                raise InstallError(f"{label} pack {bid!r} is not authorised by retained signed_index")
            if bid not in packs_sec or rel_ver not in packs_sec[bid]:
                raise InstallError(f"{label} pack {bid!r}@{rel_ver} missing from retained signed_index")
            if bid in rec_pack_shas:
                signed_p_sha = normalize_sha256(str(packs_sec[bid][rel_ver].get("sha256") or ""))
                if normalize_sha256(str(rec_pack_shas[bid])) != signed_p_sha:
                    raise InstallError(f"{label} pack {bid!r} digest disagrees with retained signed_index")
        rec_mods = meta_doc.get("modules") if isinstance(meta_doc.get("modules"), Mapping) else {}
        rec_mod_shas = meta_doc.get("module_sha256s") if isinstance(meta_doc.get("module_sha256s"), Mapping) else {}
        mods_sec = verified.get("modules") if isinstance(verified.get("modules"), Mapping) else {}
        if self.production and (eff_build_mode != _ri.CORE_BUILD_MODE_BUILTIN or rec_mods):
            missing_rec_mods = sorted(_ri.IN_SCOPE_MODEL_SET - set(str(k) for k in rec_mods.keys()))
            if missing_rec_mods:
                raise InstallError(
                    f"{label} modular production metadata is missing required module(s): {', '.join(missing_rec_mods)}"
                )
        for mid, mver in rec_mods.items():
            if rel_meta is not None and isinstance(rel_meta.get("modules"), Mapping):
                if rel_meta["modules"].get(mid) != str(mver):
                    raise InstallError(f"{label} module {mid}@{mver} is not authorised by retained signed_index")
            if mid not in mods_sec or str(mver) not in mods_sec[mid]:
                raise InstallError(f"{label} module {mid}@{mver} missing from retained signed_index")
            if mid in rec_mod_shas:
                signed_m_sha = normalize_sha256(str(mods_sec[mid][str(mver)].get("sha256") or ""))
                if normalize_sha256(str(rec_mod_shas[mid])) != signed_m_sha:
                    raise InstallError(f"{label} module {mid!r} digest disagrees with retained signed_index")
        app_sec = verified.get("app") if isinstance(verified.get("app"), Mapping) else {}
        rec_app = meta_doc.get("app") if isinstance(meta_doc.get("app"), Mapping) else None
        if rec_app is not None:
            aver = str(rec_app.get("version") or "").strip()
            asha = str(rec_app.get("sha256") or "").strip()
            if not aver or aver not in app_sec:
                raise InstallError(f"{label} app {aver!r} missing from retained signed_index")
            if rel_meta is not None and rel_meta.get("app") and str(rel_meta.get("app")) != aver:
                raise InstallError(f"{label} app {aver!r} not authorised by retained signed_index release {rel_ver!r}")
            signed_a_sha = normalize_sha256(str(app_sec[aver].get("sha256") or ""))
            if not asha or normalize_sha256(asha) != signed_a_sha:
                raise InstallError(f"{label} app digest disagrees with retained signed_index")
        elif self.production and rel_meta is not None and isinstance(rel_meta.get("app"), str) and rel_meta.get("app"):
            raise InstallError(f"{label} metadata is missing signed app identity required by retained signed_index")

    def verify_active_release(
        self,
        *,
        probe_binary: bool = True,
        run_native_module_check: Optional[bool] = None,
        module_check_hook: Optional[ModuleCheckHook] = None,
    ) -> Dict[str, Any]:
        """Unconditionally verify ``active_release.json`` against external immutable metadata, inventory, and signed_index (P0-06 / A23)."""
        rel = self.get_active_release()
        if rel is None:
            raise InstallError("no active release installed (run setup or install to repair)")
        if "publication_id" in rel:
            _raw_pid = rel["publication_id"]
            if not isinstance(_raw_pid, str) or not _raw_pid.strip():
                raise InstallError(
                    f"corrupt active_release.json: publication_id must be a non-empty string, got {_raw_pid!r}"
                )
        rel_key = str(rel.get("release_key") or "").strip()
        ptr_ver = str(rel.get("version") or "").strip()
        if not rel_key or not ptr_ver:
            raise InstallError("corrupt active_release.json: missing release_key or version")
        exp_meta_sha = str(rel.get("meta_sha256") or "").strip()
        exp_inv_sha = str(rel.get("inventory_sha256") or "").strip()
        if not exp_meta_sha or not exp_inv_sha:
            raise InstallError(
                f"corrupt active_release.json for {rel_key!r}: missing mandatory meta_sha256 or inventory_sha256"
            )
        meta_path = self.release_meta_path(rel_key)
        if not meta_path.is_file() or meta_path.is_symlink():
            raise InstallError(f"missing authenticated release metadata for {rel_key!r}: {meta_path}")
        try:
            verify_sha256_file(meta_path, exp_meta_sha)
        except (HashMismatchError, ValueError) as exc:
            raise InstallError(f"authenticated release metadata tampered for {rel_key!r}: {exc}") from exc
        meta_doc = _read_json_file(meta_path, what="release metadata")
        if not isinstance(meta_doc, dict) or meta_doc.get("release_key") != rel_key:
            raise InstallError(f"release metadata key mismatch for {rel_key!r}")
        rel_ver = str(meta_doc.get("version") or "").strip()
        if not rel_ver or rel_ver != ptr_ver:
            raise InstallError(f"active_release.json version {ptr_ver!r} disagrees with authenticated metadata {rel_ver!r}")
        payload_key = str(meta_doc.get("payload_key") or rel.get("payload_key") or rel_key).strip()
        ptr_payload_key = str(rel.get("payload_key") or "").strip()
        if ptr_payload_key and meta_doc.get("payload_key") and ptr_payload_key != str(meta_doc["payload_key"]):
            raise InstallError(
                f"active_release.json payload_key {ptr_payload_key!r} disagrees with authenticated metadata {meta_doc['payload_key']!r}"
            )
        rel_dir = self.releases_root / _validate_version(payload_key)
        if not rel_dir.is_dir():
            rel_dir = self.releases_root / _validate_version(rel_key)
        if rel_dir.is_symlink() or not rel_dir.is_dir():
            raise InstallError(f"active release payload directory is missing or symlink: {rel_dir}")
        if self.releases_root.resolve() not in rel_dir.resolve().parents:
            raise InstallError(f"active release payload escapes releases root: {rel_dir}")
        inv = meta_doc.get("inventory")
        if not isinstance(inv, Mapping):
            raise InstallError(f"release metadata missing inventory for {rel_key!r}")
        meta_inv_sha = str(meta_doc.get("inventory_sha256") or "").strip()
        actual_inv_sha = sha256_bytes(canonical_json_bytes(inv))
        if actual_inv_sha != exp_inv_sha or (meta_inv_sha and actual_inv_sha != meta_inv_sha):
            raise InstallError(f"inventory digest mismatch for {rel_key!r}: expected {exp_inv_sha}, got {actual_inv_sha}")
        self._revalidate_signed_index_for_meta(meta_doc, label=f"active release {rel_key!r}")
        try:
            _verify_dir_inventory(rel_dir, expected_inventory=inv)
        except RollbackError as exc:
            raise InstallError(str(exc)) from exc
        # Derive entrypoint strictly from verified metadata (and reject pointer disagreement).
        meta_ep = str(meta_doc.get("entrypoint") or "").strip() or None
        ptr_ep = str(rel.get("entrypoint") or "").strip() or None
        if meta_ep and ptr_ep and meta_ep != ptr_ep:
            raise InstallError(f"active_release.json entrypoint {ptr_ep!r} disagrees with authenticated metadata {meta_ep!r}")
        entrypoint = meta_ep
        exe_path = _find_core_entrypoint(rel_dir, entrypoint)
        if exe_path is None or exe_path.is_symlink():
            raise InstallError(f"active release {rel_key!r} is missing valid core executable")
        if rel_dir.resolve() not in exe_path.resolve().parents:
            raise InstallError(f"active release executable escapes release root: {exe_path}")
        packs = tuple(str(p) for p in (meta_doc.get("packs") or []) if isinstance(p, str))
        mods_map = meta_doc.get("modules") if isinstance(meta_doc.get("modules"), Mapping) else {}
        eff_build_mode = self._resolve_core_build_mode_from_meta(meta_doc, label=f"active release {rel_key!r}")
        eff_builtin_models = self._resolve_builtin_models_from_meta(
            meta_doc,
            core_build_mode=eff_build_mode,
            label=f"active release {rel_key!r}",
        )
        self._verify_core_manifest_mode_and_builtins(
            rel_dir,
            version=rel_ver,
            core_build_mode=eff_build_mode,
            builtin_models=eff_builtin_models,
            label=f"active release {rel_key!r}",
        )
        is_prod_modular = bool(self.production and (eff_build_mode != _ri.CORE_BUILD_MODE_BUILTIN or mods_map))
        mods_root_active = exe_path.parent / "modules"
        if is_prod_modular or mods_map:
            recorded_mod_ids = sorted(str(k) for k in mods_map.keys())
            if is_prod_modular and recorded_mod_ids != sorted(_ri.IN_SCOPE_MODELS):
                raise InstallError(
                    f"active modular production release {rel_key!r} has incomplete module set "
                    f"{recorded_mod_ids!r} (required: {sorted(_ri.IN_SCOPE_MODELS)!r})"
                )
            validate_staged_modules_root(
                mods_root_active,
                expected_modules=(list(_ri.IN_SCOPE_MODELS) if is_prod_modular else recorded_mod_ids),
                platform_id=self.expected_platform,
                require_catalogue=bool(is_prod_modular),
                require_libraries=self.production,
            )
        probe_output = probe_native_binary(exe_path, expected_packs=packs, timeout=self.packs_probe_timeout) if probe_binary else ""
        eff_native_mod = bool(run_native_module_check) if run_native_module_check is not None else bool(probe_binary)
        if eff_build_mode == _ri.CORE_BUILD_MODE_BUILTIN and eff_native_mod and eff_builtin_models:
            run_native_builtin_inventory_check(
                exe_path,
                expected_builtin_models=eff_builtin_models,
                timeout=self.probe_timeout,
                cancel_controller=self.cancel_controller,
            )
        if is_prod_modular:
            for mid, mver in sorted(mods_map.items()):
                self.verify_module_dir(
                    mods_root_active / str(mid),
                    module_id=str(mid),
                    version=str(mver),
                    core_binary=None,
                    run_native_probe=False,
                    module_check_hook=module_check_hook,
                )
            if eff_native_mod:
                run_native_stage_root_module_check(
                    exe_path,
                    mods_root_active,
                    expected_modules=_ri.IN_SCOPE_MODELS,
                    timeout=self.probe_timeout,
                    cancel_controller=self.cancel_controller,
                )
        else:
            for mid, mver in sorted(mods_map.items()):
                self.verify_module_dir(
                    mods_root_active / str(mid),
                    module_id=str(mid),
                    version=str(mver),
                    core_binary=(exe_path if eff_native_mod else None),
                    module_check_hook=module_check_hook,
                )
        return {
            "version": rel_ver,
            "probe_output": probe_output,
            "release_key": rel_key,
            "payload_key": payload_key,
            "meta_sha256": exp_meta_sha,
            "inventory_sha256": exp_inv_sha,
            "release_dir": rel_dir,
            "core_binary": exe_path,
            "core_build_mode": eff_build_mode,
            "builtin_models": eff_builtin_models,
            "available_models": _ri.available_model_families(mods_map, eff_builtin_models),
            "active_modules_dir": mods_root_active,
            "packs": packs,
            "modules": dict(mods_map),
            "meta": meta_doc,
        }

    def _has_pending_transaction_readonly(self) -> Optional[str]:
        """Strictly read-only check for any pending commit/rollback journal or temp files (N14)."""
        if self.pending_commit_path.exists() or self.pending_commit_path.is_symlink():
            return str(self.pending_commit_path.name)
        pending_globs = (
            *TXN_PURGE_TMP_GLOBS,
            ".active_release.json.tmp.*",
            "active_release.json.tmp.*",
            ".pending_commit.json.*.tmp",
            "..pending_commit.json.*.tmp",
            ".active_release.json.*.tmp",
        )
        for pat in pending_globs:
            try:
                hits = sorted(self.data_dir.glob(pat))
            except OSError:
                return pat
            if hits:
                return hits[0].name
        return None

    def verify_active_release_readonly(
        self,
        *,
        probe_binary: bool = False,
        run_native_module_check: Optional[bool] = None,
        module_check_hook: Optional[ModuleCheckHook] = None,
    ) -> Optional[Dict[str, Any]]:
        """Strictly non-mutating snapshot verifier for read-only inspection (N14).

        - NEVER runs pending transaction recovery and NEVER creates, modifies, or deletes any file.
        - Reports any pending transaction journal/temp via ``PendingTransactionError`` as incomplete.
        - Reads ONE ``active_release.json`` snapshot, verifies its metadata, inventory, and retained
          ``signed_index``, then rechecks pointer identity and pending-transaction absence BEFORE
          accepting the snapshot so two concurrent generations can never mix.
        - Returns ``None`` ONLY when no pending transaction exists and ``active_release.json`` is absent.
        """
        pending_hit = self._has_pending_transaction_readonly()
        if pending_hit is not None:
            raise PendingTransactionError(
                f"incomplete pending installation/rollback transaction ({pending_hit}) in {self.data_dir}; "
                "read-only inspection refuses to mutate state"
            )
        if self.active_release_path.is_symlink():
            raise InstallError(f"refusing symlinked active_release.json at {self.active_release_path}")
        if not self.active_release_path.exists():
            return None
        if not self.active_release_path.is_file():
            raise InstallError(f"active_release.json is not a regular file: {self.active_release_path}")

        try:
            st_before = self.active_release_path.lstat()
            ptr_bytes = self.active_release_path.read_bytes()
        except OSError as exc:
            raise InstallError(f"failed reading active_release.json: {exc}") from exc
        ptr_ident_before = (
            int(st_before.st_dev),
            int(st_before.st_ino),
            int(st_before.st_size),
            int(st_before.st_mtime_ns),
        )
        ptr_sha_before = sha256_bytes(ptr_bytes)
        try:
            rel = _strict_json_loads(ptr_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise InstallError(f"malformed active_release.json at {self.active_release_path}: {exc}") from exc
        if not isinstance(rel, dict):
            raise InstallError(f"corrupt active_release.json at {self.active_release_path}")

        if "publication_id" in rel:
            _raw_pid = rel["publication_id"]
            if not isinstance(_raw_pid, str) or not _raw_pid.strip():
                raise InstallError(
                    f"corrupt active_release.json: publication_id must be a non-empty string, got {_raw_pid!r}"
                )
        rel_key = str(rel.get("release_key") or "").strip()
        ptr_ver = str(rel.get("version") or "").strip()
        if not rel_key or not ptr_ver:
            raise InstallError("corrupt active_release.json: missing release_key or version")
        exp_meta_sha = str(rel.get("meta_sha256") or "").strip()
        exp_inv_sha = str(rel.get("inventory_sha256") or "").strip()
        if not exp_meta_sha or not exp_inv_sha:
            raise InstallError(
                f"corrupt active_release.json for {rel_key!r}: missing mandatory meta_sha256 or inventory_sha256"
            )
        meta_path = self.release_meta_path(rel_key)
        if not meta_path.is_file() or meta_path.is_symlink():
            raise InstallError(f"missing authenticated release metadata for {rel_key!r}: {meta_path}")
        try:
            verify_sha256_file(meta_path, exp_meta_sha)
        except (HashMismatchError, ValueError) as exc:
            raise InstallError(f"authenticated release metadata tampered for {rel_key!r}: {exc}") from exc
        meta_doc = _read_json_file(meta_path, what="release metadata")
        if not isinstance(meta_doc, dict) or meta_doc.get("release_key") != rel_key:
            raise InstallError(f"release metadata key mismatch for {rel_key!r}")
        rel_ver = str(meta_doc.get("version") or "").strip()
        if not rel_ver or rel_ver != ptr_ver:
            raise InstallError(f"active_release.json version {ptr_ver!r} disagrees with authenticated metadata {rel_ver!r}")
        payload_key = str(meta_doc.get("payload_key") or rel.get("payload_key") or rel_key).strip()
        ptr_payload_key = str(rel.get("payload_key") or "").strip()
        if ptr_payload_key and meta_doc.get("payload_key") and ptr_payload_key != str(meta_doc["payload_key"]):
            raise InstallError(
                f"active_release.json payload_key {ptr_payload_key!r} disagrees with authenticated metadata {meta_doc['payload_key']!r}"
            )
        rel_dir = self.releases_root / _validate_version(payload_key)
        if not rel_dir.is_dir():
            rel_dir = self.releases_root / _validate_version(rel_key)
        if rel_dir.is_symlink() or not rel_dir.is_dir():
            raise InstallError(f"active release payload directory is missing or symlink: {rel_dir}")
        if self.releases_root.resolve() not in rel_dir.resolve().parents:
            raise InstallError(f"active release payload escapes releases root: {rel_dir}")
        inv = meta_doc.get("inventory")
        if not isinstance(inv, Mapping):
            raise InstallError(f"release metadata missing inventory for {rel_key!r}")
        meta_inv_sha = str(meta_doc.get("inventory_sha256") or "").strip()
        actual_inv_sha = sha256_bytes(canonical_json_bytes(inv))
        if actual_inv_sha != exp_inv_sha or (meta_inv_sha and actual_inv_sha != meta_inv_sha):
            raise InstallError(f"inventory digest mismatch for {rel_key!r}: expected {exp_inv_sha}, got {actual_inv_sha}")
        self._revalidate_signed_index_for_meta(meta_doc, label=f"active release {rel_key!r}")
        try:
            _verify_dir_inventory(rel_dir, expected_inventory=inv)
        except RollbackError as exc:
            raise InstallError(str(exc)) from exc
        meta_ep = str(meta_doc.get("entrypoint") or "").strip() or None
        ptr_ep = str(rel.get("entrypoint") or "").strip() or None
        if meta_ep and ptr_ep and meta_ep != ptr_ep:
            raise InstallError(f"active_release.json entrypoint {ptr_ep!r} disagrees with authenticated metadata {meta_ep!r}")
        exe_path = _find_core_entrypoint(rel_dir, meta_ep)
        if exe_path is None or exe_path.is_symlink():
            raise InstallError(f"active release {rel_key!r} is missing valid core executable")
        if rel_dir.resolve() not in exe_path.resolve().parents:
            raise InstallError(f"active release executable escapes release root: {exe_path}")
        packs = tuple(str(p) for p in (meta_doc.get("packs") or []) if isinstance(p, str))
        mods_map = meta_doc.get("modules") if isinstance(meta_doc.get("modules"), Mapping) else {}
        eff_build_mode_ro = self._resolve_core_build_mode_from_meta(meta_doc, label=f"active release {rel_key!r}")
        eff_builtin_models_ro = self._resolve_builtin_models_from_meta(
            meta_doc,
            core_build_mode=eff_build_mode_ro,
            label=f"active release {rel_key!r}",
        )
        self._verify_core_manifest_mode_and_builtins(
            rel_dir,
            version=rel_ver,
            core_build_mode=eff_build_mode_ro,
            builtin_models=eff_builtin_models_ro,
            label=f"active release {rel_key!r}",
        )
        is_prod_modular_ro = bool(self.production and (eff_build_mode_ro != _ri.CORE_BUILD_MODE_BUILTIN or mods_map))
        mods_root_ro = exe_path.parent / "modules"
        if is_prod_modular_ro or mods_map:
            recorded_mod_ids_ro = sorted(str(k) for k in mods_map.keys())
            if is_prod_modular_ro and recorded_mod_ids_ro != sorted(_ri.IN_SCOPE_MODELS):
                raise InstallError(
                    f"active modular production release {rel_key!r} has incomplete module set "
                    f"{recorded_mod_ids_ro!r} (required: {sorted(_ri.IN_SCOPE_MODELS)!r})"
                )
            validate_staged_modules_root(
                mods_root_ro,
                expected_modules=(list(_ri.IN_SCOPE_MODELS) if is_prod_modular_ro else recorded_mod_ids_ro),
                platform_id=self.expected_platform,
                require_catalogue=bool(is_prod_modular_ro),
                require_libraries=self.production,
            )
        if probe_binary:
            probe_native_binary(exe_path, expected_packs=packs, timeout=self.packs_probe_timeout)
        eff_native_mod = bool(run_native_module_check) if run_native_module_check is not None else bool(probe_binary)
        if eff_build_mode_ro == _ri.CORE_BUILD_MODE_BUILTIN and eff_native_mod and eff_builtin_models_ro:
            run_native_builtin_inventory_check(
                exe_path,
                expected_builtin_models=eff_builtin_models_ro,
                timeout=self.probe_timeout,
                cancel_controller=self.cancel_controller,
            )
        if is_prod_modular_ro:
            for mid, mver in sorted(mods_map.items()):
                self.verify_module_dir(
                    mods_root_ro / str(mid),
                    module_id=str(mid),
                    version=str(mver),
                    core_binary=None,
                    run_native_probe=False,
                    module_check_hook=module_check_hook,
                )
            if eff_native_mod:
                run_native_stage_root_module_check(
                    exe_path,
                    mods_root_ro,
                    expected_modules=_ri.IN_SCOPE_MODELS,
                    timeout=self.probe_timeout,
                    cancel_controller=self.cancel_controller,
                )
        else:
            for mid, mver in sorted(mods_map.items()):
                self.verify_module_dir(
                    mods_root_ro / str(mid),
                    module_id=str(mid),
                    version=str(mver),
                    core_binary=(exe_path if eff_native_mod else None),
                    module_check_hook=module_check_hook,
                )

        # N14: Recheck pending-transaction absence and EXACT pointer identity after verification!
        pending_after = self._has_pending_transaction_readonly()
        if pending_after is not None:
            raise PendingTransactionError(
                f"pending transaction ({pending_after}) appeared during read-only inspection"
            )
        if self.active_release_path.is_symlink() or not self.active_release_path.is_file():
            raise InstallError("active_release.json changed or disappeared concurrently during read-only inspection")
        try:
            st_after = self.active_release_path.lstat()
            ptr_bytes_after = self.active_release_path.read_bytes()
        except OSError as exc:
            raise InstallError(f"active_release.json unreadable during post-check: {exc}") from exc
        ptr_ident_after = (
            int(st_after.st_dev),
            int(st_after.st_ino),
            int(st_after.st_size),
            int(st_after.st_mtime_ns),
        )
        if ptr_ident_after != ptr_ident_before or sha256_bytes(ptr_bytes_after) != ptr_sha_before:
            raise InstallError(
                "active_release.json changed concurrently during read-only inspection (generation snapshot mismatch)"
            )

        return {
            "version": rel_ver,
            "release_key": rel_key,
            "payload_key": payload_key,
            "release_dir": rel_dir,
            "core_binary": exe_path,
            "core_build_mode": eff_build_mode_ro,
            "builtin_models": eff_builtin_models_ro,
            "available_models": _ri.available_model_families(mods_map, eff_builtin_models_ro),
            "active_modules_dir": mods_root_ro,
            "packs": packs,
            "modules": dict(mods_map),
            "meta": meta_doc,
            "pointer": dict(rel),
            "pointer_sha256": ptr_sha_before,
        }

    def active_core_binary(self) -> Optional[Path]:
        """Return the active verified ``maya-core`` binary after unconditional authenticated verification (P0-06)."""
        rel = self.get_active_release()
        if rel is not None:
            try:
                info = self.verify_active_release(probe_binary=False)
                return Path(info["core_binary"])
            except InstallError:
                return None
        if not self.production:
            core_ptr = self.get_active("core")
            if core_ptr is not None:
                raw_path = core_ptr.get("path")
                if isinstance(raw_path, str) and raw_path:
                    found = _find_core_entrypoint(Path(raw_path), core_ptr.get("entrypoint"))
                    if found is not None and not found.is_symlink():
                        return found
        return None

    def core_version_dir(self, version: str) -> Path:
        return self.core_root / _validate_version(version)

    def module_root(self, module_id: str) -> Path:
        return self.modules_root / _validate_module_id(module_id)

    def module_current_path(self, module_id: str) -> Path:
        return self.module_root(module_id) / "current.json"

    def module_version_dir(self, module_id: str, version: str) -> Path:
        return self.module_root(module_id) / _validate_version(version)

    def _pointer_path(self, kind: str, module_id: Optional[str] = None) -> Path:
        if kind == "core":
            return self.core_current_path
        if kind == "module":
            if not module_id:
                raise ValueError("module_id is required when kind == 'module'")
            return self.module_current_path(module_id)
        raise ValueError(f"unsupported install kind: {kind!r} (expected 'core' or 'module')")

    def _version_dir(self, kind: str, version: str, module_id: Optional[str] = None) -> Path:
        if kind == "core":
            return self.core_version_dir(version)
        if kind == "module":
            if not module_id:
                raise ValueError("module_id is required when kind == 'module'")
            return self.module_version_dir(module_id, version)
        raise ValueError(f"unsupported install kind: {kind!r}")

    def get_active(self, kind: str, module_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Derive active core/module state strictly from authenticated active release metadata (P0-06), with legacy fallback."""
        rel_ptr = self.get_active_release()
        if rel_ptr is not None:
            has_auth = bool(str(rel_ptr.get("release_key") or "").strip() and str(rel_ptr.get("meta_sha256") or "").strip())
            if has_auth:
                info = self.verify_active_release(probe_binary=False)
                rel_dir = Path(info["release_dir"])
                meta_doc = info["meta"]
                if kind == "core":
                    return {
                        "kind": "core",
                        "id": "core",
                        "version": str(info["version"]),
                        "release_key": str(info["release_key"]),
                        "payload_key": str(info["payload_key"]),
                        "install_dir": str(rel_dir),
                        "core_binary": str(info["core_binary"]),
                        "entrypoint": str(meta_doc.get("entrypoint") or ""),
                        "sha256": str(meta_doc.get("core_sha256") or ""),
                    }
                if kind == "module" and module_id:
                    mid = _validate_module_id(module_id)
                    mods_map = info["modules"]
                    if isinstance(mods_map, Mapping) and mid in mods_map:
                        active_mods_root = Path(
                            info.get("active_modules_dir") or (Path(info["core_binary"]).parent / "modules")
                        )
                        return {
                            "kind": "module",
                            "id": mid,
                            "version": str(mods_map[mid]),
                            "release_key": str(info["release_key"]),
                            "payload_key": str(info["payload_key"]),
                            "install_dir": str(active_mods_root / mid),
                        }
                    return None
        pointer_path = self._pointer_path(kind, module_id)
        if not pointer_path.is_file():
            return None
        data = _read_json_file(pointer_path, what="current.json")
        if not isinstance(data, dict):
            raise InstallError(f"corrupt current.json at {pointer_path}")
        return data

    def list_installed_versions(self, kind: str, module_id: Optional[str] = None) -> List[str]:
        """List installed version directories for core or a module."""
        root = self.core_root if kind == "core" else self.module_root(module_id or "")
        if not root.is_dir():
            return []
        versions = [
            child.name
            for child in root.iterdir()
            if child.is_dir() and not child.name.startswith(".") and _VERSION_RE.match(child.name)
        ]
        versions.sort(key=_version_sort_key)
        return versions

    def verify_index(
        self,
        index_obj: Mapping[str, Any],
        *,
        public_key: Optional[PublicKeyInput] = None,
        expected_repo: Optional[str] = None,
        production: Optional[bool] = None,
        require_all_in_scope_models: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Verify an ``index.json`` mapping's Ed25519 signature, repo identity, and schema (fails closed, L1 P0-05)."""
        key = public_key if public_key is not None else self.public_key
        if key is None:
            raise SignatureError("no trusted Ed25519 public key configured for index verification")
        repo_target = expected_repo if expected_repo is not None else self.expected_repo
        eff_prod = self.production if production is None else bool(production)
        if eff_prod and require_all_in_scope_models is False:
            raise InstallIndexError(
                "production index verification forbids disabling full 6-model catalogue completeness"
            )
        eff_req_all = True if eff_prod else bool(require_all_in_scope_models)
        if eff_prod or index_obj.get("schema") == _ri.RELEASE_INDEX_SCHEMA_VERSION:
            try:
                verified = _ri.verify_release_index(
                    index_obj,
                    public_key=key,
                    production=eff_prod,
                    expected_platform=self.expected_platform,
                    expected_repo=repo_target,
                    engine_abi=self.engine_abi,
                    allow_loopback_urls=self.allow_loopback_urls,
                    force_pure_python=self.force_pure_python_crypto,
                    require_all_in_scope_models=eff_req_all,
                )
                self.last_ed25519_backend = getattr(verified, "ed25519_backend", None) or active_ed25519_backend(
                    force_pure_python=self.force_pure_python_crypto
                )
                return verified
            except _ri.ReleaseIndexError as exc:
                raise InstallIndexError(str(exc)) from exc
        if repo_target is not None:
            res = verify_github_release_index(
                index_obj,
                public_key=key,
                expected_repo=repo_target,
                allow_loopback_urls=self.allow_loopback_urls,
                force_pure_python=self.force_pure_python_crypto,
            )
            self.last_ed25519_backend = active_ed25519_backend(force_pure_python=self.force_pure_python_crypto)
            return res
        _canon, used_be = verify_index_signature_with_backend(
            index_obj,
            key,
            force_pure_python=self.force_pure_python_crypto,
        )
        self.last_ed25519_backend = used_be
        return dict(index_obj)

    def verify_official_repo_discovery(self, *, opener: Optional[Any] = None) -> Dict[str, Any]:
        """Verify official GitHub repository ID 1407997858, owner mw00, and public status before online index use (P0-07)."""
        api_redirect = _repo_id.make_official_redirect_validator(
            allow_cdn=False,
            allow_api=True,
            allow_web=False,
            allow_loopback=self.allow_loopback_urls,
            require_numeric_api_path=True,
        )
        api_initial = lambda u: _repo_id.validate_official_url(
            u,
            allow_cdn=False,
            allow_api=True,
            allow_web=False,
            allow_loopback=self.allow_loopback_urls,
            require_numeric_api_path=True,
        )
        api_cfg = DownloadConfig(
            allowed_schemes=self.download_config.allowed_schemes,
            allow_https_downgrade=False,
            redirect_validator=api_redirect,
            initial_url_validator=api_initial,
            forbid_auto_redirect_opener=True,
        )
        payload, _ = fetch_json(
            self.repo_api_url,
            config=api_cfg,
            sleep_fn=self.sleep_fn,
            opener=opener,
            controller=self.cancel_controller,
        )
        info = _repo_id.verify_official_repo_payload(payload)
        self._verified_repo_discovery = True
        return info

    def fetch_and_verify_index(
        self,
        index_urls: Union[str, Sequence[str]],
        *,
        public_key: Optional[PublicKeyInput] = None,
        expected_repo: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], str]:
        """Download ``index.json`` over HTTP/HTTPS after official repo discovery and verify its Ed25519 signature (P0-07)."""
        need_discovery = (
            self.require_repo_discovery
            if self.require_repo_discovery is not None
            else (self.production and not self.allow_loopback_urls)
        )
        if need_discovery and not self._verified_repo_discovery:
            self.verify_official_repo_discovery()
        index_obj, source_url = fetch_json(
            index_urls,
            config=self.download_config,
            sleep_fn=self.sleep_fn,
            controller=self.cancel_controller,
        )
        verified = self.verify_index(index_obj, public_key=public_key, expected_repo=expected_repo)
        return verified, source_url

    def _resolve_index_input(
        self,
        index_or_urls: Union[Mapping[str, Any], str, Sequence[str]],
        *,
        public_key: Optional[PublicKeyInput],
    ) -> Tuple[Dict[str, Any], str]:
        if isinstance(index_or_urls, Mapping):
            verified = self.verify_index(index_or_urls, public_key=public_key)
            return verified, "index"
        return self.fetch_and_verify_index(index_or_urls, public_key=public_key)

    @staticmethod
    def _select_version_entry(
        versions_map: Mapping[str, Any],
        requested_version: Optional[str],
        *,
        label: str,
    ) -> Tuple[str, Mapping[str, Any]]:
        if not isinstance(versions_map, Mapping) or not versions_map:
            raise InstallIndexError(f"index has no entries for {label}")

        if requested_version is not None:
            ver = _validate_version(requested_version)
            entry = versions_map.get(ver)
            if not isinstance(entry, Mapping):
                raise InstallIndexError(f"{label} version {ver!r} not found in index")
            return ver, entry

        latest = versions_map.get("latest")
        if isinstance(latest, str) and latest in versions_map and isinstance(versions_map[latest], Mapping):
            ver = _validate_version(latest)
            return ver, versions_map[ver]

        candidates = [
            k for k, v in versions_map.items()
            if k != "latest" and isinstance(v, Mapping) and _VERSION_RE.match(k)
        ]
        if not candidates:
            raise InstallIndexError(f"index has no selectable versions for {label}")
        candidates.sort(key=_version_sort_key)
        chosen = candidates[-1]
        return chosen, versions_map[chosen]

    @staticmethod
    def _expected_module_library_name(module_id: str, platform_id: Optional[str]) -> str:
        """Return exact platform-specific direct-child library filename beside manifest.json (L1 P0-05)."""
        plat = _ri.normalize_platform_id(platform_id) if platform_id else _ri.current_platform_id()
        if plat.startswith("windows"):
            ext = ".dll"
        elif plat.startswith("macos") or plat.startswith("darwin"):
            ext = ".dylib"
        else:
            ext = ".so"
        return f"maya-model-{module_id}{ext}"

    def verify_module_dir(
        self,
        module_dir: Path,
        *,
        module_id: str,
        version: str,
        engine_abi: Optional[Tuple[int, int]] = None,
        module_check_hook: Optional[ModuleCheckHook] = None,
        core_binary: Optional[Path] = None,
        require_library: Optional[bool] = None,
        run_native_probe: bool = True,
    ) -> Dict[str, Any]:
        """Run post-install ``--module-check`` verification (manifest + ABI + exact direct-child library + probe, A23 / L1 P0-05 / R4-P0-01)."""
        abi = engine_abi if engine_abi is not None else self.engine_abi
        if module_dir.is_symlink() or not module_dir.is_dir():
            raise ModuleCheckError(
                f"module {module_id!r} directory is missing, symlinked, or not a regular directory: {module_dir}"
            )
        if (module_dir / "modules").exists() or (module_dir / "modules").is_symlink():
            raise ModuleCheckError(
                f"module {module_id!r} directory contains disallowed nested modules/ subdirectory (R4-P0-01): {module_dir / 'modules'}"
            )
        manifest = validate_module_manifest(
            module_dir,
            expected_module_id=module_id,
            engine_abi=abi,
            require_build_id=self.production,
            production=self.production,
        )
        need_lib = self.production if require_library is None else bool(require_library)
        eff_plat = self.expected_platform or _ri.current_platform_id()
        expected_lib_name = self._expected_module_library_name(module_id, eff_plat)
        expected_lib_path = module_dir / expected_lib_name
        lib_files = [
            p for p in module_dir.rglob("*")
            if p.is_file() and not p.is_symlink() and p.name.lower().endswith((".so", ".dll", ".dylib"))
        ]
        # L1 P0-05: Enforce exact platform-specific direct-child maya-model-<id><ext> beside manifest.json
        # BEFORE any optional native probe (never accepting a nested or renamed library as substitute!).
        if need_lib:
            if expected_lib_path.is_symlink() or not expected_lib_path.is_file():
                found_rels = sorted(p.relative_to(module_dir).as_posix() for p in lib_files)
                raise ModuleCheckError(
                    f"module {module_id!r} missing required direct-child platform library {expected_lib_name!r} "
                    f"beside manifest.json (found {found_rels!r})"
                )
            declared_lib = manifest.get("library")
            if declared_lib is not None and str(declared_lib).strip() != expected_lib_name:
                raise ModuleCheckError(
                    f"module {module_id!r} manifest library {declared_lib!r} != required direct-child {expected_lib_name!r}"
                )
        # M2: Mirror native modules.cpp:104-128 standalone child allowlist (with installer .maya_inventory.json sidecar exception).
        if self.production:
            allowed_standalone = {"manifest.json", expected_lib_name, "catalog.json", INVENTORY_FILENAME}
            for child in sorted(module_dir.iterdir(), key=lambda p: p.name):
                if child.is_symlink() or not child.is_file():
                    raise ModuleCheckError(
                        f"refusing non-regular, symlinked, or subdirectory entry inside direct-child module directory {module_id!r}: {child}"
                    )
                if child.name not in allowed_standalone:
                    raise ModuleCheckError(
                        f"unapproved extra file inside standalone production module directory {module_id!r}: {child.name!r}"
                    )
        if self.production:
            for lf in lib_files:
                lbytes = lf.read_bytes()
                if _ri.is_placeholder_payload(lbytes):
                    raise ModuleCheckError(
                        f"production release rejects placeholder module library {lf.name!r}"
                    )
                if lf == expected_lib_path and not _ri.has_native_binary_magic(lbytes, eff_plat):
                    raise ModuleCheckError(
                        f"production release rejects non-native module library {lf.name!r} for {eff_plat}"
                    )

        probe_bin = (core_binary if core_binary is not None else self.core_binary) if run_native_probe else None
        mod_probe_outcome: Dict[str, Any] = {
            "executed": False,
            "command_type": None,
            "ok": False,
            "verified_ids": [],
        }
        if probe_bin is not None:
            # A23 / M2: Phase 5B inspect.cpp derives module ID from the probed directory basename and
            # forbids installer-only files like .maya_inventory.json inside the module directory.
            # Copy without .maya_inventory.json whenever basename != module_id or inventory sidecar exists.
            has_inv_sidecar = (
                (module_dir / INVENTORY_FILENAME).exists()
                or (module_dir / INVENTORY_FILENAME).is_symlink()
            )
            if module_dir.name == module_id and not has_inv_sidecar:
                _run_native_module_check_probe(
                    probe_bin,
                    module_dir,
                    expected_module_id=module_id,
                    timeout=self.probe_timeout,
                    cancel_controller=self.cancel_controller,
                    allow_legacy_zero_arg=(self.allow_legacy_zero_arg_module_check and not self.production),
                )
            else:
                with tempfile.TemporaryDirectory(prefix="maya-modcheck-") as td_raw:
                    probe_parent = Path(td_raw).resolve() / "modules"
                    probe_parent.mkdir(parents=True, exist_ok=True)
                    probe_child = probe_parent / module_id
                    shutil.copytree(
                        module_dir,
                        probe_child,
                        symlinks=False,
                        ignore=shutil.ignore_patterns(INVENTORY_FILENAME),
                    )
                    _run_native_module_check_probe(
                        probe_bin,
                        probe_child,
                        expected_module_id=module_id,
                        timeout=self.probe_timeout,
                        cancel_controller=self.cancel_controller,
                        allow_legacy_zero_arg=(self.allow_legacy_zero_arg_module_check and not self.production),
                    )
            mod_probe_outcome = {
                "executed": True,
                "command_type": "--module-check",
                "ok": True,
                "verified_ids": [module_id],
            }

        hook = module_check_hook if module_check_hook is not None else self.module_check_hook
        if hook is not None:
            try:
                ok = hook("module", module_id, version, module_dir)
            except ModuleCheckError:
                raise
            except Exception as exc:
                raise ModuleCheckError(f"module-check hook raised for {module_id}@{version}: {exc}") from exc
            if ok is False:
                raise ModuleCheckError(f"module-check hook rejected {module_id}@{version}")

        manifest_out = dict(manifest)
        manifest_out["_probe_outcome"] = mod_probe_outcome
        return manifest_out

    def verify_core_dir(
        self,
        core_dir: Path,
        *,
        version: str,
        entrypoint: Optional[str] = None,
        module_check_hook: Optional[ModuleCheckHook] = None,
        require_manifest: Optional[bool] = None,
        probe_binary: bool = True,
        expected_core_build_mode: Optional[str] = None,
        expected_builtin_models: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Verify an extracted core version directory before promotion."""
        if not core_dir.is_dir() or not any(core_dir.iterdir()):
            raise ModuleCheckError(f"core version directory is empty: {core_dir}")

        need_manifest = self.production if require_manifest is None else bool(require_manifest)
        meta: Dict[str, Any] = {}
        manifest_path = core_dir / "core_manifest.json"
        if manifest_path.is_file():
            try:
                loaded = _read_json_file(manifest_path, what="core_manifest.json")
            except InstallError as exc:
                raise ModuleCheckError(str(exc)) from exc
            if not isinstance(loaded, dict):
                raise ModuleCheckError("core_manifest.json must be a JSON object")
            if need_manifest and "version" not in loaded:
                raise ModuleCheckError("production core_manifest.json is missing required 'version' field")
            if "version" in loaded and loaded["version"] != version:
                raise ModuleCheckError(
                    f"core_manifest.json version {loaded['version']!r} != expected {version!r}"
                )
            if need_manifest and "abi" not in loaded and "engine_abi_major" not in loaded:
                raise ModuleCheckError("production core_manifest.json is missing required 'abi' field")
            if "abi" in loaded:
                abi = loaded["abi"]
                if not isinstance(abi, dict) or not _is_int(abi.get("major")) or not _is_int(abi.get("minor")):
                    raise ModuleCheckError(f"invalid core_manifest.json abi: {abi!r}")
                if need_manifest and (abi["major"] != self.engine_abi[0] or abi["minor"] > self.engine_abi[1]):
                    raise ModuleCheckError(
                        f"incompatible core_manifest.json abi {abi['major']}.{abi['minor']} (host {self.engine_abi[0]}.{self.engine_abi[1]})"
                    )
            elif "engine_abi_major" in loaded:
                emaj = loaded["engine_abi_major"]
                if not _is_int(emaj) or (need_manifest and emaj != self.engine_abi[0]):
                    raise ModuleCheckError(
                        f"incompatible core_manifest.json engine_abi_major={emaj!r} (host {self.engine_abi[0]})"
                    )
            if need_manifest and entrypoint and loaded.get("entrypoint") and str(loaded["entrypoint"]) != str(entrypoint):
                raise ModuleCheckError(
                    f"core_manifest.json entrypoint {loaded['entrypoint']!r} != expected {entrypoint!r}"
                )
            if "core_build_mode" in loaded and loaded.get("core_build_mode") is not None:
                try:
                    cm_mode = _ri.normalize_core_build_mode(loaded.get("core_build_mode"))
                except _ri.ReleaseIndexError as exc:
                    raise ModuleCheckError(f"invalid core_manifest.json core_build_mode: {exc}") from exc
                if expected_core_build_mode is not None and cm_mode != expected_core_build_mode:
                    raise ModuleCheckError(
                        f"core_manifest.json core_build_mode {cm_mode!r} != expected {expected_core_build_mode!r}"
                    )
            elif need_manifest and expected_core_build_mode == _ri.CORE_BUILD_MODE_BUILTIN:
                raise ModuleCheckError(
                    "production built-in core_manifest.json must positively declare core_build_mode='builtin'"
                )
            eff_cm_mode = (
                expected_core_build_mode
                if expected_core_build_mode is not None
                else (
                    _ri.normalize_core_build_mode(loaded.get("core_build_mode"))
                    if loaded.get("core_build_mode") is not None
                    else _ri.CORE_BUILD_MODE_MODULAR
                )
            )
            if eff_cm_mode == _ri.CORE_BUILD_MODE_BUILTIN:
                cm_bm_raw = loaded.get("builtin_models")
                if cm_bm_raw is None:
                    if need_manifest:
                        raise ModuleCheckError(
                            "production built-in core_manifest.json must declare non-empty builtin_models"
                        )
                else:
                    try:
                        cm_bm = _ri.normalize_builtin_models(
                            cm_bm_raw,
                            core_build_mode=eff_cm_mode,
                            require_non_empty_for_builtin=need_manifest,
                        )
                    except _ri.ReleaseIndexError as exc:
                        raise ModuleCheckError(f"invalid core_manifest.json builtin_models: {exc}") from exc
                    if expected_builtin_models is not None:
                        want_bm = tuple(sorted(str(m) for m in expected_builtin_models))
                        if cm_bm != want_bm:
                            raise ModuleCheckError(
                                f"core_manifest.json builtin_models {list(cm_bm)!r} != expected {list(want_bm)!r}"
                            )
            elif "builtin_models" in loaded and loaded.get("builtin_models"):
                raise ModuleCheckError("modular core_manifest.json cannot declare builtin_models")
            meta = loaded
        elif need_manifest:
            raise ModuleCheckError(f"production core archive is missing required core_manifest.json in {core_dir}")

        entry_rel = entrypoint or (meta.get("entrypoint") if isinstance(meta.get("entrypoint"), str) else None)
        core_probe_outcome: Dict[str, Any] = {
            "executed": False,
            "command_type": None,
            "args": [],
            "ok": False,
            "output": "",
            "verified_ids": [],
        }
        if entry_rel:
            entry_path = _safe_extract_member_path(core_dir, entry_rel)
            if not entry_path.is_file():
                raise ModuleCheckError(f"core entrypoint missing: {entry_rel!r}")
            probe_args = meta.get("probe_args")
            if probe_binary and isinstance(probe_args, list) and probe_args and all(isinstance(a, str) for a in probe_args):
                probe_stdout = _run_binary_probe(
                    entry_path,
                    probe_args,
                    timeout=self.packs_probe_timeout if probe_args == ["--packs"] else self.probe_timeout,
                    label=f"core {version}",
                    cancel_controller=self.cancel_controller,
                )
                probe_out_clean = str(probe_stdout or "").strip()
                if "--version" in probe_args:
                    cmd_type = "--version"
                    _first_ver_line = next(
                        (ln.strip() for ln in probe_out_clean.splitlines() if ln.strip()),
                        "",
                    )
                    _m_core_ver = (
                        re.match(
                            r"^maya-core v?([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9._-]+)?)(?=$|[^A-Za-z0-9._+-])",
                            _first_ver_line,
                        )
                        if _first_ver_line.startswith("maya-core ")
                        else None
                    )
                    if not _m_core_ver or _m_core_ver.group(1) != version:
                        raise ModuleCheckError(
                            f"core {version} --version probe output {probe_out_clean!r} did not report exact core version {version!r} on its core version line"
                        )
                    ver_ids = [version]
                elif "--packs" in probe_args:
                    cmd_type = "--packs"
                    ver_ids = []
                else:
                    cmd_type = str(probe_args[0])
                    ver_ids = []
                core_probe_outcome = {
                    "executed": True,
                    "command_type": cmd_type,
                    "args": list(probe_args),
                    "ok": True,
                    "output": probe_out_clean,
                    "verified_ids": ver_ids,
                }

        hook = module_check_hook if module_check_hook is not None else self.module_check_hook
        if hook is not None:
            try:
                ok = hook("core", "core", version, core_dir)
            except ModuleCheckError:
                raise
            except Exception as exc:
                raise ModuleCheckError(f"core check hook raised for core@{version}: {exc}") from exc
            if ok is False:
                raise ModuleCheckError(f"core check hook rejected core@{version}")

        meta_out = dict(meta)
        meta_out["_probe_outcome"] = core_probe_outcome
        return meta_out

    def _stage_verify_and_promote(
        self,
        *,
        kind: str,
        item_id: str,
        version: str,
        archive_path: Path,
        verified_sha256: str,
        source: str,
        entrypoint: Optional[str] = None,
        module_check_hook: Optional[ModuleCheckHook] = None,
        download_result: Optional[DownloadResult] = None,
        run_native_probe: bool = True,
    ) -> InstallResult:
        parent = self.core_root if kind == "core" else self.module_root(item_id)
        parent.mkdir(parents=True, exist_ok=True)
        final_dir = self._version_dir(kind, version, item_id if kind == "module" else None)
        stage_dir = parent / f".stage-{version}-{secrets.token_hex(6)}"

        try:
            _safe_extract_archive(archive_path, stage_dir)
            if kind == "module":
                eff_plat = self.expected_platform or _ri.current_platform_id()
                _normalize_module_stage_dir(
                    stage_dir,
                    item_id,
                    expected_library_name=self._expected_module_library_name(item_id, eff_plat),
                    require_library=self.production,
                )
                self.verify_module_dir(
                    stage_dir,
                    module_id=item_id,
                    version=version,
                    module_check_hook=module_check_hook,
                    run_native_probe=run_native_probe,
                )
            else:
                self.verify_core_dir(
                    stage_dir,
                    version=version,
                    entrypoint=entrypoint,
                    module_check_hook=module_check_hook,
                )

            # Persist digest inventory before promotion so rollback can detect tampering.
            inventory = _compute_dir_inventory(stage_dir)
            atomic_write_json(stage_dir / INVENTORY_FILENAME, inventory)

            with self._locked():
                backup_dir: Optional[Path] = None
                if final_dir.exists():
                    backup_dir = parent / f".backup-{version}-{secrets.token_hex(6)}"
                    os.replace(final_dir, backup_dir)
                try:
                    os.replace(stage_dir, final_dir)

                    pointer_path = self._pointer_path(kind, item_id if kind == "module" else None)
                    old_pointer = self.get_active(kind, item_id if kind == "module" else None)
                    old_version: Optional[str] = None
                    history: List[str] = []
                    if old_pointer is not None:
                        raw_old = old_pointer.get("version")
                        if isinstance(raw_old, str) and raw_old:
                            old_version = raw_old
                        raw_hist = old_pointer.get("history")
                        if isinstance(raw_hist, list):
                            history = [v for v in raw_hist if isinstance(v, str) and v]
                        if old_version and (not history or history[-1] != old_version):
                            history.append(old_version)

                    previous_version = old_version if (old_version and old_version != version) else (
                        old_pointer.get("previous_version") if old_pointer else None
                    )
                    if not history or history[-1] != version:
                        history.append(version)

                    inventory_digest = sha256_file(final_dir / INVENTORY_FILENAME)
                    pointer_payload: Dict[str, Any] = {
                        "schema": POINTER_SCHEMA_VERSION,
                        "kind": kind, "id": item_id, "version": version,
                        "path": str(final_dir),
                        "previous_version": previous_version,
                        "history": history,
                        "sha256": verified_sha256,
                        "inventory_sha256": inventory_digest,
                        "source": source,
                        "installed_at": _utc_now_iso(),
                        "verified": True,
                    }
                    if entrypoint:
                        pointer_payload["entrypoint"] = entrypoint
                    atomic_write_json(pointer_path, pointer_payload)
                except BaseException:
                    # Roll back directory swap if pointer write or promotion failed.
                    if backup_dir is not None and backup_dir.exists():
                        if final_dir.exists():
                            shutil.rmtree(final_dir, ignore_errors=True)
                        try:
                            os.replace(backup_dir, final_dir)
                        except OSError:
                            pass
                    raise
                if backup_dir is not None and backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
        except BaseException:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            raise

        return InstallResult(
            kind=kind,
            item_id=item_id,
            version=version,
            install_dir=final_dir,
            current_json=pointer_path,
            sha256=verified_sha256,
            previous_version=previous_version,
            source=source,
            download_result=download_result,
        )

    def _ensure_repo_discovery_for_network(self) -> None:
        """Enforce official repository discovery before any network artifact fetch (A21 / P0-07)."""
        need_discovery = (
            self.require_repo_discovery
            if self.require_repo_discovery is not None
            else (self.production and not self.allow_loopback_urls)
        )
        if need_discovery and not self._verified_repo_discovery:
            self.verify_official_repo_discovery()

    def _download_signed_artifact(
        self,
        entry: Mapping[str, Any],
        *,
        dest_path: Path,
        label: str,
    ) -> DownloadResult:
        """Single consolidated network artifact acquisition path (discovery + signed size + per-entry policy, A21)."""
        urls = _extract_entry_urls(entry)
        expected_sha256 = normalize_sha256(str(entry.get("sha256", "")))
        expected_size = self._extract_signed_size(entry, production=self.production, label=label)
        self._ensure_repo_discovery_for_network()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        return download_file(
            urls,
            dest_path,
            expected_sha256,
            expected_size=expected_size,
            config=self._artifact_download_config(urls),
            sleep_fn=self.sleep_fn,
            controller=self.cancel_controller,
        )

    def install_core(
        self,
        index_or_urls: Union[Mapping[str, Any], str, Sequence[str]],
        version: Optional[str] = None,
        *,
        public_key: Optional[PublicKeyInput] = None,
        module_check_hook: Optional[ModuleCheckHook] = None,
    ) -> InstallResult:
        """Install or upgrade Maya Core from a signed ``index.json`` via the unified network policy (A21)."""
        index_obj, _ = self._resolve_index_input(index_or_urls, public_key=public_key)
        core_section = index_obj.get("core")
        if not isinstance(core_section, Mapping):
            raise InstallIndexError("index.json is missing 'core' section")

        ver, entry = self._select_version_entry(core_section, version, label="core")
        expected_sha256 = normalize_sha256(str(entry.get("sha256", "")))
        filename = _entry_filename(entry, f"core-{ver}.zip")

        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        archive_dest = self.downloads_dir / f"core-{ver}-{expected_sha256[:12]}-{filename}"
        dl_res = self._download_signed_artifact(entry, dest_path=archive_dest, label=f"core@{ver}")
        entrypoint = entry.get("entrypoint") if isinstance(entry.get("entrypoint"), str) else None
        return self._stage_verify_and_promote(
            kind="core",
            item_id="core",
            version=ver,
            archive_path=dl_res.dest_path,
            verified_sha256=dl_res.sha256,
            source=dl_res.url,
            entrypoint=entrypoint,
            module_check_hook=module_check_hook,
            download_result=dl_res,
        )

    def install_module(
        self,
        index_or_urls: Union[Mapping[str, Any], str, Sequence[str]],
        module_id: str,
        version: Optional[str] = None,
        *,
        public_key: Optional[PublicKeyInput] = None,
        module_check_hook: Optional[ModuleCheckHook] = None,
    ) -> InstallResult:
        """Install or upgrade a model module from a signed ``index.json`` via the unified network policy (A21)."""
        mid = _validate_module_id(module_id)
        index_obj, _ = self._resolve_index_input(index_or_urls, public_key=public_key)
        modules_section = index_obj.get("modules")
        if not isinstance(modules_section, Mapping) or mid not in modules_section:
            raise InstallIndexError(f"module {mid!r} not found in index.json")

        ver, entry = self._select_version_entry(modules_section[mid], version, label=f"module {mid}")
        expected_sha256 = normalize_sha256(str(entry.get("sha256", "")))
        filename = _entry_filename(entry, f"{mid}-{ver}.zip")

        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        archive_dest = self.downloads_dir / f"mod-{mid}-{ver}-{expected_sha256[:12]}-{filename}"
        dl_res = self._download_signed_artifact(entry, dest_path=archive_dest, label=f"module {mid}@{ver}")
        return self._stage_verify_and_promote(
            kind="module",
            item_id=mid,
            version=ver,
            archive_path=dl_res.dest_path,
            verified_sha256=dl_res.sha256,
            source=dl_res.url,
            module_check_hook=module_check_hook,
            download_result=dl_res,
        )

    def rollback(
        self,
        kind: str,
        module_id: Optional[str] = None,
        *,
        target_version: Optional[str] = None,
        verify: bool = True,
        module_check_hook: Optional[ModuleCheckHook] = None,
    ) -> RollbackResult:
        """Roll back ``core`` or ``module`` active ``current.json`` to the previous verified version."""
        item_id = "core" if kind == "core" else _validate_module_id(module_id or "")
        pointer_path = self._pointer_path(kind, item_id if kind == "module" else None)
        current = self.get_active(kind, item_id if kind == "module" else None)
        if current is None:
            raise RollbackError(f"cannot rollback {kind} {item_id!r}: no active installation")

        active_ver = current.get("version")
        if not isinstance(active_ver, str) or not active_ver:
            raise RollbackError(f"corrupt current.json for {kind} {item_id!r}: missing version")

        raw_history = current.get("history")
        history: List[str] = [v for v in raw_history if isinstance(v, str) and v] if isinstance(raw_history, list) else []

        if target_version is not None:
            prev_ver = _validate_version(target_version)
            if prev_ver == active_ver:
                raise RollbackError(f"{kind} {item_id!r} is already at version {prev_ver!r}")
        else:
            prev_candidate = current.get("previous_version")
            if isinstance(prev_candidate, str) and prev_candidate and prev_candidate != active_ver:
                prev_ver = _validate_version(prev_candidate)
            else:
                earlier = [v for v in history if v != active_ver]
                if not earlier:
                    raise RollbackError(f"no previous version recorded for {kind} {item_id!r}")
                prev_ver = _validate_version(earlier[-1])

        target_dir = self._version_dir(kind, prev_ver, item_id if kind == "module" else None)
        if not target_dir.is_dir():
            raise RollbackError(f"previous version directory is missing: {target_dir}")

        if verify:
            if (target_dir / INVENTORY_FILENAME).is_file():
                _verify_dir_inventory(target_dir)
            if kind == "module":
                self.verify_module_dir(
                    target_dir,
                    module_id=item_id,
                    version=prev_ver,
                    module_check_hook=module_check_hook,
                )
            else:
                self.verify_core_dir(
                    target_dir,
                    version=prev_ver,
                    module_check_hook=module_check_hook,
                )

        # Trim history back to target version if present; compute next previous_version.
        new_history = list(history)
        while new_history and new_history[-1] == active_ver:
            new_history.pop()
        if not new_history or new_history[-1] != prev_ver:
            new_history.append(prev_ver)
        earlier_after = [v for v in new_history[:-1] if v != prev_ver]
        next_prev = earlier_after[-1] if earlier_after else None

        updated_pointer: Dict[str, Any] = {
            "schema": POINTER_SCHEMA_VERSION,
            "kind": kind,
            "id": item_id,
            "version": prev_ver,
            "path": str(target_dir),
            "previous_version": next_prev,
            "history": new_history,
            "rolled_back_from": active_ver,
            "rolled_back_at": _utc_now_iso(),
            "verified": bool(verify),
        }
        with self._locked():
            atomic_write_json(pointer_path, updated_pointer)

        return RollbackResult(
            kind=kind,
            item_id=item_id,
            rolled_back_from=active_ver,
            active_version=prev_ver,
            install_dir=target_dir,
            current_json=pointer_path,
        )

    def _validate_installed_app_dir(
        self,
        app_stage: Path,
        *,
        app_ver: str,
        budget: Optional[_ArchiveBudget] = None,
    ) -> None:
        """Verify ONE canonical runnable app via the shared validator and normalize to ``app_stage/maya_app`` (A18 / A28).

        Enforces:
        - Rejects multi-wheel archives, a wheel beside ANY extra `.py` file, and dual package roots.
        - Rejects non-canonical bare ``app/__init__.py`` or root ``__init__.py`` layouts.
        - Delegates wheel/tree validation to ``maya_app.resources.validate_app_directory`` checking
          distribution ``Name`` (``maya-engine``), ``Version``, ``WHEEL``, ``RECORD`` (with hashes),
          ``entry_points.txt``, duplicate ZIP members, and all 35 ``REQUIRED_APP_PYTHON_MODULES``,
          6 model manifests, and all web assets.
        - Normalizes the verified package into ``app_stage/maya_app/__init__.py`` so EVERY launcher,
          shim, ``launcher.pyw``, and ``http_server`` resolves the exact same path and inventory.
        """
        from ..resources import validate_app_directory

        if app_stage.is_symlink() or not app_stage.is_dir():
            raise ModuleCheckError(f"staged app directory missing or symlink for {app_ver!r}")
        wheel_files = sorted(
            p for p in app_stage.rglob("*")
            if p.is_file() and not p.is_symlink() and p.name.lower().endswith(".whl")
        )
        if len(wheel_files) == 1:
            wf = wheel_files[0]
            eff_max_m = budget.remaining_members() if budget is not None else MAX_ARCHIVE_MEMBERS
            _preflight_zip_eocd(wf, max_members=eff_max_m)
            with zipfile.ZipFile(wf, "r") as zf:
                _preflight_zip_file(zf, budget=budget, charge_budget=False)

        vres = validate_app_directory(
            app_stage,
            label=f"staged app {app_ver!r}",
            expected_version=app_ver,
            check_record_hashes=True,
        )
        if not vres["ok"]:
            raise ModuleCheckError("; ".join(vres["errors"][:6]))

        layout = vres.get("layout")
        if layout == "wheel":
            wf = Path(vres["wheel_path"])
            tmp_unpack = app_stage.parent / f".app-whl-unpack-{secrets.token_hex(6)}"
            try:
                _safe_extract_archive(wf, tmp_unpack, budget=budget)
                shutil.rmtree(app_stage)
                os.replace(tmp_unpack, app_stage)
            except BaseException:
                if tmp_unpack.exists():
                    shutil.rmtree(tmp_unpack, ignore_errors=True)
                raise
            # A28: Run identical directory validation AFTER unpacking a nested wheel!
            vres_post = validate_app_directory(
                app_stage,
                label=f"unpacked wheel app {app_ver!r}",
                expected_version=app_ver,
                check_record_hashes=True,
            )
            if not vres_post["ok"]:
                raise ModuleCheckError("; ".join(vres_post["errors"][:6]))
            return

        if layout == "nested_tree":
            nested_src = app_stage / "app" / "maya_app"
            tmp_norm = app_stage.parent / f".app-norm-{secrets.token_hex(6)}"
            try:
                tmp_norm.mkdir(parents=True, exist_ok=True)
                os.replace(nested_src, tmp_norm / "maya_app")
                shutil.rmtree(app_stage)
                os.replace(tmp_norm, app_stage)
            except BaseException:
                if tmp_norm.exists():
                    shutil.rmtree(tmp_norm, ignore_errors=True)
                raise

    def _stage_pack_into_dir(
        self,
        pack_id: str,
        archive_path: Path,
        target_root: Path,
        *,
        production: bool = False,
        expected_version: Optional[str] = None,
        budget: Optional[_ArchiveBudget] = None,
    ) -> Path:
        """Extract a backend pack zip into ``<target_root>/packs/<pack_id>/`` enforcing single-vendor and manifest/ABI rules (P0-04)."""
        if not _ri.is_allowed_backend_id(pack_id):
            raise InstallIndexError(f"unsupported backend pack id: {pack_id!r}")
        vendor = _ri.backend_vendor_for(pack_id)
        packs_dir = target_root / "packs"
        packs_dir.mkdir(parents=True, exist_ok=True)
        # Single-vendor rule: never co-install two packs of the same vendor (e.g. cuda12 + cuda13).
        for existing in list(packs_dir.iterdir()):
            if existing.is_dir() and existing.name != pack_id:
                try:
                    if _ri.backend_vendor_for(existing.name) == vendor:
                        shutil.rmtree(existing)
                except _ri.ReleaseIndexError:
                    pass

        stage_pack = packs_dir / f".stage-{pack_id}-{secrets.token_hex(6)}"
        dest_pack = packs_dir / pack_id
        try:
            _safe_extract_archive(archive_path, stage_pack, budget=budget)
            nested = stage_pack / "packs" / pack_id
            src_dir = nested if nested.is_dir() else stage_pack
            lib_files = [
                p for p in src_dir.rglob("*")
                if p.is_file() and not p.is_symlink() and p.name.lower().endswith((".so", ".dll", ".dylib"))
            ]
            if not lib_files:
                raise ModuleCheckError(f"backend pack {pack_id!r} archive contains no native library")
            if production:
                for lf in lib_files:
                    if _ri.is_placeholder_payload(lf.read_bytes()):
                        raise ModuleCheckError(f"production install rejects placeholder pack library {lf.name!r}")
                pm_path = src_dir / "pack_manifest.json"
                if not pm_path.is_file() or pm_path.is_symlink():
                    raise ModuleCheckError(
                        f"production backend pack {pack_id!r} is missing required pack_manifest.json"
                    )
                pm_doc = _read_json_file(pm_path, what="pack_manifest.json")
                if not isinstance(pm_doc, dict):
                    raise ModuleCheckError(f"pack_manifest.json for {pack_id!r} must be a JSON object")
                if str(pm_doc.get("id") or "") != pack_id:
                    raise ModuleCheckError(
                        f"pack_manifest.json id {pm_doc.get('id')!r} does not match expected pack {pack_id!r}"
                    )
                p_abi = pm_doc.get("backend_abi_major")
                if not isinstance(p_abi, int) or isinstance(p_abi, bool) or p_abi != _ri.BACKEND_ABI_MAJOR:
                    raise ModuleCheckError(
                        f"pack_manifest.json for {pack_id!r} has incompatible backend_abi_major {p_abi!r} "
                        f"(expected {_ri.BACKEND_ABI_MAJOR})"
                    )
                pm_ver = str(pm_doc.get("version") or "").strip()
                if not pm_ver:
                    raise ModuleCheckError(
                        f"production pack_manifest.json for {pack_id!r} is missing required 'version' field"
                    )
                if expected_version and pm_ver != str(expected_version):
                    raise ModuleCheckError(
                        f"pack_manifest.json version {pm_ver!r} != expected {expected_version!r}"
                    )
                decl_lib = str(pm_doc.get("library") or "").strip()
                if not decl_lib:
                    raise ModuleCheckError(f"pack_manifest.json for {pack_id!r} is missing required 'library' field")
                decl_path = _safe_extract_member_path(src_dir, decl_lib)
                if decl_path.is_symlink() or not decl_path.is_file():
                    raise ModuleCheckError(
                        f"pack_manifest.json for {pack_id!r} references missing library {decl_lib!r}"
                    )
            if dest_pack.exists():
                shutil.rmtree(dest_pack)
            shutil.move(str(src_dir), str(dest_pack))
        finally:
            if stage_pack.exists():
                shutil.rmtree(stage_pack, ignore_errors=True)
        return dest_pack

    def _artifact_download_config(self, signed_urls: Sequence[str]) -> DownloadConfig:
        """Bind artifact download URLs strictly to the verified signed index entry and loopback policy (A21 / P0-07)."""
        base = self.download_config
        if not self.production and base.initial_url_validator is None:
            if self.allow_loopback_urls:
                return base
            def _non_loopback_validator(url: str) -> None:
                from urllib.parse import urlparse
                host = (urlparse(url).hostname or "").strip().lower()
                if host in ("localhost", "127.0.0.1", "::1") or host.startswith("127."):
                    raise _repo_id.RepoIdentityError(
                        f"loopback artifact URL {url!r} rejected (allow_loopback_urls=False)"
                    )
            return DownloadConfig(
                timeout=base.timeout,
                max_retries=base.max_retries,
                backoff_base=base.backoff_base,
                backoff_max=base.backoff_max,
                chunk_size=base.chunk_size,
                user_agent=base.user_agent,
                allowed_schemes=base.allowed_schemes,
                max_redirects=base.max_redirects,
                allow_https_downgrade=base.allow_https_downgrade,
                cleanup_part_on_hash_mismatch=base.cleanup_part_on_hash_mismatch,
                cleanup_part_on_cancel=base.cleanup_part_on_cancel,
                redirect_validator=base.redirect_validator,
                initial_url_validator=_non_loopback_validator,
                forbid_auto_redirect_opener=base.forbid_auto_redirect_opener,
            )
        signed_validator = _repo_id.make_signed_asset_url_validator(
            signed_urls,
            allow_loopback=self.allow_loopback_urls,
        )
        eff_redirect = base.redirect_validator
        if self.production and eff_redirect is None:
            eff_redirect = _repo_id.make_official_redirect_validator(
                allow_cdn=True,
                allow_loopback=self.allow_loopback_urls,
            )
        return DownloadConfig(
            timeout=base.timeout,
            max_retries=base.max_retries,
            backoff_base=base.backoff_base,
            backoff_max=base.backoff_max,
            chunk_size=base.chunk_size,
            user_agent=base.user_agent,
            allowed_schemes=base.allowed_schemes,
            max_redirects=base.max_redirects,
            allow_https_downgrade=base.allow_https_downgrade,
            cleanup_part_on_hash_mismatch=base.cleanup_part_on_hash_mismatch,
            cleanup_part_on_cancel=base.cleanup_part_on_cancel,
            redirect_validator=eff_redirect,
            initial_url_validator=signed_validator,
            forbid_auto_redirect_opener=(True if self.production else base.forbid_auto_redirect_opener),
        )

    @staticmethod
    def _extract_signed_size(entry: Mapping[str, Any], *, production: bool, label: str) -> Optional[int]:
        raw_sz = entry.get("size")
        if raw_sz is None:
            if production:
                raise InstallIndexError(f"{label}: production signed index entry is missing required 'size'")
            return None
        if not isinstance(raw_sz, int) or isinstance(raw_sz, bool) or raw_sz <= 0:
            raise InstallIndexError(f"{label}: signed index entry has invalid size {raw_sz!r}")
        return int(raw_sz)

    def _write_immutable_release_meta_locked(
        self,
        *,
        rel_ver: str,
        payload_key: str,
        core_sha: str,
        entrypoint_rel: str,
        installed_packs: Sequence[str],
        recorded_mods: Mapping[str, str],
        app_meta: Optional[Mapping[str, Any]],
        inv_sha: str,
        inventory: Mapping[str, Any],
        verified_repo: str,
        source: str,
        signed_index: Optional[Mapping[str, Any]],
        pack_sha256s: Optional[Mapping[str, str]] = None,
        module_sha256s: Optional[Mapping[str, str]] = None,
        core_build_mode: str = _ri.CORE_BUILD_MODE_MODULAR,
        builtin_models: Sequence[str] = (),
    ) -> Tuple[str, Path, str]:
        """Persist a content-addressed immutable metadata snapshot keyed by exact (payload, source, signed_index, entrypoint) (P0-06 / M1)."""
        norm_mode = _ri.normalize_core_build_mode(core_build_mode)
        norm_builtin_models = _ri.normalize_builtin_models(
            list(builtin_models) if norm_mode == _ri.CORE_BUILD_MODE_BUILTIN else None,
            core_build_mode=norm_mode,
            require_non_empty_for_builtin=(self.production and norm_mode == _ri.CORE_BUILD_MODE_BUILTIN),
        )
        snapshot_identity = {
            "schema": 2,
            "version": rel_ver,
            "payload_key": payload_key,
            "core_sha256": core_sha,
            "core_build_mode": norm_mode,
            "builtin_models": list(norm_builtin_models),
            "entrypoint": entrypoint_rel,
            "packs": list(installed_packs),
            "pack_sha256s": {str(k): str(v) for k, v in sorted((pack_sha256s or {}).items())},
            "modules": {str(k): str(v) for k, v in sorted(recorded_mods.items())},
            "module_sha256s": {str(k): str(v) for k, v in sorted((module_sha256s or {}).items())},
            "app": dict(app_meta) if app_meta is not None else None,
            "inventory_sha256": inv_sha,
            "verified_repo": verified_repo,
            "source": source,
            "signed_index": dict(signed_index) if signed_index is not None else None,
        }
        snapshot_digest = sha256_bytes(canonical_json_bytes(snapshot_identity))[:12]
        release_key = f"{rel_ver}-{snapshot_digest}"
        meta_doc: Dict[str, Any] = {
            "schema": 2,
            "version": rel_ver,
            "release_key": release_key,
            "payload_key": payload_key,
            "core_sha256": core_sha,
            "core_build_mode": norm_mode,
            "builtin_models": list(norm_builtin_models),
            "entrypoint": entrypoint_rel,
            "packs": list(installed_packs),
            "pack_sha256s": {str(k): str(v) for k, v in sorted((pack_sha256s or {}).items())},
            "modules": {str(k): str(v) for k, v in sorted(recorded_mods.items())},
            "module_sha256s": {str(k): str(v) for k, v in sorted((module_sha256s or {}).items())},
            "app": dict(app_meta) if app_meta is not None else None,
            "inventory_sha256": inv_sha,
            "inventory": inventory,
            "verified_repo": verified_repo,
            "source": source,
            "signed_index": dict(signed_index) if signed_index is not None else None,
        }
        rendered = (json.dumps(meta_doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        expected_meta_sha = sha256_bytes(rendered)
        self.release_meta_root.mkdir(parents=True, exist_ok=True)
        meta_path = self.release_meta_path(release_key)
        if meta_path.exists():
            if meta_path.is_symlink() or not meta_path.is_file():
                raise InstallError(f"existing release metadata path is invalid: {meta_path}")
            existing_bytes = meta_path.read_bytes()
            if sha256_bytes(existing_bytes) != expected_meta_sha:
                # Never overwrite metadata underneath an active or historical key; disambiguate cleanly.
                full_digest = sha256_bytes(canonical_json_bytes(snapshot_identity))[:20]
                release_key = f"{rel_ver}-{full_digest}"
                meta_doc["release_key"] = release_key
                rendered = (json.dumps(meta_doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                expected_meta_sha = sha256_bytes(rendered)
                meta_path = self.release_meta_path(release_key)
                if meta_path.exists() and sha256_bytes(meta_path.read_bytes()) != expected_meta_sha:
                    raise InstallError(f"refusing to overwrite existing immutable release metadata {meta_path}")
                if not meta_path.exists():
                    atomic_write_bytes(meta_path, rendered)
        else:
            atomic_write_bytes(meta_path, rendered)
        return release_key, meta_path, expected_meta_sha

    def install_pack(
        self,
        index_or_urls: Union[Mapping[str, Any], str, Sequence[str]],
        pack_id: str,
        version: Optional[str] = None,
        *,
        public_key: Optional[PublicKeyInput] = None,
        probe_binary: bool = True,
        run_native_module_check: Optional[bool] = None,
    ) -> InstallResult:
        """Install a signed GPU backend pack next to the active Maya Core binary with complete signed release verification (P0-06/P0-04)."""
        if not _ri.is_allowed_backend_id(pack_id):
            raise InstallIndexError(f"unsupported backend pack id: {pack_id!r}")
        index_obj, _ = self._resolve_index_input(index_or_urls, public_key=public_key)
        packs_section = index_obj.get("packs")
        if not isinstance(packs_section, Mapping) or pack_id not in packs_section:
            raise InstallIndexError(f"backend pack {pack_id!r} not found in index.json")
        ver, entry = self._select_version_entry(packs_section[pack_id], version, label=f"pack {pack_id}")
        urls = _extract_entry_urls(entry)
        expected_sha256 = normalize_sha256(str(entry.get("sha256", "")))
        expected_size = self._extract_signed_size(entry, production=self.production, label=f"pack {pack_id}@{ver}")
        filename = _entry_filename(entry, f"maya-pack-{pack_id}-{ver}.zip")

        core_bin = self.active_core_binary()
        if core_bin is None:
            raise InstallError("cannot install backend pack before maya-core is installed")

        # Require complete signed record matching active release BEFORE downloading or staging (P0-06).
        cur_rel_pre = self.get_active_release()
        if cur_rel_pre is None:
            raise InstallError("cannot install backend pack without an active verified release")
        cur_info_pre = self.verify_active_release(probe_binary=False)
        cur_ver_pre: str = cur_info_pre["version"]
        cur_meta_pre: Dict[str, Any] = cur_info_pre["meta"]
        cur_rel_key_pre: str = str(cur_info_pre["release_key"])
        cur_inv_sha_pre: str = str(cur_meta_pre.get("inventory_sha256") or "")
        cur_meta_sha_pre: str = str(cur_rel_pre.get("meta_sha256") or "")
        cur_build_mode_pre: str = self._resolve_core_build_mode_from_meta(
            cur_meta_pre, label=f"active release {cur_rel_key_pre!r}"
        )
        cur_builtin_models_pre: Tuple[str, ...] = self._resolve_builtin_models_from_meta(
            cur_meta_pre,
            core_build_mode=cur_build_mode_pre,
            label=f"active release {cur_rel_key_pre!r}",
        )
        eff_native_mod_pack = (
            bool(run_native_module_check)
            if run_native_module_check is not None
            else bool(probe_binary)
        )
        is_strict_idx = (
            self.production
            or index_obj.get("schema") == _ri.RELEASE_INDEX_SCHEMA_VERSION
            or isinstance(index_obj.get("releases"), Mapping)
        )
        if is_strict_idx:
            rel_sec = index_obj.get("releases")
            if not isinstance(rel_sec, Mapping) or cur_ver_pre not in rel_sec or not isinstance(rel_sec[cur_ver_pre], Mapping):
                raise InstallIndexError(
                    f"signed index does not contain a complete release record for active version {cur_ver_pre!r}"
                )
            rel_rec = rel_sec[cur_ver_pre]
            allowed_packs = rel_rec.get("packs")
            if not isinstance(allowed_packs, list) or pack_id not in allowed_packs:
                raise InstallIndexError(
                    f"backend pack {pack_id!r} is not authorised by signed release record {cur_ver_pre!r}"
                )
            if ver != cur_ver_pre:
                raise InstallIndexError(
                    f"backend pack {pack_id!r} version {ver!r} does not match active signed release {cur_ver_pre!r}"
                )
            core_sec = index_obj.get("core")
            if not isinstance(core_sec, Mapping) or cur_ver_pre not in core_sec:
                raise InstallIndexError(f"signed index is missing core record for {cur_ver_pre!r}")
            signed_core_sha = normalize_sha256(str(core_sec[cur_ver_pre].get("sha256") or ""))
            active_core_sha = str(cur_meta_pre.get("core_sha256") or "")
            if active_core_sha and normalize_sha256(active_core_sha) != signed_core_sha:
                raise InstallIndexError("signed index core_sha256 does not match active release core_sha256")
            rel_mods = rel_rec.get("modules") if isinstance(rel_rec.get("modules"), Mapping) else {}
            for mid, mver in (cur_meta_pre.get("modules") or {}).items():
                if rel_mods.get(mid) != str(mver):
                    raise InstallIndexError(
                        f"signed index does not authorise active module {mid}@{mver} for release {cur_ver_pre!r}"
                    )
            # A20: Pre-validate ALL retained component digests (core, packs, modules, app) against incoming signed index!
            pre_prospective_packs = sorted(
                set(
                    p for p in (cur_meta_pre.get("packs") or [])
                    if isinstance(p, str) and _ri.backend_vendor_for(p) != _ri.backend_vendor_for(pack_id)
                ) | {pack_id}
            )
            pre_pack_shas = {
                k: v for k, v in (cur_meta_pre.get("pack_sha256s") or {}).items()
                if k in pre_prospective_packs and k != pack_id
            }
            pre_pack_shas[pack_id] = expected_sha256
            pre_prospective_meta = {
                "version": cur_ver_pre,
                "core_sha256": cur_meta_pre.get("core_sha256"),
                "core_build_mode": cur_build_mode_pre,
                "builtin_models": list(cur_builtin_models_pre),
                "entrypoint": cur_meta_pre.get("entrypoint"),
                "packs": pre_prospective_packs,
                "pack_sha256s": pre_pack_shas,
                "modules": dict(cur_meta_pre.get("modules") or {}),
                "module_sha256s": dict(cur_meta_pre.get("module_sha256s") or {}),
                "app": dict(cur_meta_pre["app"]) if isinstance(cur_meta_pre.get("app"), Mapping) else None,
                "signed_index": dict(getattr(index_obj, "signed_document", index_obj)),
            }
            self._revalidate_signed_index_for_meta(
                pre_prospective_meta,
                label=f"pre-download pack {pack_id!r}@{cur_ver_pre}",
            )

        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        archive_dest = self.downloads_dir / f"pack-{pack_id}-{ver}-{expected_sha256[:12]}-{filename}"
        dl_res = self._download_signed_artifact(entry, dest_path=archive_dest, label=f"pack {pack_id}@{ver}")
        # Stage a brand-new immutable release directory with the pack BEFORE probing or flipping active_release.json!
        with self._locked():
            self._reconcile_pending_commit_locked()
            cur_rel = self.get_active_release()
            if cur_rel is None:
                raise InstallError("cannot install backend pack without an active verified release")
            cur_info = self.verify_active_release(probe_binary=False)
            # Pin exact starting snapshot identity across download: abort if active release changed concurrently (P0-06).
            if (
                str(cur_info["release_key"]) != cur_rel_key_pre
                or str(cur_info["meta"].get("inventory_sha256") or "") != cur_inv_sha_pre
                or str(cur_rel.get("meta_sha256") or "") != cur_meta_sha_pre
            ):
                raise InstallError(
                    "active release changed concurrently during pack download; retry pack installation against the new active release"
                )
            cur_dir: Path = cur_info["release_dir"]
            cur_ver: str = cur_info["version"]
            cur_meta: Dict[str, Any] = cur_info["meta"]
            stage_dir = self.releases_root / f".stage-pack-{pack_id}-{ver}-{secrets.token_hex(6)}"
            try:
                shutil.copytree(cur_dir, stage_dir, symlinks=False)
                staged_exe = _find_core_entrypoint(stage_dir, cur_meta.get("entrypoint"))
                if staged_exe is None:
                    raise ModuleCheckError(f"staged release missing core executable for pack {pack_id!r}")
                self._stage_pack_into_dir(
                    pack_id,
                    dl_res.dest_path,
                    staged_exe.parent,
                    production=self.production,
                    expected_version=ver,
                )
                packs_dir = staged_exe.parent / "packs"
                installed_packs = sorted(
                    p.name for p in packs_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
                ) if packs_dir.is_dir() else [pack_id]
                if is_strict_idx:
                    rel_allowed = set((index_obj.get("releases") or {}).get(cur_ver, {}).get("packs") or [])
                    for ip in installed_packs:
                        if ip not in rel_allowed:
                            raise InstallIndexError(
                                f"resulting pack {ip!r} is not authorised by signed release {cur_ver!r}"
                            )
                cur_build_mode = self._resolve_core_build_mode_from_meta(
                    cur_meta,
                    signed_index=dict(getattr(index_obj, "signed_document", index_obj)),
                    label=f"pack update {pack_id!r}@{cur_ver}",
                )
                cur_builtin_models = self._resolve_builtin_models_from_meta(
                    cur_meta,
                    signed_index=dict(getattr(index_obj, "signed_document", index_obj)),
                    core_build_mode=cur_build_mode,
                    label=f"pack update {pack_id!r}@{cur_ver}",
                )
                self._verify_core_manifest_mode_and_builtins(
                    stage_dir,
                    version=cur_ver,
                    core_build_mode=cur_build_mode,
                    builtin_models=cur_builtin_models,
                    label=f"pack update {pack_id!r}@{cur_ver}",
                )
                mods_recorded = dict(cur_meta.get("modules") or {})
                mods_stage_root = staged_exe.parent / "modules"
                mods_present = (
                    sorted(p.name for p in mods_stage_root.iterdir() if p.is_dir() and not p.name.startswith(".") and not p.is_symlink())
                    if mods_stage_root.is_dir()
                    else []
                )
                if sorted(mods_recorded.keys()) != mods_present:
                    raise ModuleCheckError(
                        f"copied stage module set mismatch on pack update {pack_id!r}: "
                        f"recorded {sorted(mods_recorded.keys())!r}, found {mods_present!r}"
                    )
                is_prod_modular_pack = bool(
                    self.production and (cur_build_mode != _ri.CORE_BUILD_MODE_BUILTIN or mods_recorded)
                )
                if is_prod_modular_pack or mods_recorded:
                    if is_prod_modular_pack and sorted(mods_recorded.keys()) != sorted(_ri.IN_SCOPE_MODELS):
                        raise ModuleCheckError(
                            f"modular production pack update {pack_id!r}@{cur_ver} requires all 6 production modules; "
                            f"found {sorted(mods_recorded.keys())!r}"
                        )
                    validate_staged_modules_root(
                        mods_stage_root,
                        expected_modules=(
                            list(_ri.IN_SCOPE_MODELS) if is_prod_modular_pack else sorted(mods_recorded.keys())
                        ),
                        platform_id=self.expected_platform,
                        require_catalogue=bool(is_prod_modular_pack),
                        require_libraries=self.production,
                    )
                    if is_prod_modular_pack:
                        for mid, mver in sorted(mods_recorded.items()):
                            self.verify_module_dir(
                                mods_stage_root / str(mid),
                                module_id=str(mid),
                                version=str(mver),
                                core_binary=None,
                                run_native_probe=False,
                            )
                        if eff_native_mod_pack:
                            run_native_stage_root_module_check(
                                staged_exe,
                                mods_stage_root,
                                expected_modules=_ri.IN_SCOPE_MODELS,
                                timeout=self.probe_timeout,
                                cancel_controller=self.cancel_controller,
                            )
                    else:
                        for mid, mver in sorted(mods_recorded.items()):
                            self.verify_module_dir(
                                mods_stage_root / str(mid),
                                module_id=str(mid),
                                version=str(mver),
                                core_binary=(staged_exe if eff_native_mod_pack else None),
                            )
                if cur_build_mode == _ri.CORE_BUILD_MODE_BUILTIN and eff_native_mod_pack and cur_builtin_models:
                    run_native_builtin_inventory_check(
                        staged_exe,
                        expected_builtin_models=cur_builtin_models,
                        timeout=self.probe_timeout,
                        cancel_controller=self.cancel_controller,
                    )
                if probe_binary:
                    probe_native_binary(
                        staged_exe,
                        expected_packs=installed_packs,
                        timeout=self.packs_probe_timeout,
                        cancel_controller=self.cancel_controller,
                    )
                _fsync_tree(stage_dir)
                inventory = _compute_dir_inventory(stage_dir)
                inv_sha = sha256_bytes(canonical_json_bytes(inventory))
                core_sha = str(cur_meta.get("core_sha256") or cur_rel.get("core_sha256") or "")
                pack_shas = dict(cur_meta.get("pack_sha256s") or {})
                pack_shas = {k: v for k, v in pack_shas.items() if k in installed_packs}
                pack_shas[pack_id] = dl_res.sha256
                mod_shas = dict(cur_meta.get("module_sha256s") or {})
                app_meta = dict(cur_meta["app"]) if isinstance(cur_meta.get("app"), Mapping) else None
                app_ver = str(app_meta.get("version") or "").strip() or None if app_meta is not None else None
                payload_digest = sha256_bytes(
                    canonical_json_bytes(
                        {
                            "version": cur_ver,
                            "core_sha256": core_sha,
                            "core_build_mode": cur_build_mode,
                            "builtin_models": list(cur_builtin_models),
                            "packs": installed_packs,
                            "modules": mods_recorded,
                            "app": app_meta,
                            "inventory_sha256": inv_sha,
                        }
                    )
                )[:12]
                payload_key = f"{cur_ver}-{payload_digest}"
                signed_doc = dict(getattr(index_obj, "signed_document", index_obj))
                verified_repo_val = str(
                    getattr(index_obj, "verified_repo", None)
                    or index_obj.get("verified_repo")
                    or index_obj.get("repo")
                    or cur_meta.get("verified_repo")
                    or ""
                )
                staged_exe_rel = staged_exe.relative_to(stage_dir).as_posix()
                # A20: Validate COMPLETE prospective metadata against the incoming signed index BEFORE publishing!
                prospective_meta = {
                    "version": cur_ver,
                    "core_sha256": core_sha,
                    "core_build_mode": cur_build_mode,
                    "builtin_models": list(cur_builtin_models),
                    "entrypoint": staged_exe_rel,
                    "packs": list(installed_packs),
                    "pack_sha256s": dict(pack_shas),
                    "modules": dict(mods_recorded),
                    "module_sha256s": dict(mod_shas),
                    "app": app_meta,
                    "signed_index": signed_doc,
                }
                self._revalidate_signed_index_for_meta(
                    prospective_meta,
                    label=f"prospective pack {pack_id!r}@{cur_ver}",
                )
                release_key, _meta_path, meta_sha = self._write_immutable_release_meta_locked(
                    rel_ver=cur_ver,
                    payload_key=payload_key,
                    core_sha=core_sha,
                    entrypoint_rel=staged_exe_rel,
                    installed_packs=installed_packs,
                    recorded_mods=mods_recorded,
                    app_meta=app_meta,
                    inv_sha=inv_sha,
                    inventory=inventory,
                    verified_repo=verified_repo_val,
                    source=dl_res.url,
                    signed_index=signed_doc,
                    pack_sha256s=pack_shas,
                    module_sha256s=mod_shas,
                    core_build_mode=cur_build_mode,
                    builtin_models=cur_builtin_models,
                )
                final_rel_dir = self.releases_root / payload_key
                self._promote_staged_release_dir_locked(stage_dir, final_rel_dir, inventory)
                final_exe = _find_core_entrypoint(final_rel_dir, cur_meta.get("entrypoint"))
                assert final_exe is not None
                prev_active_bytes = self.active_release_path.read_bytes() if self.active_release_path.is_file() else None
                pack_active_replaced = False

                def _mark_pack_active_replaced() -> None:
                    nonlocal pack_active_replaced
                    pack_active_replaced = True

                try:
                    self._publish_active_release_locked(
                        old_active=cur_rel,
                        rel_ver=cur_ver,
                        release_key=release_key,
                        payload_key=payload_key,
                        final_rel_dir=final_rel_dir,
                        final_exe=final_exe,
                        installed_packs=installed_packs,
                        recorded_mods=mods_recorded,
                        core_sha=core_sha,
                        inv_sha=inv_sha,
                        meta_sha=meta_sha,
                        verified_repo=verified_repo_val,
                        source=dl_res.url,
                        app_version=app_ver,
                        core_build_mode=cur_build_mode,
                        builtin_models=cur_builtin_models,
                        on_replaced=_mark_pack_active_replaced,
                    )
                except BaseException:
                    try:
                        cur_pack_disk: Any = (
                            self.active_release_path.read_bytes()
                            if self.active_release_path.is_file()
                            else None
                        )
                    except OSError:
                        cur_pack_disk = object()
                    if pack_active_replaced or (cur_pack_disk != prev_active_bytes):
                        if prev_active_bytes is not None:
                            atomic_write_bytes(self.active_release_path, prev_active_bytes)
                        elif self.active_release_path.exists():
                            self.active_release_path.unlink()
                            _fsync_dir(self.active_release_path.parent)
                    raise
                final_pack_dir = final_exe.parent / "packs" / pack_id
            except BaseException:
                if stage_dir.exists():
                    shutil.rmtree(stage_dir, ignore_errors=True)
                raise
        return InstallResult(
            kind="pack",
            item_id=pack_id,
            version=ver,
            install_dir=final_pack_dir,
            current_json=self.active_release_path,
            sha256=dl_res.sha256,
            previous_version=None,
            source=dl_res.url,
            download_result=dl_res,
        )

    def _promote_staged_release_dir_locked(
        self,
        stage_dir: Path,
        final_rel_dir: Path,
        expected_inventory: Mapping[str, Any],
    ) -> None:
        """Promote ``stage_dir`` to ``final_rel_dir``; verify before reuse, restore backup on failed move, and fsync parent dir (P0-06)."""
        if not final_rel_dir.exists():
            os.replace(stage_dir, final_rel_dir)
            _fsync_dir(final_rel_dir.parent)
            return
        try:
            _verify_dir_inventory(final_rel_dir, expected_inventory=expected_inventory)
            # Existing directory matches exact authenticated inventory byte-for-byte -> safe reuse.
            shutil.rmtree(stage_dir, ignore_errors=True)
        except (RollbackError, InstallError, OSError):
            # Existing directory is corrupt or mismatched -> quarantine it and replace with fresh verified stage!
            self.quarantine_root.mkdir(parents=True, exist_ok=True)
            q_dest = self.quarantine_root / f"{final_rel_dir.name}-corrupt-{secrets.token_hex(6)}"
            os.replace(final_rel_dir, q_dest)
            try:
                os.replace(stage_dir, final_rel_dir)
            except BaseException:
                # Restore backup if the second move fails so the prior payload is never lost (P0-06).
                if q_dest.exists() and not final_rel_dir.exists():
                    try:
                        os.replace(q_dest, final_rel_dir)
                    except OSError:
                        pass
                raise
            _fsync_dir(final_rel_dir.parent)

    def _publish_active_release_locked(
        self,
        *,
        old_active: Optional[Mapping[str, Any]],
        rel_ver: str,
        release_key: str,
        payload_key: Optional[str] = None,
        final_rel_dir: Path,
        final_exe: Path,
        installed_packs: Sequence[str],
        recorded_mods: Mapping[str, str],
        core_sha: str,
        inv_sha: str,
        meta_sha: str,
        verified_repo: str,
        source: str,
        app_version: Optional[str] = None,
        core_build_mode: str = _ri.CORE_BUILD_MODE_MODULAR,
        builtin_models: Sequence[str] = (),
        on_replaced: Optional[Callable[[], None]] = None,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        eff_payload_key = payload_key or release_key
        old_ver = str(old_active.get("version")) if old_active and old_active.get("version") else None
        old_rel_key = str(old_active.get("release_key") or "") if old_active else ""
        history: List[str] = []
        if old_active and isinstance(old_active.get("history"), list):
            history = [v for v in old_active["history"] if isinstance(v, str) and v]
        if old_ver and (not history or history[-1] != old_ver):
            history.append(old_ver)

        key_history: List[str] = []
        if old_active and isinstance(old_active.get("release_key_history"), list):
            key_history = [k for k in old_active["release_key_history"] if isinstance(k, str) and k]
        if old_rel_key and (not key_history or key_history[-1] != old_rel_key):
            key_history.append(old_rel_key)

        switched = bool(old_rel_key and old_rel_key != release_key)
        prev_ver = old_ver if switched else (old_active.get("previous_version") if old_active else None)
        prev_rel_key = old_rel_key if switched else (old_active.get("previous_release_key") if old_active else None)
        prev_release_dir = str(old_active.get("release_dir")) if switched and old_active and old_active.get("release_dir") else (
            old_active.get("previous_release_dir") if old_active else None
        )
        prev_inventory_sha = str(old_active.get("inventory_sha256")) if switched and old_active else (
            old_active.get("previous_inventory_sha256") if old_active else None
        )
        prev_meta_sha = str(old_active.get("meta_sha256")) if switched and old_active else (
            old_active.get("previous_meta_sha256") if old_active else None
        )

        rollback_inventory: List[Dict[str, Any]] = []
        if old_active and isinstance(old_active.get("rollback_inventory"), list):
            for item in old_active["rollback_inventory"]:
                if isinstance(item, Mapping):
                    rollback_inventory.append(dict(item))
        if switched and old_active and old_active.get("release_dir"):
            rollback_inventory.append(
                {
                    "version": old_ver,
                    "release_key": old_rel_key,
                    "payload_key": str(old_active.get("payload_key") or old_rel_key),
                    "release_dir": str(old_active.get("release_dir")),
                    "inventory_sha256": str(old_active.get("inventory_sha256") or ""),
                    "meta_sha256": str(old_active.get("meta_sha256") or ""),
                    "core_sha256": str(old_active.get("core_sha256") or ""),
                    "packs": list(old_active.get("packs") or []),
                    "modules": dict(old_active.get("modules") or {}),
                    "builtin_models": list(old_active.get("builtin_models") or []),
                }
            )
            rollback_inventory = rollback_inventory[-16:]

        if not history or history[-1] != rel_ver:
            history.append(rel_ver)
        if not key_history or key_history[-1] != release_key:
            key_history.append(release_key)

        norm_pub_mode = _ri.normalize_core_build_mode(core_build_mode)
        norm_pub_bm = _ri.normalize_builtin_models(
            list(builtin_models) if norm_pub_mode == _ri.CORE_BUILD_MODE_BUILTIN else None,
            core_build_mode=norm_pub_mode,
            require_non_empty_for_builtin=(self.production and norm_pub_mode == _ri.CORE_BUILD_MODE_BUILTIN),
        )
        active_payload: Dict[str, Any] = {
            "schema": ACTIVE_RELEASE_SCHEMA_VERSION,
            "publication_id": self._new_publication_id(),
            "version": rel_ver,
            "release_key": release_key,
            "payload_key": eff_payload_key,
            "release_dir": str(final_rel_dir),
            "core_binary": str(final_exe),
            "core_build_mode": norm_pub_mode,
            "builtin_models": list(norm_pub_bm),
            "entrypoint": final_exe.relative_to(final_rel_dir).as_posix(),
            "active_modules_dir": str(final_exe.parent / "modules"),
            "packs": list(installed_packs),
            "modules": {str(k): str(v) for k, v in sorted(recorded_mods.items())},
            "app_version": app_version,
            "previous_version": prev_ver,
            "previous_release_key": prev_rel_key,
            "previous_release_dir": prev_release_dir,
            "previous_inventory_sha256": prev_inventory_sha,
            "previous_meta_sha256": prev_meta_sha,
            "rollback_inventory": rollback_inventory,
            "history": history,
            "release_key_history": key_history,
            "core_sha256": core_sha,
            "inventory_sha256": inv_sha,
            "meta_sha256": meta_sha,
            "verified_repo": verified_repo,
            "source": source,
            "installed_at": _utc_now_iso(),
            "verified": True,
        }
        # Single atomic durable pointer publication: all readers derive executable & discovery from here (A06).
        atomic_write_json(self.active_release_path, active_payload, on_replaced=on_replaced)
        return active_payload, prev_ver

    @staticmethod
    def _is_absent_sentinel(val: Any) -> bool:
        return val is ABSENT or val == ABSENT_TOKEN

    @staticmethod
    def _verify_staged_import_identities_locked(entry: Mapping[str, Any]) -> Dict[str, Any]:
        """Recheck staged model file identities under the shared writer lock before committing library.json (A01)."""
        from .local_gguf import is_gguf

        raw_root = str(entry.get("path") or "").strip()
        if not raw_root:
            raise ModelImportError("staged library entry missing 'path'")
        root = Path(raw_root)
        if root.is_symlink() or not root.is_dir():
            raise ModelImportError(f"staged model directory disappeared or became symlink before commit: {root}")
        staged_idents = entry.get("_staged_identities")
        if isinstance(staged_idents, Mapping) and staged_idents:
            for rel, exp_ident in staged_idents.items():
                if not isinstance(rel, str) or not isinstance(exp_ident, (list, tuple)) or len(exp_ident) != 4:
                    continue
                target = root / rel
                if not target.is_file() or (target.is_symlink() and not is_gguf(target)):
                    raise ModelImportError(
                        f"staged weight file {rel!r} disappeared before library commit (concurrent deletion); retry import"
                    )
                st = target.stat()
                actual_ident = (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
                if actual_ident != tuple(int(x) for x in exp_ident):
                    raise ModelImportError(
                        f"staged weight file {rel!r} changed identity before library commit; retry import"
                    )
        else:
            # Verify all listed weight/companion files still exist and match recorded size.
            for list_k in ("gguf_files", "fitq_files", "safetensors_files", "companion_files"):
                flist = entry.get(list_k)
                if not isinstance(flist, list):
                    continue
                for rec in flist:
                    if not isinstance(rec, Mapping) or not rec.get("path"):
                        continue
                    target = root / str(rec["path"])
                    if not target.is_file() or (target.is_symlink() and not is_gguf(target)):
                        raise ModelImportError(
                            f"staged file {rec['path']!r} disappeared before library commit; retry import"
                        )
                    rec_sz = rec.get("size")
                    if isinstance(rec_sz, int) and not isinstance(rec_sz, bool) and target.stat().st_size != rec_sz:
                        raise ModelImportError(
                            f"staged file {rec['path']!r} changed size before library commit; retry import"
                        )
        clean_entry = {
            k: v
            for k, v in entry.items()
            if k not in ("_staged_identities", "_library_key_meta")
        }
        return clean_entry

    def _load_library_doc(self, *, allow_missing: bool = True) -> Tuple[Optional[Dict[str, Any]], Optional[bytes]]:
        """Read and validate library.json without an artificial 1 MiB cap, propagating all read/format errors (R7-1)."""
        lp = self.library_path
        if lp.is_symlink():
            raise ModelImportError(f"library.json cannot be a symlink: {lp}")
        if not lp.exists():
            if allow_missing:
                return None, None
            raise ModelImportError(f"library.json does not exist: {lp}")
        if not lp.is_file():
            raise ModelImportError(f"library.json is not a regular file: {lp}")
        try:
            raw = lp.read_bytes()
        except OSError as exc:
            raise ModelImportError(f"failed to read library.json at {lp}: {exc}") from exc
        if not raw:
            raise ModelImportError(f"empty library.json at {lp}")
        try:
            loaded = _strict_json_loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ModelImportError(f"corrupt library.json at {lp}: {exc}") from exc
        if not isinstance(loaded, dict) or not isinstance(loaded.get("models"), dict):
            raise ModelImportError(f"corrupt library.json at {lp}")
        return loaded, raw

    def _prepare_staged_bootstrap_plan_locked(
        self,
        staged_model_commit: Mapping[str, Any],
    ) -> List[Tuple[Path, Optional[bytes], bytes]]:
        """Validate ALL expected generations (including reused config hash, A07) and render target bytes under lock."""
        # 1a. Verify reused config hash under lock when no config write is planned (A07)!
        verify_cfg_raw = staged_model_commit.get("verify_config_path")
        expected_cfg_sha = staged_model_commit.get("expected_config_sha")
        if verify_cfg_raw is not None:
            v_cfg_p = Path(verify_cfg_raw)
            if v_cfg_p.is_symlink() or not v_cfg_p.is_file():
                raise InstallError(
                    f"reused config {v_cfg_p.name!r} disappeared or became symlink during bootstrap; retry setup"
                )
            v_bytes = v_cfg_p.read_bytes()
            if expected_cfg_sha is not None and not self._is_absent_sentinel(expected_cfg_sha):
                if sha256_bytes(v_bytes) != str(expected_cfg_sha):
                    raise InstallError(
                        f"reused config {v_cfg_p.name!r} changed concurrently during bootstrap; retry setup"
                    )

        # 1b. Pre-validate ALL expected generations & staged import identities BEFORE writing ANY file (A01 / A07).
        cfg_path_raw = staged_model_commit.get("config_path")
        cfg_doc = staged_model_commit.get("config_doc")
        cfg_p: Optional[Path] = Path(cfg_path_raw) if (cfg_path_raw is not None and isinstance(cfg_doc, Mapping)) else None
        cfg_prev_bytes: Optional[bytes] = None
        if cfg_p is not None:
            if cfg_p.is_file():
                cfg_prev_bytes = cfg_p.read_bytes()
                if self._is_absent_sentinel(expected_cfg_sha):
                    raise InstallError(
                        f"managed config {cfg_p.name!r} was created concurrently during bootstrap; retry setup"
                    )
                if expected_cfg_sha is not None and sha256_bytes(cfg_prev_bytes) != str(expected_cfg_sha):
                    raise InstallError(
                        f"managed config {cfg_p.name!r} changed concurrently during bootstrap; retry setup"
                    )
            else:
                if expected_cfg_sha is not None and not self._is_absent_sentinel(expected_cfg_sha):
                    raise InstallError(
                        f"managed config {cfg_p.name!r} disappeared concurrently during bootstrap; retry setup"
                    )

        lib_entry = staged_model_commit.get("library_entry")
        expected_lib_entry_sha = staged_model_commit.get("expected_library_entry_sha")
        clean_lib_entry: Optional[Dict[str, Any]] = None
        lib_prev_bytes: Optional[bytes] = None
        library: Optional[Dict[str, Any]] = None
        resolved_id = ""
        key_reallocated_to: Optional[str] = None
        if isinstance(lib_entry, Mapping):
            resolved_id = str(lib_entry.get("id") or "").strip()
            if not resolved_id:
                raise ModelImportError("staged library entry missing 'id'")
            key_meta = lib_entry.get("_library_key_meta") if isinstance(lib_entry.get("_library_key_meta"), Mapping) else None
            clean_lib_entry = self._verify_staged_import_identities_locked(lib_entry)
            loaded_lib, lib_prev_bytes = self._load_library_doc(allow_missing=True)
            if loaded_lib is not None:
                library = loaded_lib
            else:
                library = {"schema": LIBRARY_SCHEMA_VERSION, "models": {}}

            root_res_str = str(Path(str(clean_lib_entry.get("path") or "")).resolve())
            canon_fam = str(
                (key_meta.get("canonical_family") if key_meta else "")
                or ((clean_lib_entry.get("model_identity") or {}).get("canonical_family") if isinstance(clean_lib_entry.get("model_identity"), Mapping) else "")
                or ""
            ).strip().lower()
            base_id = str((key_meta.get("base_id") if key_meta else "") or resolved_id).strip() or resolved_id
            exp_cat_id = (
                str(key_meta.get("explicit_catalog_id")).strip()
                if (key_meta and key_meta.get("explicit_catalog_id"))
                else None
            )

            existing_model_entry = library["models"].get(resolved_id)
            if existing_model_entry is not None:
                matches_target = self._library_entry_matches_target(
                    existing_model_entry,
                    root_res_str=root_res_str,
                    canonical_family=canon_fam,
                    explicit_catalog_id=exp_cat_id,
                )
                if not matches_target:
                    # R7-1: Never overwrite an existing library key owned by a different root or family.
                    # Re-allocate a distinct stable key under the writer lock and carry it into all saved docs!
                    reallocated_id = self._resolve_stable_library_id_from_models(
                        library["models"],
                        base_id=base_id,
                        explicit_catalog_id=exp_cat_id,
                        root=Path(root_res_str),
                        canonical_family=canon_fam,
                    )
                    re_existing = library["models"].get(reallocated_id)
                    if re_existing is not None and not self._library_entry_matches_target(
                        re_existing,
                        root_res_str=root_res_str,
                        canonical_family=canon_fam,
                        explicit_catalog_id=exp_cat_id,
                    ):
                        raise InstallError(
                            f"refusing to overwrite unrelated library entry {reallocated_id!r} for a different model root or family"
                        )
                    resolved_id = reallocated_id
                    clean_lib_entry["id"] = resolved_id
                    key_reallocated_to = resolved_id
                else:
                    if self._is_absent_sentinel(expected_lib_entry_sha):
                        raise InstallError(
                            f"library entry for {resolved_id!r} was created concurrently during bootstrap; retry setup"
                        )
                    if expected_lib_entry_sha is not None:
                        actual_entry_sha = sha256_bytes(canonical_json_bytes(existing_model_entry))
                        if actual_entry_sha != str(expected_lib_entry_sha):
                            raise InstallError(
                                f"library entry for {resolved_id!r} changed concurrently during bootstrap; retry setup"
                            )
            else:
                if expected_lib_entry_sha is not None and not self._is_absent_sentinel(expected_lib_entry_sha):
                    raise InstallError(
                        f"library entry for {resolved_id!r} disappeared concurrently during bootstrap; retry setup"
                    )
            if resolved_id in library["models"] and not self._library_entry_matches_target(
                library["models"][resolved_id],
                root_res_str=root_res_str,
                canonical_family=canon_fam,
                explicit_catalog_id=exp_cat_id,
            ):
                raise InstallError(
                    f"refusing to overwrite unrelated library entry {resolved_id!r} for a different model root or family"
                )
            existing_target_entry = library["models"].get(resolved_id)
            if isinstance(existing_target_entry, Mapping):
                self._reconcile_flagged_library_entry_locked(
                    existing_target_entry,
                    clean_lib_entry,
                    root_p=Path(root_res_str),
                    lib_id=resolved_id,
                )
            if isinstance(staged_model_commit, dict):
                staged_model_commit["_committed_library_id"] = resolved_id

        sel_path_raw = staged_model_commit.get("selection_path")
        sel_doc = staged_model_commit.get("selection_doc")
        expected_sel_sha = staged_model_commit.get("expected_selection_sha")
        sel_p: Optional[Path] = Path(sel_path_raw) if (sel_path_raw is not None and isinstance(sel_doc, Mapping)) else None
        sel_prev_bytes: Optional[bytes] = None
        if sel_p is not None:
            if sel_p.is_file():
                sel_prev_bytes = sel_p.read_bytes()
                if self._is_absent_sentinel(expected_sel_sha):
                    raise InstallError(
                        f"selection {sel_p.name!r} was created concurrently during bootstrap; retry setup"
                    )
                if expected_sel_sha is not None and sha256_bytes(sel_prev_bytes) != str(expected_sel_sha):
                    raise InstallError(
                        f"selection {sel_p.name!r} changed concurrently during bootstrap; retry setup"
                    )
            else:
                if expected_sel_sha is not None and not self._is_absent_sentinel(expected_sel_sha):
                    raise InstallError(
                        f"selection {sel_p.name!r} disappeared concurrently during bootstrap; retry setup"
                    )

        def _render_json_bytes(doc_obj: Mapping[str, Any]) -> bytes:
            return (json.dumps(doc_obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")

        plan: List[Tuple[Path, Optional[bytes], bytes]] = []
        if cfg_p is not None and isinstance(cfg_doc, Mapping):
            eff_cfg_doc = dict(cfg_doc)
            if key_reallocated_to is not None and "library_id" in eff_cfg_doc:
                eff_cfg_doc["library_id"] = key_reallocated_to
            plan.append((cfg_p, cfg_prev_bytes, _render_json_bytes(eff_cfg_doc)))
        if clean_lib_entry is not None and library is not None:
            library["schema"] = LIBRARY_SCHEMA_VERSION
            library["updated_at"] = _utc_now_iso()
            library["models"][resolved_id] = dict(clean_lib_entry)
            plan.append((self.library_path, lib_prev_bytes, _render_json_bytes(library)))
        if sel_p is not None and isinstance(sel_doc, Mapping):
            eff_sel_doc = dict(sel_doc)
            if key_reallocated_to is not None and "library_id" in eff_sel_doc:
                eff_sel_doc["library_id"] = key_reallocated_to
            plan.append((sel_p, sel_prev_bytes, _render_json_bytes(eff_sel_doc)))
        return plan

    def _reconcile_flagged_library_entry_locked(
        self,
        existing_entry: Mapping[str, Any],
        clean_entry: Dict[str, Any],
        *,
        root_p: Path,
        lib_id: str,
    ) -> None:
        """Protect the original approval baseline even before a legacy retry flags a mismatch."""
        orig_revs = existing_entry.get("verified_revisions")
        if not existing_entry.get("revision_reconciliation_required") and not orig_revs:
            return
        has_explicit_approval = (
            bool(clean_entry.get("approved_revisions_checked"))
            and isinstance(clean_entry.get("verified_revisions"), Mapping)
            and bool(clean_entry.get("verified_revisions"))
        )
        if has_explicit_approval:
            new_revs = clean_entry["verified_revisions"]
            try:
                verified_new = self.verify_approved_revisions_for_import(
                    root_p,
                    clean_entry,
                    {str(k): [str(v)] for k, v in new_revs.items()},
                )
            except ModelImportError as exc:
                raise ModelImportError(
                    f"library entry {lib_id!r} requires revision reconciliation and supplied approved_revisions "
                    f"failed verification: {exc}"
                ) from exc
            clean_entry["verified_revisions"] = verified_new
            clean_entry["approved_revisions_checked"] = True
            clean_entry.pop("revision_reconciliation_required", None)
            return

        if not isinstance(orig_revs, Mapping) or not orig_revs:
            raise ModelImportError(
                f"library entry {lib_id!r} has revision_reconciliation_required set without original "
                "verified_revisions; explicit approved_revisions are required to replace it"
            )
        try:
            reverified = self.verify_approved_revisions_for_import(
                root_p,
                clean_entry,
                {str(k): [str(v)] for k, v in orig_revs.items()},
            )
        except ModelImportError as exc:
            raise ModelImportError(
                f"refusing unapproved refresh of library entry {lib_id!r} (revision_reconciliation_required: "
                f"{exc}); restore the original verified files or supply explicit approved_revisions"
            ) from exc
        clean_entry["verified_revisions"] = reverified
        clean_entry["approved_revisions_checked"] = True
        clean_entry.pop("revision_reconciliation_required", None)

    def _reconcile_committed_selection_locked(
        self,
        staged_model_commit: Optional[Mapping[str, Any]],
    ) -> None:
        """Explicitly clear persisted ``blocked_selection.json`` and supersede unfinished legacy
        migration plans after a committed setup/bootstrap selection write, even when newly written
        ``selected_model.json`` bytes are identical to the prior file (P1-1)."""
        if not isinstance(staged_model_commit, Mapping):
            return
        sel_path_raw = staged_model_commit.get("selection_path")
        sel_doc = staged_model_commit.get("selection_doc")
        if sel_path_raw is None or not isinstance(sel_doc, Mapping):
            return
        cfg_dir = Path(sel_path_raw).parent
        import copy as _copy
        from .. import legacy_upgrade as _lu

        _lu.clear_blocked_selection(cfg_dir)
        marker_p = _lu.upgrade_import_marker_path(cfg_dir)
        if marker_p.exists() and not marker_p.is_symlink():
            marker_doc = _lu._safe_read_json_dict(marker_p, max_bytes=_lu.MAX_LEGACY_CONFIG_BYTES)
            if isinstance(marker_doc, Mapping):
                st = str(marker_doc.get("status") or "").strip().lower()
                if st in ("in_progress", "failed"):
                    updated = _copy.deepcopy(dict(marker_doc))
                    updated["status"] = "superseded"
                    updated["superseded_at"] = _utc_now_iso()
                    updated["superseded_by_model_id"] = str(sel_doc.get("model_id") or "").strip()
                    updated["superseded_by_config"] = str(sel_doc.get("config_file") or "").strip()
                    _lu._write_private_json(marker_p, updated)

    def _apply_staged_bootstrap_writes_locked(
        self,
        staged_model_commit: Mapping[str, Any],
        *,
        precomputed_plan: Optional[Sequence[Tuple[Path, Optional[bytes], bytes]]] = None,
        overwritten_out: Optional[List[Tuple[Path, bytes, str]]] = None,
        created_out: Optional[List[Tuple[Path, str]]] = None,
        replaced_paths_out: Optional[List[str]] = None,
        rollback_on_error: bool = True,
    ) -> Tuple[List[Tuple[Path, bytes, str]], List[Tuple[Path, str]]]:
        """Atomically merge library entry + managed config + selected_model under the shared writer lock (A01 / A06 / A07).

        Records completed replacements via ``on_replaced`` alongside target digests so live undo
        verifies generations before restoring and syncs every affected parent.
        """
        overwritten: List[Tuple[Path, bytes, str]] = overwritten_out if overwritten_out is not None else []
        created: List[Tuple[Path, str]] = created_out if created_out is not None else []
        replaced_paths: List[str] = replaced_paths_out if replaced_paths_out is not None else []
        plan = list(precomputed_plan) if precomputed_plan is not None else self._prepare_staged_bootstrap_plan_locked(staged_model_commit)
        cfg_p_raw = staged_model_commit.get("config_path")
        cfg_p_match: Optional[Path] = Path(cfg_p_raw) if cfg_p_raw is not None else None
        try:
            for target_p, prev_bytes, new_bytes in plan:
                new_sha = sha256_bytes(new_bytes)
                # C7 / R6-4 / R7-3: Write managed model configs with owner-only 0o600 permissions on POSIX and
                # preserve that permission metadata in undo records so live undo restores 0o600 as well.
                write_mode = 0o600 if (cfg_p_match is not None and target_p == cfg_p_match) else None
                if prev_bytes is not None:
                    overwritten.append((target_p, prev_bytes, new_sha, write_mode))
                else:
                    created.append((target_p, new_sha))

                def _mark_target_replaced(tp: Path = target_p) -> None:
                    s = str(tp)
                    if s not in replaced_paths:
                        replaced_paths.append(s)

                atomic_write_bytes(target_p, new_bytes, on_replaced=_mark_target_replaced, mode=write_mode)
            return overwritten, created
        except BaseException:
            if rollback_on_error:
                self._rollback_owned_writes_locked(overwritten, created)
            raise

    @classmethod
    def _rollback_owned_writes_locked(
        cls,
        overwritten: Sequence[Any],
        created: Sequence[Any],
    ) -> None:
        """Undo ONLY writes owned by this attempt with generation verification and strict parent sync (A06)."""
        errors: List[str] = []
        affected_parents: List[Path] = []
        seen_parents: set[str] = set()

        def _track_parent(p: Path) -> None:
            k = str(p.parent)
            if k not in seen_parents:
                seen_parents.add(k)
                affected_parents.append(p.parent)

        for item in reversed(created):
            if isinstance(item, tuple):
                path, expected_new_sha = item[0], str(item[1])
            else:
                path, expected_new_sha = item, None
            _track_parent(path)
            try:
                obs_state, obs_sha = cls._inspect_reconcile_path_state(path, label=f"created {path.name}")
            except InstallError as exc:
                errors.append(str(exc))
                continue
            if obs_state == "absent":
                continue
            if expected_new_sha is not None and obs_sha != expected_new_sha:
                errors.append(f"refusing live undo unlink of unrelated generation at {path}")
                continue
            try:
                path.unlink()
                _fsync_dir(path.parent)
                if path.exists() or path.is_symlink():
                    errors.append(f"failed to unlink newly created {path}")
            except OSError as exc:
                errors.append(f"failed to durably unlink {path}: {exc}")

        for item in reversed(overwritten):
            if len(item) >= 4:
                path, prev_bytes, expected_new_sha, restore_mode = item[0], item[1], str(item[2]), item[3]
            elif len(item) >= 3:
                path, prev_bytes, expected_new_sha, restore_mode = item[0], item[1], str(item[2]), None
            else:
                path, prev_bytes, expected_new_sha, restore_mode = item[0], item[1], None, None
            _track_parent(path)
            prev_sha = sha256_bytes(prev_bytes)
            try:
                obs_state, obs_sha = cls._inspect_reconcile_path_state(path, label=f"overwritten {path.name}")
            except InstallError as exc:
                errors.append(str(exc))
                continue
            if obs_state == "present" and obs_sha == prev_sha:
                if restore_mode is not None and os.name != "nt" and path.is_file() and not path.is_symlink():
                    try:
                        os.chmod(path, int(restore_mode))
                    except OSError as exc:
                        errors.append(f"failed to restore mode on {path}: {exc}")
                continue
            if expected_new_sha is not None and not (obs_state == "present" and obs_sha == expected_new_sha):
                errors.append(f"refusing live undo overwrite of unrelated generation at {path}")
                continue
            try:
                atomic_write_bytes(path, prev_bytes, mode=restore_mode)
            except OSError as exc:
                # A06: NEVER suppress a failed durability sync via matching readback!
                errors.append(f"failed to durably restore {path}: {exc}")
                continue
            if not path.is_file() or sha256_bytes(path.read_bytes()) != prev_sha:
                errors.append(f"restored bytes verification failed for {path}")

        for parent_dir in sorted(affected_parents, key=lambda x: str(x)):
            if parent_dir.is_dir():
                try:
                    _fsync_dir(parent_dir)
                except OSError as exc:
                    errors.append(f"failed to sync parent directory {parent_dir}: {exc}")
        if errors:
            raise InstallError("incomplete atomic bootstrap rollback: " + "; ".join(errors))

    @staticmethod
    def _extract_staged_model_family(staged_model_commit: Optional[Mapping[str, Any]]) -> Optional[str]:
        """Extract canonical 6-model family ID from a staged bootstrap payload for M1 enforcement."""
        if not isinstance(staged_model_commit, Mapping):
            return None
        from .. import registry as _reg

        candidates: List[str] = []
        cfg_doc = staged_model_commit.get("config_doc")
        if isinstance(cfg_doc, Mapping):
            c_ident = cfg_doc.get("model_identity")
            if isinstance(c_ident, Mapping) and str(c_ident.get("canonical_family") or "").strip():
                candidates.append(str(c_ident.get("canonical_family") or "").strip())
            if str(cfg_doc.get("model_id") or "").strip():
                candidates.append(str(cfg_doc.get("model_id") or "").strip())
        lib_entry = staged_model_commit.get("library_entry")
        if isinstance(lib_entry, Mapping):
            l_ident = lib_entry.get("model_identity")
            if isinstance(l_ident, Mapping) and str(l_ident.get("canonical_family") or "").strip():
                candidates.append(str(l_ident.get("canonical_family") or "").strip())
            if str(lib_entry.get("id") or "").strip():
                candidates.append(str(lib_entry.get("id") or "").strip())
        sel_doc = staged_model_commit.get("selection_doc")
        if isinstance(sel_doc, Mapping) and str(sel_doc.get("model_id") or "").strip():
            candidates.append(str(sel_doc.get("model_id") or "").strip())

        for raw in candidates:
            norm = _reg.normalize_model_key(raw)
            if norm in _ri.IN_SCOPE_MODEL_SET:
                return norm
        return None

    def _validate_required_families_against_inventory(
        self,
        *,
        required_modules: Optional[Sequence[str]],
        required_external_modules: Optional[Sequence[str]] = None,
        staged_model_commit: Optional[Mapping[str, Any]],
        external_modules: Mapping[str, str],
        builtin_models: Sequence[str],
        rel_ver: str,
        core_build_mode: str,
        error_cls: type[InstallError] = InstallError,
    ) -> None:
        """Enforce required families and exact external module requests/pins against verified inventory (M1)."""
        seen_ext: set[str] = set()
        for raw_ext in required_external_modules or ():
            ext_raw = str(raw_ext).strip()
            if not ext_raw:
                raise error_cls("empty external module specification in request")
            if "@" in ext_raw:
                ext_mid, ext_mver = [p.strip() for p in ext_raw.split("@", 1)]
                if not ext_mid or not ext_mver:
                    raise error_cls(f"invalid external module version pin {ext_raw!r}")
            else:
                ext_mid, ext_mver = ext_raw, ""
            if ext_mid in seen_ext:
                raise error_cls(f"duplicate external module request {ext_mid!r}")
            seen_ext.add(ext_mid)
            if ext_mid not in external_modules:
                raise error_cls(
                    f"required external model module {ext_raw!r} is missing from release {rel_ver!r} "
                    f"(mode={core_build_mode}, installed_modules={sorted(external_modules.keys())!r})"
                )
            if ext_mver and external_modules[ext_mid] != ext_mver:
                raise error_cls(
                    f"required external model module {ext_raw!r} does not match installed version "
                    f"{ext_mid}@{external_modules[ext_mid]!s} in release {rel_ver!r}"
                )

        avail_families = set(_ri.available_model_families(external_modules, builtin_models))
        for req_m in required_modules or ():
            req_raw = str(req_m).strip()
            if not req_raw:
                continue
            if "@" in req_raw:
                req_mid, req_mver = [p.strip() for p in req_raw.split("@", 1)]
                if not req_mid or not req_mver:
                    raise error_cls(f"invalid external module version pin {req_raw!r}")
                if req_mid not in external_modules or external_modules[req_mid] != req_mver:
                    raise error_cls(
                        f"required external model module {req_raw!r} is missing or mismatched in release {rel_ver!r}"
                    )
            elif req_raw not in avail_families:
                raise error_cls(
                    f"required model family {req_raw!r} is unavailable in release {rel_ver!r} "
                    f"(mode={core_build_mode}, available={sorted(avail_families)!r})"
                )
        staged_fam = self._extract_staged_model_family(staged_model_commit)
        if staged_fam is not None and (self.production or avail_families):
            if staged_fam not in avail_families:
                raise error_cls(
                    f"staged model family {staged_fam!r} is unavailable in release {rel_ver!r} "
                    f"(mode={core_build_mode}, available={sorted(avail_families)!r})"
                )

    def commit_staged_bootstrap_state(
        self,
        staged_model_commit: Mapping[str, Any],
        *,
        expected_active_snapshot: Optional[Tuple[Optional[str], str, str]] = None,
        expected_core_version: Optional[str] = None,
        required_modules: Optional[Sequence[str]] = None,
        required_external_modules: Optional[Sequence[str]] = None,
        require_active_release: bool = False,
    ) -> None:
        """Commit staged library/config/selection edits atomically with a crash-durable journal under lock (A01 / A06 / A07 / A17 / M1 / R7-3).

        When ``expected_active_snapshot`` is supplied (e.g. from local-only bootstrap), verifies under lock
        BEFORE the first write that ``active_release.json`` has not switched concurrently, raising
        ``_ConcurrentActiveReleaseError`` so the caller can rebuild against the new release or abort.
        When ``expected_core_version`` is supplied, verifies under lock that the active verified core release
        version matches it before publishing any state.
        """
        from .downloader import DownloadCancelledError

        exp_core_ver_clean = (
            str(expected_core_version).strip()
            if expected_core_version is not None and str(expected_core_version).strip()
            else None
        )
        with self._locked():
            self._reconcile_pending_commit_locked()
            if self.cancel_controller is not None and self.cancel_controller.is_cancelled:
                raise DownloadCancelledError("bootstrap commit cancelled before first write")
            cur_snap = self._snapshot_active_generation()
            if expected_active_snapshot is not None:
                if cur_snap != expected_active_snapshot:
                    raise _ConcurrentActiveReleaseError(
                        f"active release changed concurrently before local bootstrap commit: "
                        f"expected {expected_active_snapshot[0]!r}, observed {cur_snap[0]!r}"
                    )
            if (require_active_release or exp_core_ver_clean is not None) and not (cur_snap[0] and cur_snap[1] and cur_snap[2]):
                raise InstallError(
                    "release-backed local bootstrap requires a verified non-empty active release generation "
                    "(active_release.json is missing or has an empty release_key)"
                )
            if cur_snap[0] is not None:
                active_info = self.verify_active_release(probe_binary=False)
                active_ver_str = str(active_info.get("version") or "").strip()
                if exp_core_ver_clean is not None and active_ver_str != exp_core_ver_clean:
                    raise InstallError(
                        f"active release core version {active_ver_str!r} does not match requested core version "
                        f"{exp_core_ver_clean!r}; refusing local commit"
                    )
                active_mods_map = {
                    str(k): str(v)
                    for k, v in (active_info.get("modules") or {}).items()
                }
                self._validate_required_families_against_inventory(
                    required_modules=required_modules,
                    required_external_modules=required_external_modules,
                    staged_model_commit=staged_model_commit,
                    external_modules=active_mods_map,
                    builtin_models=tuple(active_info.get("builtin_models") or ()),
                    rel_ver=active_ver_str,
                    core_build_mode=str(active_info.get("core_build_mode") or _ri.CORE_BUILD_MODE_MODULAR),
                    error_cls=InstallError,
                )
                req_pack_local = str(staged_model_commit.get("required_backend_pack") or "").strip().lower()
                if req_pack_local:
                    active_pack_set = {
                        str(p).strip().lower()
                        for p in (active_info.get("packs") or ())
                        if isinstance(p, str) and str(p).strip()
                    }
                    if req_pack_local not in active_pack_set:
                        raise InstallError(
                            f"staged model config requests exact backend pack {req_pack_local!r}, which is "
                            f"unavailable in active verified packs {sorted(active_pack_set)!r}"
                        )
            plan = self._prepare_staged_bootstrap_plan_locked(staged_model_commit)
            if isinstance(staged_model_commit, dict) and staged_model_commit.get("defer_selection_until_loaded"):
                staged_model_commit["launch_snapshot"] = cur_snap
                return
            affected_parents = [p.parent for p, _prev, _new in plan]
            cfg_p_raw = staged_model_commit.get("config_path")
            cfg_p_match: Optional[Path] = Path(cfg_p_raw) if cfg_p_raw is not None else None
            journal_doc: Optional[Dict[str, Any]] = None
            if plan:
                journal_doc = self._write_pending_commit_journal_locked(
                    targets=[
                        (p, prev, sha256_bytes(new_b), (0o600 if (cfg_p_match is not None and p == cfg_p_match) else None))
                        for p, prev, new_b in plan
                    ],
                    active_prev_bytes=None,
                    active_expected_sha=None,
                    phase="commit",
                )
            overwritten: List[Tuple[Any, ...]] = []
            created: List[Tuple[Path, str]] = []
            replaced_paths: List[str] = []
            try:
                self._apply_staged_bootstrap_writes_locked(
                    staged_model_commit,
                    precomputed_plan=plan,
                    overwritten_out=overwritten,
                    created_out=created,
                    replaced_paths_out=replaced_paths,
                    rollback_on_error=False,
                )
            except BaseException:
                # A06: Persist intended rollback direction BEFORE reversing writes, and clear journal ONLY after durable undo + parent sync!
                if journal_doc is not None:
                    self._mark_pending_commit_rollback_locked(journal_doc, replaced_paths=replaced_paths)
                self._rollback_owned_writes_locked(overwritten, created)
                if journal_doc is not None:
                    self._clear_pending_commit_journal_locked(affected_parents=affected_parents)
                raise
            # A06: Sync all affected parents and clear journal OUTSIDE rollback handler ONLY after durable commit finishes!
            if journal_doc is not None:
                self._clear_pending_commit_journal_locked(affected_parents=affected_parents)
            # P1-1: Explicitly clear any persisted refusal / pending migration plan after durable setup selection commit!
            self._reconcile_committed_selection_locked(staged_model_commit)

    def _snapshot_active_generation(self) -> Tuple[Optional[str], str, str]:
        """Capture current active release (release_key_or_None, meta_sha, inv_sha) for concurrency checks (A08)."""
        active_rel = self.get_active_release()
        if active_rel is None or not str(active_rel.get("release_key") or "").strip():
            return None, "", ""
        return (
            str(active_rel.get("release_key") or "").strip(),
            str(active_rel.get("meta_sha256") or "").strip(),
            str(active_rel.get("inventory_sha256") or "").strip(),
        )

    @staticmethod
    def _detect_gpu_vendors() -> Optional[set[str]]:
        return set(InstallManager._detect_gpu_adapters()) or None

    @staticmethod
    def _linux_rocm_available() -> bool:
        """A display controller alone does not provide an accessible HIP runtime."""
        if not os.access("/dev/kfd", os.R_OK | os.W_OK):
            return False
        from ctypes.util import find_library

        soname = "libamdhip64.so.7"
        roots = ["/opt/rocm/lib", "/opt/rocm/lib64", *os.environ.get("LD_LIBRARY_PATH", "").split(":")]
        if any(root and os.access(Path(root) / soname, os.R_OK) for root in roots):
            return True
        try:
            return find_library("amdhip64") == soname
        except (OSError, subprocess.SubprocessError):
            return False

    @staticmethod
    def _detect_gpu_adapters() -> list[str]:
        """Avoid loading unrelated driver libraries. The native probe decides usability."""
        vendors = {"10de": "cuda", "1002": "hip", "8086": "sycl"}
        try:
            if os.name == "nt" or Path("/dev/dxg").exists():
                system = Path(os.environ.get("SystemRoot", "C:/Windows")) if os.name == "nt" else Path("/mnt/c/Windows")
                powershell = system / "System32/WindowsPowerShell/v1.0/powershell.exe"
                result = subprocess.run(
                    [str(powershell), "-NoProfile", "-NonInteractive", "-Command",
                     "(Get-CimInstance Win32_VideoController -ErrorAction Stop).PNPDeviceID"],
                    capture_output=True, text=True, timeout=5, check=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                ids = re.findall(r"PCI\\VEN_([0-9a-f]{4})", result.stdout.lower(), re.I)
            else:
                ids = []
                for dev in Path("/sys/bus/pci/devices").iterdir():
                    if not (dev / "class").read_text().strip().startswith("0x03"):
                        continue
                    vid = (dev / "vendor").read_text().strip().lower().removeprefix("0x")
                    if vid == "8086" and not any(
                        os.access(Path("/dev/dri") / node.name, os.R_OK | os.W_OK)
                        for node in (dev / "drm").glob("renderD*")
                    ):
                        continue
                    ids.append(vid)
        except (OSError, subprocess.SubprocessError, UnicodeError):
            ids = []
        adapters = [vendors[vid] for vid in ids if vid in vendors]
        if sys.platform.startswith("linux"):
            if not InstallManager._linux_rocm_available():
                adapters = [v for v in adapters if v != "hip"]
            elif "hip" not in adapters:
                adapters.append("hip")
        return adapters

    @staticmethod
    def _detect_cuda_pack() -> Optional[str]:
        """Prefer CUDA 12 if any local card or its driver needs the older runtime."""
        smi = shutil.which("nvidia-smi")
        if not smi:
            return None
        try:
            result = subprocess.run(
                [smi, "--query-gpu=compute_cap,driver_version", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3, check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError, UnicodeError):
            return None
        detected = None
        for row in result.stdout.splitlines():
            match = re.fullmatch(r"\s*(\d+)\.(\d+)\s*,\s*(\d+)(?:\.\d+)*\s*", row)
            if match:
                major, minor, driver = map(int, match.groups())
                if (major, minor) < (7, 5) or driver < 580:
                    return "cuda12"
                detected = "cuda13"
        return detected

    def _select_target_packs(
        self, available: Iterable[str], platform_id: str, *, packs: Optional[Sequence[str]],
        preferred: Optional[str], select_for_host: bool, installed: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Choose exact IDs before staging. None means auto, an empty list means no GPU packs."""
        target = str(preferred or "").strip().lower() or "auto"
        if target == "cpu":
            if packs:
                raise InstallIndexError("conflicting backend options: --cpu cannot be combined with GPU packs")
            return []
        vendor = target if target in ("auto", "cuda", "hip", "sycl", "metal") else _ri.backend_vendor_for(target)
        candidates = set(available)
        if vendor != "auto":
            candidates = {p for p in candidates if _ri.backend_vendor_for(p) == vendor}
            if target != vendor:
                candidates.intersection_update([target])
            if not _ri._default_pack_ids(candidates, platform_id, ()):
                raise InstallIndexError(f"requested backend {target!r} is unavailable in this release")

        if packs is not None:
            if vendor != "auto" and not packs:
                raise InstallIndexError(f"empty pack selection conflicts with backend {target!r}")
            seen_ids = set()
            seen_families = set()
            for pid in packs:
                if pid not in candidates or not _ri._default_pack_ids([pid], platform_id, ()):
                    raise InstallIndexError(f"pack {pid!r} is unavailable or conflicts with backend {target!r}")
                if pid in seen_ids:
                    raise InstallIndexError(f"duplicate pack {pid!r} in pack selection")
                family = _ri.backend_vendor_for(pid)
                if family in seen_families:
                    raise InstallIndexError(f"conflicting backend packs for vendor {family!r}")
                seen_ids.add(pid)
                seen_families.add(family)
            candidates = set(packs)

        auto = packs is None and vendor == "auto"
        if auto and installed is not None:
            # A verified update keeps its vendors, including an existing CPU-only inventory.
            retain = {_ri.backend_vendor_for(p) for p in installed}
            if (select_for_host and sys.platform.startswith("linux") and "hip" in retain and len(retain) > 1
                    and not self._linux_rocm_available()):
                # Never restage a stale HIP library solely because it was installed
                # before runtime filtering. Sibling requirements are checked under lock.
                retain.remove("hip")
                if not retain:
                    raise InstallIndexError("ROCm is no longer accessible; choose --backend or pass --cpu")
            candidates = {p for p in candidates if _ri.backend_vendor_for(p) in retain}
            missing = retain - {_ri.backend_vendor_for(p) for p in candidates}
            if missing:
                raise InstallIndexError(f"cannot retain active backend(s) {sorted(missing)!r}; choose --backend or --cpu")

        detected = None
        if select_for_host and ("cuda13" in candidates or (auto and "cuda12" in candidates)):
            detected = self._detect_cuda_pack()
        if auto and select_for_host and candidates and installed is None:
            present = set(self._detect_gpu_vendors() or ())
            if sys.platform.startswith("linux"):
                # nvidia-smi can see compute devices even when a container hides PCI.
                present.discard("cuda")
                if detected:
                    present.add("cuda")
                present.intersection_update(_ri.backend_vendor_for(p) for p in candidates)
                if len(present) != 1:
                    raise InstallIndexError("cannot choose a GPU automatically; specify --backend or pass --cpu")
            if present:
                candidates = {p for p in candidates if _ri.backend_vendor_for(p) in present}
                if not candidates:
                    raise InstallIndexError("no compatible GPU pack detected; specify --backend or pass --cpu")

        if "cuda13" in candidates:
            if detected == "cuda12":
                if "cuda12" not in candidates:
                    raise InstallIndexError("this host needs CUDA 12, incompatible with the selected cuda13 pack")
                candidates.remove("cuda13")
            elif (detected is None and "cuda12" in (installed or ()) and "cuda12" not in candidates
                  and target != "cuda13" and packs is None):
                raise InstallIndexError("cannot confirm CUDA 13 compatibility after removal of the installed cuda12 pack")
        selected = _ri._default_pack_ids(candidates, platform_id, installed or ())
        if candidates and not selected:
            raise InstallIndexError(f"no compatible backend pack for {platform_id}; specify --backend or pass --cpu")
        return selected

    def _check_sibling_backends(
        self, active: Optional[Mapping[str, Any]], packs: Sequence[str], staged: Optional[Mapping[str, Any]],
    ) -> None:
        """Under the publication lock, refuse to strand a different managed preset."""
        from ..paths import resolve_paths

        lost = {_ri.backend_vendor_for(p) for p in (active or {}).get("packs", ())}
        lost.difference_update(_ri.backend_vendor_for(p) for p in packs)
        if not lost:
            return
        replacement = (staged or {}).get("config_path")
        if replacement:
            configs = Path(replacement).parent
        else:
            paths = resolve_paths()
            if paths.data_dir != self.data_dir:
                paths = resolve_paths(data_dir=self.data_dir)
            configs = paths.managed_configs_dir
        for path in configs.glob("*.json"):
            if replacement and path == Path(replacement):
                continue
            doc = _read_json_file(path, what="managed model config")
            backend = str(doc.get("backend") or "").strip().lower() if isinstance(doc, Mapping) else ""
            if _ri.is_allowed_backend_id(backend):
                backend = _ri.backend_vendor_for(backend)
            if backend in lost:
                raise InstallError(
                    f"removing {backend!r} would disable {path.name}; change that preset first "
                    "or explicitly install all required packs with --pack"
                )

    def install_release_set(
        self,
        index_or_urls: Union[Mapping[str, Any], str, Sequence[str]],
        *,
        version: Optional[str] = None,
        packs: Optional[Sequence[str]] = None,
        preferred_pack: Optional[str] = None,
        modules: Optional[Sequence[str]] = None,
        required_modules: Optional[Sequence[str]] = None,
        required_external_modules: Optional[Sequence[str]] = None,
        merge_active_modules: bool = True,
        rebase_on_concurrent_change: bool = True,
        include_app: Optional[bool] = None,
        public_key: Optional[PublicKeyInput] = None,
        probe_binary: bool = True,
        run_native_module_check: Optional[bool] = None,
        module_check_hook: Optional[ModuleCheckHook] = None,
        staged_model_commit: Optional[Mapping[str, Any]] = None,
        staged_model_commit_builder: Optional[Callable[[Sequence[str]], Optional[Mapping[str, Any]]]] = None,
        activation_receipt_path: Optional[Union[str, os.PathLike[str]]] = None,
    ) -> ReleaseSetResult:
        """Atomically stage, verify, probe, and activate ONE coherent release set under lock (A06 / A07 / A08 / A21).

        Enforces:
        - A08 / R3-05: Captures pre-download active generation, re-checks under lock after
          downloads finish, and rebases (or refuses if incompatible/disabled) on concurrent
          sibling updates while preserving all compatible siblings and packs.
        - A06 / A07: Honours cancellation inside the writer lock before the first write and
          rolls back atomically even after post-replace sync failure.
        - A21: Consolidates downloads onto the unified repo-discovery + signed-size + per-entry policy.
        """
        index_obj, idx_source = self._resolve_index_input(index_or_urls, public_key=public_key)
        eff_include_app = (
            bool(include_app)
            if include_app is not None
            else (self.production or (isinstance(index_obj.get("app"), Mapping) and bool(index_obj.get("app"))))
        )

        target_ver, _ = self._select_version_entry(index_obj.get("core", {}), version, label="core")
        rel_meta = (index_obj.get("releases") or {}).get(target_ver, {})
        auto_packs = packs is None and str(preferred_pack or "").strip().lower() in ("", "auto")
        max_attempts = 2 if (merge_active_modules and rebase_on_concurrent_change) else 1
        for attempt_idx in range(max_attempts):
            pre_active_snapshot = self._snapshot_active_generation()
            # R3-05 / A08: Merge verified active sibling modules & packs when updating a subset of modules.
            eff_modules: Optional[List[str]] = list(modules) if modules is not None else None
            installed = None
            active_packs: List[str] = []
            if merge_active_modules and pre_active_snapshot[0] and (eff_modules is not None or auto_packs):
                active_info = self.verify_active_release(probe_binary=False)
                pre_active_snapshot = (
                    active_info["release_key"], active_info["meta_sha256"], active_info["inventory_sha256"],
                )
                active_packs = [str(p) for p in (active_info.get("packs") or ()) if isinstance(p, str)]
                if auto_packs:
                    installed = tuple(active_info.get("packs") or ())
                if eff_modules is not None:
                    active_mods = active_info.get("modules") if isinstance(active_info.get("modules"), Mapping) else {}
                    req_mod_ids = {s.split("@", 1)[0].strip() for s in eff_modules if s.strip()}
                    rel_auth_mods = rel_meta.get("modules") if isinstance(rel_meta.get("modules"), Mapping) else None
                    idx_mods_sec = index_obj.get("modules") if isinstance(index_obj.get("modules"), Mapping) else {}
                    for sibling_mid in sorted(active_mods.keys()):
                        if sibling_mid in req_mod_ids:
                            continue
                        if rel_auth_mods is not None:
                            if sibling_mid not in rel_auth_mods:
                                raise InstallIndexError(
                                    f"cannot retain active sibling module {sibling_mid!r} under signed release {target_ver!r}: "
                                    "module is not authorised by the signed compatibility policy"
                                )
                        elif sibling_mid not in idx_mods_sec:
                            raise InstallIndexError(
                                f"cannot retain active sibling module {sibling_mid!r}: not present in signed release index"
                            )
                        eff_modules.append(sibling_mid)
            try:
                eff_packs = self._select_target_packs(
                    rel_meta.get("packs", index_obj.get("packs", ())), index_obj.get("platform") or _ri.current_platform_id(),
                    packs=packs, preferred=preferred_pack, installed=installed, select_for_host=True,
                )
                # R3-05: a subset-module update with no explicit pack restriction retains the
                # verified active backend packs (authorised by the target signed release).
                if (
                    eff_modules is not None
                    and eff_modules
                    and not eff_packs
                    and active_packs
                    and str(preferred_pack or "").strip().lower() in ("", "auto")
                ):
                    rel_auth_packs = rel_meta.get("packs") if isinstance(rel_meta.get("packs"), list) else None
                    idx_auth_packs = index_obj.get("packs") if isinstance(index_obj.get("packs"), list) else None
                    auth_packs = rel_auth_packs if rel_auth_packs is not None else idx_auth_packs
                    for sp in active_packs:
                        if auth_packs is not None and sp not in auth_packs:
                            raise InstallIndexError(
                                f"cannot retain active backend pack {sp!r} under signed release {target_ver!r}: "
                                "pack is not authorised by the signed compatibility policy"
                            )
                    eff_packs = list(active_packs)
                resolved = _ri.resolve_release_set(
                    index_obj,
                    version=target_ver,
                    packs=eff_packs,
                    modules=eff_modules,
                    include_app=eff_include_app,
                    production=self.production,
                )
            except _ri.ReleaseIndexError as exc:
                raise InstallIndexError(str(exc)) from exc

            if required_modules:
                avail_families = set(
                    _ri.available_model_families(
                        resolved["modules"],
                        resolved.get("builtin_models"),
                    )
                )
                for req_m in required_modules:
                    req_raw = str(req_m).strip()
                    if not req_raw:
                        continue
                    if "@" in req_raw:
                        req_mid, req_mver = [p.strip() for p in req_raw.split("@", 1)]
                        if req_mid not in resolved["modules"] or (req_mver and resolved["modules"][req_mid][0] != req_mver):
                            raise InstallIndexError(
                                f"required external model module {req_raw!r} is missing from resolved release {resolved['version']!r}"
                            )
                    elif req_raw not in avail_families:
                        raise InstallIndexError(
                            f"required model family {req_raw!r} is unavailable in resolved release {resolved['version']!r} "
                            f"(mode={resolved.get('core_build_mode', 'modular')}, available={sorted(avail_families)!r})"
                        )

            # A17: Resolve & validate staged model config against the EXACT final pack set AFTER active-state
            # merging AND on EVERY rebase retry before downloading or committing!
            final_resolved_packs = sorted(resolved["packs"].keys())
            eff_staged_commit = (
                staged_model_commit_builder(final_resolved_packs)
                if staged_model_commit_builder is not None
                else staged_model_commit
            )
            # M1: Validate both explicit required_modules, exact external module pins, and any staged model family against final inventory.
            self._validate_required_families_against_inventory(
                required_modules=required_modules,
                required_external_modules=required_external_modules,
                staged_model_commit=eff_staged_commit,
                external_modules={str(mid): str(mver) for mid, (mver, _) in resolved["modules"].items()},
                builtin_models=tuple(resolved.get("builtin_models") or ()),
                rel_ver=str(resolved["version"]),
                core_build_mode=str(resolved.get("core_build_mode") or _ri.CORE_BUILD_MODE_MODULAR),
                error_cls=InstallIndexError,
            )

            rel_ver = _validate_version(str(resolved["version"]))
            core_ver, core_entry = resolved["core"]
            core_sha = normalize_sha256(str(core_entry.get("sha256", "")))
            core_fname = _entry_filename(core_entry, f"maya-core-{core_ver}.zip")

            # Validate every download descriptor upfront before touching disk/network.
            pack_plan: List[Tuple[str, str, Mapping[str, Any], str, str]] = []
            for bid, (pver, pentry) in sorted(resolved["packs"].items()):
                _extract_entry_urls(pentry)
                self._extract_signed_size(pentry, production=self.production, label=f"pack {bid}@{pver}")
                pack_plan.append((
                    bid,
                    _validate_version(pver),
                    pentry,
                    normalize_sha256(str(pentry.get("sha256", ""))),
                    _entry_filename(pentry, f"maya-pack-{bid}-{pver}.zip"),
                ))

            mod_plan: List[Tuple[str, str, Mapping[str, Any], str, str]] = []
            for mid, (mver, mentry) in sorted(resolved["modules"].items()):
                _extract_entry_urls(mentry)
                self._extract_signed_size(mentry, production=self.production, label=f"module {mid}@{mver}")
                mod_plan.append((
                    _validate_module_id(mid),
                    _validate_version(mver),
                    mentry,
                    normalize_sha256(str(mentry.get("sha256", ""))),
                    _entry_filename(mentry, f"maya-module-{mid}-{mver}.zip"),
                ))

            app_plan: Optional[Tuple[str, Mapping[str, Any], str, str]] = None
            if resolved.get("app") is not None:
                aver, aentry = resolved["app"]
                _extract_entry_urls(aentry)
                self._extract_signed_size(aentry, production=self.production, label=f"app@{aver}")
                app_plan = (
                    _validate_version(aver),
                    aentry,
                    normalize_sha256(str(aentry.get("sha256", ""))),
                    _entry_filename(aentry, f"maya-app-{aver}.zip"),
                )

            self.downloads_dir.mkdir(parents=True, exist_ok=True)
            core_dl = self._download_signed_artifact(
                core_entry,
                dest_path=self.downloads_dir / f"core-{core_ver}-{core_sha[:12]}-{core_fname}",
                label=f"core@{core_ver}",
            )
            pack_dls: Dict[str, DownloadResult] = {}
            for bid, pver, pentry, psha, pfname in pack_plan:
                pack_dls[bid] = self._download_signed_artifact(
                    pentry,
                    dest_path=self.downloads_dir / f"pack-{bid}-{pver}-{psha[:12]}-{pfname}",
                    label=f"pack {bid}@{pver}",
                )
            mod_dls: Dict[str, DownloadResult] = {}
            for mid, mver, mentry, msha, mfname in mod_plan:
                mod_dls[mid] = self._download_signed_artifact(
                    mentry,
                    dest_path=self.downloads_dir / f"mod-{mid}-{mver}-{msha[:12]}-{mfname}",
                    label=f"module {mid}@{mver}",
                )
            app_archive_tuple: Optional[Tuple[str, Path, str]] = None
            if app_plan is not None:
                aver, aentry, asha, afname = app_plan
                app_dl = self._download_signed_artifact(
                    aentry,
                    dest_path=self.downloads_dir / f"app-{aver}-{asha[:12]}-{afname}",
                    label=f"app@{aver}",
                )
                app_archive_tuple = (aver, app_dl.dest_path, app_dl.sha256)

            verified_repo_val = (
                getattr(index_obj, "verified_repo", None)
                or index_obj.get("verified_repo")
                or index_obj.get("repo")
                or ""
            )
            signed_doc = dict(getattr(index_obj, "signed_document", index_obj))
            eff_native_mod_check = (
                bool(run_native_module_check)
                if run_native_module_check is not None
                else bool(probe_binary)
            )
            try:
                return self._stage_and_activate_release_set(
                    rel_ver=rel_ver,
                    core_archive=core_dl.dest_path,
                    core_sha=core_dl.sha256,
                    core_entrypoint=core_entry.get("entrypoint") if isinstance(core_entry.get("entrypoint"), str) else None,
                    core_build_mode=str(resolved.get("core_build_mode") or _ri.CORE_BUILD_MODE_MODULAR),
                    builtin_models=resolved.get("builtin_models"),
                    pack_archives={bid: dl.dest_path for bid, dl in pack_dls.items()},
                    pack_sha256s={bid: dl.sha256 for bid, dl in pack_dls.items()},
                    mod_archives={mid: (mver, mod_dls[mid].dest_path, mod_dls[mid].sha256) for mid, mver, _, _, _ in mod_plan},
                    app_archive=app_archive_tuple,
                    source=idx_source,
                    probe_binary=probe_binary,
                    run_native_module_check=eff_native_mod_check,
                    module_check_hook=module_check_hook,
                    verified_repo=str(verified_repo_val),
                    signed_index=signed_doc,
                    staged_model_commit=eff_staged_commit,
                    expected_active_snapshot=(pre_active_snapshot if merge_active_modules else None),
                    activation_receipt_path=activation_receipt_path,
                    required_modules=required_modules,
                    required_external_modules=required_external_modules,
                )
            except _ConcurrentActiveReleaseError:
                if attempt_idx + 1 < max_attempts:
                    continue
                raise InstallError(
                    "active release changed concurrently during download; retry update against the new active release"
                )
        raise InstallError("active release changed concurrently during download")

    def _stage_and_activate_release_set(
        self,
        *,
        rel_ver: str,
        core_archive: Path,
        core_sha: str,
        core_entrypoint: Optional[str],
        pack_archives: Mapping[str, Path],
        mod_archives: Mapping[str, Tuple[str, Path, str]],
        source: str,
        probe_binary: bool,
        module_check_hook: Optional[ModuleCheckHook] = None,
        verified_repo: str = "",
        app_archive: Optional[Tuple[str, Path, str]] = None,
        signed_index: Optional[Mapping[str, Any]] = None,
        run_native_module_check: Optional[bool] = None,
        archive_budget: Optional[_ArchiveBudget] = None,
        pack_sha256s: Optional[Mapping[str, str]] = None,
        staged_model_commit: Optional[Mapping[str, Any]] = None,
        expected_active_snapshot: Optional[Tuple[Optional[str], str, str]] = None,
        activation_receipt_path: Optional[Union[str, os.PathLike[str]]] = None,
        core_build_mode: Optional[str] = None,
        builtin_models: Optional[Sequence[str]] = None,
        required_modules: Optional[Sequence[str]] = None,
        required_external_modules: Optional[Sequence[str]] = None,
    ) -> ReleaseSetResult:
        from .downloader import DownloadCancelledError

        eff_core_build_mode = self._resolve_core_build_mode_from_meta(
            {"version": rel_ver, "core_build_mode": core_build_mode},
            signed_index=signed_index,
            label=f"stage release {rel_ver!r}",
        )
        eff_builtin_models = self._resolve_builtin_models_from_meta(
            {
                "version": rel_ver,
                "core_build_mode": eff_core_build_mode,
                **(
                    {"builtin_models": list(builtin_models)}
                    if builtin_models is not None
                    else {}
                ),
            },
            signed_index=signed_index,
            core_build_mode=eff_core_build_mode,
            label=f"stage release {rel_ver!r}",
        )

        self.releases_root.mkdir(parents=True, exist_ok=True)
        stage_dir = self.releases_root / f".stage-rel-{rel_ver}-{secrets.token_hex(6)}"
        probe_out = ""
        final_rel_dir: Optional[Path] = None
        budget = archive_budget if archive_budget is not None else _ArchiveBudget()
        eff_native_mod_check = (
            bool(run_native_module_check)
            if run_native_module_check is not None
            else bool(probe_binary)
        )

        try:
            # 1. Stage core payload
            _safe_extract_archive(core_archive, stage_dir, budget=budget)
            exe_in_stage = _find_core_entrypoint(stage_dir, core_entrypoint)
            if exe_in_stage is None:
                raise ModuleCheckError(f"core archive for {rel_ver!r} contains no maya-core executable")
            if self.production and _ri.is_placeholder_payload(exe_in_stage.read_bytes()):
                raise ModuleCheckError("production release rejects placeholder core executable")

            # 2. Stage backend packs next to executable (packs/<backend>/...)
            pack_parent = exe_in_stage.parent
            for bid, parch in sorted(pack_archives.items()):
                self._stage_pack_into_dir(
                    bid,
                    parch,
                    pack_parent,
                    production=self.production,
                    expected_version=rel_ver,
                    budget=budget,
                )

            # 3. Stage every module payload directly beside maya-core (<exe_dir>/modules/<id>/, R4-P0-01)!
            # Validate ONE manifest root + exact direct-child library BEFORE flattening, plus production-catalogue.json!
            mods_stage_root = exe_in_stage.parent / "modules"
            eff_plat_stage = self.expected_platform or _ri.current_platform_id()
            for mid, (mver, march, _) in sorted(mod_archives.items()):
                mdir = mods_stage_root / mid
                _safe_extract_archive(march, mdir, budget=budget)
                _normalize_module_stage_dir(
                    mdir,
                    mid,
                    expected_library_name=self._expected_module_library_name(mid, eff_plat_stage),
                    require_library=self.production,
                )

            # A19: Derive ACTUAL staged membership by scanning the staged filesystem BEFORE verification/activation!
            packs_dir_stage = pack_parent / "packs"
            actual_staged_packs = (
                sorted(p.name for p in packs_dir_stage.iterdir() if p.is_dir() and not p.name.startswith(".") and not p.is_symlink())
                if packs_dir_stage.is_dir()
                else []
            )
            actual_staged_mods = (
                sorted(p.name for p in mods_stage_root.iterdir() if p.is_dir() and not p.name.startswith(".") and not p.is_symlink())
                if mods_stage_root.is_dir()
                else []
            )
            if actual_staged_packs != sorted(pack_archives.keys()):
                raise _StageMembershipError(
                    f"actual staged packs on disk {actual_staged_packs!r} != expected {sorted(pack_archives.keys())!r}"
                )
            if actual_staged_mods != sorted(mod_archives.keys()):
                raise _StageMembershipError(
                    f"actual staged modules on disk {actual_staged_mods!r} != expected {sorted(mod_archives.keys())!r}"
                )
            installed_packs = actual_staged_packs
            installed_mods = actual_staged_mods

            # R4-P0-01 / M1: Modular production releases (default whenever not positively signed as 'builtin')
            # MUST stage all 6 production modules plus verified production-catalogue.json directly beside <id>/ dirs.
            cat_stage_file = mods_stage_root / _ri.PRODUCTION_CATALOGUE_FILENAME
            is_prod_modular = bool(
                self.production and (eff_core_build_mode != _ri.CORE_BUILD_MODE_BUILTIN or installed_mods)
            )
            if is_prod_modular and set(installed_mods) != set(_ri.IN_SCOPE_MODELS):
                missing_stage_mods = sorted(set(_ri.IN_SCOPE_MODELS) - set(installed_mods))
                raise ModuleCheckError(
                    f"modular production installation requires all 6 production modules; missing: {', '.join(missing_stage_mods)}"
                )
            need_prod_catalogue = bool(
                is_prod_modular or (installed_mods and set(installed_mods) == set(_ri.IN_SCOPE_MODELS))
            )
            if need_prod_catalogue and not (cat_stage_file.exists() or cat_stage_file.is_symlink()):
                mods_stage_root.mkdir(parents=True, exist_ok=True)
                cat_stage_file.write_bytes(_ri.load_production_catalogue_bytes())
            validate_staged_modules_root(
                mods_stage_root,
                expected_modules=(list(_ri.IN_SCOPE_MODELS) if is_prod_modular else installed_mods),
                platform_id=eff_plat_stage,
                require_catalogue=need_prod_catalogue,
                require_libraries=self.production,
            )

            # A17 + M1 defense-in-depth: Re-check staged model GPU vendor and required/staged model family
            # plus exact external pins against actual staged packs, external modules, and built-in inventory before commit!
            self._validate_required_families_against_inventory(
                required_modules=required_modules,
                required_external_modules=required_external_modules,
                staged_model_commit=staged_model_commit,
                external_modules={mid: mod_archives[mid][0] for mid in installed_mods},
                builtin_models=eff_builtin_models,
                rel_ver=rel_ver,
                core_build_mode=eff_core_build_mode,
                error_cls=InstallError,
            )
            if isinstance(staged_model_commit, Mapping):
                req_pack_chk = str(staged_model_commit.get("required_backend_pack") or "").strip().lower()
                if req_pack_chk:
                    staged_pack_set = {str(p).strip().lower() for p in installed_packs if str(p).strip()}
                    if req_pack_chk not in staged_pack_set:
                        raise InstallError(
                            f"staged model config requests exact backend pack {req_pack_chk!r}, which is unavailable "
                            f"in final staged packs {installed_packs!r}"
                        )
                cfg_doc_chk = staged_model_commit.get("config_doc")
                if isinstance(cfg_doc_chk, Mapping):
                    cfg_be_chk = str(cfg_doc_chk.get("backend") or "").strip().lower()
                    if cfg_be_chk and cfg_be_chk not in ("cpu", "auto"):
                        from .bootstrap import BootstrapRunner as _BR

                        staged_vendors = _BR._available_vendors_from_packs(installed_packs)
                        if cfg_be_chk not in staged_vendors:
                            raise InstallError(
                                f"staged model config requests GPU backend {cfg_be_chk!r}, which is unavailable "
                                f"in final staged packs {installed_packs!r} (vendors: {sorted(staged_vendors)!r})"
                            )

            # 4. Stage app payload alongside core, packs, and modules with complete inventory check under shared budget (A18 / A28)
            app_ver: Optional[str] = None
            app_sha: Optional[str] = None
            if app_archive is not None:
                from ..resources import validate_app_zip as _validate_app_zip

                app_ver, app_zip, app_sha = app_archive
                app_stage = stage_dir / "app"
                is_direct_wheel = False
                if zipfile.is_zipfile(app_zip):
                    _preflight_zip_eocd(app_zip, max_members=budget.remaining_members())
                    with zipfile.ZipFile(app_zip, "r") as azf:
                        # N17: Validation-only preflight must NOT double-charge budget before _safe_extract_archive!
                        _preflight_zip_file(azf, budget=budget, charge_budget=False)
                        vres_arch = _validate_app_zip(
                            azf,
                            label=f"staged app archive {app_ver!r}",
                            expected_version=app_ver,
                            is_wheel_file=app_zip.name.lower().endswith(".whl"),
                            check_record_hashes=True,
                        )
                    if not vres_arch["ok"]:
                        raise ModuleCheckError("; ".join(vres_arch["errors"][:6]))
                    is_direct_wheel = bool(vres_arch.get("direct_wheel"))
                _safe_extract_archive(app_zip, app_stage, budget=budget)
                self._validate_installed_app_dir(app_stage, app_ver=app_ver, budget=budget)

            # 5. Post-assembly verification of core, every module (concrete libraries + native --module-check), and native pack probe
            probe_results: Dict[str, Any] = {
                "core_version_probed": False,
                "core_packs_probed": False,
                "probed_packs": [],
                "module_checks_executed": False,
                "verified_modules": [],
                "builtin_inventory_checked": False,
                "verified_builtin_models": [],
                "executed_commands": [],
                "probes_executed": False,
            }
            core_meta_res = self.verify_core_dir(
                stage_dir,
                version=rel_ver,
                entrypoint=core_entrypoint,
                module_check_hook=module_check_hook,
                probe_binary=probe_binary,
                expected_core_build_mode=eff_core_build_mode,
                expected_builtin_models=(
                    eff_builtin_models
                    if eff_core_build_mode == _ri.CORE_BUILD_MODE_BUILTIN
                    else ()
                ),
            )
            core_probe_info = core_meta_res.get("_probe_outcome") if isinstance(core_meta_res, Mapping) else None
            if isinstance(core_probe_info, Mapping) and core_probe_info.get("executed") is True and core_probe_info.get("ok") is True:
                c_cmd_type = str(core_probe_info.get("command_type") or "")
                probe_results["executed_commands"].append({
                    "command_type": c_cmd_type,
                    "ok": True,
                    "verified_ids": list(core_probe_info.get("verified_ids") or []),
                })
                # Record core_version_probed ONLY when a --version command actually ran and succeeded!
                if c_cmd_type == "--version":
                    probe_results["core_version_probed"] = True

            if eff_core_build_mode == _ri.CORE_BUILD_MODE_BUILTIN and eff_native_mod_check and eff_builtin_models:
                run_native_builtin_inventory_check(
                    exe_in_stage,
                    expected_builtin_models=eff_builtin_models,
                    timeout=self.probe_timeout,
                    cancel_controller=self.cancel_controller,
                )
                bi_ver_ids = list(eff_builtin_models)
                probe_results["builtin_inventory_checked"] = True
                probe_results["verified_builtin_models"] = bi_ver_ids
                probe_results["executed_commands"].append({
                    "command_type": "--module-check",
                    "mode": "builtin_inventory",
                    "ok": True,
                    "verified_ids": bi_ver_ids,
                })

            if is_prod_modular:
                for mid in installed_mods:
                    mver = mod_archives[mid][0]
                    mdir = mods_stage_root / mid
                    self.verify_module_dir(
                        mdir,
                        module_id=mid,
                        version=mver,
                        core_binary=None,
                        run_native_probe=False,
                        module_check_hook=module_check_hook,
                    )
                if eff_native_mod_check:
                    run_native_stage_root_module_check(
                        exe_in_stage,
                        mods_stage_root,
                        expected_modules=_ri.IN_SCOPE_MODELS,
                        timeout=self.probe_timeout,
                        cancel_controller=self.cancel_controller,
                    )
                    root_ver_ids = sorted(_ri.IN_SCOPE_MODELS)
                    probe_results["module_checks_executed"] = True
                    probe_results["stage_root_module_check_executed"] = True
                    probe_results["verified_modules"] = root_ver_ids
                    probe_results["executed_commands"].append({
                        "command_type": "--module-check",
                        "mode": "stage_root",
                        "ok": True,
                        "verified_ids": root_ver_ids,
                    })
            else:
                for mid in installed_mods:
                    mver = mod_archives[mid][0]
                    mdir = mods_stage_root / mid
                    mod_meta_res = self.verify_module_dir(
                        mdir,
                        module_id=mid,
                        version=mver,
                        core_binary=(exe_in_stage if eff_native_mod_check else None),
                        module_check_hook=module_check_hook,
                    )
                    m_probe_info = mod_meta_res.get("_probe_outcome") if isinstance(mod_meta_res, Mapping) else None
                    if isinstance(m_probe_info, Mapping) and m_probe_info.get("executed") is True and m_probe_info.get("ok") is True:
                        probe_results["module_checks_executed"] = True
                        m_ver_ids = [str(x) for x in (m_probe_info.get("verified_ids") or [])]
                        for vid in m_ver_ids:
                            if vid not in probe_results["verified_modules"]:
                                probe_results["verified_modules"].append(vid)
                        probe_results["executed_commands"].append({
                            "command_type": str(m_probe_info.get("command_type") or "--module-check"),
                            "ok": True,
                            "verified_ids": m_ver_ids,
                        })

            if probe_binary:
                probe_out = probe_native_binary(
                    exe_in_stage,
                    expected_packs=installed_packs,
                    timeout=self.packs_probe_timeout,
                    cancel_controller=self.cancel_controller,
                )
                if staged_model_commit is not None:
                    cfg = staged_model_commit.get("config_doc") or staged_model_commit.get("verify_devices")
                    if isinstance(cfg, dict):
                        bind_probed_devices(cfg, installed_packs, probe_out)
                probe_results["core_packs_probed"] = True
                probe_results["probed_packs"] = list(installed_packs)
                probe_results["executed_commands"].append({
                    "command_type": "--packs",
                    "ok": True,
                    "verified_ids": list(installed_packs),
                })
            probe_results["probes_executed"] = bool(
                probe_results["executed_commands"]
                and (not probe_binary or probe_results["core_packs_probed"])
                and (not installed_mods or not eff_native_mod_check or probe_results["module_checks_executed"])
                and (
                    eff_core_build_mode != _ri.CORE_BUILD_MODE_BUILTIN
                    or not eff_builtin_models
                    or not eff_native_mod_check
                    or probe_results["builtin_inventory_checked"]
                )
            )

            # 6. Fsync all staged files & directories and compute non-circular payload inventory (P0-06)
            _fsync_tree(stage_dir)
            inventory = _compute_dir_inventory(stage_dir)
            inv_sha = sha256_bytes(canonical_json_bytes(inventory))

            # 7. Atomically promote immutable payload_key dir, persist immutable metadata, and publish
            #    active_release.json + staged bootstrap edits TOGETHER under ONE writer lock with a
            #    crash-durable .pending_commit.json journal and an activation receipt (A04 / A06 / A07 / A08).
            activation_receipt: Optional[Dict[str, Any]] = None
            with self._locked():
                self._reconcile_pending_commit_locked()
                # A07: Honour cancellation INSIDE the writer lock BEFORE the first publication write!
                if self.cancel_controller is not None and self.cancel_controller.is_cancelled:
                    raise DownloadCancelledError("release activation cancelled inside lock before publication")
                # A08: Re-check active generation under lock before any metadata/payload/pointer write!
                if expected_active_snapshot is not None:
                    cur_snap = self._snapshot_active_generation()
                    if cur_snap != expected_active_snapshot:
                        raise _ConcurrentActiveReleaseError(
                            f"active release changed concurrently from {expected_active_snapshot[0]!r} to {cur_snap[0]!r}"
                        )

                old_active = self.get_active_release()
                self._check_sibling_backends(old_active, installed_packs, staged_model_commit)
                payload_key_doc = {
                    "version": rel_ver,
                    "core_sha256": core_sha,
                    "core_build_mode": eff_core_build_mode,
                    "builtin_models": list(eff_builtin_models),
                    "packs": sorted(installed_packs),
                    "modules": {
                        mid: {"version": mod_archives[mid][0], "sha256": mod_archives[mid][2]}
                        for mid in sorted(installed_mods)
                    },
                    "app": {"version": app_ver, "sha256": app_sha} if app_ver is not None else None,
                    "inventory_sha256": inv_sha,
                }
                payload_digest = sha256_bytes(canonical_json_bytes(payload_key_doc))[:12]
                payload_key = f"{rel_ver}-{payload_digest}"
                entrypoint_rel = exe_in_stage.relative_to(stage_dir).as_posix()
                recorded_mods = {mid: mod_archives[mid][0] for mid in installed_mods}
                recorded_mod_shas = {mid: mod_archives[mid][2] for mid in installed_mods}
                recorded_pack_shas = dict(pack_sha256s or {})
                app_meta = {"version": app_ver, "sha256": app_sha} if app_ver is not None else None
                release_key, _meta_path, meta_sha = self._write_immutable_release_meta_locked(
                    rel_ver=rel_ver,
                    payload_key=payload_key,
                    core_sha=core_sha,
                    entrypoint_rel=entrypoint_rel,
                    installed_packs=installed_packs,
                    recorded_mods=recorded_mods,
                    app_meta=app_meta,
                    inv_sha=inv_sha,
                    inventory=inventory,
                    verified_repo=verified_repo,
                    source=source,
                    signed_index=signed_index,
                    pack_sha256s=recorded_pack_shas,
                    module_sha256s=recorded_mod_shas,
                    core_build_mode=eff_core_build_mode,
                    builtin_models=eff_builtin_models,
                )
                final_rel_dir = self.releases_root / payload_key
                self._promote_staged_release_dir_locked(stage_dir, final_rel_dir, inventory)

                final_exe = _find_core_entrypoint(final_rel_dir, core_entrypoint)
                assert final_exe is not None

                prev_active_bytes = self.active_release_path.read_bytes() if self.active_release_path.is_file() else None
                bs_plan: List[Tuple[Path, Optional[bytes], bytes]] = (
                    self._prepare_staged_bootstrap_plan_locked(staged_model_commit)
                    if staged_model_commit is not None
                    else []
                )
                if isinstance(staged_model_commit, dict) and staged_model_commit.get("defer_selection_until_loaded"):
                    staged_model_commit["launch_snapshot"] = (release_key, meta_sha, inv_sha)
                    staged_model_commit = None
                    bs_plan = []
                bs_overwritten: List[Tuple[Path, bytes, str]] = []
                bs_created: List[Tuple[Path, str]] = []
                bs_replaced_paths: List[str] = []
                active_replaced = False
                journal_doc: Optional[Dict[str, Any]] = None

                def _mark_active_replaced() -> None:
                    nonlocal active_replaced
                    active_replaced = True
                    s = str(self.active_release_path)
                    if s not in bs_replaced_paths:
                        bs_replaced_paths.append(s)

                # Pre-render exact active_release.json payload so the crash journal knows the exact commit digest!
                old_ver = str(old_active.get("version")) if old_active and old_active.get("version") else None
                old_rel_key = str(old_active.get("release_key") or "") if old_active else ""
                history_p: List[str] = [v for v in (old_active.get("history") or []) if isinstance(v, str) and v] if old_active and isinstance(old_active.get("history"), list) else []
                if old_ver and (not history_p or history_p[-1] != old_ver):
                    history_p.append(old_ver)
                key_history_p: List[str] = [k for k in (old_active.get("release_key_history") or []) if isinstance(k, str) and k] if old_active and isinstance(old_active.get("release_key_history"), list) else []
                if old_rel_key and (not key_history_p or key_history_p[-1] != old_rel_key):
                    key_history_p.append(old_rel_key)
                switched_p = bool(old_rel_key and old_rel_key != release_key)
                prev_ver = old_ver if switched_p else (old_active.get("previous_version") if old_active else None)
                prev_rel_key_p = old_rel_key if switched_p else (old_active.get("previous_release_key") if old_active else None)
                prev_release_dir_p = str(old_active.get("release_dir")) if switched_p and old_active and old_active.get("release_dir") else (old_active.get("previous_release_dir") if old_active else None)
                prev_inv_sha_p = str(old_active.get("inventory_sha256")) if switched_p and old_active else (old_active.get("previous_inventory_sha256") if old_active else None)
                prev_meta_sha_p = str(old_active.get("meta_sha256")) if switched_p and old_active else (old_active.get("previous_meta_sha256") if old_active else None)
                rb_inv_p: List[Dict[str, Any]] = [dict(it) for it in (old_active.get("rollback_inventory") or []) if isinstance(it, Mapping)] if old_active and isinstance(old_active.get("rollback_inventory"), list) else []
                if switched_p and old_active and old_active.get("release_dir"):
                    rb_inv_p.append({
                        "version": old_ver,
                        "release_key": old_rel_key,
                        "payload_key": str(old_active.get("payload_key") or old_rel_key),
                        "release_dir": str(old_active.get("release_dir")),
                        "inventory_sha256": str(old_active.get("inventory_sha256") or ""),
                        "meta_sha256": str(old_active.get("meta_sha256") or ""),
                        "core_sha256": str(old_active.get("core_sha256") or ""),
                        "packs": list(old_active.get("packs") or []),
                        "modules": dict(old_active.get("modules") or {}),
                        "builtin_models": list(old_active.get("builtin_models") or []),
                    })
                    rb_inv_p = rb_inv_p[-16:]
                if not history_p or history_p[-1] != rel_ver:
                    history_p.append(rel_ver)
                if not key_history_p or key_history_p[-1] != release_key:
                    key_history_p.append(release_key)
                publication_id = self._new_publication_id()
                active_payload_doc: Dict[str, Any] = {
                    "schema": ACTIVE_RELEASE_SCHEMA_VERSION,
                    "publication_id": publication_id,
                    "version": rel_ver,
                    "release_key": release_key,
                    "payload_key": payload_key,
                    "release_dir": str(final_rel_dir),
                    "core_binary": str(final_exe),
                    "core_build_mode": eff_core_build_mode,
                    "builtin_models": list(eff_builtin_models),
                    "entrypoint": final_exe.relative_to(final_rel_dir).as_posix(),
                    "active_modules_dir": str(final_exe.parent / "modules"),
                    "packs": list(installed_packs),
                    "modules": {str(k): str(v) for k, v in sorted(recorded_mods.items())},
                    "app_version": app_ver,
                    "previous_version": prev_ver,
                    "previous_release_key": prev_rel_key_p,
                    "previous_release_dir": prev_release_dir_p,
                    "previous_inventory_sha256": prev_inv_sha_p,
                    "previous_meta_sha256": prev_meta_sha_p,
                    "rollback_inventory": rb_inv_p,
                    "history": history_p,
                    "release_key_history": key_history_p,
                    "core_sha256": core_sha,
                    "inventory_sha256": inv_sha,
                    "meta_sha256": meta_sha,
                    "verified_repo": verified_repo,
                    "source": source,
                    "installed_at": _utc_now_iso(),
                    "verified": True,
                }
                rendered_active_bytes = (
                    json.dumps(active_payload_doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
                ).encode("utf-8")
                published_active_digest = sha256_bytes(rendered_active_bytes)

                # A04: Build schema-2 activation receipt INSIDE .install.lock with unique publication_id,
                # and durably save + fsync it with status='prepared' BEFORE replacing active_release.json
                # (even when there is no staged model plan)!
                prepared_receipt = {
                    "schema": 2,
                    "status": "prepared",
                    "publication_id": publication_id,
                    "had_predecessor": prev_active_bytes is not None,
                    "predecessor_bytes_b64": (
                        base64.b64encode(prev_active_bytes).decode("ascii")
                        if prev_active_bytes is not None
                        else None
                    ),
                    "predecessor_sha256": (
                        sha256_bytes(prev_active_bytes) if prev_active_bytes is not None else None
                    ),
                    "published_digest": published_active_digest,
                    "published_release_key": release_key,
                }
                committed_receipt = dict(prepared_receipt)
                committed_receipt["status"] = "committed"

                affected_parents: List[Path] = [p.parent for p, _prev, _new in bs_plan] + [self.active_release_path.parent]

                # A04 / A06 / R7-3: ALWAYS persist crash-durable journal BEFORE writing active_release.json
                # (even when bs_plan is empty), recording 0o600 mode for managed configs so crash recovery restores it!
                bs_cfg_raw = staged_model_commit.get("config_path") if isinstance(staged_model_commit, Mapping) else None
                bs_cfg_match: Optional[Path] = Path(bs_cfg_raw) if bs_cfg_raw is not None else None
                journal_doc = self._write_pending_commit_journal_locked(
                    targets=[
                        (p, prev, sha256_bytes(new_b), (0o600 if (bs_cfg_match is not None and p == bs_cfg_match) else None))
                        for p, prev, new_b in bs_plan
                    ],
                    active_prev_bytes=prev_active_bytes,
                    active_expected_sha=published_active_digest,
                    phase="commit",
                )

                receipt_dst_path: Optional[Path] = Path(activation_receipt_path) if activation_receipt_path is not None else None
                receipt_written_path: Optional[Path] = None
                try:
                    # A04: Durably write + fsync the prepared receipt BEFORE mutating active_release.json!
                    if receipt_dst_path is not None:
                        raw_prepared = (
                            json.dumps(prepared_receipt, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
                        ).encode("utf-8")
                        atomic_write_bytes(receipt_dst_path, raw_prepared)
                        receipt_written_path = receipt_dst_path

                    if staged_model_commit is not None and bs_plan:
                        self._apply_staged_bootstrap_writes_locked(
                            staged_model_commit,
                            precomputed_plan=bs_plan,
                            overwritten_out=bs_overwritten,
                            created_out=bs_created,
                            replaced_paths_out=bs_replaced_paths,
                            rollback_on_error=False,
                        )
                    atomic_write_bytes(
                        self.active_release_path,
                        rendered_active_bytes,
                        on_replaced=_mark_active_replaced,
                    )
                    if receipt_dst_path is not None:
                        raw_committed = (
                            json.dumps(committed_receipt, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
                        ).encode("utf-8")
                        atomic_write_bytes(receipt_dst_path, raw_committed)
                        receipt_written_path = receipt_dst_path
                except BaseException:
                    # A06: Persist intended rollback direction BEFORE reversing a combined commit,
                    # verify generations on live undo, undo active_release.json first, sync all affected
                    # parents before clearing journal, and keep unrelated generations untouched!
                    rollback_persisted = self._mark_pending_commit_rollback_locked(
                        journal_doc,
                        replaced_paths=bs_replaced_paths,
                    )
                    undo_errors: List[str] = []
                    prev_active_sha = sha256_bytes(prev_active_bytes) if prev_active_bytes is not None else None
                    active_undo_ok = True
                    try:
                        obs_a_state, obs_a_sha = self._inspect_reconcile_path_state(
                            self.active_release_path,
                            label="active_release.json",
                        )
                    except InstallError as aexc:
                        obs_a_state, obs_a_sha = "error", None
                        active_undo_ok = False
                        undo_errors.append(str(aexc))

                    if obs_a_state != "error":
                        already_prev_active = (
                            (prev_active_bytes is None and obs_a_state == "absent")
                            or (prev_active_bytes is not None and obs_a_state == "present" and obs_a_sha == prev_active_sha)
                        )
                        is_ours_active = (obs_a_state == "present" and obs_a_sha == published_active_digest)
                        if not already_prev_active:
                            if not is_ours_active:
                                active_undo_ok = False
                                undo_errors.append(
                                    "refusing live undo overwrite of unrelated generation at active_release.json"
                                )
                            elif prev_active_bytes is not None:
                                try:
                                    atomic_write_bytes(self.active_release_path, prev_active_bytes)
                                    if not self.active_release_path.is_file() or sha256_bytes(self.active_release_path.read_bytes()) != prev_active_sha:
                                        active_undo_ok = False
                                        undo_errors.append("restored active_release.json digest mismatch")
                                except OSError as aexc:
                                    active_undo_ok = False
                                    undo_errors.append(f"failed to durably restore active_release.json: {aexc}")
                            else:
                                try:
                                    if self.active_release_path.is_file() or self.active_release_path.is_symlink():
                                        self.active_release_path.unlink()
                                    _fsync_dir(self.active_release_path.parent)
                                    if self.active_release_path.exists() or self.active_release_path.is_symlink():
                                        active_undo_ok = False
                                        undo_errors.append("failed to remove active_release.json")
                                except OSError as aexc:
                                    active_undo_ok = False
                                    undo_errors.append(f"failed to durably unlink active_release.json: {aexc}")
                        elif active_replaced:
                            try:
                                _fsync_dir(self.active_release_path.parent)
                            except OSError as aexc:
                                active_undo_ok = False
                                undo_errors.append(f"failed to sync parent directory of active_release.json: {aexc}")

                    # Undo bootstrap targets if pointer undo succeeded OR rollback direction was durably persisted!
                    if (bs_overwritten or bs_created) and (active_undo_ok or rollback_persisted):
                        try:
                            self._rollback_owned_writes_locked(bs_overwritten, bs_created)
                        except BaseException as bexc:
                            undo_errors.append(str(bexc))

                    if undo_errors:
                        # Preserve .pending_commit.json (and prepared receipt!) intact so reopen/wrapper recovery can complete!
                        raise InstallError(
                            "incomplete release rollback (pending commit journal preserved): "
                            + "; ".join(undo_errors)
                        )
                    if receipt_written_path is not None and (receipt_written_path.exists() or receipt_written_path.is_symlink()):
                        try:
                            receipt_written_path.unlink()
                            _fsync_dir(receipt_written_path.parent)
                        except OSError:
                            pass
                    self._clear_pending_commit_journal_locked(affected_parents=affected_parents)
                    journal_doc = None
                    raise

                # A06: Commit is now durably complete -> sync ALL affected parents and clear journal!
                self._clear_pending_commit_journal_locked(affected_parents=affected_parents)
                journal_doc = None
                # P1-1: Explicitly clear any persisted refusal / pending migration plan after durable setup selection commit!
                self._reconcile_committed_selection_locked(staged_model_commit)
                activation_receipt = committed_receipt
        except BaseException:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            raise

        return ReleaseSetResult(
            version=rel_ver,
            release_dir=final_rel_dir,
            active_release_json=self.active_release_path,
            core_binary=_find_core_entrypoint(final_rel_dir, core_entrypoint),
            packs=tuple(installed_packs),
            modules=tuple(installed_mods),
            previous_version=prev_ver,
            source=source,
            probe_output=probe_out,
            release_key=release_key,
            activation_receipt=activation_receipt,
            ed25519_backend=self.last_ed25519_backend or active_ed25519_backend(
                force_pure_python=self.force_pure_python_crypto
            ),
            probe_results=probe_results,
            builtin_models=eff_builtin_models,
            core_build_mode=eff_core_build_mode,
        )

    def rollback_release(
        self,
        *,
        target_version: Optional[str] = None,
        target_release_key: Optional[str] = None,
        required_modules: Optional[Sequence[str]] = None,
        required_packs: Optional[Sequence[str]] = None,
        probe_binary: bool = True,
        run_native_module_check: Optional[bool] = None,
        module_check_hook: Optional[ModuleCheckHook] = None,
    ) -> ReleaseSetResult:
        """Atomically roll back ``active_release.json`` after full authenticated verification (A19).

        When multiple selectors are supplied (``target_release_key``, ``target_version``,
        ``required_modules``, ``required_packs``), ALL selectors MUST agree on the chosen
        historical release and its authenticated external metadata; conflicting selectors
        are rejected with ``RollbackError``.
        """
        eff_native_mod_check = (
            bool(run_native_module_check)
            if run_native_module_check is not None
            else bool(probe_binary)
        )
        req_mod_specs: List[Tuple[str, Optional[str]]] = []
        if required_modules:
            for spec in required_modules:
                text = str(spec or "").strip()
                if "@" in text:
                    m_id, m_v = text.split("@", 1)
                    req_mod_specs.append((_validate_module_id(m_id.strip()), m_v.strip() or None))
                elif text:
                    req_mod_specs.append((_validate_module_id(text), None))
        req_pack_ids: List[str] = []
        if required_packs:
            for raw_p in required_packs:
                p_clean = str(raw_p or "").strip()
                if p_clean:
                    if not _ri.is_allowed_backend_id(p_clean):
                        raise RollbackError(f"unsupported backend pack selector: {p_clean!r}")
                    req_pack_ids.append(p_clean)

        def _entry_matches_selectors(entry: Mapping[str, Any]) -> bool:
            if req_mod_specs:
                emods = entry.get("modules") if isinstance(entry.get("modules"), Mapping) else {}
                ebuiltin = entry.get("builtin_models") if isinstance(entry.get("builtin_models"), (list, tuple)) else ()
                avail = set(_ri.available_model_families(emods, ebuiltin))
                for m_id, m_v in req_mod_specs:
                    if m_v is not None:
                        if m_id not in emods or str(emods[m_id]) != m_v:
                            return False
                    elif m_id not in avail:
                        return False
            if req_pack_ids:
                epacks = set(str(p) for p in (entry.get("packs") or []) if isinstance(p, str))
                for pid in req_pack_ids:
                    if pid not in epacks:
                        return False
            return True

        with self._locked():
            self._reconcile_pending_commit_locked()
            current = self.get_active_release()
            if current is None:
                raise RollbackError("cannot rollback release: no active release installed")
            active_ver = str(current.get("version") or "")
            active_key = str(current.get("release_key") or "")
            raw_hist = current.get("history")
            history = [v for v in raw_hist if isinstance(v, str) and v] if isinstance(raw_hist, list) else []
            raw_khist = current.get("release_key_history")
            key_history = [k for k in raw_khist if isinstance(k, str) and k] if isinstance(raw_khist, list) else []
            rb_inv = current.get("rollback_inventory")
            rb_entries: List[Dict[str, Any]] = [
                dict(e) for e in rb_inv if isinstance(e, Mapping)
            ] if isinstance(rb_inv, list) else []

            want_ver_opt = _validate_version(target_version) if target_version is not None else None
            chosen_entry: Optional[Dict[str, Any]] = None
            if target_release_key is not None:
                want_key = _validate_version(target_release_key)
                if want_key == active_key:
                    raise RollbackError(f"release is already at release_key {want_key!r}")
                for entry in reversed(rb_entries):
                    if str(entry.get("release_key") or "") == want_key:
                        # A19: Reject conflicting target_release_key + target_version selectors!
                        if want_ver_opt is not None and str(entry.get("version") or "") != want_ver_opt:
                            raise RollbackError(
                                f"conflicting rollback selectors: release_key {want_key!r} is version "
                                f"{entry.get('version')!r}, which disagrees with target_version {want_ver_opt!r}"
                            )
                        if not _entry_matches_selectors(entry):
                            raise RollbackError(
                                f"rollback release_key {want_key!r} does not satisfy requested modules/packs selectors"
                            )
                        chosen_entry = entry
                        break
                if chosen_entry is None:
                    raise RollbackError(f"release_key {want_key!r} not found in authenticated rollback inventory")
            elif want_ver_opt is not None:
                for entry in reversed(rb_entries):
                    ek = str(entry.get("release_key") or "")
                    if str(entry.get("version") or "") == want_ver_opt and ek and ek != active_key and _entry_matches_selectors(entry):
                        chosen_entry = entry
                        break
                if chosen_entry is None:
                    raise RollbackError(f"version {want_ver_opt!r} matching requested selectors not found in authenticated rollback inventory")
            else:
                prev_key = str(current.get("previous_release_key") or "")
                if prev_key and prev_key != active_key:
                    for entry in reversed(rb_entries):
                        if str(entry.get("release_key") or "") == prev_key and _entry_matches_selectors(entry):
                            chosen_entry = entry
                            break
                if chosen_entry is None:
                    for entry in reversed(rb_entries):
                        ek = str(entry.get("release_key") or "")
                        if ek and ek != active_key and _entry_matches_selectors(entry):
                            chosen_entry = entry
                            break
                if chosen_entry is None:
                    raise RollbackError("no previous authenticated release matching requested selectors available for rollback")

            prev_key = _validate_version(str(chosen_entry.get("release_key") or ""))
            prev_ver = _validate_version(str(chosen_entry.get("version") or ""))
            expected_inv_sha = str(chosen_entry.get("inventory_sha256") or "")
            expected_meta_sha = str(chosen_entry.get("meta_sha256") or "")
            if not expected_inv_sha or not expected_meta_sha:
                raise RollbackError(f"rollback record for {prev_key!r} is missing required authenticated digests")

            # 1. Authenticate external release metadata BEFORE trusting component versions, payload_key, or inventory.
            meta_path = self.release_meta_path(prev_key)
            if not meta_path.is_file() or meta_path.is_symlink():
                raise RollbackError(f"missing authenticated release metadata for rollback {prev_key!r}")
            try:
                verify_sha256_file(meta_path, expected_meta_sha)
            except (HashMismatchError, ValueError) as exc:
                raise RollbackError(f"tampered release metadata for rollback {prev_key!r}: {exc}") from exc
            meta_doc = _read_json_file(meta_path, what="release metadata")
            if not isinstance(meta_doc, dict) or meta_doc.get("release_key") != prev_key:
                raise RollbackError(f"corrupt release metadata for rollback {prev_key!r}")
            if str(meta_doc.get("version") or "") != prev_ver:
                raise RollbackError(f"rollback metadata version mismatch for {prev_key!r}")
            if req_mod_specs:
                meta_mods = meta_doc.get("modules") if isinstance(meta_doc.get("modules"), Mapping) else {}
                meta_bm = meta_doc.get("builtin_models") if isinstance(meta_doc.get("builtin_models"), (list, tuple)) else ()
                meta_avail = set(_ri.available_model_families(meta_mods, meta_bm))
                for m_id, m_v in req_mod_specs:
                    if m_v is not None:
                        if m_id not in meta_mods or str(meta_mods[m_id]) != m_v:
                            raise RollbackError(
                                f"authenticated rollback metadata for {prev_key!r} does not match requested module {m_id}@{m_v}"
                            )
                    elif m_id not in meta_avail:
                        raise RollbackError(
                            f"authenticated rollback metadata for {prev_key!r} does not provide requested model family {m_id!r}"
                        )
            if req_pack_ids:
                meta_packs = set(str(p) for p in (meta_doc.get("packs") or []) if isinstance(p, str))
                for pid in req_pack_ids:
                    if pid not in meta_packs:
                        raise RollbackError(
                            f"authenticated rollback metadata for {prev_key!r} does not match requested pack {pid!r}"
                        )
            prev_payload_key = _validate_version(
                str(meta_doc.get("payload_key") or chosen_entry.get("payload_key") or prev_key)
            )
            target_dir = self.releases_root / prev_payload_key
            if not target_dir.is_dir():
                target_dir = self.releases_root / prev_key
            if target_dir.is_symlink() or not target_dir.is_dir():
                raise RollbackError(f"rollback release directory is missing or symlink for {prev_key!r}")
            if self.releases_root.resolve() not in target_dir.resolve().parents:
                raise RollbackError(f"rollback release directory escapes releases root: {target_dir}")

            expected_inventory = meta_doc.get("inventory")
            if not isinstance(expected_inventory, Mapping):
                raise RollbackError(f"release metadata missing inventory for rollback {prev_key!r}")
            actual_inv_sha = sha256_bytes(canonical_json_bytes(expected_inventory))
            if actual_inv_sha != expected_inv_sha:
                raise RollbackError(
                    f"rollback inventory digest mismatch for {prev_key!r}: expected {expected_inv_sha}, got {actual_inv_sha}"
                )
            try:
                self._revalidate_signed_index_for_meta(meta_doc, label=f"rollback {prev_key!r}")
            except InstallError as exc:
                raise RollbackError(str(exc)) from exc

            # 2. Verify EVERY file in the immutable payload dir matches the exact authenticated inventory.
            _verify_dir_inventory(target_dir, expected_inventory=expected_inventory)

            # 3. Re-verify core, recorded module versions, and native load probe BEFORE switching pointer.
            try:
                eff_rb_build_mode = self._resolve_core_build_mode_from_meta(meta_doc, label=f"rollback {prev_key!r}")
                eff_rb_builtin_models = self._resolve_builtin_models_from_meta(
                    meta_doc,
                    core_build_mode=eff_rb_build_mode,
                    label=f"rollback {prev_key!r}",
                )
            except InstallError as exc:
                raise RollbackError(str(exc)) from exc
            entrypoint = str(meta_doc.get("entrypoint") or "") or None
            self.verify_core_dir(
                target_dir,
                version=prev_ver,
                entrypoint=entrypoint,
                module_check_hook=module_check_hook,
                probe_binary=probe_binary,
                expected_core_build_mode=eff_rb_build_mode,
                expected_builtin_models=(
                    eff_rb_builtin_models
                    if eff_rb_build_mode == _ri.CORE_BUILD_MODE_BUILTIN
                    else ()
                ),
            )
            exe_path = _find_core_entrypoint(target_dir, entrypoint)
            if exe_path is None or exe_path.is_symlink():
                raise RollbackError(f"rollback release {prev_key!r} is missing core executable")

            packs_recorded = [str(p) for p in (meta_doc.get("packs") or []) if isinstance(p, str)]
            packs_dir = exe_path.parent / "packs"
            packs_present = (
                sorted(p.name for p in packs_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
                if packs_dir.is_dir()
                else []
            )
            if sorted(packs_recorded) != packs_present:
                raise RollbackError(
                    f"rollback release {prev_key!r} pack set mismatch: recorded {packs_recorded}, found {packs_present}"
                )

            recorded_mods_raw = meta_doc.get("modules")
            if not isinstance(recorded_mods_raw, Mapping):
                raise RollbackError(f"rollback metadata missing recorded modules map for {prev_key!r}")
            recorded_mods: Dict[str, str] = {str(k): str(v) for k, v in sorted(recorded_mods_raw.items())}
            mods_dir = exe_path.parent / "modules"
            mods_present = (
                sorted(p.name for p in mods_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
                if mods_dir.is_dir()
                else []
            )
            if sorted(recorded_mods.keys()) != mods_present:
                raise RollbackError(
                    f"rollback release {prev_key!r} module set mismatch: recorded {sorted(recorded_mods.keys())}, found {mods_present}"
                )
            is_prod_modular_rb = bool(
                self.production and (eff_rb_build_mode != _ri.CORE_BUILD_MODE_BUILTIN or recorded_mods)
            )
            if is_prod_modular_rb or recorded_mods:
                if is_prod_modular_rb and sorted(recorded_mods.keys()) != sorted(_ri.IN_SCOPE_MODELS):
                    raise RollbackError(
                        f"rollback release {prev_key!r} modular production inventory incomplete: "
                        f"{sorted(recorded_mods.keys())!r} != {sorted(_ri.IN_SCOPE_MODELS)!r}"
                    )
                try:
                    validate_staged_modules_root(
                        mods_dir,
                        expected_modules=(list(_ri.IN_SCOPE_MODELS) if is_prod_modular_rb else sorted(recorded_mods.keys())),
                        platform_id=self.expected_platform,
                        require_catalogue=bool(is_prod_modular_rb),
                        require_libraries=self.production,
                    )
                except ModuleCheckError as exc:
                    raise RollbackError(f"rollback release {prev_key!r} R4-P0-01 module stage invalid: {exc}") from exc
            if is_prod_modular_rb:
                for mid, mver in recorded_mods.items():
                    self.verify_module_dir(
                        mods_dir / mid,
                        module_id=mid,
                        version=mver,
                        core_binary=None,
                        run_native_probe=False,
                        module_check_hook=module_check_hook,
                    )
                if eff_native_mod_check:
                    try:
                        run_native_stage_root_module_check(
                            exe_path,
                            mods_dir,
                            expected_modules=_ri.IN_SCOPE_MODELS,
                            timeout=self.probe_timeout,
                            cancel_controller=self.cancel_controller,
                        )
                    except ModuleCheckError as exc:
                        raise RollbackError(
                            f"rollback release {prev_key!r} native root --module-check failed: {exc}"
                        ) from exc
            else:
                for mid, mver in recorded_mods.items():
                    self.verify_module_dir(
                        mods_dir / mid,
                        module_id=mid,
                        version=mver,
                        core_binary=(exe_path if eff_native_mod_check else None),
                        module_check_hook=module_check_hook,
                    )

            if eff_rb_build_mode == _ri.CORE_BUILD_MODE_BUILTIN and eff_native_mod_check and eff_rb_builtin_models:
                try:
                    run_native_builtin_inventory_check(
                        exe_path,
                        expected_builtin_models=eff_rb_builtin_models,
                        timeout=self.probe_timeout,
                        cancel_controller=self.cancel_controller,
                    )
                except ModuleCheckError as exc:
                    raise RollbackError(
                        f"rollback release {prev_key!r} native built-in inventory --module-check failed: {exc}"
                    ) from exc

            probe_out = ""
            if probe_binary:
                probe_out = probe_native_binary(
                    exe_path,
                    expected_packs=packs_present,
                    timeout=self.packs_probe_timeout,
                    cancel_controller=self.cancel_controller,
                )

            # 4. Update rollback history and flip ONE active_release.json pointer atomically.
            new_history = list(history)
            while new_history and new_history[-1] == active_ver and len(new_history) > 1:
                new_history.pop()
            if not new_history or new_history[-1] != prev_ver:
                new_history.append(prev_ver)

            new_key_history = list(key_history)
            while new_key_history and new_key_history[-1] == active_key:
                new_key_history.pop()
            if not new_key_history or new_key_history[-1] != prev_key:
                new_key_history.append(prev_key)

            earlier_keys = [k for k in new_key_history[:-1] if k != prev_key]
            next_prev_key = earlier_keys[-1] if earlier_keys else None
            next_prev_ver: Optional[str] = None
            if next_prev_key is not None:
                for entry in reversed(rb_entries):
                    if str(entry.get("release_key") or "") == next_prev_key:
                        next_prev_ver = str(entry.get("version") or "") or None
                        break

            # Keep active release in rollback_inventory so forward rollback / audit stays intact.
            updated_rb = list(rb_entries)
            if not any(str(e.get("release_key") or "") == active_key for e in updated_rb) and active_key:
                updated_rb.append(
                    {
                        "version": active_ver,
                        "release_key": active_key,
                        "payload_key": str(current.get("payload_key") or active_key),
                        "release_dir": str(current.get("release_dir") or ""),
                        "inventory_sha256": str(current.get("inventory_sha256") or ""),
                        "meta_sha256": str(current.get("meta_sha256") or ""),
                        "core_sha256": str(current.get("core_sha256") or ""),
                        "packs": list(current.get("packs") or []),
                        "modules": dict(current.get("modules") or {}),
                        "builtin_models": list(current.get("builtin_models") or []),
                    }
                )
                updated_rb = updated_rb[-16:]

            app_meta = meta_doc.get("app") if isinstance(meta_doc.get("app"), Mapping) else None
            updated = {
                "schema": ACTIVE_RELEASE_SCHEMA_VERSION,
                "publication_id": self._new_publication_id(),
                "version": prev_ver,
                "release_key": prev_key,
                "payload_key": prev_payload_key,
                "release_dir": str(target_dir),
                "core_binary": str(exe_path),
                "core_build_mode": eff_rb_build_mode,
                "builtin_models": list(eff_rb_builtin_models),
                "entrypoint": exe_path.relative_to(target_dir).as_posix(),
                "active_modules_dir": str(exe_path.parent / "modules"),
                "packs": packs_present,
                "modules": recorded_mods,
                "app_version": str(app_meta["version"]) if app_meta and app_meta.get("version") else None,
                "previous_version": next_prev_ver,
                "previous_release_key": next_prev_key,
                "rollback_inventory": updated_rb,
                "history": new_history,
                "release_key_history": new_key_history,
                "core_sha256": str(meta_doc.get("core_sha256") or ""),
                "inventory_sha256": expected_inv_sha,
                "meta_sha256": expected_meta_sha,
                "verified_repo": str(meta_doc.get("verified_repo") or ""),
                "rolled_back_from": active_ver,
                "rolled_back_from_key": active_key,
                "rolled_back_at": _utc_now_iso(),
                "verified": True,
            }
            prev_active_bytes = (
                self.active_release_path.read_bytes()
                if self.active_release_path.is_file()
                else None
            )
            rb_replaced = False

            def _mark_rb_replaced() -> None:
                nonlocal rb_replaced
                rb_replaced = True

            try:
                atomic_write_json(
                    self.active_release_path,
                    updated,
                    on_replaced=_mark_rb_replaced,
                )
            except BaseException:
                try:
                    cur_on_disk: Any = (
                        self.active_release_path.read_bytes()
                        if self.active_release_path.is_file()
                        else None
                    )
                except OSError:
                    cur_on_disk = object()
                if rb_replaced or (cur_on_disk != prev_active_bytes):
                    if prev_active_bytes is not None:
                        atomic_write_bytes(self.active_release_path, prev_active_bytes)
                    elif self.active_release_path.exists() or self.active_release_path.is_symlink():
                        self.active_release_path.unlink()
                        _fsync_dir(self.active_release_path.parent)
                raise
            return ReleaseSetResult(
                version=prev_ver,
                release_dir=target_dir,
                active_release_json=self.active_release_path,
                core_binary=exe_path,
                packs=tuple(packs_present),
                modules=tuple(mods_present),
                previous_version=next_prev_ver,
                source=f"rollback:{active_key}",
                probe_output=probe_out,
                release_key=prev_key,
                builtin_models=eff_rb_builtin_models,
                core_build_mode=eff_rb_build_mode,
            )

    @staticmethod
    def _library_entry_root_and_family(ev: Any) -> Tuple[str, str]:
        if not isinstance(ev, Mapping):
            return "", ""
        raw_p = str(ev.get("path") or "").strip()
        ep_str = ""
        if raw_p:
            try:
                ep_str = str(Path(raw_p).resolve())
            except OSError:
                ep_str = raw_p
        ident = ev.get("model_identity")
        efam = ""
        if isinstance(ident, Mapping):
            efam = str(ident.get("canonical_family") or "").strip().lower()
        return ep_str, efam

    @classmethod
    def _library_entry_matches_target(
        cls,
        existing_val: Any,
        *,
        root_res_str: str,
        canonical_family: str,
        explicit_catalog_id: Optional[str] = None,
    ) -> bool:
        ex_root, ex_fam = cls._library_entry_root_and_family(existing_val)
        same_root = bool(ex_root and root_res_str and ex_root == root_res_str)
        same_family = bool(not ex_fam or not canonical_family or ex_fam == canonical_family)
        if same_root and same_family:
            return True
        if explicit_catalog_id is not None and same_family:
            return True
        return False

    @classmethod
    def _resolve_stable_library_id_from_models(
        cls,
        models_map: Mapping[str, Any],
        *,
        base_id: str,
        explicit_catalog_id: Optional[str],
        root: Path,
        canonical_family: str,
    ) -> str:
        """Assign a distinct stable library key against an already-loaded models map (R7-1)."""
        if not models_map:
            return base_id
        root_res_str = str(root.resolve())
        existing_base = models_map.get(base_id)
        if existing_base is None:
            return base_id
        if cls._library_entry_matches_target(
            existing_base,
            root_res_str=root_res_str,
            canonical_family=canonical_family,
            explicit_catalog_id=explicit_catalog_id,
        ):
            return base_id

        # Reuse an existing disambiguated entry if this exact (root, family) was already imported.
        for existing_key, existing_val in sorted(models_map.items()):
            if not isinstance(existing_key, str):
                continue
            k_root, k_fam = cls._library_entry_root_and_family(existing_val)
            if k_root == root_res_str and (not k_fam or k_fam == canonical_family):
                return existing_key

        root_tag = hashlib.sha256(root_res_str.encode("utf-8")).hexdigest()[:8]
        cand = _slugify_model_id(f"{base_id}-{canonical_family}-{root_tag}")
        if cand not in models_map:
            return cand
        c_root, c_fam = cls._library_entry_root_and_family(models_map.get(cand))
        if c_root == root_res_str and (not c_fam or c_fam == canonical_family):
            return cand
        idx = 2
        while True:
            alt = _slugify_model_id(f"{cand}-{idx}")
            if alt not in models_map:
                return alt
            a_root, a_fam = cls._library_entry_root_and_family(models_map.get(alt))
            if a_root == root_res_str and (not a_fam or a_fam == canonical_family):
                return alt
            idx += 1

    def _resolve_stable_library_id(
        self,
        *,
        base_id: str,
        explicit_model_id: Optional[str],
        explicit_catalog_id: Optional[str],
        root: Path,
        canonical_family: str,
    ) -> str:
        """Assign a distinct stable library key, propagating any library.json read/format errors (R7-1)."""
        _ = explicit_model_id
        lib_doc, _ = self._load_library_doc(allow_missing=True)
        if lib_doc is None:
            return base_id
        return self._resolve_stable_library_id_from_models(
            lib_doc["models"],
            base_id=base_id,
            explicit_catalog_id=explicit_catalog_id,
            root=root,
            canonical_family=canonical_family,
        )

    def import_model_dir(
        self,
        model_dir: Union[str, os.PathLike[str]],
        *,
        model_id: Optional[str] = None,
        name: Optional[str] = None,
        compute_sha256: bool = False,
        approved_revisions: Optional[Mapping[str, Sequence[str]]] = None,
        require_complete_shards: bool = True,
        commit: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Scan a local ``--model-dir`` for GGUF/FITQ/companion files and optionally commit ``<data>/library.json``.

        Enforces P1-08, R6-5, and R7-1:
        - Traverses incrementally via ``os.scandir`` checking cancellation on every entry.
        - Follows user-selected GGUF links without recursing into linked subdirectories.
        - Validates shard-group completeness (every shard 1..N present with no gaps),
          restricting cross-prefix shard grouping strictly to declared Hy4.1 split-prefix
          manifest sets (part 1 ``Hy4.1-Flash-Maya-*`` + part 2 ``Hy4.1-Flash-engram``).
        - When ``approved_revisions`` (relative_path -> sequence of approved SHA-256 digests)
          is provided, requires EVERY expected member AND EVERY discovered weight shard to
          be covered and match its approved digest set via ``verify_sha256_any``.
        """
        from .downloader import DownloadCancelledError

        def _check_import_cancel() -> None:
            if (cancel_event is not None and cancel_event.is_set()) or (
                self.cancel_controller is not None and self.cancel_controller.is_cancelled
            ):
                raise DownloadCancelledError("model directory import cancelled by user")

        _check_import_cancel()
        from .local_gguf import companion_kind, detect_quant, is_gguf, selected_files

        root, selected = selected_files(Path(model_dir))

        gguf_files: List[Dict[str, Any]] = []
        fitq_files: List[Dict[str, Any]] = []
        safetensors_files: List[Dict[str, Any]] = []
        companion_files: List[Dict[str, Any]] = []
        shard_groups: Dict[str, Dict[str, Any]] = {}
        staged_identities: Dict[str, Tuple[int, int, int, int]] = {}
        total_bytes = 0

        pointer_target: Optional[str] = None
        ptr_file = root / ".gguf_file"
        if selected is None and ptr_file.is_file() and not ptr_file.is_symlink():
            try:
                raw_ptr = ptr_file.read_text(encoding="utf-8").splitlines()
                if raw_ptr and raw_ptr[0].strip():
                    cand = Path(os.path.abspath(root / raw_ptr[0].strip()))
                    if root not in cand.parents and cand != root:
                        raise ModelImportError(f".gguf_file pointer escapes model directory: {raw_ptr[0]!r}")
                    if cand.is_file() and (not cand.is_symlink() or is_gguf(cand)):
                        pointer_target = cand.relative_to(root).as_posix()
            except ModelImportError:
                raise
            except UnicodeDecodeError as exc:
                raise ModelImportError(f"invalid UTF-8 in .gguf_file pointer {ptr_file}: {exc}") from exc
            except OSError:
                pass

        pending_dirs: collections.deque[Path] = collections.deque([root])
        while pending_dirs:
            _check_import_cancel()
            cur_dir = pending_dirs.popleft()
            try:
                with os.scandir(cur_dir) as it:
                    for dirent in it:
                        _check_import_cancel()
                        path = Path(dirent.path)
                        if selected is not None and path.name not in selected and not companion_kind(path.name):
                            continue
                        if dirent.is_symlink() and not is_gguf(path):
                            continue
                        if dirent.is_dir(follow_symlinks=False):
                            if selected is None:
                                pending_dirs.append(path)
                            continue
                        if not dirent.is_file():
                            continue
                        rel = path.relative_to(root).as_posix()
                        lower_name = path.name.lower()
                        if lower_name == ".gguf_file":
                            continue
                        st_f = path.stat()
                        size = int(st_f.st_size)

                        def _record(extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
                            staged_identities[rel] = (
                                int(st_f.st_dev),
                                int(st_f.st_ino),
                                int(st_f.st_size),
                                int(st_f.st_mtime_ns),
                            )
                            rec: Dict[str, Any] = {"path": rel, "size": size}
                            if compute_sha256:
                                _check_import_cancel()
                                rec["sha256"] = sha256_file(path)
                            if extra:
                                rec.update(extra)
                            return rec

                        if lower_name.endswith(".gguf") or lower_name.endswith(".gguf_file"):
                            is_hub_file = lower_name.endswith(".gguf_file")
                            kind = companion_kind(lower_name)
                            is_unnumbered_ple = _is_unnumbered_ple_companion(rel, lower_name)
                            valid_magic = _has_gguf_magic(path)
                            total_bytes += size
                            extra_meta: Dict[str, Any] = {"gguf_magic": valid_magic}
                            if is_hub_file:
                                extra_meta["hub_gguf_file"] = True
                                extra_meta["local_name"] = hub_to_local_gguf_name(path.name)
                            if kind:
                                extra_meta["kind"] = kind
                                companion_files.append(_record(extra_meta))
                            elif is_unnumbered_ple:
                                extra_meta["kind"] = "ple"
                                companion_files.append(_record(extra_meta))
                            else:
                                rec = _record(extra_meta)
                                m = _GGUF_SHARD_RE.match(path.name)
                                if m:
                                    prefix = m.group("prefix")
                                    idx = int(m.group("index"))
                                    tot = int(m.group("total"))
                                    parent_rel = path.parent.relative_to(root).as_posix()
                                    group_key = f"{parent_rel}/{prefix}" if parent_rel != "." else prefix
                                    rec["shard_index"] = idx
                                    rec["shard_total"] = tot
                                    rec["shard_dir"] = parent_rel
                                    grp = shard_groups.setdefault(
                                        group_key,
                                        {"prefix": prefix, "dir": parent_rel, "total": tot, "found": []},
                                    )
                                    if grp["total"] != tot:
                                        raise ModelImportError(
                                            f"inconsistent shard total for {group_key!r}: {grp['total']} vs {tot}"
                                        )
                                    grp["found"].append(idx)
                                gguf_files.append(rec)
                        elif companion_kind(lower_name) and lower_name.endswith((".bin", ".json", ".bf16")):
                            total_bytes += size
                            companion_files.append(_record({"kind": companion_kind(lower_name)}))
                        elif lower_name.endswith(".dfly2"):
                            total_bytes += size
                            companion_files.append(_record({"kind": "drafter", "gguf_magic": _has_gguf_magic(path)}))
                        elif lower_name.endswith(".fitq.json"):
                            # A13: Keep metadata descriptors strictly out of runnable fitq_files weight candidates!
                            total_bytes += size
                            companion_files.append(_record({"kind": "fitq_metadata"}))
                        elif lower_name.endswith(".fitq") or lower_name.endswith(".fitq.bin"):
                            total_bytes += size
                            fitq_files.append(_record())
                        elif lower_name.endswith(".safetensors"):
                            total_bytes += size
                            safetensors_files.append(_record())
                        elif (
                            lower_name in _COMPANION_FILENAMES
                            or lower_name.endswith(".jinja")
                            or lower_name.endswith(".mmproj")
                        ):
                            total_bytes += size
                            companion_files.append(_record())
            except (DownloadCancelledError, ModelImportError):
                raise
            except OSError as exc:
                raise ModelImportError(f"failed to scan model directory {cur_dir}: {exc}") from exc

        _check_import_cancel()
        gguf_files.sort(key=lambda r: str(r["path"]))
        fitq_files.sort(key=lambda r: str(r["path"]))
        safetensors_files.sort(key=lambda r: str(r["path"]))
        companion_files.sort(key=lambda r: str(r["path"]))
        for grp in shard_groups.values():
            grp["found"].sort()
        shard_groups = {k: shard_groups[k] for k in sorted(shard_groups)}

        if not gguf_files and not fitq_files and not safetensors_files:
            raise ModelImportError(
                f"no GGUF, FITQ, or safetensors model files found under {root}"
            )

        formats_found: List[str] = []
        if gguf_files:
            formats_found.append("gguf")
        if fitq_files:
            formats_found.append("fitq")
        if safetensors_files:
            formats_found.append("safetensors")
        fmt = formats_found[0] if len(formats_found) == 1 else "mixed"

        # A13 / N11 / R5-2: Resolve verified model identity and canonical family BEFORE family-dependent
        # shard completeness checks (e.g. two-part Hy4.1 + Engram pairing when --model is omitted)!
        from .. import registry as _reg

        model_identity: Dict[str, Any] = {"format": fmt}
        format_identities: List[Tuple[str, Dict[str, Any], str]] = []
        if gguf_files:
            discovered_gguf_paths = [root / str(rec["path"]) for rec in gguf_files]
            hdr_meta = _reg.inspect_gguf_files_identity(discovered_gguf_paths)
            if not isinstance(hdr_meta, Mapping) or not str(hdr_meta.get("general.architecture") or "").strip():
                raise ModelImportError(
                    f"refusing direct import of GGUF directory {root}: missing or inconsistent verified GGUF identity"
                )
            gguf_ident: Dict[str, Any] = {
                "format": "gguf",
                "architecture": str(hdr_meta["general.architecture"]),
                "source": "gguf_header",
            }
            for key, value in hdr_meta.items():
                if key.rsplit(".", 1)[-1] in (
                    "block_count", "embedding_length", "loop_count", "num_loops", "n_loops", "expert_count", "name",
                    "nextn_predict_layers", "has_blk45_nextn",
                ):
                    gguf_ident[key] = value
            try:
                fam_g = _reg.validate_model_variant(metadata=hdr_meta, require_positive_evidence=True)
            except Exception as exc:
                raise ModelImportError(f"GGUF model identity failed validation for {root}: {exc}") from exc
            for rec in gguf_files:
                if rec.get("shard_index", 1) == 1:
                    meta = hdr_meta if len(gguf_files) == 1 else None
                    rec["quant_id"] = detect_quant(root / rec["path"], fam_g, meta)
            format_identities.append(("gguf", gguf_ident, fam_g))

        if fitq_files:
            discovered_fitq_paths = [root / str(rec["path"]) for rec in fitq_files]
            fitq_id_meta = _reg.inspect_fitq_files_identity(discovered_fitq_paths)
            if not isinstance(fitq_id_meta, Mapping) or not str(fitq_id_meta.get("architecture") or "").strip():
                raise ModelImportError(
                    f"refusing direct import of FITQ directory {root}: missing, ambiguous, incomplete, or inconsistent verified FITQ identity"
                )
            try:
                fam_f = _reg.validate_model_variant(metadata=fitq_id_meta, require_positive_evidence=True)
            except Exception as exc:
                raise ModelImportError(f"FITQ model identity failed validation for {root}: {exc}") from exc
            format_identities.append(("fitq", dict(fitq_id_meta), fam_f))

        if safetensors_files:
            discovered_st_paths = [root / str(rec["path"]) for rec in safetensors_files]
            st_id_meta = _reg.inspect_safetensors_files_identity(discovered_st_paths)
            if not isinstance(st_id_meta, Mapping) or not str(st_id_meta.get("architecture") or "").strip():
                if _reg.declares_deepseek_exl3(root):
                    raise ModelImportError(f"incomplete or inconsistent shard inventory. {_reg.DeepSeekEXL3Error()}")
                raise ModelImportError(
                    f"refusing direct import of safetensors directory {root}: missing, metadata-only, incomplete, or inconsistent safetensors identity"
                )
            try:
                fam_s = _reg.validate_model_variant(metadata=st_id_meta, require_positive_evidence=True)
            except Exception as exc:
                raise ModelImportError(f"safetensors model identity failed validation for {root}: {exc}") from exc
            format_identities.append(("safetensors", dict(st_id_meta), fam_s))

        if not format_identities:
            raise ModelImportError(f"refusing direct import with empty runnable model identity for {root}")
        primary_fam = format_identities[0][2]
        if any(fam != primary_fam for _fk, _fi, fam in format_identities[1:]):
            raise ModelImportError(
                f"conflicting model families across weight formats in {root}: "
                + ", ".join(f"{fk}={fam}" for fk, _fi, fam in format_identities)
            )
        # A13: Merge known variant fields across ALL formats (not only comparing against the first format!),
        # rejecting conflicting values even when the first format lacks that field!
        merged_ident = _reg.merge_compatible_identities(
            [fi for _fk, fi, _fam in format_identities],
            strict_all=False,
        )
        if merged_ident is None:
            raise ModelImportError(
                f"conflicting model variant attributes across formats ({', '.join(fk for fk, _, _ in format_identities)}) in {root}"
            )
        try:
            merged_fam = _reg.validate_model_variant(metadata=merged_ident, require_positive_evidence=True)
        except Exception as exc:
            raise ModelImportError(f"merged multi-format model identity failed validation for {root}: {exc}") from exc
        if merged_fam != primary_fam:
            raise ModelImportError(
                f"merged model family {merged_fam!r} conflicts with primary family {primary_fam!r} in {root}"
            )
        model_identity.update(merged_ident)
        model_identity["format"] = fmt
        model_identity["canonical_family"] = primary_fam

        # M1: Validate an explicit catalogue --model ID against the verified file family so e.g. a Qwen file
        # cannot be stored under a NemoChonk ID on library-only first import, while preserving custom labels.
        explicit_catalog_id: Optional[str] = None
        if model_id is not None and str(model_id).strip():
            from .catalog import check_retired_model as _check_retired_cat, resolve_catalog_model as _resolve_cat_model

            req_mid_clean = str(model_id).strip()
            retired_cat = _check_retired_cat(req_mid_clean)
            if retired_cat is not None:
                raise ModelImportError(
                    f"explicit model ID {req_mid_clean!r} refers to retired model {retired_cat.display_name!r}"
                )
            try:
                explicit_cat_entry = _resolve_cat_model(req_mid_clean)
            except ValueError:
                explicit_cat_entry = None
            if explicit_cat_entry is not None:
                if explicit_cat_entry.model_id != primary_fam:
                    raise ModelImportError(
                        f"explicit model ID {req_mid_clean!r} (family {explicit_cat_entry.model_id!r}) conflicts with "
                        f"verified local model family {primary_fam!r} in {root}"
                    )
                explicit_catalog_id = explicit_cat_entry.model_id

        if require_complete_shards and shard_groups:
            # A29 / R5-2: Use ONE unified shard-group & Hy4.1 Engram pairing resolver identical across import,
            # bootstrap, reuse, and removal, informed by verified canonical_family even when --model is omitted!
            mid_low = str(model_id or "").strip().lower()
            allow_hy41_split = (
                primary_fam == "hy4"
                or mid_low in ("hy4", "hy4-flash", "hy4.1", "hy4.1-flash", "hy41")
                or mid_low.startswith("hy41-")
                or mid_low.startswith("hy4.1-")
                or (approved_revisions is not None)
            )
            # Files in other splits may still be downloading. Keep the complete
            # directory for pairing, then check only the groups the user chose.
            scoped_groups = None
            if selected is not None and primary_fam != "hy4":
                scoped_groups = {
                    (g["dir"], g["prefix"].lower(), g["total"]) for g in shard_groups.values()
                }
            checked_dirs: set[Path] = set()
            for grp in shard_groups.values():
                d_rel = str(grp.get("dir") or ".")
                d_abs = root if d_rel == "." else (root / d_rel)
                if d_abs in checked_dirs:
                    continue
                checked_dirs.add(d_abs)
                analysis = analyze_directory_shard_groups(
                    d_abs,
                    allow_hy41_engram=allow_hy41_split,
                    strict=True,
                )
                for (pref_low, tot), dgrp in analysis["groups"].items():
                    if scoped_groups is not None and (d_rel, pref_low, tot) not in scoped_groups:
                        continue
                    label = f"{d_rel}/{dgrp['prefix']}" if d_rel != "." else str(dgrp["prefix"])
                    if dgrp["duplicate_indices"]:
                        raise ModelImportError(
                            f"duplicate GGUF shard index for {label!r}: {sorted(dgrp['indices'])}"
                        )
                    if not dgrp["complete"]:
                        missing_idx = sorted(set(range(1, tot + 1)) - set(dgrp["indices"]))
                        if primary_fam == "qwen4moe" and tot >= 2 and missing_idx == [tot]:
                            raise ModelImportError(
                                f"incomplete GGUF shard set for {label!r}: missing shard(s) {missing_idx} of {tot}. "
                                f"{_QWEN4_MISSING_FINAL_SHARD_MSG}"
                            )
                        raise ModelImportError(
                            f"incomplete GGUF shard set for {label!r}: missing shard(s) {missing_idx} of {tot}"
                        )

        verified_revisions: Dict[str, str] = {}
        if approved_revisions is not None:
            verified_revisions = self.verify_approved_revisions_for_import(
                root,
                {
                    "gguf_files": gguf_files,
                    "fitq_files": fitq_files,
                    "safetensors_files": safetensors_files,
                },
                approved_revisions,
            )

        _check_import_cancel()
        base_id = _slugify_model_id(model_id or root.name)
        lib_doc_init, _ = self._load_library_doc(allow_missing=True)
        models_init = lib_doc_init["models"] if lib_doc_init is not None else {}
        resolved_id = self._resolve_stable_library_id_from_models(
            models_init,
            base_id=base_id,
            explicit_catalog_id=explicit_catalog_id,
            root=root,
            canonical_family=primary_fam,
        )
        prior_init_entry = models_init.get(resolved_id) if isinstance(models_init, Mapping) else None
        initial_expected_lib_sha: Any = (
            sha256_bytes(canonical_json_bytes(prior_init_entry))
            if prior_init_entry is not None
            else ABSENT_TOKEN
        )
        entry: Dict[str, Any] = {
            "id": resolved_id,
            "name": name or root.name,
            "path": str(root),
            "format": fmt,
            "formats": formats_found,
            "model_identity": model_identity,
            "gguf_files": gguf_files,
            "fitq_files": fitq_files,
            "safetensors_files": safetensors_files,
            "companion_files": companion_files,
            "shard_groups": list(shard_groups.values()),
            "total_bytes": total_bytes,
            "imported_at": _utc_now_iso(),
            "_staged_identities": dict(staged_identities),
            "_library_key_meta": {
                "base_id": base_id,
                "explicit_catalog_id": explicit_catalog_id,
                "canonical_family": primary_fam,
                "expected_entry_sha": initial_expected_lib_sha,
            },
        }
        if verified_revisions:
            entry["verified_revisions"] = verified_revisions
            entry["approved_revisions_checked"] = True
        if pointer_target is not None:
            entry["gguf_file_pointer"] = pointer_target

        if commit:
            return self.commit_library_entry(entry)
        return entry

    @staticmethod
    def verify_approved_revisions_for_import(
        root: Path,
        imported: Mapping[str, Any],
        approved_revisions: Mapping[str, Sequence[str]],
    ) -> Dict[str, str]:
        """Verify every expected approved shard digest and require full coverage of discovered weights (P1-08 / R6-3)."""
        from .local_gguf import is_gguf

        if not approved_revisions:
            raise ModelImportError("approved_revisions cannot be empty when supplied")
        verified_revisions: Dict[str, str] = {}
        approved_norm_keys: set[str] = set()
        for exp_rel, allowed_digests in sorted(approved_revisions.items()):
            norm_parts = _normalize_archive_member_parts(exp_rel)
            if not norm_parts:
                raise ModelImportError(f"invalid expected shard path {exp_rel!r}")
            norm_rel = "/".join(norm_parts)
            approved_norm_keys.add(norm_rel)
            target = root / norm_rel
            if not is_gguf(target):
                target = _safe_extract_member_path(root, norm_rel)
            if not target.is_file():
                raise ModelImportError(
                    f"missing required approved shard {exp_rel!r} in {root}"
                )
            try:
                matched_sha = verify_sha256_any(target, list(allowed_digests))
            except (HashMismatchError, ValueError) as exc:
                raise ModelImportError(f"approved shard verification failed for {exp_rel!r}: {exc}") from exc
            verified_revisions[norm_rel] = matched_sha
        discovered_weights = {
            str(rec["path"])
            for fk in ("gguf_files", "fitq_files", "safetensors_files")
            for rec in (imported.get(fk) if isinstance(imported.get(fk), list) else ())
            if isinstance(rec, Mapping) and rec.get("path")
        }
        uncovered = sorted(discovered_weights - approved_norm_keys)
        if uncovered:
            raise ModelImportError(
                f"discovered weight file(s) not covered by approved_revisions: {', '.join(uncovered[:5])}"
            )
        return verified_revisions

    def commit_library_entry(self, entry: Mapping[str, Any]) -> Dict[str, Any]:
        """Atomically persist a previously validated model import entry into ``library.json`` under shared lock (A01 / R7-1)."""
        resolved_id = str(entry.get("id") or "").strip()
        if not resolved_id:
            raise ModelImportError("library entry missing 'id'")
        key_meta = entry.get("_library_key_meta") if isinstance(entry.get("_library_key_meta"), Mapping) else None
        with self._locked():
            self._reconcile_pending_commit_locked()
            clean_entry = self._verify_staged_import_identities_locked(entry)
            loaded_lib, _ = self._load_library_doc(allow_missing=True)
            library: Dict[str, Any] = loaded_lib if loaded_lib is not None else {"schema": LIBRARY_SCHEMA_VERSION, "models": {}}

            root_p = Path(str(clean_entry.get("path") or ""))
            root_res_str = str(root_p.resolve())
            canon_fam = str(
                (key_meta.get("canonical_family") if key_meta else "")
                or ((clean_entry.get("model_identity") or {}).get("canonical_family") if isinstance(clean_entry.get("model_identity"), Mapping) else "")
                or ""
            ).strip().lower()
            base_id = str((key_meta.get("base_id") if key_meta else "") or resolved_id).strip() or resolved_id
            exp_cat_id = (
                str(key_meta.get("explicit_catalog_id")).strip()
                if (key_meta and key_meta.get("explicit_catalog_id"))
                else None
            )
            final_id = self._resolve_stable_library_id_from_models(
                library["models"],
                base_id=base_id,
                explicit_catalog_id=exp_cat_id,
                root=root_p,
                canonical_family=canon_fam,
            )
            if final_id in library["models"] and not self._library_entry_matches_target(
                library["models"][final_id],
                root_res_str=root_res_str,
                canonical_family=canon_fam,
                explicit_catalog_id=exp_cat_id,
            ):
                raise ModelImportError(
                    f"refusing to overwrite unrelated library entry {final_id!r} for a different model root or family"
                )
            existing_final = library["models"].get(final_id)
            if isinstance(existing_final, Mapping):
                self._reconcile_flagged_library_entry_locked(
                    existing_final,
                    clean_entry,
                    root_p=root_p,
                    lib_id=final_id,
                )

            clean_entry["id"] = final_id
            library["schema"] = LIBRARY_SCHEMA_VERSION
            library["updated_at"] = _utc_now_iso()
            library["models"][final_id] = dict(clean_entry)

            self.data_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(self.library_path, library)
        return dict(clean_entry)

    def _resolve_artifact_source(
        self,
        artifact_paths: Union[Mapping[Any, Union[str, os.PathLike[str]]], str, os.PathLike[str]],
        *,
        kind: str,
        item_id: str,
        version: str,
        sha256_hex: str,
        entry: Mapping[str, Any],
    ) -> Path:
        if isinstance(artifact_paths, (str, os.PathLike)):
            base_dir = Path(artifact_paths)
            fname = _entry_filename(entry, f"{item_id}-{version}.zip")
            for candidate in (
                base_dir / fname,
                base_dir / f"{sha256_hex}.zip",
                base_dir / kind / item_id / version / fname,
            ):
                if candidate.is_file():
                    return candidate
            raise BundleError(f"artifact file not found in {base_dir} for {kind}:{item_id}:{version}")

        lookup_keys: List[Any] = [
            (kind, item_id, version),
            f"{kind}:{item_id}:{version}",
            sha256_hex,
        ]
        if kind == "core":
            lookup_keys.extend([
                ("core", version),
                f"core:{version}",
            ])
        for key in lookup_keys:
            if key in artifact_paths:
                p = Path(artifact_paths[key])
                if not p.is_file():
                    raise BundleError(f"artifact path does not exist: {p}")
                return p
        raise BundleError(f"no artifact source provided for {kind}:{item_id}:{version}")

    def create_bundle(
        self,
        out_zip: Union[str, os.PathLike[str]],
        index_obj: Mapping[str, Any],
        artifact_paths: Union[Mapping[Any, Union[str, os.PathLike[str]]], str, os.PathLike[str]],
        *,
        public_key: Optional[PublicKeyInput] = None,
        core_versions: Optional[Sequence[str]] = None,
        pack_versions: Optional[Mapping[str, Sequence[str]]] = None,
        module_versions: Optional[Mapping[str, Sequence[str]]] = None,
        include_app: bool = False,
    ) -> Path:
        """Create an offline bundle zip (``maya bundle``) with signed ``index.json`` and verified artifacts.

        Always verifies the signed index (defaulting to pinned production keys if
        no key override was passed), resolves exact signed compatible release sets
        without silent fallbacks, and verifies requested == archived sets (P0-05/P0-07).
        """
        key = public_key if public_key is not None else (
            self.public_key if self.public_key is not None else _repo_id.get_trusted_public_keys()
        )
        self.verify_index(index_obj, public_key=key)

        # I01 / N23: Acquire a shared reader lease protecting stage archives through the last archive read:
        # - Stage root with .current-generation -> resolve ONCE and lock .generations/.leases/<gen>.lock
        # - Direct generation path (<stage>/.generations/<gen>) -> lock .generations/.leases/<gen>.lock
        # - Legacy flat stage (no .current-generation) -> lock .<stage>.flat-read.lock against first conversion
        # Readers open pre-existing locks O_RDONLY (supporting read-only volumes/accounts) and skip lock creation
        # ONLY on confirmed immutable/read-only-filesystem stages (NEVER merely on EACCES over a publisher-writable stage).
        # Every acquired lease fd is wrapped immediately in try/finally before any path recheck (N28).
        _stage_lease_fd = -1

        if os.name == "nt":
            import ctypes as _ct
            import msvcrt as _ms
            from ctypes import wintypes as _wt

            class _OV(_ct.Structure):
                _fields_ = [
                    ("Internal", _ct.c_void_p), ("InternalHigh", _ct.c_void_p),
                    ("Offset", _wt.DWORD), ("OffsetHigh", _wt.DWORD),
                    ("hEvent", _wt.HANDLE),
                ]

        def _unlock_and_close_stage_fd(tfd: int) -> None:
            if tfd < 0:
                return
            try:
                if os.name == "nt":
                    _k32 = _ct.WinDLL("kernel32", use_last_error=True)
                    _k32.UnlockFileEx.argtypes = [_wt.HANDLE, _wt.DWORD, _wt.DWORD, _wt.DWORD, _ct.POINTER(_OV)]
                    _k32.UnlockFileEx.restype = _wt.BOOL
                    _ov = _OV()
                    _k32.UnlockFileEx(_ms.get_osfhandle(tfd), 0, 1, 0, _ct.byref(_ov))
                else:
                    import fcntl as _fc

                    _fc.flock(tfd, _fc.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(tfd)
            except OSError:
                pass

        def _release_stage_lease() -> None:
            nonlocal _stage_lease_fd
            if _stage_lease_fd >= 0:
                _unlock_and_close_stage_fd(_stage_lease_fd)
                _stage_lease_fd = -1

        try:
            if isinstance(artifact_paths, (str, os.PathLike)):
                import errno as _b_errno

                _ap_base = Path(artifact_paths)
                _safe_gen_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

                def _dir_is_confirmed_immutable(dp: Path) -> bool:
                    try:
                        st = os.lstat(str(dp))
                    except OSError:
                        return False
                    if os.name == "nt":
                        return False
                    if hasattr(os, "statvfs"):
                        try:
                            vfs = os.statvfs(str(dp))
                            if bool(vfs.f_flag & getattr(os, "ST_RDONLY", 1)):
                                return True
                        except OSError:
                            pass
                    return (st.st_mode & 0o222) == 0

                def _acquire_shared_lock_ro_first(
                    lpath: Path,
                    ro_dirs: Sequence[Path],
                    *,
                    chmod_parent: bool = False,
                ) -> Tuple[int, bool]:
                    pdir = lpath.parent
                    try:
                        if pdir.is_symlink():
                            raise BundleError(f"invalid symlinked .leases directory: {pdir}")
                    except OSError as exc:
                        raise BundleError(f"unable to inspect lease directory {pdir}: {exc}") from exc
                    ro_fl = os.O_RDONLY | getattr(os, "O_BINARY", 0)
                    rw_fl = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
                    if hasattr(os, "O_NOFOLLOW"):
                        ro_fl |= os.O_NOFOLLOW
                        rw_fl |= os.O_NOFOLLOW
                    for _att in range(16):
                        try:
                            if lpath.is_symlink():
                                raise BundleError(f"invalid symlinked generation lease lock: {lpath}")
                        except OSError as exc:
                            raise BundleError(f"unable to inspect generation lease lock {lpath}: {exc}") from exc
                        _fd = -1
                        opened_ro = False
                        try:
                            _fd = os.open(str(lpath), ro_fl)
                            opened_ro = True
                        except FileNotFoundError:
                            _fd = -1
                        except OSError as exc:
                            raise BundleError(f"unable to open generation lease lock {lpath} read-only: {exc}") from exc
                        if _fd < 0:
                            try:
                                if not pdir.exists():
                                    pdir.mkdir(parents=True, exist_ok=True)
                                    if chmod_parent and os.name != "nt":
                                        with suppress(OSError):
                                            os.chmod(str(pdir), 0o755)
                                _fd = os.open(str(lpath), rw_fl, 0o644)
                                if os.name != "nt":
                                    with suppress(OSError):
                                        os.fchmod(_fd, 0o644)
                            except OSError as exc:
                                eno = getattr(exc, "errno", None)
                                if eno in (_b_errno.EROFS, _b_errno.EACCES, _b_errno.EPERM):
                                    check_dirs = list(ro_dirs)
                                    try:
                                        if pdir.exists() and pdir not in check_dirs:
                                            check_dirs.append(pdir)
                                    except OSError:
                                        pass
                                    if eno == _b_errno.EROFS or (
                                        bool(check_dirs) and all(_dir_is_confirmed_immutable(d) for d in check_dirs)
                                    ):
                                        return -1, True
                                raise BundleError(f"unable to create generation lease lock {lpath}: {exc}") from exc
                        try:
                            def _do_sh_lock(tfd: int) -> None:
                                if os.name == "nt":
                                    _k32 = _ct.WinDLL("kernel32", use_last_error=True)
                                    _k32.LockFileEx.argtypes = [_wt.HANDLE, _wt.DWORD, _wt.DWORD, _wt.DWORD, _wt.DWORD, _ct.POINTER(_OV)]
                                    _k32.LockFileEx.restype = _wt.BOOL
                                    _ov = _OV()
                                    if not _k32.LockFileEx(_ms.get_osfhandle(tfd), 0, 0, 1, 0, _ct.byref(_ov)):
                                        raise _ct.WinError(_ct.get_last_error())
                                else:
                                    import fcntl as _fc

                                    _fc.flock(tfd, _fc.LOCK_SH)

                            try:
                                _do_sh_lock(_fd)
                            except OSError as exc:
                                if opened_ro and getattr(exc, "errno", None) in (_b_errno.EBADF, _b_errno.EACCES, _b_errno.EINVAL):
                                    os.close(_fd)
                                    _fd = -1
                                    try:
                                        _fd = os.open(str(lpath), rw_fl, 0o644)
                                        _do_sh_lock(_fd)
                                    except OSError as rw_exc:
                                        raise BundleError(f"unable to lock generation lease {lpath}: {rw_exc}") from rw_exc
                                else:
                                    raise BundleError(f"unable to lock generation lease {lpath}: {exc}") from exc
                            _fst = os.fstat(_fd)
                            _pst = os.lstat(str(lpath))
                            if (int(_fst.st_dev), int(_fst.st_ino)) == (int(_pst.st_dev), int(_pst.st_ino)):
                                return _fd, False
                        except BaseException:
                            if _fd >= 0:
                                _unlock_and_close_stage_fd(_fd)
                            raise
                        _unlock_and_close_stage_fd(_fd)
                    raise BundleError(f"failed to stabilize generation reader lease lock {lpath}")

                _cur_ref = _ap_base / ".current-generation"
                if _cur_ref.is_symlink():
                    raise BundleError(f"invalid symlinked .current-generation in {_ap_base}")
                if (
                    not _cur_ref.exists()
                    and _ap_base.parent.name == ".generations"
                    and not _ap_base.parent.is_symlink()
                    and _safe_gen_re.match(_ap_base.name)
                ):
                    # Direct generation path (<stage>/.generations/<gen>): hold shared reader lease!
                    _lpath = _ap_base.parent / ".leases" / f"{_ap_base.name}.lock"
                    _fd, _ro_skip = _acquire_shared_lock_ro_first(
                        _lpath,
                        (_ap_base.parent, _ap_base.parent.parent),
                        chmod_parent=True,
                    )
                    try:
                        if _ap_base.is_symlink() or not _ap_base.is_dir():
                            raise BundleError(f"generation directory disappeared while acquiring lease: {_ap_base}")
                        _stage_lease_fd = _fd
                        _fd = -1
                    finally:
                        if _fd >= 0:
                            _unlock_and_close_stage_fd(_fd)
                else:
                    for _attempt in range(16):
                        if _cur_ref.is_symlink():
                            raise BundleError(f"invalid symlinked .current-generation in {_ap_base}")
                        if _cur_ref.is_file():
                            try:
                                _ref_doc = strict_json_loads(_cur_ref.read_bytes())
                            except Exception as exc:
                                raise BundleError(f"malformed .current-generation in {_ap_base}: {exc}") from exc
                            _rel_dir = _ref_doc.get("dir") if isinstance(_ref_doc, Mapping) else None
                            if (
                                not isinstance(_rel_dir, str)
                                or not _rel_dir.startswith(".generations/")
                                or "/" in _rel_dir[len(".generations/"):]
                                or "\\" in _rel_dir[len(".generations/"):]
                                or not _safe_gen_re.match(_rel_dir[len(".generations/"):])
                            ):
                                raise BundleError(f"invalid generation directory in {_cur_ref}: {_rel_dir!r}")
                            _gens_root = _ap_base / ".generations"
                            _gen_name = _rel_dir[len(".generations/"):]
                            _gen_dir = _gens_root / _gen_name
                            if _gens_root.is_symlink() or _gen_dir.is_symlink() or not _gen_dir.is_dir():
                                raise BundleError(f"referenced generation directory missing or symlinked: {_gen_dir}")
                            if _gen_dir.resolve().parent != _gens_root.resolve():
                                raise BundleError(f"referenced generation escapes .generations: {_gen_dir}")
                            _lpath = _gens_root / ".leases" / f"{_gen_name}.lock"
                            _fd, _ro_skip = _acquire_shared_lock_ro_first(
                                _lpath,
                                (_ap_base, _gens_root),
                                chmod_parent=True,
                            )
                            try:
                                if _gen_dir.is_dir() and not _gen_dir.is_symlink() and (_gen_dir / "index.json").is_file():
                                    _stage_lease_fd = _fd
                                    _fd = -1
                                    artifact_paths = _gen_dir
                                    break
                            finally:
                                if _fd >= 0:
                                    _unlock_and_close_stage_fd(_fd)
                        elif _ap_base.is_dir() and not _ap_base.is_symlink() and (_ap_base / "index.json").is_file():
                            # Legacy flat stage (no .current-generation yet): protect against first conversion!
                            _flat_lp = _ap_base.parent / f".{_ap_base.name}.flat-read.lock"
                            _fd, _ro_skip = _acquire_shared_lock_ro_first(
                                _flat_lp,
                                (_ap_base, _ap_base.parent),
                                chmod_parent=False,
                            )
                            try:
                                if _cur_ref.exists():
                                    continue
                                _stage_lease_fd = _fd
                                _fd = -1
                                break
                            finally:
                                if _fd >= 0:
                                    _unlock_and_close_stage_fd(_fd)
                        else:
                            break
                    else:
                        raise BundleError(f"failed to acquire stable generation reader lease for {_ap_base}")

            return self._create_bundle_locked_sources(
                out_zip=out_zip,
                index_obj=index_obj,
                artifact_paths=artifact_paths,
                core_versions=core_versions,
                pack_versions=pack_versions,
                module_versions=module_versions,
                include_app=include_app,
            )
        finally:
            _release_stage_lease()

    def _resolve_bundle_contents(
        self, index: Mapping[str, Any], *, version: Optional[str], packs: Optional[Sequence[str]],
        modules: Optional[Sequence[str]], include_app: bool,
    ) -> Dict[str, Any]:
        """Validate each CUDA alternative as its own signed, installable release set."""
        pair = {"cuda12", "cuda13"}
        primary = packs
        if packs is not None and pair.issubset(packs):
            primary = list(packs)
            primary.remove("cuda12")
        resolved = _ri.resolve_release_set(
            index, version=version, packs=primary, modules=modules,
            include_app=include_app, production=self.production,
        )
        version = resolved["version"]
        candidates = index["releases"][version]["packs"] if packs is None else packs
        if pair.issubset(candidates):
            other = next(iter(pair.difference(resolved["packs"])))
            alternate = _ri.resolve_release_set(
                index, version=version, packs=[other], modules=modules,
                include_app=include_app, production=self.production,
            )
            resolved["packs"].update(alternate["packs"])
        return resolved

    def _create_bundle_locked_sources(
        self,
        *,
        out_zip: Union[str, os.PathLike[str]],
        index_obj: Mapping[str, Any],
        artifact_paths: Union[str, os.PathLike[str], Mapping[Tuple[str, str, str], Union[str, os.PathLike[str]]]],
        core_versions: Optional[Sequence[str]],
        pack_versions: Optional[Mapping[str, Sequence[str]]],
        module_versions: Optional[Mapping[str, Sequence[str]]],
        include_app: bool,
    ) -> Path:
        selected_items: List[Tuple[str, str, str, Mapping[str, Any]]] = []
        is_v2_release = (
            self.production
            or index_obj.get("schema") == _ri.RELEASE_INDEX_SCHEMA_VERSION
        ) and isinstance(index_obj.get("releases"), Mapping) and bool(index_obj.get("releases"))

        if is_v2_release:
            # Strict signed compatible release resolution (no independent latest/sorted fallbacks).
            if core_versions is not None:
                c_list = list(core_versions)
                if len(c_list) != 1:
                    raise BundleError(
                        f"production v2 bundle requires exactly one core release version, got {len(c_list)}"
                    )
                req_ver: Optional[str] = c_list[0]
            else:
                req_ver = None

            req_packs: Optional[List[str]] = None
            pinned_pack_vers: Dict[str, List[str]] = {}
            if pack_versions is not None:
                req_packs = []
                for bid, pvers in pack_versions.items():
                    pv_list = [str(pv) for pv in pvers if str(pv).strip()]
                    if pv_list:
                        pinned_pack_vers[bid] = pv_list
                    if pv_list and req_ver and any(pv != req_ver for pv in pv_list):
                        raise BundleError(f"pack {bid!r} pinned version conflicts with release {req_ver!r}")
                    req_packs.append(bid)

            req_mods: Optional[List[str]] = None
            if module_versions is not None:
                req_mods = []
                for mid, mvers in module_versions.items():
                    if not mvers:
                        req_mods.append(mid)
                    elif len(mvers) == 1:
                        req_mods.append(f"{mid}@{mvers[0]}")
                    else:
                        raise BundleError(f"duplicate versions requested for module {mid!r}: {list(mvers)}")

            try:
                resolved = self._resolve_bundle_contents(
                    index_obj,
                    version=req_ver,
                    packs=req_packs,
                    modules=req_mods,
                    include_app=include_app,
                )
            except _ri.ReleaseIndexError as exc:
                raise BundleError(str(exc)) from exc

            c_ver, c_entry = resolved["core"]
            for bid, pv_list in pinned_pack_vers.items():
                if any(pv != c_ver for pv in pv_list):
                    raise BundleError(f"pack {bid!r} pinned version {pv_list!r} conflicts with resolved release {c_ver!r}")
            selected_items.append(("core", "core", c_ver, c_entry))
            for bid, (p_ver, p_entry) in sorted(resolved["packs"].items()):
                selected_items.append(("pack", bid, p_ver, p_entry))
            for mid, (m_ver, m_entry) in sorted(resolved["modules"].items()):
                selected_items.append(("module", mid, m_ver, m_entry))
            if resolved.get("app") is not None:
                a_ver, a_entry = resolved["app"]
                selected_items.append(("app", "app", a_ver, a_entry))
        else:
            selected_core_ver: Optional[str] = None
            core_section = index_obj.get("core")
            if isinstance(core_section, Mapping):
                if core_versions is not None:
                    c_vers = list(core_versions)
                else:
                    c_vers = [k for k, v in core_section.items() if k != "latest" and isinstance(v, Mapping)]
                for ver in c_vers:
                    v_clean, entry = self._select_version_entry(core_section, ver, label="core")
                    selected_items.append(("core", "core", v_clean, entry))
                    selected_core_ver = v_clean

            packs_section = index_obj.get("packs")
            if isinstance(packs_section, Mapping):
                if pack_versions is not None:
                    pack_iter: Iterable[Tuple[str, Sequence[str]]] = pack_versions.items()
                else:
                    pack_iter = [
                        (
                            bid,
                            [selected_core_ver]
                            if (selected_core_ver and selected_core_ver in vers)
                            else [k for k, v in vers.items() if k != "latest" and isinstance(v, Mapping)],
                        )
                        for bid, vers in packs_section.items()
                        if isinstance(vers, Mapping)
                    ]
                for bid, pvers in pack_iter:
                    if not _ri.is_allowed_backend_id(bid):
                        raise BundleError(f"unsupported backend pack {bid!r}")
                    if bid not in packs_section or not isinstance(packs_section[bid], Mapping):
                        raise BundleError(f"pack {bid!r} not found in index.json")
                    eff_pvers = list(pvers)
                    if not eff_pvers:
                        v_res, entry = self._select_version_entry(
                            packs_section[bid],
                            selected_core_ver if (selected_core_ver and selected_core_ver in packs_section[bid]) else None,
                            label=f"pack {bid}",
                        )
                        selected_items.append(("pack", bid, v_res, entry))
                    else:
                        for pver in eff_pvers:
                            v_clean, entry = self._select_version_entry(packs_section[bid], pver, label=f"pack {bid}")
                            selected_items.append(("pack", bid, v_clean, entry))

            requested_mod_ids: List[str] = []
            modules_section = index_obj.get("modules")
            if module_versions is not None:
                if not isinstance(modules_section, Mapping):
                    raise BundleError("index.json is missing 'modules' section for requested modules")
                mod_iter: Iterable[Tuple[str, Sequence[str]]] = module_versions.items()
                requested_mod_ids = [_validate_module_id(m) for m in module_versions.keys()]
            elif isinstance(modules_section, Mapping):
                mod_iter = [
                    (
                        mid,
                        [k for k, v in vers.items() if k != "latest" and isinstance(v, Mapping)],
                    )
                    for mid, vers in modules_section.items()
                    if isinstance(vers, Mapping)
                ]
            else:
                mod_iter = []

            archived_mod_ids: set[str] = set()
            if isinstance(modules_section, Mapping):
                for mid, vers in mod_iter:
                    mid_clean = _validate_module_id(mid)
                    if mid_clean not in modules_section or not isinstance(modules_section[mid_clean], Mapping):
                        raise BundleError(f"module {mid_clean!r} not found in index.json")
                    eff_vers = list(vers)
                    if not eff_vers:
                        compat_ver = (
                            selected_core_ver
                            if (selected_core_ver and selected_core_ver in modules_section[mid_clean])
                            else None
                        )
                        v_clean, entry = self._select_version_entry(
                            modules_section[mid_clean], compat_ver, label=f"module {mid_clean}"
                        )
                        selected_items.append(("module", mid_clean, v_clean, entry))
                        archived_mod_ids.add(mid_clean)
                    else:
                        for ver in eff_vers:
                            v_clean, entry = self._select_version_entry(
                                modules_section[mid_clean], ver, label=f"module {mid_clean}"
                            )
                            selected_items.append(("module", mid_clean, v_clean, entry))
                            archived_mod_ids.add(mid_clean)

            if requested_mod_ids:
                missing_req = [m for m in requested_mod_ids if m not in archived_mod_ids]
                if missing_req:
                    raise BundleError(
                        f"requested module(s) missing from bundle archive: {', '.join(missing_req)}"
                    )

        if not selected_items:
            raise BundleError("bundle has no core, pack, or module artifacts selected")

        out_path = Path(out_zip)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_zip = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}")

        bundle_entries: List[Dict[str, Any]] = []
        try:
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("index.json", canonical_json_bytes(dict(index_obj)))

                for kind, item_id, ver, entry in selected_items:
                    expected_sha = normalize_sha256(str(entry.get("sha256", "")))
                    src_path = self._resolve_artifact_source(
                        artifact_paths,
                        kind=kind,
                        item_id=item_id,
                        version=ver,
                        sha256_hex=expected_sha,
                        entry=entry,
                    )
                    verified_sha = verify_sha256_file(src_path, expected_sha)
                    fname = _entry_filename(entry, src_path.name)
                    arcname = f"artifacts/{kind}/{item_id}/{ver}/{fname}"
                    zf.write(src_path, arcname=arcname)
                    bundle_entries.append(dict(
                        kind=kind, id=item_id, version=ver,
                        sha256=verified_sha, arcname=arcname, size=src_path.stat().st_size,
                    ))

                bundle_manifest = {
                    "schema": BUNDLE_SCHEMA_VERSION,
                    "created_at": _utc_now_iso(),
                    "artifacts": bundle_entries,
                }
                zf.writestr(
                    "bundle_manifest.json",
                    json.dumps(bundle_manifest, indent=2, sort_keys=True).encode("utf-8"),
                )

            os.replace(tmp_zip, out_path)
        except BaseException:
            try:
                tmp_zip.unlink()
            except OSError:
                pass
            raise

        return out_path

    def verify_bundle(
        self,
        bundle_zip: Union[str, os.PathLike[str]],
        *,
        public_key: Optional[PublicKeyInput] = None,
        core_version: Optional[str] = None,
        packs: Optional[Sequence[str]] = None,
        modules: Optional[Sequence[str]] = None,
        include_app: bool = False,
    ) -> Dict[str, Any]:
        """Verify an offline signed bundle without modifying installation state via the SINGLE shared manifest verifier (A16 / L1 P2-01 / P0-05 / N19).

        Delegates directly to ``inspect_bundle_release_plan(..., verify_member_digests=True, verify_all_archived=True)``
        so ``verify_bundle``, ``inspect_bundle_release_plan``, and ``install_from_bundle`` enforce the exact same
        top-level key allowlist, known artifact kinds, row-digest checks, whole-bundle ZIP member-set equality,
        and cryptographic verification of EVERY archived member (including all older versions in legacy multi-version bundles).
        """
        plan = self.inspect_bundle_release_plan(
            bundle_zip,
            public_key=public_key,
            core_version=core_version,
            packs=packs,
            modules=modules,
            include_app=include_app,
            verify_member_digests=True,
            verify_all_archived=True,
            select_for_host=False,
        )
        all_members = plan.get("all_archived_members") or plan.get("members") or {}
        return {
            "ok": True,
            "version": str(plan.get("version") or ""),
            "platform": (plan.get("index") or {}).get("platform") if isinstance(plan.get("index"), Mapping) else None,
            "artifacts": [
                (str(m["kind"]), str(m["id"]), str(m["version"]))
                for m in all_members.values()
                if isinstance(m, Mapping)
            ],
        }

    def _resolve_bundle_manifest_selection(
        self,
        zf: zipfile.ZipFile,
        infos: Sequence[zipfile.ZipInfo],
        info_by_name: Mapping[str, zipfile.ZipInfo],
        *,
        public_key: Optional[PublicKeyInput] = None,
        core_version: Optional[str] = None,
        packs: Optional[Sequence[str]] = None,
        preferred_pack: Optional[str] = None,
        select_for_host: bool = True,
        modules: Optional[Sequence[str]] = None,
        required_modules: Optional[Sequence[str]] = None,
        include_app: bool = False,
    ) -> Dict[str, Any]:
        """Single unified manifest and member-selection routine shared by BOTH inspection and installation (A16 / L1 P2-01).

        Authenticates ``index.json`` before touching any artifact, resolves the exact signed release set,
        and ALWAYS enforces exact equality among selected manifest keys, archived manifest entries
        (rejecting extra unselected manifest keys even with no extra ZIP member!), and ZIP file members.
        """
        if "index.json" not in info_by_name:
            raise BundleError("offline bundle is missing index.json")
        if "bundle_manifest.json" not in info_by_name:
            raise BundleError("offline bundle is missing bundle_manifest.json")

        idx_info = info_by_name["index.json"]
        bm_info = info_by_name["bundle_manifest.json"]
        if idx_info.file_size > MANIFEST_MAX_BYTES or bm_info.file_size > MANIFEST_MAX_BYTES:
            raise BundleError("offline bundle metadata exceeds maximum allowed size")

        try:
            with zf.open(idx_info, "r") as fh:
                idx_raw = fh.read(MANIFEST_MAX_BYTES + 1)
            if len(idx_raw) > MANIFEST_MAX_BYTES:
                raise BundleError("offline bundle index.json exceeds maximum allowed size")
            index_obj = _strict_json_loads(idx_raw)

            with zf.open(bm_info, "r") as fh:
                bm_raw = fh.read(MANIFEST_MAX_BYTES + 1)
            if len(bm_raw) > MANIFEST_MAX_BYTES:
                raise BundleError("offline bundle bundle_manifest.json exceeds maximum allowed size")
            bundle_manifest = _strict_json_loads(bm_raw)
        except BundleError:
            raise
        except (UnicodeDecodeError, ValueError) as exc:
            raise BundleError(f"corrupt JSON in offline bundle: {exc}") from exc

        verified_index = self.verify_index(index_obj, public_key=public_key)
        if not isinstance(bundle_manifest, Mapping):
            raise BundleError("bundle_manifest.json must be a JSON object")
        _allowed_bm_top_keys = {"schema", "created_at", "index_sha256", "artifacts"}
        extra_bm_top = sorted(set(bundle_manifest.keys()) - _allowed_bm_top_keys)
        if extra_bm_top:
            raise BundleError(f"bundle_manifest.json contains unexpected top-level key(s): {extra_bm_top!r}")
        artifacts_list = bundle_manifest.get("artifacts")
        if not isinstance(artifacts_list, list) or not artifacts_list:
            raise BundleError("bundle_manifest.json has no artifacts")

        archived_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for a in artifacts_list:
            if not isinstance(a, dict):
                raise BundleError("malformed artifact entry in bundle_manifest.json")
            k = str(a.get("kind") or "")
            aid = str(a.get("id") or "")
            aver = str(a.get("version") or "")
            if not k or not aid or not aver:
                raise BundleError(f"incomplete artifact metadata in bundle_manifest.json: {a!r}")
            if k not in ("core", "pack", "module", "app"):
                raise BundleError(f"unsupported artifact kind {k!r} in bundle_manifest.json")
            key_t = (k, aid, aver)
            if key_t in archived_map:
                raise BundleError(f"duplicate artifact in bundle_manifest.json: {key_t!r}")
            archived_map[key_t] = a

        # N19: Validate EVERY archived manifest row (known kind, index membership, unique arcname, row digest)
        # AND enforce exact whole-ZIP member-set equality BEFORE selecting what to install (for BOTH legacy and v2!).
        all_archived_items: List[Tuple[str, str, str, Dict[str, Any], Mapping[str, Any]]] = []
        seen_archived_arcnames: set[str] = set()
        for (k_row, aid_row, aver_row), art_row in archived_map.items():
            arc_row = art_row.get("arcname")
            if not isinstance(arc_row, str) or not arc_row or arc_row not in info_by_name:
                raise BundleError(f"bundle artifact missing from zip: {arc_row!r}")
            if arc_row in ("index.json", "bundle_manifest.json") or arc_row in seen_archived_arcnames:
                raise BundleError(f"duplicate or reserved artifact arcname in bundle_manifest.json: {arc_row!r}")
            seen_archived_arcnames.add(arc_row)
            ver_clean = _validate_version(aver_row)
            if k_row == "core":
                sec_c = verified_index.get("core")
                if not isinstance(sec_c, Mapping):
                    raise BundleError("signed index.json missing 'core' section")
                _, idx_ent_row = self._select_version_entry(sec_c, ver_clean, label="core")
            elif k_row == "pack":
                if not _ri.is_allowed_backend_id(aid_row):
                    raise BundleError(f"bundle contains unsupported backend pack {aid_row!r}")
                sec_p = verified_index.get("packs")
                if not isinstance(sec_p, Mapping) or aid_row not in sec_p:
                    raise BundleError(f"signed index.json missing pack {aid_row!r}")
                _, idx_ent_row = self._select_version_entry(sec_p[aid_row], ver_clean, label=f"pack {aid_row}")
            elif k_row == "module":
                mid_clean = _validate_module_id(aid_row)
                sec_m = verified_index.get("modules")
                if not isinstance(sec_m, Mapping) or mid_clean not in sec_m:
                    raise BundleError(f"signed index.json missing module {mid_clean!r}")
                _, idx_ent_row = self._select_version_entry(sec_m[mid_clean], ver_clean, label=f"module {mid_clean}")
            elif k_row == "app":
                sec_a = verified_index.get("app")
                if not isinstance(sec_a, Mapping):
                    raise BundleError("signed index.json missing 'app' section")
                _, idx_ent_row = self._select_version_entry(sec_a, ver_clean, label="app")
            else:
                raise BundleError(f"unsupported artifact kind {k_row!r} in bundle_manifest.json")
            exp_row_sha = normalize_sha256(str(idx_ent_row.get("sha256", "")))
            art_row_sha = art_row.get("sha256")
            if art_row_sha is not None:
                if not isinstance(art_row_sha, str) or not art_row_sha.strip():
                    raise BundleError(f"bundle_manifest row for {k_row}:{aid_row}@{aver_row} has invalid sha256")
                if normalize_sha256(art_row_sha) != exp_row_sha:
                    raise BundleError(
                        f"bundle_manifest sha256 disagrees with signed index for {arc_row!r}"
                    )
            elif self.production:
                raise BundleError(f"bundle_manifest row for {k_row}:{aid_row}@{aver_row} missing required sha256")
            all_archived_items.append((k_row, aid_row, ver_clean, art_row, idx_ent_row))

        expected_all_zip_members = {"index.json", "bundle_manifest.json"} | seen_archived_arcnames
        actual_all_file_members = {
            info.filename for info in infos
            if not (info.is_dir() or info.filename.endswith("/"))
        }
        extra_unlisted_zip = sorted(actual_all_file_members - expected_all_zip_members)
        if extra_unlisted_zip:
            raise BundleError(
                f"offline bundle zip contains unexpected extra member(s): {extra_unlisted_zip[:5]!r}"
            )

        is_v2_release = (
            self.production
            or verified_index.get("schema") == _ri.RELEASE_INDEX_SCHEMA_VERSION
        ) and isinstance(verified_index.get("releases"), Mapping) and bool(verified_index.get("releases"))

        selected_core: Optional[Tuple[str, Dict[str, Any], Mapping[str, Any]]] = None
        selected_packs: List[Tuple[str, str, Dict[str, Any], Mapping[str, Any]]] = []
        selected_mods: List[Tuple[str, str, Dict[str, Any], Mapping[str, Any]]] = []
        selected_app: Optional[Tuple[str, Dict[str, Any], Mapping[str, Any]]] = None
        target_rel_ver: Optional[str] = None
        selected_core_build_mode: str = _ri.CORE_BUILD_MODE_MODULAR
        selected_builtin_models: Tuple[str, ...] = ()

        archived_packs = sorted({aid for (k, aid, _v) in archived_map if k == "pack"})
        installed = None
        if select_for_host and packs is None and str(preferred_pack or "").strip().lower() in ("", "auto"):
            active = self.verify_active_release_readonly()
            if active is not None:
                installed = tuple(active["packs"])
        try:
            bundle_packs = packs
            if bundle_packs is None and str(preferred_pack or "").strip().lower() in ("", "auto") and len(archived_packs) == 1:
                # A bundle shipping exactly one GPU pack is unambiguous even on a GPU-less host.
                bundle_packs = list(archived_packs)
            eff_packs = self._select_target_packs(
                archived_packs, verified_index.get("platform") or _ri.current_platform_id(),
                packs=bundle_packs, preferred=preferred_pack, installed=installed, select_for_host=select_for_host,
            )
        except (_ri.ReleaseIndexError, InstallIndexError) as exc:
            raise BundleError(str(exc)) from exc

        if is_v2_release:
            if modules is None:
                archived_mods = sorted(aid for (k, aid, _v) in archived_map if k == "module")
                eff_mods: Optional[Sequence[str]] = archived_mods
            else:
                eff_mods = list(modules)

            has_archived_app = any(k == "app" for (k, _aid, _v) in archived_map)
            try:
                contents = self._resolve_bundle_contents(
                    verified_index, version=core_version, packs=archived_packs, modules=eff_mods,
                    include_app=include_app or has_archived_app,
                )
                resolved = _ri.resolve_release_set(
                    verified_index,
                    version=core_version,
                    packs=eff_packs,
                    modules=eff_mods,
                    include_app=include_app or has_archived_app,
                    production=self.production,
                )
            except (_ri.ReleaseIndexError, InstallIndexError) as exc:
                raise BundleError(str(exc)) from exc

            target_rel_ver = _validate_version(str(resolved["version"]))
            selected_core_build_mode = str(resolved.get("core_build_mode") or _ri.CORE_BUILD_MODE_MODULAR)
            selected_builtin_models = tuple(resolved.get("builtin_models") or ())
            c_ver, c_idx_entry = resolved["core"]
            c_art = archived_map.get(("core", "core", c_ver))
            if c_art is None:
                raise BundleError(f"signed release core {c_ver!r} is missing from offline bundle")
            selected_core = (c_ver, c_art, c_idx_entry)

            for pid, (p_ver, p_idx_entry) in sorted(resolved["packs"].items()):
                p_art = archived_map.get(("pack", pid, p_ver))
                if p_art is None:
                    raise BundleError(f"signed release pack {pid}@{p_ver} is missing from offline bundle")
                selected_packs.append((pid, p_ver, p_art, p_idx_entry))

            for mid, (m_ver, m_idx_entry) in sorted(resolved["modules"].items()):
                m_art = archived_map.get(("module", mid, m_ver))
                if m_art is None:
                    raise BundleError(f"signed release module {mid}@{m_ver} is missing from offline bundle")
                selected_mods.append((mid, m_ver, m_art, m_idx_entry))

            if required_modules:
                sel_mod_ver_map = {mid: m_ver for mid, m_ver, _, _ in selected_mods}
                avail_bundle_families = set(
                    _ri.available_model_families(sel_mod_ver_map, selected_builtin_models)
                )
                for req_m in required_modules:
                    req_raw = str(req_m).strip()
                    if not req_raw:
                        continue
                    if "@" in req_raw:
                        req_mid, req_mver = [p.strip() for p in req_raw.split("@", 1)]
                        if req_mid not in sel_mod_ver_map or (req_mver and sel_mod_ver_map[req_mid] != req_mver):
                            raise BundleError(f"required external model module {req_raw!r} is missing from offline bundle")
                    elif req_raw not in avail_bundle_families:
                        raise BundleError(
                            f"required model family {req_raw!r} is unavailable in offline bundle "
                            f"(mode={selected_core_build_mode}, available={sorted(avail_bundle_families)!r})"
                        )

            if resolved.get("app") is not None:
                a_ver, a_idx_entry = resolved["app"]
                a_art = archived_map.get(("app", "app", a_ver))
                if a_art is None and (include_app or self.production):
                    raise BundleError(f"signed release app {a_ver!r} is missing from offline bundle")
                if a_art is not None:
                    selected_app = (a_ver, a_art, a_idx_entry)

            # Validate the entire archive, including the signed alternatives which
            # will be checked for digest and size but never co-installed.
            expected_keys: set[Tuple[str, str, str]] = {("core", "core", c_ver)}
            for pid, (p_ver, _) in contents["packs"].items():
                expected_keys.add(("pack", pid, p_ver))
            for mid, m_ver, _, _ in selected_mods:
                expected_keys.add(("module", mid, m_ver))
            if selected_app is not None:
                expected_keys.add(("app", "app", selected_app[0]))
            extra_manifest_keys = sorted(set(archived_map.keys()) - expected_keys)
            if extra_manifest_keys:
                raise BundleError(
                    f"offline bundle contains extra unrequested/unauthorised manifest artifact(s): {extra_manifest_keys[:5]!r}"
                )
            expected_arcnames: set[str] = {"index.json", "bundle_manifest.json"}
            for k_sel in expected_keys:
                an = archived_map[k_sel].get("arcname")
                if not isinstance(an, str) or an not in info_by_name:
                    raise BundleError(f"bundle artifact missing from zip: {an!r}")
                expected_arcnames.add(an)
            actual_file_members = {
                info.filename for info in infos
                if not (info.is_dir() or info.filename.endswith("/"))
            }
            extra_zip_members = sorted(actual_file_members - expected_arcnames)
            if extra_zip_members:
                raise BundleError(
                    f"offline bundle zip contains unexpected extra member(s): {extra_zip_members[:5]!r}"
                )
        else:
            core_entries = [a for (k, _, _), a in archived_map.items() if k == "core"]
            pack_entries = [a for (k, _, _), a in archived_map.items() if k == "pack"]
            mod_entries = [a for (k, _, _), a in archived_map.items() if k == "module"]

            if core_entries:
                if core_version is not None:
                    matches = [a for a in core_entries if a.get("version") == core_version]
                    if not matches:
                        raise BundleError(f"core version {core_version!r} not found in bundle")
                    c_art = matches[0]
                else:
                    core_entries.sort(key=lambda a: _version_sort_key(str(a.get("version", ""))))
                    c_art = core_entries[-1]
                c_ver = _validate_version(str(c_art.get("version", "")))
                target_rel_ver = c_ver
                core_section = verified_index.get("core")
                if not isinstance(core_section, Mapping):
                    raise BundleError("signed index.json missing 'core' section")
                _, c_idx_entry = self._select_version_entry(core_section, c_ver, label="core")
                selected_core = (c_ver, c_art, c_idx_entry)

            by_pack_id: Dict[str, List[Dict[str, Any]]] = {}
            for a in pack_entries:
                pid = str(a.get("id", ""))
                if not _ri.is_allowed_backend_id(pid):
                    raise BundleError(f"bundle contains unsupported backend pack {pid!r}")
                by_pack_id.setdefault(pid, []).append(a)
            for pid in eff_packs:
                entries = by_pack_id.get(pid, [])
                if not entries:
                    raise BundleError(f"pack {pid!r} not found in bundle")
                matching = [e for e in entries if target_rel_ver and e.get("version") == target_rel_ver]
                p_art = matching[0] if matching else sorted(entries, key=lambda a: _version_sort_key(str(a.get("version", ""))))[-1]
                p_ver = _validate_version(str(p_art.get("version", "")))
                packs_section = verified_index.get("packs")
                if not isinstance(packs_section, Mapping) or pid not in packs_section:
                    raise BundleError(f"signed index.json missing pack {pid!r}")
                _, p_idx_entry = self._select_version_entry(packs_section[pid], p_ver, label=f"pack {pid}")
                selected_packs.append((pid, p_ver, p_art, p_idx_entry))

            mods_section = verified_index.get("modules")
            if modules is not None:
                seen_m: set[str] = set()
                wanted_specs: List[Tuple[str, Optional[str]]] = []
                for spec in modules:
                    if "@" in spec:
                        m_id_s, m_ver_s = spec.split("@", 1)
                        mid_c = _validate_module_id(m_id_s.strip())
                        mver_c = _validate_version(m_ver_s.strip()) if m_ver_s.strip() else None
                    else:
                        mid_c, mver_c = _validate_module_id(spec.strip()), None
                    if mid_c in seen_m:
                        raise BundleError(f"duplicate module {mid_c!r} requested from bundle")
                    seen_m.add(mid_c)
                    wanted_specs.append((mid_c, mver_c))
                for mid, pin_ver in wanted_specs:
                    matches = [a for a in mod_entries if a.get("id") == mid]
                    if pin_ver is not None:
                        matches = [a for a in matches if a.get("version") == pin_ver]
                    if not matches:
                        raise BundleError(f"module {mid!r} not found in bundle")
                    matching = [e for e in matches if target_rel_ver and e.get("version") == target_rel_ver]
                    m_art = matching[0] if matching else sorted(matches, key=lambda a: _version_sort_key(str(a.get("version", ""))))[-1]
                    m_ver = _validate_version(str(m_art.get("version", "")))
                    if not isinstance(mods_section, Mapping) or mid not in mods_section:
                        raise BundleError(f"signed index.json missing module {mid!r}")
                    _, m_idx_entry = self._select_version_entry(mods_section[mid], m_ver, label=f"module {mid}")
                    selected_mods.append((mid, m_ver, m_art, m_idx_entry))
            else:
                by_id: Dict[str, List[Dict[str, Any]]] = {}
                for a in mod_entries:
                    mid = _validate_module_id(str(a.get("id", "")))
                    by_id.setdefault(mid, []).append(a)
                for mid in sorted(by_id):
                    entries = by_id[mid]
                    matching = [e for e in entries if target_rel_ver and e.get("version") == target_rel_ver]
                    m_art = matching[0] if matching else sorted(entries, key=lambda a: _version_sort_key(str(a.get("version", ""))))[-1]
                    m_ver = _validate_version(str(m_art.get("version", "")))
                    if not isinstance(mods_section, Mapping) or mid not in mods_section:
                        raise BundleError(f"signed index.json missing module {mid!r}")
                    _, m_idx_entry = self._select_version_entry(mods_section[mid], m_ver, label=f"module {mid}")
                    selected_mods.append((mid, m_ver, m_art, m_idx_entry))

        if required_modules:
            sel_mod_ver_map = {mid: m_ver for mid, m_ver, _, _ in selected_mods}
            avail_bundle_families = set(
                _ri.available_model_families(sel_mod_ver_map, selected_builtin_models)
            )
            for req_m in required_modules:
                req_raw = str(req_m).strip()
                if not req_raw:
                    continue
                if "@" in req_raw:
                    req_mid, req_mver = [p.strip() for p in req_raw.split("@", 1)]
                    if req_mid not in sel_mod_ver_map or (req_mver and sel_mod_ver_map[req_mid] != req_mver):
                        raise BundleError(f"required external model module {req_raw!r} is missing from offline bundle")
                elif req_raw not in avail_bundle_families:
                    raise BundleError(
                        f"required model family {req_raw!r} is unavailable in offline bundle "
                        f"(mode={selected_core_build_mode}, available={sorted(avail_bundle_families)!r})"
                    )

        if self.production and selected_core is not None:
            try:
                bundle_core_mode = _ri.extract_core_build_mode(verified_index, selected_core[0])
            except _ri.ReleaseIndexError as exc:
                raise BundleError(str(exc)) from exc
            if bundle_core_mode != _ri.CORE_BUILD_MODE_BUILTIN or selected_mods:
                missing_bundle_mods = sorted(set(_ri.IN_SCOPE_MODELS) - {mid for mid, _, _, _ in selected_mods})
                if missing_bundle_mods:
                    raise BundleError(
                        f"modular production bundle requires all 6 production modules; missing: {', '.join(missing_bundle_mods)}"
                    )

        selected_items: List[Tuple[str, str, str, Dict[str, Any], Mapping[str, Any]]] = []
        if selected_core is not None:
            selected_items.append(("core", "core", selected_core[0], selected_core[1], selected_core[2]))
        for pid, p_ver, p_art, p_idx_entry in selected_packs:
            selected_items.append(("pack", pid, p_ver, p_art, p_idx_entry))
        for mid, m_ver, m_art, m_idx_entry in selected_mods:
            selected_items.append(("module", mid, m_ver, m_art, m_idx_entry))
        if selected_app is not None:
            selected_items.append(("app", "app", selected_app[0], selected_app[1], selected_app[2]))

        # A16 / L1 P2-01: Enforce exact agreement between every bundle_manifest row digest and signed index.json
        # identically across inspect_bundle_release_plan, install_from_bundle, AND verify_bundle!
        for kind, aid, aver, art, idx_ent in selected_items:
            arcname = art.get("arcname")
            if not isinstance(arcname, str) or arcname not in info_by_name:
                raise BundleError(f"bundle artifact missing from zip: {arcname!r}")
            exp_sha = normalize_sha256(str(idx_ent.get("sha256", "")))
            art_sha_raw = art.get("sha256")
            if art_sha_raw is not None:
                if not isinstance(art_sha_raw, str) or not art_sha_raw.strip():
                    raise BundleError(f"bundle_manifest row for {kind}:{aid}@{aver} has invalid sha256")
                if normalize_sha256(art_sha_raw) != exp_sha:
                    raise BundleError(
                        f"bundle_manifest sha256 disagrees with signed index for {arcname!r}"
                    )
            elif self.production:
                raise BundleError(f"bundle_manifest row for {kind}:{aid}@{aver} missing required sha256")

        return {
            "verified_index": verified_index,
            "is_v2_release": is_v2_release,
            "target_rel_ver": target_rel_ver,
            "core_build_mode": selected_core_build_mode,
            "builtin_models": selected_builtin_models,
            "available_models": _ri.available_model_families(
                [mid for mid, _, _, _ in selected_mods],
                selected_builtin_models,
            ),
            "selected_core": selected_core,
            "selected_packs": selected_packs,
            "selected_mods": selected_mods,
            "selected_app": selected_app,
            "selected_items": selected_items,
            "all_archived_items": all_archived_items,
        }

    def inspect_bundle_release_plan(
        self,
        bundle_zip: Union[str, os.PathLike[str]],
        *,
        public_key: Optional[PublicKeyInput] = None,
        core_version: Optional[str] = None,
        packs: Optional[Sequence[str]] = None,
        preferred_pack: Optional[str] = None,
        select_for_host: Optional[bool] = None,
        modules: Optional[Sequence[str]] = None,
        required_modules: Optional[Sequence[str]] = None,
        required_external_modules: Optional[Sequence[str]] = None,
        include_app: bool = False,
        verify_member_digests: bool = False,
        verify_all_archived: bool = False,
    ) -> Dict[str, Any]:
        """Inspect and verify a signed offline bundle ZIP using the exact same routine as installation (A16 / A17 / L1 P2-01 / N19)."""
        # Distribution checks authenticate archives for other machines. A
        # recipient's installation plan, by contrast, resolves its own devices.
        if select_for_host is None:
            select_for_host = not verify_member_digests
        bundle_path = Path(bundle_zip)
        if not bundle_path.is_file() or bundle_path.is_symlink() or not zipfile.is_zipfile(bundle_path):
            raise BundleError(f"invalid offline bundle zip: {bundle_path}")

        shared_budget = _ArchiveBudget()
        _preflight_zip_eocd(bundle_path, max_members=shared_budget.max_members)

        with zipfile.ZipFile(bundle_path, "r") as zf:
            infos = _preflight_zip_file(zf, budget=shared_budget)
            info_by_name = {info.filename: info for info in infos}
            sel = self._resolve_bundle_manifest_selection(
                zf,
                infos,
                info_by_name,
                public_key=public_key,
                core_version=core_version,
                packs=packs,
                preferred_pack=preferred_pack,
                select_for_host=select_for_host,
                modules=modules,
                required_modules=required_modules,
                include_app=include_app,
            )
            if required_external_modules:
                self._validate_required_families_against_inventory(
                    required_modules=required_modules,
                    required_external_modules=required_external_modules,
                    staged_model_commit=None,
                    external_modules={mid: m_ver for mid, m_ver, _, _ in sel["selected_mods"]},
                    builtin_models=tuple(sel.get("builtin_models") or ()),
                    rel_ver=str(sel["target_rel_ver"] or ""),
                    core_build_mode=str(sel.get("core_build_mode") or _ri.CORE_BUILD_MODE_MODULAR),
                    error_cls=BundleError,
                )
            verified_index = sel["verified_index"]
            target_rel_ver = sel["target_rel_ver"]
            selected_items = sel["selected_items"]
            all_archived_items = sel["all_archived_items"]
            selected_pack_ids = [pid for pid, _, _, _ in sel["selected_packs"]]
            selected_mod_ids = [mid for mid, _, _, _ in sel["selected_mods"]]

            selected_arcnames = {str(art["arcname"]) for _, _, _, art, _ in selected_items}
            items_to_check = all_archived_items if verify_all_archived else selected_items
            verified_all_members: Dict[str, Dict[str, Any]] = {}
            verified_members: Dict[str, Dict[str, Any]] = {}
            for kind, aid, aver, art, idx_ent in items_to_check:
                arcname = art.get("arcname")
                if not isinstance(arcname, str) or arcname not in info_by_name:
                    raise BundleError(f"bundle artifact missing from zip: {arcname!r}")
                exp_sha = normalize_sha256(str(idx_ent.get("sha256", "")))
                signed_size = idx_ent.get("size")
                exp_size = (
                    int(signed_size)
                    if isinstance(signed_size, int) and not isinstance(signed_size, bool) and signed_size > 0
                    else None
                )
                art_sha_raw = art.get("sha256")
                if isinstance(art_sha_raw, str) and art_sha_raw.strip():
                    if normalize_sha256(art_sha_raw) != exp_sha:
                        raise BundleError(f"bundle_manifest sha256 disagrees with signed index for {arcname!r}")
                if verify_member_digests:
                    h = hashlib.sha256()
                    total_read = 0
                    with zf.open(info_by_name[arcname], "r") as src:
                        while True:
                            chunk = src.read(65536)
                            if not chunk:
                                break
                            total_read += len(chunk)
                            if total_read > shared_budget.remaining_bytes():
                                raise BundleError(f"bundle member {arcname!r} exceeds archive extraction budget")
                            if exp_size is not None and total_read > exp_size:
                                raise BundleError(f"bundle member {arcname!r} exceeds signed size {exp_size}")
                            h.update(chunk)
                    shared_budget.charge_bytes(total_read)
                    if exp_size is not None and total_read != exp_size:
                        raise BundleError(
                            f"bundle member {arcname!r} size mismatch: expected {exp_size}, got {total_read}"
                        )
                    actual_sha = h.hexdigest()
                    if actual_sha != exp_sha:
                        raise BundleError(
                            f"bundle member {arcname!r} SHA-256 mismatch: expected {exp_sha}, got {actual_sha}"
                        )
                    mem_info = {"kind": kind, "id": aid, "version": aver, "size": total_read, "sha256": actual_sha}
                else:
                    mem_info = {"kind": kind, "id": aid, "version": aver, "size": info_by_name[arcname].file_size, "sha256": exp_sha}
                verified_all_members[arcname] = mem_info
                if arcname in selected_arcnames:
                    verified_members[arcname] = mem_info

            return {
                "version": target_rel_ver,
                "core_build_mode": sel.get("core_build_mode", _ri.CORE_BUILD_MODE_MODULAR),
                "builtin_models": list(sel.get("builtin_models") or ()),
                "available_models": list(sel.get("available_models") or ()),
                "index": dict(getattr(verified_index, "signed_document", verified_index)),
                "index_canon_sha256": sha256_bytes(canonical_json_bytes(getattr(verified_index, "signed_document", verified_index))),
                "packs": sorted(selected_pack_ids),
                "modules": sorted(selected_mod_ids),
                "members": verified_members,
                "all_archived_members": verified_all_members,
                "ed25519_backend": self.last_ed25519_backend or active_ed25519_backend(
                    force_pure_python=self.force_pure_python_crypto
                ),
            }

    def install_from_bundle(
        self,
        bundle_zip: Union[str, os.PathLike[str]],
        *,
        public_key: Optional[PublicKeyInput] = None,
        core_version: Optional[str] = None,
        packs: Optional[Sequence[str]] = None,
        preferred_pack: Optional[str] = None,
        modules: Optional[Sequence[str]] = None,
        required_modules: Optional[Sequence[str]] = None,
        required_external_modules: Optional[Sequence[str]] = None,
        include_app: bool = False,
        probe_binary: bool = True,
        run_native_module_check: Optional[bool] = None,
        module_check_hook: Optional[ModuleCheckHook] = None,
        staged_model_commit: Optional[Mapping[str, Any]] = None,
        activation_receipt_path: Optional[Union[str, os.PathLike[str]]] = None,
        expected_index_sha256: Optional[str] = None,
        expected_packs: Optional[Sequence[str]] = None,
    ) -> BundleInstallResult:
        """Install a verified release set from an offline bundle zip with zero network calls.

        Uses the exact same unified ``_resolve_bundle_manifest_selection`` routine as inspection (A16 / L1 P2-01).
        """
        bundle_path = Path(bundle_zip)
        if not bundle_path.is_file() or bundle_path.is_symlink() or not zipfile.is_zipfile(bundle_path):
            raise BundleError(f"invalid offline bundle zip: {bundle_path}")

        pre_active_snapshot = self._snapshot_active_generation()
        shared_budget = _ArchiveBudget()
        _preflight_zip_eocd(bundle_path, max_members=shared_budget.max_members)

        with zipfile.ZipFile(bundle_path, "r") as zf:
            infos = _preflight_zip_file(zf, budget=shared_budget)
            info_by_name = {info.filename: info for info in infos}
            sel = self._resolve_bundle_manifest_selection(
                zf,
                infos,
                info_by_name,
                public_key=public_key,
                core_version=core_version,
                packs=packs,
                preferred_pack=preferred_pack,
                select_for_host=True,
                modules=modules,
                required_modules=required_modules,
                include_app=include_app,
            )
            if required_external_modules:
                self._validate_required_families_against_inventory(
                    required_modules=required_modules,
                    required_external_modules=required_external_modules,
                    staged_model_commit=staged_model_commit,
                    external_modules={mid: m_ver for mid, m_ver, _, _ in sel["selected_mods"]},
                    builtin_models=tuple(sel.get("builtin_models") or ()),
                    rel_ver=str(sel["target_rel_ver"] or ""),
                    core_build_mode=str(sel.get("core_build_mode") or _ri.CORE_BUILD_MODE_MODULAR),
                    error_cls=BundleError,
                )
            verified_index = sel["verified_index"]
            target_rel_ver = sel["target_rel_ver"]
            selected_core = sel["selected_core"]
            selected_packs = sel["selected_packs"]
            selected_mods = sel["selected_mods"]
            selected_app = sel["selected_app"]
            all_archived_items = sel["all_archived_items"]
            selected_arcnames = {str(art["arcname"]) for _, _, _, art, _ in sel["selected_items"]}

            # L4: Bind installation to the inspected bundle and exact selected pack set when supplied.
            if expected_index_sha256 is not None:
                actual_idx_sha = sha256_bytes(
                    canonical_json_bytes(getattr(verified_index, "signed_document", verified_index))
                )
                if actual_idx_sha != str(expected_index_sha256).strip().lower():
                    raise BundleError(
                        "offline bundle changed between inspection and installation (signed index digest mismatch)"
                    )
            if expected_packs is not None:
                want_p_sorted = sorted(str(p).strip() for p in expected_packs if str(p).strip())
                got_p_sorted = sorted(str(pid).strip() for pid, _, _, _ in selected_packs if str(pid).strip())
                if got_p_sorted != want_p_sorted:
                    raise BundleError(
                        f"offline bundle packs changed between inspection and installation: "
                        f"expected {want_p_sorted!r}, got {got_p_sorted!r}"
                    )

            # N19: Whole-bundle cryptographic byte verification of EVERY archived member on the SAME open ZIP
            # BEFORE accepting selection or extracting/promoting! Unselected archived members (such as older
            # versions in a legacy multi-version bundle) are streamed, verified, and charged ONCE here; selected
            # members are extracted, verified, and charged ONCE in _extract_and_verify_item below!
            for _akind, _aid, _aver, _aart, _aidx in all_archived_items:
                _a_arc = _aart.get("arcname")
                if not isinstance(_a_arc, str) or _a_arc not in info_by_name:
                    raise BundleError(f"bundle artifact missing from zip: {_a_arc!r}")
                if _a_arc in selected_arcnames:
                    continue
                _a_exp_sha = normalize_sha256(str(_aidx.get("sha256", "")))
                _a_signed_size = _aidx.get("size")
                _a_exp_size = (
                    int(_a_signed_size)
                    if isinstance(_a_signed_size, int) and not isinstance(_a_signed_size, bool) and _a_signed_size > 0
                    else None
                )
                _ah = hashlib.sha256()
                _a_read = 0
                with zf.open(info_by_name[_a_arc], "r") as _asrc:
                    while True:
                        _achunk = _asrc.read(65536)
                        if not _achunk:
                            break
                        _a_read += len(_achunk)
                        if _a_read > shared_budget.remaining_bytes():
                            raise BundleError(f"bundle member {_a_arc!r} exceeds archive extraction budget")
                        if _a_exp_size is not None and _a_read > _a_exp_size:
                            raise BundleError(f"bundle member {_a_arc!r} exceeds signed size {_a_exp_size}")
                        _ah.update(_achunk)
                shared_budget.charge_bytes(_a_read)
                if _a_exp_size is not None and _a_read != _a_exp_size:
                    raise BundleError(
                        f"bundle member {_a_arc!r} size mismatch: expected {_a_exp_size}, got {_a_read}"
                    )
                _a_actual_sha = _ah.hexdigest()
                if _a_actual_sha != _a_exp_sha:
                    raise BundleError(
                        f"bundle member {_a_arc!r} SHA-256 mismatch: expected {_a_exp_sha}, got {_a_actual_sha}"
                    )

            # 3. Extract each approved member into an exclusive file inside a fresh private 0o700 temp dir,
            #    enforcing signed size DURING copy and verifying SHA-256 before staging/promotion.
            self.downloads_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="maya-bundle-", dir=str(self.downloads_dir)) as tmp_dir_str:
                tmp_dir = Path(tmp_dir_str)
                try:
                    os.chmod(tmp_dir, 0o700)
                except OSError:
                    pass
                extracted_by_arcname: Dict[str, Tuple[Path, str]] = {}

                def _extract_and_verify_item(art: Mapping[str, Any], index_entry: Mapping[str, Any]) -> Tuple[Path, str]:
                    arcname = art.get("arcname")
                    if not isinstance(arcname, str) or arcname not in info_by_name:
                        raise BundleError(f"bundle artifact missing from zip: {arcname!r}")
                    if arcname in extracted_by_arcname:
                        return extracted_by_arcname[arcname]
                    _safe_extract_member_path(tmp_dir, arcname)
                    expected_sha = normalize_sha256(str(index_entry.get("sha256", "")))
                    signed_size = index_entry.get("size")
                    exp_exact_size = (
                        int(signed_size)
                        if isinstance(signed_size, int) and not isinstance(signed_size, bool) and signed_size > 0
                        else None
                    )
                    out_file = tmp_dir / f"{expected_sha[:16]}-{secrets.token_hex(4)}-{Path(arcname).name}"
                    try:
                        with zf.open(info_by_name[arcname], "r") as src, out_file.open("xb") as dst:
                            written = _stream_copy_bounded(
                                src,
                                dst,
                                remaining_budget=shared_budget.remaining_bytes(),
                                label=arcname,
                                expected_exact_size=exp_exact_size,
                            )
                        shared_budget.charge_bytes(written)
                        verified_sha = verify_sha256_file(out_file, expected_sha)
                    except BaseException:
                        try:
                            out_file.unlink()
                        except OSError:
                            pass
                        raise
                    extracted_by_arcname[arcname] = (out_file, verified_sha)
                    return out_file, verified_sha

                extracted_core: Optional[Tuple[str, Path, str, Optional[str]]] = None
                if selected_core is not None:
                    c_ver, c_art, c_idx = selected_core
                    c_path, c_sha = _extract_and_verify_item(c_art, c_idx)
                    c_ep = c_idx.get("entrypoint") if isinstance(c_idx.get("entrypoint"), str) else None
                    extracted_core = (c_ver, c_path, c_sha, c_ep)

                extracted_packs: Dict[str, Tuple[str, Path, str]] = {}
                for pid, p_ver, p_art, p_idx in selected_packs:
                    p_path, p_sha = _extract_and_verify_item(p_art, p_idx)
                    extracted_packs[pid] = (p_ver, p_path, p_sha)

                extracted_mods: Dict[str, Tuple[str, Path, str]] = {}
                for mid, m_ver, m_art, m_idx in selected_mods:
                    m_path, m_sha = _extract_and_verify_item(m_art, m_idx)
                    extracted_mods[mid] = (m_ver, m_path, m_sha)

                extracted_app: Optional[Tuple[str, Path, str]] = None
                if selected_app is not None:
                    a_ver, a_art, a_idx = selected_app
                    a_path, a_sha = _extract_and_verify_item(a_art, a_idx)
                    extracted_app = (a_ver, a_path, a_sha)

                # 4. Promote via the SINGLE P0-06 atomic release transaction when core is present!
                core_res: Optional[InstallResult] = None
                pack_results: List[InstallResult] = []
                mod_results: List[InstallResult] = []
                bundle_activation_receipt: Optional[Dict[str, Any]] = None
                bundle_builtin_models_out: Tuple[str, ...] = ()
                bundle_build_mode_out: str = _ri.CORE_BUILD_MODE_MODULAR
                if extracted_core is not None:
                    c_ver, c_path, c_sha, c_ep = extracted_core
                    verified_repo_val = (
                        getattr(verified_index, "verified_repo", None)
                        or verified_index.get("verified_repo")
                        or verified_index.get("repo")
                        or ""
                    )
                    signed_doc = dict(getattr(verified_index, "signed_document", verified_index))
                    try:
                        bundle_build_mode = _ri.extract_core_build_mode(verified_index, c_ver)
                        bundle_builtin_models = _ri.extract_builtin_models(
                            verified_index,
                            c_ver,
                            require_for_builtin=(self.production and bundle_build_mode == _ri.CORE_BUILD_MODE_BUILTIN),
                        )
                    except _ri.ReleaseIndexError as exc:
                        raise BundleError(str(exc)) from exc
                    rset = self._stage_and_activate_release_set(
                        rel_ver=c_ver,
                        core_archive=c_path,
                        core_sha=c_sha,
                        core_entrypoint=c_ep,
                        core_build_mode=bundle_build_mode,
                        builtin_models=bundle_builtin_models,
                        pack_archives={pid: p_path for pid, (_, p_path, _) in extracted_packs.items()},
                        pack_sha256s={pid: p_sha for pid, (_, _, p_sha) in extracted_packs.items()},
                        mod_archives=extracted_mods,
                        app_archive=extracted_app,
                        source=f"bundle:{bundle_path}",
                        probe_binary=probe_binary,
                        run_native_module_check=run_native_module_check,
                        module_check_hook=module_check_hook,
                        verified_repo=str(verified_repo_val),
                        signed_index=signed_doc,
                        archive_budget=shared_budget,
                        staged_model_commit=staged_model_commit,
                        expected_active_snapshot=pre_active_snapshot,
                        activation_receipt_path=activation_receipt_path,
                        required_modules=required_modules,
                        required_external_modules=required_external_modules,
                    )
                    bundle_activation_receipt = rset.activation_receipt
                    bundle_probe_results = rset.probe_results
                    bundle_builtin_models_out = rset.builtin_models
                    bundle_build_mode_out = rset.core_build_mode
                    # P0-05: Confirm final stage matches exact selected packs & modules.
                    if sorted(rset.packs) != sorted(extracted_packs.keys()):
                        raise BundleError(
                            f"final staged packs {list(rset.packs)!r} != expected {sorted(extracted_packs.keys())!r}"
                        )
                    if sorted(rset.modules) != sorted(extracted_mods.keys()):
                        raise BundleError(
                            f"final staged modules {list(rset.modules)!r} != expected {sorted(extracted_mods.keys())!r}"
                        )
                    core_res = InstallResult(
                        kind="core",
                        item_id="core",
                        version=rset.version,
                        install_dir=rset.release_dir,
                        current_json=rset.active_release_json,
                        sha256=c_sha,
                        previous_version=rset.previous_version,
                        source=f"bundle:{bundle_path}",
                    )
                    for pid in rset.packs:
                        p_ver, _, p_sha = extracted_packs[pid]
                        pack_results.append(
                            InstallResult(
                                kind="pack",
                                item_id=pid,
                                version=p_ver,
                                install_dir=(rset.core_binary.parent / "packs" / pid) if rset.core_binary else (rset.release_dir / "packs" / pid),
                                current_json=rset.active_release_json,
                                sha256=p_sha,
                                previous_version=None,
                                source=f"bundle:{bundle_path}",
                            )
                        )
                    for mid in rset.modules:
                        m_ver, _, m_sha = extracted_mods[mid]
                        mod_results.append(
                            InstallResult(
                                kind="module",
                                item_id=mid,
                                version=m_ver,
                                install_dir=(rset.core_binary.parent / "modules" / mid) if rset.core_binary else (rset.release_dir / "modules" / mid),
                                current_json=rset.active_release_json,
                                sha256=m_sha,
                                previous_version=None,
                                source=f"bundle:{bundle_path}",
                            )
                        )
                else:
                    # Module-only legacy bundle (no core): verify all modules before promoting any and record actual probes!
                    eff_plat_b = self.expected_platform or _ri.current_platform_id()
                    bundle_probe_results: Dict[str, Any] = {
                        "core_version_probed": False,
                        "core_packs_probed": False,
                        "probed_packs": [],
                        "module_checks_executed": False,
                        "verified_modules": [],
                        "executed_commands": [],
                        "probes_executed": False,
                    }
                    for mid, (m_ver, m_path, _) in sorted(extracted_mods.items()):
                        pre_mod = tmp_dir / f"pre-mod-{mid}-{m_ver}"
                        _safe_extract_archive(m_path, pre_mod)
                        _normalize_module_stage_dir(
                            pre_mod,
                            mid,
                            expected_library_name=self._expected_module_library_name(mid, eff_plat_b),
                            require_library=self.production,
                        )
                        m_res = self.verify_module_dir(
                            pre_mod,
                            module_id=mid,
                            version=m_ver,
                            module_check_hook=module_check_hook,
                        )
                        m_pinfo = m_res.get("_probe_outcome") if isinstance(m_res, Mapping) else None
                        if isinstance(m_pinfo, Mapping) and m_pinfo.get("executed") is True and m_pinfo.get("ok") is True:
                            bundle_probe_results["module_checks_executed"] = True
                            m_vids = [str(x) for x in (m_pinfo.get("verified_ids") or [])]
                            for vid in m_vids:
                                if vid not in bundle_probe_results["verified_modules"]:
                                    bundle_probe_results["verified_modules"].append(vid)
                            bundle_probe_results["executed_commands"].append({
                                "command_type": str(m_pinfo.get("command_type") or "--module-check"),
                                "ok": True,
                                "verified_ids": m_vids,
                            })
                    bundle_probe_results["probes_executed"] = bool(bundle_probe_results["executed_commands"])
                    for mid, (m_ver, m_path, m_sha) in sorted(extracted_mods.items()):
                        mod_results.append(
                            self._stage_verify_and_promote(
                                kind="module",
                                item_id=mid,
                                version=m_ver,
                                archive_path=m_path,
                                verified_sha256=m_sha,
                                source=f"bundle:{bundle_path}",
                                module_check_hook=module_check_hook,
                                run_native_probe=False,
                            )
                        )

        return BundleInstallResult(
            bundle_path=bundle_path,
            core=core_res,
            packs=tuple(pack_results),
            modules=tuple(mod_results),
            release_version=target_rel_ver,
            activation_receipt=bundle_activation_receipt,
            ed25519_backend=self.last_ed25519_backend or active_ed25519_backend(
                force_pure_python=self.force_pure_python_crypto
            ),
            probe_results=bundle_probe_results if "bundle_probe_results" in locals() else None,
            builtin_models=bundle_builtin_models_out,
            core_build_mode=bundle_build_mode_out,
        )


def create_official_install_manager(
    data_dir: Union[str, os.PathLike[str]],
    *,
    public_key: Optional[PublicKeyInput] = None,
    expected_repo: Optional[str] = _repo_id.CANONICAL_REPO_SLUG,
    production: bool = True,
    expected_platform: Optional[str] = None,
    allow_loopback_urls: bool = False,
    cancel_controller: Optional[DownloadCancelController] = None,
    module_check_hook: Optional[ModuleCheckHook] = None,
    engine_abi: Tuple[int, int] = (1, 0),
    force_pure_python_crypto: bool = False,
    purpose: str = "asset",
    repo_api_url: str = _repo_id.REPO_ID_API_URL,
    require_repo_discovery: Optional[bool] = None,
) -> InstallManager:
    """Single official InstallManager factory for discovery, setup, install, update, bundle, repair, and rollback (P0-07)."""
    key = _repo_id.get_trusted_public_keys(public_key)
    allow_cdn = purpose != "api"
    allow_web = purpose != "api"
    allow_api = purpose == "api" or purpose == "any"
    redirect_val = _repo_id.make_official_redirect_validator(
        allow_cdn=allow_cdn,
        allow_api=allow_api,
        allow_web=allow_web,
        allow_loopback=allow_loopback_urls,
        require_numeric_api_path=(purpose == "api"),
    )
    initial_val = lambda u: _repo_id.validate_official_url(
        u,
        allow_cdn=False,
        allow_api=allow_api,
        allow_web=allow_web,
        allow_loopback=allow_loopback_urls,
        require_numeric_api_path=(purpose == "api"),
    )
    schemes: Tuple[str, ...] = ("http", "https") if allow_loopback_urls else ("https",)
    dl_cfg = DownloadConfig(
        allowed_schemes=schemes,
        allow_https_downgrade=False,
        redirect_validator=redirect_val,
        initial_url_validator=initial_val,
        forbid_auto_redirect_opener=True,
    )
    eff_platform = expected_platform if expected_platform is not None else (
        _ri.current_platform_id() if production else None
    )
    return InstallManager(
        data_dir,
        public_key=key,
        engine_abi=engine_abi,
        download_config=dl_cfg,
        module_check_hook=module_check_hook,
        force_pure_python_crypto=force_pure_python_crypto,
        cancel_controller=cancel_controller,
        expected_repo=expected_repo,
        production=production,
        expected_platform=eff_platform,
        allow_loopback_urls=allow_loopback_urls,
        repo_api_url=repo_api_url,
        require_repo_discovery=(
            require_repo_discovery
            if require_repo_discovery is not None
            else (production and not allow_loopback_urls)
        ),
    )


def rollback(
    data_dir: Union[str, os.PathLike[str]],
    kind: str,
    module_id: Optional[str] = None,
    *,
    target_version: Optional[str] = None,
    verify: bool = True,
    engine_abi: Tuple[int, int] = (1, 0),
    module_check_hook: Optional[ModuleCheckHook] = None,
) -> RollbackResult:
    """Convenience function for ``maya update --rollback``."""
    mgr = InstallManager(data_dir, engine_abi=engine_abi, module_check_hook=module_check_hook)
    return mgr.rollback(kind, module_id=module_id, target_version=target_version, verify=verify)


def import_model_dir(
    data_dir: Union[str, os.PathLike[str]],
    model_dir: Union[str, os.PathLike[str]],
    *,
    model_id: Optional[str] = None,
    name: Optional[str] = None,
    compute_sha256: bool = False,
    approved_revisions: Optional[Mapping[str, Sequence[str]]] = None,
    require_complete_shards: bool = True,
) -> Dict[str, Any]:
    """Convenience function for ``--model-dir`` folder import."""
    mgr = InstallManager(data_dir)
    return mgr.import_model_dir(
        model_dir,
        model_id=model_id,
        name=name,
        compute_sha256=compute_sha256,
        approved_revisions=approved_revisions,
        require_complete_shards=require_complete_shards,
    )


def create_bundle(
    out_zip: Union[str, os.PathLike[str]],
    index_obj: Mapping[str, Any],
    artifact_paths: Union[Mapping[Any, Union[str, os.PathLike[str]]], str, os.PathLike[str]],
    *,
    public_key: Optional[PublicKeyInput] = None,
    core_versions: Optional[Sequence[str]] = None,
    module_versions: Optional[Mapping[str, Sequence[str]]] = None,
    force_pure_python_crypto: bool = False,
) -> Path:
    """Convenience function for ``maya bundle``."""
    mgr = InstallManager(
        Path(out_zip).parent,
        public_key=public_key,
        force_pure_python_crypto=force_pure_python_crypto,
    )
    return mgr.create_bundle(
        out_zip,
        index_obj,
        artifact_paths,
        public_key=public_key,
        core_versions=core_versions,
        module_versions=module_versions,
    )


def reconcile_pending_commit_under_lock(data_dir: Union[str, os.PathLike[str]]) -> bool:
    """Reconcile any leftover ``.pending_commit.json`` while the caller already holds ``.install.lock`` (A06)."""
    dd = Path(data_dir)
    jp = dd / ".pending_commit.json"
    if not jp.exists() and not jp.is_symlink():
        return False
    mgr = InstallManager(dd)
    return mgr._reconcile_pending_commit_locked()


def retire_pending_commit_for_purge_locked(
    data_dir: Union[str, os.PathLike[str]],
    *,
    unsupported_fallbacks: Optional[List[str]] = None,
) -> List[str]:
    """Durably retire and delete all transaction journal/receipt files & temps under ``.install.lock`` before purge (N08).

    Uses centralized ``TXN_PURGE_EXACT_NAMES`` and ``TXN_PURGE_TMP_GLOBS``, fails on incomplete
    enumeration, denied access (including Windows ERROR_ACCESS_DENIED), or failed persistence
    BEFORE any purge target is deleted, and explicitly reports any genuine unsupported-filesystem
    fallback via ``unsupported_fallbacks``.
    """
    import fnmatch as _fnmatch

    dd = Path(data_dir)
    retired: List[str] = []
    targets: List[Path] = []
    seen: set[str] = set()
    try:
        entries = sorted(os.scandir(dd), key=lambda e: e.name)
    except OSError as exc:
        raise InstallError(f"failed enumerating transaction artifacts in {dd} before purge: {exc}") from exc

    exact_set = set(TXN_PURGE_EXACT_NAMES)
    for ent in entries:
        name = ent.name
        matched = (name in exact_set) or any(_fnmatch.fnmatchcase(name, pat) for pat in TXN_PURGE_TMP_GLOBS)
        if matched and name not in seen:
            targets.append(dd / name)
            seen.add(name)

    for tp in targets:
        try:
            if tp.is_symlink() or tp.is_file():
                tp.unlink()
                retired.append(str(tp))
            else:
                raise InstallError(f"unexpected non-file transaction artifact during purge retirement: {tp}")
        except OSError as exc:
            raise InstallError(f"failed retiring transaction artifact {tp} before purge: {exc}") from exc

    # N08: ALWAYS execute the parent directory flush barrier (even when targets is now empty on a retry!)
    # so a prior failed fsync after unlinking the last journal cannot be skipped on retry.
    try:
        _fsync_dir(dd, report_unsupported=unsupported_fallbacks)
    except OSError as exc:
        raise InstallError(f"failed persisting transaction retirement in {dd} before purge: {exc}") from exc

    try:
        post_entries = [e.name for e in os.scandir(dd)]
    except OSError as exc:
        raise InstallError(f"failed post-retirement verification scan in {dd}: {exc}") from exc
    for name in post_entries:
        if name in exact_set or any(_fnmatch.fnmatchcase(name, pat) for pat in TXN_PURGE_TMP_GLOBS):
            raise InstallError(f"failed to retire transaction artifact before purge: {dd / name}")
    return retired


def resolve_active_release_app_state(
    data_dir: Union[str, os.PathLike[str]],
    *,
    production: bool = True,
    public_key: Optional[PublicKeyInput] = None,
) -> Dict[str, Any]:
    """Single authoritative active-app verifier shared by CLI shims, GUI launcher, and HTTP server (A18).

    Always runs pending-transaction reconciliation and full retained-index verification,
    returning one explicit ``status``:
      - ``"verified_app"``: active signed release verified with canonical app tree/wheel and ``web_asset_hashes``
      - ``"app_free_release"``: active signed release verified and explicitly declares no app payload
      - ``"no_active_release"``: no ``active_release.json`` present
      - ``"verification_failed"``: symlink, corrupt/malformed pointer, missing required key/digest,
        tampered inventory, failed retained-index signature check, or ambiguous/missing declared app
    """
    from ..resources import REQUIRED_LOCALE_FILES, REQUIRED_WEB_RESOURCES

    dd = Path(data_dir)
    try:
        mgr = InstallManager(dd, public_key=public_key, production=production)
        rel = mgr.get_active_release()
        if rel is None:
            return {"status": "no_active_release", "info": None, "error": None}
        if not str(rel.get("release_key") or "").strip() or not str(rel.get("meta_sha256") or "").strip():
            return {
                "status": "verification_failed",
                "info": None,
                "error": "corrupt active_release.json: missing required release_key or meta_sha256",
            }
        info = mgr.verify_active_release(probe_binary=False)
        rel_dir = Path(info["release_dir"])
        meta_doc = info["meta"]
        inv = meta_doc.get("inventory") if isinstance(meta_doc.get("inventory"), Mapping) else {}
        inv_files = inv.get("files") if isinstance(inv.get("files"), Mapping) else {}
        declares_app = bool(
            meta_doc.get("app") is not None
            or str(rel.get("app_version") or "").strip()
        )

        app_root = rel_dir / "app"
        if app_root.is_symlink():
            return {
                "status": "verification_failed",
                "info": None,
                "error": f"active release {info['release_key']!r} app directory is a symlink",
            }
        if not app_root.exists():
            if declares_app:
                return {
                    "status": "verification_failed",
                    "info": None,
                    "error": f"active release {info['release_key']!r} declares signed app but app/ directory is missing",
                }
            return {"status": "app_free_release", "info": None, "error": None}
        if not app_root.is_dir():
            return {
                "status": "verification_failed",
                "info": None,
                "error": f"active release {info['release_key']!r} app path is not a directory",
            }

        pkg_dir = app_root / "maya_app"
        whls = sorted(p for p in app_root.rglob("*.whl") if p.is_file() and not p.is_symlink())
        has_pkg = (not pkg_dir.is_symlink() and (pkg_dir / "__init__.py").is_file())
        if len(whls) > 1 or (has_pkg and whls):
            return {
                "status": "verification_failed",
                "info": None,
                "error": f"ambiguous signed app directory under {app_root}: multiple or mixed app layouts",
            }

        app_parent: Optional[Path] = None
        wheel_path: Optional[Path] = None
        web_hashes: Dict[str, str] = {}
        locale_hashes: Dict[str, str] = {}
        if has_pkg:
            app_parent = app_root
            for wrel in REQUIRED_WEB_RESOURCES:
                rec = inv_files.get(f"app/maya_app/web/{wrel}")
                if isinstance(rec, Mapping) and isinstance(rec.get("sha256"), str) and rec["sha256"].strip():
                    web_hashes[wrel] = rec["sha256"].strip().lower()
            for lf in REQUIRED_LOCALE_FILES:
                rec = inv_files.get(f"app/maya_app/locales/{lf}")
                if isinstance(rec, Mapping) and isinstance(rec.get("sha256"), str) and rec["sha256"].strip():
                    locale_hashes[lf] = rec["sha256"].strip().lower()
            if len(web_hashes) != len(REQUIRED_WEB_RESOURCES):
                return {
                    "status": "verification_failed",
                    "info": None,
                    "error": f"active release {info['release_key']!r} signed app inventory is missing required web_asset_hashes",
                }
            if len(locale_hashes) != len(REQUIRED_LOCALE_FILES):
                return {
                    "status": "verification_failed",
                    "info": None,
                    "error": f"active release {info['release_key']!r} signed app inventory is missing required locale_asset_hashes",
                }
        elif len(whls) == 1:
            whl_rel = whls[0].relative_to(rel_dir).as_posix()
            rec = inv_files.get(whl_rel)
            if isinstance(rec, Mapping) and isinstance(rec.get("sha256"), str) and rec["sha256"].strip():
                wheel_path = whls[0]
                app_parent = whls[0]
                with zipfile.ZipFile(whls[0], "r") as zf:
                    names = set(zf.namelist())
                    for wrel in REQUIRED_WEB_RESOURCES:
                        member = f"maya_app/web/{wrel}"
                        if member in names:
                            web_hashes[wrel] = sha256_bytes(zf.read(member))
                    for lf in REQUIRED_LOCALE_FILES:
                        member = f"maya_app/locales/{lf}"
                        if member in names:
                            locale_hashes[lf] = sha256_bytes(zf.read(member))
            if len(web_hashes) != len(REQUIRED_WEB_RESOURCES):
                return {
                    "status": "verification_failed",
                    "info": None,
                    "error": f"active release {info['release_key']!r} signed app wheel is missing required web assets",
                }
            if len(locale_hashes) != len(REQUIRED_LOCALE_FILES):
                return {
                    "status": "verification_failed",
                    "info": None,
                    "error": f"active release {info['release_key']!r} signed app wheel is missing required locale catalogs",
                }
        else:
            return {
                "status": "verification_failed",
                "info": None,
                "error": f"active release {info['release_key']!r} app/ directory lacks canonical app/maya_app or single wheel",
            }

        return {
            "status": "verified_app",
            "error": None,
            "info": {
                "version": str(info["version"]),
                "release_key": str(info["release_key"]),
                "release_dir": rel_dir,
                "app_dir": app_parent,
                "app_parent": app_parent,
                "wheel_path": wheel_path,
                "maya_app_dir": (app_parent / "maya_app") if wheel_path is None else None,
                "web_dir": (app_parent / "maya_app" / "web") if wheel_path is None else None,
                "locales_dir": (app_parent / "maya_app" / "locales") if wheel_path is None else None,
                "web_asset_hashes": web_hashes,
                "locale_asset_hashes": locale_hashes,
                "app_meta": meta_doc.get("app"),
            },
        }
    except Exception as exc:
        return {
            "status": "verification_failed",
            "info": None,
            "error": str(exc),
        }


def resolve_active_release_app_info(
    data_dir: Union[str, os.PathLike[str]],
    *,
    production: bool = True,
    public_key: Optional[PublicKeyInput] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve and verify the active signed release's app tree and signed web asset SHA-256 inventory (A18).

    Returns ``None`` ONLY when ``status`` is ``"no_active_release"`` or ``"app_free_release"``.
    Raises ``InstallError`` on ANY ``"verification_failed"`` state (corrupt pointer, missing
    ``release_key``/``meta_sha256``, symlink, tampered inventory, or failed retained-index check).
    """
    state = resolve_active_release_app_state(
        data_dir,
        production=production,
        public_key=public_key,
    )
    if state["status"] == "verified_app":
        return state["info"]
    if state["status"] in ("no_active_release", "app_free_release"):
        return None
    raise InstallError(str(state.get("error") or "active release app verification failed"))


def install_from_bundle(
    data_dir: Union[str, os.PathLike[str]],
    bundle_zip: Union[str, os.PathLike[str]],
    *,
    public_key: PublicKeyInput,
    core_version: Optional[str] = None,
    modules: Optional[Sequence[str]] = None,
    engine_abi: Tuple[int, int] = (1, 0),
    probe_binary: bool = True,
    run_native_module_check: Optional[bool] = None,
    module_check_hook: Optional[ModuleCheckHook] = None,
    force_pure_python_crypto: bool = False,
) -> BundleInstallResult:
    """Convenience function for ``setup --from <zip>`` offline installation (A23: probe_binary=True by default)."""
    mgr = InstallManager(
        data_dir,
        public_key=public_key,
        engine_abi=engine_abi,
        module_check_hook=module_check_hook,
        force_pure_python_crypto=force_pure_python_crypto,
    )
    return mgr.install_from_bundle(
        bundle_zip,
        public_key=public_key,
        core_version=core_version,
        modules=modules,
        probe_binary=probe_binary,
        run_native_module_check=run_native_module_check,
        module_check_hook=module_check_hook,
    )


__all__ = [
    "ABSENT",
    "ABSENT_TOKEN",
    "ACTIVATION_RECEIPT_FILENAME",
    "ACTIVE_RELEASE_SCHEMA_VERSION",
    "BUNDLE_SCHEMA_VERSION",
    "BundleError",
    "BundleInstallResult",
    "INVENTORY_FILENAME",
    "InstallError",
    "InstallIndexError",
    "InstallManager",
    "InstallResult",
    "LIBRARY_SCHEMA_VERSION",
    "ModelImportError",
    "ModuleCheckError",
    "PENDING_COMMIT_FILENAME",
    "POINTER_SCHEMA_VERSION",
    "PREPARED_ACTIVATION_RECEIPT_FILENAME",
    "ReleaseSetResult",
    "RollbackError",
    "RollbackResult",
    "TXN_PURGE_EXACT_NAMES",
    "TXN_PURGE_TMP_GLOBS",
    "analyze_directory_shard_groups",
    "atomic_temp_path",
    "atomic_write_bytes",
    "atomic_write_json",
    "create_bundle",
    "create_official_install_manager",
    "hub_to_local_gguf_name",
    "import_model_dir",
    "install_from_bundle",
    "load_hy4_catalog",
    "probe_native_binary",
    "reconcile_pending_commit_under_lock",
    "resolve_active_release_app_info",
    "resolve_active_release_app_state",
    "resolve_hy4_quant",
    "resolve_model_shard_group",
    "retire_pending_commit_for_purge_locked",
    "rollback",
    "run_native_builtin_inventory_check",
    "shared_install_lock_path",
    "validate_module_manifest",
    "verify_sha256_any",
]
