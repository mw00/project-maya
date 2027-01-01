#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/modules.md
"""Single cross-surface version consistency gate for MayaEngine (P2-02 / R3-15).

Reads the canonical release version from ``VERSION`` and verifies exact agreement across:
  - ``VERSION``
  - ``pyproject.toml``
  - ``maya_app/__init__.py``
  - ``maya_app/cli.py`` (CLI --version banner)
  - ``maya_app/launch.py`` (launcher --version banner)
  - ``maya_app/install/gui.py`` (GUI wizard title)
  - ``maya_app/serve/http_server.py`` (default server maya_version)
  - ``maya_app/web/settings.js`` (UI fallback version badge)
  - ``packaging/windows/MayaEngine.iss`` (MyAppVersion + VersionInfoVersion)
  - ``packaging/windows/build-installer.ps1``
  - ``packaging/windows/install-per-user.ps1``
  - ``packaging/linux/build-installer.sh``
  - ``packaging/linux/install.py``
  - Production verified signed release index (via ``verify_release_index``: checks exact
    selected ``version``, ``core.latest``, ``releases[selected]``, and component ``latest``
    pointers rather than accepting any historical entry in ``releases``)
  - Native binary version string (required when ``--release-gate`` is set)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _extract_first(text: str, pattern: str) -> Optional[str]:
    m = re.search(pattern, text, re.MULTILINE)
    return m.group(1).strip() if m else None


def _verify_signed_index_version(
    root: Path,
    idx_path: Path,
    canonical: str,
    *,
    public_key: Optional[Any] = None,
    expected_platform: Optional[str] = None,
    allow_loopback_urls: bool = False,
    production: bool = True,
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Verify signed release index with the production verifier and check ACTUAL selected release & pointers (R3-15)."""
    findings: List[Dict[str, Any]] = []
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from maya_app.install.crypto import SignatureError, strict_json_loads
    from maya_app.install.release_index import ReleaseIndexError, verify_release_index
    from maya_app.install.repo_identity import get_trusted_public_keys

    try:
        is_reg_idx = idx_path.is_file() and not idx_path.is_symlink()
    except OSError as exc:
        return None, [{"surface": "signed_index", "error": f"failed inspecting signed index {idx_path}: {exc}"}]
    if not is_reg_idx:
        return None, [{"surface": "signed_index", "error": f"signed index file missing or symlinked: {idx_path}"}]

    try:
        raw_obj = strict_json_loads(idx_path.read_bytes())
    except (OSError, ValueError) as exc:
        return None, [{"surface": "signed_index", "error": f"failed to strictly decode signed index: {exc}"}]
    if not isinstance(raw_obj, Mapping):
        return None, [{"surface": "signed_index", "error": "signed index root must be a JSON object"}]

    key = get_trusted_public_keys(public_key)
    try:
        verified = verify_release_index(
            raw_obj,
            public_key=key,
            production=production,
            expected_platform=expected_platform,
            allow_loopback_urls=allow_loopback_urls,
            require_all_in_scope_models=production,
        )
    except (SignatureError, ReleaseIndexError, ValueError) as exc:
        return None, [{"surface": "signed_index", "error": f"signed index verification failed: {exc}"}]

    top_ver = str(verified.get("version") or "").strip()
    core_sec = verified.get("core") if isinstance(verified.get("core"), Mapping) else {}
    core_latest = str(core_sec.get("latest") or "").strip()

    if not core_latest:
        findings.append({
            "surface": "signed_index:core.latest",
            "expected": canonical,
            "found": None,
            "error": "signed index is missing required core.latest pointer",
        })
    elif core_latest != canonical:
        findings.append({
            "surface": "signed_index:core.latest",
            "expected": canonical,
            "found": core_latest,
            "error": f"signed index core.latest {core_latest!r} != VERSION {canonical!r}",
        })

    if not top_ver:
        findings.append({
            "surface": "signed_index:version",
            "expected": canonical,
            "found": None,
            "error": "signed index is missing top-level selected 'version'",
        })
    elif top_ver != canonical:
        findings.append({
            "surface": "signed_index:version",
            "expected": canonical,
            "found": top_ver,
            "error": f"signed index selected version {top_ver!r} != VERSION {canonical!r}",
        })

    if top_ver and core_latest and top_ver != core_latest:
        findings.append({
            "surface": "signed_index:version_vs_core_latest",
            "expected": core_latest,
            "found": top_ver,
            "error": f"signed index version {top_ver!r} disagrees with core.latest {core_latest!r}",
        })

    selected_ver = core_latest or top_ver
    releases_sec = verified.get("releases") if isinstance(verified.get("releases"), Mapping) else {}
    sel_rel = releases_sec.get(selected_ver) if selected_ver else None
    if not isinstance(sel_rel, Mapping):
        findings.append({
            "surface": "signed_index:releases",
            "expected": canonical,
            "found": None,
            "error": f"signed index releases mapping lacks selected release {selected_ver!r}",
        })
    else:
        if str(sel_rel.get("core") or "").strip() != canonical:
            findings.append({
                "surface": "signed_index:releases.core",
                "expected": canonical,
                "found": sel_rel.get("core"),
                "error": f"signed index releases[{selected_ver!r}].core does not match {canonical!r}",
            })
        rel_packs = sel_rel.get("packs") if isinstance(sel_rel.get("packs"), list) else []
        packs_sec = verified.get("packs") if isinstance(verified.get("packs"), Mapping) else {}
        for bid in rel_packs:
            p_map = packs_sec.get(bid) if isinstance(packs_sec.get(bid), Mapping) else {}
            p_latest = str(p_map.get("latest") or "").strip()
            if p_latest != canonical:
                findings.append({
                    "surface": f"signed_index:packs.{bid}.latest",
                    "expected": canonical,
                    "found": p_latest or None,
                    "error": f"pack {bid!r} latest pointer {p_latest!r} != VERSION {canonical!r}",
                })
        rel_mods = sel_rel.get("modules") if isinstance(sel_rel.get("modules"), Mapping) else {}
        mods_sec = verified.get("modules") if isinstance(verified.get("modules"), Mapping) else {}
        for mid, pinned_mver in sorted(rel_mods.items()):
            if str(pinned_mver or "").strip() != canonical:
                findings.append({
                    "surface": f"signed_index:releases.modules.{mid}",
                    "expected": canonical,
                    "found": pinned_mver,
                    "error": f"selected release module {mid!r} pin {pinned_mver!r} != VERSION {canonical!r}",
                })
            m_map = mods_sec.get(mid) if isinstance(mods_sec.get(mid), Mapping) else {}
            m_latest = str(m_map.get("latest") or "").strip()
            if m_latest != canonical:
                findings.append({
                    "surface": f"signed_index:modules.{mid}.latest",
                    "expected": canonical,
                    "found": m_latest or None,
                    "error": f"module {mid!r} latest pointer {m_latest!r} != VERSION {canonical!r}",
                })
        app_sec = verified.get("app") if isinstance(verified.get("app"), Mapping) else {}
        if app_sec:
            a_latest = str(app_sec.get("latest") or "").strip()
            if a_latest != canonical:
                findings.append({
                    "surface": "signed_index:app.latest",
                    "expected": canonical,
                    "found": a_latest or None,
                    "error": f"app.latest pointer {a_latest!r} != VERSION {canonical!r}",
                })
            if str(sel_rel.get("app") or "").strip() != canonical:
                findings.append({
                    "surface": "signed_index:releases.app",
                    "expected": canonical,
                    "found": sel_rel.get("app"),
                    "error": f"selected release app pin {sel_rel.get('app')!r} != VERSION {canonical!r}",
                })

    return selected_ver or None, findings


def _inspect_staged_release_versions(
    root: Path,
    staged_dir: Path,
    canonical: str,
    *,
    core_bin: Optional[Path] = None,
    public_key: Optional[Any] = None,
    expected_platform: Optional[str] = None,
    allow_loopback_urls: bool = False,
    production_index: bool = True,
) -> Tuple[Dict[str, Optional[str]], List[Dict[str, Any]]]:
    """Tie signed index, staged core binary, and shipped UI inside staged app archive to ONE release (A16 / P2-01)."""
    checked_extra: Dict[str, Optional[str]] = {}
    findings: List[Dict[str, Any]] = []
    if not staged_dir.is_dir() or staged_dir.is_symlink():
        return checked_extra, [{"surface": "staged_release_dir", "error": f"staged release dir missing or symlinked: {staged_dir}"}]

    # I01: Resolve .current-generation ONCE so stage verification reads one immutable generation snapshot!
    try:
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from tools.maya_core_release_pack import ReleasePackError, resolve_stage_generation_dir, verify_platform_index_files

        staged_dir = resolve_stage_generation_dir(staged_dir)
    except Exception as exc:
        return checked_extra, [{"surface": "staged_release_dir", "error": f"invalid staged release generation: {exc}"}]

    idx_path = staged_dir / "index.json"
    idx_ver, idx_findings = _verify_signed_index_version(
        root,
        idx_path,
        canonical,
        public_key=public_key,
        expected_platform=expected_platform,
        allow_loopback_urls=allow_loopback_urls,
        production=production_index,
    )
    checked_extra["staged_signed_index"] = idx_ver
    findings.extend(idx_findings)
    if idx_findings:
        return checked_extra, findings

    from maya_app.install.crypto import strict_json_loads

    doc = strict_json_loads(idx_path.read_bytes())
    try:
        verify_platform_index_files(staged_dir, doc)
    except (OSError, ReleasePackError) as exc:
        return checked_extra, [{"surface": "staged_signed_index", "error": str(exc)}]
    sel_ver = str(doc.get("core", {}).get("latest") or doc.get("version") or canonical)

    # 1. Inspect staged core archive and tie core_bin bytes if supplied.
    core_meta = doc.get("core", {}).get(sel_ver) if isinstance(doc.get("core"), Mapping) else None
    if not isinstance(core_meta, Mapping) or not isinstance(core_meta.get("filename"), str):
        findings.append({"surface": "staged_core_archive", "error": f"staged index missing core[{sel_ver!r}] metadata"})
    else:
        czip = staged_dir / core_meta["filename"]
        if not czip.is_file() or czip.is_symlink():
            findings.append({"surface": "staged_core_archive", "error": f"staged core archive missing: {czip}"})
        else:
            if hashlib.sha256(czip.read_bytes()).hexdigest() != str(core_meta.get("sha256") or "").lower():
                findings.append({"surface": "staged_core_archive", "error": f"staged core archive SHA-256 mismatch: {czip.name}"})
            try:
                with zipfile.ZipFile(czip, "r") as zf:
                    if "core_manifest.json" in zf.namelist():
                        cman = strict_json_loads(zf.read("core_manifest.json"))
                        cm_ver = str(cman.get("version") or "").strip() if isinstance(cman, Mapping) else None
                        checked_extra["staged_core_manifest"] = cm_ver
                        if cm_ver != canonical:
                            findings.append({
                                "surface": "staged_core_manifest",
                                "expected": canonical,
                                "found": cm_ver,
                                "error": f"staged core_manifest.json version {cm_ver!r} != VERSION {canonical!r}",
                            })
                    ep_name = str(core_meta.get("entrypoint") or "")
                    if core_bin is not None and ep_name:
                        cb = Path(core_bin)
                        if cb.is_file() and not cb.is_symlink():
                            if ep_name not in zf.namelist():
                                findings.append({"surface": "staged_core_binary", "error": f"staged core archive missing entrypoint {ep_name!r}"})
                            else:
                                staged_bin_sha = hashlib.sha256(zf.read(ep_name)).hexdigest()
                                caller_bin_sha = hashlib.sha256(cb.read_bytes()).hexdigest()
                                checked_extra["staged_core_binary_match"] = "exact" if staged_bin_sha == caller_bin_sha else "mismatch"
                                if staged_bin_sha != caller_bin_sha:
                                    findings.append({
                                        "surface": "staged_core_binary",
                                        "expected": staged_bin_sha,
                                        "found": caller_bin_sha,
                                        "error": "supplied --core-bin bytes do not match staged core binary inside signed release archive",
                                    })
            except (OSError, zipfile.BadZipFile, ValueError) as exc:
                findings.append({"surface": "staged_core_archive", "error": f"failed inspecting staged core archive: {exc}"})

    # 2. Inspect staged app archive using the ONE canonical shared validator (A16 / A18 / A28)!
    app_sec = doc.get("app") if isinstance(doc.get("app"), Mapping) else {}
    app_meta = app_sec.get(sel_ver) if isinstance(app_sec, Mapping) else None
    app_full_valid = False
    if not isinstance(app_meta, Mapping) or not isinstance(app_meta.get("filename"), str):
        findings.append({"surface": "staged_app_archive", "error": f"staged index missing app[{sel_ver!r}] archive metadata"})
    else:
        azip = staged_dir / app_meta["filename"]
        if not azip.is_file() or azip.is_symlink():
            findings.append({"surface": "staged_app_archive", "error": f"staged app archive missing: {azip}"})
        else:
            azip_sha = hashlib.sha256(azip.read_bytes()).hexdigest()
            checked_extra["staged_app_archive_sha256"] = azip_sha
            if azip_sha != str(app_meta.get("sha256") or "").lower():
                findings.append({"surface": "staged_app_archive", "error": f"staged app archive SHA-256 mismatch: {azip.name}"})
            try:
                from maya_app.resources import validate_app_zip

                with zipfile.ZipFile(azip, "r") as zf:
                    ares = validate_app_zip(
                        zf,
                        label=azip.name,
                        expected_version=canonical,
                        is_wheel_file=(azip.suffix.lower() == ".whl"),
                        check_record_hashes=True,
                    )
                if ares.get("dist_version") is not None:
                    checked_extra["staged_app_wheel_metadata"] = ares.get("dist_version")
                shipped_init_ver = ares.get("init_version")
                shipped_ui_ver = ares.get("ui_version")
                checked_extra["staged_app_init"] = shipped_init_ver
                checked_extra["staged_app_ui_settings"] = shipped_ui_ver
                for err_msg in ares.get("errors") or []:
                    findings.append({"surface": "staged_app_archive", "error": err_msg})
                if shipped_init_ver != canonical:
                    findings.append({
                        "surface": "staged_app:maya_app/__init__.py",
                        "expected": canonical,
                        "found": shipped_init_ver,
                        "error": f"staged app __version__ {shipped_init_ver!r} != VERSION {canonical!r}",
                    })
                if shipped_ui_ver != canonical:
                    findings.append({
                        "surface": "staged_app:web/settings.js",
                        "expected": canonical,
                        "found": shipped_ui_ver,
                        "error": f"staged app UI version {shipped_ui_ver!r} != VERSION {canonical!r}",
                    })
                app_full_valid = bool(ares.get("ok")) and (shipped_init_ver == canonical) and (shipped_ui_ver == canonical)
            except (OSError, zipfile.BadZipFile) as exc:
                findings.append({"surface": "staged_app_archive", "error": f"failed inspecting staged app archive: {exc}"})

    checked_extra["staged_app_inventory_valid"] = "exact" if app_full_valid else "invalid"
    checked_extra["staged_index_channel"] = str(doc.get("channel") or "")
    checked_extra["staged_index_dry_run"] = str(doc.get("dry_run"))
    checked_extra["staged_index_ephemeral_key"] = str(bool(doc.get("ephemeral_key", False)))
    checked_extra["staged_index_platform"] = str(doc.get("platform") or "")
    return checked_extra, findings


def _canonical_index_sha256(raw: bytes, root: Path) -> str:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from maya_app.install.crypto import canonical_json_bytes, strict_json_loads

    obj = strict_json_loads(raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("index.json root must be a JSON object")
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


_MAX_STREAMED_BUNDLE_BYTES: int = 2 * 1024 * 1024 * 1024
_MAX_TAR_MEMBERS: int = 50000


def _decode_detached_sig_bytes(sig_path: Path) -> bytes:
    import base64 as _b64
    import stat

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(sig_path, flags), "rb") as fh:
        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise ValueError("detached signature must be a regular file")
        raw_sig = fh.read(4097)
    if len(raw_sig) > 4096:
        raise ValueError("oversized detached signature")
    if len(raw_sig) == 64:
        return raw_sig
    sig_text = raw_sig.decode("ascii").strip()
    if sig_text.startswith("hex:"):
        sig_text = sig_text[4:].strip()
    elif sig_text.startswith(("base64:", "b64:")):
        sig_text = sig_text.split(":", 1)[1].strip()
    if len(sig_text) == 128 and all(c in "0123456789abcdefABCDEF" for c in sig_text):
        return bytes.fromhex(sig_text)
    padded = sig_text + ("=" * ((4 - len(sig_text) % 4) % 4))
    sig_bytes = _b64.b64decode(padded, validate=True)
    if len(sig_bytes) != 64:
        raise ValueError(f"expected 64-byte Ed25519 signature, got {len(sig_bytes)} bytes")
    return sig_bytes


_MAX_OUTER_INSTALLER_VERIFY_BYTES = _MAX_STREAMED_BUNDLE_BYTES  # 2 GiB, including the wrapper and trailer
_MAX_WRAPPER_HEADER_BYTES = 65536
_LINUX_SIGNATURE_MAGIC = b"\nMAYA-ED25519-V1:"
_LINUX_TRAILER_SIZE = len(_LINUX_SIGNATURE_MAGIC) + 64


def _verify_file_detached_ed25519_with_key(
    file_path: Path,
    sig_bytes: bytes,
    cand_keys: Sequence[Any],
    *,
    max_bytes: int = _MAX_OUTER_INSTALLER_VERIFY_BYTES,
    file_obj: Optional[Any] = None,
    signed_size: Optional[int] = None,
) -> Tuple[str, str]:
    """Verify detached Ed25519 signature over ``file_path`` (or an already-open ``file_obj``) returning ``(backend, key_hex)`` (A16 / L1 P2-01 / N25)."""
    import mmap as _mmap
    from maya_app.install.crypto import (
        SignatureError,
        normalize_ed25519_public_key,
        verify_ed25519_with_backend,
    )

    st = os.fstat(file_obj.fileno()) if file_obj is not None else file_path.stat()
    if st.st_size <= 0:
        raise ValueError("installer container is empty")
    if st.st_size > max_bytes:
        raise ValueError(
            f"installer container size {st.st_size} exceeds bounded outer verification cap ({max_bytes} bytes)"
        )

    length = st.st_size if signed_size is None else signed_size
    if not 0 < length <= st.st_size:
        raise ValueError("invalid installer signed prefix length")

    # Prefer zero-heap-copy mmap verification when cryptography backend is available and not forced pure.
    force_pure = str(os.environ.get("MAYA_ED25519_FORCE_PURE", "")).strip().lower() in ("1", "true", "yes")
    if not force_pure:
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
            from cryptography.exceptions import InvalidSignature

            if file_obj is not None:
                with _mmap.mmap(file_obj.fileno(), length, access=_mmap.ACCESS_READ) as mm:
                    for pk in cand_keys:
                        raw_pk = normalize_ed25519_public_key(pk)
                        try:
                            Ed25519PublicKey.from_public_bytes(raw_pk).verify(sig_bytes, mm)
                            return "cryptography", raw_pk.hex().lower()
                        except InvalidSignature:
                            continue
                return "", ""
            with file_path.open("rb") as fh:
                with _mmap.mmap(fh.fileno(), length, access=_mmap.ACCESS_READ) as mm:
                    for pk in cand_keys:
                        raw_pk = normalize_ed25519_public_key(pk)
                        try:
                            Ed25519PublicKey.from_public_bytes(raw_pk).verify(sig_bytes, mm)
                            return "cryptography", raw_pk.hex().lower()
                        except InvalidSignature:
                            continue
            return "", ""
        except (ImportError, TypeError):
            # Older cryptography releases require bytes instead of mmap.
            pass

    # Bounded fallback (already strictly capped at max_bytes before allocation!).
    if file_obj is not None:
        file_obj.seek(0)
        container_bytes = file_obj.read(length)
    else:
        with file_path.open("rb") as fh:
            container_bytes = fh.read(length)
    if len(container_bytes) != length:
        raise ValueError("truncated installer signed prefix")
    for pk in cand_keys:
        try:
            raw_pk = normalize_ed25519_public_key(pk)
            be = verify_ed25519_with_backend(pk, container_bytes, sig_bytes)
            if be:
                return be, raw_pk.hex().lower()
        except SignatureError:
            continue
    return "", ""


def _verify_file_detached_ed25519(
    file_path: Path,
    sig_bytes: bytes,
    cand_keys: Sequence[Any],
    *,
    max_bytes: int = _MAX_OUTER_INSTALLER_VERIFY_BYTES,
) -> str:
    be, _kh = _verify_file_detached_ed25519_with_key(file_path, sig_bytes, cand_keys, max_bytes=max_bytes)
    return be


def _inspect_linux_installer_bounded_with_runtime(
    li_p: Path,
    canonical: str,
    *,
    root: Optional[Path] = None,
    staged_index_canon_sha: Optional[str] = None,
    public_key: Optional[Any] = None,
    expected_platform: Optional[str] = None,
    allow_loopback_urls: bool = False,
    require_production: bool = True,
    max_outer_bytes: int = _MAX_OUTER_INSTALLER_VERIFY_BYTES,
    max_streamed_bytes: int = _MAX_STREAMED_BUNDLE_BYTES,
    max_tar_members: int = _MAX_TAR_MEMBERS,
) -> Tuple[Dict[str, Optional[str]], List[Dict[str, Any]], Optional[Dict[str, str]]]:
    """Verify authentic build-installer.sh wrapper, bounded outer Ed25519 signature, complete unique TAR payload,
    install.py, app tree/wheel, bundled runtime/* inventory, and real manager.py bundle verification on ONE open
    file handle with outer size and streamed member caps enforced BEFORE payload reads (A16 / L1 P2-01 / N25)."""
    import stat as _stat
    import tempfile as _tempfile

    eff_root = root if root is not None else REPO_ROOT
    if str(eff_root) not in sys.path:
        sys.path.insert(0, str(eff_root))
    checked: Dict[str, Optional[str]] = {}
    findings: List[Dict[str, Any]] = []
    runtime_hashes_result: Optional[Dict[str, str]] = None
    try:
        if not li_p.is_file() or li_p.is_symlink():
            findings.append({"surface": "linux_installer", "error": f"built Linux installer missing or symlinked: {li_p}"})
            return checked, findings, None
    except OSError as exc:
        findings.append({"surface": "linux_installer:stat", "error": f"failed inspecting Linux installer path: {exc}"})
        return checked, findings, None

    # N25: Open the installer ONCE and verify fstat size against max_outer_bytes BEFORE reading a single byte!
    open_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    if hasattr(os, "O_NOFOLLOW"):
        open_flags |= os.O_NOFOLLOW
    try:
        inst_fd = os.open(str(li_p), open_flags)
    except OSError as exc:
        findings.append({"surface": "linux_installer:open", "error": f"failed opening Linux installer: {exc}"})
        return checked, findings, None

    with os.fdopen(inst_fd, "rb", closefd=True) as inst_fh:
        try:
            inst_st = os.fstat(inst_fh.fileno())
            if not _stat.S_ISREG(inst_st.st_mode):
                findings.append({"surface": "linux_installer:stat", "error": f"built Linux installer is not a regular file: {li_p}"})
                return checked, findings, None
            inst_size = int(inst_st.st_size)
        except OSError as exc:
            findings.append({"surface": "linux_installer:stat", "error": f"failed fstat on Linux installer: {exc}"})
            return checked, findings, None
        if inst_size <= 0 or inst_size > max_outer_bytes:
            findings.append({
                "surface": "linux_installer:size",
                "error": f"built Linux installer size {inst_size} out of bounded verification range (1..{max_outer_bytes})",
            })
            return checked, findings, None

        # Stream-locate standalone \n__MAYA_PAYLOAD_BELOW__\n marker while capturing bounded wrapper script (<= 64 KiB)
        # and streaming the payload SHA-256 in 64 KiB chunks on the SAME open handle.
        marker = b"\n__MAYA_PAYLOAD_BELOW__\n"
        payload_offset = -1
        wrapper_buf = bytearray()
        wrapper_too_large = False
        h = hashlib.sha256()
        embedded_sig = None
        payload_end = inst_size
        try:
            if inst_size > _LINUX_TRAILER_SIZE:
                inst_fh.seek(inst_size - _LINUX_TRAILER_SIZE)
                trailer = inst_fh.read(_LINUX_TRAILER_SIZE)
                if trailer.startswith(_LINUX_SIGNATURE_MAGIC):
                    embedded_sig = trailer[len(_LINUX_SIGNATURE_MAGIC):]
                    payload_end -= _LINUX_TRAILER_SIZE
            inst_fh.seek(0)
            buf = b""
            pos = 0
            total_outer_read = 0
            while True:
                chunk = inst_fh.read(min(65536, payload_end - total_outer_read))
                if not chunk:
                    break
                total_outer_read += len(chunk)
                if total_outer_read > max_outer_bytes:
                    findings.append({
                        "surface": "linux_installer:size",
                        "error": f"built Linux installer exceeded bounded outer verification cap ({max_outer_bytes} bytes) during read",
                    })
                    return checked, findings, None
                combined = buf + chunk
                idx = combined.find(marker)
                if idx >= 0:
                    payload_offset = pos - len(buf) + idx + len(marker)
                    pre_end = combined[:idx]
                    keep_from = len(buf)
                    # Add only newly arrived bytes before marker
                    added_pre = pre_end[keep_from:] if idx >= keep_from else b""
                    if idx < keep_from:
                        del wrapper_buf[len(wrapper_buf) - (keep_from - idx) :]
                    elif len(wrapper_buf) + len(added_pre) <= _MAX_WRAPPER_HEADER_BYTES:
                        wrapper_buf.extend(added_pre)
                    else:
                        wrapper_too_large = True
                    tail = combined[idx + len(marker) :]
                    if tail:
                        h.update(tail)
                    break
                if len(wrapper_buf) + len(chunk) <= _MAX_WRAPPER_HEADER_BYTES:
                    wrapper_buf.extend(chunk)
                else:
                    wrapper_too_large = True
                pos += len(chunk)
                buf = combined[-(len(marker) - 1) :] if len(combined) >= len(marker) else combined
            if payload_offset >= 0:
                while True:
                    chunk = inst_fh.read(min(65536, payload_end - total_outer_read))
                    if not chunk:
                        break
                    total_outer_read += len(chunk)
                    if total_outer_read > max_outer_bytes:
                        findings.append({
                            "surface": "linux_installer:size",
                            "error": f"built Linux installer exceeded bounded outer verification cap ({max_outer_bytes} bytes) during payload hash",
                        })
                        return checked, findings, None
                    h.update(chunk)
                if total_outer_read != payload_end or os.fstat(inst_fh.fileno()).st_size != inst_size:
                    raise ValueError("installer size changed during verification")
        except (OSError, ValueError) as exc:
            findings.append({"surface": "linux_installer:payload", "error": f"failed streaming Linux installer payload: {exc}"})
            return checked, findings, None

        if payload_offset < 0:
            header_txt = wrapper_buf.decode("utf-8", errors="replace")
            inst_ver = _extract_first(header_txt, r'^INSTALLER_VERSION="([^"]+)"')
            if inst_ver is not None:
                checked["linux_installer:INSTALLER_VERSION"] = inst_ver
                if inst_ver != canonical:
                    findings.append({
                        "surface": "linux_installer:INSTALLER_VERSION",
                        "expected": canonical,
                        "found": inst_ver,
                        "error": f"built Linux installer INSTALLER_VERSION {inst_ver!r} != VERSION {canonical!r}",
                    })
            findings.append({"surface": "linux_installer:payload", "error": "Linux installer missing __MAYA_PAYLOAD_BELOW__ payload marker"})
            return checked, findings, None
        if wrapper_too_large:
            findings.append({"surface": "linux_installer:wrapper", "error": f"Linux installer shell wrapper exceeds {_MAX_WRAPPER_HEADER_BYTES} bytes"})
            return checked, findings, None

        header_txt = wrapper_buf.decode("utf-8", errors="replace")
        inst_ver = _extract_first(header_txt, r'^INSTALLER_VERSION="([^"]+)"')
        exp_payload_sha = _extract_first(header_txt, r'^EXPECTED_PAYLOAD_SHA256="([0-9a-fA-F]{64})"')
        allow_dev_val = _extract_first(header_txt, r'^BUILD_ALLOW_DEV="([01])"')
        checked["linux_installer:INSTALLER_VERSION"] = inst_ver
        checked["linux_installer:BUILD_ALLOW_DEV"] = allow_dev_val
        if inst_ver != canonical:
            findings.append({
                "surface": "linux_installer:INSTALLER_VERSION",
                "expected": canonical,
                "found": inst_ver,
                "error": f"built Linux installer INSTALLER_VERSION {inst_ver!r} != VERSION {canonical!r}",
            })
        if require_production and allow_dev_val != "0":
            findings.append({
                "surface": "linux_installer:BUILD_ALLOW_DEV",
                "expected": "0",
                "found": allow_dev_val,
                "error": f"built Linux installer has BUILD_ALLOW_DEV={allow_dev_val!r} (production requires '0')",
            })
        if not exp_payload_sha:
            findings.append({
                "surface": "linux_installer:EXPECTED_PAYLOAD_SHA256",
                "expected": "64-hex SHA-256",
                "found": None,
                "error": "built Linux installer header missing EXPECTED_PAYLOAD_SHA256",
            })
            return checked, findings, None

        # A16 / L1 P2-01 / N22: Compare wrapper header directly against authentic build-installer.sh template
        # (using resolved eff_root so root=None works!) AND compare embedded PINNED_ED25519_PUBKEYS against
        # selected distribution public keys!
        wrapper_ok = False
        wrapper_err = "built Linux installer does not match authentic packaging/linux/build-installer.sh wrapper template"
        embedded_pubkeys_raw: Optional[str] = None
        embedded_pubkeys_list: List[str] = []
        builder_sh = eff_root / "packaging" / "linux" / "build-installer.sh"
        try:
            builder_ok = builder_sh.is_file() and not builder_sh.is_symlink()
        except OSError as exc:
            builder_ok = False
            wrapper_err = f"failed inspecting authentic wrapper template {builder_sh}: {exc}"
        if builder_ok:
            try:
                b_txt = builder_sh.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                b_txt = ""
                wrapper_err = f"failed reading authentic wrapper template {builder_sh}: {exc}"
            body_marker = "cat >> \"$OUT_FILE\" <<'HEADER_BODY_EOF'\n"
            body_end_marker = "\n__MAYA_PAYLOAD_BELOW__\nHEADER_BODY_EOF"
            b_start = b_txt.find(body_marker)
            b_end = b_txt.find(body_end_marker, b_start + len(body_marker)) if b_start >= 0 else -1
            if b_start >= 0 and b_end > b_start:
                expected_body = b_txt[b_start + len(body_marker) : b_end]
                hdr_lines = header_txt.splitlines(keepends=True)
                # Authentic prefix is exactly 11 lines ending with BUILD_ALLOW_DEV="0" or "1".
                if len(hdr_lines) >= 12:
                    prefix_lines = [ln.rstrip("\r\n") for ln in hdr_lines[:11]]
                    actual_body = "".join(hdr_lines[11:])
                    m_ver = re.match(r'^INSTALLER_VERSION="([^"]+)"$', prefix_lines[6])
                    m_sha = re.match(r'^EXPECTED_PAYLOAD_SHA256="([0-9a-fA-F]{64})"$', prefix_lines[7])
                    m_pk = re.match(r'^PINNED_ED25519_PUBKEYS="([0-9a-fA-F,]+)"$', prefix_lines[8])
                    m_ra = re.match(r'^DEFAULT_REQUIRE_AUTH="([01])"$', prefix_lines[9])
                    m_dev = re.match(r'^BUILD_ALLOW_DEV="([01])"$', prefix_lines[10])
                    if m_pk is not None:
                        embedded_pubkeys_raw = m_pk.group(1)
                        parts_pk = embedded_pubkeys_raw.split(",")
                        if parts_pk and all(re.fullmatch(r"[0-9a-fA-F]{64}", p) for p in parts_pk):
                            embedded_pubkeys_list = [p.lower() for p in parts_pk]
                    prefix_fixed_ok = (
                        prefix_lines[0] == "#!/bin/sh"
                        and prefix_lines[1] == f"# MayaEngine v{canonical} single-file per-user Linux installer (zero root/git/compiler required)."
                        and prefix_lines[2] == "set -eu"
                        and prefix_lines[3] == "export PYTHONUTF8=1"
                        and prefix_lines[4] == "export PYTHONIOENCODING=utf-8"
                        and prefix_lines[5] == "export PYTHONDONTWRITEBYTECODE=1"
                        and m_ver is not None and m_ver.group(1) == canonical
                        and m_sha is not None and m_sha.group(1).lower() == exp_payload_sha.lower()
                        and bool(embedded_pubkeys_list)
                        and m_ra is not None
                        and m_dev is not None
                    )
                    if prefix_fixed_ok and require_production:
                        if m_ra.group(1) != "1" or m_dev.group(1) != "0":
                            prefix_fixed_ok = False
                            wrapper_err = "production Linux installer must have DEFAULT_REQUIRE_AUTH=\"1\" and BUILD_ALLOW_DEV=\"0\""
                    if prefix_fixed_ok:
                        if actual_body == expected_body:
                            wrapper_ok = True
                        else:
                            wrapper_err = "built Linux installer wrapper body diverges from authentic packaging/linux/build-installer.sh template"
        else:
            if not wrapper_err.startswith("failed inspecting"):
                wrapper_err = f"cannot verify Linux installer wrapper: missing {builder_sh}"

        # A16 / L1 P2-01: Resolve selected distribution public keys and require exact agreement with embedded
        # PINNED_ED25519_PUBKEYS in the wrapper header AND with the detached Ed25519 sidecar verification!
        selected_dist_keys: List[Any] = []
        selected_dist_key_hexes: List[str] = []
        try:
            from maya_app.install.crypto import normalize_ed25519_public_key
            from maya_app.install.repo_identity import get_trusted_public_keys

            key_input = get_trusted_public_keys(public_key)
            selected_dist_keys = (
                list(key_input.values())
                if isinstance(key_input, Mapping)
                else (list(key_input) if isinstance(key_input, (list, tuple)) else [key_input])
            )
            selected_dist_key_hexes = [normalize_ed25519_public_key(k).hex().lower() for k in selected_dist_keys]
        except Exception as exc:
            findings.append({
                "surface": "linux_installer:pinned_pubkeys",
                "error": f"failed resolving selected distribution public keys: {exc}",
            })

        if selected_dist_key_hexes:
            if not embedded_pubkeys_list or set(embedded_pubkeys_list) != set(selected_dist_key_hexes):
                wrapper_ok = False
                checked["linux_installer:pinned_pubkeys_verified"] = "mismatch"
                findings.append({
                    "surface": "linux_installer:pinned_pubkeys",
                    "expected": ",".join(sorted(set(selected_dist_key_hexes))),
                    "found": embedded_pubkeys_raw,
                    "error": "embedded PINNED_ED25519_PUBKEYS in Linux installer wrapper disagrees with selected distribution public keys",
                })
            else:
                checked["linux_installer:pinned_pubkeys_verified"] = "exact"

        checked["linux_installer:wrapper_verified"] = "exact" if wrapper_ok else "invalid"
        if not wrapper_ok and not any(f.get("surface") == "linux_installer:pinned_pubkeys" for f in findings):
            findings.append({
                "surface": "linux_installer:wrapper",
                "error": wrapper_err,
            })

        # Verify every available signature on the same bounded handle, before opening the TAR.
        # The embedded signature covers the prefix. The detached one covers the entire file.
        sig_path = li_p.parent / f"{li_p.name}.sig"
        try:
            signatures = []
            if embedded_sig is not None:
                signatures.append(("embedded", embedded_sig, payload_end))
            try:
                sidecar = sig_path.lstat()
            except FileNotFoundError:
                sidecar = None
            if sidecar is not None:
                if not _stat.S_ISREG(sidecar.st_mode):
                    raise ValueError("detached signature is symlinked or not a regular file")
                signatures.append(("detached", _decode_detached_sig_bytes(sig_path), inst_size))
            if not signatures:
                checked["linux_installer:signature_verified"] = "missing"
                if require_production or allow_dev_val == "0":
                    raise ValueError("production installer requires an embedded or detached Ed25519 signature")
            signer = None
            for kind, sig_bytes, signed_size in signatures:
                backend, key_hex = _verify_file_detached_ed25519_with_key(
                    li_p, sig_bytes, selected_dist_keys, max_bytes=max_outer_bytes,
                    file_obj=inst_fh, signed_size=signed_size,
                )
                if not backend:
                    raise ValueError(f"{kind} Ed25519 signature verification failed")
                if embedded_pubkeys_list and key_hex not in embedded_pubkeys_list:
                    raise ValueError(f"{kind} signature key absent from PINNED_ED25519_PUBKEYS")
                if signer is not None and signer != key_hex:
                    raise ValueError("installer signatures have different signers")
                signer = key_hex
                checked[f"linux_installer:{kind}_signature_verified"] = "exact"
                checked["linux_installer:signature_verified"] = "exact"
                checked["linux_installer:ed25519_backend"] = backend
        except Exception as exc:
            if checked.get("linux_installer:signature_verified") != "missing":
                checked["linux_installer:signature_verified"] = "invalid"
            findings.append({
                "surface": "linux_installer:signature",
                "error": f"failed verifying Ed25519 signature for {li_p.name}: {exc}",
            })
            return checked, findings, None

        actual_payload_sha = h.hexdigest()
        checked["linux_installer:payload_sha256"] = actual_payload_sha
        if actual_payload_sha != exp_payload_sha.lower():
            findings.append({
                "surface": "linux_installer:payload_sha256",
                "expected": exp_payload_sha.lower(),
                "found": actual_payload_sha,
                "error": "Linux installer embedded payload SHA-256 disagrees with header EXPECTED_PAYLOAD_SHA256",
            })
            return checked, findings, None

        # A16 / L1 P2-01 / N25: Scan the COMPLETE embedded TAR payload on the SAME open handle inst_fh,
        # enforcing member count + cumulative streamed byte caps, collecting runtime/* hashes inside this
        # SINGLE bounded pass, and verifying install.py, app/, and release-bundle.zip!
        import tarfile as _tarfile
        from maya_app.install.manager import InstallManager
        from maya_app.install.repo_identity import get_trusted_public_keys
        from maya_app.resources import validate_app_directory

        try:
            with _tempfile.TemporaryDirectory(prefix="maya-ver-bundle-") as td_raw:
                td_path = Path(td_raw)
                bundle_tmp = td_path / "release-bundle.zip"
                app_extract_dir = td_path / "extracted_app"
                seen_tar_names: set[str] = set()
                duplicate_tar_names: List[str] = []
                collected_rt_hashes: Dict[str, str] = {}
                bundle_count = 0
                has_install_py = False
                install_py_nonempty = False
                install_py_authentic = False
                expected_install_py_sha: Optional[str] = None
                ref_install_py = eff_root / "packaging" / "linux" / "install.py"
                try:
                    if ref_install_py.is_file() and not ref_install_py.is_symlink():
                        expected_install_py_sha = hashlib.sha256(ref_install_py.read_bytes()).hexdigest()
                except OSError as exc:
                    findings.append({
                        "surface": "linux_installer:install_py",
                        "error": f"failed reading reference install.py {ref_install_py}: {exc}",
                    })
                tar_total_extracted = 0
                tar_member_count = 0
                tar_layout_ok = True

                inst_fh.seek(payload_offset)
                with _tarfile.open(fileobj=inst_fh, mode="r|gz") as tf:
                    def _drain_skipped_member(member: Any, label_name: str) -> bool:
                        nonlocal tar_total_extracted, tar_layout_ok
                        if member.size < 0 or (tar_total_extracted + member.size) > max_streamed_bytes:
                            findings.append({
                                "surface": "linux_installer:tar_layout",
                                "error": f"TAR member {label_name!r} exceeds bounded payload stream cap ({max_streamed_bytes} bytes)",
                            })
                            tar_layout_ok = False
                            return False
                        if member.isfile():
                            ext_fh = tf.extractfile(member)
                            if ext_fh is None:
                                tar_total_extracted += member.size
                            else:
                                drained = 0
                                while True:
                                    dchunk = ext_fh.read(65536)
                                    if not dchunk:
                                        break
                                    drained += len(dchunk)
                                    if (tar_total_extracted + drained) > max_streamed_bytes or drained > member.size:
                                        findings.append({
                                            "surface": "linux_installer:tar_layout",
                                            "error": f"TAR member {label_name!r} exceeded bounded payload stream cap ({max_streamed_bytes} bytes)",
                                        })
                                        tar_layout_ok = False
                                        return False
                                if drained != member.size:
                                    findings.append({
                                        "surface": "linux_installer:tar_layout",
                                        "error": f"TAR member {label_name!r} truncated ({drained} != {member.size})",
                                    })
                                    tar_layout_ok = False
                                    return False
                                tar_total_extracted += drained
                        elif member.size > 0:
                            tar_total_extracted += member.size
                        return True

                    for m in tf:
                        tar_member_count += 1
                        if tar_member_count > max_tar_members:
                            findings.append({
                                "surface": "linux_installer:tar_layout",
                                "error": f"Linux installer payload TAR exceeds bounded member limit ({max_tar_members})",
                            })
                            tar_layout_ok = False
                            return checked, findings, None
                        raw_name = m.name
                        if raw_name in (".", "./"):
                            if not m.isdir():
                                if not _drain_skipped_member(m, raw_name):
                                    return checked, findings, None
                            continue
                        norm_m = raw_name
                        while norm_m.startswith("./"):
                            norm_m = norm_m[2:]
                        norm_m = norm_m.rstrip("/")
                        if not norm_m:
                            if not m.isdir():
                                if not _drain_skipped_member(m, raw_name):
                                    return checked, findings, None
                            continue
                        parts = Path(norm_m).parts
                        if norm_m.startswith("/") or "\\" in norm_m or ".." in parts:
                            findings.append({
                                "surface": "linux_installer:tar_layout",
                                "error": f"unsafe TAR member path in Linux installer: {raw_name!r}",
                            })
                            tar_layout_ok = False
                            if not _drain_skipped_member(m, raw_name):
                                return checked, findings, None
                            continue
                        if m.issym() or m.islnk() or not (m.isfile() or m.isdir()):
                            findings.append({
                                "surface": "linux_installer:tar_layout",
                                "error": f"disallowed non-regular/symlink TAR member in Linux installer: {raw_name!r}",
                            })
                            tar_layout_ok = False
                            if not _drain_skipped_member(m, raw_name):
                                return checked, findings, None
                            continue
                        if norm_m in seen_tar_names:
                            duplicate_tar_names.append(norm_m)
                            tar_layout_ok = False
                            if not m.isdir():
                                if not _drain_skipped_member(m, norm_m):
                                    return checked, findings, None
                            continue
                        seen_tar_names.add(norm_m)

                        if m.isdir():
                            continue
                        if m.size < 0 or (tar_total_extracted + m.size) > max_streamed_bytes:
                            findings.append({
                                "surface": "linux_installer:tar_layout",
                                "error": f"TAR member {norm_m!r} exceeds bounded payload stream cap ({max_streamed_bytes} bytes)",
                            })
                            tar_layout_ok = False
                            return checked, findings, None

                        if norm_m == "install.py":
                            has_install_py = True
                            install_py_nonempty = m.size > 0
                            extracted = tf.extractfile(m)
                            if extracted is None:
                                findings.append({
                                    "surface": "linux_installer:install_py",
                                    "error": "embedded install.py could not be streamed from payload tar",
                                })
                                tar_layout_ok = False
                            else:
                                ih = hashlib.sha256()
                                i_written = 0
                                while True:
                                    ichunk = extracted.read(65536)
                                    if not ichunk:
                                        break
                                    i_written += len(ichunk)
                                    if (tar_total_extracted + i_written) > max_streamed_bytes or i_written > m.size:
                                        findings.append({
                                            "surface": "linux_installer:install_py",
                                            "error": "embedded install.py exceeded declared/bounded stream size",
                                        })
                                        tar_layout_ok = False
                                        return checked, findings, None
                                    ih.update(ichunk)
                                tar_total_extracted += i_written
                                if i_written != m.size:
                                    findings.append({
                                        "surface": "linux_installer:install_py",
                                        "error": f"embedded install.py truncated ({i_written} != {m.size})",
                                    })
                                    tar_layout_ok = False
                                elif expected_install_py_sha is None:
                                    findings.append({
                                        "surface": "linux_installer:install_py",
                                        "error": f"missing reference packaging/linux/install.py under {eff_root}",
                                    })
                                    tar_layout_ok = False
                                elif ih.hexdigest() != expected_install_py_sha:
                                    findings.append({
                                        "surface": "linux_installer:install_py",
                                        "expected": expected_install_py_sha,
                                        "found": ih.hexdigest(),
                                        "error": "embedded install.py does not match authentic packaging/linux/install.py (rejects inert or tampered entry script)",
                                    })
                                    tar_layout_ok = False
                                else:
                                    install_py_authentic = True
                        elif norm_m == "release-bundle.zip":
                            bundle_count += 1
                            if bundle_count > 1:
                                tar_layout_ok = False
                                continue
                            if m.size <= 0 or (tar_total_extracted + m.size) > max_streamed_bytes:
                                findings.append({
                                    "surface": "linux_installer:release_bundle",
                                    "error": f"embedded release-bundle.zip invalid size {m.size}",
                                })
                                return checked, findings, None
                            extracted = tf.extractfile(m)
                            if extracted is None:
                                findings.append({
                                    "surface": "linux_installer:release_bundle",
                                    "error": "embedded release-bundle.zip could not be streamed from payload tar",
                                })
                                return checked, findings, None
                            written = 0
                            with bundle_tmp.open("wb") as b_out:
                                while True:
                                    bchunk = extracted.read(65536)
                                    if not bchunk:
                                        break
                                    written += len(bchunk)
                                    if (tar_total_extracted + written) > max_streamed_bytes or written > m.size:
                                        findings.append({
                                            "surface": "linux_installer:release_bundle",
                                            "error": "embedded release-bundle.zip exceeded declared/bounded stream size",
                                        })
                                        return checked, findings, None
                                    b_out.write(bchunk)
                            if written != m.size:
                                findings.append({
                                    "surface": "linux_installer:release_bundle",
                                    "error": f"embedded release-bundle.zip truncated ({written} != {m.size})",
                                })
                                return checked, findings, None
                            tar_total_extracted += written
                        elif norm_m.startswith("app/"):
                            rel_under_app = norm_m[len("app/"):]
                            dest_f = app_extract_dir / rel_under_app
                            dest_f.parent.mkdir(parents=True, exist_ok=True)
                            extracted = tf.extractfile(m)
                            if extracted is None:
                                findings.append({
                                    "surface": "linux_installer:app_payload",
                                    "error": f"failed reading app TAR member {norm_m!r}",
                                })
                                tar_layout_ok = False
                                continue
                            written = 0
                            with dest_f.open("wb") as a_out:
                                while True:
                                    achunk = extracted.read(65536)
                                    if not achunk:
                                        break
                                    written += len(achunk)
                                    if (tar_total_extracted + written) > max_streamed_bytes or written > m.size:
                                        findings.append({
                                            "surface": "linux_installer:app_payload",
                                            "error": f"app TAR member {norm_m!r} exceeded declared/bounded size",
                                        })
                                        tar_layout_ok = False
                                        return checked, findings, None
                                    a_out.write(achunk)
                            if written != m.size:
                                findings.append({
                                    "surface": "linux_installer:app_payload",
                                    "error": f"app TAR member {norm_m!r} truncated ({written} != {m.size})",
                                })
                                tar_layout_ok = False
                            tar_total_extracted += written
                        elif norm_m.startswith("runtime/"):
                            extracted = tf.extractfile(m)
                            if extracted is None:
                                findings.append({
                                    "surface": "linux_installer:runtime_payload",
                                    "error": f"failed reading runtime TAR member {norm_m!r}",
                                })
                                tar_layout_ok = False
                                continue
                            rh = hashlib.sha256()
                            r_written = 0
                            while True:
                                rchunk = extracted.read(65536)
                                if not rchunk:
                                    break
                                r_written += len(rchunk)
                                if (tar_total_extracted + r_written) > max_streamed_bytes or r_written > m.size:
                                    findings.append({
                                        "surface": "linux_installer:runtime_payload",
                                        "error": f"runtime TAR member {norm_m!r} exceeded declared/bounded stream size",
                                    })
                                    tar_layout_ok = False
                                    return checked, findings, None
                                rh.update(rchunk)
                            if r_written != m.size:
                                findings.append({
                                    "surface": "linux_installer:runtime_payload",
                                    "error": f"runtime TAR member {norm_m!r} truncated ({r_written} != {m.size})",
                                })
                                tar_layout_ok = False
                                continue
                            tar_total_extracted += r_written
                            collected_rt_hashes[norm_m] = rh.hexdigest()
                        else:
                            # N25: Account for EVERY regular TAR member (including skipped members like
                            # MayaEngine.desktop or extra files) inside the cumulative max_streamed_bytes cap!
                            extracted = tf.extractfile(m)
                            if extracted is None:
                                tar_total_extracted += m.size
                            else:
                                other_read = 0
                                while True:
                                    ochunk = extracted.read(65536)
                                    if not ochunk:
                                        break
                                    other_read += len(ochunk)
                                    if (tar_total_extracted + other_read) > max_streamed_bytes or other_read > m.size:
                                        findings.append({
                                            "surface": "linux_installer:tar_layout",
                                            "error": f"TAR member {norm_m!r} exceeded bounded payload stream cap ({max_streamed_bytes} bytes)",
                                        })
                                        tar_layout_ok = False
                                        return checked, findings, None
                                if other_read != m.size:
                                    findings.append({
                                        "surface": "linux_installer:tar_layout",
                                        "error": f"TAR member {norm_m!r} truncated ({other_read} != {m.size})",
                                    })
                                    tar_layout_ok = False
                                    return checked, findings, None
                                tar_total_extracted += other_read

                if duplicate_tar_names:
                    findings.append({
                        "surface": "linux_installer:tar_layout",
                        "error": f"Linux installer payload TAR contains duplicate member(s): {', '.join(sorted(set(duplicate_tar_names))[:5])}",
                    })
                    tar_layout_ok = False
                if not (has_install_py and install_py_nonempty and install_py_authentic):
                    if not (has_install_py and install_py_nonempty):
                        findings.append({
                            "surface": "linux_installer:tar_layout",
                            "error": "Linux installer payload TAR missing non-empty install.py entrypoint",
                        })
                    tar_layout_ok = False
                checked["linux_installer:install_py_verified"] = "exact" if install_py_authentic else "invalid"
                checked["linux_installer:runtime_files_count"] = str(len(collected_rt_hashes))
                # A16 / L1 P2-01: packaging/linux/install.py requires an actual app/maya_app directory!
                if not (app_extract_dir / "maya_app").is_dir():
                    findings.append({
                        "surface": "linux_installer:app_payload",
                        "error": "Linux installer payload TAR missing required app/maya_app/ directory (wheel-only app/ is rejected)",
                    })
                    tar_layout_ok = False
                else:
                    app_vres = validate_app_directory(
                        app_extract_dir,
                        label=f"{li_p.name}!app/",
                        expected_version=canonical,
                        check_record_hashes=True,
                        extract_hashes=False,
                        allow_wheel=False,
                    )
                    if not app_vres["ok"] or app_vres.get("layout") != "direct_tree":
                        errs_app = app_vres.get("errors") or [f"unexpected app/ layout {app_vres.get('layout')!r} (expected direct_tree)"]
                        findings.append({
                            "surface": "linux_installer:app_payload",
                            "error": f"Linux installer embedded app/ payload invalid: {'; '.join(errs_app[:4])}",
                        })
                        tar_layout_ok = False

                checked["linux_installer:tar_layout_verified"] = "exact" if tar_layout_ok else "invalid"
                if tar_layout_ok:
                    runtime_hashes_result = dict(collected_rt_hashes)

                if bundle_count != 1:
                    findings.append({
                        "surface": "linux_installer:release_bundle",
                        "error": f"Linux installer payload expected exactly 1 release-bundle.zip (found {bundle_count})",
                    })
                    return checked, findings, runtime_hashes_result

                mgr = InstallManager(
                    td_path / "verify-data",
                    public_key=get_trusted_public_keys(public_key),
                    production=require_production,
                    expected_platform=expected_platform,
                    allow_loopback_urls=allow_loopback_urls,
                )
                try:
                    bplan = mgr.inspect_bundle_release_plan(
                        bundle_tmp,
                        public_key=get_trusted_public_keys(public_key),
                        verify_member_digests=True,
                    )
                except Exception as exc:
                    findings.append({
                        "surface": "linux_installer:bundle_verify",
                        "error": f"installer embedded release-bundle.zip failed real manager verification: {exc}",
                    })
                    return checked, findings, runtime_hashes_result

                b_idx_canon_sha = str(bplan.get("index_canon_sha256") or "")
                checked["linux_installer:bundle_index_canon_sha256"] = b_idx_canon_sha
                checked["linux_installer:bundle_members_verified"] = str(len(bplan.get("members") or {}))
                if staged_index_canon_sha is not None:
                    if b_idx_canon_sha != staged_index_canon_sha:
                        findings.append({
                            "surface": "linux_installer:bundle_index_canon_sha256",
                            "expected": staged_index_canon_sha,
                            "found": b_idx_canon_sha,
                            "error": "Linux installer embedded release-bundle.zip index.json does not match staged release index.json",
                        })
                    else:
                        checked["linux_installer:payload_match"] = "exact"
                else:
                    checked["linux_installer:payload_match"] = "bundle_verified"
        except (OSError, _tarfile.TarError, zipfile.BadZipFile) as exc:
            findings.append({"surface": "linux_installer:payload_inspect", "error": f"failed inspecting Linux installer payload bundle: {exc}"})

        return checked, findings, runtime_hashes_result


def _inspect_linux_installer_bounded(
    li_p: Path,
    canonical: str,
    *,
    root: Optional[Path] = None,
    staged_index_canon_sha: Optional[str] = None,
    public_key: Optional[Any] = None,
    expected_platform: Optional[str] = None,
    allow_loopback_urls: bool = False,
    require_production: bool = True,
    max_outer_bytes: int = _MAX_OUTER_INSTALLER_VERIFY_BYTES,
    max_streamed_bytes: int = _MAX_STREAMED_BUNDLE_BYTES,
    max_tar_members: int = _MAX_TAR_MEMBERS,
) -> Tuple[Dict[str, Optional[str]], List[Dict[str, Any]]]:
    """Backwards-compatible 2-tuple wrapper around ``_inspect_linux_installer_bounded_with_runtime`` (A16 / L1 P2-01 / N25)."""
    chk, fnd, _rt = _inspect_linux_installer_bounded_with_runtime(
        li_p,
        canonical,
        root=root,
        staged_index_canon_sha=staged_index_canon_sha,
        public_key=public_key,
        expected_platform=expected_platform,
        allow_loopback_urls=allow_loopback_urls,
        require_production=require_production,
        max_outer_bytes=max_outer_bytes,
        max_streamed_bytes=max_streamed_bytes,
        max_tar_members=max_tar_members,
    )
    return chk, fnd


def check_version_consistency(
    root: Path,
    *,
    signed_index_path: Optional[Path] = None,
    staged_release_dir: Optional[Path] = None,
    public_key: Optional[Any] = None,
    expected_platform: Optional[str] = None,
    allow_loopback_urls: bool = False,
    binary_version: Optional[str] = None,
    core_bin: Optional[Path] = None,
    linux_installer_path: Optional[Path] = None,
    release_gate: bool = False,
    production_index: bool = True,
    require_distribution_approval: bool = False,
    readonly_snapshot: bool = False,
) -> Dict[str, Any]:
    """Compare VERSION against all packaging, application, UI, signed-index, staged-release, installer, and binary surfaces (A16 / P2-01)."""
    findings: List[Dict[str, Any]] = []
    version_file = root / "VERSION"
    try:
        bad_ver_file = version_file.is_symlink() or not version_file.is_file()
    except OSError as exc:
        return {
            "passed": False,
            "mode": "release_gate" if release_gate else "source_only",
            "release_approved": False,
            "canonical_version": None,
            "checked": {},
            "findings": [{"surface": "VERSION", "error": f"unable to inspect VERSION file: {exc}"}],
        }
    if bad_ver_file:
        return {
            "passed": False,
            "mode": "release_gate" if release_gate else "source_only",
            "release_approved": False,
            "canonical_version": None,
            "checked": {},
            "findings": [{"surface": "VERSION", "error": "missing or symlinked VERSION file"}],
        }
    try:
        canonical = version_file.read_bytes().decode("utf-8", errors="strict").strip()
    except (OSError, UnicodeDecodeError) as exc:
        return {
            "passed": False,
            "mode": "release_gate" if release_gate else "source_only",
            "release_approved": False,
            "canonical_version": None,
            "checked": {},
            "findings": [{"surface": "VERSION", "error": f"unable to read VERSION: {exc}"}],
        }
    if not re.match(r"^\d+\.\d+\.\d+(?:[-+][A-Za-z0-9._-]+)?$", canonical):
        return {
            "passed": False,
            "mode": "release_gate" if release_gate else "source_only",
            "release_approved": False,
            "canonical_version": canonical,
            "checked": {},
            "findings": [{"surface": "VERSION", "error": f"invalid semantic version {canonical!r}"}],
        }

    checked: Dict[str, Optional[str]] = {"VERSION": canonical}

    surfaces = [
        ("pyproject.toml", r'^version\s*=\s*"([^"]+)"'),
        ("maya_app/__init__.py", r'^__version__\s*=\s*"([^"]+)"'),
        ("maya_app/cli.py", r'print\("MayaEngine\s+([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9._-]+)?)"\)'),
        ("maya_app/launch.py", r'print\("MayaEngine\s+([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9._-]+)?)"\)'),
        ("maya_app/install/gui.py", r'MayaEngine\s+v([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9._-]+)?)\s+Setup'),
        ("maya_app/serve/http_server.py", r'maya_version:\s*str\s*=\s*"([^"]+)"'),
        ("maya_app/web/settings.js", r'\|\|\s*"v([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9._-]+)?)"'),
        ("packaging/windows/MayaEngine.iss", r'^#define\s+MyAppVersion\s+"([^"]+)"'),
        ("packaging/windows/build-installer.ps1", r'MayaEngine-Setup-([0-9]+\.[0-9]+\.[0-9]+)-win-x64\.exe'),
        ("packaging/windows/install-per-user.ps1", r'^\s*version\s*=\s*"([^"]+)"'),
        ("packaging/linux/build-installer.sh", r'^VERSION="([^"]+)"'),
        ("packaging/linux/install.py", r'^\s*"version":\s*"([^"]+)"'),
    ]

    for rel, pat in surfaces:
        p = root / rel
        try:
            is_f = p.is_file()
        except OSError as exc:
            checked[rel] = None
            findings.append({"surface": rel, "error": f"unable to inspect {rel}: {exc}"})
            continue
        if not is_f:
            checked[rel] = None
            findings.append({"surface": rel, "error": f"missing file {rel}"})
            continue
        try:
            found = _extract_first(p.read_text(encoding="utf-8", errors="replace"), pat)
        except OSError as exc:
            checked[rel] = None
            findings.append({"surface": rel, "error": f"unable to read {rel}: {exc}"})
            continue
        checked[rel] = found
        if found != canonical:
            findings.append({
                "surface": rel,
                "expected": canonical,
                "found": found,
                "error": f"version mismatch in {rel}: expected {canonical!r}, found {found!r}",
            })

    # Verify Inno Setup 4-part numeric VersionInfoVersion=<major>.<minor>.<patch>.0
    iss_path = root / "packaging/windows/MayaEngine.iss"
    try:
        iss_ok = iss_path.is_file()
    except OSError as exc:
        iss_ok = False
        findings.append({"surface": "packaging/windows/MayaEngine.iss", "error": f"unable to inspect MayaEngine.iss: {exc}"})
    if iss_ok:
        try:
            iss_txt = iss_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            iss_txt = None
            findings.append({"surface": "packaging/windows/MayaEngine.iss", "error": f"unable to read MayaEngine.iss: {exc}"})
        if iss_txt is not None:
            vi = _extract_first(iss_txt, r"^VersionInfoVersion=([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)")
            base_xyz = canonical.split("-", 1)[0].split("+", 1)[0]
            exp_vi = f"{base_xyz}.0"
            checked["MayaEngine.iss:VersionInfoVersion"] = vi
            if vi != exp_vi:
                findings.append({
                    "surface": "packaging/windows/MayaEngine.iss:VersionInfoVersion",
                    "expected": exp_vi,
                    "found": vi,
                    "error": f"VersionInfoVersion mismatch: expected {exp_vi!r}, found {vi!r}",
                })

    # L1 P2-01: Verify Linux build-installer.sh checks effective --version override against VERSION and embeds INSTALLER_VERSION.
    linux_build_sh = root / "packaging/linux/build-installer.sh"
    try:
        lsh_ok = linux_build_sh.is_file()
    except OSError as exc:
        lsh_ok = False
        findings.append({"surface": "packaging/linux/build-installer.sh", "error": f"unable to inspect build-installer.sh: {exc}"})
    if lsh_ok:
        try:
            sh_txt = linux_build_sh.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            sh_txt = None
            findings.append({"surface": "packaging/linux/build-installer.sh", "error": f"unable to read build-installer.sh: {exc}"})
        if sh_txt is not None:
            usage_v = _extract_first(sh_txt, r"--version\s+([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9._-]+)?)")
            checked["build-installer.sh:usage_version"] = usage_v
            if usage_v != canonical:
                findings.append({
                    "surface": "packaging/linux/build-installer.sh:usage_version",
                    "expected": canonical,
                    "found": usage_v,
                    "error": f"build-installer.sh usage --version {usage_v!r} != VERSION {canonical!r}",
                })
            if 'INSTALLER_VERSION="${VERSION}"' not in sh_txt or "CANONICAL_VERSION" not in sh_txt:
                findings.append({
                    "surface": "packaging/linux/build-installer.sh:effective_override",
                    "expected": "CANONICAL_VERSION check + INSTALLER_VERSION",
                    "found": None,
                    "error": "build-installer.sh must enforce effective --version against VERSION and embed INSTALLER_VERSION",
                })

    # A16 / L1 P2-01 / I01 / N15: In release_gate mode, BOTH --staged-release-dir AND real inspected --core-bin are MANDATORY!
    # Acquire ONE shared generation reader lease spanning the entire staged-release inspection and guard all byte reads!
    staged_index_sha: Optional[str] = None
    staged_index_canon_sha: Optional[str] = None
    if staged_release_dir is not None:
        import contextlib as _ctxlib

        s_dir = Path(staged_release_dir)
        try:
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            from tools.maya_core_release_pack import acquire_stage_generation_lease

            with _ctxlib.ExitStack() as _lease_stack:
                s_eff_dir: Optional[Path] = None
                try:
                    s_eff_dir = _lease_stack.enter_context(
                        acquire_stage_generation_lease(s_dir, readonly_snapshot=readonly_snapshot)
                    )
                except Exception as exc:
                    findings.append({
                        "surface": "staged_release_dir",
                        "error": f"failed resolving staged release generation: {exc}",
                    })
                    s_eff_dir = None
                if s_eff_dir is not None:
                    s_idx_p = s_eff_dir / "index.json"
                    try:
                        s_idx_is_file = s_idx_p.is_file() and not s_idx_p.is_symlink()
                    except OSError as exc:
                        s_idx_is_file = False
                        findings.append({
                            "surface": "staged_release_dir:index.json",
                            "error": f"failed inspecting staged index.json: {exc}",
                        })
                    if s_idx_is_file:
                        try:
                            s_idx_bytes = s_idx_p.read_bytes()
                        except OSError as exc:
                            findings.append({
                                "surface": "staged_release_dir:index.json",
                                "error": f"failed reading staged index.json: {exc}",
                            })
                            s_idx_bytes = None
                        if s_idx_bytes is not None:
                            staged_index_sha = hashlib.sha256(s_idx_bytes).hexdigest()
                            checked["staged_index_sha256"] = staged_index_sha
                            try:
                                staged_index_canon_sha = _canonical_index_sha256(s_idx_bytes, root)
                                checked["staged_index_canon_sha256"] = staged_index_canon_sha
                            except Exception as exc:
                                findings.append({
                                    "surface": "staged_release_dir:index.json",
                                    "error": f"invalid staged index.json: {exc}",
                                })
                    s_checked, s_findings = _inspect_staged_release_versions(
                        root,
                        s_eff_dir,
                        canonical,
                        core_bin=core_bin,
                        public_key=public_key,
                        expected_platform=expected_platform,
                        allow_loopback_urls=allow_loopback_urls,
                        production_index=production_index,
                    )
                    checked.update(s_checked)
                    findings.extend(s_findings)
                    if signed_index_path is None:
                        checked["signed_index"] = s_checked.get("staged_signed_index")
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            findings.append({
                "surface": "staged_release_dir",
                "error": f"staged release inspection I/O error: {exc}",
            })
    elif release_gate:
        checked["staged_release_dir"] = None
        findings.append({
            "surface": "staged_release_dir",
            "expected": canonical,
            "found": None,
            "error": "release gate requires --staged-release-dir tying signed index, core archive, and app UI to one release",
        })

    li_runtime_hashes: Optional[Dict[str, str]] = None
    if linux_installer_path is not None:
        li_checked, li_findings, li_runtime_hashes = _inspect_linux_installer_bounded_with_runtime(
            Path(linux_installer_path),
            canonical,
            root=root,
            staged_index_canon_sha=staged_index_canon_sha,
            public_key=public_key,
            expected_platform=(expected_platform or checked.get("staged_index_platform")),
            allow_loopback_urls=allow_loopback_urls,
            require_production=bool(production_index),
        )
        checked.update(li_checked)
        findings.extend(li_findings)
    elif require_distribution_approval:
        findings.append({
            "surface": "linux_installer",
            "error": "distribution approval requires --linux-installer with a valid Ed25519 signature and verified bundle",
        })

    # Verify signed index using the production verified index reader; if BOTH --signed-index and
    # --staged-release-dir are passed, require byte-for-byte equality (A16)!
    if signed_index_path is not None:
        si_p = Path(signed_index_path)
        idx_ver, idx_findings = _verify_signed_index_version(
            root,
            si_p,
            canonical,
            public_key=public_key,
            expected_platform=expected_platform,
            allow_loopback_urls=allow_loopback_urls,
            production=production_index,
        )
        checked["signed_index"] = idx_ver
        findings.extend(idx_findings)
        try:
            si_is_file = si_p.is_file() and not si_p.is_symlink()
        except OSError as exc:
            si_is_file = False
            findings.append({
                "surface": "signed_index",
                "error": f"failed inspecting --signed-index {si_p}: {exc}",
            })
        if staged_index_sha is not None and si_is_file:
            try:
                si_sha = hashlib.sha256(si_p.read_bytes()).hexdigest()
                checked["signed_index_sha256"] = si_sha
                if si_sha != staged_index_sha:
                    findings.append({
                        "surface": "signed_index_vs_staged_release_dir",
                        "expected": staged_index_sha,
                        "found": si_sha,
                        "error": "supplied --signed-index bytes do not match --staged-release-dir/index.json byte-for-byte",
                    })
            except OSError as exc:
                findings.append({
                    "surface": "signed_index",
                    "error": f"failed reading --signed-index {si_p}: {exc}",
                })
    elif release_gate and staged_release_dir is None:
        checked["signed_index"] = None

    # A16 / L1 P2-01: ALWAYS inspect real --core-bin when release_gate=True AND check native binary header!
    probed_binary_ver: Optional[str] = None
    core_bin_sha: Optional[str] = None
    core_bin_is_native: bool = False
    if core_bin is not None:
        cb = Path(core_bin)
        try:
            cb_missing = (not cb.is_file()) or cb.is_symlink()
        except OSError as exc:
            cb_missing = True
            findings.append({"surface": "core_bin", "error": f"failed inspecting core binary {cb}: {exc}"})
        if cb_missing:
            if not any(f.get("surface") == "core_bin" for f in findings):
                findings.append({"surface": "core_bin", "error": f"core binary missing or symlinked: {cb}"})
        else:
            from maya_app.install import release_index as _ri

            try:
                cb_bytes = cb.read_bytes()
            except OSError as exc:
                findings.append({"surface": "core_bin", "error": f"failed reading core binary {cb}: {exc}"})
                cb_bytes = None
            if cb_bytes is not None:
                core_bin_sha = hashlib.sha256(cb_bytes).hexdigest()
                checked["core_bin_sha256"] = core_bin_sha
                target_plat = expected_platform or checked.get("staged_index_platform") or _ri.current_platform_id()
                core_bin_is_native = bool(
                    not _ri.is_placeholder_payload(cb_bytes)
                    and _ri.has_native_binary_magic(cb_bytes, target_plat)
                )
                checked["core_bin_native_magic"] = "exact" if core_bin_is_native else "non_native"
                try:
                    proc = subprocess.run([str(cb), "--version"], capture_output=True, text=True, timeout=10.0, check=False)
                    out = (proc.stdout or proc.stderr or "").strip()
                    m_bv = re.search(r"v?([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9._-]+)?)", out)
                    if proc.returncode != 0 or not m_bv:
                        findings.append({"surface": "core_bin", "error": f"core binary --version failed: rc={proc.returncode} out={out!r}"})
                    else:
                        probed_binary_ver = m_bv.group(1).strip().lstrip("v")
                        checked["core_bin"] = probed_binary_ver
                        if probed_binary_ver != canonical:
                            findings.append({
                                "surface": "core_bin",
                                "expected": canonical,
                                "found": probed_binary_ver,
                                "error": f"core binary --version {probed_binary_ver!r} != VERSION {canonical!r}",
                            })
                except (OSError, subprocess.SubprocessError) as exc:
                    findings.append({"surface": "core_bin", "error": f"failed to query core binary --version: {exc}"})
    elif release_gate:
        checked["core_bin"] = None
        findings.append({
            "surface": "core_bin",
            "expected": canonical,
            "found": None,
            "error": "release gate requires real inspected --core-bin (caller --binary-version assertion alone cannot approve a release)",
        })

    caller_bv = binary_version.strip().lstrip("v") if isinstance(binary_version, str) and binary_version.strip() else None
    if caller_bv is not None and probed_binary_ver is not None and caller_bv != probed_binary_ver:
        findings.append({
            "surface": "binary_version_vs_core_bin",
            "expected": probed_binary_ver,
            "found": caller_bv,
            "error": f"contradictory evidence: caller --binary-version {caller_bv!r} disagrees with probed --core-bin {probed_binary_ver!r}",
        })

    eff_binary_ver = probed_binary_ver if probed_binary_ver is not None else caller_bv
    if eff_binary_ver is not None:
        checked["binary_version"] = eff_binary_ver
        if eff_binary_ver != canonical and probed_binary_ver is None:
            findings.append({
                "surface": "binary_version",
                "expected": canonical,
                "found": eff_binary_ver,
                "error": f"binary version {eff_binary_ver!r} != VERSION {canonical!r}",
            })

    passed = len(findings) == 0
    is_real_prod_index = (
        bool(production_index)
        and checked.get("staged_index_channel") == "production"
        and checked.get("staged_index_dry_run") == "False"
        and checked.get("staged_index_ephemeral_key") == "False"
        and not allow_loopback_urls
    )
    # A16 / L1 P2-01: Explicitly separate stage_approved vs installer_approved vs distribution_approved!
    stage_approved = bool(
        release_gate
        and passed
        and is_real_prod_index
        and core_bin is not None
        and core_bin_is_native
        and staged_release_dir is not None
        and probed_binary_ver == canonical
        and checked.get("staged_core_binary_match") == "exact"
        and checked.get("staged_app_inventory_valid") == "exact"
    )
    installer_findings = [f for f in findings if str(f.get("surface") or "").startswith("linux_installer")]
    installer_approved = bool(
        linux_installer_path is not None
        and len(installer_findings) == 0
        and checked.get("linux_installer:INSTALLER_VERSION") == canonical
        and checked.get("linux_installer:wrapper_verified") == "exact"
        and checked.get("linux_installer:tar_layout_verified") == "exact"
        and checked.get("linux_installer:payload_match") == "exact"
        and checked.get("linux_installer:signature_verified") == "exact"
        and checked.get("linux_installer:BUILD_ALLOW_DEV") == "0"
    )
    distribution_approved = bool(stage_approved and installer_approved)
    release_approved = distribution_approved if (require_distribution_approval or linux_installer_path is not None) else stage_approved
    return {
        "passed": passed,
        "mode": "distribution_gate" if require_distribution_approval else ("release_gate" if release_gate else "source_only"),
        "stage_approved": stage_approved,
        "installer_approved": installer_approved,
        "distribution_approved": distribution_approved,
        "release_approved": release_approved,
        "canonical_version": canonical,
        "checked": checked,
        "findings": findings,
        "linux_installer_runtime_hashes": li_runtime_hashes,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Cross-surface version consistency gate for MayaEngine (A16 / P2-01 / R3-15)")
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root")
    ap.add_argument("--signed-index", type=Path, default=None, help="Signed release index JSON verified with production verifier")
    ap.add_argument("--staged-release-dir", type=Path, default=None, help="Staged release directory tying index, binary, and app UI together (required for --release-gate)")
    ap.add_argument("--public-key", default=None, help="Optional Ed25519 public key hex/path override for index verification")
    ap.add_argument("--expected-platform", default=None, help="Expected target platform for signed index verification")
    ap.add_argument("--binary-version", default=None, help="Optional binary version string (cannot substitute for --core-bin in --release-gate)")
    ap.add_argument("--core-bin", type=Path, default=None, help="Native maya-core binary path to query via --version (required for --release-gate)")
    ap.add_argument("--linux-installer", type=Path, default=None, help="Built Linux installer .sh with embedded or detached Ed25519 authentication")
    ap.add_argument("--release-gate", action="store_true", help="Require verified staged release dir, real core-bin, signed index, and UI surfaces")
    ap.add_argument("--require-distribution-approval", action="store_true", help="Require full distribution approval including signed installer container")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = ap.parse_args(argv)

    eff_release_gate = bool(args.release_gate or args.require_distribution_approval)
    mode_str = "distribution_gate" if args.require_distribution_approval else ("release_gate" if eff_release_gate else "source_only")

    def _emit_cli_input_error(surface: str, msg: str) -> int:
        err_res = {
            "passed": False,
            "mode": mode_str,
            "stage_approved": False,
            "installer_approved": False,
            "distribution_approved": False,
            "release_approved": False,
            "canonical_version": None,
            "checked": {},
            "findings": [{"surface": surface, "error": msg}],
        }
        if args.json:
            print(json.dumps(err_res, indent=2))
        else:
            print(f"VERSION CONSISTENCY FAIL (1 finding(s)):")
            print(f"  [{surface}] {msg}")
        return 1

    pub_key: Any = None
    if args.public_key:
        pk_raw = str(args.public_key).strip()
        pk_p = Path(pk_raw)
        try:
            if pk_p.is_dir():
                return _emit_cli_input_error("public_key", f"--public-key path is a directory: {pk_p}")
            if pk_p.exists() or pk_p.is_symlink():
                pub_key = pk_p.read_bytes().decode("utf-8", errors="strict").strip()
            else:
                pub_key = pk_raw
        except (OSError, UnicodeDecodeError) as exc:
            return _emit_cli_input_error("public_key", f"unable to read --public-key file {pk_p}: {exc}")

    try:
        res = check_version_consistency(
            args.root,
            signed_index_path=args.signed_index,
            staged_release_dir=args.staged_release_dir,
            public_key=pub_key,
            expected_platform=args.expected_platform,
            binary_version=args.binary_version,
            core_bin=args.core_bin,
            linux_installer_path=args.linux_installer,
            release_gate=eff_release_gate,
            require_distribution_approval=bool(args.require_distribution_approval),
        )
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return _emit_cli_input_error("check_version_consistency", f"input read error: {exc}")
    # A16 / L1 P2-01: In release/distribution gate mode, CLI exit status MUST reflect requested approval!
    if args.require_distribution_approval:
        ok_exit = bool(res["passed"] and res.get("distribution_approved"))
    elif eff_release_gate:
        ok_exit = bool(res["passed"] and res.get("release_approved"))
    else:
        ok_exit = bool(res["passed"])

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        if ok_exit:
            print(
                f"VERSION CONSISTENCY PASS: {res['canonical_version']} across {len(res['checked'])} surface(s) "
                f"(stage_approved={res.get('stage_approved')}, distribution_approved={res.get('distribution_approved')})"
            )
        else:
            print(
                f"VERSION CONSISTENCY FAIL ({len(res['findings'])} finding(s), "
                f"stage_approved={res.get('stage_approved')}, distribution_approved={res.get('distribution_approved')}):"
            )
            for f in res["findings"]:
                print(f"  - {f['surface']}: {f['error']}")
    return 0 if ok_exit else 1


if __name__ == "__main__":
    raise SystemExit(main())
