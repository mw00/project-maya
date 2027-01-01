#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/LEGACY_RETIREMENT_CHECKLIST.md
"""H38 Cutover Retirement & Clean-Tree Hygiene Gate.

Automated checks supporting both retirement options (retain out-of-scope legacy
models vs full 1a retirement) plus clean-tree hygiene and repo
rename URL verification:
  1. --check-hygiene:
     Always enforced on the live tree. Rejects hardcoded developer home paths
     (/home/<user>/, /Users/<user>/, C:\\Users\\<user>\\) inside active
     maya-core Python tests, maya_app/, and tools/maya_core_*.py (with opt-in
     --include-docs and --include-cpp-tests for full pre-cutover cleanup audits).
  2. --check-retired <model_id ... | all> [--retirement-mode retain-out-of-scope|full-1a]:
     - retain-out-of-scope (default): enforces ZERO leftover legacy-engine
       directories/files/references for the named 6-model in-scope legacy
       engine(s) while explicitly preserving retained out-of-scope legacy trees
       (mm3, ling, qwen38, glm53-744b, ik2-small).
     - full-1a: enforces ZERO leftover legacy src/* engine directories (all 16
       legacy trees), ZERO legacy engine binaries, and ZERO legacy
       codename references across the live repo tree.
  3. --check-project-maya-urls [--url-scope core|all]:
     Audits live repo files for stale project-maya URLs/references before or
     after the mw00/project-maya -> mw00/MayaEngine repository rename.
"""

from __future__ import annotations

import argparse
import configparser
import contextlib
import email.parser
import hashlib
import io
import json
import os
import re
import sys
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LEGACY_CODENAME = "str" + "ata"
RETIREMENT_MODES: Tuple[str, ...] = ("retain-out-of-scope", "full-1a")
RETIREMENT_GATE_CHECKS: Tuple[str, ...] = (
    "check_hygiene",
    "check_retired",
    "check_project_maya_urls",
    "inspect_installed_tree",
)
RETIREMENT_SCAN_SCOPES: Tuple[str, ...] = ("hygiene", "retired", "urls", "installed_tree")

# Exact installer-generated file categories verified by SHA-256 against install_manifest.json (L1 P1-05 / N10).
# NO broad location-only exemptions for runtime/* or bin/*: every file outside maya_app/ MUST match
# the installation receipt's exact generated path + SHA-256 inventory (or verified managed release data)!
_INSTALLER_RECEIPT_EXACT_FILES = frozenset({
    "install_manifest.json",
    ".prefix.lock",
})
_INSTALLER_KNOWN_GENERATED_STATIC = frozenset({
    "uninstall.py",
    "uninstall.ps1",
    "launcher.pyw",
    "maya-engine.png",
    "maya-engine.ico",
    "bin/maya",
    "bin/maya-gui",
    "bin/maya.cmd",
    "bin/maya-gui.cmd",
    "share/applications/maya-engine.desktop",
})
_INSTALLER_DIST_INFO_RE = re.compile(r"^(?:app/)?maya_engine-[A-Za-z0-9._+-]+\.dist-info/[^/]+$")
_SHA256_64_RE = re.compile(r"^[0-9a-f]{64}$")
_IN_SCOPE_MODULE_DIR_NAMES = frozenset({"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"})


def _receipt_is_windows(receipt_doc: Mapping[str, Any]) -> bool:
    """Determine whether ``receipt_doc`` was produced by the Windows installer (L1 P1-08 / N24)."""
    plat = str(receipt_doc.get("platform", "")).strip().lower()
    if plat:
        if plat.startswith("win"):
            return True
        if plat.startswith(("linux", "posix", "darwin", "mac")):
            return False
    owned_h_map = receipt_doc.get("owned_file_hashes") if isinstance(receipt_doc.get("owned_file_hashes"), dict) else {}
    return (
        bool(receipt_doc.get("install_dir"))
        or "uninstall.ps1" in owned_h_map
        or "launcher.pyw" in owned_h_map
    )


def _normalize_receipt_path_for_os(raw_path: str, *, is_win: bool) -> str:
    """Normalize an absolute path strictly in the receipt's own OS path format (L1 P1-08)."""
    import ntpath as _ntpath
    import posixpath as _posixpath

    s = str(raw_path or "").strip()
    if is_win:
        norm = _ntpath.normpath(s.replace("/", "\\"))
        if len(norm) == 2 and norm[1] == ":":
            norm += "\\"
        return norm.lower()
    return _posixpath.normpath(s)


def _paths_equal_for_receipt(path_a: str, path_b: str, *, is_win: bool) -> bool:
    """Compare two paths strictly in the receipt's own OS format (case-sensitive POSIX, case-insensitive Windows)."""
    return _normalize_receipt_path_for_os(path_a, is_win=is_win) == _normalize_receipt_path_for_os(
        path_b, is_win=is_win
    )


def _is_absolute_path_for_receipt(raw_path: str, *, is_win: bool) -> bool:
    """Return True ONLY when ``raw_path`` is an absolute normalized path in the receipt's own OS format (L1 P1-08).

    Rejects relative paths such as ``'.'``, ``'./data'``, or drive-relative Windows paths so receipts can
    never accidentally resolve against the checker's working directory.
    """
    from pathlib import PurePosixPath, PureWindowsPath

    s = str(raw_path or "").strip()
    if not s or "\x00" in s:
        return False
    if is_win:
        p = PureWindowsPath(s)
        if not p.is_absolute():
            return False
        segs = [seg for seg in re.split(r"[\\/]+", s) if seg]
        if any(seg in (".", "..") for seg in segs):
            return False
        return True
    if not s.startswith("/"):
        return False
    p = PurePosixPath(s)
    if not p.is_absolute():
        return False
    segs = [seg for seg in s.split("/") if seg]
    if any(seg in (".", "..") for seg in segs):
        return False
    return True


def _relative_subdir_portable(
    child_raw: str,
    base_raw: Optional[str],
    installed_tree: Path,
    *,
    is_win: bool = False,
) -> Optional[str]:
    """Compute a POSIX relative path for ``child_raw`` inside ``installed_tree`` / recorded ``base_raw`` (N21 / N24).

    - Linux/POSIX receipts (``is_win=False``) ALWAYS compare POSIX path components case-sensitively FIRST
      (never calling Windows case-insensitive ``Path.resolve().relative_to(...)`` on a Linux receipt!).
    - Case-insensitive Windows path comparison is applied ONLY when ``is_win=True``.
    """
    import posixpath as _posixpath

    c_str = child_raw.strip()
    if not c_str:
        return None
    if not is_win:
        # N24: ALWAYS compare POSIX path components case-sensitively BEFORE any host-native Path.resolve()!
        if isinstance(base_raw, str) and base_raw.strip():
            b_norm = _posixpath.normpath(base_raw.strip())
            c_norm = _posixpath.normpath(c_str)
            if c_norm == b_norm:
                return ""
            prefix_slash = "/" if b_norm == "/" else (b_norm.rstrip("/") + "/")
            if c_norm.startswith(prefix_slash):
                sub = c_norm[len(prefix_slash):].strip("/")
                parts = [p for p in sub.split("/") if p]
                if all(p not in (".", "..") for p in parts):
                    return "/".join(parts)
            # On Windows hosts, NEVER fall back to case-insensitive WindowsPath.resolve().relative_to(...)!
            if os.name == "nt":
                return None
        if os.name == "nt":
            # No base_raw on Windows host for a Linux receipt: compare normalized POSIX parts case-sensitively.
            t_posix = installed_tree.as_posix()
            if len(t_posix) >= 2 and t_posix[1] == ":":
                t_posix = t_posix[2:]
            b_norm = _posixpath.normpath(t_posix)
            c_norm = _posixpath.normpath(c_str)
            if c_norm == b_norm:
                return ""
            prefix_slash = "/" if b_norm == "/" else (b_norm.rstrip("/") + "/")
            if c_norm.startswith(prefix_slash):
                sub = c_norm[len(prefix_slash):].strip("/")
                parts = [p for p in sub.split("/") if p]
                if all(p not in (".", "..") for p in parts):
                    return "/".join(parts)
            return None
        try:
            tree_res = installed_tree.resolve()
            child_res = Path(c_str).resolve()
            t_parts = tree_res.parts
            c_parts = child_res.parts
            if len(c_parts) >= len(t_parts) and c_parts[: len(t_parts)] == t_parts:
                rel_parts = c_parts[len(t_parts) :]
                return "/".join(rel_parts)
        except (OSError, ValueError):
            pass
        return None

    # Windows receipt: try host resolution first on Windows, then case-insensitive Windows string comparison!
    if os.name == "nt":
        try:
            tree_res = installed_tree.resolve()
            rel = Path(c_str).resolve().relative_to(tree_res).as_posix()
            return "" if rel == "." else rel
        except (OSError, ValueError, NotImplementedError):
            pass
    if isinstance(base_raw, str) and base_raw.strip():
        b_norm = base_raw.strip().replace("\\", "/").rstrip("/")
        c_norm = c_str.replace("\\", "/").rstrip("/")
        if c_norm.lower() == b_norm.lower():
            return ""
        prefix_slash = b_norm.lower() + "/"
        if c_norm.lower().startswith(prefix_slash):
            sub = c_norm[len(prefix_slash):].strip("/")
            parts = [p for p in sub.split("/") if p]
            if all(p not in (".", "..") for p in parts):
                return "/".join(parts)
    if os.name != "nt":
        # Fallback if a test creates a Windows-platform receipt with POSIX temp paths on Linux!
        tree_res = installed_tree.resolve()
        try:
            rel = Path(c_str).resolve().relative_to(tree_res).as_posix()
            return "" if rel == "." else rel
        except (OSError, ValueError):
            pass
    return None


def _render_win_cmd_template_single_pass(tpl: str, replacements: Dict[str, str]) -> str:
    """Expand ALL template placeholders in ONE pass over the original template (N21).

    Prevents literal placeholder tokens inside substituted paths (such as ``D:\\Data\\$ResolvedPy``)
    from ever being expanded a second time.
    """
    keys = sorted(replacements.keys(), key=len, reverse=True)
    pat = re.compile("|".join(re.escape(k) for k in keys))
    expanded = pat.sub(lambda m: replacements[m.group(0)], tpl)
    return re.sub(r"\r?\n", "\r\n", expanded) + "\r\n"


def _is_self_referential_runtime_dir(runtime_dir: Path, installed_tree: Optional[Path]) -> bool:
    """Return True when ``runtime_dir`` overlaps ``installed_tree`` (cannot use installed prefix as its own reference) (L1 P1-05)."""
    if installed_tree is None:
        return False
    try:
        rt_res = runtime_dir.resolve()
        tree_res = installed_tree.resolve()
    except OSError:
        return False
    return rt_res == tree_res or tree_res in rt_res.parents or rt_res in tree_res.parents


def _normalize_win_arg_path(raw: str) -> str:
    """Match packaging/windows/install-per-user.ps1 Normalize-ArgPath trailing-backslash behavior (N21)."""
    s = raw.strip()
    if len(s) > 3 and s.endswith("\\"):
        s = s.rstrip("\\")
    elif len(s) > 1 and s.endswith("/") and not (len(s) == 3 and s[1] == ":"):
        s = s.rstrip("/")
    return s


def _extract_win_cmd_templates(install_ps1: Path) -> Tuple[str, str]:
    """Extract exact $MayaCmd and $MayaGuiCmd templates from packaging/windows/install-per-user.ps1 (N21)."""
    txt = install_ps1.read_bytes().decode("utf-8", errors="strict")

    def _extract_herestring(var_name: str) -> str:
        m = re.search(
            rf'\${re.escape(var_name)}\s*=\s*\(@"\r?\n(.*?)\r?\n"@\s*-replace\s*"`r\?`n",\s*"`r`n"\)\s*\+\s*"`r`n"',
            txt,
            re.DOTALL,
        )
        if not m:
            raise ValueError(f"missing ${var_name} template in {install_ps1}")
        return m.group(1)

    return _extract_herestring("MayaCmd"), _extract_herestring("MayaGuiCmd")


def _extract_runtime_hashes_from_dir(runtime_dir: Path) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    """Build independent distribution runtime digest map ``{'runtime/<rel>': sha256}`` from a runtime directory (L1 P1-05 / N15)."""
    out: Dict[str, str] = {}
    findings: List[Dict[str, Any]] = []
    try:
        is_bad = runtime_dir.is_symlink() or not runtime_dir.is_dir()
    except OSError as exc:
        findings.append({
            "kind": "read_error",
            "file": str(runtime_dir),
            "line": 0,
            "match": str(runtime_dir),
            "text": f"failed inspecting bundled runtime directory {runtime_dir}: {exc}",
        })
        return out, findings
    if is_bad:
        findings.append({
            "kind": "missing_mandatory_input",
            "file": str(runtime_dir),
            "line": 0,
            "match": str(runtime_dir),
            "text": f"bundled runtime directory missing, symlinked, or not a directory: {runtime_dir}",
        })
        return out, findings
    try:
        children = sorted(runtime_dir.rglob("*"))
    except OSError as exc:
        findings.append({
            "kind": "read_error",
            "file": str(runtime_dir),
            "line": 0,
            "match": str(runtime_dir),
            "text": f"failed listing distribution runtime directory {runtime_dir}: {exc}",
        })
        return out, findings
    for child in children:
        rel_sub = child.relative_to(runtime_dir).as_posix()
        rel_full = f"runtime/{rel_sub}"
        try:
            if child.is_symlink():
                findings.append({
                    "kind": "read_error",
                    "file": rel_full,
                    "line": 0,
                    "match": rel_full,
                    "text": f"symlink disallowed inside distribution runtime directory: {rel_full}",
                })
                continue
            if child.is_file():
                out[rel_full] = hashlib.sha256(child.read_bytes()).hexdigest()
        except OSError as exc:
            findings.append({
                "kind": "read_error",
                "file": rel_full,
                "line": 0,
                "match": rel_full,
                "text": f"failed reading distribution runtime file {rel_full}: {exc}",
            })
    return out, findings


def _extract_runtime_hashes_from_linux_installer(
    installer_path: Path,
    *,
    max_outer_bytes: int = 256 * 1024 * 1024,
    max_streamed_bytes: int = 2 * 1024 * 1024 * 1024,
    max_tar_members: int = 50000,
) -> Tuple[Optional[Dict[str, str]], List[Dict[str, Any]]]:
    """Bounded single-handle extraction of ``runtime/*`` SHA-256 inventory from a Linux installer (L1 P1-05 / N25).

    Enforces outer file size cap BEFORE reading any payload bytes and enforces member count + cumulative
    streamed byte caps during the TAR scan on the same open handle.
    """
    import stat as _stat

    findings: List[Dict[str, Any]] = []
    try:
        if installer_path.is_symlink() or not installer_path.is_file():
            findings.append({
                "kind": "read_error",
                "file": str(installer_path),
                "line": 0,
                "match": str(installer_path),
                "text": f"Linux installer missing or symlinked for runtime inventory extraction: {installer_path}",
            })
            return None, findings
    except OSError as exc:
        findings.append({
            "kind": "read_error",
            "file": str(installer_path),
            "line": 0,
            "match": str(installer_path),
            "text": f"failed inspecting Linux installer {installer_path}: {exc}",
        })
        return None, findings

    open_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    if hasattr(os, "O_NOFOLLOW"):
        open_flags |= os.O_NOFOLLOW
    try:
        fd = os.open(str(installer_path), open_flags)
    except OSError as exc:
        findings.append({
            "kind": "read_error",
            "file": str(installer_path),
            "line": 0,
            "match": str(installer_path),
            "text": f"failed opening Linux installer {installer_path}: {exc}",
        })
        return None, findings

    marker = b"\n__MAYA_PAYLOAD_BELOW__\n"
    payload_offset = -1
    try:
        with os.fdopen(fd, "rb", closefd=True) as fh:
            st = os.fstat(fh.fileno())
            if not _stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > max_outer_bytes:
                findings.append({
                    "kind": "read_error",
                    "file": str(installer_path),
                    "line": 0,
                    "match": "max_outer_bytes",
                    "text": f"Linux installer size {st.st_size} out of bounded verification range (1..{max_outer_bytes})",
                })
                return None, findings
            buf = b""
            pos = 0
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                if (pos + len(chunk)) > max_outer_bytes:
                    findings.append({
                        "kind": "read_error",
                        "file": str(installer_path),
                        "line": 0,
                        "match": "max_outer_bytes",
                        "text": f"Linux installer exceeded bounded outer size ({max_outer_bytes} bytes) during scan",
                    })
                    return None, findings
                combined = buf + chunk
                idx = combined.find(marker)
                if idx >= 0:
                    payload_offset = pos - len(buf) + idx + len(marker)
                    break
                pos += len(chunk)
                buf = combined[-(len(marker) - 1) :] if len(combined) >= len(marker) else combined
            if payload_offset < 0:
                findings.append({
                    "kind": "read_error",
                    "file": str(installer_path),
                    "line": 0,
                    "match": "__MAYA_PAYLOAD_BELOW__",
                    "text": f"Linux installer missing payload marker for runtime inventory extraction: {installer_path}",
                })
                return None, findings

            rt_hashes: Dict[str, str] = {}
            total_streamed = 0
            member_cnt = 0
            fh.seek(payload_offset)
            with tarfile.open(fileobj=fh, mode="r|gz") as tf:
                for m in tf:
                    member_cnt += 1
                    if member_cnt > max_tar_members:
                        findings.append({
                            "kind": "read_error",
                            "file": str(installer_path),
                            "line": 0,
                            "match": "max_tar_members",
                            "text": f"Linux installer TAR exceeded bounded member limit ({max_tar_members})",
                        })
                        return None, findings
                    if m.size < 0 or (total_streamed + m.size) > max_streamed_bytes:
                        findings.append({
                            "kind": "read_error",
                            "file": m.name,
                            "line": 0,
                            "match": "max_streamed_bytes",
                            "text": f"Linux installer TAR member {m.name!r} exceeds bounded stream cap ({max_streamed_bytes} bytes)",
                        })
                        return None, findings
                    raw_name = m.name
                    while raw_name.startswith("./"):
                        raw_name = raw_name[2:]
                    norm_m = raw_name.rstrip("/")
                    if not norm_m.startswith("runtime/"):
                        total_streamed += m.size if m.isfile() else 0
                        continue
                    if m.issym() or m.islnk():
                        findings.append({
                            "kind": "read_error",
                            "file": norm_m,
                            "line": 0,
                            "match": norm_m,
                            "text": f"disallowed symlink/hardlink under runtime/ in Linux installer: {norm_m}",
                        })
                        continue
                    if m.isfile():
                        ef = tf.extractfile(m)
                        if ef is None:
                            continue
                        h = hashlib.sha256()
                        r_read = 0
                        while True:
                            blk = ef.read(65536)
                            if not blk:
                                break
                            r_read += len(blk)
                            if (total_streamed + r_read) > max_streamed_bytes or r_read > m.size:
                                findings.append({
                                    "kind": "read_error",
                                    "file": norm_m,
                                    "line": 0,
                                    "match": "max_streamed_bytes",
                                    "text": f"runtime TAR member {norm_m!r} exceeded declared/bounded stream cap",
                                })
                                return None, findings
                            h.update(blk)
                        total_streamed += r_read
                        rt_hashes[norm_m] = h.hexdigest()
            return rt_hashes, findings
    except (OSError, tarfile.TarError) as exc:
        findings.append({
            "kind": "read_error",
            "file": str(installer_path),
            "line": 0,
            "match": str(installer_path),
            "text": f"failed extracting runtime inventory from Linux installer {installer_path}: {exc}",
        })
        return None, findings


def _derive_expected_static_outputs_from_receipt(
    installed_tree: Path,
    receipt_doc: Optional[Dict[str, Any]],
) -> Tuple[set[str], set[str], bool]:
    """Derive independent required static outputs and valid static paths from recorded installation choices (L1 P1-05 / N21).

    Returns ``(required_static_rels, allowed_custom_static_rels, runtime_declared)``.
    - NEVER lets a ``runtime/*`` row in ``owned_file_hashes`` self-enable ``runtime_declared``.
    - NEVER lets arbitrary ``owned_external`` entries self-extend the allowed static path set.
    - When ``runtime_bundled`` is True, requires the platform's bundled runtime Python executable.
    """
    required_rels: set[str] = set()
    allowed_custom_rels: set[str] = set()
    runtime_declared = False
    if not isinstance(receipt_doc, dict):
        return required_rels, allowed_custom_rels, runtime_declared

    owned_hashes = receipt_doc.get("owned_file_hashes") if isinstance(receipt_doc.get("owned_file_hashes"), dict) else {}
    is_win = (
        str(receipt_doc.get("platform") or "").lower().startswith("win")
        or "uninstall.ps1" in owned_hashes
        or "launcher.pyw" in owned_hashes
    )
    if is_win:
        required_rels.add("uninstall.ps1")
        required_rels.add("launcher.pyw")
        shim_names = ("maya.cmd", "maya-gui.cmd")
    else:
        required_rels.add("uninstall.py")
        shim_names = ("maya", "maya-gui")

    recorded_root = receipt_doc.get("install_dir") or receipt_doc.get("prefix")
    # Derive expected launcher shim paths strictly from recorded bin_dir (N24: case-insensitive ONLY for Windows!).
    bin_dir_raw = receipt_doc.get("bin_dir")
    if isinstance(bin_dir_raw, str) and bin_dir_raw.strip():
        bin_rel = _relative_subdir_portable(
            bin_dir_raw,
            recorded_root if isinstance(recorded_root, str) else None,
            installed_tree,
            is_win=is_win,
        )
        if bin_rel is not None:
            for sname in shim_names:
                srel = f"{bin_rel}/{sname}" if bin_rel else sname
                required_rels.add(srel)
                allowed_custom_rels.add(srel)

    # Derive expected in-prefix desktop entry strictly from recorded desktop_entry choice.
    desk_raw = receipt_doc.get("desktop_entry")
    if isinstance(desk_raw, str) and desk_raw.strip():
        drel = _relative_subdir_portable(
            desk_raw,
            recorded_root if isinstance(recorded_root, str) else None,
            installed_tree,
            is_win=is_win,
        )
        if drel is not None and drel:
            required_rels.add(drel)
            allowed_custom_rels.add(drel)

    # Runtime files under runtime/ are permitted ONLY when runtime_bundled is explicitly True,
    # and require the actual bundled runtime Python executable!
    if receipt_doc.get("runtime_bundled") is True:
        runtime_declared = True
        required_rels.add("runtime/python/python.exe" if is_win else "runtime/python/bin/python3")

    return required_rels, allowed_custom_rels, runtime_declared


def _derive_expected_distribution_static_hashes(
    root: Path,
    installed_tree: Path,
    receipt_doc: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    """Derive exact expected SHA-256 digests for installer-generated static files from distribution bytes + install choices (L1 P1-05 / N15 / N21).

    This map is computed INDEPENDENTLY of ``install_manifest.json``'s recorded digests so a tampered
    uninstaller/launcher plus a matching tampered receipt hash cannot self-validate. All reference-file
    reads are guarded inside structured findings (N15).
    """
    expected: Dict[str, str] = {}
    findings: List[Dict[str, Any]] = []
    if not isinstance(receipt_doc, dict):
        return expected, findings

    recorded_root = receipt_doc.get("install_dir") or receipt_doc.get("prefix")
    recorded_root_str = recorded_root if isinstance(recorded_root, str) else None
    owned_h_map = receipt_doc.get("owned_file_hashes") if isinstance(receipt_doc.get("owned_file_hashes"), dict) else {}
    is_win = (
        str(receipt_doc.get("platform") or "").lower().startswith("win")
        or "uninstall.ps1" in owned_h_map
        or "launcher.pyw" in owned_h_map
    )
    if is_win:
        ref_uninst = root / "packaging" / "windows" / "uninstall.ps1"
        try:
            if not ref_uninst.is_file() or ref_uninst.is_symlink():
                findings.append({
                    "kind": "missing_mandatory_input",
                    "file": "packaging/windows/uninstall.ps1",
                    "line": 0,
                    "match": "uninstall.ps1",
                    "text": f"missing Windows distribution uninstaller source: {ref_uninst}",
                })
            else:
                expected["uninstall.ps1"] = hashlib.sha256(ref_uninst.read_bytes()).hexdigest()
        except OSError as exc:
            findings.append({
                "kind": "read_error",
                "file": "packaging/windows/uninstall.ps1",
                "line": 0,
                "match": "uninstall.ps1",
                "text": f"failed reading Windows distribution uninstaller source {ref_uninst}: {exc}",
            })

        ref_pyw = root / "packaging" / "windows" / "launcher.pyw"
        try:
            if not ref_pyw.is_file() or ref_pyw.is_symlink():
                findings.append({
                    "kind": "missing_mandatory_input",
                    "file": "packaging/windows/launcher.pyw",
                    "line": 0,
                    "match": "launcher.pyw",
                    "text": f"missing Windows distribution launcher.pyw source: {ref_pyw}",
                })
            else:
                expected["launcher.pyw"] = hashlib.sha256(ref_pyw.read_bytes()).hexdigest()
        except OSError as exc:
            findings.append({
                "kind": "read_error",
                "file": "packaging/windows/launcher.pyw",
                "line": 0,
                "match": "launcher.pyw",
                "text": f"failed reading Windows distribution launcher.pyw source {ref_pyw}: {exc}",
            })

        # N21: Derive exact expected SHA-256 hashes for BOTH bin/maya.cmd and bin/maya-gui.cmd
        # using single-pass template expansion, UTF-8 without BOM, and Windows CRLF line endings!
        bin_dir_raw = receipt_doc.get("bin_dir")
        data_dir_raw = receipt_doc.get("data_dir")
        py_exe_raw = receipt_doc.get("python_exe")
        pyw_exe_raw = receipt_doc.get("pythonw_exe")
        bin_rel = (
            _relative_subdir_portable(bin_dir_raw, recorded_root_str, installed_tree, is_win=True)
            if isinstance(bin_dir_raw, str) and bin_dir_raw.strip()
            else "bin"
        )
        if bin_rel is not None:
            if not (isinstance(data_dir_raw, str) and data_dir_raw.strip() and isinstance(py_exe_raw, str) and py_exe_raw.strip()):
                findings.append({
                    "kind": "install_receipt_missing_field",
                    "file": "install_manifest.json",
                    "line": 0,
                    "match": "python_exe/data_dir",
                    "text": "Windows install_manifest.json requires recorded 'python_exe' and 'data_dir' to derive expected .cmd launcher bytes",
                })
            else:
                ref_inst_ps1 = root / "packaging" / "windows" / "install-per-user.ps1"
                try:
                    if not ref_inst_ps1.is_file() or ref_inst_ps1.is_symlink():
                        findings.append({
                            "kind": "missing_mandatory_input",
                            "file": "packaging/windows/install-per-user.ps1",
                            "line": 0,
                            "match": "install-per-user.ps1",
                            "text": f"missing Windows distribution installer template: {ref_inst_ps1}",
                        })
                    else:
                        maya_cmd_tpl, maya_gui_cmd_tpl = _extract_win_cmd_templates(ref_inst_ps1)
                        norm_dd = _normalize_win_arg_path(data_dir_raw)
                        resolved_py = py_exe_raw.strip()
                        if isinstance(pyw_exe_raw, str) and pyw_exe_raw.strip():
                            resolved_pyw = pyw_exe_raw.strip()
                        else:
                            # Backwards-compatible derivation for older receipts lacking pythonw_exe:
                            sep_ch = "\\" if "\\" in resolved_py else "/"
                            py_parent = resolved_py.rsplit(sep_ch, 1)[0] if sep_ch in resolved_py else ""
                            cand_pyw = f"{py_parent}{sep_ch}pythonw.exe" if py_parent else "pythonw.exe"
                            if receipt_doc.get("runtime_bundled") is True:
                                resolved_pyw = cand_pyw
                            elif os.name == "nt":
                                resolved_pyw = cand_pyw if Path(cand_pyw).is_file() else resolved_py
                            else:
                                resolved_pyw = cand_pyw if resolved_py.lower().endswith("python.exe") else resolved_py
                        rendered_maya = _render_win_cmd_template_single_pass(
                            maya_cmd_tpl,
                            {"$NormDataDir": norm_dd, "$ResolvedPy": resolved_py},
                        )
                        rendered_gui = _render_win_cmd_template_single_pass(
                            maya_gui_cmd_tpl,
                            {"$NormDataDir": norm_dd, "$ResolvedPyW": resolved_pyw},
                        )
                        maya_rel = f"{bin_rel}/maya.cmd" if bin_rel else "maya.cmd"
                        gui_rel = f"{bin_rel}/maya-gui.cmd" if bin_rel else "maya-gui.cmd"
                        expected[maya_rel] = hashlib.sha256(rendered_maya.encode("utf-8")).hexdigest()
                        expected[gui_rel] = hashlib.sha256(rendered_gui.encode("utf-8")).hexdigest()
                except (OSError, UnicodeDecodeError, ValueError) as exc:
                    findings.append({
                        "kind": "read_error",
                        "file": "packaging/windows/install-per-user.ps1",
                        "line": 0,
                        "match": "install-per-user.ps1",
                        "text": f"failed deriving Windows launcher command hashes from {ref_inst_ps1}: {exc}",
                    })
        return expected, findings

    # Linux distribution static files derived from repo distribution bytes + recorded install choices!
    ref_install_py = root / "packaging" / "linux" / "install.py"
    try:
        if not ref_install_py.is_file() or ref_install_py.is_symlink():
            findings.append({
                "kind": "missing_mandatory_input",
                "file": "packaging/linux/install.py",
                "line": 0,
                "match": "install.py",
                "text": f"missing distribution uninstaller source: {ref_install_py}",
            })
            return expected, findings
        expected["uninstall.py"] = hashlib.sha256(ref_install_py.read_bytes()).hexdigest()
    except OSError as exc:
        findings.append({
            "kind": "read_error",
            "file": "packaging/linux/install.py",
            "line": 0,
            "match": "install.py",
            "text": f"failed reading distribution uninstaller source {ref_install_py}: {exc}",
        })
        return expected, findings

    # Optional icon when recorded or present inside prefix: must match distribution icon bytes!
    icon_rec = receipt_doc.get("icon_file")
    try:
        has_icon_on_disk = (installed_tree / "maya-engine.png").exists()
    except OSError:
        has_icon_on_disk = False
    if icon_rec or "maya-engine.png" in owned_h_map or has_icon_on_disk:
        icon_src = root / "maya_app" / "web" / "icon-512.png"
        try:
            if not icon_src.is_file():
                icon_src = root / "maya_app" / "web" / "icon-192.png"
            if icon_src.is_file() and not icon_src.is_symlink():
                expected["maya-engine.png"] = hashlib.sha256(icon_src.read_bytes()).hexdigest()
        except OSError as exc:
            findings.append({
                "kind": "read_error",
                "file": str(icon_src),
                "line": 0,
                "match": "maya-engine.png",
                "text": f"failed reading distribution icon {icon_src}: {exc}",
            })

    # Load authentic renderer from packaging/linux/install.py for in-prefix shims and desktop entry!
    import importlib.util as _imp_util

    try:
        mod_spec = _imp_util.spec_from_file_location("_maya_linux_install_ref", ref_install_py)
        if mod_spec is None or mod_spec.loader is None:
            raise OSError(f"cannot load module spec from {ref_install_py}")
        inst_mod = _imp_util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(inst_mod)
    except Exception as exc:
        findings.append({
            "kind": "read_error",
            "file": "packaging/linux/install.py",
            "line": 0,
            "match": "install.py",
            "text": f"failed loading Linux installer renderer from {ref_install_py}: {exc}",
        })
        return expected, findings

    bin_dir_raw = receipt_doc.get("bin_dir")
    data_dir_raw = receipt_doc.get("data_dir")
    py_exe_raw = receipt_doc.get("python_exe")
    if isinstance(bin_dir_raw, str) and bin_dir_raw.strip():
        bin_rel = _relative_subdir_portable(bin_dir_raw, recorded_root_str, installed_tree, is_win=False)
        if bin_rel is not None:
            if not (isinstance(data_dir_raw, str) and data_dir_raw.strip() and isinstance(py_exe_raw, str) and py_exe_raw.strip()):
                findings.append({
                    "kind": "install_receipt_missing_field",
                    "file": "install_manifest.json",
                    "line": 0,
                    "match": "python_exe/data_dir",
                    "text": "in-prefix bin_dir requires recorded 'python_exe' and 'data_dir' in install_manifest.json to derive expected launcher bytes",
                })
            else:
                app_dir_path = Path(str(receipt_doc.get("prefix") or installed_tree)) / "app"
                data_dir_path = Path(data_dir_raw.strip())
                for sname, entry_fn in (("maya", "main"), ("maya-gui", "gui_main")):
                    srel = f"{bin_rel}/{sname}" if bin_rel else sname
                    rendered = inst_mod._render_shim(
                        app_dir=app_dir_path,
                        data_dir=data_dir_path,
                        python_exe=py_exe_raw.strip(),
                        entry=entry_fn,
                    )
                    expected[srel] = hashlib.sha256(rendered.encode("utf-8")).hexdigest()

    desk_raw = receipt_doc.get("desktop_entry")
    if isinstance(desk_raw, str) and desk_raw.strip():
        drel = _relative_subdir_portable(desk_raw, recorded_root_str, installed_tree, is_win=False)
        if drel is not None and drel:
            maya_gui_bin_raw = receipt_doc.get("maya_gui_bin")
            if not (isinstance(maya_gui_bin_raw, str) and maya_gui_bin_raw.strip()):
                findings.append({
                    "kind": "install_receipt_missing_field",
                    "file": "install_manifest.json",
                    "line": 0,
                    "match": "maya_gui_bin",
                    "text": "in-prefix desktop_entry requires recorded 'maya_gui_bin' in install_manifest.json to derive expected desktop file bytes",
                })
            else:
                tpl_p = root / "packaging" / "linux" / "MayaEngine.desktop"
                try:
                    if tpl_p.is_file() and not tpl_p.is_symlink():
                        tpl = tpl_p.read_bytes().decode("utf-8", errors="strict")
                    else:
                        tpl = (
                            "[Desktop Entry]\n"
                            "Type=Application\n"
                            "Version=1.0\n"
                            "Name=MayaEngine\n"
                            'Exec="@EXEC_PATH@" launch\n'
                            "Icon=@ICON_PATH@\n"
                            "Terminal=false\n"
                            "Categories=Utility;Development;\n"
                        )
                    icon_val = str(icon_rec) if icon_rec else "maya-engine"
                    rendered_desk = tpl.replace(
                        "@EXEC_PATH@", inst_mod._desktop_exec_escape(maya_gui_bin_raw.strip())
                    ).replace("@ICON_PATH@", icon_val)
                    expected[drel] = hashlib.sha256(rendered_desk.encode("utf-8")).hexdigest()
                except (OSError, UnicodeDecodeError) as exc:
                    findings.append({
                        "kind": "read_error",
                        "file": "packaging/linux/MayaEngine.desktop",
                        "line": 0,
                        "match": "MayaEngine.desktop",
                        "text": f"failed reading desktop entry template {tpl_p}: {exc}",
                    })

    return expected, findings


def _is_valid_generated_static_path(
    rel: str,
    *,
    allowed_custom_rels: Optional[set[str]] = None,
    allow_runtime: bool = True,
) -> bool:
    """Return True ONLY for paths eligible to appear in the installer's generated static inventory (L1 P1-05)."""
    if rel in _INSTALLER_KNOWN_GENERATED_STATIC:
        return True
    if allowed_custom_rels and rel in allowed_custom_rels:
        return True
    if allow_runtime and rel.startswith("runtime/"):
        return True
    if _INSTALLER_DIST_INFO_RE.match(rel) and not rel.endswith(".py"):
        return True
    return False


def _is_legitimate_user_mutable_rel(rel: str) -> bool:
    """Classify legitimate user-mutable state in a co-located data prefix per maya_app/paths.py:54-77,129-136 (N10).

    Release stores (``releases/``, ``release_meta/``, ``active_release.json``) are NEVER classified as user-mutable.
    """
    if rel in ("library.json", "library.json.lock", "maya-instance.lock", "maya-instance.json"):
        return True
    if rel.startswith(("logs/", "config/", "cache/", "downloads/", "models/")):
        return True
    return False


def _load_install_receipt_for_tree(
    installed_tree: Path,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, str], List[Dict[str, Any]]]:
    """Load and validate ``install_manifest.json`` receipt to separate static generated files from managed data (L1 P1-05 / N10)."""
    findings: List[Dict[str, Any]] = []
    mp = installed_tree / "install_manifest.json"
    try:
        if not mp.exists() and not mp.is_symlink():
            return None, {}, findings
        if mp.is_symlink() or not mp.is_file():
            findings.append({
                "kind": "invalid_install_receipt",
                "file": "install_manifest.json",
                "line": 0,
                "match": "install_manifest.json",
                "text": "install_manifest.json is a symlink or non-file",
            })
            return None, {}, findings
    except OSError as exc:
        findings.append({
            "kind": "read_error",
            "file": "install_manifest.json",
            "line": 0,
            "match": "install_manifest.json",
            "text": f"unable to inspect install_manifest.json: {exc}",
        })
        return None, {}, findings
    try:
        doc = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        findings.append({
            "kind": "invalid_install_receipt",
            "file": "install_manifest.json",
            "line": 0,
            "match": "install_manifest.json",
            "text": f"unreadable or malformed install_manifest.json: {exc}",
        })
        return None, {}, findings
    if not isinstance(doc, dict) or not isinstance(doc.get("owned_file_hashes"), dict):
        findings.append({
            "kind": "invalid_install_receipt",
            "file": "install_manifest.json",
            "line": 0,
            "match": "owned_file_hashes",
            "text": "install_manifest.json missing owned_file_hashes map",
        })
        return None, {}, findings

    gen_hashes: Dict[str, str] = {}
    for raw_rel, raw_sha in doc["owned_file_hashes"].items():
        if not isinstance(raw_rel, str) or not isinstance(raw_sha, str):
            findings.append({
                "kind": "invalid_install_receipt",
                "file": "install_manifest.json",
                "line": 0,
                "match": str(raw_rel),
                "text": f"malformed owned_file_hashes entry in install_manifest.json: {raw_rel!r}",
            })
            continue
        norm_rel = raw_rel.replace("\\", "/").lstrip("/")
        sha_low = raw_sha.strip().lower()
        if not _SHA256_64_RE.match(sha_low):
            findings.append({
                "kind": "invalid_install_receipt",
                "file": norm_rel,
                "line": 0,
                "match": sha_low,
                "text": f"invalid SHA-256 for {norm_rel!r} in install_manifest.json",
            })
            continue
        gen_hashes[norm_rel] = sha_low

    # Also include owned_external entries whose path lies inside installed_tree (N24: Windows case-insensitivity ONLY for Windows receipts!).
    ext_map = doc.get("owned_external")
    if isinstance(ext_map, dict):
        is_win_doc = (
            str(doc.get("platform") or "").lower().startswith("win")
            or "uninstall.ps1" in gen_hashes
            or "launcher.pyw" in gen_hashes
        )
        rec_root_raw = doc.get("install_dir") or doc.get("prefix")
        rec_root_str = rec_root_raw if isinstance(rec_root_raw, str) else None
        for ext_key, ext_val in ext_map.items():
            if not isinstance(ext_val, dict):
                continue
            ext_p_raw = ext_val.get("path")
            ext_sha_raw = ext_val.get("sha256")
            if not isinstance(ext_p_raw, str) or not isinstance(ext_sha_raw, str):
                continue
            ext_rel = _relative_subdir_portable(ext_p_raw, rec_root_str, installed_tree, is_win=is_win_doc)
            if not ext_rel:
                continue
            sha_low = ext_sha_raw.strip().lower()
            if not _SHA256_64_RE.match(sha_low):
                findings.append({
                    "kind": "invalid_install_receipt",
                    "file": ext_rel,
                    "line": 0,
                    "match": sha_low,
                    "text": f"invalid SHA-256 for owned_external {ext_key!r} ({ext_rel}) in install_manifest.json",
                })
                continue
            gen_hashes.setdefault(ext_rel, sha_low)
    return doc, gen_hashes, findings


def _validate_managed_data_root(
    data_root: Path,
    root: Path,
    *,
    public_key: Optional[Any] = None,
    production: bool = True,
    expect_release_declared: bool = False,
    expected_staged_index_sha256: Optional[str] = None,
    require_stage_release_binding: bool = False,
) -> Tuple[set[str], set[str], Dict[str, str], List[Dict[str, Any]], int, Optional[str]]:
    """Non-mutating validator for managed data under ``data_root`` against active & retained inventories (N10 / N14 / L1 P1-08).

    - Uses ``InstallManager.verify_active_release_readonly`` (ZERO mutation of pointers/configs/journals!).
    - Reports pending transactions as incomplete without executing recovery.
    - Distinguishes deliberately app-only installation from a missing declared release.
    - Checks expected vs actual retained release metadata and payload files in BOTH directions!
    - When ``expected_staged_index_sha256`` is supplied, binds the installed active release's retained
      ``signed_index`` canonical SHA-256 directly to the supplied stage's full ``index.json`` digest (L1 P1-08)!
    """
    findings: List[Dict[str, Any]] = []
    verified_payload_keys: set[str] = set()
    allowed_meta_rels: set[str] = set()
    verified_release_files: Dict[str, str] = {}
    scanned = 0
    retained_index_canon_sha: Optional[str] = None

    if data_root.is_symlink() or not data_root.is_dir():
        findings.append({
            "kind": "missing_data_root",
            "file": str(data_root),
            "line": 0,
            "match": str(data_root),
            "text": f"managed data root missing or symlinked: {data_root}",
        })
        return verified_payload_keys, allowed_meta_rels, verified_release_files, findings, 0, None

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from maya_app.install.crypto import canonical_json_bytes
    from maya_app.install.manager import InstallManager, PendingTransactionError
    from maya_app.install.repo_identity import get_trusted_public_keys

    mgr = InstallManager(data_root, public_key=get_trusted_public_keys(public_key), production=production)
    try:
        active_info = mgr.verify_active_release_readonly(probe_binary=False)
    except PendingTransactionError as exc:
        findings.append({
            "kind": "pending_transaction_incomplete",
            "file": ".pending_commit.json",
            "line": 0,
            "match": ".pending_commit.json",
            "text": f"incomplete pending transaction under {data_root}: {exc}",
        })
        return verified_payload_keys, allowed_meta_rels, verified_release_files, findings, 1, None
    except Exception as exc:
        findings.append({
            "kind": "managed_data_verification_failed",
            "file": "active_release.json",
            "line": 0,
            "match": "active_release.json",
            "text": f"active release verification failed under {data_root}: {exc}",
        })
        return verified_payload_keys, allowed_meta_rels, verified_release_files, findings, 1, None

    if active_info is None:
        # N10: Distinguish deliberately app-only installation from a missing declared release,
        # and STILL inspect releases/ and release_meta/ for unreferenced leftovers!
        if expect_release_declared:
            findings.append({
                "kind": "missing_active_release",
                "file": "active_release.json",
                "line": 0,
                "match": "active_release.json",
                "text": f"installation receipt declares a release but active_release.json is missing under {data_root}",
            })
        elif require_stage_release_binding and expected_staged_index_sha256:
            findings.append({
                "kind": "installed_vs_staged_index_mismatch",
                "file": "active_release.json",
                "line": 0,
                "match": expected_staged_index_sha256,
                "text": (
                    f"release evidence requires an installed active release matching staged index "
                    f"{expected_staged_index_sha256[:16]}..., but no active_release.json exists under {data_root}"
                ),
            })
        for sub_name in ("releases", "release_meta"):
            sub_dir = data_root / sub_name
            if not sub_dir.exists() and not sub_dir.is_symlink():
                continue
            if sub_dir.is_symlink() or not sub_dir.is_dir():
                findings.append({
                    "kind": "installed_tree_symlink",
                    "file": sub_name,
                    "line": 0,
                    "match": sub_name,
                    "text": f"managed data subdir {sub_name!r} is a symlink or non-directory",
                })
                continue
            for child in sorted(sub_dir.rglob("*")):
                rel = child.relative_to(data_root).as_posix()
                if child.is_symlink():
                    findings.append({
                        "kind": "installed_tree_symlink",
                        "file": rel,
                        "line": 0,
                        "match": rel,
                        "text": f"symlink disallowed inside managed data: {rel}",
                    })
                elif child.is_file():
                    scanned += 1
                    findings.append({
                        "kind": "unexpected_managed_data_file",
                        "file": rel,
                        "line": 0,
                        "match": rel,
                        "text": f"orphaned file under {sub_name}/ without active_release.json: {rel}",
                    })
        return verified_payload_keys, allowed_meta_rels, verified_release_files, findings, scanned, None

    scanned += 1
    # N14 / L1 P1-08: Use the SINGLE verified snapshot pointer and bind retained signed_index digest to supplied stage!
    active_rel = active_info["pointer"]
    active_meta = active_info["meta"]
    retained_idx_doc = active_meta.get("signed_index") if isinstance(active_meta, Mapping) else None
    if isinstance(retained_idx_doc, Mapping):
        retained_index_canon_sha = hashlib.sha256(canonical_json_bytes(dict(retained_idx_doc))).hexdigest()
    if expected_staged_index_sha256:
        exp_low = expected_staged_index_sha256.strip().lower()
        if not retained_index_canon_sha or retained_index_canon_sha != exp_low:
            findings.append({
                "kind": "installed_vs_staged_index_mismatch",
                "file": f"release_meta/{active_info['release_key']}.json",
                "line": 0,
                "match": retained_index_canon_sha or "missing",
                "text": (
                    f"installed active release retained signed_index digest ({retained_index_canon_sha or 'missing'}) "
                    f"does not match supplied stage index.json digest ({exp_low})"
                ),
            })
    meta_entries: List[Tuple[str, str, Dict[str, Any]]] = [
        (str(active_info["release_key"]), str(active_info["payload_key"]), active_info["meta"])
    ]
    # N10: Verify EVERY retained rollback_inventory entry bidirectionally (missing metadata MUST fail!).
    for rb in (active_rel.get("rollback_inventory") or []):
        if not isinstance(rb, Mapping):
            findings.append({
                "kind": "managed_data_verification_failed",
                "file": "active_release.json",
                "line": 0,
                "match": "rollback_inventory",
                "text": "malformed rollback_inventory entry in active_release.json",
            })
            continue
        rk = str(rb.get("release_key") or "").strip()
        pk = str(rb.get("payload_key") or rk).strip()
        m_sha = str(rb.get("meta_sha256") or "").strip().lower()
        if not rk:
            findings.append({
                "kind": "managed_data_verification_failed",
                "file": "active_release.json",
                "line": 0,
                "match": "rollback_inventory",
                "text": "rollback_inventory entry missing release_key",
            })
            continue
        mp = data_root / "release_meta" / f"{rk}.json"
        if mp.is_symlink() or not mp.is_file():
            findings.append({
                "kind": "missing_retained_release_metadata",
                "file": f"release_meta/{rk}.json",
                "line": 0,
                "match": rk,
                "text": f"missing or symlinked retained release metadata for rollback entry {rk}",
            })
            continue
        try:
            raw_m = mp.read_bytes()
            if m_sha and hashlib.sha256(raw_m).hexdigest() != m_sha:
                findings.append({
                    "kind": "managed_data_digest_mismatch",
                    "file": f"release_meta/{rk}.json",
                    "line": 0,
                    "match": rk,
                    "text": f"retained release metadata digest mismatch for {rk}",
                })
                continue
            mdoc = json.loads(raw_m.decode("utf-8"))
            if isinstance(mdoc, dict):
                meta_entries.append((rk, pk, mdoc))
            else:
                findings.append({
                    "kind": "managed_data_verification_failed",
                    "file": f"release_meta/{rk}.json",
                    "line": 0,
                    "match": rk,
                    "text": f"corrupt retained release metadata object for {rk}",
                })
        except (OSError, ValueError) as exc:
            findings.append({
                "kind": "managed_data_verification_failed",
                "file": f"release_meta/{rk}.json",
                "line": 0,
                "match": rk,
                "text": f"failed reading retained release metadata {rk}: {exc}",
            })

    for rk, pk, mdoc in meta_entries:
        allowed_meta_rels.add(f"release_meta/{rk}.json")
        verified_payload_keys.add(pk)
        inv = mdoc.get("inventory") if isinstance(mdoc.get("inventory"), Mapping) else {}
        inv_files = inv.get("files") if isinstance(inv.get("files"), Mapping) else {}
        for rel_in_rel, rec in inv_files.items():
            if isinstance(rec, Mapping) and isinstance(rec.get("sha256"), str):
                verified_release_files[f"releases/{pk}/{rel_in_rel}"] = rec["sha256"].strip().lower()

    # N10: Verify BOTH directions under releases/ and release_meta/ (unexpected on disk AND missing expected!).
    seen_meta_rels: set[str] = set()
    seen_release_rels: set[str] = set()
    for sub_name in ("releases", "release_meta"):
        sub_dir = data_root / sub_name
        if not sub_dir.exists() and not sub_dir.is_symlink():
            continue
        if sub_dir.is_symlink() or not sub_dir.is_dir():
            findings.append({
                "kind": "installed_tree_symlink",
                "file": sub_name,
                "line": 0,
                "match": sub_name,
                "text": f"managed data subdir {sub_name!r} is a symlink or non-directory",
            })
            continue
        for child in sorted(sub_dir.rglob("*")):
            rel = child.relative_to(data_root).as_posix()
            if child.is_symlink():
                findings.append({
                    "kind": "installed_tree_symlink",
                    "file": rel,
                    "line": 0,
                    "match": rel,
                    "text": f"symlink disallowed inside managed data: {rel}",
                })
                continue
            if not child.is_file():
                continue
            scanned += 1
            if sub_name == "release_meta":
                seen_meta_rels.add(rel)
                if rel not in allowed_meta_rels:
                    findings.append({
                        "kind": "unexpected_managed_data_file",
                        "file": rel,
                        "line": 0,
                        "match": rel,
                        "text": f"unreferenced release_meta file in managed data root: {rel}",
                    })
            else:
                seen_release_rels.add(rel)
                exp_sha = verified_release_files.get(rel)
                if exp_sha is None:
                    findings.append({
                        "kind": "unexpected_managed_data_file",
                        "file": rel,
                        "line": 0,
                        "match": rel,
                        "text": f"unverified file under releases/ not in active or retained inventory: {rel}",
                    })
                else:
                    try:
                        act_sha = hashlib.sha256(child.read_bytes()).hexdigest()
                        if act_sha != exp_sha:
                            findings.append({
                                "kind": "managed_data_digest_mismatch",
                                "file": rel,
                                "line": 0,
                                "match": act_sha,
                                "text": f"managed release file {rel} SHA-256 mismatch against verified inventory",
                            })
                    except OSError as exc:
                        findings.append({
                            "kind": "read_error",
                            "file": rel,
                            "line": 0,
                            "match": rel,
                            "text": f"failed reading managed release file {rel}: {exc}",
                        })

    # Bidirectional check: report ANY missing expected active or retained metadata/payload file!
    for missing_meta in sorted(allowed_meta_rels - seen_meta_rels):
        findings.append({
            "kind": "missing_retained_release_metadata",
            "file": missing_meta,
            "line": 0,
            "match": missing_meta,
            "text": f"expected release metadata file missing from managed data root: {missing_meta}",
        })
    for missing_rel_file in sorted(set(verified_release_files.keys()) - seen_release_rels):
        findings.append({
            "kind": "missing_retained_release_file",
            "file": missing_rel_file,
            "line": 0,
            "match": missing_rel_file,
            "text": f"expected active/retained release payload file missing from managed data root: {missing_rel_file}",
        })

    return verified_payload_keys, allowed_meta_rels, verified_release_files, findings, scanned, retained_index_canon_sha

# Strict 6-model Wave-2/Wave-3 cutover scope (in canonical retirement order).
RETIREMENT_SPECS: Dict[str, Dict[str, Any]] = {
    "qwen4moe": {
        "legacy_dirs": ["src/qwen4"],
        "legacy_files": [],
        "legacy_tokens": [
            r"\bmaya-qwen4(?:\.exe)?\b",
            r"\bmaya-qwen4moe(?:\.exe)?\b",
            r"\bsrc/qwen4/",
        ],
    },
    "ik2": {
        "legacy_dirs": ["src/ik2"],
        "legacy_files": [],
        "legacy_tokens": [
            r"\bmaya-ik2(?:\.exe)?\b",
            r"\bsrc/ik2/",
        ],
    },
    "hy4": {
        "legacy_dirs": ["src/hy4"],
        "legacy_files": [],
        "legacy_tokens": [
            r"\bmaya-hy4(?:\.exe)?\b",
            r"\bsrc/hy4/",
        ],
    },
    "nemochonk": {
        "legacy_dirs": ["src/nemochonk"],
        "legacy_files": [],
        "legacy_tokens": [
            r"\bmaya-nemochonk(?:\.exe)?\b",
            r"\bsrc/nemochonk/",
        ],
    },
    "glm53": {
        "legacy_dirs": ["src/glm53"],
        "legacy_files": [
            "src/core/glm_model.cu",
            "src/core/glm_fast_path.cu",
            "src/core/glm_dflash.cu",
            "src/core/glm_prefill.cu",
        ],
        "legacy_tokens": [
            r"\bmaya-glm53(?:\.exe)?\b",
            r"\bmaya-glm-helper(?:\.exe)?\b",
            r"\bsrc/glm53/",
        ],
    },
    "ds4": {
        "legacy_dirs": ["src/ds4"],
        "legacy_files": [],
        "legacy_tokens": [
            r"\bmaya-ds4(?:\.exe)?\b",
            r"\bsrc/ds4/",
        ],
    },
}

# Explicitly retained out-of-scope legacy models (preserved under retain-out-of-scope).
OUT_OF_SCOPE_MODELS: Tuple[str, ...] = ("mm3", "ling", "qwen38", "glm53-744b", "ik2-small")

# Mandatory directories and files verified in strict --release-mode.
RELEASE_MANDATORY_DIRS: Tuple[str, ...] = (
    "maya_app",
    "packaging",
    "docs/maya-core",
    "maya-core",
    "tests/maya-core",
)
RELEASE_MANDATORY_FILES: Tuple[str, ...] = (
    "START-MAYA.bat",
    "maya.sh",
    "setup.sh",
    "pyproject.toml",
    "VERSION",
)

# All 16 legacy engine directories under src/ targeted by Option 1a full retirement.
FULL_1A_LEGACY_DIRS: Tuple[str, ...] = (
    "src/artifact",
    "src/core",
    "src/ds4",
    "src/hy4",
    "src/ik2",
    "src/kernels",
    "src/ling",
    "src/metal",
    "src/mm3",
    "src/nemochonk",
    "src/ngram",
    "src/plan",
    "src/platform",
    "src/prefill",
    "src/program",
    "src/spec",
)

# Extra non-src/ legacy directories retired under Option 1a.
FULL_1A_EXTRA_DIRS: Tuple[str, ...] = (
    "include/maya",
    "serve",
    "oracles",
    "legacy_setup.py",
    "tools/nemochonk",
    "tests/nemochonk",
    "tests/glm_dsa",
    "tests/hip",
    "tests/core",
    "tests/platform",
    "cmake/glm_dsa.d",
    "cmake/maya_old_names.cmake",
    "cmake/hip_backend.cmake",
    "data/glm-dsa",
    "bench/results",
)

# Legacy tokens forbidden across live files after Option 1a retirement.
FULL_1A_LEGACY_TOKENS: Tuple[Tuple[str, str], ...] = (
    ("legacy_bin", r"\bmaya-qwen4moe(?:\.exe)?\b"),
    ("legacy_bin", r"\bmaya-qwen4(?:\.exe)?\b"),
    ("legacy_bin", r"\bmaya-qwen(?:\.exe)?\b"),
    ("legacy_bin", r"\bmaya-ik2(?:\.exe)?\b"),
    ("legacy_bin", r"\bmaya-hy4(?:\.exe)?\b"),
    ("legacy_bin", r"\bmaya-nemochonk(?:\.exe)?\b"),
    ("legacy_bin", r"\bmaya-glm53(?:\.exe)?\b"),
    ("legacy_bin", r"\bmaya-glm-helper(?:\.exe)?\b"),
    ("legacy_bin", r"\bmaya-glm(?:\.exe)?\b"),
    ("legacy_bin", r"\bmaya-ds4(?:\.exe)?\b"),
    ("legacy_bin", r"\bmaya-mm3(?:\.exe)?\b"),
    ("legacy_bin", r"\bmaya-ling(?:\.exe)?\b"),
    ("legacy_bin", r"\bmaya-metal(?:\.exe)?\b"),
    ("legacy_codename", LEGACY_CODENAME),
)

# Directories/files skipped during live-tree scans.
SKIP_DIR_NAMES = {
    ".git",
    ".venv",
    "__pycache__",
    "build",
    "build-cuda-pack",
    "build-hip",
    "build-sycl",
    "build-cpu",
    "dist",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    "docs",  # historical docs/changelogs/checklists document retired names
    "third_party",
}

LIVE_TEXT_EXTS = {
    ".c",
    ".cc",
    ".cpp",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".py",
    ".cmake",
    ".sh",
    ".ps1",
    ".bat",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".jsx",
    ".html",
    ".css",
    ".iss",
    ".cfg",
    ".ini",
    ".txt",
    ".spec",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".md",
}
LIVE_TEXT_NAMES = {"CMakeLists.txt", "Makefile", "LICENSE", "Dockerfile", ".gitignore"}

HARDCODED_HOME_PATTERNS = (
    re.compile(r"/home/[A-Za-z0-9._-]+/"),
    re.compile(r"/Users/[A-Za-z0-9._-]+/"),
    re.compile(r"[A-Za-z]:\\{1,2}Users\\{1,2}[A-Za-z0-9._-]+\\{1,2}"),
    re.compile(r"[A-Za-z]:/Users/[A-Za-z0-9._-]+/"),
)

PROJECT_MAYA_URL_RE = re.compile(r"project-maya", re.IGNORECASE)

# Relative paths excluded from the retirement token scan because they define the gate itself.
GATE_SELF_PATHS = {
    "tools/check_legacy_retirement.py",
    "tests/maya-core/test_h38_retirement_hygiene.py",
    "tests/maya-core/test_v2_prep_cutover_retirement.py",
    "tests/maya-core/test_install_redirects.py",
    "tools/maya_core_cutover.py",
    "tests/maya-core/test_h34_cutover.py",
    "tests/maya-core/test_h34_cutover_readiness.py",
}

HYGIENE_SELF_PATHS = {
    "tools/check_legacy_retirement.py",
    "tests/maya-core/test_h38_retirement_hygiene.py",
    "tests/maya-core/test_v2_prep_cutover_retirement.py",
    "tests/maya-core/test_v2_phase2_launch_install.py",
    "tests/maya-core/test_os.cpp",
}

# Named historical hardware/benchmark ledger records that quote past run paths (P2-01).
HISTORICAL_HYGIENE_DOCS = {
    "docs/maya-core/CUDA-PROFILE-NC-HY4.md",
    "docs/maya-core/H20_AB_CUTOVER_REPORT.md",
    "docs/maya-core/H32_SOAK_AND_LONGCTX_REPORT.md",
    "docs/maya-core/H33_RELEASE_DRYRUN_REPORT.md",
    "docs/maya-core/W3-HY4-LEDGER.md",
    "docs/maya-core/W6-DS4-LEDGER.md",
}


def _iter_live_files(root: Path, *, include_docs: bool = False) -> Iterable[Path]:
    skip = set(SKIP_DIR_NAMES)
    if include_docs:
        skip.discard("docs")
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in skip or part.startswith("build-") for part in rel_parts[:-1]):
            continue
        if path.name in LIVE_TEXT_NAMES or path.suffix.lower() in LIVE_TEXT_EXTS:
            yield path


def _iter_hygiene_files(
    root: Path,
    *,
    include_docs: bool = False,
    include_cpp_tests: bool = False,
) -> Iterable[Path]:
    candidates: List[Path] = []
    maya_app_dir = root / "maya_app"
    if maya_app_dir.is_dir():
        for ext in ("*.py", "*.js", "*.html", "*.css"):
            candidates.extend(sorted(maya_app_dir.rglob(ext)))
    maya_core_dir = root / "maya-core"
    if maya_core_dir.is_dir():
        for ext in ("*.cpp", "*.cu", "*.cuh", "*.h", "*.hpp", "*.py"):
            candidates.extend(sorted(maya_core_dir.rglob(ext)))
    packaging_dir = root / "packaging"
    if packaging_dir.is_dir():
        for ext in ("*.py", "*.pyw", "*.ps1", "*.iss", "*.sh", "*.desktop"):
            candidates.extend(sorted(packaging_dir.rglob(ext)))
    for wrapper_name in ("START-MAYA.bat", "maya.sh", "setup.sh"):
        wp = root / wrapper_name
        if wp.is_file():
            candidates.append(wp)
    tools_dir = root / "tools"
    if tools_dir.is_dir():
        candidates.extend(sorted(tools_dir.glob("maya_core_*.py")))
        cand = tools_dir / "check_legacy_retirement.py"
        if cand.is_file():
            candidates.append(cand)
    tests_dir = root / "tests" / "maya-core"
    if tests_dir.is_dir():
        candidates.extend(sorted(tests_dir.rglob("*.py")))
        if include_cpp_tests:
            for ext in ("*.cpp", "*.cu", "*.h", "*.hpp"):
                candidates.extend(sorted(tests_dir.rglob(ext)))
    if include_docs:
        docs_dir = root / "docs" / "maya-core"
        if docs_dir.is_dir():
            candidates.extend(sorted(docs_dir.rglob("*.md")))
    seen = set()
    for p in candidates:
        if p.is_file() and p not in seen:
            seen.add(p)
            yield p


_RETIRED_INSTALLED_TOP_DIRS = frozenset({
    "src",
    "serve",
    "qwen4",
    "hy4",
    "ds4",
    "ik2",
    "nemochonk",
    "mm3",
    "ling",
})

_ALLOWED_MODEL_MANIFEST_DIR_NAMES = frozenset({"hy4", "ds4", "ik2", "nemochonk"})

_RETIRED_BINARY_STEMS = frozenset({
    "maya-qwen4",
    "maya-qwen4moe",
    "maya-ik2",
    "maya-hy4",
    "maya-nemochonk",
    "maya-glm53",
    "maya-glm-helper",
    "maya-ds4",
    "maya-mm3",
    "maya-ling",
})


def _load_required_inventory(root: Path) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from maya_app.resources import (
        REQUIRED_APP_PYTHON_MODULES,
        REQUIRED_LOCALE_FILES,
        REQUIRED_MODEL_MANIFESTS,
        REQUIRED_WEB_RESOURCES,
    )
    return REQUIRED_APP_PYTHON_MODULES, REQUIRED_MODEL_MANIFESTS, REQUIRED_WEB_RESOURCES, REQUIRED_LOCALE_FILES


def _validate_root_dir(root: Path) -> Optional[Dict[str, Any]]:
    try:
        bad = root.is_symlink() or not root.is_dir()
    except OSError as exc:
        return {
            "kind": "read_error",
            "file": str(root),
            "line": 0,
            "match": str(root),
            "text": f"unable to inspect audit root {root}: {exc}",
        }
    if bad:
        return {
            "kind": "invalid_root",
            "file": str(root),
            "line": 0,
            "match": str(root),
            "text": f"audit root does not exist, is not a directory, or is a symlink: {root}",
        }
    return None


def _inspect_built_package_with_hashes(
    root: Path,
    built_package: Path,
    canonical_version: Optional[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Inspect a built wheel or zip archive via the single canonical validator in maya_app.resources (A28 / L1 P1-05 / N15)."""
    findings: List[Dict[str, Any]] = []
    file_hashes: Dict[str, str] = {}
    try:
        bad_bp = (not built_package.is_file()) or built_package.is_symlink() or built_package.stat().st_size <= 0
    except OSError as exc:
        findings.append(
            {
                "kind": "read_error",
                "file": str(built_package),
                "line": 0,
                "match": str(built_package),
                "text": f"unable to inspect built release package {built_package}: {exc}",
            }
        )
        return findings, file_hashes
    if bad_bp:
        findings.append(
            {
                "kind": "missing_built_package",
                "file": str(built_package),
                "line": 0,
                "match": str(built_package),
                "text": f"built release package missing, symlinked, or empty: {built_package}",
            }
        )
        return findings, file_hashes

    suffix = built_package.suffix.lower()
    if suffix not in (".whl", ".zip"):
        findings.append(
            {
                "kind": "unsupported_package_format",
                "file": str(built_package),
                "line": 0,
                "match": suffix or built_package.name,
                "text": f"unsupported built package suffix {suffix!r} (expected .whl or .zip): {built_package.name}",
            }
        )
        return findings, file_hashes

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from maya_app.resources import validate_app_zip
    except Exception as exc:
        findings.append(
            {
                "kind": "missing_mandatory_input",
                "file": "maya_app/resources/__init__.py",
                "line": 0,
                "match": "resources",
                "text": f"unable to load canonical app package validator: {exc}",
            }
        )
        return findings, file_hashes

    try:
        with zipfile.ZipFile(built_package, "r") as zf:
            vres = validate_app_zip(
                zf,
                label=str(built_package),
                expected_version=canonical_version,
                is_wheel_file=(suffix == ".whl"),
                check_record_hashes=True,
                extract_hashes=True,
            )
            file_hashes = dict(vres.get("file_hashes") or {})
            for err in vres.get("errors") or []:
                low = str(err).lower()
                if "duplicate zip member" in low or "case-colliding" in low:
                    kind = "duplicate_zip_member"
                elif "name" in low and "maya-engine" in low:
                    kind = "invalid_distribution_name"
                elif "dist-info directory" in low:
                    kind = "invalid_distribution_name"
                elif "version" in low and ("!=" in low or "mismatch" in low):
                    kind = "version_mismatch"
                elif "dual package root" in low or "bare" in low or "layout" in low:
                    kind = "invalid_package_layout"
                elif "mixes wheel" in low or "wheels (expected" in low or "beside wheel" in low:
                    kind = "ambiguous_built_package"
                else:
                    kind = "incomplete_built_package"
                findings.append(
                    {
                        "kind": kind,
                        "file": str(built_package),
                        "line": 0,
                        "match": str(built_package.name),
                        "text": str(err),
                    }
                )
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError, configparser.Error) as exc:
        findings.append(
            {
                "kind": "incomplete_built_package",
                "file": str(built_package),
                "line": 0,
                "match": str(built_package),
                "text": f"unreadable or malformed built package archive {built_package}: {exc}",
            }
        )
    return findings, file_hashes


def _inspect_built_package(root: Path, built_package: Path, canonical_version: Optional[str]) -> List[Dict[str, Any]]:
    findings, _hashes = _inspect_built_package_with_hashes(root, built_package, canonical_version)
    return findings


def inspect_installed_tree(
    installed_tree: Path,
    root: Path,
    *,
    canonical_version: Optional[str] = None,
    expected_package_hashes: Optional[Mapping[str, str]] = None,
    expected_generated_hashes: Optional[Mapping[str, str]] = None,
    expected_runtime_hashes: Optional[Mapping[str, str]] = None,
    data_dir: Optional[Path] = None,
    public_key: Optional[Any] = None,
    production_index: bool = True,
    expected_staged_index_sha256: Optional[str] = None,
    require_stage_release_binding: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """Inspect an extracted/installed MayaEngine tree independently of repo source (A28 / L1 P1-05 / L1 P1-08 / N10 / N21).

    - Uses ``install_manifest.json`` (the installation receipt) to separate static install files
      from managed data (``.install.lock``, ``active_release.json``, ``releases/<key>/...``, ``release_meta/...``).
    - Derives expected distribution static hashes (uninstaller, Linux/Windows launchers, icon, desktop entry)
      INDEPENDENTLY from distribution bytes + recorded install choices, comparing separately against receipt and disk.
    - NEVER copies a receipt's own ``runtime/*`` digest as an independent expected digest: bundled runtimes
      require an independent ``expected_runtime_hashes`` map from the distribution (distinguishing missing,
      added, and changed runtime files separately), or else fail distribution verification as
      ``unverified_bundled_runtime`` while allowing installed-only consistency checks when no package map is given.
    - In release-evidence mode (``require_stage_release_binding=True``), requires exact agreement between
      an explicit ``--data-dir`` and the receipt's recorded ``data_dir``.
    - Applies user-mutable directory and data-file rules BEFORE retired legacy directory and binary stem checks.
    """
    findings: List[Dict[str, Any]] = []
    files_scanned = 0
    try:
        bad_tree = installed_tree.is_symlink() or not installed_tree.is_dir()
    except OSError as exc:
        return (
            [
                {
                    "kind": "read_error",
                    "file": str(installed_tree),
                    "line": 0,
                    "match": str(installed_tree),
                    "text": f"unable to inspect installed tree {installed_tree}: {exc}",
                }
            ],
            0,
        )
    if bad_tree:
        return (
            [
                {
                    "kind": "invalid_installed_tree",
                    "file": str(installed_tree),
                    "line": 0,
                    "match": str(installed_tree),
                    "text": f"installed tree is missing, not a directory, or a symlink: {installed_tree}",
                }
            ],
            0,
        )

    try:
        req_py, req_models, req_web, req_locales = _load_required_inventory(root)
    except Exception as exc:
        return (
            [
                {
                    "kind": "missing_mandatory_input",
                    "file": "maya_app/resources/__init__.py",
                    "line": 0,
                    "match": "resources",
                    "text": f"unable to load packaged resource inventory list: {exc}",
                }
            ],
            0,
        )

    # L1 P1-05 / L1 P1-08 / N10: Load installation receipt (if present) and determine co-located vs distinct data root!
    receipt_doc, receipt_hashes, receipt_findings = _load_install_receipt_for_tree(installed_tree)
    findings.extend(receipt_findings)
    required_static_rels, allowed_custom_static_rels, runtime_declared = _derive_expected_static_outputs_from_receipt(
        installed_tree, receipt_doc
    )

    eff_data_root: Optional[Path] = None
    explicit_data_dir_supplied = data_dir is not None
    recorded_data_dir_raw = (
        receipt_doc["data_dir"].strip()
        if isinstance(receipt_doc, dict) and isinstance(receipt_doc.get("data_dir"), str) and receipt_doc["data_dir"].strip()
        else None
    )
    receipt_is_win = _receipt_is_windows(receipt_doc) if isinstance(receipt_doc, dict) else False
    host_is_win = (os.name == "nt")
    recorded_prefix_raw: Optional[str] = None
    if isinstance(receipt_doc, dict):
        for pkey in ("install_dir", "prefix"):
            pv = receipt_doc.get(pkey)
            if isinstance(pv, str) and pv.strip():
                recorded_prefix_raw = pv.strip()
                break
    recorded_data_dir_str: Optional[str] = recorded_data_dir_raw
    # L1 P1-08: Require recorded receipt data_dir to be an ABSOLUTE normalized path in the receipt's own OS format
    # (NEVER resolving relative '.' against the checker's CWD!).
    if receipt_doc is not None and recorded_data_dir_raw is not None:
        if not _is_absolute_path_for_receipt(recorded_data_dir_raw, is_win=receipt_is_win):
            findings.append({
                "kind": "install_receipt_invalid_data_dir",
                "file": "install_manifest.json",
                "line": 0,
                "match": recorded_data_dir_raw,
                "text": (
                    f"install_manifest.json 'data_dir' ({recorded_data_dir_raw!r}) must be an absolute path "
                    "in the receipt's own OS format (relative paths cannot be resolved against checker CWD)"
                ),
            })
            recorded_data_dir_str = None
    # L1 P1-08: In release-evidence mode, an installed prefix receipt MUST record a non-empty usable data_dir
    # binding the prefix to its managed data root (rejecting missing/blank/relative data_dir even when launchers are
    # external and --data-dir is passed; plain unpacked wheel directories without install_manifest.json remain explicit).
    if require_stage_release_binding and receipt_doc is not None and recorded_data_dir_str is None:
        findings.append({
            "kind": "install_receipt_missing_data_dir",
            "file": "install_manifest.json",
            "line": 0,
            "match": "data_dir",
            "text": (
                "release-evidence mode requires installed prefix install_manifest.json to record "
                "a non-empty usable absolute 'data_dir' binding the installed prefix to its managed data root"
            ),
        })

    is_cross_os_receipt = bool(
        receipt_doc is not None and recorded_data_dir_str is not None and (receipt_is_win != host_is_win)
    )
    receipt_declares_colocated = bool(
        recorded_data_dir_str is not None
        and recorded_prefix_raw is not None
        and _is_absolute_path_for_receipt(recorded_prefix_raw, is_win=receipt_is_win)
        and _paths_equal_for_receipt(recorded_data_dir_str, recorded_prefix_raw, is_win=receipt_is_win)
    )

    expect_release_declared = bool(
        isinstance(receipt_doc, dict)
        and (
            receipt_doc.get("offline_bundle")
            or receipt_doc.get("release_version")
            or receipt_doc.get("installed_release")
            or receipt_doc.get("probes_executed") is True
            or receipt_doc.get("inner_ed25519_backend")
        )
    )

    cross_os_unavailable = False
    if data_dir is not None:
        explicit_raw = str(data_dir)
        # L1 P1-08: Compare in the receipt's own OS path format!
        if recorded_data_dir_str is not None:
            if not is_cross_os_receipt:
                # Same-OS pairing: resolve symlinks/segments on host, then compare in receipt's own OS format
                # (strictly case-sensitive on POSIX, case-insensitive on Windows).
                if require_stage_release_binding:
                    try:
                        exp_cmp = str(Path(data_dir).resolve())
                        rec_cmp = str(Path(recorded_data_dir_str).resolve())
                    except OSError:
                        exp_cmp = os.path.abspath(explicit_raw)
                        rec_cmp = os.path.abspath(recorded_data_dir_str)
                    if not _paths_equal_for_receipt(exp_cmp, rec_cmp, is_win=receipt_is_win):
                        findings.append({
                            "kind": "data_dir_mismatch",
                            "file": "install_manifest.json",
                            "line": 0,
                            "match": explicit_raw,
                            "text": (
                                f"explicit --data-dir ({explicit_raw}) disagrees with data_dir recorded in "
                                f"install_manifest.json ({recorded_data_dir_str}) in release-evidence mode"
                            ),
                        })
                eff_data_root = Path(data_dir)
            else:
                # Cross-OS receipt with explicit --data-dir:
                # If caller passed a path in the receipt's OS format (not a local host absolute path),
                # compare it strictly in the receipt's OS format (catching case mismatches on Linux receipts
                # inspected from Windows!) and report that a local host mapping is required.
                is_local_host_abs = _is_absolute_path_for_receipt(explicit_raw, is_win=host_is_win)
                is_receipt_os_abs = _is_absolute_path_for_receipt(explicit_raw, is_win=receipt_is_win)
                if is_receipt_os_abs and not is_local_host_abs:
                    if not _paths_equal_for_receipt(explicit_raw, recorded_data_dir_str, is_win=receipt_is_win):
                        findings.append({
                            "kind": "data_dir_mismatch",
                            "file": "install_manifest.json",
                            "line": 0,
                            "match": explicit_raw,
                            "text": (
                                f"explicit --data-dir ({explicit_raw}) disagrees with data_dir recorded in "
                                f"install_manifest.json ({recorded_data_dir_str}) in the receipt's OS path format"
                            ),
                        })
                    else:
                        findings.append({
                            "kind": "cross_os_data_dir_unavailable",
                            "file": "install_manifest.json",
                            "line": 0,
                            "match": recorded_data_dir_str,
                            "text": (
                                f"receipt data_dir ({recorded_data_dir_str}) uses a different OS path format "
                                "than this host and requires an explicit local host --data-dir mapping"
                            ),
                        })
                    cross_os_unavailable = True
                    eff_data_root = None
                else:
                    # Explicit local host mapping for cross-OS receipt: validate co-location consistency!
                    eff_data_root = Path(data_dir)
                    if require_stage_release_binding and recorded_prefix_raw is not None:
                        try:
                            mapped_is_colocated = eff_data_root.resolve() == installed_tree.resolve()
                        except OSError:
                            mapped_is_colocated = False
                        if receipt_declares_colocated and not mapped_is_colocated:
                            findings.append({
                                "kind": "data_dir_mismatch",
                                "file": "install_manifest.json",
                                "line": 0,
                                "match": explicit_raw,
                                "text": (
                                    f"cross-OS receipt records co-located data_dir ({recorded_data_dir_str}), "
                                    f"but explicit local --data-dir ({explicit_raw}) points outside installed_tree"
                                ),
                            })
                        elif (not receipt_declares_colocated) and mapped_is_colocated:
                            findings.append({
                                "kind": "data_dir_mismatch",
                                "file": "install_manifest.json",
                                "line": 0,
                                "match": explicit_raw,
                                "text": (
                                    f"cross-OS receipt records separate data_dir ({recorded_data_dir_str}), "
                                    f"but explicit local --data-dir ({explicit_raw}) points to installed_tree"
                                ),
                            })
        else:
            eff_data_root = Path(data_dir)
    elif recorded_data_dir_str is not None:
        if is_cross_os_receipt:
            if receipt_declares_colocated:
                eff_data_root = installed_tree
            else:
                # L1 P1-08: Never interpret a Windows drive path on POSIX (relative to CWD) or
                # a POSIX root path on Windows without an explicit local host mapping!
                # Emit cross_os_data_dir_unavailable whenever managed data verification is required
                # (release declared or release-evidence mode); app-only prefix checks without a
                # declared release or explicit --data-dir skip managed data root resolution cleanly.
                if require_stage_release_binding or expect_release_declared:
                    findings.append({
                        "kind": "cross_os_data_dir_unavailable",
                        "file": "install_manifest.json",
                        "line": 0,
                        "match": recorded_data_dir_str,
                        "text": (
                            f"install_manifest.json 'data_dir' ({recorded_data_dir_str!r}) is in another OS path format "
                            "and cannot be resolved on this host without an explicit local --data-dir mapping"
                        ),
                    })
                    cross_os_unavailable = True
                eff_data_root = None
        else:
            eff_data_root = Path(recorded_data_dir_str)
    else:
        try:
            if (installed_tree / "active_release.json").exists() or (installed_tree / ".pending_commit.json").exists():
                eff_data_root = installed_tree
        except OSError as exc:
            findings.append({
                "kind": "read_error",
                "file": str(installed_tree),
                "line": 0,
                "match": "active_release.json",
                "text": f"unable to inspect managed data pointers in {installed_tree}: {exc}",
            })

    is_colocated_data = False
    if eff_data_root is not None:
        if is_cross_os_receipt and receipt_declares_colocated and not explicit_data_dir_supplied:
            is_colocated_data = True
        else:
            try:
                is_colocated_data = bool(
                    eff_data_root.exists()
                    and not eff_data_root.is_symlink()
                    and eff_data_root.resolve() == installed_tree.resolve()
                )
            except OSError:
                is_colocated_data = False

    verified_payload_keys: set[str] = set()
    allowed_meta_rels: set[str] = set()
    verified_release_files: Dict[str, str] = {}
    # N10 / L1 P1-08: Inspect managed data root strictly whenever explicit --data-dir was given,
    # a release was declared, stage binding is required, or the data root exists on disk.
    # Only an unused absent separate root from an app-only receipt (no release declared, no explicit --data-dir)
    # is tolerated without a false missing_data_root error.
    if eff_data_root is not None:
        try:
            eff_data_absent = (not eff_data_root.exists()) and (not eff_data_root.is_symlink())
        except OSError as exc:
            eff_data_absent = False
            findings.append({
                "kind": "read_error",
                "file": str(eff_data_root),
                "line": 0,
                "match": str(eff_data_root),
                "text": f"unable to inspect managed data root {eff_data_root}: {exc}",
            })
        unused_absent_app_only = (
            (not explicit_data_dir_supplied)
            and (not expect_release_declared)
            and (not require_stage_release_binding)
            and eff_data_absent
        )
        if not unused_absent_app_only:
            v_pks, a_metas, v_rel_files, md_findings, md_scanned, _ret_idx_sha = _validate_managed_data_root(
                eff_data_root,
                root,
                public_key=public_key,
                production=production_index,
                expect_release_declared=expect_release_declared,
                expected_staged_index_sha256=expected_staged_index_sha256,
                require_stage_release_binding=require_stage_release_binding,
            )
            verified_payload_keys = v_pks
            allowed_meta_rels = a_metas
            verified_release_files = v_rel_files
            findings.extend(md_findings)
            if not is_colocated_data:
                files_scanned += md_scanned
    elif require_stage_release_binding and expected_staged_index_sha256:
        findings.append({
            "kind": "installed_vs_staged_index_mismatch",
            "file": "active_release.json",
            "line": 0,
            "match": expected_staged_index_sha256,
            "text": (
                f"release evidence requires an installed active release bound to staged index "
                f"{expected_staged_index_sha256[:16]}..., but no managed data root exists"
            ),
        })

    # L1 P1-05: Compare independently derived distribution static hashes SEPARATELY against receipt and disk
    # (NEVER letting the receipt self-validate its own uninstaller/launcher bytes!).
    receipt_generated: Dict[str, str] = {}
    for rel_k, sha_v in receipt_hashes.items():
        if not rel_k.startswith(("app/maya_app/", "maya_app/")):
            receipt_generated[rel_k] = sha_v

    independent_static_hashes: Dict[str, str] = {}
    if expected_package_hashes is not None and receipt_doc is not None:
        dist_static, dist_findings = _derive_expected_distribution_static_hashes(root, installed_tree, receipt_doc)
        findings.extend(dist_findings)
        independent_static_hashes.update(dist_static)
    if expected_generated_hashes is not None:
        for rel_k, sha_v in expected_generated_hashes.items():
            independent_static_hashes[rel_k.replace("\\", "/").lstrip("/")] = str(sha_v).strip().lower()

    # Separate check #1: compare independently derived expected static map against install_manifest.json receipt!
    if receipt_doc is not None and independent_static_hashes:
        for exp_rel, exp_sha in sorted(independent_static_hashes.items()):
            rec_sha = receipt_generated.get(exp_rel)
            if rec_sha is None:
                findings.append({
                    "kind": "install_receipt_missing_output",
                    "file": exp_rel,
                    "line": 0,
                    "match": exp_rel,
                    "text": f"expected static output {exp_rel!r} is missing from install_manifest.json receipt",
                })
            elif rec_sha != exp_sha:
                findings.append({
                    "kind": "install_receipt_digest_mismatch",
                    "file": exp_rel,
                    "line": 0,
                    "match": rec_sha,
                    "text": f"install_manifest.json receipt SHA-256 for {exp_rel!r} disagrees with independent distribution digest",
                })

    # Separate check #2: verify EVERY independently derived required static output (uninstall, launcher,
    # in-prefix shims, bundled runtime executable when runtime_bundled=True) is declared in the receipt!
    if receipt_doc is not None:
        for req_static in sorted(required_static_rels):
            if req_static not in receipt_generated:
                findings.append({
                    "kind": "install_receipt_missing_output",
                    "file": req_static,
                    "line": 0,
                    "match": req_static,
                    "text": f"required installer output {req_static!r} missing from install_manifest.json receipt",
                })

    # Separate check #3 (for disk): NEVER copy a receipt's own runtime/* digest as the independent expected digest (L1 P1-05)!
    norm_expected_runtime: Optional[Dict[str, str]] = None
    if expected_runtime_hashes is not None:
        norm_expected_runtime = {
            k.replace("\\", "/").lstrip("/"): str(v).strip().lower()
            for k, v in expected_runtime_hashes.items()
        }
    elif expected_generated_hashes is not None:
        # Caller explicitly provided generated static hashes including runtime/* entries -> treat as independent runtime map.
        rt_from_gen = {
            k.replace("\\", "/").lstrip("/"): str(v).strip().lower()
            for k, v in expected_generated_hashes.items()
            if k.replace("\\", "/").lstrip("/").startswith("runtime/")
        }
        if rt_from_gen:
            norm_expected_runtime = rt_from_gen

    # L1 P1-05: Always compare against the full expected distribution runtime inventory WHENEVER
    # norm_expected_runtime is supplied (even without expected_package_hashes, and EVEN IF the receipt
    # tampers runtime_bundled=False so a tampered receipt can NEVER switch off runtime verification)!
    distribution_expects_runtime = bool(norm_expected_runtime)
    if expected_package_hashes is not None and runtime_declared and norm_expected_runtime is None:
        findings.append({
            "kind": "unverified_bundled_runtime",
            "file": "runtime/",
            "line": 0,
            "match": "runtime_bundled",
            "text": (
                "install_manifest.json declares runtime_bundled=True, but no independent distribution "
                "runtime inventory was supplied (cannot mark distribution verification passed using receipt digests alone)"
            ),
        })
    if norm_expected_runtime is not None:
        if distribution_expects_runtime and not runtime_declared and receipt_doc is not None:
            findings.append({
                "kind": "install_receipt_runtime_mismatch",
                "file": "install_manifest.json",
                "line": 0,
                "match": "runtime_bundled",
                "text": (
                    "install_manifest.json sets runtime_bundled=False while the chosen distribution supplies "
                    f"{len(norm_expected_runtime or {})} bundled runtime file(s)"
                ),
            })
        elif runtime_declared and len(norm_expected_runtime) == 0 and receipt_doc is not None:
            findings.append({
                "kind": "install_receipt_runtime_mismatch",
                "file": "install_manifest.json",
                "line": 0,
                "match": "runtime_bundled",
                "text": (
                    "install_manifest.json sets runtime_bundled=True while the chosen distribution supplies no bundled runtime"
                ),
            })
        if receipt_doc is not None and (runtime_declared or distribution_expects_runtime):
            receipt_rt_map = {k: v for k, v in receipt_generated.items() if k.startswith("runtime/")}
            for exp_rt_rel, exp_rt_sha in sorted(norm_expected_runtime.items()):
                rec_rt_sha = receipt_rt_map.get(exp_rt_rel)
                if rec_rt_sha is None:
                    findings.append({
                        "kind": "install_receipt_missing_output",
                        "file": exp_rt_rel,
                        "line": 0,
                        "match": exp_rt_rel,
                        "text": f"expected distribution runtime file {exp_rt_rel!r} missing from install_manifest.json receipt",
                    })
                elif rec_rt_sha != exp_rt_sha:
                    findings.append({
                        "kind": "install_receipt_digest_mismatch",
                        "file": exp_rt_rel,
                        "line": 0,
                        "match": rec_rt_sha,
                        "text": f"install_manifest.json receipt SHA-256 for runtime file {exp_rt_rel!r} disagrees with independent distribution digest",
                    })
            for extra_rec_rt in sorted(set(receipt_rt_map.keys()) - set(norm_expected_runtime.keys())):
                findings.append({
                    "kind": "install_receipt_unexpected_runtime_file",
                    "file": extra_rec_rt,
                    "line": 0,
                    "match": extra_rec_rt,
                    "text": f"install_manifest.json declares extra runtime file {extra_rec_rt!r} absent from distribution runtime inventory",
                })

    def _expected_static_hash_for_disk(rel: str) -> Optional[str]:
        if rel in independent_static_hashes:
            return independent_static_hashes[rel]
        if expected_package_hashes is not None:
            return None
        return receipt_generated.get(rel)

    def _is_verified_managed_data_rel(rel: str) -> bool:
        if not is_colocated_data:
            return False
        if rel in (".install.lock", "active_release.json"):
            return True
        if rel in allowed_meta_rels:
            return True
        if rel in verified_release_files:
            return True
        if _is_legitimate_user_mutable_rel(rel):
            return True
        return False

    rel_files: Dict[str, int] = {}
    reported_retired_dirs: set[str] = set()
    _USER_MUTABLE_TOP_DIRS = frozenset({"models", "logs", "config", "cache", "downloads"})
    tree_children: List[Path] = []
    try:
        tree_children = sorted(installed_tree.rglob("*"))
    except OSError as exc:
        findings.append(
            {
                "kind": "read_error",
                "file": str(installed_tree),
                "line": 0,
                "match": str(installed_tree),
                "text": f"failed enumerating installed tree {installed_tree}: {exc}",
            }
        )
    for child in tree_children:
        rel = child.relative_to(installed_tree).as_posix()
        parts = child.relative_to(installed_tree).parts
        try:
            child_is_symlink = child.is_symlink()
        except OSError as exc:
            findings.append(
                {
                    "kind": "read_error",
                    "file": rel,
                    "line": 0,
                    "match": rel,
                    "text": f"failed inspecting installed tree entry {rel}: {exc}",
                }
            )
            continue
        if child_is_symlink:
            findings.append(
                {
                    "kind": "installed_tree_symlink",
                    "file": rel,
                    "line": 0,
                    "match": rel,
                    "text": f"symlink disallowed inside installed tree: {rel}",
                }
            )
            continue

        # N10: Apply mutable user-data directory rules BEFORE retired legacy directory scanning!
        in_colocated_user_mutable_dir = bool(is_colocated_data and parts and parts[0] in _USER_MUTABLE_TOP_DIRS)

        try:
            child_is_dir = child.is_dir()
            child_is_file = (not child_is_dir) and child.is_file()
        except OSError as exc:
            findings.append(
                {
                    "kind": "read_error",
                    "file": rel,
                    "line": 0,
                    "match": rel,
                    "text": f"failed checking type of installed tree entry {rel}: {exc}",
                }
            )
            continue

        # L1 P1-05 / N10: Recursively inspect ALL non-user-mutable directory components for retired legacy directories,
        # recognizing current module paths (releases/<verified_key>/modules/<id>) ONLY within verified releases!
        if not in_colocated_user_mutable_dir:
            dir_parts_end = len(parts) if child_is_dir else max(0, len(parts) - 1)
            for idx in range(dir_parts_end):
                comp_low = parts[idx].lower()
                if comp_low not in _RETIRED_INSTALLED_TOP_DIRS:
                    continue
                if comp_low == "serve" and idx >= 1 and parts[idx - 1] == "maya_app":
                    continue
                if (
                    comp_low in _ALLOWED_MODEL_MANIFEST_DIR_NAMES
                    and idx >= 3
                    and parts[idx - 3 : idx] == ("maya_app", "resources", "models")
                ):
                    continue
                if (
                    is_colocated_data
                    and idx == 3
                    and parts[0] == "releases"
                    and parts[1] in verified_payload_keys
                    and parts[2] == "modules"
                    and comp_low in _IN_SCOPE_MODULE_DIR_NAMES
                ):
                    continue
                dir_rel = "/".join(parts[: idx + 1])
                if dir_rel not in reported_retired_dirs:
                    reported_retired_dirs.add(dir_rel)
                    findings.append(
                        {
                            "kind": "installed_tree_retired_path",
                            "file": dir_rel,
                            "line": 0,
                            "match": parts[idx],
                            "text": f"retired legacy directory {parts[idx]!r} found in installed tree: {dir_rel}",
                        }
                    )

        if child_is_file:
            try:
                st_info = child.stat()
                sz = st_info.st_size
            except OSError as exc:
                findings.append(
                    {
                        "kind": "read_error",
                        "file": rel,
                        "line": 0,
                        "match": rel,
                        "text": f"failed to stat installed tree file {rel}: {exc}",
                    }
                )
                continue
            files_scanned += 1
            rel_files[rel] = sz
            stem_low = child.stem.lower()
            name_low = child.name.lower()
            suffix_low = child.suffix.lower()
            # N10: Apply mutable user-data directory/file classification rules BEFORE stem-matching
            # against retired binary names so legitimate saved configs/models (e.g. config/models/maya-ds4.json,
            # models/ds4/maya-ds4.gguf) pass in a co-located prefix while actual retired executables still fail!
            _RETIRED_EXEC_SUFFIXES = frozenset({
                ".exe", ".bat", ".cmd", ".sh", ".ps1", ".so", ".dll", ".dylib", ".com",
            })
            _PURE_USER_DATA_SUFFIXES = frozenset({
                ".json", ".gguf", ".gguf_file", ".fitq", ".safetensors",
                ".log", ".txt", ".jinja", ".model", ".vocab", ".lock", ".part", ".tmp",
            })
            if in_colocated_user_mutable_dir:
                is_retired_exec = (
                    name_low in _RETIRED_BINARY_STEMS
                    or (stem_low in _RETIRED_BINARY_STEMS and suffix_low in _RETIRED_EXEC_SUFFIXES)
                    or (
                        os.name != "nt"
                        and stem_low in _RETIRED_BINARY_STEMS
                        and suffix_low not in _PURE_USER_DATA_SUFFIXES
                        and bool(st_info.st_mode & 0o111)
                    )
                )
            else:
                is_retired_exec = (stem_low in _RETIRED_BINARY_STEMS or name_low in _RETIRED_BINARY_STEMS)
            if is_retired_exec:
                findings.append(
                    {
                        "kind": "installed_tree_legacy_binary",
                        "file": rel,
                        "line": 0,
                        "match": child.name,
                        "text": f"retired legacy binary found in installed tree: {rel}",
                    }
                )

    if files_scanned == 0:
        findings.append(
            {
                "kind": "empty_scan_scope",
                "file": str(installed_tree),
                "line": 0,
                "match": "installed_tree",
                "text": f"installed tree contains 0 inspectable files: {installed_tree}",
            }
        )
        return findings, 0

    if "app/__init__.py" in rel_files or "__init__.py" in rel_files:
        findings.append(
            {
                "kind": "invalid_package_layout",
                "file": "app/__init__.py" if "app/__init__.py" in rel_files else "__init__.py",
                "line": 0,
                "match": "__init__.py",
                "text": "installed tree uses non-canonical bare __init__.py layout (expected app/maya_app/__init__.py or maya_app/__init__.py)",
            }
        )

    # L1 P1-05 / A28: Enforce ONE single canonical package root (rejecting dual roots!).
    has_nested_root = "app/maya_app/__init__.py" in rel_files
    has_direct_root = "maya_app/__init__.py" in rel_files
    if has_nested_root and has_direct_root:
        findings.append(
            {
                "kind": "dual_package_root",
                "file": "maya_app/__init__.py",
                "line": 0,
                "match": "dual_root",
                "text": "installed tree contains dual package roots (both app/maya_app/__init__.py and maya_app/__init__.py)",
            }
        )
    elif not (has_nested_root or has_direct_root):
        findings.append(
            {
                "kind": "invalid_package_layout",
                "file": str(installed_tree),
                "line": 0,
                "match": "maya_app/__init__.py",
                "text": "installed tree lacks canonical app/maya_app/__init__.py or maya_app/__init__.py",
            }
        )

    prefix = "app/" if (has_nested_root and not has_direct_root) else ""
    pkg_prefix = f"{prefix}maya_app/"
    required_canonical = [f"maya_app/{m}" for m in req_py]
    required_canonical.extend(f"maya_app/resources/models/{mid}/manifest.json" for mid in req_models)
    required_canonical.extend(f"maya_app/web/{w}" for w in req_web)
    required_canonical.extend(f"maya_app/locales/{lf}" for lf in req_locales)

    for canonical_rel in required_canonical:
        inst_rel = f"{prefix}{canonical_rel}"
        if rel_files.get(inst_rel, 0) <= 0:
            findings.append(
                {
                    "kind": "incomplete_installed_tree",
                    "file": inst_rel,
                    "line": 0,
                    "match": inst_rel,
                    "text": f"installed tree missing or empty required file: {inst_rel}",
                }
            )

    # L1 P1-05 / N10: Verify EVERY file in installed_tree in ONE of three strict buckets:
    #   1. Static Python package (<prefix>maya_app/*) -> exact SHA-256 match against built wheel/package (and receipt).
    #   2. Static installer-generated files (uninstall.py, shims incl. custom in-prefix bin dirs, runtime/*, launcher.pyw, icon, dist-info) ->
    #      exact path + SHA-256 match against generated_inventory (BOTH receipt AND disk!),
    #      ZERO broad location-only runtime/bin exemptions!
    #   3. Co-located managed data (active_release.json, .install.lock, release_meta/*, releases/<verified>/*,
    #      plus legitimate user-mutable files under library.json / logs / config / cache / downloads / models)!
    # ALWAYS verify recorded receipt hashes against disk even in installed-only mode (expected_package_hashes is None)!
    if receipt_hashes:
        for rec_rel, rec_sha in sorted(receipt_hashes.items()):
            rec_path = installed_tree / rec_rel
            try:
                rec_ok = (not rec_path.is_symlink()) and rec_path.is_file()
            except OSError as exc:
                findings.append(
                    {
                        "kind": "read_error",
                        "file": rec_rel,
                        "line": 0,
                        "match": rec_rel,
                        "text": f"failed inspecting receipt-tracked file {rec_rel}: {exc}",
                    }
                )
                continue
            if not rec_ok:
                findings.append(
                    {
                        "kind": "incomplete_installed_tree",
                        "file": rec_rel,
                        "line": 0,
                        "match": rec_rel,
                        "text": f"recorded file in install_manifest.json missing from disk: {rec_rel}",
                    }
                )
                continue
            try:
                disk_sha = hashlib.sha256(rec_path.read_bytes()).hexdigest()
                if disk_sha != rec_sha:
                    findings.append(
                        {
                            "kind": "installed_tree_digest_mismatch",
                            "file": rec_rel,
                            "line": 0,
                            "match": disk_sha,
                            "text": (
                                f"installed file {rec_rel} SHA-256 ({disk_sha[:12]}...) "
                                f"does not match install_manifest.json receipt ({rec_sha[:12]}...)"
                            ),
                        }
                    )
            except OSError as exc:
                findings.append(
                    {
                        "kind": "read_error",
                        "file": rec_rel,
                        "line": 0,
                        "match": rec_rel,
                        "text": f"failed reading receipt-tracked file {rec_rel}: {exc}",
                    }
                )

    if receipt_doc is not None:
        for req_static in sorted(required_static_rels):
            req_p = installed_tree / req_static
            try:
                req_ok = (not req_p.is_symlink()) and req_p.is_file()
            except OSError as exc:
                findings.append(
                    {
                        "kind": "read_error",
                        "file": req_static,
                        "line": 0,
                        "match": req_static,
                        "text": f"failed inspecting required installer static output {req_static}: {exc}",
                    }
                )
                continue
            if not req_ok:
                findings.append(
                    {
                        "kind": "incomplete_installed_tree",
                        "file": req_static,
                        "line": 0,
                        "match": req_static,
                        "text": f"required installer static output missing from disk: {req_static}",
                    }
                )

    if expected_package_hashes is not None:
        installed_pkg_map: Dict[str, str] = {}
        seen_static_disk: set[str] = set()
        disk_runtime_rels: set[str] = set()
        for rel in sorted(rel_files):
            if rel.startswith(pkg_prefix):
                norm_rel = "maya_app/" + rel[len(pkg_prefix):]
                installed_pkg_map[norm_rel] = rel
            elif rel in _INSTALLER_RECEIPT_EXACT_FILES:
                continue
            elif _is_verified_managed_data_rel(rel):
                continue
            elif rel.startswith("runtime/"):
                disk_runtime_rels.add(rel)
                if norm_expected_runtime is not None:
                    exp_rt_sha = norm_expected_runtime.get(rel)
                    if exp_rt_sha is None:
                        findings.append(
                            {
                                "kind": "added_runtime_file",
                                "file": rel,
                                "line": 0,
                                "match": rel,
                                "text": f"added runtime file on disk absent from distribution runtime inventory: {rel}",
                            }
                        )
                    else:
                        try:
                            actual_rt_sha = hashlib.sha256((installed_tree / rel).read_bytes()).hexdigest()
                            if actual_rt_sha != exp_rt_sha:
                                findings.append(
                                    {
                                        "kind": "changed_runtime_file",
                                        "file": rel,
                                        "line": 0,
                                        "match": actual_rt_sha,
                                        "text": (
                                            f"changed runtime file {rel} SHA-256 ({actual_rt_sha[:12]}...) "
                                            f"does not match distribution runtime digest ({exp_rt_sha[:12]}...)"
                                        ),
                                    }
                                )
                        except OSError as exc:
                            findings.append(
                                {
                                    "kind": "read_error",
                                    "file": rel,
                                    "line": 0,
                                    "match": rel,
                                    "text": f"failed reading runtime file {rel}: {exc}",
                                }
                            )
                elif not runtime_declared:
                    findings.append(
                        {
                            "kind": "added_runtime_file",
                            "file": rel,
                            "line": 0,
                            "match": rel,
                            "text": f"unexpected runtime file on disk while runtime_bundled is not True: {rel}",
                        }
                    )
                else:
                    # unverified_bundled_runtime already emitted above; also flag any disk file absent from receipt.
                    if rel not in receipt_generated:
                        findings.append(
                            {
                                "kind": "added_runtime_file",
                                "file": rel,
                                "line": 0,
                                "match": rel,
                                "text": f"untracked runtime file on disk absent from receipt: {rel}",
                            }
                        )
            else:
                exp_static_sha = _expected_static_hash_for_disk(rel)
                if exp_static_sha is not None and _is_valid_generated_static_path(
                    rel,
                    allowed_custom_rels=allowed_custom_static_rels,
                    allow_runtime=runtime_declared,
                ):
                    seen_static_disk.add(rel)
                    try:
                        actual_g_sha = hashlib.sha256((installed_tree / rel).read_bytes()).hexdigest()
                        if actual_g_sha != exp_static_sha:
                            findings.append(
                                {
                                    "kind": "installed_tree_digest_mismatch",
                                    "file": rel,
                                    "line": 0,
                                    "match": actual_g_sha,
                                    "text": (
                                        f"installer-generated file {rel} SHA-256 ({actual_g_sha[:12]}...) "
                                        f"does not match independent distribution digest ({exp_static_sha[:12]}...)"
                                    ),
                                }
                            )
                    except OSError as exc:
                        findings.append(
                            {
                                "kind": "read_error",
                                "file": rel,
                                "line": 0,
                                "match": rel,
                                "text": f"failed reading installer-generated file {rel}: {exc}",
                            }
                        )
                elif _INSTALLER_DIST_INFO_RE.match(rel) and not rel.endswith(".py") and receipt_doc is None and not independent_static_hashes:
                    # Plain unpacked wheel directory (no install_manifest.json): allow dist-info metadata files.
                    continue
                else:
                    findings.append(
                        {
                            "kind": "unexpected_installed_file",
                            "file": rel,
                            "line": 0,
                            "match": rel,
                            "text": (
                                f"unexpected file outside {pkg_prefix} not in verified distribution static inventory "
                                f"or verified managed release data: {rel}"
                            ),
                        }
                    )
        # L1 P1-05: Always report missing expected distribution runtime files EVEN IF receipt sets runtime_bundled=False!
        if norm_expected_runtime is not None:
            for missing_rt in sorted(set(norm_expected_runtime.keys()) - disk_runtime_rels):
                findings.append(
                    {
                        "kind": "missing_runtime_file",
                        "file": missing_rt,
                        "line": 0,
                        "match": missing_rt,
                        "text": f"missing expected runtime file from distribution runtime inventory: {missing_rt}",
                    }
                )
        for missing_gen in sorted(set(independent_static_hashes.keys()) - seen_static_disk):
            if missing_gen.startswith("runtime/"):
                continue
            if _is_valid_generated_static_path(
                missing_gen,
                allowed_custom_rels=allowed_custom_static_rels,
                allow_runtime=runtime_declared,
            ):
                findings.append(
                    {
                        "kind": "incomplete_installed_tree",
                        "file": missing_gen,
                        "line": 0,
                        "match": missing_gen,
                        "text": f"missing expected installer-generated file from distribution inventory: {missing_gen}",
                    }
                )
        expected_keys = set(expected_package_hashes.keys())
        installed_keys = set(installed_pkg_map.keys())
        for missing_rel in sorted(expected_keys - installed_keys):
            if missing_rel not in required_canonical:
                findings.append(
                    {
                        "kind": "incomplete_installed_tree",
                        "file": f"{prefix}{missing_rel}",
                        "line": 0,
                        "match": missing_rel,
                        "text": f"installed tree missing shipped file from built package: {prefix}{missing_rel}",
                    }
                )
        for extra_rel in sorted(installed_keys - expected_keys):
            findings.append(
                {
                    "kind": "unexpected_installed_file",
                    "file": installed_pkg_map[extra_rel],
                    "line": 0,
                    "match": extra_rel,
                    "text": f"installed tree contains extra unshipped file not present in built package: {installed_pkg_map[extra_rel]}",
                }
            )
        for common_rel in sorted(expected_keys & installed_keys):
            inst_rel = installed_pkg_map[common_rel]
            try:
                actual_sha = hashlib.sha256((installed_tree / inst_rel).read_bytes()).hexdigest()
                if actual_sha != expected_package_hashes[common_rel]:
                    findings.append(
                        {
                            "kind": "installed_tree_digest_mismatch",
                            "file": inst_rel,
                            "line": 0,
                            "match": actual_sha,
                            "text": (
                                f"installed tree file {inst_rel} SHA-256 ({actual_sha[:12]}...) "
                                f"does not match built package ({expected_package_hashes[common_rel][:12]}...)"
                            ),
                        }
                    )
            except OSError as exc:
                findings.append(
                    {
                        "kind": "read_error",
                        "file": inst_rel,
                        "line": 0,
                        "match": inst_rel,
                        "text": f"failed reading installed tree file {inst_rel} for digest check: {exc}",
                    }
                )
    else:
        disk_runtime_rels_nopkg: set[str] = set()
        for rel in sorted(rel_files):
            if rel.startswith("runtime/") and norm_expected_runtime is not None:
                disk_runtime_rels_nopkg.add(rel)
                exp_rt_sha = norm_expected_runtime.get(rel)
                if exp_rt_sha is None:
                    findings.append(
                        {
                            "kind": "added_runtime_file",
                            "file": rel,
                            "line": 0,
                            "match": rel,
                            "text": f"added runtime file on disk absent from distribution runtime inventory: {rel}",
                        }
                    )
                else:
                    try:
                        actual_rt_sha = hashlib.sha256((installed_tree / rel).read_bytes()).hexdigest()
                        if actual_rt_sha != exp_rt_sha:
                            findings.append(
                                {
                                    "kind": "changed_runtime_file",
                                    "file": rel,
                                    "line": 0,
                                    "match": actual_rt_sha,
                                    "text": (
                                        f"changed runtime file {rel} SHA-256 ({actual_rt_sha[:12]}...) "
                                        f"does not match distribution runtime digest ({exp_rt_sha[:12]}...)"
                                    ),
                                }
                            )
                    except OSError as exc:
                        findings.append(
                            {
                                "kind": "read_error",
                                "file": rel,
                                "line": 0,
                                "match": rel,
                                "text": f"failed reading runtime file {rel}: {exc}",
                            }
                        )
            elif (
                not rel.startswith(pkg_prefix)
                and not _is_verified_managed_data_rel(rel)
                and rel not in _INSTALLER_RECEIPT_EXACT_FILES
                and rel not in receipt_generated
                and rel not in independent_static_hashes
                and rel.endswith(".py")
                and rel != "uninstall.py"
            ):
                findings.append(
                    {
                        "kind": "unexpected_installed_file",
                        "file": rel,
                        "line": 0,
                        "match": rel,
                        "text": f"stray Python file outside {pkg_prefix} in installed tree: {rel}",
                    }
                )
        # L1 P1-05: Compare explicitly supplied expected_runtime_hashes even when expected_package_hashes is None!
        if norm_expected_runtime is not None:
            for missing_rt in sorted(set(norm_expected_runtime.keys()) - disk_runtime_rels_nopkg):
                findings.append(
                    {
                        "kind": "missing_runtime_file",
                        "file": missing_rt,
                        "line": 0,
                        "match": missing_rt,
                        "text": f"missing expected runtime file from distribution runtime inventory: {missing_rt}",
                    }
                )

    init_rel = f"{prefix}maya_app/__init__.py"
    ui_rel = f"{prefix}maya_app/web/settings.js"
    if canonical_version and rel_files.get(init_rel, 0) > 0:
        try:
            init_txt = (installed_tree / init_rel).read_text(encoding="utf-8", errors="replace")
            m = re.search(r'^__version__\s*=\s*"([^"]+)"', init_txt, re.MULTILINE)
            found_ver = m.group(1).strip() if m else None
            if found_ver != canonical_version:
                findings.append(
                    {
                        "kind": "version_mismatch",
                        "file": init_rel,
                        "line": 0,
                        "match": str(found_ver or ""),
                        "text": f"installed tree {init_rel} version {found_ver!r} != VERSION {canonical_version!r}",
                    }
                )
        except OSError as exc:
            findings.append(
                {
                    "kind": "read_error",
                    "file": init_rel,
                    "line": 0,
                    "match": init_rel,
                    "text": f"failed reading installed tree {init_rel}: {exc}",
                }
            )
    if canonical_version and rel_files.get(ui_rel, 0) > 0:
        try:
            ui_txt = (installed_tree / ui_rel).read_text(encoding="utf-8", errors="replace")
            m_ui = re.search(r'\|\|\s*"v([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9._-]+)?)"', ui_txt, re.MULTILINE)
            found_ui = m_ui.group(1).strip() if m_ui else None
            if found_ui != canonical_version:
                findings.append(
                    {
                        "kind": "version_mismatch",
                        "file": ui_rel,
                        "line": 0,
                        "match": str(found_ui or ""),
                        "text": f"installed tree {ui_rel} UI version {found_ui!r} != VERSION {canonical_version!r}",
                    }
                )
        except OSError as exc:
            findings.append(
                {
                    "kind": "read_error",
                    "file": ui_rel,
                    "line": 0,
                    "match": ui_rel,
                    "text": f"failed reading installed tree {ui_rel}: {exc}",
                }
            )

    return findings, files_scanned


def _check_hygiene_detailed(
    root: Path,
    *,
    include_docs: bool = False,
    include_cpp_tests: bool = False,
    release_mode: bool = False,
    built_package: Optional[Path] = None,
    installed_tree: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    signed_index: Optional[Path] = None,
    staged_release_dir: Optional[Path] = None,
    binary_version: Optional[str] = None,
    core_bin: Optional[Path] = None,
    linux_installer: Optional[Path] = None,
    bundled_runtime_dir: Optional[Path] = None,
    expected_runtime_hashes: Optional[Mapping[str, str]] = None,
    public_key: Optional[Any] = None,
    production_index: bool = True,
    expected_staged_index_sha256: Optional[str] = None,
    require_stage_release_binding: bool = False,
) -> Tuple[List[Dict[str, Any]], int, List[Dict[str, Any]], int]:
    findings: List[Dict[str, Any]] = []
    installed_findings: List[Dict[str, Any]] = []
    installed_scanned = 0
    root_err = _validate_root_dir(root)
    if root_err is not None:
        return [root_err], 0, [], 0
    if release_mode:
        include_docs = True
        include_cpp_tests = True
        mandatory_dirs = (
            "maya_app",
            "maya_app/resources/models",
            "maya_app/web",
            "maya-core",
            "packaging",
            "packaging/windows",
            "packaging/linux",
            "tests/maya-core",
            "docs/maya-core",
        )
        mandatory_files = (
            "START-MAYA.bat",
            "maya.sh",
            "setup.sh",
            "pyproject.toml",
            "VERSION",
            "docs/maya-core/CUTOVER_PARITY_RECORDS.md",
            "docs/maya-core/LEGACY_RETIREMENT_CHECKLIST.md",
            "packaging/windows/build-installer.ps1",
            "packaging/windows/MayaEngine.iss",
            "packaging/windows/install-per-user.ps1",
            "packaging/windows/uninstall.ps1",
            "packaging/linux/build-installer.sh",
            "packaging/linux/install.py",
        )
        for rel_d in mandatory_dirs:
            try:
                is_d = (root / rel_d).is_dir()
            except OSError as exc:
                findings.append(
                    {
                        "kind": "read_error",
                        "file": rel_d,
                        "line": 0,
                        "match": rel_d,
                        "text": f"unable to inspect mandatory release directory {rel_d}: {exc}",
                    }
                )
                continue
            if not is_d:
                findings.append(
                    {
                        "kind": "missing_mandatory_input",
                        "file": rel_d,
                        "line": 0,
                        "match": rel_d,
                        "text": f"mandatory release directory missing: {rel_d}",
                    }
                )
        for rel_f in mandatory_files:
            try:
                is_f = (root / rel_f).is_file()
            except OSError as exc:
                findings.append(
                    {
                        "kind": "read_error",
                        "file": rel_f,
                        "line": 0,
                        "match": rel_f,
                        "text": f"unable to inspect mandatory release file {rel_f}: {exc}",
                    }
                )
                continue
            if not is_f:
                findings.append(
                    {
                        "kind": "missing_mandatory_input",
                        "file": rel_f,
                        "line": 0,
                        "match": rel_f,
                        "text": f"mandatory release file missing: {rel_f}",
                    }
                )
        for label, base_rel, globs in (
            ("docs/maya-core inventory", "docs/maya-core", ("*.md",)),
            ("maya-core C++ inventory", "maya-core", ("*.cpp", "*.cu", "*.h", "*.hpp")),
            ("tests/maya-core C++ inventory", "tests/maya-core", ("*.cpp", "*.cu", "*.h", "*.hpp")),
            ("tests/maya-core Python inventory", "tests/maya-core", ("*.py",)),
        ):
            base_p = root / base_rel
            try:
                if base_p.is_dir():
                    matched = any(any(base_p.rglob(g)) for g in globs)
                    if not matched:
                        findings.append(
                            {
                                "kind": "empty_mandatory_inventory",
                                "file": base_rel,
                                "line": 0,
                                "match": base_rel,
                                "text": f"{label} is empty under {base_rel}",
                            }
                        )
            except OSError as exc:
                findings.append(
                    {
                        "kind": "read_error",
                        "file": base_rel,
                        "line": 0,
                        "match": base_rel,
                        "text": f"unable to scan {label} under {base_rel}: {exc}",
                    }
                )
        try:
            has_res_mod = (root / "maya_app" / "resources" / "__init__.py").is_file()
        except OSError as exc:
            has_res_mod = False
            findings.append(
                {
                    "kind": "read_error",
                    "file": "maya_app/resources/__init__.py",
                    "line": 0,
                    "match": "resources",
                    "text": f"unable to inspect packaged resources module: {exc}",
                }
            )
        if has_res_mod:
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            try:
                from maya_app.resources import verify_installed_resources

                res_ok, missing_res = verify_installed_resources(
                    web_dir=root / "maya_app" / "web",
                    models_dir=root / "maya_app" / "resources" / "models",
                )
                if not res_ok:
                    for mrel in missing_res:
                        findings.append(
                            {
                                "kind": "missing_mandatory_input",
                                "file": f"maya_app/{mrel}",
                                "line": 0,
                                "match": mrel,
                                "text": f"mandatory packaged resource missing: {mrel}",
                            }
                        )
            except Exception as exc:
                findings.append(
                    {
                        "kind": "missing_mandatory_input",
                        "file": "maya_app/resources/__init__.py",
                        "line": 0,
                        "match": "resources",
                        "text": f"failed to verify packaged resources: {exc}",
                    }
                )
        else:
            for mid in ("qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"):
                m_rel = f"maya_app/resources/models/{mid}/manifest.json"
                try:
                    has_mf = (root / m_rel).is_file()
                except OSError as exc:
                    findings.append(
                        {
                            "kind": "read_error",
                            "file": m_rel,
                            "line": 0,
                            "match": m_rel,
                            "text": f"unable to inspect mandatory model manifest {m_rel}: {exc}",
                        }
                    )
                    continue
                if not has_mf:
                    findings.append(
                        {
                            "kind": "missing_mandatory_input",
                            "file": m_rel,
                            "line": 0,
                            "match": m_rel,
                            "text": f"mandatory model manifest missing: {m_rel}",
                        }
                    )

        # A16 / L1 P1-05 / L1 P2-01 / I01 / N15 / N25: Resolve staged_release_dir ONCE under a shared generation lease,
        # run check_version_consistency FIRST (which enforces outer size & member limits and collects the installer's
        # runtime inventory in ONE bounded pass on ONE open handle!), and use the selected installer as the
        # authoritative runtime reference (comparing EVERY supplied map, including explicit empty {}, against it!).
        caller_rt_hashes: Optional[Dict[str, str]] = (
            {
                k.replace("\\", "/").lstrip("/"): str(v).strip().lower()
                for k, v in expected_runtime_hashes.items()
            }
            if expected_runtime_hashes is not None
            else None
        )
        eff_rt_hashes: Optional[Dict[str, str]] = None
        dir_rt_hashes: Optional[Dict[str, str]] = None
        if bundled_runtime_dir is not None:
            rt_dir_p = Path(bundled_runtime_dir)
            if _is_self_referential_runtime_dir(rt_dir_p, Path(installed_tree) if installed_tree is not None else None):
                findings.append(
                    {
                        "kind": "self_referential_runtime_dir",
                        "file": str(rt_dir_p),
                        "line": 0,
                        "match": str(rt_dir_p),
                        "text": (
                            f"--bundled-runtime-dir ({rt_dir_p}) overlaps --installed-tree ({installed_tree}); "
                            "refusing to use installed runtime as its own independent reference"
                        ),
                    }
                )
            else:
                rt_h, rt_f = _extract_runtime_hashes_from_dir(rt_dir_p)
                findings.extend(rt_f)
                if not rt_f:
                    dir_rt_hashes = rt_h

        with contextlib.ExitStack() as _stage_lease_stack:
            pinned_stage_dir: Optional[Path] = None
            stage_lease_failed = False
            if staged_release_dir is not None:
                try:
                    if str(root) not in sys.path:
                        sys.path.insert(0, str(root))
                    from tools.maya_core_release_pack import acquire_stage_generation_lease

                    pinned_stage_dir = _stage_lease_stack.enter_context(
                        acquire_stage_generation_lease(Path(staged_release_dir))
                    )
                except Exception as exc:
                    findings.append(
                        {
                            "kind": "read_error",
                            "file": str(staged_release_dir),
                            "line": 0,
                            "match": "staged_release_dir",
                            "text": f"failed resolving staged generation directory: {exc}",
                        }
                    )
                    pinned_stage_dir = None
                    stage_lease_failed = True

            try:
                from tools.check_version_consistency import check_version_consistency
            except ImportError:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                from check_version_consistency import check_version_consistency
            try:
                v_res = check_version_consistency(
                    root,
                    signed_index_path=signed_index,
                    staged_release_dir=(None if stage_lease_failed else pinned_stage_dir),
                    public_key=public_key,
                    binary_version=binary_version,
                    core_bin=core_bin,
                    linux_installer_path=linux_installer,
                    release_gate=True,
                    production_index=production_index,
                )
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                v_res = {
                    "passed": False,
                    "release_approved": False,
                    "canonical_version": None,
                    "checked": {},
                    "findings": [{"surface": "VERSION", "error": f"version consistency gate read error: {exc}"}],
                    "linux_installer_runtime_hashes": None,
                }

            # L1 P1-05 / N25: Selected installer is ALWAYS the authoritative runtime reference!
            # Compare EVERY other supplied map (bundled_runtime_dir AND caller expected_runtime_hashes,
            # including an explicit empty {} map) against it and never let a caller map displace it.
            inst_rt_hashes = v_res.get("linux_installer_runtime_hashes")
            if isinstance(inst_rt_hashes, dict):
                norm_inst_rt = {
                    k.replace("\\", "/").lstrip("/"): str(v).strip().lower()
                    for k, v in inst_rt_hashes.items()
                }
                if dir_rt_hashes is not None and dir_rt_hashes != norm_inst_rt:
                    findings.append(
                        {
                            "kind": "conflicting_runtime_inventory",
                            "file": str(bundled_runtime_dir),
                            "line": 0,
                            "match": str(linux_installer),
                            "text": (
                                f"--bundled-runtime-dir ({bundled_runtime_dir}) disagrees with bundled runtime "
                                f"inventory inside --linux-installer ({linux_installer})"
                            ),
                        }
                    )
                if caller_rt_hashes is not None and caller_rt_hashes != norm_inst_rt:
                    findings.append(
                        {
                            "kind": "conflicting_runtime_inventory",
                            "file": "expected_runtime_hashes",
                            "line": 0,
                            "match": str(linux_installer),
                            "text": (
                                f"supplied expected_runtime_hashes ({len(caller_rt_hashes)} entries) disagrees with "
                                f"authoritative bundled runtime inventory inside --linux-installer ({len(norm_inst_rt)} entries)"
                            ),
                        }
                    )
                eff_rt_hashes = dict(norm_inst_rt)
            elif linux_installer is None:
                if caller_rt_hashes is not None and dir_rt_hashes is not None and caller_rt_hashes != dir_rt_hashes:
                    findings.append(
                        {
                            "kind": "conflicting_runtime_inventory",
                            "file": str(bundled_runtime_dir),
                            "line": 0,
                            "match": "expected_runtime_hashes",
                            "text": (
                                f"--bundled-runtime-dir ({bundled_runtime_dir}) disagrees with supplied "
                                "expected_runtime_hashes"
                            ),
                        }
                    )
                if dir_rt_hashes is not None:
                    eff_rt_hashes = dict(dir_rt_hashes)
                elif caller_rt_hashes is not None:
                    eff_rt_hashes = dict(caller_rt_hashes)
            for vf in v_res.get("findings") or []:
                findings.append(
                    {
                        "kind": "version_mismatch",
                        "file": str(vf.get("surface") or "VERSION"),
                        "line": 0,
                        "match": str(vf.get("found") or ""),
                        "text": str(vf.get("error") or "version mismatch"),
                    }
                )
            if not v_res.get("release_approved"):
                findings.append(
                    {
                        "kind": "version_release_not_approved",
                        "file": "VERSION",
                        "line": 0,
                        "match": str(v_res.get("canonical_version") or ""),
                        "text": (
                            "release-mode hygiene gate requires check_version_consistency release_approved=True "
                            "(production policy, real native core_bin, full runnable app, and matching Linux installer payload if supplied)"
                        ),
                    }
                )

            # I01: Verify exact agreement between caller's expected_staged_index_sha256 and version gate's staged digest!
            v_stage_idx_sha = str((v_res.get("checked") or {}).get("staged_index_canon_sha256") or "").strip().lower() or None
            if expected_staged_index_sha256 and v_stage_idx_sha and expected_staged_index_sha256.lower() != v_stage_idx_sha:
                findings.append(
                    {
                        "kind": "stage_generation_mismatch",
                        "file": str(pinned_stage_dir or staged_release_dir or "staged_release_dir"),
                        "line": 0,
                        "match": v_stage_idx_sha,
                        "text": (
                            f"version check inspected staged index {v_stage_idx_sha[:16]}... "
                            f"which disagrees with expected resolved generation {expected_staged_index_sha256[:16]}..."
                        ),
                    }
                )
            elif expected_staged_index_sha256 and pinned_stage_dir is not None and v_stage_idx_sha is None:
                findings.append(
                    {
                        "kind": "stage_generation_mismatch",
                        "file": str(pinned_stage_dir),
                        "line": 0,
                        "match": expected_staged_index_sha256,
                        "text": "version check did not return staged_index_canon_sha256 to confirm generation agreement",
                    }
                )

            # A28 / L1 P1-05 / L1 P1-08 / I01: Require BOTH --built-package AND --installed-tree in --release-mode,
            # reuse the SINGLE resolved generation directory pinned_stage_dir, and assert exact digest agreement!
            pkg_hashes: Optional[Dict[str, str]] = None
            resolved_stage_idx_sha = (expected_staged_index_sha256.lower() if expected_staged_index_sha256 else None) or v_stage_idx_sha
            if built_package is None:
                findings.append(
                    {
                        "kind": "missing_built_package",
                        "file": "built_package",
                        "line": 0,
                        "match": "--built-package",
                        "text": "release-mode hygiene gate requires --built-package <wheel|archive> to inspect shipped inventory",
                    }
                )
            else:
                bp_findings, bp_hashes = _inspect_built_package_with_hashes(root, Path(built_package), v_res.get("canonical_version"))
                findings.extend(bp_findings)
                if bp_hashes:
                    pkg_hashes = bp_hashes
                    # Tie built_package to pinned_stage_dir app archive (NEVER re-resolving .current-generation!).
                    if pinned_stage_dir is not None:
                        s_idx_path = pinned_stage_dir / "index.json"
                        try:
                            if s_idx_path.is_symlink() or not s_idx_path.is_file():
                                raise OSError(f"staged index missing or symlinked: {s_idx_path}")
                            s_doc = json.loads(s_idx_path.read_bytes().decode("utf-8", errors="strict"))
                            if not isinstance(s_doc, dict):
                                findings.append(
                                    {
                                        "kind": "invalid_staged_release",
                                        "file": str(s_idx_path),
                                        "line": 0,
                                        "match": "index.json",
                                        "text": f"staged index {s_idx_path} root must be a JSON object (skipping dependent app comparison)",
                                    }
                                )
                            else:
                                from maya_app.install.crypto import canonical_json_bytes

                                app_check_idx_sha = hashlib.sha256(canonical_json_bytes(s_doc)).hexdigest()
                                if resolved_stage_idx_sha is None:
                                    resolved_stage_idx_sha = app_check_idx_sha
                                elif app_check_idx_sha != resolved_stage_idx_sha:
                                    findings.append(
                                        {
                                            "kind": "stage_generation_mismatch",
                                            "file": str(s_idx_path),
                                            "line": 0,
                                            "match": app_check_idx_sha,
                                            "text": (
                                                f"staged app check observed index {app_check_idx_sha[:16]}... "
                                                f"which disagrees with resolved generation {resolved_stage_idx_sha[:16]}..."
                                            ),
                                        }
                                    )
                                core_sec = s_doc.get("core")
                                app_sec = s_doc.get("app")
                                if (core_sec is not None and not isinstance(core_sec, dict)) or (
                                    app_sec is not None and not isinstance(app_sec, dict)
                                ):
                                    findings.append(
                                        {
                                            "kind": "invalid_staged_release",
                                            "file": str(s_idx_path),
                                            "line": 0,
                                            "match": "core/app",
                                            "text": f"staged index {s_idx_path} has non-object 'core' or 'app' section (skipping dependent app comparison)",
                                        }
                                    )
                                else:
                                    sel_v = str(
                                        (core_sec.get("latest") if isinstance(core_sec, dict) else None)
                                        or s_doc.get("version")
                                        or ""
                                    )
                                    app_meta = app_sec.get(sel_v) if isinstance(app_sec, dict) else None
                                    if not isinstance(app_meta, dict) or not isinstance(app_meta.get("filename"), str):
                                        findings.append(
                                            {
                                                "kind": "staged_app_missing",
                                                "file": str(s_idx_path),
                                                "line": 0,
                                                "match": sel_v,
                                                "text": f"staged index {s_idx_path} missing app[{sel_v!r}].filename for built-package binding",
                                            }
                                        )
                                    else:
                                        staged_app_zip = pinned_stage_dir / app_meta["filename"]
                                        if staged_app_zip.is_symlink() or not staged_app_zip.is_file():
                                            findings.append(
                                                {
                                                    "kind": "staged_app_missing",
                                                    "file": str(staged_app_zip),
                                                    "line": 0,
                                                    "match": app_meta["filename"],
                                                    "text": f"staged release app archive missing or symlinked: {staged_app_zip}",
                                                }
                                            )
                                        else:
                                            sa_findings, sa_hashes = _inspect_built_package_with_hashes(
                                                root, staged_app_zip, v_res.get("canonical_version")
                                            )
                                            findings.extend(sa_findings)
                                            bp_keys = set(bp_hashes.keys())
                                            sa_keys = set(sa_hashes.keys())
                                            for only_bp in sorted(bp_keys - sa_keys):
                                                findings.append(
                                                    {
                                                        "kind": "built_package_vs_staged_mismatch",
                                                        "file": only_bp,
                                                        "line": 0,
                                                        "match": only_bp,
                                                        "text": f"built package contains file {only_bp} absent from staged release app archive {staged_app_zip.name}",
                                                    }
                                                )
                                            for only_sa in sorted(sa_keys - bp_keys):
                                                findings.append(
                                                    {
                                                        "kind": "built_package_vs_staged_mismatch",
                                                        "file": only_sa,
                                                        "line": 0,
                                                        "match": only_sa,
                                                        "text": f"staged release app archive {staged_app_zip.name} contains file {only_sa} absent from built package",
                                                    }
                                                )
                                            for k_rel in sorted(bp_keys & sa_keys):
                                                if bp_hashes[k_rel] != sa_hashes[k_rel]:
                                                    findings.append(
                                                        {
                                                            "kind": "built_package_vs_staged_mismatch",
                                                            "file": k_rel,
                                                            "line": 0,
                                                            "match": bp_hashes[k_rel],
                                                            "text": f"built package {k_rel} digest disagrees with staged release app archive {staged_app_zip.name}",
                                                        }
                                                    )
                        except (OSError, UnicodeDecodeError, ValueError) as exc:
                            findings.append(
                                {
                                    "kind": "read_error",
                                    "file": str(s_idx_path),
                                    "line": 0,
                                    "match": "staged_release_dir",
                                    "text": f"failed reading staged release app archive for built-package binding: {exc}",
                                }
                            )

            if installed_tree is None:
                findings.append(
                    {
                        "kind": "missing_installed_tree",
                        "file": "installed_tree",
                        "line": 0,
                        "match": "--installed-tree",
                        "text": "release-mode hygiene gate requires --installed-tree <dir> verified against built package digests",
                    }
                )
            else:
                installed_findings, installed_scanned = inspect_installed_tree(
                    Path(installed_tree),
                    root,
                    canonical_version=v_res.get("canonical_version"),
                    expected_package_hashes=pkg_hashes,
                    expected_runtime_hashes=eff_rt_hashes,
                    data_dir=data_dir,
                    public_key=public_key,
                    production_index=production_index,
                    expected_staged_index_sha256=resolved_stage_idx_sha,
                    require_stage_release_binding=require_stage_release_binding,
                )
    elif installed_tree is not None:
        # L1 P1-05: Support standalone installed-tree + runtime-inventory verification directly through
        # public check_hygiene(..., release_mode=False) matching the CLI path!
        ver_file = root / "VERSION"
        c_ver_sa: Optional[str] = None
        try:
            if ver_file.exists() or ver_file.is_symlink():
                c_ver_sa = ver_file.read_bytes().decode("utf-8", errors="strict").strip()
        except (OSError, UnicodeDecodeError) as exc:
            findings.append(
                {
                    "kind": "read_error",
                    "file": "VERSION",
                    "line": 0,
                    "match": "VERSION",
                    "text": f"unable to read VERSION: {exc}",
                }
            )
        caller_rt_sa: Optional[Dict[str, str]] = (
            {
                k.replace("\\", "/").lstrip("/"): str(v).strip().lower()
                for k, v in expected_runtime_hashes.items()
            }
            if expected_runtime_hashes is not None
            else None
        )
        dir_rt_sa: Optional[Dict[str, str]] = None
        eff_rt_sa: Optional[Dict[str, str]] = None
        if bundled_runtime_dir is not None:
            rt_dp_sa = Path(bundled_runtime_dir)
            if _is_self_referential_runtime_dir(rt_dp_sa, Path(installed_tree)):
                findings.append(
                    {
                        "kind": "self_referential_runtime_dir",
                        "file": str(rt_dp_sa),
                        "line": 0,
                        "match": str(rt_dp_sa),
                        "text": (
                            f"--bundled-runtime-dir ({rt_dp_sa}) overlaps --installed-tree ({installed_tree}); "
                            "refusing self-referential runtime inventory"
                        ),
                    }
                )
            else:
                rt_h_sa, rt_f_sa = _extract_runtime_hashes_from_dir(rt_dp_sa)
                findings.extend(rt_f_sa)
                if not rt_f_sa:
                    dir_rt_sa = rt_h_sa
        if linux_installer is not None:
            try:
                from tools.check_version_consistency import _inspect_linux_installer_bounded_with_runtime
            except ImportError:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                from check_version_consistency import _inspect_linux_installer_bounded_with_runtime
            _li_chk_sa, li_f_sa, li_rt_sa = _inspect_linux_installer_bounded_with_runtime(
                Path(linux_installer),
                c_ver_sa or "0.0.0",
                root=root,
                staged_index_canon_sha=expected_staged_index_sha256,
                public_key=public_key,
                require_production=False,
            )
            for lf_sa in li_f_sa:
                findings.append(
                    {
                        "kind": "version_mismatch",
                        "file": str(lf_sa.get("surface") or "linux_installer"),
                        "line": 0,
                        "match": str(lf_sa.get("found") or ""),
                        "text": str(lf_sa.get("error") or "linux installer inspection error"),
                    }
                )
            if isinstance(li_rt_sa, dict):
                norm_li_sa = {
                    k.replace("\\", "/").lstrip("/"): str(v).strip().lower()
                    for k, v in li_rt_sa.items()
                }
                if dir_rt_sa is not None and dir_rt_sa != norm_li_sa:
                    findings.append(
                        {
                            "kind": "conflicting_runtime_inventory",
                            "file": str(bundled_runtime_dir),
                            "line": 0,
                            "match": str(linux_installer),
                            "text": (
                                f"--bundled-runtime-dir ({bundled_runtime_dir}) disagrees with bundled runtime "
                                f"inventory inside --linux-installer ({linux_installer})"
                            ),
                        }
                    )
                if caller_rt_sa is not None and caller_rt_sa != norm_li_sa:
                    findings.append(
                        {
                            "kind": "conflicting_runtime_inventory",
                            "file": "expected_runtime_hashes",
                            "line": 0,
                            "match": str(linux_installer),
                            "text": (
                                f"supplied expected_runtime_hashes ({len(caller_rt_sa)} entries) disagrees with "
                                f"authoritative bundled runtime inventory inside --linux-installer ({len(norm_li_sa)} entries)"
                            ),
                        }
                    )
                eff_rt_sa = dict(norm_li_sa)
        else:
            if caller_rt_sa is not None and dir_rt_sa is not None and caller_rt_sa != dir_rt_sa:
                findings.append(
                    {
                        "kind": "conflicting_runtime_inventory",
                        "file": str(bundled_runtime_dir),
                        "line": 0,
                        "match": "expected_runtime_hashes",
                        "text": (
                            f"--bundled-runtime-dir ({bundled_runtime_dir}) disagrees with supplied "
                            "expected_runtime_hashes"
                        ),
                    }
                )
            if dir_rt_sa is not None:
                eff_rt_sa = dict(dir_rt_sa)
            elif caller_rt_sa is not None:
                eff_rt_sa = dict(caller_rt_sa)
        pkg_hashes_sa: Optional[Dict[str, str]] = None
        if built_package is not None:
            bp_f_sa, bp_h_sa = _inspect_built_package_with_hashes(root, Path(built_package), c_ver_sa)
            findings.extend(bp_f_sa)
            if bp_h_sa:
                pkg_hashes_sa = bp_h_sa
        installed_findings, installed_scanned = inspect_installed_tree(
            Path(installed_tree),
            root,
            canonical_version=c_ver_sa,
            expected_package_hashes=pkg_hashes_sa,
            expected_runtime_hashes=eff_rt_sa,
            data_dir=data_dir,
            public_key=public_key,
            production_index=production_index,
            expected_staged_index_sha256=expected_staged_index_sha256,
            require_stage_release_binding=require_stage_release_binding,
        )
    elif expected_runtime_hashes is not None or bundled_runtime_dir is not None:
        findings.append(
            {
                "kind": "unsupported_input_combination",
                "file": "expected_runtime_hashes",
                "line": 0,
                "match": "installed_tree",
                "text": (
                    "expected_runtime_hashes / bundled_runtime_dir requires installed_tree "
                    "(or release_mode=True) so the runtime inventory can actually be verified"
                ),
            }
        )

    examined = 0
    for path in _iter_hygiene_files(
        root,
        include_docs=include_docs,
        include_cpp_tests=include_cpp_tests,
    ):
        rel = path.relative_to(root).as_posix()
        if rel in HYGIENE_SELF_PATHS or rel in HISTORICAL_HYGIENE_DOCS:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            findings.append(
                {
                    "kind": "read_error",
                    "file": rel,
                    "line": 0,
                    "match": rel,
                    "text": f"unreadable file during hygiene scan: {exc}",
                }
            )
            continue
        examined += 1
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in HARDCODED_HOME_PATTERNS:
                m = pat.search(line)
                if m:
                    findings.append(
                        {
                            "kind": "hardcoded_home_path",
                            "file": rel,
                            "line": lineno,
                            "match": m.group(0),
                            "text": line.strip()[:160],
                        }
                    )
                    break
    if examined == 0:
        findings.append(
            {
                "kind": "empty_scan_scope",
                "file": str(root),
                "line": 0,
                "match": "hygiene",
                "text": f"requested hygiene scope examined 0 files under {root}",
            }
        )
    return findings, examined, installed_findings, installed_scanned


def check_hygiene(
    root: Path,
    *,
    include_docs: bool = False,
    include_cpp_tests: bool = False,
    release_mode: bool = False,
    built_package: Optional[Path] = None,
    installed_tree: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    signed_index: Optional[Path] = None,
    staged_release_dir: Optional[Path] = None,
    binary_version: Optional[str] = None,
    core_bin: Optional[Path] = None,
    linux_installer: Optional[Path] = None,
    bundled_runtime_dir: Optional[Path] = None,
    expected_runtime_hashes: Optional[Mapping[str, str]] = None,
    public_key: Optional[Any] = None,
    production_index: bool = True,
    expected_staged_index_sha256: Optional[str] = None,
    require_stage_release_binding: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    eff_require_binding = (
        bool(require_stage_release_binding)
        if require_stage_release_binding is not None
        else bool(release_mode and staged_release_dir is not None)
    )
    h_findings, _h_cnt, it_findings, _it_cnt = _check_hygiene_detailed(
        root,
        include_docs=include_docs,
        include_cpp_tests=include_cpp_tests,
        release_mode=release_mode,
        built_package=built_package,
        installed_tree=installed_tree,
        data_dir=data_dir,
        signed_index=signed_index,
        staged_release_dir=staged_release_dir,
        binary_version=binary_version,
        core_bin=core_bin,
        linux_installer=linux_installer,
        bundled_runtime_dir=bundled_runtime_dir,
        expected_runtime_hashes=expected_runtime_hashes,
        public_key=public_key,
        production_index=production_index,
        expected_staged_index_sha256=expected_staged_index_sha256,
        require_stage_release_binding=eff_require_binding,
    )
    return h_findings + it_findings


def _check_project_maya_urls_detailed(root: Path, *, url_scope: str = "all") -> Tuple[List[Dict[str, Any]], int]:
    """Audit live repo files for stale project-maya references returning post-filter examined file count (L1 P1-04)."""
    if url_scope not in ("core", "all"):
        raise ValueError(f"unsupported url_scope {url_scope!r}; expected 'core' or 'all'")
    root_err = _validate_root_dir(root)
    if root_err is not None:
        return [root_err], 0

    findings: List[Dict[str, Any]] = []
    examined = 0
    core_prefixes = (
        "maya-core/",
        "maya_app/",
        "tests/maya-core/",
        "docs/maya-core/",
        "tools/maya_core_",
    )
    for path in _iter_live_files(root, include_docs=True):
        rel = path.relative_to(root).as_posix()
        if rel in GATE_SELF_PATHS:
            continue
        if url_scope == "core" and not rel.startswith(core_prefixes):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            findings.append(
                {
                    "kind": "read_error",
                    "scope": url_scope,
                    "file": rel,
                    "line": 0,
                    "match": rel,
                    "text": f"unreadable file during URL scan: {exc}",
                }
            )
            continue
        examined += 1
        for lineno, line in enumerate(text.splitlines(), 1):
            # The compatibility reader still accepts the original public slug.
            # Scan URL targets even in those files. A local checkout name or a
            # CLI switch is not a repository URL.
            if rel in {"maya_app/install/repo_identity.py", "maya_app/runtime_parity.py"}:
                if not re.search(r"github\.com[:/]", line, re.I):
                    continue
            line = line.replace("--check-project-maya-urls", "").replace("/project-maya-core/", "/")
            m = PROJECT_MAYA_URL_RE.search(line)
            if m:
                findings.append(
                    {
                        "kind": "project_maya_reference",
                        "scope": url_scope,
                        "file": rel,
                        "line": lineno,
                        "match": m.group(0),
                        "text": line.strip()[:160],
                    }
                )
    if examined == 0:
        findings.append(
            {
                "kind": "empty_scan_scope",
                "scope": url_scope,
                "file": str(root),
                "line": 0,
                "match": "urls",
                "text": f"requested URL scan scope ({url_scope}) examined 0 files under {root}",
            }
        )
    return findings, examined


def check_project_maya_urls(root: Path, *, url_scope: str = "all") -> List[Dict[str, Any]]:
    """Audit live repo files for stale project-maya references before/after repo rename."""
    findings, _examined = _check_project_maya_urls_detailed(root, url_scope=url_scope)
    return findings


def _retirement_files(root: Path) -> Iterable[Path]:
    """Cover tracked files including docs, gate sources, binary files and unusual extensions.

    Include new, untracked sources too. A source distribution can run without Git.
    """
    if (root / ".git").exists():
        paths = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root
        )
        for raw in paths.split(b"\0"):
            if raw:
                yield root / os.fsdecode(raw)
        return
    ignored = SKIP_DIR_NAMES - {"docs", "third_party"}
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in ignored and not d.startswith("build-"))
        for name in sorted(files):
            yield Path(base) / name


# Model aliases are still data in v1 configuration readers and v2 CLI manifests.
# These allowances only concern executable names in text. File names, binaries,
# build targets and the retired codename are checked independently.
_ALIAS_READERS = frozenset({
    "maya_app/config_store.py", "maya_app/legacy_upgrade.py", "maya_app/registry.py",
    "maya_app/serve/engine_process.py", "maya-core/python/test_core_registry.py",
    "models/qwen4moe/manifest.json", "maya_app/resources/models/qwen4moe/manifest.json",
})
_DIAGNOSTIC_SOURCES = frozenset({
    "maya-core/gpu/q4g_ctx.cu", "maya-core/q4_main.cpp",
    "maya-core/src/exec/blocks/q4_dev_tiers.cpp",
})


def _is_compatibility_reference(rel: str, line: str, match: re.Match[str]) -> bool:
    """Recognize migration inputs, old log prefixes and versioned comparison data."""
    if match.group() == "maya-ds4" and rel.endswith((".cpp", ".h")):
        # The expert profile lives in a data directory named after the former executable.
        before, after = line[:match.start()], line[match.end():]
        if after.startswith(("/expert-profile.bin", '" / "expert-profile.bin"')):
            return True
        if before.lstrip().startswith("std::filesystem::create_directories(") and before.endswith('/ "'):
            return after.strip() == '");'
    if rel == "maya_app/serve/engine_process.py" and ("``" + match.group() + "``") in line:
        return line.lstrip().startswith("``")
    if rel == "tests/maya-core/test_check_file.cpp":
        return 'doc.at("format")' in line and 'header stubs"' in line
    if rel in _ALIAS_READERS:
        return ('"' + match.group() + '"') in line and (
            line.lstrip().startswith('"') or "cli_aliases" in line
        )
    if rel in _DIAGNOSTIC_SOURCES:
        return line[match.end():].startswith(": ") and match.group() == "maya-qwen4moe"
    if rel in {"maya-core/q4_modes.h", "maya-core/metal/q4m_backend.cpp"}:
        return line.lstrip().startswith("//")
    if rel.startswith(("tests/maya-core/test_", "tools/test_")):
        # Migration and rejection tests construct v1 configs and fake binaries.
        return rel.endswith(".py")
    if rel == "tools/maya_core_ab_cutover.py":
        return '"legacy_exe":' in line or line.lstrip().startswith("#")
    if rel == "tools/maya_quants.py":
        return line.lstrip().startswith(("#", '"', "return ", "if inst.", "exe.startswith")) or (
            "config" in line or "maya-" in line.partition("#")[2]
        )
    if rel in {"tools/qwen4moe_setup.py", "tools/qwen4moe_cal.py"}:
        return "config" in line or "maya-qwen4moe/" in line or line.lstrip().startswith(
            ("OLD_ENGINE =", "DIR_NAME =", "return got or", 'own: "', "names on screen")
        )
    if rel in {"tools/qwen4/make_header_stubs.py", "tools/qwen4/make_spec_manifest.py",
               "tests/maya-core/real_stubs/real_headers.json", "tools/qwen4/spec_manifest.json"}:
        return '"format":' in line
    return False


def _check_retired_detailed(
    root: Path,
    models: Sequence[str],
    *,
    mode: str = "retain-out-of-scope",
) -> Tuple[List[Dict[str, Any]], int]:
    if mode not in RETIREMENT_MODES:
        raise ValueError(f"unknown retirement mode {mode!r}; expected one of {RETIREMENT_MODES}")
    root_err = _validate_root_dir(root)
    if root_err is not None:
        return [root_err], 0

    findings: List[Dict[str, Any]] = []
    examined = 0

    if mode == "full-1a":
        for rel_dir in FULL_1A_LEGACY_DIRS + FULL_1A_EXTRA_DIRS:
            if (root / rel_dir).exists():
                findings.append(
                    {
                        "kind": "legacy_dir_exists",
                        "model": "full-1a",
                        "file": rel_dir,
                        "line": 0,
                        "match": rel_dir,
                    }
                )
        # Keep the substring check separate from legacy executable matching.
        # A migration fixture may legitimately name a v1 binary but no path or
        # content (including this gate) may contain the retired codename.
        binaries = re.compile("|".join(pat for tag, pat in FULL_1A_LEGACY_TOKENS if tag == "legacy_bin"), re.I)
        needle = LEGACY_CODENAME.encode("ascii")
        try:
            files = list(_retirement_files(root))
        except (OSError, subprocess.CalledProcessError) as exc:
            return [{"kind": "read_error", "model": "full-1a", "file": str(root),
                     "line": 0, "match": "file inventory", "text": str(exc)}], 0
        for path in files:
            rel = path.relative_to(root).as_posix()

            def report(kind: str, match: str, lineno: int = 0, text: str = "") -> None:
                findings.append({"kind": kind, "model": "full-1a", "file": rel,
                                 "line": lineno, "match": match, "text": text.strip()[:160]})

            if LEGACY_CODENAME in rel.lower():
                report("legacy_codename_path", LEGACY_CODENAME)
            if binaries.fullmatch(path.name):
                report("legacy_binary", path.name)
            try:
                raw = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
            except OSError as exc:
                report("read_error", rel, text=str(exc))
                continue
            examined += 1
            folded = raw.lower()
            if needle in folded:
                for lineno, data in enumerate(raw.split(b"\n"), 1):
                    if needle in data.lower():
                        report("legacy_codename", LEGACY_CODENAME, lineno, data[:160].decode("utf-8", "replace"))
            if (b"maya-" not in folded or rel in GATE_SELF_PATHS or rel.startswith(("docs/", "third_party/"))
                    or path.name not in LIVE_TEXT_NAMES and path.suffix.lower() not in LIVE_TEXT_EXTS):
                continue
            for lineno, line in enumerate(raw.decode("utf-8", "replace").splitlines(), 1):
                if "maya-" not in line.lower():
                    continue
                for m in binaries.finditer(line):
                    if not _is_compatibility_reference(rel, line, m):
                        report("legacy_reference", m.group(), lineno, line)
        if examined == 0:
            findings.append(
                {
                    "kind": "empty_scan_scope",
                    "model": "full-1a",
                    "file": str(root),
                    "line": 0,
                    "match": "retired",
                    "text": f"requested retired scan (full-1a) examined 0 files under {root}",
                }
            )
        return findings, examined

    selected: List[str] = []
    for m in models:
        if m == "all":
            selected.extend(RETIREMENT_SPECS.keys())
        elif m in RETIREMENT_SPECS:
            selected.append(m)
        else:
            raise ValueError(
                f"unknown retirement model {m!r}; expected one of {sorted(RETIREMENT_SPECS)} or 'all'"
            )
    ordered = list(dict.fromkeys(selected))

    compiled: List[Tuple[str, re.Pattern[str]]] = []
    for model_id in ordered:
        spec = RETIREMENT_SPECS[model_id]
        for rel_dir in spec["legacy_dirs"]:
            if (root / rel_dir).exists():
                findings.append(
                    {
                        "kind": "legacy_dir_exists",
                        "model": model_id,
                        "file": rel_dir,
                        "line": 0,
                        "match": rel_dir,
                    }
                )
        for rel_file in spec.get("legacy_files", ()):
            if (root / rel_file).exists():
                findings.append(
                    {
                        "kind": "legacy_file_exists",
                        "model": model_id,
                        "file": rel_file,
                        "line": 0,
                        "match": rel_file,
                    }
                )
        for pat_str in spec["legacy_tokens"]:
            compiled.append((model_id, re.compile(pat_str, re.IGNORECASE)))

    for path in _iter_live_files(root, include_docs=False):
        rel = path.relative_to(root).as_posix()
        if rel in GATE_SELF_PATHS or rel == "CHANGELOG.md":
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            findings.append(
                {
                    "kind": "read_error",
                    "model": "retired",
                    "file": rel,
                    "line": 0,
                    "match": rel,
                    "text": f"unreadable file during retired scan: {exc}",
                }
            )
            continue
        examined += 1
        for lineno, line in enumerate(text.splitlines(), 1):
            for model_id, pat in compiled:
                m = pat.search(line)
                if m:
                    findings.append(
                        {
                            "kind": "legacy_reference",
                            "model": model_id,
                            "file": rel,
                            "line": lineno,
                            "match": m.group(0),
                            "text": line.strip()[:160],
                        }
                    )
    if examined == 0:
        findings.append(
            {
                "kind": "empty_scan_scope",
                "model": "retired",
                "file": str(root),
                "line": 0,
                "match": "retired",
                "text": f"requested retired scan examined 0 files under {root}",
            }
        )
    return findings, examined


def check_retired(
    root: Path,
    models: Sequence[str],
    *,
    mode: str = "retain-out-of-scope",
) -> List[Dict[str, Any]]:
    findings, _examined = _check_retired_detailed(root, models, mode=mode)
    return findings


def check_hygiene_with_stats(
    root: Path,
    *,
    include_docs: bool = False,
    include_cpp_tests: bool = False,
    release_mode: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    findings, examined, _it_f, _it_n = _check_hygiene_detailed(
        root,
        include_docs=include_docs,
        include_cpp_tests=include_cpp_tests,
        release_mode=release_mode,
    )
    return findings, examined


def check_package_dir(pkg_dir: Path, *, check_urls: bool = True) -> List[Dict[str, Any]]:
    """Scan an unpacked package or built payload directory for retired remnants and hygiene violations."""
    findings: List[Dict[str, Any]] = []
    if not pkg_dir.is_dir():
        return [
            {
                "kind": "missing_package_dir",
                "file": str(pkg_dir),
                "line": 0,
                "match": str(pkg_dir),
                "text": f"package directory not found: {pkg_dir}",
            }
        ]
    compiled_1a: List[Tuple[str, re.Pattern[str]]] = [
        (tag, re.compile(pat, re.IGNORECASE)) for tag, pat in FULL_1A_LEGACY_TOKENS
    ]
    file_count = 0
    for dirpath, dirnames, filenames in os.walk(pkg_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", ".git"))
        for fname in sorted(filenames):
            path = Path(dirpath) / fname
            file_count += 1
            rel = path.relative_to(pkg_dir).as_posix()
            parts_low = [p.lower() for p in Path(rel).parts]
            if "serve" in parts_low:
                findings.append(
                    {
                        "kind": "package_legacy_dir",
                        "file": rel,
                        "line": 0,
                        "match": "serve/",
                        "text": "retired serve/ tree present inside packaged payload",
                    }
                )
            if LEGACY_CODENAME in rel.lower():
                findings.append(
                    {
                        "kind": "package_legacy_codename_path",
                        "file": rel,
                        "line": 0,
                        "match": LEGACY_CODENAME,
                    }
                )
            if path.name not in LIVE_TEXT_NAMES and path.suffix.lower() not in (LIVE_TEXT_EXTS | {".md"}):
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                for pat in HARDCODED_HOME_PATTERNS:
                    m = pat.search(line)
                    if m:
                        findings.append(
                            {
                                "kind": "package_hardcoded_home_path",
                                "file": rel,
                                "line": lineno,
                                "match": m.group(0),
                                "text": line.strip()[:160],
                            }
                        )
                        break
                for tag, pat in compiled_1a:
                    m = pat.search(line)
                    if m:
                        findings.append(
                            {
                                "kind": f"package_{tag}",
                                "file": rel,
                                "line": lineno,
                                "match": m.group(0),
                                "text": line.strip()[:160],
                            }
                        )
                if check_urls:
                    m = PROJECT_MAYA_URL_RE.search(line)
                    if m:
                        findings.append(
                            {
                                "kind": "package_stale_legacy_repo_url",
                                "file": rel,
                                "line": lineno,
                                "match": m.group(0),
                                "text": line.strip()[:160],
                            }
                        )
    if file_count == 0:
        findings.append(
            {
                "kind": "empty_package_dir",
                "file": str(pkg_dir),
                "line": 0,
                "match": str(pkg_dir),
                "text": f"package directory contains zero files: {pkg_dir}",
            }
        )
    return findings


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="H38 Cutover Retirement & Clean-Tree Hygiene Gate")
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root to audit")
    ap.add_argument(
        "--check-hygiene",
        action="store_true",
        help="Check active maya-core tests/tools/maya_app for hardcoded developer home paths",
    )
    ap.add_argument(
        "--include-docs",
        action="store_true",
        help="Also scan docs/maya-core/*.md during --check-hygiene",
    )
    ap.add_argument(
        "--include-cpp-tests",
        action="store_true",
        help="Also scan tests/maya-core/*.{cpp,cu,h,hpp} during --check-hygiene",
    )
    ap.add_argument(
        "--release-mode",
        action="store_true",
        help="Enforce strict release-mode coverage (wrappers, packaging, docs, C++ fixtures, version consistency) and fail on missing mandatory inputs",
    )
    ap.add_argument(
        "--built-package",
        type=Path,
        default=None,
        help="Built wheel/zip artifact to inspect for complete shipped inventory (required in --release-mode)",
    )
    ap.add_argument(
        "--installed-tree",
        type=Path,
        default=None,
        help="Extracted/installed application tree to inspect for complete inventory and retired artifacts (L1 P1-05)",
    )
    ap.add_argument(
        "--signed-index",
        type=Path,
        default=None,
        help="Signed release index JSON verified in --release-mode (A16)",
    )
    ap.add_argument(
        "--staged-release-dir",
        type=Path,
        default=None,
        help="Staged release directory tying index, binary, and app UI together in --release-mode (A16)",
    )
    ap.add_argument(
        "--binary-version",
        default=None,
        help="Native binary version string verified in --release-mode",
    )
    ap.add_argument(
        "--core-bin",
        type=Path,
        default=None,
        help="Native maya-core binary path to query via --version in --release-mode (A16)",
    )
    ap.add_argument(
        "--linux-installer",
        type=Path,
        default=None,
        help="Optional built Linux installer .sh inspected for embedded INSTALLER_VERSION and bundled runtime in --release-mode",
    )
    ap.add_argument(
        "--bundled-runtime-dir",
        type=Path,
        default=None,
        help="Optional distribution runtime/ directory supplying independent expected SHA-256 digests when runtime_bundled=True (L1 P1-05)",
    )
    ap.add_argument(
        "--public-key",
        default=None,
        help="Optional Ed25519 public key override for --signed-index verification",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional managed data root when separate from --installed-tree (defaults to install_manifest.json data_dir)",
    )
    ap.add_argument(
        "--check-retired",
        nargs="+",
        default=[],
        help="Model IDs (or 'all') expected to be fully retired with 0 leftover hits",
    )
    ap.add_argument(
        "--retirement-mode", "--retired-mode",
        choices=list(RETIREMENT_MODES),
        default=None,
        help="Retirement mode: retain-out-of-scope (keep 5 out-of-scope models) or full-1a (remove all 16 src/* + legacy dirs); requires --check-retired",
    )
    ap.add_argument(
        "--check-project-maya-urls",
        "--check-legacy-slug-urls",
        dest="check_project_maya_urls",
        action="store_true",
        help="Check live repo files for stale legacy repository slug references",
    )
    ap.add_argument(
        "--url-scope",
        choices=["core", "all"],
        default="all",
        help="Scope for --check-project-maya-urls (core or all; default: all)",
    )
    ap.add_argument(
        "--scan-package-dir",
        action="append",
        default=[],
        type=Path,
        help="Unpacked package or built payload directory to audit for retired remnants and hygiene",
    )
    ap.add_argument(
        "--no-hygiene",
        action="store_true",
        help="Skip hygiene scan when running --check-retired or --check-project-maya-urls alone",
    )
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    args = ap.parse_args(argv)

    if args.retirement_mode is not None and not args.check_retired:
        ap.error("--retirement-mode requires --check-retired")
    eff_retirement_mode = args.retirement_mode or "retain-out-of-scope"

    run_hygiene = (args.check_hygiene or args.release_mode or not args.no_hygiene) and (
        args.check_hygiene or args.release_mode or bool(args.check_retired) or (not args.check_project_maya_urls and args.installed_tree is None and not args.scan_package_dir)
    )
    run_installed_tree = args.installed_tree is not None or bool(args.release_mode)
    if not (run_hygiene or bool(args.check_retired) or bool(args.check_project_maya_urls) or run_installed_tree or bool(args.scan_package_dir)):
        err_report = {
            "root": str(args.root),
            "passed": False,
            "error": "no active checks selected (enable --check-hygiene, --check-retired, --check-project-maya-urls, --installed-tree, or --release-mode)",
        }
        if args.json:
            print(json.dumps(err_report, indent=2))
        else:
            print(f"ERROR: {err_report['error']}", file=sys.stderr)
        return 2

    root_err = _validate_root_dir(args.root)
    cli_errors: List[Dict[str, Any]] = []

    def _emit_cli_error(msg: str, *, code: int = 1) -> int:
        err_report = {
            "root": str(args.root),
            "passed": False,
            "error": msg,
            "hygiene_findings": [{"kind": "cli_input_error", "file": str(args.root), "line": 0, "match": msg, "text": msg}],
            "installed_tree_findings": [],
            "retired_findings": [],
            "project_maya_url_findings": [],
        }
        if args.json:
            print(json.dumps(err_report, indent=2))
        else:
            print(f"ERROR: {msg}", file=sys.stderr)
        return code

    # N15: Require a verification target whenever --public-key is supplied, and guard file reads inside structured output!
    if args.public_key and not (args.staged_release_dir or args.signed_index or args.installed_tree or args.release_mode):
        return _emit_cli_error(
            "--public-key requires --staged-release-dir, --signed-index, --installed-tree, or --release-mode",
            code=1,
        )

    pub_key: Any = None
    if args.public_key:
        pk_raw = str(args.public_key).strip()
        pk_p = Path(pk_raw)
        try:
            if pk_p.is_dir():
                return _emit_cli_error(f"--public-key path is a directory: {pk_p}", code=1)
            if pk_p.exists() or pk_p.is_symlink():
                pub_key = pk_p.read_bytes().decode("utf-8", errors="strict").strip()
            else:
                pub_key = pk_raw
        except (OSError, UnicodeDecodeError) as exc:
            return _emit_cli_error(f"unable to read --public-key file {pk_p}: {exc}", code=1)

    # L1 P1-08 / I01 / N15: Resolve staged_release_dir ONCE under a shared generation lease spanning the ENTIRE run,
    # and forward THAT concrete resolved generation directory to ALL downstream checks so version, app, and installed
    # verification always inspect the exact same generation!
    stage_id: Optional[str] = None
    staged_index_sha256: Optional[str] = None
    staged_release_ver: Optional[str] = None
    resolved_stage_dir: Optional[Path] = None

    with contextlib.ExitStack() as main_lease_stack:
        if args.staged_release_dir is not None:
            s_dir = Path(args.staged_release_dir)
            s_idx_p = s_dir / "index.json"
            try:
                if str(args.root) not in sys.path:
                    sys.path.insert(0, str(args.root))
                from maya_app.install.crypto import canonical_json_bytes, strict_json_loads
                from maya_app.install.release_index import verify_release_index
                from maya_app.install.repo_identity import get_trusted_public_keys
                from tools.maya_core_release_pack import acquire_stage_generation_lease

                s_eff_dir = main_lease_stack.enter_context(acquire_stage_generation_lease(s_dir))
                resolved_stage_dir = s_eff_dir
                s_idx_p = s_eff_dir / "index.json"
                if s_idx_p.is_symlink() or not s_idx_p.is_file():
                    raise ValueError(f"staged release index missing or symlinked: {s_idx_p}")
                sdoc = strict_json_loads(s_idx_p.read_bytes().decode("utf-8", errors="strict"))
                if not isinstance(sdoc, dict):
                    raise ValueError("staged index.json is not a JSON object")
                verified_s = verify_release_index(
                    sdoc,
                    public_key=get_trusted_public_keys(pub_key),
                    production=bool(args.release_mode),
                    require_all_in_scope_models=bool(args.release_mode),
                )
                signed_s = dict(getattr(verified_s, "signed_document", verified_s))
                staged_index_sha256 = hashlib.sha256(canonical_json_bytes(signed_s)).hexdigest()
                core_s_map = signed_s.get("core")
                s_ver = str((core_s_map.get("latest") if isinstance(core_s_map, dict) else None) or signed_s.get("version") or "").strip()
                s_plat = str(signed_s.get("platform") or "").strip()
                if not s_ver or not s_plat:
                    raise ValueError("verified staged index missing version or platform")
                stage_id = f"{s_ver}:{s_plat}:{staged_index_sha256[:16]}"
                staged_release_ver = s_ver
            except Exception as exc:
                cli_errors.append({
                    "kind": "invalid_staged_release",
                    "file": str(s_idx_p),
                    "line": 0,
                    "match": "stage_id",
                    "text": f"failed verifying staged release identity from {s_idx_p}: {exc}",
                })

        # L1 P1-04 / P1-05 / P1-08 / I01 / N25: Execute ONE unified scan per requested scope, forwarding ONE resolved generation!
        # Do NOT scan --linux-installer before check_version_consistency's bounded size/member gate!
        hygiene_findings: List[Dict[str, Any]] = []
        hygiene_scanned = 0
        installed_tree_findings: List[Dict[str, Any]] = []
        installed_tree_scanned = 0

        if run_hygiene:
            # L1 P1-05: Outside release_mode, when --installed-tree is supplied the standalone
            # installed-tree pass below owns --installed-tree, --bundled-runtime-dir,
            # --linux-installer, and --built-package so runtime inputs are validated ONCE
            # without emitting a spurious unsupported_input_combination finding here.
            hygiene_owns_installed = bool(args.release_mode) or (args.installed_tree is None)
            try:
                hygiene_findings, hygiene_scanned, it_f, it_cnt = _check_hygiene_detailed(
                    args.root,
                    include_docs=args.include_docs,
                    include_cpp_tests=args.include_cpp_tests,
                    release_mode=args.release_mode,
                    built_package=(args.built_package if hygiene_owns_installed else None),
                    installed_tree=(args.installed_tree if args.release_mode else None),
                    data_dir=args.data_dir,
                    signed_index=args.signed_index,
                    staged_release_dir=(resolved_stage_dir if args.staged_release_dir is not None else None),
                    binary_version=args.binary_version,
                    core_bin=args.core_bin,
                    linux_installer=(args.linux_installer if hygiene_owns_installed else None),
                    bundled_runtime_dir=(args.bundled_runtime_dir if hygiene_owns_installed else None),
                    expected_runtime_hashes=None,
                    public_key=pub_key,
                    expected_staged_index_sha256=staged_index_sha256,
                    require_stage_release_binding=bool(args.release_mode and args.staged_release_dir is not None),
                )
                if args.release_mode:
                    installed_tree_findings = it_f
                    installed_tree_scanned = it_cnt
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                cli_errors.append({
                    "kind": "read_error",
                    "file": str(args.root),
                    "line": 0,
                    "match": "hygiene",
                    "text": f"unhandled I/O error during hygiene scan: {exc}",
                })

        if args.installed_tree is not None and not (run_hygiene and args.release_mode):
            if root_err is not None:
                installed_tree_findings = [root_err]
                installed_tree_scanned = 0
            else:
                try:
                    ver_file = args.root / "VERSION"
                    c_ver: Optional[str] = None
                    ver_extra: List[Dict[str, Any]] = []
                    try:
                        if ver_file.exists() or ver_file.is_symlink():
                            c_ver = ver_file.read_bytes().decode("utf-8", errors="strict").strip()
                    except (OSError, UnicodeDecodeError) as exc:
                        ver_extra.append({
                            "kind": "read_error",
                            "file": "VERSION",
                            "line": 0,
                            "match": "VERSION",
                            "text": f"unable to read VERSION: {exc}",
                        })
                    # L1 P1-05 / N25: Resolve runtime inventory in standalone --installed-tree mode using bounded inspection!
                    sa_rt_hashes: Optional[Dict[str, str]] = None
                    sa_dir_rt_hashes: Optional[Dict[str, str]] = None
                    rt_extra: List[Dict[str, Any]] = []
                    if args.bundled_runtime_dir is not None:
                        rt_dp = Path(args.bundled_runtime_dir)
                        if _is_self_referential_runtime_dir(rt_dp, Path(args.installed_tree)):
                            rt_extra.append({
                                "kind": "self_referential_runtime_dir",
                                "file": str(rt_dp),
                                "line": 0,
                                "match": str(rt_dp),
                                "text": (
                                    f"--bundled-runtime-dir ({rt_dp}) overlaps --installed-tree ({args.installed_tree}); "
                                    "refusing self-referential runtime inventory"
                                ),
                            })
                        else:
                            rt_h, rt_f = _extract_runtime_hashes_from_dir(rt_dp)
                            rt_extra.extend(rt_f)
                            if not rt_f:
                                sa_dir_rt_hashes = rt_h
                    if args.linux_installer is not None:
                        try:
                            from tools.check_version_consistency import _inspect_linux_installer_bounded_with_runtime
                        except ImportError:
                            sys.path.insert(0, str(Path(__file__).resolve().parent))
                            from check_version_consistency import _inspect_linux_installer_bounded_with_runtime
                        _li_chk, li_f, li_rt_h = _inspect_linux_installer_bounded_with_runtime(
                            Path(args.linux_installer),
                            c_ver or "0.0.0",
                            root=args.root,
                            staged_index_canon_sha=staged_index_sha256,
                            public_key=pub_key,
                            require_production=bool(args.release_mode),
                        )
                        for lf in li_f:
                            rt_extra.append({
                                "kind": "version_mismatch",
                                "file": str(lf.get("surface") or "linux_installer"),
                                "line": 0,
                                "match": str(lf.get("found") or ""),
                                "text": str(lf.get("error") or "linux installer inspection error"),
                            })
                        if isinstance(li_rt_h, dict):
                            if sa_dir_rt_hashes is not None and sa_dir_rt_hashes != li_rt_h:
                                rt_extra.append({
                                    "kind": "conflicting_runtime_inventory",
                                    "file": str(args.bundled_runtime_dir),
                                    "line": 0,
                                    "match": str(args.linux_installer),
                                    "text": (
                                        f"--bundled-runtime-dir ({args.bundled_runtime_dir}) disagrees with bundled runtime "
                                        f"inventory inside --linux-installer ({args.linux_installer})"
                                    ),
                                })
                            sa_rt_hashes = dict(li_rt_h)
                    elif sa_dir_rt_hashes is not None:
                        sa_rt_hashes = dict(sa_dir_rt_hashes)

                    pkg_hashes: Optional[Dict[str, str]] = None
                    bp_extra: List[Dict[str, Any]] = []
                    if args.built_package is not None:
                        bp_extra, bp_h = _inspect_built_package_with_hashes(args.root, Path(args.built_package), c_ver)
                        pkg_hashes = bp_h if bp_h else None
                    it_f, installed_tree_scanned = inspect_installed_tree(
                        Path(args.installed_tree),
                        args.root,
                        canonical_version=c_ver,
                        expected_package_hashes=pkg_hashes,
                        expected_runtime_hashes=sa_rt_hashes,
                        data_dir=args.data_dir,
                        public_key=pub_key,
                        expected_staged_index_sha256=staged_index_sha256,
                        require_stage_release_binding=bool(args.staged_release_dir is not None),
                    )
                    installed_tree_findings = ver_extra + rt_extra + bp_extra + it_f
                except (OSError, UnicodeDecodeError, ValueError) as exc:
                    installed_tree_findings = [{
                        "kind": "read_error",
                        "file": str(args.installed_tree),
                        "line": 0,
                        "match": "installed_tree",
                        "text": f"unhandled I/O error inspecting installed tree: {exc}",
                    }]
                    installed_tree_scanned = 0

    retired_findings: List[Dict[str, Any]] = []
    retired_scanned = 0
    if args.check_retired:
        try:
            retired_findings, retired_scanned = _check_retired_detailed(
                args.root, args.check_retired, mode=eff_retirement_mode
            )
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            retired_findings = [{
                "kind": "read_error",
                "file": str(args.root),
                "line": 0,
                "match": "check_retired",
                "text": f"unhandled I/O error during retirement check: {exc}",
            }]

    url_findings: List[Dict[str, Any]] = []
    url_scanned = 0
    if args.check_project_maya_urls:
        try:
            url_findings, url_scanned = _check_project_maya_urls_detailed(args.root, url_scope=args.url_scope)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            url_findings = [{
                "kind": "read_error",
                "file": str(args.root),
                "line": 0,
                "match": "check_project_maya_urls",
                "text": f"unhandled I/O error during URL check: {exc}",
            }]

    package_dir_findings: List[Dict[str, Any]] = []
    for pkg_p in args.scan_package_dir:
        package_dir_findings.extend(check_package_dir(Path(pkg_p), check_urls=True))

    # L1 P1-08 / N15: Read optional VERSION ONLY when needed and guard reads cleanly!
    need_version_meta = bool(args.release_mode or args.staged_release_dir is not None or args.installed_tree is not None)
    release_version: Optional[str] = staged_release_ver
    if need_version_meta and release_version is None:
        ver_p = args.root / "VERSION"
        try:
            ver_exists = ver_p.exists() or ver_p.is_symlink()
        except OSError as exc:
            ver_exists = False
            cli_errors.append({
                "kind": "read_error",
                "file": "VERSION",
                "line": 0,
                "match": "VERSION",
                "text": f"unable to inspect VERSION: {exc}",
            })
        if ver_exists:
            try:
                release_version = ver_p.read_bytes().decode("utf-8", errors="strict").strip()
            except (OSError, UnicodeDecodeError) as exc:
                cli_errors.append({
                    "kind": "read_error",
                    "file": "VERSION",
                    "line": 0,
                    "match": "VERSION",
                    "text": f"unable to read VERSION: {exc}",
                })
        elif args.release_mode and not any(e.get("file") == "VERSION" for e in cli_errors):
            cli_errors.append({
                "kind": "missing_version_file",
                "file": "VERSION",
                "line": 0,
                "match": "VERSION",
                "text": f"missing VERSION file under {args.root} in --release-mode",
            })

    if cli_errors:
        hygiene_findings.extend(cli_errors)

    total = len(hygiene_findings) + len(installed_tree_findings) + len(retired_findings) + len(url_findings) + len(package_dir_findings)
    if root_err is not None and total == 0:
        hygiene_findings.append(root_err)
        total += 1

    normalized_retired_checked: List[str] = (
        list(RETIREMENT_SPECS.keys())
        if any(str(x).strip().lower() == "all" for x in args.check_retired)
        else [str(x).strip() for x in args.check_retired if str(x).strip()]
    )

    files_scanned_map = {
        "hygiene": hygiene_scanned,
        "retired": retired_scanned,
        "urls": url_scanned,
        "installed_tree": installed_tree_scanned,
    }
    # L1 P1-05 / L1 P1-08: Keep installed-only consistency distinct from distribution approval & release evidence!
    installed_only_consistency = bool(
        run_installed_tree
        and (not args.release_mode)
        and (args.built_package is None)
        and len(installed_tree_findings) == 0
        and installed_tree_scanned > 0
    )
    distribution_approved = bool(
        args.release_mode
        and args.built_package is not None
        and args.installed_tree is not None
        and args.staged_release_dir is not None
        and total == 0
    )
    release_evidence_mode = bool(args.release_mode)
    # Ordinary non-release summaries do NOT emit release-evidence stage identity inside retirement_gate_results!
    rgr_stage_id = stage_id if release_evidence_mode else None
    rgr_idx_sha = staged_index_sha256 if release_evidence_mode else None

    retirement_gate_results = {
        "check_hygiene": bool(run_hygiene and len(hygiene_findings) == 0 and hygiene_scanned > 0),
        "check_retired": bool(bool(args.check_retired) and len(retired_findings) == 0 and retired_scanned > 0),
        "check_project_maya_urls": bool(bool(args.check_project_maya_urls) and len(url_findings) == 0 and url_scanned > 0),
        "inspect_installed_tree": bool(run_installed_tree and len(installed_tree_findings) == 0 and installed_tree_scanned > 0),
        "files_scanned": dict(files_scanned_map),
        "retirement_mode": eff_retirement_mode,
        "retired_models_checked": normalized_retired_checked,
        "url_scope": args.url_scope,
        "release_version": release_version,
        "stage_id": rgr_stage_id,
        "staged_index_sha256": rgr_idx_sha,
        "release_evidence_mode": release_evidence_mode,
        "distribution_approved": distribution_approved,
    }

    report = {
        "root": str(args.root),
        "hygiene_checked": run_hygiene,
        "installed_tree_checked": run_installed_tree,
        "installed_only_consistency": installed_only_consistency,
        "distribution_approved": distribution_approved,
        "release_evidence_mode": release_evidence_mode,
        "retirement_mode": eff_retirement_mode,
        "retired_models_checked": normalized_retired_checked,
        "project_maya_urls_checked": bool(args.check_project_maya_urls),
        "url_scope": args.url_scope,
        "release_version": release_version,
        "stage_id": rgr_stage_id,
        "staged_index_sha256": rgr_idx_sha,
        "files_scanned": files_scanned_map,
        "scanned_files": sum(files_scanned_map.values()),
        "retirement_gate_checks": list(RETIREMENT_GATE_CHECKS),
        "retirement_gate_results": retirement_gate_results,
        "hygiene_findings": hygiene_findings,
        "installed_tree_findings": installed_tree_findings,
        "retired_findings": retired_findings,
        "project_maya_url_findings": url_findings,
        "package_dir_findings": package_dir_findings,
        "passed": total == 0,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        if run_hygiene:
            print(f"H38 hygiene gate: {len(hygiene_findings)} finding(s)")
            for f in hygiene_findings[:20]:
                print(f"  [HYGIENE] {f['file']}:{f['line']}: {f['match']} -> {f['text']}")
        if args.check_retired:
            print(
                f"H38 retirement gate (mode={eff_retirement_mode}, targets={','.join(args.check_retired)}): "
                f"{len(retired_findings)} finding(s)"
            )
            for f in retired_findings[:20]:
                loc = f"{f['file']}:{f['line']}" if f["line"] else f["file"]
                print(f"  [RETIRED:{f['model']}] {loc}: {f['kind']} ({f['match']})")
        if args.check_project_maya_urls:
            print(
                f"H38 project-maya URL gate (scope={args.url_scope}): {len(url_findings)} finding(s)"
            )
            for f in url_findings[:20]:
                print(f"  [URL] {f['file']}:{f['line']}: {f['match']} -> {f['text']}")
        print("RESULT: PASS" if total == 0 else "RESULT: FAIL")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
