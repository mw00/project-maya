# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
# Spec: docs/maya-core/spec/web-ui.md
"""Installed ``maya`` and ``maya-gui`` entry points and ``maya launch`` coordinator (2b / P0-08).

Provides:
  - ``maya launch`` runnable from any working directory without a source checkout.
  - Per-user single-instance lock with identity verification so a second launch
    reuses only the verified local Maya instance.
  - Busy-port recovery that skips unrelated listeners without disturbing them.
  - Terminal first-run wizard and dashboard (with plain and headless fallback)
    when no verified active installation exists yet.
  - Safe no-console UTF-8 logging for Windows ``pythonw.exe`` / desktop shortcuts.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

from . import config_store as _cs
from .install import (
    InstallError,
    InstallManager,
    ModuleCheckError,
    atomic_write_json,
    probe_native_binary,
    strict_json_loads,
)
from .install.bootstrap import BootstrapOptions, BootstrapResult
from .install.gui import has_gui_display, run_wizard, show_error_dialog
from .install.manager import bind_probed_devices
from .install.repo_identity import CANONICAL_REPO_SLUG, get_trusted_public_keys, guard_isolated_dev_root
from .paths import MayaPaths, append_utf8_log, ensure_safe_utf8_runtime, resolve_paths

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
MAX_PORT_SCAN = 100


@dataclass(frozen=True)
class VerifiedInstallation:
    """Verified active MayaEngine installation located under ``paths.data_dir``."""

    version: str
    release_dir: Path
    core_binary: Path
    packs: Tuple[str, ...]
    modules: Tuple[str, ...]
    active_modules_dir: Optional[Path]
    probe_output: str = ""
    release_key: str = ""
    builtin_models: Tuple[str, ...] = ()
    core_build_mode: str = "modular"


@dataclass(frozen=True)
class LaunchOutcome:
    """Structured result of a ``maya launch`` execution."""

    ok: bool
    action: str  # "reused" | "launched" | "bootstrapped" | "ready" | "error"
    url: Optional[str] = None
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    version: Optional[str] = None
    core_binary: Optional[Path] = None
    pid: Optional[int] = None
    reused_existing: bool = False
    ui_ready: bool = False
    model_loaded: bool = False
    log_file: Optional[Path] = None
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "action": self.action,
            "url": self.url,
            "host": self.host,
            "port": self.port,
            "version": self.version,
            "core_binary": str(self.core_binary) if self.core_binary else None,
            "pid": self.pid,
            "reused_existing": self.reused_existing,
            "ui_ready": self.ui_ready,
            "model_loaded": self.model_loaded,
            "log_file": str(self.log_file) if self.log_file else None,
            "error": self.error,
        }


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _is_pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            k32.GetExitCodeProcess.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL

            SYNCHRONIZE = 0x00100000
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = k32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = wintypes.DWORD(0)
                if k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == 259  # STILL_ACTIVE
                return True
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_WILDCARD_BIND_HOSTS = frozenset({"0.0.0.0", "::"})


def _normalize_bind_host(host: str) -> str:
    """Validate service bind host: loopback (127.0.0.1, localhost, ::1) or wildcard (0.0.0.0, ::)."""
    h = str(host or DEFAULT_HOST).strip()
    if h in _LOOPBACK_HOSTS or h in _WILDCARD_BIND_HOSTS:
        return h
    raise ValueError(
        f"unsupported launch bind host {host!r}: maya launch supports loopback "
        "(127.0.0.1, localhost, ::1) and wildcard (0.0.0.0, ::) binds; "
        f"use 'maya serve --host {h}' to bind a specific interface, "
        "or pass --host 0.0.0.0 or --host 127.0.0.1"
    )


def _probe_host_for_bind_host(host: str) -> str:
    """Map a supported service bind host to its private loopback health/probe address."""
    h = _normalize_bind_host(host)
    if h == "0.0.0.0":
        return "127.0.0.1"
    if h == "::":
        return "::1"
    return h


def _format_loopback_url(host: str, port: int, path: str = "") -> str:
    safe_host = _probe_host_for_bind_host(host)
    authority = f"[{safe_host}]:{port}" if ":" in safe_host else f"{safe_host}:{port}"
    return f"http://{authority}{path}"


def _is_port_free(host: str, port: int) -> bool:
    bind_host = _normalize_bind_host(host)
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((bind_host, port))
            return True
        except OSError:
            return False


def find_available_port(
    host: str = DEFAULT_HOST,
    preferred_port: int = DEFAULT_PORT,
    *,
    strict: bool = False,
    max_scan: int = MAX_PORT_SCAN,
) -> int:
    """Return ``preferred_port`` if free, otherwise scan upward without disturbing unrelated listeners."""
    if preferred_port <= 0 or preferred_port > 65535:
        raise ValueError(f"invalid port: {preferred_port}")
    if _is_port_free(host, preferred_port):
        return preferred_port
    if strict:
        raise RuntimeError(
            f"port {preferred_port} on {host} is already in use by another process "
            "(choose a different --port or omit --strict-port for automatic recovery)"
        )
    for offset in range(1, max_scan + 1):
        cand = preferred_port + offset
        if cand > 65535:
            break
        if _is_port_free(host, cand):
            return cand
    raise RuntimeError(
        f"no free loopback port found in range {preferred_port}..{min(65535, preferred_port + max_scan)}"
    )


class _NoRedirectHealthHandler(urllib.request.HTTPRedirectHandler):
    """Strictly forbid HTTP redirects on local /health probes (P0-08)."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(req.full_url, code, f"redirect disallowed on /health: {msg}", headers, fp)


def _normalize_loopback_host(host: str) -> str:
    h = str(host or DEFAULT_HOST).strip()
    if h not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"launch health/reuse requires loopback host, got {host!r}")
    return h


def compute_instance_challenge_proof(
    instance_token: str,
    *,
    pid: int,
    release_key: str,
    challenge: str,
) -> str:
    """Compute process+release-bound HMAC-SHA256 proof for local /health verification (P0-08)."""
    msg = f"{int(pid)}|{str(release_key or '')}|{str(challenge)}".encode("utf-8")
    return hmac.new(str(instance_token).encode("utf-8"), msg, hashlib.sha256).hexdigest()


def probe_maya_http_health(
    host: str,
    port: int,
    *,
    expected_token: Optional[str] = None,
    expected_pid: Optional[int] = None,
    expected_release_key: Optional[str] = None,
    require_ui_ready: bool = False,
    require_model_loaded: bool = False,
    host_header: Optional[str] = None,
    timeout: float = 1.5,
) -> Optional[Dict[str, Any]]:
    """Verify whether ``http://<host>:<port>/health`` belongs to a running Maya instance.

    Forbids HTTP redirects, decodes JSON strictly (no NaN/Inf/duplicate keys),
    enforces positive ``ui_ready === true`` / ``model_loaded === true`` when required,
    exact ``release_key``, and process+release-bound HMAC challenge verification (P0-08/P0-04).
    """
    try:
        safe_host = _normalize_loopback_host(host)
    except ValueError:
        return None
    if not isinstance(port, int) or isinstance(port, bool) or not (1 <= port <= 65535):
        return None
    url = _format_loopback_url(safe_host, port, "/health")
    challenge = secrets.token_hex(16)
    headers = {"Accept": "application/json", "User-Agent": "maya-launch/2.0"}
    if host_header is not None:
        hh = str(host_header).strip()
        if hh:
            headers["Host"] = hh
    if expected_token is not None:
        # P0-08: NEVER transmit the private instance_token secret on the wire; send ONLY the public challenge nonce!
        headers["X-Maya-Instance-Challenge"] = challenge
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_NoRedirectHealthHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            raw = resp.read(65536).decode("utf-8", errors="replace")
            try:
                doc = strict_json_loads(raw)
            except ValueError:
                return None
            if not isinstance(doc, dict):
                return None
            is_maya = (
                doc.get("service") == "maya"
                or "maya" in str(doc.get("engine", "")).lower()
                or (
                    doc.get("status") in ("ok", "ready", "healthy")
                    and any(k in doc for k in ("model", "model_id", "engine", "instance_proof", "maya_version", "ui_ready"))
                )
            )
            if not is_maya:
                return None
            if expected_token is not None:
                got_proof = doc.get("instance_proof")
                got_pid = doc.get("instance_pid")
                if not isinstance(got_proof, str) or not got_proof:
                    return None
                if type(got_pid) is not int or got_pid <= 0:
                    return None
                if expected_pid is not None and got_pid != expected_pid:
                    return None
                proof_rel = str(doc.get("release_key") or "")
                want_proof = compute_instance_challenge_proof(
                    expected_token,
                    pid=got_pid,
                    release_key=proof_rel,
                    challenge=challenge,
                )
                if not hmac.compare_digest(got_proof, want_proof):
                    return None
            if expected_release_key is not None and expected_release_key != "":
                got_rel = doc.get("release_key")
                if not isinstance(got_rel, str) or got_rel != expected_release_key:
                    return None
            if require_ui_ready and doc.get("ui_ready") is not True:
                return None
            if require_model_loaded and doc.get("model_loaded") is not True:
                return None
            return doc
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
        return None
    except (urllib.error.URLError, OSError, TimeoutError):
        return None


class InstanceLock:
    """Per-user single-instance lock + verified state file under ``paths.data_dir``."""

    def __init__(self, paths: MayaPaths) -> None:
        self.paths = paths
        self._lock_fh: Optional[Any] = None
        self.token: str = secrets.token_hex(24)

    def read_existing_state(self) -> Optional[Dict[str, Any]]:
        if not self.paths.instance_state_file.is_file():
            return None
        try:
            data = strict_json_loads(self.paths.instance_state_file.read_bytes())
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def check_running_verified_instance(
        self,
        *,
        expected_release_key: Optional[str] = None,
        require_ui_ready: bool = True,
        require_model_loaded: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Return verified live instance info if another Maya instance holds this data_dir."""
        state = self.read_existing_state()
        if not state:
            return None
        pid = state.get("pid")
        raw_host = str(state.get("host") or DEFAULT_HOST)
        port = state.get("port")
        token = state.get("instance_token")
        state_rel_key = str(state.get("release_key") or "")
        if not isinstance(pid, int) or isinstance(pid, bool) or not _is_pid_owned_by_current_user_maya(pid):
            return None
        if not isinstance(port, int) or isinstance(port, bool) or not (1 <= port <= 65535):
            return None
        if not isinstance(token, str) or not token.strip():
            return None
        if expected_release_key and state_rel_key != expected_release_key:
            return None
        try:
            safe_host = _normalize_loopback_host(raw_host)
        except ValueError:
            return None
        health = probe_maya_http_health(
            safe_host,
            port,
            expected_token=token,
            expected_pid=pid,
            expected_release_key=(expected_release_key or state_rel_key or None),
            require_ui_ready=require_ui_ready,
            require_model_loaded=require_model_loaded,
        )
        if health is None:
            return None
        merged = dict(state)
        merged["host"] = safe_host
        merged["port"] = port
        merged["url"] = _format_loopback_url(safe_host, port)
        merged["health"] = health
        merged["ui_ready"] = health.get("ui_ready") is True
        merged["model_loaded"] = health.get("model_loaded") is True
        return merged

    def acquire(self) -> bool:
        """Acquire non-blocking exclusive per-user instance lock; returns False if held."""
        self.paths.ensure_dirs()
        fh = self.paths.instance_lock_file.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                if self.paths.instance_lock_file.stat().st_size == 0:
                    fh.write(b"\x00")
                    fh.flush()
                fh.seek(0)
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    fh.close()
                    return False
            else:
                import fcntl

                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    fh.close()
                    return False
            self._lock_fh = fh
            return True
        except Exception:
            fh.close()
            raise

    def write_state(
        self,
        *,
        host: str,
        port: int,
        version: str,
        release_key: str = "",
        pid: Optional[int] = None,
        bind_host: Optional[str] = None,
        active_config_file: Optional[str] = None,
    ) -> None:
        safe_host = _probe_host_for_bind_host(host)
        eff_bind_host = _normalize_bind_host(bind_host) if bind_host is not None else _normalize_bind_host(host)
        state_payload: Dict[str, Any] = {
            "schema": 2,
            "pid": pid if pid is not None else os.getpid(),
            "host": safe_host,
            "bind_host": eff_bind_host,
            "port": int(port),
            "url": _format_loopback_url(safe_host, int(port)),
            "version": version,
            "release_key": release_key,
            "instance_token": self.token,
            "started_at": _utc_now_iso(),
        }
        if active_config_file:
            state_payload["active_config_file"] = str(active_config_file)
        atomic_write_json(self.paths.instance_state_file, state_payload)

    def release(self) -> None:
        if self._lock_fh is None:
            return
        fh = self._lock_fh
        self._lock_fh = None
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            else:
                import fcntl

                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            fh.close()
        try:
            self.paths.instance_state_file.unlink()
        except OSError:
            pass


def _inspect_active_release_error(
    paths: MayaPaths,
    *,
    production: bool = True,
) -> Optional[str]:
    """Return an error description when ``active_release.json`` exists but is corrupt/unreadable, else None (P0-2)."""
    mgr = InstallManager(paths.data_dir, production=production)
    try:
        mgr.get_active_release()
        return None
    except (InstallError, ModuleCheckError, ValueError, OSError) as exc:
        return str(exc)


def verify_active_installation(
    paths: MayaPaths,
    *,
    probe_binary: bool = True,
    production: bool = True,
) -> Optional[VerifiedInstallation]:
    """Verify the active installation under ``paths.data_dir`` against authenticated inventory before probing."""
    mgr = InstallManager(paths.data_dir, production=production)
    try:
        rel = mgr.get_active_release()
    except (InstallError, ModuleCheckError, ValueError, OSError):
        return None
    if rel is not None:
        rel_key = str(rel.get("release_key") or "").strip()
        meta_path = mgr.release_meta_path(rel_key) if rel_key else None
        if meta_path is not None and meta_path.is_file():
            try:
                info = mgr.verify_active_release(probe_binary=probe_binary)
            except (InstallError, ModuleCheckError, ValueError):
                return None
            return VerifiedInstallation(
                version=str(info["version"]),
                release_dir=Path(info["release_dir"]),
                core_binary=Path(info["core_binary"]),
                packs=tuple(info["packs"]),
                modules=tuple(sorted(info["modules"].keys())),
                active_modules_dir=Path(info.get("active_modules_dir") or (Path(info["core_binary"]).parent / "modules")),
                probe_output=str(info.get("probe_output") or ""),
                release_key=str(info["release_key"]),
                builtin_models=tuple(info.get("builtin_models") or ()),
                core_build_mode=str(info.get("core_build_mode") or "modular"),
            )
        if production:
            # Production mode requires authenticated external release metadata & inventory match.
            return None
        # Non-production compatibility for synthetic fixtures without external release_meta.
        rel_dir = Path(str(rel.get("release_dir", "")))
        core_bin = mgr.active_core_binary()
        if core_bin is None or not core_bin.is_file():
            return None
        packs = tuple(str(p) for p in (rel.get("packs") or []) if isinstance(p, str))
        raw_mods = rel.get("modules")
        mods = tuple(sorted(raw_mods.keys())) if isinstance(raw_mods, Mapping) else ()
        raw_bm = rel.get("builtin_models")
        bms = tuple(sorted(str(x) for x in raw_bm if isinstance(x, str))) if isinstance(raw_bm, (list, tuple)) else ()
        probe_out = ""
        if probe_binary:
            try:
                probe_out = probe_native_binary(core_bin, expected_packs=packs)
            except ModuleCheckError:
                return None
        return VerifiedInstallation(
            version=str(rel.get("version") or "unknown"),
            release_dir=rel_dir,
            core_binary=core_bin,
            packs=packs,
            modules=mods,
            active_modules_dir=(Path(str(rel["active_modules_dir"])) if rel.get("active_modules_dir") else (core_bin.parent / "modules")),
            probe_output=probe_out,
            release_key=rel_key,
            builtin_models=bms,
            core_build_mode=str(rel.get("core_build_mode") or "modular"),
        )

    # Compatibility with legacy core/current.json installations ONLY outside strict production mode.
    if not production:
        core_ptr = mgr.get_active("core")
        if core_ptr is not None:
            core_bin = mgr.active_core_binary()
            if core_bin is None or not core_bin.is_file():
                return None
            probe_out = ""
            if probe_binary:
                try:
                    probe_out = probe_native_binary(core_bin)
                except ModuleCheckError:
                    return None
            return VerifiedInstallation(
                version=str(core_ptr.get("version") or "unknown"),
                release_dir=Path(str(core_ptr.get("path", core_bin.parent))),
                core_binary=core_bin,
                packs=(),
                modules=(),
                active_modules_dir=None,
                probe_output=probe_out,
                release_key=str(core_ptr.get("release_key") or ""),
            )
    return None


def _read_key_arg(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return raw.strip()


_MAYA_OR_PYTHON_EXE_RE = re.compile(
    r"^(?:python(?:w|3(?:\.\d+)?)?|maya(?:-(?:gui|core))?)(?:\.exe)?$",
    re.IGNORECASE,
)


def _is_exact_maya_or_python_exe_name(name: str) -> bool:
    """Require an exact Python or Maya executable basename (NEVER a broad substring, A22)."""
    cleaned = Path(str(name or "").strip()).name
    return bool(cleaned and _MAYA_OR_PYTHON_EXE_RE.match(cleaned))


def _is_pid_owned_by_current_user_maya(pid: int) -> bool:
    """Independently verify that ``pid`` is alive and belongs to an exact Python/Maya executable owned by this user (A22 / P0-08)."""
    if not _is_pid_alive(pid):
        return False
    if os.name == "posix":
        proc_dir = Path(f"/proc/{pid}")
        if proc_dir.is_dir():
            try:
                if proc_dir.stat().st_uid != os.getuid():
                    return False
                exe_observed = False
                exe_name = ""
                try:
                    exe_name = os.readlink(str(proc_dir / "exe"))
                    exe_observed = True
                except OSError:
                    pass
                if exe_observed:
                    # A22: Never accept spoofed argv[0] command name when observed /proc/<pid>/exe differs!
                    clean_exe = exe_name[:-10] if exe_name.endswith(" (deleted)") else exe_name
                    return _is_exact_maya_or_python_exe_name(clean_exe)
                raw_cmd = (proc_dir / "cmdline").read_bytes()
                argv0 = raw_cmd.split(b"\x00", 1)[0].decode("utf-8", errors="ignore") if raw_cmd else ""
                if argv0 and _is_exact_maya_or_python_exe_name(argv0):
                    return True
                return False
            except OSError:
                return False
        # POSIX fallback (macOS/BSD/restricted /proc): query `ps` for UID and executable basename.
        try:
            res = subprocess.run(
                ["ps", "-o", "uid=,comm=", "-p", str(int(pid))],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if res.returncode != 0:
                return False
            line = res.stdout.strip()
            if not line:
                return False
            parts = line.split(None, 1)
            if int(parts[0]) != os.getuid():
                return False
            comm_txt = parts[1].strip() if len(parts) > 1 else ""
            return _is_exact_maya_or_python_exe_name(comm_txt)
        except Exception:
            return False
    elif os.name == "nt":
        # A22 / R6-1: Verify Windows process owner SID and exact image basename via 64-bit-safe Win32 API!
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetCurrentProcess.argtypes = []
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            kernel32.QueryFullProcessImageNameW.argtypes = [
                wintypes.HANDLE,
                wintypes.DWORD,
                wintypes.LPWSTR,
                ctypes.POINTER(wintypes.DWORD),
            ]
            kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
            advapi32.OpenProcessToken.argtypes = [
                wintypes.HANDLE,
                wintypes.DWORD,
                ctypes.POINTER(wintypes.HANDLE),
            ]
            advapi32.OpenProcessToken.restype = wintypes.BOOL
            advapi32.GetTokenInformation.argtypes = [
                wintypes.HANDLE,
                wintypes.DWORD,
                wintypes.LPVOID,
                wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD),
            ]
            advapi32.GetTokenInformation.restype = wintypes.BOOL
            advapi32.GetLengthSid.argtypes = [wintypes.LPVOID]
            advapi32.GetLengthSid.restype = wintypes.DWORD

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            TOKEN_QUERY = 0x0008
            TokenUser = 1

            def _token_user_sid_bytes(proc_handle: Any) -> Optional[bytes]:
                tok = wintypes.HANDLE()
                if not advapi32.OpenProcessToken(proc_handle, TOKEN_QUERY, ctypes.byref(tok)):
                    return None
                try:
                    needed = wintypes.DWORD(0)
                    advapi32.GetTokenInformation(tok, TokenUser, None, 0, ctypes.byref(needed))
                    if needed.value <= 0:
                        return None
                    buf = ctypes.create_string_buffer(needed.value)
                    if not advapi32.GetTokenInformation(tok, TokenUser, buf, needed.value, ctypes.byref(needed)):
                        return None
                    sid_ptr = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p)).contents.value
                    if not sid_ptr:
                        return None
                    sid_len = advapi32.GetLengthSid(ctypes.c_void_p(sid_ptr))
                    if sid_len <= 0:
                        return None
                    return ctypes.string_at(sid_ptr, sid_len)
                finally:
                    kernel32.CloseHandle(tok)

            h_proc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not h_proc:
                return False
            try:
                # 1. Verify exact executable basename belongs to Python or Maya (never broad substring!).
                img_len = wintypes.DWORD(1024)
                img_buf = ctypes.create_unicode_buffer(1024)
                if not kernel32.QueryFullProcessImageNameW(h_proc, 0, img_buf, ctypes.byref(img_len)):
                    return False
                if not _is_exact_maya_or_python_exe_name(img_buf.value):
                    return False
                # 2. Verify process user SID equals current process user SID.
                h_self = kernel32.GetCurrentProcess()
                self_sid = _token_user_sid_bytes(h_self)
                target_sid = _token_user_sid_bytes(h_proc)
                if not self_sid or not target_sid or self_sid != target_sid:
                    return False
                return True
            finally:
                kernel32.CloseHandle(h_proc)
        except Exception:
            return False
    return False


def _load_saved_port_override(paths: MayaPaths) -> Optional[int]:
    """Read persisted port override from ``server_settings.json`` once before reuse/conflict checks (R3-12)."""
    sp = paths.settings_file.with_name("server_settings.json")
    if not sp.is_file() or sp.is_symlink():
        return None
    try:
        doc = strict_json_loads(sp.read_bytes())
    except (OSError, ValueError):
        return None
    if not isinstance(doc, Mapping):
        return None
    val = doc.get("port")
    if isinstance(val, int) and not isinstance(val, bool) and 1 <= val <= 65535:
        return int(val)
    return None


def _resolve_catalog_entry_for_identity(
    doc: Optional[Mapping[str, Any]] = None,
    *raw_ids: Optional[str],
) -> Optional[Any]:
    """Resolve canonical 6-model catalog entry from validated model identity for exact quant matching (R5-1 / A22)."""
    from . import registry as _reg
    from .install.catalog import resolve_catalog_model as _resolve_catalog_model

    candidates: list[str] = []
    if isinstance(doc, Mapping):
        ident = doc.get("model_identity")
        if isinstance(ident, Mapping):
            cf = str(ident.get("canonical_family") or "").strip()
            if cf:
                candidates.append(cf)
        dm = str(doc.get("model_id") or "").strip()
        if dm:
            candidates.append(dm)
    for raw in raw_ids:
        s = str(raw or "").strip()
        if s:
            candidates.append(s)
    for cand in candidates:
        norm = _reg.normalize_model_key(cand)
        if not norm:
            continue
        try:
            return _resolve_catalog_model(norm)
        except Exception:
            continue
    return None


def _reverify_model_shards_on_reuse(cfg_doc: Mapping[str, Any], paths: MayaPaths) -> bool:
    """Reverify selected shard group, indices, prefix, Hy4.1 Engram pairing, effective CLI companions, import_root, and revisions on startup/reuse (A29 / P1-08 / R5-1 / P0-3 / P1-1)."""
    from . import cli as _cli
    from . import registry as _reg
    from .install.crypto import verify_sha256_file
    from .install.local_gguf import is_gguf
    from .install.manager import ModelImportError, _GGUF_SHARD_RE, resolve_model_shard_group

    mp_str = str(cfg_doc.get("model_path") or "").strip()
    if not mp_str:
        return False
    mp = Path(mp_str)
    if not mp.exists() or (mp.is_symlink() and not is_gguf(mp)):
        return False
    is_dir_model = mp.is_dir()
    if not is_dir_model:
        try:
            if not mp.is_file() or mp.stat().st_size <= 0:
                return False
        except OSError:
            return False

    # R5-1 / A22: Verify GGUF / EXL3 directory model identity matches declared config identity so mismatched families fail closed.
    verified_fam: Optional[str] = None
    exl3_shard_files: list[Path] = []
    if is_dir_model:
        try:
            for child in sorted(mp.iterdir(), key=lambda p: p.name.lower()):
                if child.is_symlink():
                    return False
                if child.is_file() and child.suffix.lower() == ".safetensors":
                    if child.stat().st_size <= 0:
                        return False
                    exl3_shard_files.append(child)
        except OSError:
            return False
        if not exl3_shard_files:
            return False
        st_hdr = _reg.inspect_safetensors_identity(mp)
        if not st_hdr:
            return False
        doc_mid_raw = str(cfg_doc.get("model_id") or "").strip()
        try:
            verified_fam = _reg.validate_model_variant(
                model_id=(doc_mid_raw or None),
                metadata=st_hdr,
                file_path=mp,
                require_positive_evidence=True,
            )
        except Exception:
            return False
        ident_doc = cfg_doc.get("model_identity")
        if isinstance(ident_doc, Mapping):
            rec_fam = str(ident_doc.get("canonical_family") or "").strip()
            if rec_fam and _reg.normalize_model_key(rec_fam) != verified_fam:
                return False
    elif mp.suffix.lower() in (".gguf", ".gguf_file"):
        hdr = _reg.inspect_gguf_header_metadata(mp)
        if not hdr:
            return False
        doc_mid_raw = str(cfg_doc.get("model_id") or "").strip()
        try:
            verified_fam = _reg.validate_model_variant(
                model_id=(doc_mid_raw or None),
                metadata=hdr,
                file_path=mp,
                require_positive_evidence=True,
            )
        except Exception:
            return False
        ident_doc = cfg_doc.get("model_identity")
        if isinstance(ident_doc, Mapping):
            rec_fam = str(ident_doc.get("canonical_family") or "").strip()
            if rec_fam and _reg.normalize_model_key(rec_fam) != verified_fam:
                return False

    # 1. Verify declared shard list (rejecting empty declared shards when sharded/grouped!) and exact unified group membership!
    declared_shards: list[Path] = []
    raw_shards = cfg_doc.get("shards")
    has_raw_shards = raw_shards is not None
    if has_raw_shards:
        if not isinstance(raw_shards, list):
            return False
        for sp_raw in raw_shards:
            if not isinstance(sp_raw, str) or not sp_raw.strip():
                return False
            sp = Path(sp_raw.strip())
            if (sp.is_symlink() and not is_gguf(sp)) or not sp.is_file() or sp.stat().st_size <= 0:
                return False
            declared_shards.append(sp)

    sg = cfg_doc.get("shard_group")
    sm = None if is_dir_model else _GGUF_SHARD_RE.match(mp.name)
    is_sharded_model = (not is_dir_model) and ((sm is not None) or isinstance(sg, Mapping))
    if has_raw_shards and len(declared_shards) == 0 and is_sharded_model:
        # A29: Empty declared shard list is NEVER valid for a sharded model!
        return False

    if is_sharded_model:
        mid_low = str(cfg_doc.get("model_id") or "").strip().lower()
        ident_doc_sh = cfg_doc.get("model_identity")
        ident_fam_low = (
            str(ident_doc_sh.get("canonical_family") or "").strip().lower()
            if isinstance(ident_doc_sh, Mapping)
            else ""
        )
        allow_hy41 = (
            verified_fam == "hy4"
            or ident_fam_low == "hy4"
            or mid_low in ("hy4", "hy4-flash", "hy4.1", "hy4.1-flash", "hy41")
            or mid_low.startswith("hy41-")
            or mid_low.startswith("hy4.1-")
            or bool(cfg_doc.get("verified_revisions"))
        )
        # P0-3: Require every numbered Qwen4 part in v2.0.0; keep complete splits and Hy4.1 numbered siblings working.
        try:
            resolved_grp = resolve_model_shard_group(
                mp,
                allow_hy41_engram=allow_hy41,
                strict=True,
            )
        except (ModelImportError, OSError):
            return False
        if resolved_grp is None or not resolved_grp["complete"] or resolved_grp["duplicate_indices"]:
            return False
        expected_group_files = {Path(p).resolve() for p in resolved_grp["files"]}
        if isinstance(sg, Mapping):
            sg_total = sg.get("total")
            if not isinstance(sg_total, int) or isinstance(sg_total, bool) or sg_total != int(resolved_grp["total"]):
                return False
            sg_pref = str(sg.get("prefix") or "").strip().lower()
            if sg_pref and sg_pref != str(resolved_grp["prefix_lower"]):
                return False
            if not has_raw_shards:
                return False
        if has_raw_shards:
            declared_resolved = [p.resolve() for p in declared_shards]
            # Reject duplicate paths, missing shards, wrong indices, or unrelated prefix members!
            if len(declared_resolved) != len(set(declared_resolved)):
                return False
            if set(declared_resolved) != expected_group_files:
                return False
            if mp.resolve() not in expected_group_files:
                return False

    # 2. Resolve authoritative import_root and verified_revisions WITHOUT double-counting nested directories (A29 / R6-2)!
    revs: Dict[str, str] = {}
    root_dir: Optional[Path] = None
    raw_import_root = cfg_doc.get("import_root")
    if isinstance(raw_import_root, str) and raw_import_root.strip():
        root_dir = Path(raw_import_root.strip())
    root_res_opt: Optional[Path] = None
    if root_dir is not None:
        if root_dir.is_symlink() or not root_dir.is_dir():
            return False
        root_res_opt = root_dir.resolve()

    mp_res = mp.absolute() if is_gguf(mp) else mp.resolve()

    def _lib_entry_matches_selected(ev: Mapping[str, Any]) -> bool:
        raw_ep = ev.get("path")
        if not isinstance(raw_ep, str) or not raw_ep.strip():
            return False
        ep_p = Path(raw_ep.strip())
        if ep_p.is_symlink() or not ep_p.is_dir():
            return False
        ep_res = ep_p.resolve()
        if root_res_opt is not None and ep_res != root_res_opt:
            return False
        if mp_res != ep_res and ep_res not in mp_res.parents:
            return False
        try:
            rel_mp = mp_res.relative_to(ep_res).as_posix()
        except ValueError:
            return False
        listed_weights = {
            str(item.get("path") or "").strip()
            for fk in ("gguf_files", "fitq_files", "safetensors_files")
            for item in (ev.get(fk) if isinstance(ev.get(fk), list) else ())
            if isinstance(item, Mapping) and str(item.get("path") or "").strip()
        }
        if listed_weights:
            if is_dir_model and mp_res == ep_res:
                for rel_w in listed_weights:
                    wp = ep_res / rel_w
                    if wp.is_symlink() or not wp.is_file():
                        return False
            elif rel_mp not in listed_weights:
                return False
        return True

    lib_entry: Optional[Mapping[str, Any]] = None
    if paths.library_file.is_file() and not paths.library_file.is_symlink():
        try:
            lib_doc = strict_json_loads(paths.library_file.read_bytes())
            mid = str(cfg_doc.get("model_id") or "")
            cfg_lib_id = str(cfg_doc.get("library_id") or "").strip()
            models_map = lib_doc.get("models") if isinstance(lib_doc, Mapping) else None
            if isinstance(models_map, Mapping):
                if cfg_lib_id:
                    exact_entry = models_map.get(cfg_lib_id)
                    if isinstance(exact_entry, Mapping):
                        if not _lib_entry_matches_selected(exact_entry):
                            return False
                        lib_entry = exact_entry
                    else:
                        for ev in models_map.values():
                            if isinstance(ev, Mapping) and _lib_entry_matches_selected(ev):
                                lib_entry = ev
                                break
                else:
                    cand_entry = models_map.get(mid)
                    if isinstance(cand_entry, Mapping) and _lib_entry_matches_selected(cand_entry):
                        lib_entry = cand_entry
                    else:
                        for ev in models_map.values():
                            if isinstance(ev, Mapping) and _lib_entry_matches_selected(ev):
                                lib_entry = ev
                                break
        except Exception:
            return False

    if root_dir is None and lib_entry is not None and isinstance(lib_entry.get("path"), str) and lib_entry["path"].strip():
        root_dir = Path(lib_entry["path"].strip())
    if root_dir is None:
        root_dir = mp if is_dir_model else mp.parent
    if root_dir.is_symlink() or not root_dir.is_dir():
        return False

    if isinstance(cfg_doc.get("verified_revisions"), Mapping) and cfg_doc["verified_revisions"]:
        revs = {str(k): str(v) for k, v in cfg_doc["verified_revisions"].items() if isinstance(k, str) and isinstance(v, str)}
    elif lib_entry is not None and isinstance(lib_entry.get("verified_revisions"), Mapping) and lib_entry["verified_revisions"]:
        revs = {str(k): str(v) for k, v in lib_entry["verified_revisions"].items() if isinstance(k, str) and isinstance(v, str)}

    if bool(cfg_doc.get("require_verified_revisions")) or (lib_entry is not None and bool(lib_entry.get("approved_revisions_checked"))):
        if not revs:
            return False

    if revs:
        root_res = root_dir.resolve()
        verified_resolved: set[Path] = set()
        for rel_p, exp_sha in revs.items():
            if not rel_p or rel_p.startswith("/") or "\\" in rel_p or ".." in Path(rel_p).parts:
                return False
            target = root_dir / rel_p
            if not target.is_file() or (target.is_symlink() and not is_gguf(target)):
                return False
            t_res = target.resolve()
            if root_res not in t_res.parents and t_res != root_res and not is_gguf(target):
                return False
            try:
                verify_sha256_file(target, exp_sha)
            except Exception:
                return False
            verified_resolved.add(t_res)
        # Require selected mp (or all EXL3 safetensors files when mp is a dir) AND every declared shard to be covered!
        must_cover = ([*exl3_shard_files, *declared_shards] if is_dir_model else [mp, *declared_shards])
        for req_p in must_cover:
            if req_p.resolve() not in verified_resolved:
                return False

    # 3. P1-1: Validate the SINGLE effective CLI argument list (matching cli.py priority
    #    args > extra_args > settings.args > settings.extra_args) with strict companion existence!
    #    Ensures nested settings.args missing drafters are caught AND unused extra_args never falsely
    #    reject a valid args selection!
    try:
        chk_opts: Dict[str, Any] = {}
        chk_extra = _cli._merge_saved_config_into_opts(chk_opts, cfg_doc)
        chk_cmd = _cli.build_engine_command(
            Path("maya-core"),
            chk_opts,
            extra_engine_args=chk_extra,
            require_existing_companions=True,
        )
        _cli.validate_assembled_engine_args(
            chk_cmd,
            model_id=str(cfg_doc.get("model_id") or verified_fam or ""),
            require_existing_companions=True,
        )
    except Exception:
        return False
    return True


def _resolve_model_arg_as_path(
    model_id: Optional[str],
    model_dir: Optional[Path],
) -> Tuple[Optional[str], Optional[Path]]:
    """Interpret ``--model <existing-path>`` as ``model_dir`` when it is not a catalog model ID."""
    if model_id and model_dir is None:
        from . import registry as _reg

        raw = str(model_id).strip()
        if raw:
            canon = _reg.normalize_model_key(raw)
            if canon not in _reg.IN_SCOPE_MODEL_IDS and canon not in _reg.OUT_OF_SCOPE_MODEL_IDS:
                try:
                    cand = Path(raw).expanduser()
                    if cand.exists():
                        return None, cand.resolve()
                except OSError:
                    pass
    return model_id, model_dir


def _doc_matches_model_dir(doc: Mapping[str, Any], req_dir_res: Path) -> bool:
    """Return True if a saved config's ``model_path`` or declared ``shards`` match ``req_dir_res``."""
    mp_s = str(doc.get("model_path") or "").strip()
    if not mp_s:
        return False
    try:
        mp_res = Path(mp_s).resolve()
    except OSError:
        return False
    if mp_res == req_dir_res or req_dir_res in mp_res.parents or req_dir_res in Path(mp_s).absolute().parents:
        return True
    raw_shards = doc.get("shards")
    if isinstance(raw_shards, list):
        for sh in raw_shards:
            if not isinstance(sh, str) or not sh.strip():
                continue
            try:
                sh_res = Path(sh).resolve()
            except OSError:
                continue
            if sh_res == req_dir_res or req_dir_res in sh_res.parents:
                return True
    return False


def _saved_quant_matches_filename(
    mp_s: str,
    quant_id: str,
    *,
    selected_entry: Optional[Any],
) -> bool:
    """Verify saved ``quant`` against ``model_path``, allowing custom non-catalog GGUF tags (e.g. ``UD-Q2_K_XL``)."""
    from .install.bootstrap import BootstrapRunner as _BR

    if _BR._filename_matches_exact_quant(mp_s, quant_id, selected_entry=selected_entry):
        return True
    q_clean = str(quant_id or "").strip().lower()
    if not q_clean:
        return False
    catalog_qids = (
        {q.quant_id.lower() for q in selected_entry.quants}
        if selected_entry is not None
        else set()
    )
    if q_clean in catalog_qids:
        return False
    name = Path(str(mp_s).replace("\\", "/")).name.lower()
    stem = name
    for ext in (".gguf_file", ".gguf", ".fitq.bin", ".fitq", ".safetensors"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)
    q_tokens = [tok for tok in re.split(r"[^a-z0-9]+", q_clean) if tok]
    s_tokens = [tok for tok in re.split(r"[^a-z0-9]+", stem) if tok]
    if not q_tokens or len(q_tokens) > len(s_tokens):
        return False
    for idx in range(len(s_tokens) - len(q_tokens) + 1):
        if s_tokens[idx : idx + len(q_tokens)] == q_tokens:
            return True
    return False


def _has_matching_saved_config_fast(
    paths: MayaPaths,
    *,
    model_id: Optional[str] = None,
    model_dir: Optional[Path] = None,
) -> bool:
    """Fast non-hashing check used only to decide whether interactive launch skips the setup wizard."""
    from . import registry as _reg

    configs = paths.managed_configs_dir
    if not paths.active_release_file.is_file() or not configs.is_dir() or configs.is_symlink():
        return False
    req_canon = _reg.normalize_model_key(model_id) if model_id else ""
    if model_dir is None:
        if not req_canon:
            return any(configs.glob("*.json"))
        return (configs / f"{req_canon}.json").is_file() or (configs / f"maya-{req_canon}.json").is_file()
    try:
        req_dir_res = model_dir.resolve()
    except OSError:
        return False
    for cand in sorted(configs.glob("*.json")):
        if cand.is_symlink() or not cand.is_file():
            continue
        try:
            doc = strict_json_loads(cand.read_bytes())
        except Exception:
            continue
        if not isinstance(doc, Mapping):
            continue
        if req_canon and _reg.normalize_model_key(str(doc.get("model_id") or "")) != req_canon:
            continue
        if _doc_matches_model_dir(doc, req_dir_res):
            return True
    return False


def _load_saved_model_selection(
    paths: MayaPaths,
    *,
    requested_model_id: Optional[str] = None,
    requested_model_dir: Optional[Path] = None,
    requested_quant_id: Optional[str] = None,
    requested_config_file: Optional[str] = None,
    pending_selection: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[str], Dict[str, Any], str]:
    """Load the saved selected managed config honoring explicit requested model/dir/quant (A22 / P0-08 / P1-08 / P1-1).

    ``status`` is one of:
      - ``"ok"``: valid shard/revision-verified model selection loaded (matching any explicit request)
      - ``"none"``: no matching config exists yet (may need bootstrap)
      - ``"blocked"``: active legacy choice was refused (retired/failed/backend mismatch) and remains blocked
      - ``"broken"``: ``selected_model.json`` or matching managed config failed validation/verification
    """
    from . import config_store as _cs, legacy_upgrade as _legacy_upgrade, registry as _reg
    from .install.bootstrap import BootstrapRunner as _BR

    models_cfg_dir = paths.managed_configs_dir
    req_canon = _reg.normalize_model_key(requested_model_id) if requested_model_id else ""
    req_dir_res = requested_model_dir.resolve() if requested_model_dir is not None else None

    def _doc_matches_request(doc: Mapping[str, Any]) -> bool:
        if req_canon:
            doc_mid = _reg.normalize_model_key(str(doc.get("model_id") or ""))
            if doc_mid != req_canon:
                return False
        if req_dir_res is not None:
            if not _doc_matches_model_dir(doc, req_dir_res):
                return False
        doc_entry = _resolve_catalog_entry_for_identity(doc, requested_model_id)
        if requested_quant_id:
            q_want = requested_quant_id.strip().lower()
            cfg_q = str(doc.get("quant") or "").strip().lower()
            mp_s = str(doc.get("model_path") or "").strip()
            # A22 / R5-1: Require BOTH stored quant (when set) AND exact filename quant agreement using catalog entry!
            if cfg_q and cfg_q != q_want:
                return False
            if not _BR._filename_matches_exact_quant(mp_s, q_want, selected_entry=doc_entry):
                return False
        else:
            cfg_q = str(doc.get("quant") or "").strip().lower()
            mp_s = str(doc.get("model_path") or "").strip()
            if cfg_q and mp_s and not _saved_quant_matches_filename(mp_s, cfg_q, selected_entry=doc_entry):
                return False
        return True

    # Launch bootstrap keeps all three proposed files in memory. In particular
    # a new folder can reuse the same managed filename as the old selection.
    if pending_selection is not None:
        cfg_name = pending_selection["selection_doc"]["config_file"]
        if requested_config_file and requested_config_file != cfg_name:
            return None, {}, "broken"
        requested_config_file = cfg_name
        if pending_selection.get("config_doc") is not None:
            if Path(pending_selection["config_path"]) != models_cfg_dir / cfg_name:
                return None, {}, "broken"
            try:
                raw = json.dumps(pending_selection["config_doc"], allow_nan=False).encode("utf-8")
                doc = _cs.read_config_bytes(raw, strict_scope=True).config
            except (ValueError, _cs.ConfigStoreError):
                return None, {}, "broken"
            if not _doc_matches_request(doc) or not _reverify_model_shards_on_reuse(doc, paths):
                return None, {}, "broken"
            return cfg_name, doc, "ok"

    # If caller explicitly named a managed config filename (e.g. legacy handoff), require that exact config (P1-1).
    if requested_config_file:
        req_cfg_name = str(requested_config_file).strip()
        if (
            not req_cfg_name
            or "/" in req_cfg_name
            or "\\" in req_cfg_name
            or ".." in req_cfg_name
            or not models_cfg_dir.is_dir()
            or models_cfg_dir.is_symlink()
        ):
            return None, {}, "broken"
        cand = models_cfg_dir / req_cfg_name
        if cand.is_symlink() or not cand.is_file():
            return None, {}, "broken"
        try:
            cfg_res = _cs.read_config(cand, strict_scope=True)
            doc = cfg_res.config
        except Exception:
            return None, {}, "broken"
        if not doc.get("model_path") or not _reverify_model_shards_on_reuse(doc, paths):
            return None, {}, "broken"
        if not _doc_matches_request(doc):
            return None, {}, "broken"
        return cand.name, doc, "ok"

    # If caller explicitly requested a specific model ID, look up that model's managed config directly
    # instead of letting a DIFFERENT saved selected_model.json override the request (A22)!
    if req_canon:
        if not models_cfg_dir.is_dir() or models_cfg_dir.is_symlink():
            return None, {}, "none"
        direct_cands = [models_cfg_dir / f"{req_canon}.json", models_cfg_dir / f"maya-{req_canon}.json"]
        for cand in direct_cands:
            if cand.is_symlink():
                return None, {}, "broken"
            if not cand.is_file():
                continue
            try:
                cfg_res = _cs.read_config(cand, strict_scope=True)
                doc = cfg_res.config
            except Exception:
                return None, {}, "broken"
            if not doc.get("model_path") or not _reverify_model_shards_on_reuse(doc, paths):
                return None, {}, "broken"
            if _doc_matches_request(doc):
                return cand.name, doc, "ok"
            return None, {}, "none"
        return None, {}, "none"

    # P1-1: Never fall through to an older managed JSON when a prior active refusal is still blocked!
    if req_dir_res is None and not requested_quant_id:
        if _legacy_upgrade.read_blocked_selection(paths) is not None:
            return None, {}, "blocked"

    sel_file = paths.config_dir / "selected_model.json"
    if sel_file.is_symlink():
        return None, {}, "broken"
    if sel_file.is_file():
        if not models_cfg_dir.is_dir() or models_cfg_dir.is_symlink():
            return None, {}, "broken"
        try:
            sel_doc = strict_json_loads(sel_file.read_bytes())
        except Exception:
            return None, {}, "broken"
        if not isinstance(sel_doc, dict):
            return None, {}, "broken"
        cfg_name = str(sel_doc.get("config_file") or "").strip()
        if not cfg_name or "/" in cfg_name or "\\" in cfg_name or ".." in cfg_name:
            return None, {}, "broken"
        cand = models_cfg_dir / cfg_name
        if cand.is_symlink() or not cand.is_file():
            return None, {}, "broken"
        try:
            cfg_res = _cs.read_config(cand, strict_scope=True)
            doc = cfg_res.config
        except Exception:
            return None, {}, "broken"
        if not doc.get("model_path") or not _reverify_model_shards_on_reuse(doc, paths):
            return None, {}, "broken"
        # A22: Reconcile selected_model.json recorded model_id and quant_id against the target config and filename!
        sel_mid_raw = str(sel_doc.get("model_id") or "").strip()
        if sel_mid_raw:
            if _reg.normalize_model_key(sel_mid_raw) != _reg.normalize_model_key(str(doc.get("model_id") or "")):
                return None, {}, "broken"
        sel_qid_raw = str(sel_doc.get("quant_id") or "").strip().lower()
        doc_qid_raw = str(doc.get("quant") or "").strip().lower()
        doc_mp_str = str(doc.get("model_path") or "").strip()
        sel_entry = _resolve_catalog_entry_for_identity(doc, sel_mid_raw)
        if sel_qid_raw:
            if doc_qid_raw and doc_qid_raw != sel_qid_raw:
                return None, {}, "broken"
            if not _saved_quant_matches_filename(doc_mp_str, sel_qid_raw, selected_entry=sel_entry):
                return None, {}, "broken"
        if doc_qid_raw and not _saved_quant_matches_filename(doc_mp_str, doc_qid_raw, selected_entry=sel_entry):
            return None, {}, "broken"
        if _doc_matches_request(doc):
            return cand.name, doc, "ok"
        if req_dir_res is None:
            return None, {}, "none"

    if not models_cfg_dir.is_dir() or models_cfg_dir.is_symlink():
        return None, {}, "none"

    found_any_cfg = False
    for cand in sorted(models_cfg_dir.glob("*.json")):
        if cand.is_symlink() or not cand.is_file():
            continue
        found_any_cfg = True
        try:
            cfg_res = _cs.read_config(cand, strict_scope=True)
            doc = cfg_res.config
            if doc.get("model_path") and _reverify_model_shards_on_reuse(doc, paths):
                if _doc_matches_request(doc):
                    return cand.name, doc, "ok"
        except Exception:
            continue
    return None, {}, ("broken" if (found_any_cfg and req_dir_res is None and not requested_quant_id) else "none")


def _normalize_and_validate_backend_override(
    backend: Optional[str],
    allow_cpu: bool,
) -> Tuple[Optional[str], Optional[str]]:
    """Validate and normalize explicit ``--backend`` / ``--cpu`` launch overrides (A17 / R6-1)."""
    from . import registry as _reg

    raw_be = str(backend).strip().lower() if backend is not None else ""
    if raw_be == "cpu" and not allow_cpu:
        return None, "CPU execution requires explicit --cpu opt-in"
    if allow_cpu and raw_be and raw_be not in ("cpu", "auto"):
        return None, f"conflicting backend options: --cpu cannot be combined with --backend {backend!r}"
    if allow_cpu:
        return "cpu", None
    if not raw_be or raw_be == "auto":
        return None, None
    norm_be = _reg.normalize_backend(raw_be) or raw_be
    if not (
        norm_be in ("cuda", "cuda12", "cuda13", "hip", "hip-win", "sycl", "metal")
        or re.match(r"^hip-rocm[0-9]+$", norm_be)
    ):
        return None, f"unsupported backend override {backend!r}"
    return norm_be, None


def _validate_backend_override_against_packs(
    backend_override: str,
    packs: Sequence[str],
    *,
    production: bool,
) -> Optional[str]:
    """Ensure an explicit GPU backend override is supported by the active release packs (R6-1)."""
    from . import cli as _cli

    if backend_override == "cpu":
        return None
    active_packs = [str(p).strip().lower() for p in packs if str(p).strip()]
    if not production and not active_packs:
        return None
    if backend_override in active_packs:
        return None
    req_canon = _cli._canonicalize_native_backend_token(backend_override)
    if backend_override == req_canon and any(
        _cli._canonicalize_native_backend_token(p) == req_canon for p in active_packs
    ):
        return None
    return (
        f"requested backend {backend_override!r} is not installed in active release packs "
        f"({sorted(active_packs)})"
    )


def _strip_backend_and_gpu_flags(args: Sequence[str], *, strip_gpus: bool) -> list[str]:
    """Remove saved ``--backend`` (and ``--gpus`` when switching to CPU) tokens so explicit CLI overrides win (R6-1)."""
    out: list[str] = []
    tokens = [str(a) for a in args]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--backend" and i + 1 < len(tokens):
            i += 2
            continue
        if tok.startswith("--backend="):
            i += 1
            continue
        if strip_gpus:
            if tok == "--gpus" and i + 1 < len(tokens):
                i += 2
                continue
            if tok.startswith("--gpus="):
                i += 1
                continue
        out.append(tok)
        i += 1
    return out


def _running_backend_satisfies_override(
    req_backend: str,
    health_doc: Mapping[str, Any],
    *,
    active_packs: Optional[Sequence[str]] = None,
    inventory_release_key: Optional[str] = None,
    running_release_key: Optional[str] = None,
) -> Tuple[bool, str]:
    """Require positive backend and matching-release inventory evidence from authenticated /health before reusing a running instance (R6-1)."""
    from . import cli as _cli

    running_raw = str(health_doc.get("backend") or "").strip().lower()
    if not running_raw:
        return (
            False,
            f"did not report its active backend; refusing reuse for explicit backend request {req_backend!r}",
        )
    req_canon = _cli._canonicalize_native_backend_token(req_backend)
    run_canon = _cli._canonicalize_native_backend_token(running_raw)
    if not run_canon or run_canon != req_canon:
        return (
            False,
            f"runs backend {running_raw!r}, which does not satisfy requested backend {req_backend!r}",
        )
    if req_backend != req_canon:
        # R6-1: Refuse exact versioned pack reuse (e.g. cuda12, cuda13, hip-win, hip-rocm<N>)
        # unless verified inventory exists AND its release_key equals the running process's proved
        # release_key, and the single verified vendor pack matches req_backend (using effective command
        # backend rather than an overridden saved backend_config).
        if active_packs is None:
            return (
                False,
                f"installed backend pack inventory is unavailable to prove requested pack {req_backend!r} is running",
            )
        run_rk = str(
            running_release_key
            if running_release_key is not None
            else (health_doc.get("release_key") or "")
        ).strip()
        inv_rk = str(inventory_release_key or "").strip()
        if not run_rk or not inv_rk or inv_rk != run_rk:
            return (
                False,
                f"verified active installation release_key {inv_rk or '<none>'!r} does not match running instance "
                f"release_key {run_rk or '<none>'!r}; refusing reuse for requested pack {req_backend!r}",
            )
        norm_packs = {str(p).strip().lower() for p in active_packs if str(p).strip()}
        if req_backend not in norm_packs:
            return (
                False,
                f"active release packs {sorted(norm_packs)} do not contain requested backend {req_backend!r}",
            )
        same_vendor_packs = sorted(
            p for p in norm_packs if _cli._canonicalize_native_backend_token(p) == req_canon
        )
        if len(same_vendor_packs) > 1 and running_raw != req_backend:
            return (
                False,
                f"multiple {req_canon} packs {same_vendor_packs} are installed and running instance did not prove {req_backend!r}",
            )
    return True, ""


def _loaded_selection_matches(
    health: Mapping[str, Any], cfg_name: Optional[str], doc: Mapping[str, Any],
) -> bool:
    """Require the authenticated controller's exact preset and weights before saving a choice."""
    from . import registry

    path = health.get("model_path")
    if (health.get("model_loaded") is not True or not cfg_name or health.get("active_config_file") != cfg_name
            or not path or not doc.get("model_path") or not doc.get("model_id")):
        return False
    if registry.normalize_model_key(str(health.get("model_id") or "")) != registry.normalize_model_key(doc["model_id"]):
        return False
    if str(health.get("quant") or "").lower() != str(doc.get("quant") or "").lower():
        return False
    try:
        return Path(path).resolve() == Path(doc["model_path"]).resolve()
    except (OSError, ValueError, TypeError, RuntimeError):
        return False


def _start_real_http_controller(
    verified: VerifiedInstallation,
    paths: MayaPaths,
    host: str,
    port: int,
    instance_token: str,
    *,
    lock: InstanceLock,
    block: bool = True,
    production: bool = True,
    allow_empty_start: bool = False,
    requested_model_id: Optional[str] = None,
    requested_model_dir: Optional[Path] = None,
    requested_quant_id: Optional[str] = None,
    requested_config_file: Optional[str] = None,
    explicit_target_override: bool = False,
    pending_selection: Optional[Mapping[str, Any]] = None,
    backend_override: Optional[str] = None,
    gpus_override: Optional[Sequence[int]] = None,
    model_settings: Optional[Mapping[str, Any]] = None,
    tokenizer_path: Optional[Union[str, os.PathLike[str]]] = None,
    allow_cpu: bool = False,
    mcp_config: Optional[Any] = None,
    api_key: Optional[str] = None,
    force_lazy_standby: bool = False,
    ready_timeout: float = 600.0,
    terminal: Optional[Any] = None,
) -> Tuple[Any, threading.Thread, Any, int, str, Dict[str, Any]]:
    """Start and own the real ``MayaHTTPServer`` through the ONE unified runtime factory shared with ``cli.py serve`` (A22 / P0-08 / P1-01 / R6-1)."""
    import copy as _copy
    from . import cli as _cli

    bind_host = _normalize_bind_host(host)
    models_cfg_dir = paths.managed_configs_dir
    models_cfg_dir.mkdir(parents=True, exist_ok=True)

    if force_lazy_standby:
        active_cfg_name, saved_doc, sel_status = None, {}, "none"
    else:
        active_cfg_name, saved_doc, sel_status = _load_saved_model_selection(
            paths,
            requested_model_id=requested_model_id,
            requested_model_dir=requested_model_dir,
            requested_quant_id=requested_quant_id,
            requested_config_file=requested_config_file,
            pending_selection=pending_selection,
        )
        if pending_selection is not None and sel_status != "ok":
            raise InstallError("the staged launch selection no longer matches the requested model")
    if sel_status == "blocked" and not allow_empty_start:
        from . import legacy_upgrade as _lu_blk

        blk = _lu_blk.read_blocked_selection(paths)
        raise RuntimeError(
            str(blk.get("message"))
            if isinstance(blk, Mapping) and blk.get("message")
            else (
                "Saved model selection is blocked following a refused legacy selection "
                "(pass --model <id>, run 'maya setup', or use --allow-empty for standby UI)."
            )
        )
    if sel_status == "broken" and not allow_empty_start:
        raise RuntimeError(
            "Saved model selection is corrupt or failed shard/revision verification "
            "(repair with 'maya setup --model-dir <DIR>' or pass --allow-empty to start without a model)."
        )
    if requested_config_file and not saved_doc:
        raise RuntimeError(
            f"Requested managed configuration {requested_config_file!r} could not be verified "
            "(run 'maya setup --model-dir <DIR>' to repair)."
        )
    if requested_model_id and not saved_doc:
        raise RuntimeError(
            f"Requested model {requested_model_id!r} has no verified managed configuration "
            "(supply --model-dir <DIR> or run 'maya setup --model ... --model-dir <DIR>')."
        )
    opts: Dict[str, Any] = {}
    extra_args: list[str] = []
    base_mcp_cfg: Optional[Any] = None
    eff_saved_doc: Dict[str, Any] = _copy.deepcopy(dict(saved_doc)) if saved_doc else {}
    if saved_doc:
        if active_cfg_name:
            saved_cfg_path = models_cfg_dir / active_cfg_name
            if saved_cfg_path.is_file() and not saved_cfg_path.is_symlink():
                base_mcp_cfg = _cs.extract_mcp_config_from_raw_config_file(saved_cfg_path)
                if base_mcp_cfg is not None:
                    opts["_config_has_mcp"] = True
        _cs.apply_setup_settings(eff_saved_doc, model_settings or {})
        extra_args = _cli._merge_saved_config_into_opts(opts, eff_saved_doc)
        if not opts.get("model"):
            opts["model"] = Path(active_cfg_name or "maya-core").stem

    # R6-1: Apply explicit runtime backend override (e.g. --cpu or --backend cuda) without mutating saved config on disk!
    if backend_override is not None:
        if backend_override == "cpu" and not allow_cpu:
            raise RuntimeError("CPU execution requires explicit --cpu opt-in")
        opts["backend"] = backend_override
        if backend_override == "cpu":
            opts.pop("gpus", None)
            extra_args = _strip_backend_and_gpu_flags(extra_args, strip_gpus=True)
            if eff_saved_doc:
                eff_saved_doc["backend"] = "cpu"
                eff_saved_doc["gpus"] = []
        else:
            switching_vendor = _cli._canonicalize_native_backend_token(backend_override) != (
                _cli._canonicalize_native_backend_token(saved_doc.get("backend"))
            )
            extra_args = _strip_backend_and_gpu_flags(extra_args, strip_gpus=switching_vendor)
            if switching_vendor:
                opts.pop("gpus", None)
            if not opts.get("gpus") and not (verified.release_key and verified.probe_output):
                opts["gpus"] = [0]
            if eff_saved_doc:
                eff_saved_doc["backend"] = backend_override
                eff_saved_doc["gpus"] = _copy.deepcopy(opts.get("gpus"))

    if gpus_override is not None and len(gpus_override) > 0 and opts.get("backend") != "cpu":
        norm_ov_gpus = [int(g) for g in gpus_override]
        opts["gpus"] = norm_ov_gpus
        extra_args = _strip_backend_and_gpu_flags(extra_args, strip_gpus=True)
        if eff_saved_doc:
            eff_saved_doc["gpus"] = list(norm_ov_gpus)

    effective_mcp_cfg: Optional[Any] = None
    if base_mcp_cfg is not None or mcp_config is not None:
        effective_mcp_cfg = _cs.merge_mcp_configs(base_mcp_cfg, mcp_config)

    has_model = bool(opts.get("model_path"))
    if has_model and not force_lazy_standby:
        if verified.release_key and verified.probe_output and opts.get("backend") != "cpu":
            device = {
                "backend": _cli._canonicalize_native_backend_token(opts.get("backend")),
                "gpus": opts.get("gpus"),
            }
            bind_probed_devices(device, verified.packs, verified.probe_output)
            opts.update(device)
            eff_saved_doc.update(device)
        # Apply V1.2.48-parity per-model/quant defaults and quick host calibration store (calibration.json)
        # without ever overriding explicit CLI flags or user_overrides.
        try:
            from .install import calibration as _cal
            from . import registry as _reg

            launch_mid = _reg.normalize_model_key(
                str(opts.get("model") or opts.get("model_id") or eff_saved_doc.get("model_id") or "")
            )
            if launch_mid in _reg.IN_SCOPE_MODEL_IDS:
                launch_quant = str(eff_saved_doc.get("quant") or opts.get("quant") or "")
                launch_be = str(opts.get("backend") or eff_saved_doc.get("backend") or "auto")
                probe_doc: Optional[Dict[str, Any]] = None
                if verified.probe_output and verified.probe_output.lstrip().startswith("{"):
                    try:
                        parsed_probe = strict_json_loads(verified.probe_output)
                        if isinstance(parsed_probe, dict):
                            probe_doc = parsed_probe
                    except ValueError:
                        probe_doc = None
                cal_entry: Optional[Dict[str, Any]] = None
                if probe_doc is not None:
                    cal_entry = _cal.lookup_calibration_entry(
                        paths.data_dir,
                        probe_doc,
                        model_id=launch_mid,
                        quant_id=launch_quant,
                        backend=launch_be,
                        engine_version=verified.version,
                    )
                    if cal_entry is None:
                        cal_entry = _cal.derive_quick_host_calibration(
                            probe_doc,
                            model_id=launch_mid,
                            quant_id=launch_quant,
                            backend=launch_be,
                            context_tokens=opts.get("ctx_max"),
                            engine_version=verified.version,
                        )
                        try:
                            _cal.save_calibration_entry(paths.data_dir, cal_entry)
                        except OSError:
                            pass
                v1_defs = _reg.resolve_model_defaults(
                    launch_mid,
                    quant_id=launch_quant,
                    backend=launch_be,
                    context_tokens=opts.get("ctx_max"),
                )
                cal_settings = (cal_entry or {}).get("settings") if isinstance(cal_entry, dict) else {}
                if opts.get("ablate") and opts.get("ablate_default") is None:
                    opts["ablate_default"] = str(v1_defs.get("ablate_default") or "off")
                if opts.get("drafting") is None and cal_settings.get("drafting") == "off":
                    opts["drafting"] = "off"
                if eff_saved_doc:
                    srv_sec = dict(eff_saved_doc.get("server") or {})
                    if "thinking_budget" not in srv_sec and "thinking_budget" in v1_defs:
                        srv_sec["thinking_budget"] = int(v1_defs["thinking_budget"])
                        eff_saved_doc["server"] = srv_sec
        except Exception:
            pass
        # P1-1: Enforce strict companion file existence on the SINGLE effective assembled argv before launch!
        _cli.build_engine_command(
            verified.core_binary,
            opts,
            extra_engine_args=extra_args,
            require_existing_companions=True,
        )
    from . import legacy_upgrade as _legacy_upgrade

    retry_seq_before = _legacy_upgrade.read_operational_retry_seq(paths)
    srv: Optional[Any] = None
    srv_thread: Optional[threading.Thread] = None
    srv_started = False
    engine: Optional[Any] = None
    try:
        srv, engine, _hs, _spec = _cli.create_unified_runtime_server(
            core_path=verified.core_binary,
            opts=opts,
            paths=paths,
            host=bind_host,
            port=port,
            extra_engine_args=extra_args,
            parallel=max(1, int(opts.get("parallel", 1) or 1)),
            ready_timeout=float(ready_timeout),
            auto_restart=False,
            lazy_load=(not has_model) or force_lazy_standby,
            api_key=api_key,
            instance_token=instance_token,
            release_key=verified.release_key,
            maya_version=verified.version,
            active_config_file=active_cfg_name,
            active_config_doc=eff_saved_doc or None,
            tokenizer_path=tokenizer_path,
            explicit_cli_context=(model_settings or {}).get("ctx_max"),
            production=production,
            mcp_config=effective_mcp_cfg,
            **({"terminal": terminal} if terminal is not None else {}),
        )

        bound_host = str(srv.server_address[0])
        connect_host = _probe_host_for_bind_host(bound_host)
        authority_host = _probe_host_for_bind_host(bind_host)
        bound_port = int(srv.bound_port)
        url = _format_loopback_url(authority_host, bound_port)
        probe_host_header = (
            f"[{authority_host}]:{bound_port}" if ":" in authority_host else f"{authority_host}:{bound_port}"
        )

        srv_thread = threading.Thread(target=srv.serve_forever, name="maya-launch-http", daemon=False)
        srv_thread.start()
        srv_started = True

        health: Optional[Dict[str, Any]] = None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            health = probe_maya_http_health(
                connect_host,
                bound_port,
                expected_token=instance_token,
                expected_pid=os.getpid(),
                expected_release_key=(verified.release_key or None),
                require_ui_ready=bool(srv.config.enable_web_ui),
                require_model_loaded=bool(has_model),
                host_header=probe_host_header,
                timeout=1.0,
            )
            if health is not None:
                break
            time.sleep(0.05)

        if health is None:
            raise RuntimeError(f"Maya HTTP controller failed /health challenge/UI readiness on {url}")

        # R3-2: Clear matching operational retry warning ONLY when verified loaded model readiness
        # confirms recovery of that preset (NEVER on unloaded empty lazy UI, NEVER clearing newer
        # or unrelated warnings, and NEVER touching v2_upgrade_notice.json).
        if not force_lazy_standby and health.get("model_loaded") is True:
            eff_loaded_mid = str(health.get("model_id") or "") or str(opts.get("model") or "") or ""
            eff_loaded_cfg = str(health.get("active_config_file") or "") or active_cfg_name
            if pending_selection is not None:
                if not _loaded_selection_matches(health, active_cfg_name, saved_doc):
                    raise InstallError("loaded model does not match the staged launch selection")
                commit = dict(pending_selection)
                snapshot = commit.pop("launch_snapshot")
                commit.pop("defer_selection_until_loaded")
                if snapshot[0] != verified.release_key:
                    raise InstallError("the active release changed during launch")
                InstallManager(paths.data_dir, production=production).commit_staged_bootstrap_state(
                    commit, expected_active_snapshot=snapshot, require_active_release=True,
                )
            elif explicit_target_override and _loaded_selection_matches(health, active_cfg_name, saved_doc):
                _legacy_upgrade.reconcile_explicit_selection_override(
                    paths, model_id=eff_loaded_mid, config_file=active_cfg_name,
                    quant_id=str(saved_doc.get("quant") or ""), expected_config=saved_doc,
                )
            _legacy_upgrade.clear_operational_retry_warnings(
                paths,
                recovered_model_id=(eff_loaded_mid or None),
                recovered_config_file=eff_loaded_cfg,
                model_loaded=True,
                max_seq=retry_seq_before,
            )

        # Publish private instance state derived strictly from the actual bound socket inside the SAME cleanup scope!
        lock.write_state(
            host=authority_host,
            port=bound_port,
            version=verified.version,
            release_key=verified.release_key,
            pid=os.getpid(),
            bind_host=bind_host,
            active_config_file=active_cfg_name,
        )
        return (srv, srv_thread, engine, bound_port, url, health)
    except BaseException:
        if srv is not None:
            if srv_started and srv_thread is not None and srv_thread.is_alive():
                try:
                    srv.shutdown()
                except Exception:
                    pass
            try:
                srv.server_close()
            except Exception:
                pass
        if srv_started and srv_thread is not None and srv_thread.is_alive():
            srv_thread.join(timeout=3.0)
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
        raise


def run_launch(
    *,
    data_dir: Optional[Union[str, os.PathLike[str]]] = None,
    paths: Optional[MayaPaths] = None,
    host: str = DEFAULT_HOST,
    port: Optional[int] = None,
    strict_port: bool = False,
    open_browser: bool = True,
    headless: bool = True,
    force_wizard: bool = False,
    dry_run: bool = False,
    from_bundle: Optional[Path] = None,
    index_url: Optional[str] = None,
    model_dir: Optional[Path] = None,
    model_id: Optional[str] = None,
    quant_id: Optional[str] = None,
    config_file: Optional[str] = None,
    explicit_target_override: Optional[bool] = None,
    backend: Optional[str] = None,
    gpus: Optional[Sequence[int]] = None,
    model_settings: Optional[Mapping[str, Any]] = None,
    tokenizer_path: Optional[Union[str, os.PathLike[str]]] = None,
    download_weights: bool = False,
    allow_cpu: bool = False,
    public_key: Optional[str] = None,
    production: bool = True,
    allow_loopback_urls: bool = False,
    probe_binary: bool = True,
    block: bool = True,
    allow_empty_start: bool = False,
    mcp_config_path: Optional[Union[str, os.PathLike[str]]] = None,
    lang: Optional[str] = None,
    translator: Optional[Any] = None,
    api_key: Optional[str] = None,
    repo_root: Optional[Path] = None,
    force_lazy_standby: bool = False,
    ready_timeout: float = 600.0,
    browser_opener: Callable[[str], Any] = webbrowser.open,
    server_starter: Optional[Callable[..., Tuple[int, str]]] = None,
    on_server_ready: Optional[Callable[[Any, str, InstanceLock], None]] = None,
    terminal: Optional[Any] = None,
) -> LaunchOutcome:
    """Coordinate single-instance reuse, first-run bootstrap, busy-port recovery, and real server launch (A12 / A22 / 1A / C1 / L1)."""
    from . import config_store as _cfg_store
    from . import registry as _reg
    from . import serve as _serve_mod
    from .i18n import get_translator as _get_translator

    resolved_paths = paths if paths is not None else resolve_paths(data_dir=data_dir)
    paths = resolved_paths
    lock = InstanceLock(paths)
    eff_translator = (
        translator
        if translator is not None
        else (_get_translator(cli=lang, data_dir=paths.data_dir) if lang else None)
    )

    try:
        bind_host = _normalize_bind_host(host)
    except ValueError as exc:
        return LaunchOutcome(
            ok=False,
            action="error",
            host=host,
            port=int(port) if port is not None else DEFAULT_PORT,
            log_file=paths.launch_log_file,
            error=str(exc),
        )

    eff_backend_override, backend_ov_err = _normalize_and_validate_backend_override(backend, allow_cpu)
    if backend_ov_err is not None:
        return LaunchOutcome(
            ok=False,
            action="error",
            host=host,
            port=int(port) if port is not None else DEFAULT_PORT,
            log_file=paths.launch_log_file,
            error=backend_ov_err,
        )

    validated_mcp_cfg: Optional[_cfg_store.MCPConfig] = None
    if mcp_config_path is not None:
        try:
            validated_mcp_cfg = _cfg_store.load_mcp_config_file(mcp_config_path, dedicated=True)
        except _cfg_store.MCPConfigError as exc:
            return LaunchOutcome(
                ok=False,
                action="error",
                host=host,
                port=int(port) if port is not None else DEFAULT_PORT,
                log_file=paths.launch_log_file,
                error=f"Invalid --mcp-config: {exc}",
            )

    # R3-12: Resolve explicit -> saved -> default port ONCE BEFORE reuse and conflict checks!
    # Explicit port (including explicit 8080) is NEVER silently overridden by a saved port.
    if port is not None:
        effective_port = int(port)
    else:
        saved_port = _load_saved_port_override(paths)
        effective_port = int(saved_port) if saved_port is not None else DEFAULT_PORT

    model_id, model_dir = _resolve_model_arg_as_path(model_id, model_dir)
    expected_model_canon = _reg.normalize_model_key(model_id) if model_id else None
    has_explicit_model_target = bool(
        (explicit_target_override if explicit_target_override is not None else bool(config_file))
        or model_id or model_dir is not None or quant_id
    )
    pending_selection = None

    def _active_release_key_required() -> Tuple[Optional[str], bool]:
        """Return ``(release_key, lookup_ok)`` without silently dropping the release constraint when active record is absent in production (A22 / P0-08)."""
        try:
            mgr = InstallManager(paths.data_dir, production=production)
            cur_rel = mgr.get_active_release()
            if cur_rel is None:
                if production:
                    return None, False
                return "", True
            rk = str(cur_rel.get("release_key") or "").strip()
            if production and not rk:
                return None, False
            return rk, True
        except Exception:
            return None, False

    def _evaluate_reuse(
        existing_inst: Optional[Dict[str, Any]],
        *,
        allow_open_browser: bool,
        retry_seq_before: Optional[int] = None,
    ) -> Optional[LaunchOutcome]:
        """Apply strict port, release, saved-selection, model, folder, and quant checks uniformly across ALL reuse paths (A12 / A22)."""
        from .install.bootstrap import BootstrapRunner as _BR

        if existing_inst is None or from_bundle is not None:
            return None
        ex_port = int(existing_inst.get("port") or effective_port)
        ex_host = str(existing_inst.get("host") or host)
        ex_url = str(existing_inst.get("url") or _format_loopback_url(ex_host, ex_port))
        if strict_port and ex_port != effective_port:
            return LaunchOutcome(
                ok=False,
                action="error",
                host=ex_host,
                port=effective_port,
                log_file=paths.launch_log_file,
                error=(
                    f"strict port conflict: verified MayaEngine instance for {paths.data_dir} "
                    f"is already running on port {ex_port}, requested --strict-port {effective_port}"
                ),
            )
        health_doc = existing_inst.get("health") if isinstance(existing_inst.get("health"), Mapping) else {}
        running_mid_raw = str(health_doc.get("model_id") or health_doc.get("model") or "").strip()
        running_mid = _reg.normalize_model_key(running_mid_raw) if running_mid_raw else ""
        running_mp_raw = str(health_doc.get("model_path") or "").strip()
        running_quant = str(health_doc.get("quant") or "").strip().lower()
        has_running_cfg_field = ("active_config_file" in health_doc) or ("active_config_file" in existing_inst)
        running_cfg_file = str(
            health_doc.get("active_config_file")
            if "active_config_file" in health_doc
            else existing_inst.get("active_config_file") or ""
        ).strip()
        is_model_loaded = health_doc.get("model_loaded") is True

        # P1-1: Never conflate two presets sharing model/file/quant when an explicit config_file was requested!
        if config_file:
            want_cfg = str(config_file).strip()
            if not running_cfg_file or running_cfg_file != want_cfg:
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    host=ex_host,
                    port=ex_port,
                    log_file=paths.launch_log_file,
                    error=(
                        f"running MayaEngine instance on {ex_url} serves config {running_cfg_file or '<unknown>'!r}, "
                        f"which does not match requested config {want_cfg!r}"
                    ),
                )

        # A22: Check explicit model, folder, and quant requests against running instance.
        if expected_model_canon:
            if running_mid != expected_model_canon or not is_model_loaded:
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    host=ex_host,
                    port=ex_port,
                    log_file=paths.launch_log_file,
                    error=(
                        f"running MayaEngine instance on {ex_url} does not match requested model {model_id!r} "
                        f"(running={running_mid_raw or 'none'}, model_loaded={is_model_loaded})"
                    ),
                )
        if model_dir is not None:
            req_dir_res = model_dir.resolve()
            mp_matches_dir = False
            if running_mp_raw:
                try:
                    rmp_res = Path(running_mp_raw).resolve()
                    mp_matches_dir = (rmp_res == req_dir_res) or (req_dir_res in rmp_res.parents)
                except OSError:
                    mp_matches_dir = False
            if not is_model_loaded or not mp_matches_dir:
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    host=ex_host,
                    port=ex_port,
                    log_file=paths.launch_log_file,
                    error=(
                        f"running MayaEngine instance on {ex_url} does not serve requested model directory {model_dir}"
                    ),
                )
        if quant_id:
            q_want = quant_id.strip().lower()
            reuse_entry = _resolve_catalog_entry_for_identity(None, expected_model_canon or running_mid)
            # A22 / R5-1: Require BOTH consistent stored/reported quant AND exact filename quant match with catalog entry!
            q_ok = (
                bool(running_mp_raw)
                and _BR._filename_matches_exact_quant(running_mp_raw, q_want, selected_entry=reuse_entry)
                and (not running_quant or running_quant == q_want)
            )
            if not is_model_loaded or not q_ok:
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    host=ex_host,
                    port=ex_port,
                    log_file=paths.launch_log_file,
                    error=(
                        f"running MayaEngine instance on {ex_url} does not match requested quantisation {quant_id!r}"
                    ),
                )

        # A22: Even without explicit --model/--model-dir, validate saved selection AND require express
        # allow_empty_start permission when unloaded with no selection or explicit target!
        if not expected_model_canon and model_dir is None and not quant_id:
            saved_cfg_name, saved_doc_reuse, saved_st_reuse = _load_saved_model_selection(
                paths,
                requested_config_file=config_file,
            )
            if saved_st_reuse == "blocked" and not allow_empty_start:
                from . import legacy_upgrade as _lu_reuse_blk

                blk_r = _lu_reuse_blk.read_blocked_selection(paths)
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    host=ex_host,
                    port=ex_port,
                    log_file=paths.launch_log_file,
                    error=(
                        str(blk_r.get("message"))
                        if isinstance(blk_r, Mapping) and blk_r.get("message")
                        else (
                            "Saved model selection is blocked following a refused legacy selection; "
                            "refusing to reuse running instance without an explicit target or --allow-empty."
                        )
                    ),
                )
            if saved_st_reuse == "broken" and not allow_empty_start:
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    host=ex_host,
                    port=ex_port,
                    log_file=paths.launch_log_file,
                    error=(
                        "Saved model selection is corrupt or failed shard/revision verification; "
                        "refusing to reuse running instance without --allow-empty."
                    ),
                )
            if saved_st_reuse == "none" and not is_model_loaded and not allow_empty_start:
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    host=ex_host,
                    port=ex_port,
                    log_file=paths.launch_log_file,
                    error=(
                        f"running MayaEngine instance on {ex_url} has no loaded model and no saved model selection; "
                        "refusing reuse without express --allow-empty permission."
                    ),
                )
            if saved_st_reuse == "ok":
                saved_mid = _reg.normalize_model_key(str(saved_doc_reuse.get("model_id") or ""))
                saved_mp = str(saved_doc_reuse.get("model_path") or "").strip()
                saved_q = str(saved_doc_reuse.get("quant") or "").strip().lower()
                if not is_model_loaded:
                    return LaunchOutcome(
                        ok=False,
                        action="error",
                        host=ex_host,
                        port=ex_port,
                        log_file=paths.launch_log_file,
                        error=(
                            f"running MayaEngine instance on {ex_url} has no loaded model, "
                            f"but saved selection requires {saved_mid!r}"
                        ),
                    )
                # P1-1: Compare active_config_file so same-weight presets with different context/drafters are never conflated!
                if saved_cfg_name:
                    multi_presets_same_weight = False
                    if not has_running_cfg_field and paths.managed_configs_dir.is_dir() and not paths.managed_configs_dir.is_symlink():
                        try:
                            same_w = 0
                            for mc in paths.managed_configs_dir.glob("*.json"):
                                if mc.is_symlink() or not mc.is_file():
                                    continue
                                try:
                                    md = _cs.read_config(mc, strict_scope=True).config
                                except Exception:
                                    continue
                                mmp = str(md.get("model_path") or "").strip()
                                if mmp and saved_mp and Path(mmp).resolve() == Path(saved_mp).resolve():
                                    same_w += 1
                            multi_presets_same_weight = same_w > 1
                        except OSError:
                            multi_presets_same_weight = True
                    if has_running_cfg_field or multi_presets_same_weight:
                        if not running_cfg_file or running_cfg_file != saved_cfg_name:
                            return LaunchOutcome(
                                ok=False,
                                action="error",
                                host=ex_host,
                                port=ex_port,
                                log_file=paths.launch_log_file,
                                error=(
                                    f"running MayaEngine instance on {ex_url} serves config "
                                    f"{running_cfg_file or '<unknown>'!r}, which does not match saved selection "
                                    f"{saved_cfg_name!r}"
                                ),
                            )
                # A22: Require positive health model_id AND model_path agreement (NEVER skip when missing or on OSError!).
                if not running_mid or (saved_mid and running_mid != saved_mid):
                    return LaunchOutcome(
                        ok=False,
                        action="error",
                        host=ex_host,
                        port=ex_port,
                        log_file=paths.launch_log_file,
                        error=(
                            f"running MayaEngine instance on {ex_url} reports model {running_mid_raw or '<missing>'!r}, "
                            f"which does not confirm saved selection {saved_mid!r}"
                        ),
                    )
                if not running_mp_raw:
                    return LaunchOutcome(
                        ok=False,
                        action="error",
                        host=ex_host,
                        port=ex_port,
                        log_file=paths.launch_log_file,
                        error=(
                            f"running MayaEngine instance on {ex_url} did not report a verified model_path for saved selection"
                        ),
                    )
                try:
                    if Path(saved_mp).resolve() != Path(running_mp_raw).resolve():
                        return LaunchOutcome(
                            ok=False,
                            action="error",
                            host=ex_host,
                            port=ex_port,
                            log_file=paths.launch_log_file,
                            error=(
                                f"running MayaEngine instance on {ex_url} serves a different weight file than saved selection"
                            ),
                        )
                except OSError as exc:
                    return LaunchOutcome(
                        ok=False,
                        action="error",
                        host=ex_host,
                        port=ex_port,
                        log_file=paths.launch_log_file,
                        error=(
                            f"cannot verify model_path on running MayaEngine instance ({ex_url}): {exc}"
                        ),
                    )
                if saved_q:
                    saved_entry = _resolve_catalog_entry_for_identity(saved_doc_reuse, saved_mid)
                    if (running_quant and running_quant != saved_q) or not _BR._filename_matches_exact_quant(
                        running_mp_raw, saved_q, selected_entry=saved_entry
                    ):
                        return LaunchOutcome(
                            ok=False,
                            action="error",
                            host=ex_host,
                            port=ex_port,
                            log_file=paths.launch_log_file,
                            error=(
                                f"running MayaEngine instance on {ex_url} quantisation disagrees with saved selection {saved_q!r}"
                            ),
                        )

        if eff_backend_override is not None:
            running_rel_key = str(health_doc.get("release_key") or "").strip()
            reuse_active_packs: Optional[Sequence[str]] = None
            reuse_inv_rel_key: Optional[str] = None
            try:
                cur_ver_reuse = verify_active_installation(paths, probe_binary=False, production=production)
                if cur_ver_reuse is not None:
                    reuse_active_packs = cur_ver_reuse.packs
                    reuse_inv_rel_key = str(cur_ver_reuse.release_key or "").strip()
            except Exception:
                reuse_active_packs = None
                reuse_inv_rel_key = None
            be_ok, be_reason = _running_backend_satisfies_override(
                eff_backend_override,
                health_doc,
                active_packs=reuse_active_packs,
                inventory_release_key=reuse_inv_rel_key,
                running_release_key=running_rel_key,
            )
            if not be_ok:
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    host=ex_host,
                    port=ex_port,
                    log_file=paths.launch_log_file,
                    error=(
                        f"running MayaEngine instance on {ex_url} {be_reason} "
                        "(stop it and restart to switch backend)"
                    ),
                )

        if validated_mcp_cfg is not None:
            # 1A: Never stop, mutate, or silently start a second listener; report cleanly that new MCP config was not applied!
            return LaunchOutcome(
                ok=False,
                action="error",
                url=ex_url,
                host=ex_host,
                port=ex_port,
                version=str(existing_inst.get("version") or ""),
                pid=int(existing_inst["pid"]) if isinstance(existing_inst.get("pid"), int) else None,
                reused_existing=True,
                ui_ready=bool(existing_inst.get("ui_ready", False)),
                model_loaded=bool(existing_inst.get("model_loaded", False)),
                log_file=paths.launch_log_file,
                error=(
                    f"Existing verified MayaEngine instance on {ex_url} is already running; "
                    "newly supplied --mcp-config options were not applied (stop it and restart to apply MCP config)."
                ),
            )

        if not dry_run and is_model_loaded and not force_lazy_standby:
            # R3-2: Verified non-dry-run reuse of a healthy loaded instance clears matching resolved
            # retry warnings using the same scoped recovery rule (preserving newer/unrelated warnings).
            from . import legacy_upgrade as _lu_reuse

            if has_explicit_model_target and running_cfg_file:
                cfg, doc, status = _load_saved_model_selection(
                    paths, requested_model_id=model_id, requested_model_dir=model_dir,
                    requested_quant_id=quant_id,
                    requested_config_file=config_file or (running_cfg_file if model_dir is not None or quant_id else None),
                )
                if status == "ok" and _loaded_selection_matches(health_doc, cfg, doc):
                    try:
                        _lu_reuse.reconcile_explicit_selection_override(
                            paths, model_id=running_mid, config_file=cfg,
                            quant_id=str(doc.get("quant") or ""), expected_config=doc,
                        )
                    except (InstallError, _cfg_store.ConfigStoreError, OSError) as exc:
                        return LaunchOutcome(ok=False, action="error", error=f"cannot save loaded selection: {exc}")

            reuse_seq = (
                retry_seq_before
                if retry_seq_before is not None
                else _lu_reuse.read_operational_retry_seq(paths)
            )
            _lu_reuse.clear_operational_retry_warnings(
                paths,
                recovered_model_id=(running_mid or expected_model_canon or None),
                recovered_config_file=(running_cfg_file or config_file or None),
                model_loaded=True,
                max_seq=reuse_seq,
            )

        if allow_open_browser and open_browser and not dry_run:
            try:
                browser_opener(ex_url)
            except Exception:
                pass
        return LaunchOutcome(
            ok=True,
            action="reused",
            url=ex_url,
            host=ex_host,
            port=ex_port,
            version=str(existing_inst.get("version") or ""),
            pid=int(existing_inst["pid"]) if isinstance(existing_inst.get("pid"), int) else None,
            reused_existing=True,
            ui_ready=bool(existing_inst.get("ui_ready", False)),
            model_loaded=bool(existing_inst.get("model_loaded", False)),
            log_file=paths.launch_log_file,
        )

    # 0. Strict inspection-only --dry-run BEFORE touching directories, locks, bootstrap, or native probes (P0-08 / A12 / A22)!
    if dry_run:
        active_rel_key_dry, dry_rk_ok = _active_release_key_required()
        existing_dry = (
            lock.check_running_verified_instance(expected_release_key=(active_rel_key_dry or None))
            if dry_rk_ok
            else None
        )
        dry_reuse = _evaluate_reuse(existing_dry, allow_open_browser=False)
        if dry_reuse is not None:
            return dry_reuse
        # P0-2: Detect corrupt active_release.json cleanly in dry-run without crashing or modifying files!
        dry_act_err = _inspect_active_release_error(paths, production=production)
        if dry_act_err is not None:
            return LaunchOutcome(
                ok=False,
                action="error",
                host=host,
                port=effective_port,
                log_file=paths.launch_log_file,
                error=(
                    f"Dry run: active installation record is unreadable or corrupt ({dry_act_err}); "
                    "existing file preserved untouched."
                ),
            )
        # Never execute native binaries during --dry-run (inspection-only, P0-08).
        verified_dry = verify_active_installation(paths, probe_binary=False, production=production)
        if verified_dry is None:
            return LaunchOutcome(
                ok=False,
                action="error",
                host=host,
                port=effective_port,
                log_file=paths.launch_log_file,
                error="Dry run: no verified active installation found (run 'maya setup' or 'maya install' to repair; no files were written).",
            )
        _dry_cfg, _dry_doc, dry_sel_status = _load_saved_model_selection(
            paths,
            requested_model_id=model_id,
            requested_model_dir=model_dir,
            requested_quant_id=quant_id,
            requested_config_file=config_file,
        )
        if dry_sel_status == "blocked" and not allow_empty_start:
            from . import legacy_upgrade as _lu_dry_blk

            dry_blk = _lu_dry_blk.read_blocked_selection(paths)
            return LaunchOutcome(
                ok=False,
                action="error",
                host=host,
                port=effective_port,
                version=verified_dry.version,
                core_binary=verified_dry.core_binary,
                log_file=paths.launch_log_file,
                error=(
                    f"Dry run: {dry_blk.get('message')}"
                    if isinstance(dry_blk, Mapping) and dry_blk.get("message")
                    else "Dry run: saved model selection is blocked (pass --model <id> or --allow-empty)."
                ),
            )
        if dry_sel_status == "broken" and not allow_empty_start:
            return LaunchOutcome(
                ok=False,
                action="error",
                host=host,
                port=effective_port,
                version=verified_dry.version,
                core_binary=verified_dry.core_binary,
                log_file=paths.launch_log_file,
                error="Dry run: saved model selection is corrupt or failed shard/revision verification (repair with 'maya setup --model-dir <DIR>' or pass --allow-empty).",
            )
        if eff_backend_override is not None:
            dry_be_err = _validate_backend_override_against_packs(
                eff_backend_override,
                verified_dry.packs,
                production=production,
            )
            if dry_be_err is not None:
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    host=host,
                    port=effective_port,
                    version=verified_dry.version,
                    core_binary=verified_dry.core_binary,
                    log_file=paths.launch_log_file,
                    error=dry_be_err,
                )
        try:
            chosen_dry = find_available_port(host, effective_port, strict=strict_port)
        except (ValueError, RuntimeError) as exc:
            return LaunchOutcome(
                ok=False,
                action="error",
                version=verified_dry.version,
                core_binary=verified_dry.core_binary,
                log_file=paths.launch_log_file,
                error=str(exc),
            )
        return LaunchOutcome(
            ok=True,
            action="ready",
            url=_format_loopback_url(host, chosen_dry),
            host=host,
            port=chosen_dry,
            version=verified_dry.version,
            core_binary=verified_dry.core_binary,
            ui_ready=False,
            model_loaded=False,
            log_file=paths.launch_log_file,
        )

    paths.ensure_dirs()
    ensure_safe_utf8_runtime(log_file=paths.launch_log_file)
    append_utf8_log(paths.launch_log_file, f"maya launch invoked (cwd={Path.cwd()}, data_dir={paths.data_dir})")

    # 1. Check for an already-running verified local Maya instance matching active release, strict port, and model before spawning (A12 / A22).
    from . import legacy_upgrade as _lu_pre_seq

    pre_reuse_seq = _lu_pre_seq.read_operational_retry_seq(paths)
    active_rel_key_hint, rk_lookup_ok = _active_release_key_required()
    existing = (
        lock.check_running_verified_instance(expected_release_key=(active_rel_key_hint or None))
        if rk_lookup_ok
        else None
    )
    pre_reuse = _evaluate_reuse(existing, allow_open_browser=True, retry_seq_before=pre_reuse_seq)
    if pre_reuse is not None:
        if pre_reuse.ok:
            append_utf8_log(paths.launch_log_file, f"reusing verified running instance pid={pre_reuse.pid} url={pre_reuse.url}")
        else:
            append_utf8_log(paths.launch_log_file, f"reuse rejected: {pre_reuse.error}")
        return pre_reuse

    # 2. Acquire exclusive single-instance lock.
    if not lock.acquire():
        # A22: Re-read active release key FRESH on lock-busy retry (never reusing a stale pre-lock release hint!).
        retry_reuse_seq = _lu_pre_seq.read_operational_retry_seq(paths)
        retry_rel_key, retry_rk_ok = _active_release_key_required()
        existing_retry = (
            lock.check_running_verified_instance(expected_release_key=(retry_rel_key or None))
            if retry_rk_ok
            else None
        )
        retry_reuse = _evaluate_reuse(existing_retry, allow_open_browser=True, retry_seq_before=retry_reuse_seq)
        if retry_reuse is not None:
            return retry_reuse
        msg = f"Another MayaEngine launch is already in progress for {paths.data_dir}."
        append_utf8_log(paths.launch_log_file, f"lock busy: {msg}")
        return LaunchOutcome(
            ok=False,
            action="error",
            log_file=paths.launch_log_file,
            error=msg,
        )

    lock_handed_off = False
    try:
        # 2b. Auto-import legacy v1.2.x <repo>/maya-*.json configs on first v2 launch (or resume an interrupted/failed migration plan).
        # Read persisted blocked_selection.json BEFORE automatic resume/discovery, keep unavailable pending roots
        # intact without overwriting them from another legacy root, carry forward refused backend/active paths on
        # unqualified follow-up launches, and clear blocks only on explicit selection or verified repair (P1-1 / P1-2).
        auto_imp_res: Optional[Any] = None
        resume_import_err: Optional[str] = None
        attempted_legacy_import = False
        pre_blk: Optional[Dict[str, Any]] = None
        try:
            from . import legacy_upgrade as _legacy_upgrade

            pre_blk = _legacy_upgrade.read_blocked_selection(paths)
            pending_plan = _legacy_upgrade.read_in_progress_migration_plan(paths)
            blk_root_raw = str(pre_blk.get("source_root") or "").strip() if isinstance(pre_blk, Mapping) else ""
            blk_active_raw = str(pre_blk.get("active_config") or "").strip() if isinstance(pre_blk, Mapping) else ""
            blk_backend_raw = str(pre_blk.get("backend") or "").strip() if isinstance(pre_blk, Mapping) else ""

            if (
                (not _legacy_upgrade.has_prior_v2_state(paths) or pre_blk is not None)
                and not ((pre_blk is not None or pending_plan is not None) and has_explicit_model_target)
            ):
                resumed_from_plan = False
                if pending_plan is not None and not _legacy_upgrade.has_prior_v2_state(paths):
                    plan_root_raw = str(pending_plan.get("source_root") or pending_plan.get("repo_root") or "").strip()
                    plan_active_raw = pending_plan.get("active_config")
                    plan_backend_raw = pending_plan.get("requested_backend")
                    if plan_root_raw:
                        plan_root = Path(plan_root_raw)
                        if plan_root.is_dir() and not plan_root.is_symlink():
                            plan_active_str = (
                                str(plan_active_raw).strip()
                                if isinstance(plan_active_raw, str) and plan_active_raw.strip()
                                else None
                            )
                            if plan_active_str is None and not has_explicit_model_target and blk_active_raw:
                                plan_active_str = blk_active_raw

                            eff_resume_backend = eff_backend_override
                            if eff_resume_backend is None and not has_explicit_model_target:
                                if isinstance(plan_backend_raw, str) and plan_backend_raw.strip():
                                    eff_resume_backend = plan_backend_raw.strip()
                                elif blk_backend_raw:
                                    eff_resume_backend = blk_backend_raw

                            if plan_active_str is not None:
                                resume_sel = _legacy_upgrade.resolve_active_legacy_selection(
                                    plan_root,
                                    explicit_config=plan_active_str,
                                    backend=eff_resume_backend,
                                )
                            else:
                                resume_sel = _legacy_upgrade.resolve_active_legacy_selection(
                                    plan_root,
                                    backend=eff_resume_backend,
                                )
                            attempted_legacy_import = True
                            try:
                                auto_imp_res = _legacy_upgrade.import_legacy_repo(
                                    plan_root,
                                    paths,
                                    active_config=(
                                        resume_sel.path
                                        if resume_sel.path is not None
                                        else plan_active_str
                                    ),
                                    active_selection_status=resume_sel.status,
                                    requested_backend=eff_resume_backend,
                                    post_update=bool(pending_plan.get("post_update", False)),
                                )
                            except Exception as resume_exc:
                                resume_import_err = f"Failed to resume interrupted legacy migration plan: {resume_exc}"
                            resumed_from_plan = True
                            if auto_imp_res is not None and auto_imp_res.detected_legacy:
                                append_utf8_log(
                                    paths.launch_log_file,
                                    f"resumed legacy v1.2.x migration plan from {plan_root}: "
                                    f"linked={len(auto_imp_res.linked_models)} retired={len(auto_imp_res.detected_retired)} "
                                    f"warnings={len(auto_imp_res.missing_weight_warnings)}",
                                )
                        else:
                            # P1-2: Keep unresolved pending root A intact when unavailable/unmounted;
                            # NEVER fall through to fresh discovery of another legacy root B!
                            resumed_from_plan = True
                            if not force_lazy_standby and not has_explicit_model_target:
                                if allow_empty_start:
                                    force_lazy_standby = True
                                else:
                                    resume_import_err = (
                                        f"Pending legacy migration plan for source root {plan_root_raw!r} "
                                        "cannot be resumed because that directory is unavailable; "
                                        "keeping the pending plan intact instead of discovering another legacy root "
                                        "(remount the source root, pass --model <id> / --model-dir <DIR>, or use --allow-empty)."
                                    )
                if not resumed_from_plan:
                    if pre_blk is not None and not has_explicit_model_target and eff_backend_override is None:
                        # P1-1: Never run unconstrained fresh discovery over an active refusal; only
                        # re-evaluate the same refused root with the persisted backend/path constraints.
                        blk_root = Path(blk_root_raw) if blk_root_raw else None
                        if (
                            blk_root is not None
                            and blk_root.is_dir()
                            and not blk_root.is_symlink()
                            and (blk_active_raw or blk_backend_raw)
                        ):
                            blk_sel = _legacy_upgrade.resolve_active_legacy_selection(
                                blk_root,
                                explicit_config=(blk_active_raw or None),
                                backend=(blk_backend_raw or None),
                            )
                            attempted_legacy_import = True
                            try:
                                auto_imp_res = _legacy_upgrade.import_legacy_repo(
                                    blk_root,
                                    paths,
                                    active_config=(
                                        blk_sel.path
                                        if blk_sel.path is not None
                                        else (blk_active_raw or None)
                                    ),
                                    active_selection_status=blk_sel.status,
                                    requested_backend=(blk_backend_raw or None),
                                    post_update=False,
                                )
                            except Exception as blk_exc:
                                resume_import_err = f"Failed to re-evaluate blocked legacy selection: {blk_exc}"
                    elif not _legacy_upgrade.has_prior_v2_state(paths):
                        legacy_candidates: list[Path] = []
                        if repo_root is not None:
                            legacy_candidates.append(Path(repo_root))
                        else:
                            legacy_candidates.append(Path.cwd())
                            pkg_root = Path(__file__).resolve().parent.parent
                            if (pkg_root / "maya.py").is_file() and pkg_root != Path.cwd():
                                legacy_candidates.append(pkg_root)
                        for cand_root in legacy_candidates:
                            if _legacy_upgrade.discover_legacy_configs(cand_root):
                                first_sel = _legacy_upgrade.resolve_active_legacy_selection(
                                    cand_root,
                                    backend=eff_backend_override,
                                )
                                attempted_legacy_import = True
                                try:
                                    auto_imp_res = _legacy_upgrade.import_legacy_repo(
                                        cand_root,
                                        paths,
                                        active_config=first_sel.path,
                                        active_selection_status=first_sel.status,
                                        requested_backend=eff_backend_override,
                                        post_update=False,
                                    )
                                except Exception as first_exc:
                                    resume_import_err = (
                                        f"Failed to import legacy v1.2.x configuration from {cand_root}: {first_exc}"
                                    )
                                if auto_imp_res is not None and auto_imp_res.detected_legacy:
                                    append_utf8_log(
                                        paths.launch_log_file,
                                        f"auto-imported legacy v1.2.x repo from {cand_root}: "
                                        f"linked={len(auto_imp_res.linked_models)} retired={len(auto_imp_res.detected_retired)} "
                                        f"warnings={len(auto_imp_res.missing_weight_warnings)}",
                                    )
                                break
        except Exception as exc:
            if attempted_legacy_import:
                resume_import_err = f"Failed during legacy v1.2.x auto-import: {exc}"
            else:
                append_utf8_log(paths.launch_log_file, f"legacy auto-import skipped: {exc}")

        if resume_import_err is not None:
            append_utf8_log(paths.launch_log_file, resume_import_err)
            return LaunchOutcome(
                ok=False,
                action="error",
                host=bind_host,
                port=effective_port,
                log_file=paths.launch_log_file,
                error=resume_import_err,
            )

        if auto_imp_res is not None and not force_lazy_standby and not has_explicit_model_target:
            if auto_imp_res.active_is_retired:
                if allow_empty_start:
                    force_lazy_standby = True
                else:
                    ret_name = auto_imp_res.active_retired_name or auto_imp_res.active_retired_id or "active model"
                    err_msg = (
                        f"Active legacy model {ret_name!r} is retired in MayaEngine v2.0.0; "
                        "refusing to silently launch a different model family "
                        "(pass --model <id> to select another linked model, --allow-empty for standby UI, "
                        "or roll back to v1.2.48)."
                    )
                    append_utf8_log(paths.launch_log_file, err_msg)
                    return LaunchOutcome(
                        ok=False,
                        action="error",
                        host=bind_host,
                        port=effective_port,
                        log_file=paths.launch_log_file,
                        error=err_msg,
                    )
            elif getattr(auto_imp_res, "no_matching_backend", False):
                refused_be_label = (
                    eff_backend_override
                    or getattr(auto_imp_res, "requested_backend", None)
                    or (pre_blk.get("backend") if isinstance(pre_blk, Mapping) else None)
                    or "requested"
                )
                err_msg = (
                    f"No legacy v1.2.x config matched requested backend {refused_be_label!r}; "
                    "refusing to silently launch a preset configured for another backend."
                )
                append_utf8_log(paths.launch_log_file, err_msg)
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    host=bind_host,
                    port=effective_port,
                    log_file=paths.launch_log_file,
                    error=err_msg,
                )
            elif auto_imp_res.active_config_failed:
                if allow_empty_start:
                    force_lazy_standby = True
                else:
                    err_msg = (
                        "Active legacy configuration could not be linked; refusing to silently fall back "
                        "to another managed model (repair the config, pass --model <id>, or use --allow-empty)."
                    )
                    append_utf8_log(paths.launch_log_file, err_msg)
                    return LaunchOutcome(
                        ok=False,
                        action="error",
                        host=bind_host,
                        port=effective_port,
                        log_file=paths.launch_log_file,
                        error=err_msg,
                    )
            elif auto_imp_res.active_config_file:
                config_file = auto_imp_res.active_config_file
        elif not force_lazy_standby and not has_explicit_model_target:
            # P1-1: Honor persisted blocked_selection.json on subsequent ordinary launches so a previous
            # retired/failed/no-matching-backend refusal NEVER silently falls through to an older preset!
            from . import legacy_upgrade as _lu_chk_blk

            persisted_blk = _lu_chk_blk.read_blocked_selection(paths)
            if persisted_blk is not None:
                blk_reason = str(persisted_blk.get("reason") or "")
                blk_msg = str(
                    persisted_blk.get("message")
                    or (
                        "Active legacy selection was previously refused; refusing to silently fall back "
                        "to another managed model (pass --model <id>, run 'maya setup', or use --allow-empty)."
                    )
                )
                if blk_reason in ("active_retired", "active_config_failed") and allow_empty_start:
                    force_lazy_standby = True
                else:
                    append_utf8_log(paths.launch_log_file, blk_msg)
                    return LaunchOutcome(
                        ok=False,
                        action="error",
                        host=bind_host,
                        port=effective_port,
                        log_file=paths.launch_log_file,
                        error=blk_msg,
                    )

        # 3. Verify active installation; fail cleanly if active_release.json is corrupt (preserving it untouched, P0-2),
        #    and trigger first-run bootstrap only if genuinely absent, --from supplied, or requested model/dir/quant differs.
        if from_bundle is None:
            act_rel_err = _inspect_active_release_error(paths, production=production)
            if act_rel_err is not None:
                err_msg = (
                    f"Active installation record is unreadable or corrupt ({act_rel_err}); "
                    "existing file preserved untouched. Inspect or repair active_release.json before retrying."
                )
                append_utf8_log(paths.launch_log_file, err_msg)
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    host=bind_host,
                    port=effective_port,
                    log_file=paths.launch_log_file,
                    error=err_msg,
                )
        verified = None if from_bundle is not None else verify_active_installation(paths, probe_binary=probe_binary, production=production)
        saved_cfg_name, _saved_cfg_doc, saved_sel_status = _load_saved_model_selection(
            paths,
            requested_model_id=model_id,
            requested_model_dir=model_dir,
            requested_quant_id=quant_id,
            requested_config_file=config_file,
        )
        if not force_wizard and verified is not None and saved_sel_status == "blocked" and model_dir is None and from_bundle is None and not allow_empty_start:
            from . import legacy_upgrade as _lu_sel_blk

            blk_s = _lu_sel_blk.read_blocked_selection(paths)
            err_msg = (
                str(blk_s.get("message"))
                if isinstance(blk_s, Mapping) and blk_s.get("message")
                else (
                    "Active legacy selection is blocked; pass --model <id>, run 'maya setup', "
                    "or use --allow-empty for standby UI."
                )
            )
            append_utf8_log(paths.launch_log_file, err_msg)
            return LaunchOutcome(
                ok=False,
                action="error",
                version=verified.version,
                core_binary=verified.core_binary,
                log_file=paths.launch_log_file,
                error=err_msg,
            )
        if not force_wizard and verified is not None and saved_sel_status == "broken" and model_dir is None and from_bundle is None and not allow_empty_start:
            err_msg = (
                "Saved model selection is corrupt or failed shard/revision verification "
                "(repair with 'maya setup --model-dir <DIR>' or pass --allow-empty to start without a model)."
            )
            append_utf8_log(paths.launch_log_file, err_msg)
            return LaunchOutcome(
                ok=False,
                action="error",
                version=verified.version,
                core_binary=verified.core_binary,
                log_file=paths.launch_log_file,
                error=err_msg,
            )
        need_model_bootstrap = bool(
            verified is not None
            and saved_cfg_name is None
            and (model_dir is not None or model_id is not None or quant_id is not None)
        )
        if force_wizard or download_weights or verified is None or need_model_bootstrap:
            append_utf8_log(paths.launch_log_file, "starting bootstrap (missing installation or requested model selection)")
            b_opts = BootstrapOptions(
                data_dir=paths.data_dir,
                paths=paths,
                index_url=index_url,
                from_bundle=from_bundle,
                model_dir=model_dir,
                model_id=model_id,
                quant_id=quant_id,
                backend=eff_backend_override,
                allow_cpu=allow_cpu,
                public_key=_read_key_arg(public_key) if public_key else get_trusted_public_keys(),
                expected_repo=CANONICAL_REPO_SLUG,
                production=production,
                allow_loopback_urls=allow_loopback_urls,
                probe_binary=probe_binary,
                discover_official_if_unset=(from_bundle is None and not index_url),
                defer_selection_until_loaded=True,
                download_weights=download_weights,
                gpus=tuple(gpus) if gpus else None,
                context_tokens=(model_settings or {}).get("ctx_max"),
                model_settings=model_settings or {},
                tokenizer_path=Path(tokenizer_path) if tokenizer_path else None,
            )
            try:
                bres: BootstrapResult = run_wizard(b_opts, headless=headless, translator=eff_translator)
            except (InstallError, _cfg_store.ConfigStoreError, _reg.RegistryError, OSError, ValueError, RuntimeError) as exc:
                err_msg = f"First-run setup failed: {exc}"
                append_utf8_log(paths.launch_log_file, err_msg)
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    log_file=paths.launch_log_file,
                    error=err_msg,
                )
            if not bres.ok:
                err_msg = bres.error or "First-run setup did not complete."
                if bres.recovery_hint:
                    err_msg = f"{err_msg} {bres.recovery_hint}"
                append_utf8_log(paths.launch_log_file, f"bootstrap failed: {err_msg}")
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    log_file=paths.launch_log_file,
                    error=err_msg,
                )
            pending_selection = bres.pending_selection
            post_act_err = _inspect_active_release_error(paths, production=production)
            if post_act_err is not None:
                err_msg = f"Installation completed, but active installation record is invalid: {post_act_err}"
                append_utf8_log(paths.launch_log_file, err_msg)
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    log_file=paths.launch_log_file,
                    error=err_msg,
                )
            verified = verify_active_installation(paths, probe_binary=probe_binary, production=production)
            if verified is None:
                err_msg = "Installation completed, but active core binary verification failed."
                append_utf8_log(paths.launch_log_file, err_msg)
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    log_file=paths.launch_log_file,
                    error=err_msg,
                )

        # R6-1: Validate explicit launch backend override against verified active packs before starting server!
        if eff_backend_override is not None:
            live_be_err = _validate_backend_override_against_packs(
                eff_backend_override,
                verified.packs,
                production=production,
            )
            if live_be_err is not None:
                append_utf8_log(paths.launch_log_file, f"backend override rejected: {live_be_err}")
                return LaunchOutcome(
                    ok=False,
                    action="error",
                    host=host,
                    port=effective_port,
                    version=verified.version,
                    core_binary=verified.core_binary,
                    log_file=paths.launch_log_file,
                    error=live_be_err,
                )

        # 4. Resolve loopback port with automatic busy-port recovery using the ONCE-resolved effective_port (R3-12).
        try:
            chosen_port = find_available_port(host, effective_port, strict=strict_port)
        except (ValueError, RuntimeError) as exc:
            append_utf8_log(paths.launch_log_file, f"port selection failed: {exc}")
            return LaunchOutcome(
                ok=False,
                action="error",
                version=verified.version,
                core_binary=verified.core_binary,
                log_file=paths.launch_log_file,
                error=str(exc),
            )

        url = _format_loopback_url(host, chosen_port)
        if chosen_port != effective_port:
            append_utf8_log(
                paths.launch_log_file,
                f"port {effective_port} occupied by unrelated process; recovered onto {chosen_port}",
            )

        # 5. Start the verified runtime service and record verified instance state.
        if server_starter is not None:
            import inspect as _inspect

            starter_base_mcp: Optional[_cfg_store.MCPConfig] = None
            post_cfg_name, _post_cfg_doc, _post_sel_status = _load_saved_model_selection(
                paths,
                requested_model_id=model_id,
                requested_model_dir=model_dir,
                requested_quant_id=quant_id,
                requested_config_file=config_file,
                pending_selection=pending_selection,
            )
            if post_cfg_name:
                post_cfg_path = paths.managed_configs_dir / post_cfg_name
                if post_cfg_path.is_file() and not post_cfg_path.is_symlink():
                    try:
                        starter_base_mcp = _cfg_store.extract_mcp_config_from_raw_config_file(post_cfg_path)
                    except _cfg_store.MCPConfigError as exc:
                        return LaunchOutcome(
                            ok=False,
                            action="error",
                            host=host,
                            port=chosen_port,
                            version=verified.version,
                            core_binary=verified.core_binary,
                            log_file=paths.launch_log_file,
                            error=f"Invalid MCP configuration in {post_cfg_name}: {exc}",
                        )
            starter_mcp_cfg = (
                _cfg_store.merge_mcp_configs(starter_base_mcp, validated_mcp_cfg)
                if (starter_base_mcp is not None or validated_mcp_cfg is not None)
                else None
            )

            ss_params = _inspect.signature(server_starter).parameters
            ss_has_varkw = any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in ss_params.values())
            ss_kwargs: Dict[str, Any] = {}
            if starter_mcp_cfg is not None and ("mcp_config" in ss_params or ss_has_varkw):
                ss_kwargs["mcp_config"] = starter_mcp_cfg
            if eff_backend_override is not None:
                if "backend" in ss_params or ss_has_varkw:
                    ss_kwargs["backend"] = eff_backend_override
                if "allow_cpu" in ss_params or ss_has_varkw:
                    ss_kwargs["allow_cpu"] = allow_cpu
            if "ready_timeout" in ss_params or ss_has_varkw:
                ss_kwargs["ready_timeout"] = float(ready_timeout)
            child_pid, final_url = server_starter(
                verified, paths, bind_host, chosen_port, lock.token, **ss_kwargs
            )
            # R3-2: Do NOT clear operational retry warnings on starter return without verified model health!
            lock.write_state(
                host=_probe_host_for_bind_host(bind_host),
                port=chosen_port,
                version=verified.version,
                release_key=verified.release_key,
                pid=child_pid,
                bind_host=bind_host,
                active_config_file=post_cfg_name,
            )
            lock_handed_off = True
            if open_browser:
                try:
                    browser_opener(final_url)
                except Exception:
                    pass
            return LaunchOutcome(
                ok=True,
                action="launched",
                url=final_url,
                host=host,
                port=chosen_port,
                version=verified.version,
                core_binary=verified.core_binary,
                pid=child_pid,
                ui_ready=True,
                model_loaded=False,
                log_file=paths.launch_log_file,
            )

        # Real default server startup: bind and own MayaHTTPServer on the requested bind host (loopback/wildcard),
        # probing health on private loopback and holding lock until exit.
        try:
            srv, srv_thread, engine, bound_port, final_url, health = _start_real_http_controller(
                verified,
                paths,
                bind_host,
                chosen_port,
                lock.token,
                lock=lock,
                block=block,
                production=production,
                allow_empty_start=allow_empty_start,
                requested_model_id=model_id,
                requested_model_dir=model_dir,
                requested_quant_id=quant_id,
                requested_config_file=config_file,
                explicit_target_override=has_explicit_model_target,
                pending_selection=pending_selection,
                backend_override=eff_backend_override,
                gpus_override=gpus,
                **({"model_settings": model_settings} if model_settings else {}),
                **({"tokenizer_path": tokenizer_path} if tokenizer_path else {}),
                allow_cpu=allow_cpu,
                mcp_config=validated_mcp_cfg,
                api_key=api_key,
                force_lazy_standby=force_lazy_standby,
                ready_timeout=float(ready_timeout),
                **({"terminal": terminal} if terminal is not None else {}),
            )
        except _cfg_store.MCPConfigError as exc:
            return LaunchOutcome(
                ok=False,
                action="error",
                host=bind_host,
                port=chosen_port,
                version=verified.version,
                core_binary=verified.core_binary,
                log_file=paths.launch_log_file,
                error=f"Invalid --mcp-config: {exc}",
            )
        except (InstallError, _cfg_store.ConfigStoreError, _reg.RegistryError, _serve_mod.EngineError,
                RuntimeError, TimeoutError, OSError, ValueError) as exc:
            append_utf8_log(paths.launch_log_file, f"engine/controller startup failed: {exc}")
            return LaunchOutcome(
                ok=False,
                action="error",
                host=bind_host,
                port=chosen_port,
                version=verified.version,
                core_binary=verified.core_binary,
                log_file=paths.launch_log_file,
                error=str(exc),
            )
        append_utf8_log(
            paths.launch_log_file,
            f"active release {verified.version} serving on {final_url} (ui_ready={health.get('ui_ready') is True}, model_loaded={health.get('model_loaded') is True})",
        )
        if open_browser:
            try:
                browser_opener(final_url)
            except Exception:
                pass
        if on_server_ready is not None:
            try:
                on_server_ready(srv, final_url, lock)
            finally:
                try:
                    srv.shutdown()
                    srv.server_close()
                except Exception:
                    pass
                if srv_thread.is_alive():
                    srv_thread.join(timeout=3.0)
                cur_eng = getattr(srv, "engine", None)
                if cur_eng is not None and cur_eng is not engine:
                    try:
                        cur_eng.close()
                    except Exception:
                        pass
                try:
                    engine.close()
                except Exception:
                    pass
                lock.release()
        elif block:
            try:
                while srv_thread.is_alive():
                    srv_thread.join(timeout=0.25)
            except KeyboardInterrupt:
                pass
            finally:
                try:
                    srv.shutdown()
                    srv.server_close()
                except Exception:
                    pass
                if srv_thread.is_alive():
                    srv_thread.join(timeout=3.0)
                cur_eng = getattr(srv, "engine", None)
                if cur_eng is not None and cur_eng is not engine:
                    try:
                        cur_eng.close()
                    except Exception:
                        pass
                try:
                    engine.close()
                except Exception:
                    pass
                lock.release()
        else:
            # Non-blocking ownership: attach thread/engine/lock cleanup to server_close so owning server cleans up completely.
            orig_close = srv.server_close

            def _close_with_lock() -> None:
                try:
                    orig_close()
                finally:
                    if srv_thread.is_alive():
                        srv_thread.join(timeout=3.0)
                    cur_eng = getattr(srv, "engine", None)
                    if cur_eng is not None and cur_eng is not engine:
                        try:
                            cur_eng.close()
                        except Exception:
                            pass
                    try:
                        engine.close()
                    except Exception:
                        pass
                    lock.release()

            srv.server_close = _close_with_lock  # type: ignore[method-assign]
            lock_handed_off = True
        return LaunchOutcome(
            ok=True,
            action="launched",
            url=final_url,
            host=host,
            port=bound_port,
            version=verified.version,
            core_binary=verified.core_binary,
            pid=os.getpid(),
            ui_ready=(health.get("ui_ready") is True),
            model_loaded=(health.get("model_loaded") is True),
            log_file=paths.launch_log_file,
        )
    finally:
        if not lock_handed_off:
            lock.release()


def _build_launch_arg_parser(*, translator: Optional[Any] = None, for_wizard: bool = False) -> argparse.ArgumentParser:
    lang_help = translator.t("setup.langHelp") if translator is not None else "Language for setup and installation messages"
    ap = argparse.ArgumentParser(
        prog="maya wizard" if for_wizard else "maya launch",
        description="Launch MayaEngine from any folder using the verified per-user installation.",
        allow_abbrev=False,
    )
    ap.add_argument("--data-dir", default=None, help="Override per-user MayaEngine data directory")
    ap.add_argument("--lang", default=None, help=lang_help)
    from .cli import _add_setup_options

    _add_setup_options(ap)
    ap.add_argument("--strict-port", action="store_true", help="Fail instead of picking another port when busy")
    ap.add_argument("--allow-empty", action="store_true", help="Allow starting UI without a verified selected model")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--headless", action="store_true", help="Run without setup prompts")
    modes.add_argument("--gui", action="store_true", help="Open the graphical setup wizard")
    modes.add_argument("--plain", action="store_true", help="Use plain terminal prompts")
    ap.add_argument("--dry-run", action="store_true", help="Verify installation and port without starting server")
    ap.add_argument("--from", dest="from_bundle", default=None, help="Install offline bundle .zip on first run")
    ap.add_argument("--index", dest="index_url", default=None, help="Signed release index URL for first-run setup")
    ap.add_argument("--model-dir", "--import-model", default=None, help="Optional local GGUF file or model directory to import")
    ap.add_argument("--model", dest="model_id", default=None, help="Optional model ID from the 6-model catalog")
    ap.add_argument("--quant", dest="quant_id", default=None, help="Optional quantisation ID to require")
    ap.add_argument("--backend", default=None, help="Optional backend override (use --cpu for explicit CPU opt-in)")
    ap.add_argument("--cpu", action="store_true", help="Explicitly opt into CPU execution backend")
    if for_wizard:
        ap.add_argument("--core-version", default=None, help="Optional core release version selector")
        ap.add_argument("--pack", action="append", default=None, help="Specific backend pack ID(s) to install")
        ap.add_argument("--module", action="append", default=None, help="Specific external module ID(s) or module@version pins")
    ap.add_argument("--public-key", default=None, help="Optional Ed25519 public key override (hex/file)")
    ap.add_argument("--allow-dry-run-index", action="store_true", help="Allow dry-run channel indexes (testing only)")
    ap.add_argument("--allow-loopback", action="store_true", help="Allow loopback HTTP test servers (testing only)")
    ap.add_argument("--no-probe", action="store_true", help="Skip native binary --packs probe (testing only)")
    ap.add_argument("--mcp-config", default=None, help="Path to local MCP servers JSON configuration file")
    ap.add_argument("--ready-timeout", type=float, default=600.0, help="Engine READY stall timeout in seconds")
    ap.add_argument("--json", action="store_true", dest="json_out", help="Print machine-readable JSON outcome")
    return ap


def get_launch_cli_flags() -> List[str]:
    """Return sorted long CLI flags accepted specifically by ``maya launch`` (L5)."""
    flags: set[str] = set()
    for action in _build_launch_arg_parser()._actions:
        for opt in action.option_strings:
            if opt.startswith("--"):
                flags.add(opt)
    return sorted(flags)


def _parse_launch_args(
    args: Sequence[str],
    *,
    data_dir: Optional[Path] = None,
    for_wizard: bool = False,
) -> argparse.Namespace:
    from . import cli as _cli
    from .i18n import SUPPORTED_LOCALES, get_translator, preparse_lang_arg

    pre_lang, bad_lang = preparse_lang_arg(list(args))
    if bad_lang is not None:
        tr_err = get_translator(data_dir=data_dir)
        raise ValueError(tr_err.t("setup.badLanguage", languages=", ".join(SUPPORTED_LOCALES)))
    tr = get_translator(cli=pre_lang, data_dir=data_dir)

    ap = _build_launch_arg_parser(translator=tr, for_wizard=for_wizard)
    # 1A: Extract --mcp-config once via shared strict validator before argparse so repeats/URLs/stdin/UNC fail closed!
    mcp_path, rest_args = _cli.extract_mcp_config_arg(list(args))
    ns = ap.parse_args(rest_args)
    ns.mcp_config = str(mcp_path) if mcp_path is not None else None
    ns.lang = pre_lang
    return ns


def _print_top_help() -> None:
    from .cli import setup_help

    print(
        "usage: maya [command] [options]\n"
        "\n"
        "MayaEngine v2.0.3 installed launcher & CLI\n"
        "\n"
        "commands:\n"
        "  launch               Start verified MayaEngine installation (default when no command given)\n"
        "  wizard, --setup      Review model and installation choices\n"
        "  --plain, --headless  Use plain prompts or run without prompts\n"
        "  --gui                Open the graphical setup wizard\n"
        "  serve                Start HTTP/1.1 API + Web UI server\n"
        "  install              Install signed release set, core, pack, or module\n"
        "  update               Upgrade active release or --rollback\n"
        "  bundle               Create an offline signed bundle .zip\n"
        "  setup --from <zip>   Install offline from a signed bundle .zip\n"
        "  paths                Print resolved OS-standard per-user paths as JSON\n"
        "  --version            Print version and exit\n"
        "  -h, --help           Show this help message and exit\n\n"
        "setup and launch " + setup_help()
    )


def _guard_dev_overrides(ns: argparse.Namespace, *, paths: Optional[MayaPaths] = None) -> Optional[str]:
    """Separate developer trust/probe/loopback overrides from the canonical live user data root (P0-07)."""
    has_dev_flags = bool(ns.public_key or ns.allow_dry_run_index or ns.allow_loopback or ns.no_probe)
    eff_data_dir = ns.data_dir if ns.data_dir else (str(paths.data_dir) if paths is not None else None)
    return guard_isolated_dev_root(data_dir=eff_data_dir, has_dev_overrides=has_dev_flags)


def parse_cli_data_dir(args: Sequence[str]) -> Tuple[Optional[str], List[str]]:
    """Parse --data-dir using ONE strict grammar validating ALL three global path operands in original order (A18).

    - Splits ONCE at ``--`` before consuming any option values.
    - Validates ``--data-dir``, ``--core-bin``, and ``--bench-export`` in their exact original token order
      BEFORE stripping or moving ``--data-dir`` so ``maya serve --bench-export --data-dir A result.json``
      and ``maya serve --core-bin --data-dir A foo`` fail cleanly before touching any destination file.
    - Recognizes ONLY exact ``--data-dir <path>`` and ``--data-dir=<path>``.
    - Rejects empty or missing path operands and switch-like separated operands (retaining ``--opt=<path>``).
    - Rejects abbreviated ``--data-*`` spellings before ``--``.
    """
    tokens = [str(t) for t in args]
    if "--" in tokens:
        sep_idx = tokens.index("--")
        opt_tokens = tokens[:sep_idx]
        tail_tokens = tokens[sep_idx:]
    else:
        opt_tokens = tokens
        tail_tokens = []

    def _consume_path_operand(opt_name: str, idx: int) -> str:
        if idx + 1 >= len(opt_tokens):
            raise ValueError(f"{opt_name} requires a non-empty path")
        val = opt_tokens[idx + 1]
        if not val.strip() or val.startswith("-"):
            raise ValueError(
                f"{opt_name} requires a path value (got {val!r}; use {opt_name}=<path> for names starting with '-')"
            )
        return val.strip()

    found: Optional[str] = None
    rest: List[str] = []
    i = 0
    while i < len(opt_tokens):
        tok = opt_tokens[i]
        if tok == "--data-dir":
            val = _consume_path_operand("--data-dir", i)
            found = os.path.abspath(os.path.expanduser(val))
            i += 2
            continue
        if tok.startswith("--data-dir="):
            val = tok.split("=", 1)[1]
            if not val.strip():
                raise ValueError("--data-dir requires a non-empty path")
            found = os.path.abspath(os.path.expanduser(val.strip()))
            i += 1
            continue
        opt_head = tok.split("=", 1)[0]
        if opt_head.startswith("--data-") and "--data-dir".startswith(opt_head) and opt_head != "--data-dir":
            raise ValueError(f"abbreviated option {opt_head!r} is not allowed; use exact '--data-dir'")
        if tok in ("--core-bin", "--bench-export"):
            _consume_path_operand(tok, i)
            rest.append(tok)
            rest.append(opt_tokens[i + 1])
            i += 2
            continue
        if tok.startswith("--core-bin=") or tok.startswith("--bench-export="):
            opt_n, val = tok.split("=", 1)
            if not val.strip():
                raise ValueError(f"{opt_n} requires a non-empty path")
            rest.append(tok)
            i += 1
            continue
        rest.append(tok)
        i += 1
    rest.extend(tail_tokens)
    return found, rest


def _extract_cli_data_dir(args: Sequence[str]) -> Optional[str]:
    """Resolve BOTH '--data-dir <path>' and '--data-dir=<path>' from CLI argv (stopping at '--', rejecting empty/abbreviated, A18)."""
    found, _ = parse_cli_data_dir(args)
    return found


def _terminal_launch_options(
    ns,
    translator,
    *,
    model_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    opts = dict(host=ns.host, port=ns.port, strict_port=ns.strict_port, open_browser=not ns.no_browser, api_key=ns.api_key,
                mcp_config_path=ns.mcp_config, ready_timeout=ns.ready_timeout, lang=ns.lang, translator=translator)
    if getattr(ns, "tokenizer", None):
        opts["tokenizer_path"] = ns.tokenizer
    if model_dir is not None:
        opts["model_dir"] = model_dir
    return opts


def main(argv: Optional[Sequence[str]] = None, *, paths: Optional[MayaPaths] = None) -> int:
    """Console entry point for installed ``maya`` command (resolves CLI > env > default data root ONCE, A18 / P0-01)."""
    ensure_safe_utf8_runtime()
    raw = list(sys.argv[1:] if argv is None else argv)
    try:
        cli_data_dir, clean_raw = parse_cli_data_dir(raw)
    except ValueError as exc:
        print(f"maya: error: {exc}", file=sys.stderr)
        return 2
    eff_paths = resolve_paths(data_dir=cli_data_dir) if cli_data_dir is not None else (paths or resolve_paths())

    from . import cli as _cli, tui_setup

    options = clean_raw[:clean_raw.index("--")] if "--" in clean_raw else clean_raw
    if options and options[0].startswith("-") and "--setup" in options:
        clean_raw.remove("--setup")
        clean_raw.insert(0, "setup")

    if clean_raw and clean_raw[0] in ("-h", "--help"):
        _print_top_help()
        return 0
    if clean_raw and clean_raw[0] == "--version":
        print("MayaEngine 2.0.3")
        return 0
    if clean_raw and clean_raw[0] == "paths":
        paths_tail = clean_raw[1:]
        paths_opts = paths_tail[: paths_tail.index("--")] if "--" in paths_tail else paths_tail
        ap = argparse.ArgumentParser(prog="maya paths", allow_abbrev=False)
        ap.add_argument("--data-dir", default=None)
        ns = ap.parse_args(paths_opts)
        if ns.data_dir is not None and not str(ns.data_dir).strip():
            print("maya paths: error: --data-dir requires a non-empty path", file=sys.stderr)
            return 2
        print(json.dumps(eff_paths.to_dict(), indent=2, sort_keys=True))
        return 0

    if not clean_raw or clean_raw[0] == "launch" or clean_raw[0].startswith("-"):
        from .i18n import get_translator

        launch_args = clean_raw[1:] if (clean_raw and clean_raw[0] == "launch") else clean_raw
        try:
            ns = _parse_launch_args(launch_args, data_dir=eff_paths.data_dir)
            eff_paths = _cli._setup_preferences(ns, eff_paths)
        except SystemExit as exc:
            return int(exc.code or 0)
        except (ValueError, _cs.ConfigStoreError) as exc:
            print(f"maya launch: error: {exc}", file=sys.stderr)
            return 2
        dev_err = _guard_dev_overrides(ns, paths=eff_paths if (cli_data_dir is not None or paths is not None) else None)
        if dev_err:
            print(f"maya launch: error: {dev_err}", file=sys.stderr)
            return 2
        if ns.check and not ns.dry_run:
            return _cli._check_pc(eff_paths)
        allow_cpu_launch = bool(getattr(ns, "cpu", False))
        eff_backend_launch, be_launch_err = _normalize_and_validate_backend_override(
            getattr(ns, "backend", None), allow_cpu_launch
        )
        if be_launch_err:
            print(f"maya launch: error: {be_launch_err}", file=sys.stderr)
            return 2
        tr_launch = get_translator(cli=getattr(ns, "lang", None), data_dir=eff_paths.data_dir)
        eff_model_id, eff_model_dir = _resolve_model_arg_as_path(
            ns.model_id,
            Path(ns.model_dir) if ns.model_dir else None,
        )
        eff_tokenizer_path = Path(ns.tokenizer) if getattr(ns, "tokenizer", None) else None
        if not (ns.gui or ns.headless or ns.yes or ns.dry_run or ns.json_out or ns.allow_empty) and tui_setup.interactive():
            opts = BootstrapOptions(
                paths=eff_paths, data_dir=eff_paths.data_dir, model_id=eff_model_id, quant_id=ns.quant_id,
                gpus=ns.gpus, context_tokens=ns.context_tokens, model_settings=ns.model_settings,
                tokenizer_path=eff_tokenizer_path,
                download_weights=ns.download_model,
                model_dir=eff_model_dir,
                from_bundle=Path(ns.from_bundle) if ns.from_bundle else None, index_url=ns.index_url,
                public_key=_read_key_arg(ns.public_key) if ns.public_key else get_trusted_public_keys(),
                backend=eff_backend_launch, allow_cpu=allow_cpu_launch, production=not ns.allow_dry_run_index,
                probe_binary=not ns.no_probe, allow_loopback_urls=ns.allow_loopback,
            )
            # Only choose the screen here. run_launch verifies the release and
            # weights on its worker, so multi-GB hashes never block Textual startup.
            configured = (
                not (opts.from_bundle or opts.index_url or opts.download_weights)
                and _has_matching_saved_config_fast(eff_paths, model_id=opts.model_id, model_dir=opts.model_dir)
            )
            return tui_setup.run_setup(
                opts,
                plain=ns.plain,
                configured=configured,
                launch_options=_terminal_launch_options(ns, tr_launch, model_dir=(eff_model_dir if configured else None)),
            )
        try:
            outcome = run_launch(
                paths=eff_paths,
                host=ns.host,
                port=ns.port,
                strict_port=ns.strict_port,
                open_browser=not ns.no_browser,
                headless=not ns.gui,
                force_wizard=ns.gui,
                api_key=ns.api_key,
                download_weights=ns.download_model,
                gpus=ns.gpus,
                model_settings={**ns.model_settings, **({"ctx_max": ns.context_tokens} if ns.context_tokens else {})},
                tokenizer_path=getattr(ns, "tokenizer", None),
                dry_run=ns.dry_run,
                from_bundle=Path(ns.from_bundle) if ns.from_bundle else None,
                index_url=ns.index_url,
                model_dir=eff_model_dir,
                model_id=eff_model_id,
                quant_id=getattr(ns, "quant_id", None),
                backend=eff_backend_launch,
                allow_cpu=allow_cpu_launch,
                public_key=ns.public_key,
                production=not ns.allow_dry_run_index,
                allow_loopback_urls=ns.allow_loopback,
                probe_binary=not ns.no_probe,
                allow_empty_start=bool(getattr(ns, "allow_empty", False)),
                mcp_config_path=getattr(ns, "mcp_config", None),
                ready_timeout=float(getattr(ns, "ready_timeout", 600.0)),
                lang=getattr(ns, "lang", None),
                translator=tr_launch,
            )
        except (InstallError, _cs.ConfigStoreError, OSError, ValueError, RuntimeError) as exc:
            outcome = LaunchOutcome(
                ok=False,
                action="error",
                host=ns.host,
                port=int(ns.port) if ns.port is not None else DEFAULT_PORT,
                log_file=eff_paths.launch_log_file,
                error=str(exc),
            )
        if ns.json_out:
            print(json.dumps(outcome.to_dict(), indent=2, sort_keys=True))
        elif outcome.ok:
            print(f"MayaEngine {outcome.version or ''} ({outcome.action}): {outcome.url}")
        else:
            print(f"maya launch: error: {outcome.error}", file=sys.stderr)
            if outcome.log_file:
                print(f"maya launch: log: {outcome.log_file}", file=sys.stderr)
        if not outcome.ok and outcome.error and outcome.error.startswith("Invalid --mcp-config:"):
            return 2
        return 0 if outcome.ok else 1

    if clean_raw[0] == "wizard":
        try:
            ns = _parse_launch_args(clean_raw[1:], data_dir=eff_paths.data_dir, for_wizard=True)
            eff_paths = _cli._setup_preferences(ns, eff_paths)
        except SystemExit as exc:
            return int(exc.code or 0)
        except (ValueError, _cs.ConfigStoreError) as exc:
            print(f"maya wizard: error: {exc}", file=sys.stderr)
            return 2
        dev_err = _guard_dev_overrides(ns, paths=eff_paths if (cli_data_dir is not None or paths is not None) else None)
        if dev_err:
            print(f"maya wizard: error: {dev_err}", file=sys.stderr)
            return 2
        if ns.check and not ns.dry_run:
            return _cli._check_pc(eff_paths)
        allow_cpu_wiz = bool(getattr(ns, "cpu", False))
        eff_backend_wiz, be_wiz_err = _normalize_and_validate_backend_override(
            getattr(ns, "backend", None), allow_cpu_wiz
        )
        if be_wiz_err:
            print(f"maya wizard: error: {be_wiz_err}", file=sys.stderr)
            return 2
        from .i18n import get_translator

        tr = get_translator(cli=getattr(ns, "lang", None), data_dir=eff_paths.data_dir)
        b_opts = BootstrapOptions(
            data_dir=eff_paths.data_dir,
            paths=eff_paths,
            index_url=ns.index_url,
            from_bundle=Path(ns.from_bundle) if ns.from_bundle else None,
            model_dir=Path(ns.model_dir) if ns.model_dir else None,
            model_id=ns.model_id,
            quant_id=getattr(ns, "quant_id", None),
            packs=tuple(ns.pack) if getattr(ns, "pack", None) else None,
            modules=tuple(ns.module) if getattr(ns, "module", None) else None,
            version=getattr(ns, "core_version", None),
            backend=eff_backend_wiz,
            gpus=ns.gpus, context_tokens=ns.context_tokens, model_settings=ns.model_settings,
            tokenizer_path=Path(ns.tokenizer) if getattr(ns, "tokenizer", None) else None,
            download_weights=ns.download_model,
            allow_cpu=allow_cpu_wiz,
            public_key=_read_key_arg(ns.public_key) if ns.public_key else get_trusted_public_keys(),
            production=not ns.allow_dry_run_index,
            allow_loopback_urls=ns.allow_loopback,
            probe_binary=not ns.no_probe,
            discover_official_if_unset=(ns.from_bundle is None and not ns.index_url),
            dry_run=bool(ns.dry_run),
        )
        if not (ns.gui or ns.headless or ns.yes or ns.dry_run or ns.json_out) and tui_setup.interactive():
            return tui_setup.run_setup(b_opts, plain=ns.plain, launch_options=_terminal_launch_options(ns, tr))
        try:
            res = run_wizard(b_opts, headless=(not ns.gui or ns.dry_run), translator=tr)
        except (InstallError, _cs.ConfigStoreError, OSError, ValueError, RuntimeError) as exc:
            res = BootstrapResult(ok=False, mode="headless", error=str(exc))
        if ns.json_out:
            print(json.dumps({"ok": res.ok, "mode": res.mode, "version": res.active_version, "error": res.error}, indent=2))
        elif not res.ok:
            print(f"maya wizard: {res.error}", file=sys.stderr)
        return 0 if res.ok else 1

    # Delegate remaining CLI subcommands passing the ONCE-resolved MayaPaths with pre-'--' --data-dir stripped (A18 / P0-01).
    from . import cli as _cli

    return _cli.main(clean_raw, paths=eff_paths)


def gui_main(argv: Optional[Sequence[str]] = None) -> int:
    """Non-console GUI entry point for ``maya-gui`` and desktop shortcuts.

    Parses selected ``--data-dir`` (both forms) and ``--dry-run`` BEFORE creating any directories or log files (A18 / P0-08).
    """
    from .i18n import get_translator

    raw = list(sys.argv[1:] if argv is None else argv)
    tr_init = get_translator()
    err_title = tr_init.t("launch.error")
    try:
        cli_data_dir, clean_raw = parse_cli_data_dir(raw)
    except ValueError as exc:
        if "--headless" in raw or "--dry-run" in raw:
            sys.stderr.write(f"{err_title}: {exc}\n")
        else:
            show_error_dialog(err_title, str(exc), translator=tr_init)
        return 2
    launch_args = clean_raw[1:] if (clean_raw and clean_raw[0] == "launch") else clean_raw
    try:
        ns = _parse_launch_args(launch_args, data_dir=(Path(cli_data_dir) if cli_data_dir else None))
    except (ValueError, _cs.ConfigStoreError) as exc:
        if "--headless" in raw or "--dry-run" in raw:
            sys.stderr.write(f"{err_title}: {exc}\n")
        else:
            show_error_dialog(err_title, str(exc), translator=tr_init)
        return 2
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 0

    eff_paths = resolve_paths(data_dir=cli_data_dir)
    tr = get_translator(cli=getattr(ns, "lang", None), data_dir=eff_paths.data_dir)
    err_title = tr.t("launch.error")
    dev_err = _guard_dev_overrides(ns, paths=eff_paths if cli_data_dir is not None else None)
    if dev_err:
        if ns.headless or ns.dry_run:
            sys.stderr.write(f"{err_title}: {dev_err}\n")
        else:
            show_error_dialog(err_title, dev_err, translator=tr)
        return 2

    allow_cpu_gui = bool(getattr(ns, "cpu", False))
    eff_backend_gui, be_gui_err = _normalize_and_validate_backend_override(
        getattr(ns, "backend", None), allow_cpu_gui
    )
    if be_gui_err:
        if ns.headless or ns.dry_run:
            sys.stderr.write(f"{err_title}: {be_gui_err}\n")
        else:
            show_error_dialog(err_title, be_gui_err, translator=tr)
        return 2

    paths = eff_paths
    if not ns.dry_run:
        paths.ensure_dirs()
        ensure_safe_utf8_runtime(log_file=paths.launch_log_file)
    else:
        ensure_safe_utf8_runtime()

    try:
        outcome = run_launch(
            paths=paths,
            host=ns.host,
            port=ns.port,
            strict_port=ns.strict_port,
            open_browser=not ns.no_browser,
            headless=ns.headless or (not has_gui_display()),
            force_wizard=not (ns.headless or ns.dry_run) and has_gui_display(),
            dry_run=ns.dry_run,
            from_bundle=Path(ns.from_bundle) if ns.from_bundle else None,
            index_url=ns.index_url,
            model_dir=Path(ns.model_dir) if ns.model_dir else None,
            model_id=ns.model_id,
            quant_id=getattr(ns, "quant_id", None),
            tokenizer_path=getattr(ns, "tokenizer", None),
            backend=eff_backend_gui,
            allow_cpu=allow_cpu_gui,
            public_key=ns.public_key,
            production=not ns.allow_dry_run_index,
            allow_loopback_urls=ns.allow_loopback,
            probe_binary=not ns.no_probe,
            allow_empty_start=bool(getattr(ns, "allow_empty", False)),
            mcp_config_path=getattr(ns, "mcp_config", None),
            ready_timeout=float(getattr(ns, "ready_timeout", 600.0)),
            lang=getattr(ns, "lang", None),
            translator=tr,
        )
    except (InstallError, _cs.ConfigStoreError, OSError, ValueError, RuntimeError) as exc:
        outcome = LaunchOutcome(
            ok=False,
            action="error",
            host=ns.host,
            port=int(ns.port) if ns.port is not None else DEFAULT_PORT,
            log_file=paths.launch_log_file,
            error=str(exc),
        )
    if not outcome.ok:
        if ns.headless or ns.dry_run:
            sys.stderr.write(f"{err_title}: {outcome.error}\n")
        else:
            show_error_dialog(err_title, outcome.error, log_path=(None if ns.dry_run else outcome.log_file), translator=tr)
        if outcome.error and outcome.error.startswith("Invalid --mcp-config:"):
            return 2
        return 1
    return 0


__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "InstanceLock",
    "LaunchOutcome",
    "VerifiedInstallation",
    "find_available_port",
    "gui_main",
    "main",
    "probe_maya_http_health",
    "run_launch",
    "verify_active_installation",
]

if __name__ == "__main__":
    raise SystemExit(main())
