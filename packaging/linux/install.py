#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Per-user zero-terminal Linux installer and uninstaller for MayaEngine v2.0.0 (P0-D2 / P0-04).

Installs into ``~/.local/share/maya-engine`` (or ``--prefix``), writes:
  - ``~/.local/bin/maya`` and ``~/.local/bin/maya-gui`` (isolated ``-I -X utf8`` launchers)
  - ``~/.local/share/applications/maya-engine.desktop`` (``Terminal=true``, quoted Exec)
  - ``~/.local/share/maya-engine/uninstall.py`` (ledger-verified ownership; preserves user models)

Enforces ownership-checked file-by-file promotion (never clobbering unowned user files),
checked rollback that retains recovery backups if any restore fails, independent data-root
validation on purge, and non-blocking queued GUI updates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _default_prefix() -> Path:
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local" / "share")
    return base / "maya-engine"


def _default_bin_dir() -> Path:
    return Path.home() / ".local" / "bin"


def _default_desktop_dir() -> Path:
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local" / "share")
    return base / "applications"


def _make_executable(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _fsync_dir(path: Path, *, report_unsupported: Optional[List[str]] = None) -> bool:
    """Strictly fsync a parent directory on POSIX, suppressing ONLY genuine unsupported-FS errors (N08).

    Returns True when durable sync succeeded, False ONLY on EINVAL/ENOTSUP/EOPNOTSUPP
    (recording the fallback in ``report_unsupported`` when provided). NEVER suppresses EROFS or EACCES.
    """
    import errno as _errno

    _UNSUPPORTED = {
        _errno.EINVAL,
        getattr(_errno, "ENOTSUP", _errno.EINVAL),
        getattr(_errno, "EOPNOTSUPP", _errno.EINVAL),
    }
    try:
        fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError as exc:
        if exc.errno in _UNSUPPORTED:
            if report_unsupported is not None:
                report_unsupported.append(f"dir_fsync_unsupported:{path}:errno={exc.errno}")
            return False
        raise
    try:
        os.fsync(fd)
        return True
    except OSError as exc:
        if exc.errno in _UNSUPPORTED:
            if report_unsupported is not None:
                report_unsupported.append(f"dir_fsync_unsupported:{path}:errno={exc.errno}")
            return False
        raise
    finally:
        os.close(fd)


def _acquire_inode_verified_flock(lock_path: Path) -> int:
    """Acquire an exclusive flock with fstat(fd)==lstat(path) inode re-verification (N09 / A30)."""
    import fcntl as _fcntl

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    while True:
        if lock_path.is_symlink():
            raise RuntimeError(f"Refusing symlink lock file: {lock_path}")
        fd = os.open(str(lock_path), flags, 0o600)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
            fd_st = os.fstat(fd)
            if not stat.S_ISREG(fd_st.st_mode):
                raise RuntimeError(f"Lock file is not a regular file: {lock_path}")
            try:
                p_st = os.lstat(str(lock_path))
            except FileNotFoundError:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
                os.close(fd)
                continue
            if stat.S_ISLNK(p_st.st_mode):
                raise RuntimeError(f"Refusing symlink lock file: {lock_path}")
            if (int(fd_st.st_dev), int(fd_st.st_ino)) != (int(p_st.st_dev), int(p_st.st_ino)):
                _fcntl.flock(fd, _fcntl.LOCK_UN)
                os.close(fd)
                continue
            return fd
        except BaseException:
            try:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass
            raise


def _release_flock(fd: int) -> None:
    import fcntl as _fcntl

    try:
        _fcntl.flock(fd, _fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


def _renameat2_noreplace_path(src: Path, dst: Path) -> None:
    """Linux renameat2(..., RENAME_NOREPLACE) atomic no-replace fallback for link-disallowed filesystems (A30)."""
    import ctypes
    import errno as _errno

    import platform as _platform

    libc = ctypes.CDLL(None, use_errno=True)
    fn = getattr(libc, "renameat2", None)
    src_b = os.fsencode(str(src))
    dst_b = os.fsencode(str(dst))
    if fn is not None:
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        rc = fn(-100, src_b, -100, dst_b, 1)
    else:
        arch = _platform.machine().lower()
        sysno_map = {"x86_64": 316, "amd64": 316, "aarch64": 276, "arm64": 276}
        sysno = sysno_map.get(arch)
        if sysno is None:
            raise OSError(_errno.ENOSYS, "renameat2 unavailable")
        libc.syscall.restype = ctypes.c_long
        rc = int(
            libc.syscall(
                ctypes.c_long(sysno),
                ctypes.c_int(-100),
                ctypes.c_char_p(src_b),
                ctypes.c_int(-100),
                ctypes.c_char_p(dst_b),
                ctypes.c_uint(1),
            )
        )
    if rc != 0:
        err = ctypes.get_errno()
        if err == _errno.EEXIST:
            raise FileExistsError(err, os.strerror(err), str(dst))
        if err == _errno.ENOENT:
            raise FileNotFoundError(err, os.strerror(err), str(dst))
        raise OSError(err, os.strerror(err), str(dst))


def _create_new_file_exclusive_from_src(
    src: Path,
    dst: Path,
    *,
    on_published: Optional[Callable[[], None]] = None,
) -> None:
    """Copy+flush to a private sibling first, then publish atomically without replacement (A30).

    - Restricts link fallback strictly to link errors (NEVER post-link fsync errors!).
    - Invokes ``on_published`` IMMEDIATELY after live publication succeeds (BEFORE parent fsync or read!).
    - Cleans up ONLY the private sibling temp file on failure (NEVER unlinking dst by name!).
    """
    import errno as _errno

    dst.parent.mkdir(parents=True, exist_ok=True)
    stem_prefix = dst.name if dst.name.startswith(".") else f".{dst.name}"
    priv_tmp = dst.parent / f"{stem_prefix}.new.{secrets.token_hex(6)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(priv_tmp), flags, 0o600)
    published = False
    try:
        with os.fdopen(fd, "wb") as out_fh, src.open("rb") as in_fh:
            shutil.copyfileobj(in_fh, out_fh, length=65536)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        shutil.copymode(src, priv_tmp)

        linked = False
        try:
            os.link(str(priv_tmp), str(dst))
            linked = True
        except OSError as link_exc:
            if link_exc.errno == _errno.EEXIST:
                raise RuntimeError(
                    f"Refusing to overwrite file {dst} that appeared after preflight verification"
                ) from link_exc
            if sys.platform.startswith("linux") and link_exc.errno in (
                _errno.EXDEV,
                _errno.EPERM,
                getattr(_errno, "ENOTSUP", _errno.EOPNOTSUPP),
                _errno.EOPNOTSUPP,
                _errno.ENOSYS,
            ):
                try:
                    _renameat2_noreplace_path(priv_tmp, dst)
                except FileExistsError as eexc:
                    raise RuntimeError(
                        f"Refusing to overwrite file {dst} that appeared after preflight verification"
                    ) from eexc
            else:
                raise
        # A30: Mark mutation IMMEDIATELY upon successful publish (BEFORE parent fsync or any read!).
        published = True
        if on_published is not None:
            on_published()
        if linked:
            try:
                priv_tmp.unlink()
            except OSError:
                pass
        _fsync_dir(dst.parent)
        try:
            src.unlink()
        except OSError:
            pass
    finally:
        if (not published) and priv_tmp.exists():
            try:
                priv_tmp.unlink()
            except OSError:
                pass


class _ConcurrentExternalEditError(RuntimeError):
    """Raised when a displaced owned file was modified externally and restored intact (A30)."""


def _publish_file_no_replace_linux(src: Path, dst: Path) -> None:
    """Publish private file ``src`` to ``dst`` atomically WITHOUT replacement via renameat2(RENAME_NOREPLACE) or link fallback (A30)."""
    import errno as _errno

    if dst.is_symlink():
        raise FileExistsError(_errno.EEXIST, f"refusing to overwrite symlink {dst}", str(dst))
    if sys.platform.startswith("linux"):
        try:
            _renameat2_noreplace_path(src, dst)
            return
        except FileExistsError:
            raise
        except OSError as r_exc:
            if r_exc.errno not in (
                _errno.ENOSYS,
                _errno.EINVAL,
                _errno.EOPNOTSUPP,
                getattr(_errno, "ENOTSUP", _errno.EOPNOTSUPP),
            ):
                raise
    linked = False
    try:
        os.link(str(src), str(dst))
        linked = True
    except OSError as link_exc:
        if link_exc.errno == _errno.EEXIST:
            raise FileExistsError(
                _errno.EEXIST,
                f"refusing to overwrite competing file at {dst}",
                str(dst),
            ) from link_exc
        raise
    if linked:
        try:
            src.unlink()
        except OSError:
            pass


def _move_aside_exclusive_linux(src: Path, tag: str) -> Path:
    """Atomically move LIVE ``src`` aside in ONE non-replacing step so a rename-saved edit can NEVER be lost (A30).

    NEVER uses ``os.link`` + ``unlink`` on a live source (which would delete a replacement renamed onto
    ``src`` between link and unlink!). Uses ``renameat2(RENAME_NOREPLACE)`` on Linux, falling back to
    creating a fresh exclusive private 0o700 directory + one atomic ``os.replace(src, priv_dir / src.name)``.
    """
    import errno as _errno

    stem_prefix = src.name if src.name.startswith(".") else f".{src.name}"
    if sys.platform.startswith("linux"):
        use_r2 = True
        for _ in range(64):
            disp = src.parent / f"{stem_prefix}.{tag}.{secrets.token_hex(6)}"
            if disp.exists() or disp.is_symlink():
                continue
            try:
                _renameat2_noreplace_path(src, disp)
                return disp
            except FileExistsError:
                continue
            except OSError as r_exc:
                if r_exc.errno in (
                    _errno.ENOSYS,
                    _errno.EINVAL,
                    _errno.EOPNOTSUPP,
                    getattr(_errno, "ENOTSUP", _errno.EOPNOTSUPP),
                ):
                    use_r2 = False
                    break
                raise
        if use_r2:
            raise OSError(f"failed to allocate unique side-move path for {src}")

    # Universal single-step atomic POSIX move into a freshly created exclusive empty 0o700 directory!
    for _ in range(64):
        priv_dir = src.parent / f"{stem_prefix}.{tag}.{secrets.token_hex(6)}.d"
        try:
            os.mkdir(str(priv_dir), 0o700)
        except FileExistsError:
            continue
        disp = priv_dir / src.name
        try:
            os.replace(str(src), str(disp))
            return disp
        except BaseException:
            try:
                priv_dir.rmdir()
            except OSError:
                pass
            raise
    raise OSError(f"failed to allocate exclusive private side-move directory for {src}")


def _cleanup_moved_aside_linux(disp: Path, orig_parent: Path, *, unlink_file: bool = True) -> None:
    """Remove a verified moved-aside file and its exclusive private directory if one was used (A30)."""
    if unlink_file and (disp.exists() or disp.is_symlink()):
        disp.unlink()
    if disp.parent != orig_parent:
        try:
            disp.parent.rmdir()
        except OSError:
            pass


def _restore_moved_aside_no_replace_linux(disp: Path, dst: Path, orig_parent: Path) -> None:
    """Restore ``disp`` to ``dst`` without replacing any later occupant and remove empty private dir (A30)."""
    _publish_file_no_replace_linux(disp, dst)
    if disp.parent != orig_parent:
        try:
            disp.parent.rmdir()
        except OSError:
            pass


def _remove_new_file_verified_linux(dst: Path, planned_sha: str) -> Tuple[bool, Optional[Path], str]:
    """Side-move a newly created file BEFORE hashing and deleting, tracking the live path across every move/flush/hash error (A30 / N27).

    Returns ``(removed, retained_path_or_None, message)``. Whenever ``removed`` is False and bytes
    remain on disk, ``retained_path`` is the EXACT current existing path holding those bytes.
    """
    live_path: Path = dst
    try:
        rm_disp = _move_aside_exclusive_linux(dst, "rbnew")
    except OSError as exc:
        cur = dst if (dst.exists() or dst.is_symlink()) else None
        return False, cur, (
            f"failed side-moving newly created file {dst} during rollback "
            f"(retained path {cur if cur is not None else 'absent'}): {exc}"
        )
    # Track displaced path IMMEDIATELY after move succeeds!
    live_path = rm_disp

    def _attempt_restore_after_io_err(stage_label: str, cause: OSError) -> Tuple[bool, Optional[Path], str]:
        nonlocal live_path
        try:
            _restore_moved_aside_no_replace_linux(rm_disp, dst, dst.parent)
            live_path = dst
        except OSError as rexc:
            return False, live_path, (
                f"{stage_label} for {dst} ({cause}); file retained at {live_path} "
                f"(restore failed: {rexc})"
            )
        try:
            _fsync_dir(dst.parent)
        except OSError as f2exc:
            return False, live_path, (
                f"{stage_label} for {dst} ({cause}); file restored and retained at {live_path} "
                f"(post-restore directory flush failed: {f2exc})"
            )
        return False, live_path, (
            f"{stage_label} for {dst} ({cause}); file restored and retained at {live_path}"
        )

    try:
        _fsync_dir(dst.parent)
    except OSError as fexc:
        return _attempt_restore_after_io_err("rollback directory flush failed", fexc)

    try:
        moved_new_sha = _sha256_file(rm_disp)
    except OSError as hexc:
        return _attempt_restore_after_io_err("rollback digest read failed", hexc)

    if moved_new_sha != planned_sha:
        try:
            _restore_moved_aside_no_replace_linux(rm_disp, dst, dst.parent)
            live_path = dst
        except OSError as rexc:
            return False, live_path, (
                f"preserving modified file {dst} during rollback at retained path {live_path} "
                f"(later occupant at {dst} left untouched; restore failed: {rexc})"
            )
        try:
            _fsync_dir(dst.parent)
        except OSError as fexc:
            return False, live_path, (
                f"preserving modified file {dst} during rollback "
                f"(moved digest {moved_new_sha[:12]} != planned {planned_sha[:12]}); "
                f"edit restored and retained at {live_path} (post-restore directory flush failed: {fexc})"
            )
        return False, live_path, (
            f"preserving modified file {dst} during rollback "
            f"(moved digest {moved_new_sha[:12]} != planned {planned_sha[:12]}); edit restored"
        )

    try:
        _cleanup_moved_aside_linux(rm_disp, dst.parent, unlink_file=True)
    except OSError as uexc:
        kept = rm_disp if (rm_disp.exists() or rm_disp.is_symlink()) else None
        return False, kept, (
            f"failed removing verified newly created file {dst} during rollback "
            f"(retained path {kept if kept is not None else 'absent'}): {uexc}"
        )
    try:
        _fsync_dir(dst.parent)
    except OSError as fexc:
        return False, None, (
            f"removed newly created file {dst} during rollback but directory flush failed: {fexc}"
        )
    return True, None, ""


def _replace_file_reversible_checked(
    dst: Path,
    *,
    expected_cur_sha: str,
    planned_new_sha: str,
    src_file: Optional[Path] = None,
    raw_bytes: Optional[bytes] = None,
    executable: Optional[bool] = None,
    on_published: Optional[Callable[[], None]] = None,
) -> None:
    """Replace an owned file reversibly via side-move + exact moved-bytes hash verification (A30).

    Never uses unconditional ``os.replace`` on a live owned target:
    1. Stages & fsyncs the new bytes to a private sibling temp file verified against ``planned_new_sha``.
    2. Atomically moves the live ``dst`` aside to a unique private sibling ``disp`` and fsyncs parent.
    3. Hashes the EXACT moved bytes at ``disp``; if they differ from ``expected_cur_sha`` (an edit saved
       after preflight/backup/ledger write!), restores ``disp`` back to ``dst`` without replacement,
       cleans up ``new_tmp``, and raises ``_ConcurrentExternalEditError`` so the edit is NEVER lost.
    4. Only when ``disp`` matches ``expected_cur_sha``, publishes ``new_tmp`` to ``dst`` without replacement,
       invokes ``on_published`` immediately, verifies ``dst``, and removes ``disp``.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    stem_prefix = dst.name if dst.name.startswith(".") else f".{dst.name}"
    new_tmp = dst.parent / f"{stem_prefix}.repnew.{secrets.token_hex(6)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(new_tmp), flags, 0o600)
    published = False
    disp: Optional[Path] = None
    try:
        if src_file is not None:
            with os.fdopen(fd, "wb") as out_fh, src_file.open("rb") as in_fh:
                shutil.copyfileobj(in_fh, out_fh, length=65536)
                out_fh.flush()
                os.fsync(out_fh.fileno())
            if executable is not None:
                os.chmod(new_tmp, 0o755 if executable else 0o644)
            else:
                shutil.copymode(src_file, new_tmp)
        elif raw_bytes is not None:
            with os.fdopen(fd, "wb") as out_fh:
                out_fh.write(raw_bytes)
                out_fh.flush()
                os.fsync(out_fh.fileno())
            os.chmod(new_tmp, 0o755 if executable else 0o644)
        else:
            os.close(fd)
            raise ValueError("either src_file or raw_bytes must be supplied")

        if _sha256_file(new_tmp) != planned_new_sha:
            raise RuntimeError(f"staged replacement digest mismatch for {dst}")

        if dst.is_symlink() or not dst.is_file():
            raise RuntimeError(f"Authorized file {dst} disappeared or became non-file before replacement")

        disp = _move_aside_exclusive_linux(dst, "disp")
        moved_sha = _sha256_file(disp)
        if moved_sha != expected_cur_sha:
            # Concurrent edit saved after preflight/ledger write! Restore exact moved bytes without replacement!
            try:
                _restore_moved_aside_no_replace_linux(disp, dst, dst.parent)
                disp = None
                _fsync_dir(dst.parent)
            except OSError as rexc:
                raise RuntimeError(
                    f"Refusing to overwrite concurrently modified file {dst} "
                    f"(moved copy preserved at {disp}; restore failed: {rexc})"
                ) from rexc
            raise _ConcurrentExternalEditError(
                f"Refusing to overwrite file {dst} modified after preflight/ledger write "
                f"(moved digest {moved_sha[:12]} != expected {expected_cur_sha[:12]}); edit restored"
            )

        # Displaced file verified unchanged -> publish new_tmp to now-absent dst WITHOUT replacement!
        _publish_file_no_replace_linux(new_tmp, dst)
        published = True
        if on_published is not None:
            on_published()
        _fsync_dir(dst.parent)
        if _sha256_file(dst) != planned_new_sha:
            raise RuntimeError(f"Observed bytes for replaced {dst} differ from planned digest")
        _cleanup_moved_aside_linux(disp, dst.parent, unlink_file=True)
        disp = None
        _fsync_dir(dst.parent)
        if src_file is not None:
            try:
                src_file.unlink()
            except OSError:
                pass
    except BaseException:
        if (not published) and disp is not None and (disp.exists() or disp.is_symlink()):
            if not (dst.exists() or dst.is_symlink()):
                try:
                    _restore_moved_aside_no_replace_linux(disp, dst, dst.parent)
                    disp = None
                    try:
                        _fsync_dir(dst.parent)
                    except OSError:
                        pass
                except OSError:
                    pass
        raise
    finally:
        if (not published) and (new_tmp.exists() or new_tmp.is_symlink()):
            try:
                new_tmp.unlink()
            except OSError:
                pass
        if published and disp is not None and (disp.exists() or disp.is_symlink()):
            # Displaced bytes were verified == expected_cur_sha (and already copied to backup_root).
            try:
                _cleanup_moved_aside_linux(disp, dst.parent, unlink_file=True)
            except OSError:
                pass


def _atomic_write_text(
    path: Path,
    text: str,
    *,
    executable: bool = False,
    expect_absent: bool = False,
    on_published: Optional[Callable[[], None]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stem_prefix = path.name if path.name.startswith(".") else f".{path.name}"
    tmp = path.with_name(f"{stem_prefix}.tmp.{secrets.token_hex(6)}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(tmp), flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(text.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o755 if executable else 0o644)
        if expect_absent:
            _create_new_file_exclusive_from_src(tmp, path, on_published=on_published)
        else:
            os.replace(tmp, path)
            if on_published is not None:
                on_published()
            _fsync_dir(path.parent)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _desktop_exec_escape(path_str: str) -> str:
    """Escape a path for FreeDesktop Exec= quoted string per Desktop Entry Spec."""
    return (
        path_str.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("`", "\\`")
        .replace("$", "\\$")
        .replace("%", "%%")
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_RE.match(val.strip().lower()))


def _assert_raw_path_no_symlinks(raw_path: Path, *, label: str) -> Path:
    """Check EVERY component of raw_path for symlinks BEFORE calling .resolve() (P0-D2)."""
    expanded = raw_path.expanduser()
    if not expanded.is_absolute():
        expanded = Path(os.path.abspath(str(expanded)))
    parts = expanded.parts
    if not parts:
        raise RuntimeError(f"Refusing empty path for {label}")
    cur = Path(parts[0])
    for part in parts[1:]:
        if part in ("", ".", ".."):
            raise RuntimeError(f"Refusing traversal component {part!r} in {label}: {raw_path}")
        cur = cur / part
        if cur.is_symlink():
            raise RuntimeError(f"Refusing symlink component in {label}: {cur}")
    if cur == Path("/"):
        raise RuntimeError(f"Refusing root filesystem path for {label}")
    return cur


def _is_safe_child_no_symlink(root: Path, rel_path: str) -> Optional[Path]:
    """Verify rel_path stays strictly under root with ZERO symlink components before resolving (P0-D2)."""
    if not rel_path or rel_path.startswith("/") or "\x00" in rel_path:
        return None
    parts = [p for p in Path(rel_path).parts if p]
    if not parts or any(p in (".", "..") for p in parts):
        return None
    if root.is_symlink():
        return None
    cur = root
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            return None
    try:
        cur.relative_to(root)
    except ValueError:
        return None
    return cur


def _restore_file_from_backup(
    bak: Path,
    dst: Path,
    orig_sha: str,
    *,
    expect_absent: bool = False,
    expected_current_sha: Optional[str] = None,
) -> None:
    """Restore ``dst`` from ``bak`` via verified sibling temp + reversible side-move check (A04/A30/A32).

    - When ``expect_absent=True`` (e.g. restoring a retired obsolete file to an absent name), publishes strictly
      without replacement (``os.link`` or Linux ``renameat2(RENAME_NOREPLACE)``) so a new occupant is preserved.
    - When ``expect_absent=False`` and ``expected_current_sha`` is provided (rolling back a replaced file),
      atomically side-moves live ``dst`` FIRST and verifies the EXACT moved bytes match ``expected_current_sha``
      BEFORE publishing ``tmp`` without replacement, restoring ``disp`` and preserving any concurrent edit saved
      during the backup copy!
    """
    import errno as _errno

    if not bak.is_file() or bak.is_symlink():
        raise OSError(f"missing backup file for {dst} at {bak}")
    if _sha256_file(bak) != orig_sha:
        raise OSError(f"backup digest mismatch for {dst} at {bak}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.restore.{secrets.token_hex(6)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(tmp), flags, 0o600)
    disp: Optional[Path] = None
    published = False
    try:
        with os.fdopen(fd, "wb") as out_fh, bak.open("rb") as in_fh:
            shutil.copyfileobj(in_fh, out_fh, length=65536)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        try:
            shutil.copymode(bak, tmp)
        except OSError:
            pass
        if _sha256_file(tmp) != orig_sha:
            raise OSError(f"staged restore temp file digest mismatch for {dst}")
        if expect_absent:
            _publish_file_no_replace_linux(tmp, dst)
            published = True
        elif expected_current_sha is not None:
            if dst.is_symlink() or not dst.is_file():
                raise OSError(f"replaced target {dst} missing or symlinked before rollback side-move")
            disp = _move_aside_exclusive_linux(dst, "rbdisp")
            moved_sha = _sha256_file(disp)
            if moved_sha != expected_current_sha:
                # Concurrent edit saved during rollback copy! Restore exact moved bytes without replacement!
                try:
                    _restore_moved_aside_no_replace_linux(disp, dst, dst.parent)
                    disp = None
                    _fsync_dir(dst.parent)
                except OSError as rexc:
                    raise OSError(
                        f"preserving concurrently modified file {dst} during rollback "
                        f"(moved copy kept at {disp}; restore failed: {rexc})"
                    ) from rexc
                raise OSError(
                    f"preserving concurrently modified file {dst} during rollback "
                    f"(moved digest {moved_sha[:12]} != planned {expected_current_sha[:12]}); edit restored"
                )
            _publish_file_no_replace_linux(tmp, dst)
            published = True
        else:
            os.replace(tmp, dst)
            published = True
        _fsync_dir(dst.parent)
        if not dst.is_file() or _sha256_file(dst) != orig_sha:
            raise OSError(f"restored destination digest verification failed for {dst}")
        if disp is not None and disp.exists():
            try:
                _cleanup_moved_aside_linux(disp, dst.parent, unlink_file=True)
            except OSError:
                pass
            disp = None
            _fsync_dir(dst.parent)
    except BaseException:
        if (not published) and disp is not None and (disp.exists() or disp.is_symlink()):
            if not (dst.exists() or dst.is_symlink()):
                try:
                    _restore_moved_aside_no_replace_linux(disp, dst, dst.parent)
                    disp = None
                    try:
                        _fsync_dir(dst.parent)
                    except OSError:
                        pass
                except OSError:
                    pass
        if (not published) and (tmp.exists() or tmp.is_symlink()):
            try:
                tmp.unlink()
            except OSError:
                pass
        if published and disp is not None and (disp.exists() or disp.is_symlink()):
            try:
                _cleanup_moved_aside_linux(disp, dst.parent, unlink_file=True)
            except OSError:
                pass
        raise


def _render_shim(*, app_dir: Path, data_dir: Path, python_exe: str, entry: str) -> str:
    """Render an isolated POSIX shim validating --data-dir, --core-bin, and --bench-export in original order BEFORE app selection (A18 / N01)."""
    q_app = shlex.quote(str(app_dir))
    q_data = shlex.quote(str(data_dir))
    q_py = shlex.quote(str(python_exe))
    runtime = app_dir.parent / "runtime" / "python"
    tui_lib = runtime / "site-packages" if Path(python_exe) == runtime / "bin" / "python3" else app_dir
    py_boot = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "sys.dont_write_bytecode = True\n"
        "os.environ['PYTHONDONTWRITEBYTECODE'] = '1'\n"
        "argv = list(sys.argv[1:])\n"
        "sep = argv.index('--') if '--' in argv else len(argv)\n"
        "opt_argv, tail_argv = argv[:sep], argv[sep:]\n"
        "cli_dd = None\n"
        "clean_argv = []\n"
        "i = 0\n"
        "while i < len(opt_argv):\n"
        "    a = opt_argv[i]\n"
        "    if a == '--data-dir':\n"
        "        if i + 1 >= len(opt_argv) or not opt_argv[i + 1].strip() or opt_argv[i + 1].startswith('-'):\n"
        "            print('maya: error: --data-dir requires a non-empty path', file=sys.stderr)\n"
        "            sys.exit(2)\n"
        "        cli_dd = opt_argv[i + 1].strip()\n"
        "        i += 2\n"
        "        continue\n"
        "    if a.startswith('--data-dir='):\n"
        "        val = a.split('=', 1)[1]\n"
        "        if not val.strip():\n"
        "            print('maya: error: --data-dir requires a non-empty path', file=sys.stderr)\n"
        "            sys.exit(2)\n"
        "        cli_dd = val.strip()\n"
        "        i += 1\n"
        "        continue\n"
        "    head = a.split('=', 1)[0]\n"
        "    if head.startswith('--data-') and '--data-dir'.startswith(head) and head != '--data-dir':\n"
        "        print(f'maya: error: abbreviated option {head!r} is not allowed; use exact --data-dir', file=sys.stderr)\n"
        "        sys.exit(2)\n"
        "    if a in ('--core-bin', '--bench-export'):\n"
        "        if i + 1 >= len(opt_argv) or not opt_argv[i + 1].strip() or opt_argv[i + 1].startswith('-'):\n"
        "            print(f'maya: error: {a} requires a non-empty path', file=sys.stderr)\n"
        "            sys.exit(2)\n"
        "        clean_argv.append(a)\n"
        "        clean_argv.append(opt_argv[i + 1])\n"
        "        i += 2\n"
        "        continue\n"
        "    if a.startswith('--core-bin=') or a.startswith('--bench-export='):\n"
        "        opt_n, val = a.split('=', 1)\n"
        "        if not val.strip():\n"
        "            print(f'maya: error: {opt_n} requires a non-empty path', file=sys.stderr)\n"
        "            sys.exit(2)\n"
        "        clean_argv.append(a)\n"
        "        i += 1\n"
        "        continue\n"
        "    clean_argv.append(a)\n"
        "    i += 1\n"
        "clean_argv.extend(tail_argv)\n"
        "raw_dd = cli_dd if cli_dd is not None else (os.environ.get('MAYA_DATA_DIR') or os.environ.get('MAYA_DEFAULT_DATA_DIR') or '')\n"
        "eff_dd = os.path.abspath(os.path.expanduser(raw_dd))\n"
        "os.environ['MAYA_DATA_DIR'] = eff_dd\n"
        "sys.path.insert(0, os.environ['MAYA_APP_DIR'])\n"
        "from maya_app.install.manager import resolve_active_release_app_state\n"
        "st = resolve_active_release_app_state(Path(eff_dd))\n"
        "if st.get('status') == 'verification_failed':\n"
        "    sys.exit('MayaEngine active release verification failed: ' + str(st.get('error') or 'invalid active release'))\n"
        "info = st.get('info') if st.get('status') == 'verified_app' else None\n"
        "ad = str(info['app_dir']) if info and info.get('app_dir') else ''\n"
        "if ad and ad != os.environ['MAYA_APP_DIR']:\n"
        "    sys.path.insert(0, ad)\n"
        "    for k in list(sys.modules):\n"
        "        if k == 'maya_app' or k.startswith('maya_app.'):\n"
        "            sys.modules.pop(k, None)\n"
        f"sys.path.insert(1, {str(tui_lib / '_tui_deps')!r})\n"
        "dispatch_argv = (['--data-dir', eff_dd] + clean_argv) if cli_dd is not None else clean_argv\n"
        f"from maya_app.launch import {entry}\n"
        f"sys.exit({entry}(dispatch_argv))\n"
    )
    return (
        "#!/bin/sh\n"
        "export PYTHONDONTWRITEBYTECODE=1\n"
        "export PYTHONUTF8=1\n"
        "export PYTHONIOENCODING=utf-8\n"
        f"export MAYA_APP_DIR={q_app}\n"
        f"export MAYA_DEFAULT_DATA_DIR={q_data}\n"
        f"exec {q_py} -B -I -X utf8 -c {shlex.quote(py_boot)} \"$@\"\n"
    )


def _is_legacy_owned_maya_file(
    dst: Path,
    rel: str,
    staged_src: Path,
    legacy_owned_set: set[str],
    prior_distribution_hashes: Optional[Dict[str, str]] = None,
) -> bool:
    """Verify whether a colliding file under a base schema-2/3 install matches an EXACT prior shipped digest (A30).

    NEVER claims ownership of an edited file just because it contains an SPDX header,
    project string, or lives under ``app/maya_app/web/``. Uncertain/edited files are
    refused and preserved untouched with side-by-side guidance.
    """
    if rel not in legacy_owned_set:
        return False
    dst_sha = _sha256_file(dst)
    if staged_src.is_file() and dst_sha == _sha256_file(staged_src):
        return True
    if prior_distribution_hashes is not None:
        exp_dist = prior_distribution_hashes.get(rel)
        if isinstance(exp_dist, str) and _is_valid_sha256(exp_dist) and dst_sha == exp_dist.strip().lower():
            return True
    return False


def _load_prior_ownership(
    manifest_path: Path,
    *,
    inst_prefix: Path,
) -> Tuple[Dict[str, str], Dict[str, Tuple[str, str]], bool, Optional[Dict[str, Any]]]:
    """Load verified prior ownership SHA-256 maps, or verified base schema-2/3 migration metadata (A30)."""
    if not manifest_path.exists():
        return {}, {}, False, None
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise RuntimeError(f"Existing install_manifest.json at {manifest_path} is a symlink or non-file.")
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Existing install_manifest.json at {manifest_path} is unreadable or corrupt: {exc}") from exc
    if not isinstance(doc, dict):
        raise RuntimeError(f"Existing install_manifest.json at {manifest_path} is malformed.")

    owned_ext: Dict[str, Tuple[str, str]] = {}
    raw_ext = doc.get("owned_external")
    if isinstance(raw_ext, dict):
        for k, rec in raw_ext.items():
            if isinstance(rec, dict) and isinstance(rec.get("path"), str) and _is_valid_sha256(rec.get("sha256")):
                owned_ext[str(k)] = (rec["path"], rec["sha256"].strip().lower())

    if isinstance(doc.get("owned_file_hashes"), dict):
        owned_files: Dict[str, str] = {}
        for rel, sha in doc["owned_file_hashes"].items():
            if isinstance(rel, str) and _is_valid_sha256(sha):
                owned_files[rel] = sha.strip().lower()
        return owned_files, owned_ext, True, None

    # A30: Support verified in-place migration from base schema-2/3 installs (owned_files without owned_file_hashes).
    schema_val = doc.get("schema")
    if isinstance(schema_val, int) and schema_val in (2, 3):
        prior_pref = str(doc.get("prefix") or "").strip()
        if not prior_pref or Path(prior_pref).resolve() != inst_prefix.resolve():
            raise RuntimeError(
                f"Existing base install_manifest.json belongs to {prior_pref!r}, not {str(inst_prefix)!r}; "
                "install side-by-side into a fresh --prefix."
            )
        legacy_files: set[str] = {"uninstall.py", "maya-engine.png"}
        raw_of = doc.get("owned_files")
        if isinstance(raw_of, list):
            for entry in raw_of:
                if isinstance(entry, str) and entry.strip():
                    legacy_files.add(entry.strip().replace("\\", "/").lstrip("/"))
        legacy_ext_paths: Dict[str, str] = {}
        for k in ("maya_bin", "maya_gui_bin", "desktop_file"):
            if isinstance(doc.get(k), str) and doc[k].strip():
                legacy_ext_paths[k] = doc[k].strip()
        return {}, owned_ext, True, {
            "schema": schema_val,
            "owned_files": legacy_files,
            "external_paths": legacy_ext_paths,
        }

    raise RuntimeError(
        f"Existing install_manifest.json at {manifest_path} lacks a supported ownership ledger; "
        "install side-by-side into a fresh --prefix or uninstall the old build first."
    )


def install_maya_linux(
    *,
    payload_dir: Path,
    prefix: Optional[Path] = None,
    bin_dir: Optional[Path] = None,
    desktop_dir: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    python_exe: Optional[str] = None,
    public_keys: Any = None,
    probe_binary: bool = True,
    force_pure_ed25519: Optional[bool] = None,
    prior_distribution_hashes: Optional[Dict[str, str]] = None,
    on_progress: Optional[Callable[[float, str], None]] = None,
    catalog: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Perform ownership-checked, prefix-serialized transactional per-user Linux installation with checked rollback (A04 / A30 / N09 / P0-D2)."""
    eff_cat = catalog if catalog is not None else _LINUX_FALLBACK_STRINGS

    def _prog(pct: float, msg: str, *, key: Optional[str] = None) -> None:
        if on_progress is not None:
            text = _linux_t(eff_cat, key) if key else msg
            on_progress(pct, text)

    src_app = payload_dir / "app" / "maya_app"
    if not src_app.is_dir() or src_app.is_symlink():
        raise FileNotFoundError(f"installer payload missing app/maya_app under {payload_dir}")

    inst_prefix = _assert_raw_path_no_symlinks(prefix or _default_prefix(), label="prefix")
    inst_bin = _assert_raw_path_no_symlinks(bin_dir or _default_bin_dir(), label="bin_dir")
    inst_desktop = _assert_raw_path_no_symlinks(desktop_dir or _default_desktop_dir(), label="desktop_dir")
    inst_data = _assert_raw_path_no_symlinks(data_dir or inst_prefix, label="data_dir")
    inst_prefix.mkdir(parents=True, exist_ok=True)

    # A30: Serialize ALL prefix updates under a stable prefix lock (.prefix.lock)!
    prefix_lock_p = _is_safe_child_no_symlink(inst_prefix, ".prefix.lock")
    if prefix_lock_p is None:
        raise RuntimeError(f"Refusing unsafe prefix lock path under {inst_prefix}")
    prefix_lock_fd = _acquire_inode_verified_flock(prefix_lock_p)

    try:
        manifest_dest = inst_prefix / "install_manifest.json"
        # A30: Include install_manifest.json itself in preflight verification!
        preflight_manifest_sha: Optional[str] = None
        if manifest_dest.exists():
            if manifest_dest.is_symlink() or not manifest_dest.is_file():
                raise RuntimeError(f"Existing install_manifest.json at {manifest_dest} is a symlink or non-file.")
            preflight_manifest_sha = _sha256_file(manifest_dest)

        prior_owned_files, prior_owned_ext, had_prior_manifest, legacy_migration = _load_prior_ownership(
            manifest_dest,
            inst_prefix=inst_prefix,
        )

        eff_force_pure = (
            bool(force_pure_ed25519)
            if force_pure_ed25519 is not None
            else (os.environ.get("MAYA_ED25519_FORCE_PURE", "").strip().lower() in ("1", "true", "yes"))
        )
        outer_ed25519_backend = os.environ.get("MAYA_OUTER_ED25519_BACKEND", "").strip() or None
        inner_ed25519_backend: Optional[str] = None

        _prog(0.10, "Staging MayaEngine application and resources...", key="linux.progStageApp")
        txn_id = secrets.token_hex(6)
        stage_root = inst_prefix / f".stage-install-{txn_id}"
        backup_root = inst_prefix / f".backup-install-{txn_id}"
        stage_app_parent = stage_root / "app"
        stage_pkg = stage_app_parent / "maya_app"
        stage_app_parent.mkdir(parents=True, exist_ok=True)
        backup_root.mkdir(parents=True, exist_ok=True)

        # A04: Preserve an intact immutable rollback helper independent of the mutable stage_root!
        rollback_helper_parent = backup_root / ".rollback_helper_app"
        rollback_helper_pkg = rollback_helper_parent / "maya_app"

        active_release_path: Optional[Path] = None
        has_bundled_runtime = False
        # A30: Durable undo ledger persisted BEFORE every live mutation (approved old state + planned new hash),
        # with mutated=True recorded IMMEDIATELY upon live publish (BEFORE fsync or read!).
        file_undo_ledger_path = backup_root / "file_undo.json"
        file_undo_entries: List[Dict[str, Any]] = []
        created_new_dirs: List[Path] = []
        bundle_attempted = False
        bundle_activated = False
        bundle_release_version: Optional[str] = None
        probe_results: Dict[str, Any] = {
            "core_version_probed": False,
            "core_packs_probed": False,
            "probed_packs": [],
            "module_checks_executed": False,
            "verified_modules": [],
            "probes_executed": False,
        }
        activation_receipt_file = backup_root / "activation_receipt.json"
        activation_receipt: Optional[Dict[str, Any]] = None
        activation_keys: Any = None
        data_active_release = inst_data / "active_release.json"
        pre_active_sha: Optional[str] = (
            _sha256_file(data_active_release)
            if data_active_release.is_file() and not data_active_release.is_symlink()
            else None
        )
        committed = False
        cleanup_permitted = False
        restore_failed = False
        activation_rollback_pending = False
        restore_errors: List[str] = []
        final_manifest: Optional[Dict[str, Any]] = None

        def _save_file_undo_ledger() -> None:
            _atomic_write_text(
                file_undo_ledger_path,
                json.dumps(file_undo_entries, indent=2, sort_keys=True) + "\n",
                executable=False,
                expect_absent=False,
            )

        def _serialize_keys_for_subprocess(keys_obj: Any) -> Optional[Any]:
            if keys_obj is None:
                return None
            if isinstance(keys_obj, (bytes, bytearray)):
                return bytes(keys_obj).hex()
            if isinstance(keys_obj, str):
                return keys_obj
            if isinstance(keys_obj, dict):
                return {str(k): (bytes(v).hex() if isinstance(v, (bytes, bytearray)) else str(v)) for k, v in keys_obj.items()}
            if isinstance(keys_obj, (list, tuple)):
                return [(bytes(v).hex() if isinstance(v, (bytes, bytearray)) else str(v)) for v in keys_obj]
            return None

        def _run_isolated_activation_rollback(receipt_path: Path) -> Dict[str, Any]:
            """A04: Run rollback_activation_receipt in a FRESH Python subprocess rooted at .rollback_helper_app!"""
            rb_code = (
                "import json, os, sys; from pathlib import Path; "
                "sys.dont_write_bytecode = True; os.environ['PYTHONDONTWRITEBYTECODE'] = '1'; "
                "helper_root, data_dir_s, receipt_s, force_pure_s, keys_s = sys.argv[1:6]; "
                "sys.path.insert(0, helper_root); "
                "from maya_app.install.manager import InstallManager; "
                "from maya_app.install.repo_identity import get_trusted_public_keys; "
                "keys_val = json.loads(Path(keys_s).read_text(encoding='utf-8')) if keys_s and Path(keys_s).is_file() else get_trusted_public_keys(); "
                "receipt = json.loads(Path(receipt_s).read_text(encoding='utf-8')); "
                "mgr = InstallManager(Path(data_dir_s), public_key=keys_val, production=True, force_pure_python_crypto=(force_pure_s == '1')); "
                "out = mgr.rollback_activation_receipt(receipt); "
                "print(json.dumps(out, sort_keys=True))"
            )
            keys_file_arg = ""
            ser_keys = _serialize_keys_for_subprocess(activation_keys)
            if ser_keys is not None:
                kf = backup_root / ".rollback_keys.json"
                kf.write_text(json.dumps(ser_keys), encoding="utf-8")
                keys_file_arg = str(kf)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-I",
                    "-X",
                    "utf8",
                    "-c",
                    rb_code,
                    str(rollback_helper_parent),
                    str(inst_data),
                    str(receipt_path),
                    "1" if eff_force_pure else "0",
                    keys_file_arg,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(f"isolated rollback helper exited {proc.returncode}: {detail}")
            last_ln = (proc.stdout or "").strip().splitlines()[-1]
            parsed = json.loads(last_ln)
            if not isinstance(parsed, dict):
                raise RuntimeError(f"isolated rollback helper returned non-object: {parsed!r}")
            return parsed

        try:
            sys.dont_write_bytecode = True
            os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
            # N10: Ensure a separate app-only data_dir is created cleanly (tracked for rollback) so
            # recorded install_manifest.json data_dir matches what exists on disk!
            if not inst_data.exists():
                missing_data_dirs: List[Path] = []
                probe_dd = inst_data
                while probe_dd != probe_dd.parent and not probe_dd.exists():
                    missing_data_dirs.append(probe_dd)
                    probe_dd = probe_dd.parent
                for mdd in reversed(missing_data_dirs):
                    mdd.mkdir(parents=True, exist_ok=True)
                    created_new_dirs.append(mdd)
            shutil.copytree(
                src_app,
                stage_pkg,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.spec"),
            )
            deps = payload_dir / "_tui_deps"
            if deps.is_dir():
                _assert_raw_path_no_symlinks(deps, label="terminal dependencies")
                shutil.copytree(deps, stage_app_parent / "_tui_deps")
            shutil.copytree(
                stage_pkg,
                rollback_helper_pkg,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.spec"),
            )

            # Verify packaged installed resources BEFORE activating or replacing live install (P1-D3).
            if (stage_pkg / "resources" / "__init__.py").is_file():
                if str(stage_app_parent) not in sys.path:
                    sys.path.insert(0, str(stage_app_parent))
                from maya_app.resources import verify_installed_resources

                res_ok, missing = verify_installed_resources(
                    web_dir=stage_pkg / "web",
                    models_dir=stage_pkg / "resources" / "models",
                )
                if not res_ok:
                    raise RuntimeError(f"Staged MayaEngine resources incomplete: {missing}")

            # Stage persistent private runtime if bundled
            src_runtime = payload_dir / "runtime"
            if src_runtime.is_dir() and not src_runtime.is_symlink():
                _prog(0.25, "Staging bundled private Python runtime...", key="linux.progStageRuntime")
                shutil.copytree(src_runtime, stage_root / "runtime")
                has_bundled_runtime = (stage_root / "runtime" / "python" / "bin" / "python3").is_file()

            # Stage icon, licence/notice documents & uninstaller inside stage_root so we hash every owned file before promotion
            src_icon = payload_dir / "maya-engine.png"
            has_icon = src_icon.is_file() and not src_icon.is_symlink()
            if has_icon:
                shutil.copy2(src_icon, stage_root / "maya-engine.png")
            _req_lic_names = ("LICENSE", "LICENSES.md", "NOTICE", "TRADEMARKS.md", "LICENSE.maya-core")
            _any_lic_present = any((payload_dir / _ln).exists() or (payload_dir / _ln).is_symlink() for _ln in _req_lic_names)
            for lic_name in _req_lic_names:
                src_lic = payload_dir / lic_name
                if src_lic.is_symlink():
                    raise RuntimeError(f"Refusing symlink licence/notice file in payload: {src_lic}")
                if src_lic.is_file():
                    if src_lic.stat().st_size <= 0:
                        raise RuntimeError(f"Required licence/notice file is empty: {src_lic}")
                    shutil.copy2(src_lic, stage_root / lic_name)
                elif _any_lic_present:
                    raise RuntimeError(f"Required licence/notice file missing from payload: {src_lic}")
            shutil.copy2(Path(__file__).resolve(), stage_root / "uninstall.py")
            _make_executable(stage_root / "uninstall.py")

            # Activate optional signed offline release bundle BEFORE promoting live app,
            # durably writing a prepared receipt BEFORE pointer replacement (A04) and aligning staged app/maya_app (A18)!
            staged_bundle = payload_dir / "release-bundle.zip"
            if staged_bundle.is_file():
                _prog(0.45, "Verifying and activating signed release bundle...", key="linux.progVerifyBundle")
                if str(stage_app_parent) not in sys.path:
                    sys.path.insert(0, str(stage_app_parent))
                from maya_app.install.manager import InstallManager, resolve_active_release_app_info
                from maya_app.install.release_index import current_platform_id
                from maya_app.install.repo_identity import get_trusted_public_keys

                keys = public_keys if public_keys is not None else get_trusted_public_keys()
                activation_keys = keys
                mgr = InstallManager(
                    inst_data,
                    public_key=keys,
                    production=True,
                    expected_platform=current_platform_id(),
                    force_pure_python_crypto=eff_force_pure,
                )
                bundle_attempted = True
                plan = mgr.inspect_bundle_release_plan(staged_bundle, public_key=keys)
                bres = mgr.install_from_bundle(
                    staged_bundle,
                    public_key=keys,
                    expected_index_sha256=plan["index_canon_sha256"],
                    expected_packs=plan["packs"],
                    probe_binary=probe_binary,
                    run_native_module_check=probe_binary,
                    activation_receipt_path=activation_receipt_file,
                )
                bundle_activated = True
                bundle_release_version = bres.release_version
                activation_receipt = bres.activation_receipt
                inner_ed25519_backend = bres.ed25519_backend or mgr.last_ed25519_backend
                if isinstance(bres.probe_results, dict):
                    probe_results = dict(bres.probe_results)
                active_release_path = data_active_release

                # A18: Align staged desktop app tree byte-for-byte with verified signed active release app!
                app_info = resolve_active_release_app_info(inst_data, public_key=keys)
                if app_info:
                    signed_pkg = app_info.get("maya_app_dir")
                    wheel_p = app_info.get("wheel_path")
                    if signed_pkg and Path(signed_pkg).is_dir() and not Path(signed_pkg).is_symlink():
                        shutil.rmtree(stage_pkg)
                        shutil.copytree(
                            Path(signed_pkg),
                            stage_pkg,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.spec"),
                        )
                    elif wheel_p and Path(wheel_p).is_file() and not Path(wheel_p).is_symlink():
                        import zipfile as _zf
                        shutil.rmtree(stage_pkg)
                        stage_pkg.mkdir(parents=True, exist_ok=True)
                        with _zf.ZipFile(Path(wheel_p), "r") as zf:
                            for info_m in zf.infolist():
                                if info_m.is_dir() or not info_m.filename.startswith("maya_app/"):
                                    continue
                                rel_sub = info_m.filename[len("maya_app/"):]
                                if not rel_sub or ".." in Path(rel_sub).parts:
                                    continue
                                dst_f = stage_pkg / rel_sub
                                dst_f.parent.mkdir(parents=True, exist_ok=True)
                                dst_f.write_bytes(zf.read(info_m.filename))
            elif (payload_dir / "release").is_dir():
                raise RuntimeError(
                    "Refusing to activate unsigned payload/release without a verified signed release-bundle.zip"
                )

            # Compute exact per-file SHA-256 ownership inventory of final staged prefix files BEFORE promotion (A18)
            owned_file_hashes: Dict[str, str] = {}
            for fpath in sorted(stage_root.rglob("*")):
                if fpath.is_symlink():
                    raise RuntimeError(f"Refusing symlink in staged payload: {fpath}")
                if fpath.is_file():
                    rel = fpath.relative_to(stage_root).as_posix()
                    owned_file_hashes[rel] = _sha256_file(fpath)

            # Pre-check ownership of EVERY colliding destination path (prefix AND external shims/desktop) BEFORE mutating live state,
            # recording exact preflight-verified authorised digest (or None for expected-absent) to re-verify immediately at promotion (A30)!
            preflight_file_state: Dict[str, Optional[str]] = {}
            for rel in sorted(owned_file_hashes):
                dst = _is_safe_child_no_symlink(inst_prefix, rel)
                if dst is None:
                    raise RuntimeError(f"Refusing unsafe or symlink destination path: {rel}")
                if dst.exists():
                    if not dst.is_file():
                        raise RuntimeError(f"Refusing to overwrite non-file destination: {dst}")
                    cur_dst_sha = _sha256_file(dst)
                    expected_prior = prior_owned_files.get(rel)
                    if expected_prior:
                        if cur_dst_sha != expected_prior:
                            raise RuntimeError(
                                f"Refusing to overwrite user-modified file {rel!r} (SHA-256 differs from verified prior manifest)"
                            )
                        preflight_file_state[rel] = cur_dst_sha
                    elif legacy_migration is not None:
                        if not _is_legacy_owned_maya_file(
                            dst,
                            rel,
                            stage_root / rel,
                            legacy_migration["owned_files"],
                            prior_distribution_hashes=prior_distribution_hashes,
                        ):
                            raise RuntimeError(
                                f"Refusing to overwrite edited or unverified file {rel!r} during base schema-2/3 migration "
                                "(exact prior shipped distribution digest required). "
                                "Install side-by-side into a fresh --prefix or back up/remove the modified file first."
                            )
                        preflight_file_state[rel] = cur_dst_sha
                    else:
                        raise RuntimeError(
                            f"Refusing to overwrite unowned or modified file {rel!r} (not matching verified prior manifest)"
                        )
                else:
                    preflight_file_state[rel] = None

            # Resolve expected shim/desktop content upfront so legacy migration can check exact SHA-256 (A30).
            app_dest = inst_prefix / "app"
            runtime_dest = inst_prefix / "runtime"
            icon_dest = inst_prefix / "maya-engine.png"
            uninstaller_path = inst_prefix / "uninstall.py"
            expected_rt_py = runtime_dest / "python" / "bin" / "python3"
            planned_py_exe = (
                str(expected_rt_py.resolve())
                if has_bundled_runtime
                else str(Path(python_exe or sys.executable).resolve())
            )
            maya_bin = inst_bin / "maya"
            maya_gui_bin = inst_bin / "maya-gui"
            desktop_file = inst_desktop / "maya-engine.desktop"
            planned_maya_shim = _render_shim(app_dir=app_dest, data_dir=inst_data, python_exe=planned_py_exe, entry="main")
            planned_gui_shim = _render_shim(app_dir=app_dest, data_dir=inst_data, python_exe=planned_py_exe, entry="gui_main")
            template_path = payload_dir / "MayaEngine.desktop"
            if template_path.is_file():
                tpl = template_path.read_text(encoding="utf-8")
            else:
                tpl = (
                    "[Desktop Entry]\n"
                    "Type=Application\n"
                    "Version=1.0\n"
                    "Name=MayaEngine\n"
                    'Exec="@EXEC_PATH@" launch\n'
                    "Icon=@ICON_PATH@\n"
                    "Terminal=true\n"
                    "Categories=Utility;Development;\n"
                )
            planned_desktop_txt = tpl.replace("@EXEC_PATH@", _desktop_exec_escape(str(maya_bin))).replace(
                "@ICON_PATH@", str(icon_dest if has_icon else "maya-engine")
            )
            planned_ext_hashes = {
                "maya_bin": hashlib.sha256(planned_maya_shim.encode("utf-8")).hexdigest(),
                "maya_gui_bin": hashlib.sha256(planned_gui_shim.encode("utf-8")).hexdigest(),
                "desktop_file": hashlib.sha256(planned_desktop_txt.encode("utf-8")).hexdigest(),
            }
            preflight_ext_state: Dict[str, Optional[str]] = {}
            for ext_key, ext_path in (
                ("maya_bin", maya_bin),
                ("maya_gui_bin", maya_gui_bin),
                ("desktop_file", desktop_file),
            ):
                _assert_raw_path_no_symlinks(ext_path, label=ext_key)
                if ext_path.exists():
                    if not ext_path.is_file():
                        raise RuntimeError(f"Refusing to overwrite non-file external target: {ext_path}")
                    ext_sha = _sha256_file(ext_path)
                    prior_rec = prior_owned_ext.get(ext_key)
                    if prior_rec is not None:
                        if prior_rec[0] != str(ext_path) or ext_sha != prior_rec[1]:
                            raise RuntimeError(
                                f"Refusing to overwrite unowned or modified external file: {ext_path}"
                            )
                        preflight_ext_state[ext_key] = ext_sha
                    elif legacy_migration is not None and legacy_migration["external_paths"].get(ext_key) == str(ext_path):
                        allowed_ext_shas = {planned_ext_hashes[ext_key]}
                        if prior_distribution_hashes and _is_valid_sha256(prior_distribution_hashes.get(ext_key)):
                            allowed_ext_shas.add(prior_distribution_hashes[ext_key].strip().lower())
                        if ext_sha not in allowed_ext_shas:
                            raise RuntimeError(
                                f"Refusing to overwrite edited or unverified external file during base schema-2/3 migration: {ext_path}. "
                                "Install side-by-side into a fresh --prefix or remove the modified file first."
                            )
                        preflight_ext_state[ext_key] = ext_sha
                    else:
                        raise RuntimeError(
                            f"Refusing to overwrite unowned or modified external file: {ext_path}"
                        )
                else:
                    preflight_ext_state[ext_key] = None

            # Promote ONLY owned staged files file-by-file (A30):
            # - Persist approved old state AND planned new hash BEFORE every live mutation!
            # - Mark mutation IMMEDIATELY after live publish (BEFORE fsync or read!), then sync & compare
            #   observed bytes to the PLANNED hash (never adopting an intervening edit as installer-owned!).
            _prog(0.70, "Activating MayaEngine application files...", key="linux.progActivateApp")

            for rel in sorted(owned_file_hashes):
                src_f = stage_root / rel
                dst_f = _is_safe_child_no_symlink(inst_prefix, rel)
                if dst_f is None:
                    raise RuntimeError(f"Refusing unsafe or symlink destination path at promotion: {rel}")
                planned_sha = owned_file_hashes[rel]
                expected_pre_sha = preflight_file_state.get(rel)
                if not dst_f.parent.exists():
                    missing_dirs: List[Path] = []
                    probe_d = dst_f.parent
                    while probe_d != inst_prefix and not probe_d.exists():
                        missing_dirs.append(probe_d)
                        probe_d = probe_d.parent
                    for md in reversed(missing_dirs):
                        md.mkdir(parents=True, exist_ok=True)
                        created_new_dirs.append(md)
                if expected_pre_sha is None:
                    undo_ent: Dict[str, Any] = {
                        "kind": "new",
                        "dst": str(dst_f),
                        "bak": "",
                        "orig_sha": "",
                        "planned_sha": planned_sha,
                        "mutated": False,
                    }
                    file_undo_entries.append(undo_ent)
                    _save_file_undo_ledger()
                    def _mark_new(ent: Dict[str, Any] = undo_ent) -> None:
                        ent["mutated"] = True
                    _create_new_file_exclusive_from_src(src_f, dst_f, on_published=_mark_new)
                    _save_file_undo_ledger()
                    obs_sha = _sha256_file(dst_f)
                    if obs_sha != planned_sha:
                        raise RuntimeError(
                            f"Observed bytes for newly promoted {rel!r} ({obs_sha}) differ from planned digest ({planned_sha})"
                        )
                else:
                    if dst_f.is_symlink() or not dst_f.is_file():
                        raise RuntimeError(
                            f"Authorized file {rel!r} disappeared or became non-file after preflight verification"
                        )
                    bak_f = backup_root / "files" / rel
                    bak_f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dst_f, bak_f)
                    captured_bak_sha = _sha256_file(bak_f)
                    if captured_bak_sha != expected_pre_sha:
                        raise RuntimeError(
                            f"Refusing to overwrite file {rel!r} (changed since preflight): captured backup digest {captured_bak_sha} "
                            f"differs from preflight-approved {expected_pre_sha}"
                        )
                    if _sha256_file(dst_f) != expected_pre_sha:
                        raise RuntimeError(
                            f"Refusing to overwrite file {rel!r} that changed since preflight verification"
                        )
                    undo_ent = {
                        "kind": "replace",
                        "dst": str(dst_f),
                        "bak": str(bak_f),
                        "orig_sha": captured_bak_sha,
                        "planned_sha": planned_sha,
                        "mutated": False,
                    }
                    file_undo_entries.append(undo_ent)
                    _save_file_undo_ledger()
                    def _mark_file_rep(ent: Dict[str, Any] = undo_ent) -> None:
                        ent["mutated"] = True
                    try:
                        _replace_file_reversible_checked(
                            dst_f,
                            expected_cur_sha=expected_pre_sha,
                            planned_new_sha=planned_sha,
                            src_file=src_f,
                            on_published=_mark_file_rep,
                        )
                    except _ConcurrentExternalEditError:
                        undo_ent["kind"] = "preserved_user_edit"
                        _save_file_undo_ledger()
                        raise
                    _save_file_undo_ledger()

            # Retire obsolete files strictly owned by the prior verified manifest (A30):
            # Move atomically to a same-directory private quarantine sibling FIRST so retirement is reversible
            # until the EXACT moved bytes are verified against prior manifest digest (edits right before unlink
            # are never lost!).
            if had_prior_manifest:
                for old_rel, old_sha in sorted(prior_owned_files.items()):
                    if old_rel in owned_file_hashes:
                        continue
                    old_dst = _is_safe_child_no_symlink(inst_prefix, old_rel)
                    if old_dst is None or old_dst.is_symlink() or not old_dst.is_file():
                        continue
                    obs_quar = old_dst.parent / f".{old_dst.name}.retire.{secrets.token_hex(6)}"
                    undo_ent = {
                        "kind": "obsolete",
                        "dst": str(old_dst),
                        "bak": str(obs_quar),
                        "orig_sha": old_sha,
                        "planned_sha": "__ABSENT__",
                        "mutated": False,
                    }
                    file_undo_entries.append(undo_ent)
                    _save_file_undo_ledger()
                    os.replace(old_dst, obs_quar)
                    undo_ent["mutated"] = True
                    _save_file_undo_ledger()
                    _fsync_dir(old_dst.parent)
                    moved_sha = _sha256_file(obs_quar)
                    if moved_sha != old_sha:
                        # Exact moved file was modified externally! Restore it without replacement (preserving user edit)!
                        undo_ent["orig_sha"] = moved_sha
                        _save_file_undo_ledger()
                        _restore_file_from_backup(obs_quar, old_dst, moved_sha, expect_absent=True)
                        try:
                            obs_quar.unlink()
                        except OSError:
                            pass
                        _fsync_dir(old_dst.parent)
                        undo_ent["kind"] = "preserved_user_edit"
                        _save_file_undo_ledger()
                        continue
                    # Exact removed bytes verified == old_sha! Archive verified backup copy before unlinking quarantine.
                    bak_obs = backup_root / "obsolete" / old_rel
                    bak_obs.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(obs_quar, bak_obs)
                    if _sha256_file(bak_obs) != old_sha:
                        raise RuntimeError(f"backup copy digest mismatch for retired file {old_rel!r}")
                    undo_ent["bak"] = str(bak_obs)
                    _save_file_undo_ledger()
                    obs_quar.unlink()
                    _fsync_dir(old_dst.parent)

            # Resolve persistent installed interpreter for launchers
            installed_rt_py = runtime_dest / "python" / "bin" / "python3"
            if has_bundled_runtime and installed_rt_py.is_file():
                py_exe = str(installed_rt_py.resolve())
            else:
                py_exe = str(Path(python_exe or sys.executable).resolve())

            # Write isolated ~/.local/bin/maya and ~/.local/bin/maya-gui persisting undo BEFORE every mutation (A30)
            _prog(0.85, "Writing isolated launchers and desktop entry...", key="linux.progWriteLaunchers")
            inst_bin.mkdir(parents=True, exist_ok=True)
            planned_external_hashes: Dict[str, str] = {}
            for shim_path, entry, bak_name in (
                (maya_bin, "main", "maya_bin"),
                (maya_gui_bin, "gui_main", "maya_gui_bin"),
            ):
                _assert_raw_path_no_symlinks(shim_path, label=bak_name)
                exp_ext_sha = preflight_ext_state.get(bak_name)
                rendered_shim = _render_shim(app_dir=app_dest, data_dir=inst_data, python_exe=py_exe, entry=entry)
                planned_shim_sha = hashlib.sha256(rendered_shim.encode("utf-8")).hexdigest()
                planned_external_hashes[bak_name] = planned_shim_sha
                if exp_ext_sha is None:
                    undo_ent = {
                        "kind": "new",
                        "dst": str(shim_path),
                        "bak": "",
                        "orig_sha": "",
                        "planned_sha": planned_shim_sha,
                        "mutated": False,
                    }
                    file_undo_entries.append(undo_ent)
                    _save_file_undo_ledger()
                    def _mark_shim(ent: Dict[str, Any] = undo_ent) -> None:
                        ent["mutated"] = True
                    _atomic_write_text(shim_path, rendered_shim, executable=True, expect_absent=True, on_published=_mark_shim)
                    _save_file_undo_ledger()
                    if _sha256_file(shim_path) != planned_shim_sha:
                        raise RuntimeError(f"Observed bytes for launcher {shim_path} differ from planned digest")
                else:
                    if shim_path.is_symlink() or not shim_path.is_file():
                        raise RuntimeError(
                            f"Authorized external file {shim_path} disappeared after preflight verification"
                        )
                    bak = backup_root / bak_name
                    shutil.copy2(shim_path, bak)
                    captured_bak_sha = _sha256_file(bak)
                    if captured_bak_sha != exp_ext_sha or _sha256_file(shim_path) != exp_ext_sha:
                        raise RuntimeError(
                            f"Refusing to overwrite external file {shim_path} that changed since preflight verification"
                        )
                    undo_ent = {
                        "kind": "replace",
                        "dst": str(shim_path),
                        "bak": str(bak),
                        "orig_sha": captured_bak_sha,
                        "planned_sha": planned_shim_sha,
                        "mutated": False,
                    }
                    file_undo_entries.append(undo_ent)
                    _save_file_undo_ledger()
                    def _mark_shim_rep(ent: Dict[str, Any] = undo_ent) -> None:
                        ent["mutated"] = True
                    try:
                        _replace_file_reversible_checked(
                            shim_path,
                            expected_cur_sha=exp_ext_sha,
                            planned_new_sha=planned_shim_sha,
                            raw_bytes=rendered_shim.encode("utf-8"),
                            executable=True,
                            on_published=_mark_shim_rep,
                        )
                    except _ConcurrentExternalEditError:
                        undo_ent["kind"] = "preserved_user_edit"
                        _save_file_undo_ledger()
                        raise
                    _save_file_undo_ledger()

            # Write .desktop launcher (Terminal=true, quoted executable path) inside same rollback scope with A30 guard
            inst_desktop.mkdir(parents=True, exist_ok=True)
            _assert_raw_path_no_symlinks(desktop_file, label="desktop_file")
            exp_desk_sha = preflight_ext_state.get("desktop_file")
            template_path = payload_dir / "MayaEngine.desktop"
            if template_path.is_file():
                tpl = template_path.read_text(encoding="utf-8")
            else:
                tpl = (
                    "[Desktop Entry]\n"
                    "Type=Application\n"
                    "Version=1.0\n"
                    "Name=MayaEngine\n"
                    'Exec="@EXEC_PATH@" launch\n'
                    "Icon=@ICON_PATH@\n"
                    "Terminal=true\n"
                    "Categories=Utility;Development;\n"
                )
            rendered_desktop = tpl.replace("@EXEC_PATH@", _desktop_exec_escape(str(maya_bin))).replace(
                "@ICON_PATH@", str(icon_dest if icon_dest.is_file() else "maya-engine")
            )
            planned_desk_sha = hashlib.sha256(rendered_desktop.encode("utf-8")).hexdigest()
            planned_external_hashes["desktop_file"] = planned_desk_sha
            if exp_desk_sha is None:
                undo_ent = {
                    "kind": "new",
                    "dst": str(desktop_file),
                    "bak": "",
                    "orig_sha": "",
                    "planned_sha": planned_desk_sha,
                    "mutated": False,
                }
                file_undo_entries.append(undo_ent)
                _save_file_undo_ledger()
                def _mark_desk(ent: Dict[str, Any] = undo_ent) -> None:
                    ent["mutated"] = True
                _atomic_write_text(desktop_file, rendered_desktop, executable=True, expect_absent=True, on_published=_mark_desk)
                _save_file_undo_ledger()
                if _sha256_file(desktop_file) != planned_desk_sha:
                    raise RuntimeError(f"Observed bytes for desktop entry {desktop_file} differ from planned digest")
            else:
                if desktop_file.is_symlink() or not desktop_file.is_file():
                    raise RuntimeError(
                        f"Authorized desktop file {desktop_file} disappeared after preflight verification"
                    )
                bak_d = backup_root / "maya-engine.desktop"
                shutil.copy2(desktop_file, bak_d)
                captured_d_sha = _sha256_file(bak_d)
                if captured_d_sha != exp_desk_sha or _sha256_file(desktop_file) != exp_desk_sha:
                    raise RuntimeError(
                        f"Refusing to overwrite desktop file {desktop_file} that changed since preflight verification"
                    )
                undo_ent = {
                    "kind": "replace",
                    "dst": str(desktop_file),
                    "bak": str(bak_d),
                    "orig_sha": captured_d_sha,
                    "planned_sha": planned_desk_sha,
                    "mutated": False,
                }
                file_undo_entries.append(undo_ent)
                _save_file_undo_ledger()
                def _mark_desk_rep(ent: Dict[str, Any] = undo_ent) -> None:
                    ent["mutated"] = True
                try:
                    _replace_file_reversible_checked(
                        desktop_file,
                        expected_cur_sha=exp_desk_sha,
                        planned_new_sha=planned_desk_sha,
                        raw_bytes=rendered_desktop.encode("utf-8"),
                        executable=True,
                        on_published=_mark_desk_rep,
                    )
                except _ConcurrentExternalEditError:
                    undo_ent["kind"] = "preserved_user_edit"
                    _save_file_undo_ledger()
                    raise
                _save_file_undo_ledger()

            # A30: Record PLANNED digests (NEVER fresh post-creation re-hashes!) in owned_external so edits to
            # launcher 1 during creation of launcher 2 / desktop entry are NEVER adopted as installer-owned!
            owned_external: Dict[str, Dict[str, str]] = {
                "maya_bin": {"path": str(maya_bin), "sha256": planned_external_hashes["maya_bin"]},
                "maya_gui_bin": {"path": str(maya_gui_bin), "sha256": planned_external_hashes["maya_gui_bin"]},
                "desktop_file": {"path": str(desktop_file), "sha256": planned_external_hashes["desktop_file"]},
            }
            owned_dirs = ["app"] + (["runtime"] if runtime_dest.is_dir() else [])
            owned_files = sorted(owned_file_hashes.keys()) + ["install_manifest.json"]

            manifest = {
                "schema": 4,
                "version": "2.0.2",
                "platform": sys.platform,
                "prefix": str(inst_prefix),
                "data_dir": str(inst_data),
                "bin_dir": str(inst_bin),
                "desktop_entry": str(desktop_file),
                "runtime_bundled": bool(has_bundled_runtime),
                "python_exe": py_exe,
                "maya_bin": str(maya_bin),
                "maya_gui_bin": str(maya_gui_bin),
                "desktop_file": str(desktop_file),
                "icon_file": str(icon_dest) if icon_dest.is_file() else None,
                "uninstaller": str(uninstaller_path),
                "active_release": str(active_release_path) if active_release_path else None,
                "release_version": bundle_release_version,
                "outer_ed25519_backend": outer_ed25519_backend,
                "inner_ed25519_backend": inner_ed25519_backend,
                "probes_executed": bool(probe_results.get("probes_executed", False)),
                "probe_results": probe_results,
                "owned_dirs": owned_dirs,
                "owned_files": owned_files,
                "owned_file_hashes": owned_file_hashes,
                "owned_external": owned_external,
            }
            manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            planned_manifest_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
            # A30: Persist undo BEFORE mutating install_manifest.json, mark immediately on publish, verify against planned hash!
            if preflight_manifest_sha is None:
                undo_ent = {
                    "kind": "new",
                    "dst": str(manifest_dest),
                    "bak": "",
                    "orig_sha": "",
                    "planned_sha": planned_manifest_sha,
                    "mutated": False,
                }
                file_undo_entries.append(undo_ent)
                _save_file_undo_ledger()
                def _mark_man(ent: Dict[str, Any] = undo_ent) -> None:
                    ent["mutated"] = True
                _atomic_write_text(manifest_dest, manifest_text, executable=False, expect_absent=True, on_published=_mark_man)
                _save_file_undo_ledger()
                if _sha256_file(manifest_dest) != planned_manifest_sha:
                    raise RuntimeError("Observed bytes for new install_manifest.json differ from planned digest")
            else:
                if manifest_dest.is_symlink() or not manifest_dest.is_file():
                    raise RuntimeError("Authorized install_manifest.json disappeared after preflight verification")
                bak_m = backup_root / "install_manifest.json"
                shutil.copy2(manifest_dest, bak_m)
                captured_m_sha = _sha256_file(bak_m)
                if captured_m_sha != preflight_manifest_sha or _sha256_file(manifest_dest) != preflight_manifest_sha:
                    raise RuntimeError("Refusing to overwrite install_manifest.json that changed since preflight verification")
                undo_ent = {
                    "kind": "replace",
                    "dst": str(manifest_dest),
                    "bak": str(bak_m),
                    "orig_sha": captured_m_sha,
                    "planned_sha": planned_manifest_sha,
                    "mutated": False,
                }
                file_undo_entries.append(undo_ent)
                _save_file_undo_ledger()
                def _mark_man_rep(ent: Dict[str, Any] = undo_ent) -> None:
                    ent["mutated"] = True
                try:
                    _replace_file_reversible_checked(
                        manifest_dest,
                        expected_cur_sha=preflight_manifest_sha,
                        planned_new_sha=planned_manifest_sha,
                        raw_bytes=manifest_text.encode("utf-8"),
                        executable=False,
                        on_published=_mark_man_rep,
                    )
                except _ConcurrentExternalEditError:
                    undo_ent["kind"] = "preserved_user_edit"
                    _save_file_undo_ledger()
                    raise
                _save_file_undo_ledger()

            committed = True
            cleanup_permitted = True
            final_manifest = manifest
        except BaseException as orig_exc:
            # A04 / A30: Disable backup cleanup BEFORE any undo reads; mark activation rollback pending upfront;
            # guard EVERY read individually; undo ONLY entries verified against PLANNED hash; run isolated
            # subprocess rollback helper rooted at .rollback_helper_app; permit backup deletion ONLY on
            # explicit verified completion!
            cleanup_permitted = False
            if bundle_attempted or bundle_activated:
                activation_rollback_pending = True

            # Reconcile persisted + in-memory file undo ledger in reverse order.
            all_undo_entries: List[Dict[str, Any]] = list(file_undo_entries)
            if not all_undo_entries and file_undo_ledger_path.is_file() and not file_undo_ledger_path.is_symlink():
                try:
                    loaded_u = json.loads(file_undo_ledger_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_u, list):
                        all_undo_entries = [dict(x) for x in loaded_u if isinstance(x, dict)]
                except (OSError, ValueError) as exc:
                    restore_failed = True
                    restore_errors.append(f"corrupt file_undo.json ledger: {exc}")

            for uent in reversed(all_undo_entries):
                kind = str(uent.get("kind") or "")
                dst = Path(str(uent.get("dst") or ""))
                bak_str = str(uent.get("bak") or "")
                bak = Path(bak_str) if bak_str else None
                orig_sha = str(uent.get("orig_sha") or "")
                planned_sha = str(uent.get("planned_sha") or "")
                mutated = bool(uent.get("mutated", False))
                if not str(dst):
                    continue
                try:
                    if kind == "new":
                        exists_now = dst.exists() or dst.is_symlink()
                        if not exists_now:
                            if mutated:
                                restore_failed = True
                                restore_errors.append(
                                    f"newly promoted file {dst} missing during rollback (uncertain state)"
                                )
                            continue
                        if not mutated:
                            # Mutation was NOT confirmed; NEVER delete an unestablished competing occupant!
                            restore_failed = True
                            restore_errors.append(
                                f"file {dst} exists after unconfirmed creation; refusing deletion (uncertain state)"
                            )
                            continue
                        if dst.is_symlink() or not dst.is_file():
                            restore_failed = True
                            restore_errors.append(f"newly promoted file {dst} is symlink or non-file during rollback")
                            continue
                        # A30 / N27: Side-move the exact live occupant aside BEFORE hashing and deleting,
                        # tracking the live path across every move, directory flush, and digest read error!
                        rm_ok, _rm_retained, rm_msg = _remove_new_file_verified_linux(dst, planned_sha)
                        if not rm_ok:
                            restore_failed = True
                            restore_errors.append(rm_msg)
                            continue
                        if dst.exists() or dst.is_symlink():
                            restore_failed = True
                            restore_errors.append(f"failed to remove newly created file {dst}")
                    elif kind == "obsolete":
                        if not mutated:
                            if dst.is_file() and not dst.is_symlink() and _sha256_file(dst) == orig_sha:
                                continue
                            if dst.exists() or dst.is_symlink():
                                restore_failed = True
                                restore_errors.append(f"obsolete target {dst} changed during unconfirmed unlink; backup kept at {bak}")
                                continue
                        else:
                            if dst.exists() or dst.is_symlink():
                                restore_failed = True
                                restore_errors.append(
                                    f"preserving conflicting file {dst} appeared where obsolete file was retired; backup kept at {bak}"
                                )
                                continue
                        if bak is None:
                            restore_failed = True
                            restore_errors.append(f"missing backup path for retired file {dst}")
                            continue
                        _restore_file_from_backup(bak, dst, orig_sha, expect_absent=True)
                    elif kind == "preserved_user_edit":
                        continue
                    elif kind == "replace":
                        if dst.is_symlink() or not dst.is_file():
                            restore_failed = True
                            restore_errors.append(
                                f"replaced target {dst} missing or symlinked during rollback; backup kept at {bak}"
                            )
                            continue
                        cur_dst_sha = _sha256_file(dst)
                        if (not mutated) and cur_dst_sha == orig_sha:
                            # Replacement never occurred; original file intact.
                            continue
                        if (not mutated) and cur_dst_sha != orig_sha:
                            restore_failed = True
                            restore_errors.append(
                                f"preserving modified file {dst} after unconfirmed replace; backup kept at {bak}"
                            )
                            continue
                        if cur_dst_sha != planned_sha:
                            restore_failed = True
                            restore_errors.append(
                                f"preserving modified file {dst} during rollback (digest differs from planned digest); backup kept at {bak}"
                            )
                            continue
                        if bak is None:
                            restore_failed = True
                            restore_errors.append(f"missing backup path for {dst}")
                            continue
                        _restore_file_from_backup(bak, dst, orig_sha, expected_current_sha=planned_sha)
                except OSError as exc:
                    restore_failed = True
                    restore_errors.append(f"failed rollback for {dst}: {exc}")

            if bundle_attempted or bundle_activated:
                receipt_to_use_path: Optional[Path] = None
                if activation_receipt_file.is_file() and not activation_receipt_file.is_symlink():
                    try:
                        loaded_r = json.loads(activation_receipt_file.read_text(encoding="utf-8"))
                        if isinstance(loaded_r, dict):
                            receipt_to_use_path = activation_receipt_file
                        else:
                            restore_failed = True
                            restore_errors.append(f"malformed persisted activation_receipt at {activation_receipt_file}")
                    except (OSError, ValueError) as exc:
                        restore_failed = True
                        restore_errors.append(f"corrupt persisted activation_receipt at {activation_receipt_file}: {exc}")
                elif isinstance(activation_receipt, dict):
                    try:
                        _atomic_write_text(
                            activation_receipt_file,
                            json.dumps(activation_receipt, indent=2, sort_keys=True) + "\n",
                        )
                        receipt_to_use_path = activation_receipt_file
                    except OSError as exc:
                        restore_failed = True
                        restore_errors.append(f"failed persisting in-memory activation_receipt: {exc}")

                if receipt_to_use_path is None:
                    try:
                        cur_a_sha = (
                            _sha256_file(data_active_release)
                            if data_active_release.is_file() and not data_active_release.is_symlink()
                            else None
                        )
                    except OSError as exc:
                        cur_a_sha = "__UNREADABLE__"
                        restore_failed = True
                        restore_errors.append(f"failed inspecting active_release.json: {exc}")
                    if (not bundle_activated) and cur_a_sha == pre_active_sha:
                        activation_rollback_pending = False
                    else:
                        restore_failed = True
                        restore_errors.append(
                            "missing activation_receipt after attempted activation while active_release state is uncertain"
                        )
                else:
                    try:
                        # A04: Execute rollback in a FRESH Python subprocess rooted at .rollback_helper_app!
                        # Authorize cleanup ONLY on verified restoration, confirmed prior state, or demonstrable valid supersession!
                        rb_outcome = _run_isolated_activation_rollback(receipt_to_use_path)
                        if (
                            isinstance(rb_outcome, dict)
                            and rb_outcome.get("classified") is True
                            and rb_outcome.get("cleanup_authorized") is True
                        ):
                            activation_rollback_pending = False
                        else:
                            restore_failed = True
                            restore_errors.append(
                                f"activation rollback did not authorize cleanup (outcome={rb_outcome!r}); "
                                f"preserving receipt at {receipt_to_use_path} and rollback helper"
                            )
                    except BaseException as exc:
                        restore_failed = True
                        restore_errors.append(f"failed to restore active_release.json: {exc}")

            for d in reversed(created_new_dirs):
                try:
                    if d.is_dir() and not any(d.iterdir()):
                        d.rmdir()
                except OSError:
                    pass

            if restore_failed or activation_rollback_pending:
                cleanup_permitted = False
                try:
                    (backup_root / "RECOVERY.json").write_text(
                        json.dumps(
                            {
                                "error": str(orig_exc),
                                "backup_root": str(backup_root),
                                "activation_rollback_pending": activation_rollback_pending,
                                "restore_errors": restore_errors,
                            },
                            indent=2,
                            sort_keys=True,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                except OSError:
                    pass
                raise RuntimeError(
                    f"Install failed ({orig_exc}) and rollback was incomplete; recovery backup retained at {backup_root}: "
                    + "; ".join(restore_errors)
                ) from orig_exc
            cleanup_permitted = True
            raise
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)
            if cleanup_permitted:
                shutil.rmtree(backup_root, ignore_errors=True)
        # A04: Keep final progress callback strictly OUTSIDE the committed/rollback cleanup boundary!
        _prog(1.0, "MayaEngine 2.0.2 installed cleanly.", key="linux.progDone")
        assert final_manifest is not None
        return final_manifest
    finally:
        _release_flock(prefix_lock_fd)


def _allowed_purge_data_roots(inst_prefix: Path) -> List[Path]:
    """Independently compute authorised data roots for --purge-user-data (never trust arbitrary manifest paths, P0-D2)."""
    roots = [inst_prefix.resolve(), _default_prefix().resolve()]
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local" / "share")
    roots.append((base / "maya").resolve())
    env_dd = os.environ.get("MAYA_DATA_DIR", "").strip()
    if env_dd:
        try:
            roots.append(_assert_raw_path_no_symlinks(Path(env_dd), label="MAYA_DATA_DIR").resolve())
        except RuntimeError:
            pass
    return roots


def uninstall_maya_linux(
    *,
    prefix: Optional[Path] = None,
    purge_user_data: bool = False,
    purge_models: bool = False,
) -> Dict[str, Any]:
    """Remove ONLY ledger-verified owned files under prefix lock, preserving pre-existing/unowned files, recovery backups, and user models (A30 / N08 / N09 / P0-D2)."""
    inst_prefix = _assert_raw_path_no_symlinks(prefix or _default_prefix(), label="prefix")
    prefix_lock_p = _is_safe_child_no_symlink(inst_prefix, ".prefix.lock")
    if prefix_lock_p is None:
        raise RuntimeError(f"Refusing uninstall through unsafe prefix lock path under {inst_prefix}")
    prefix_lock_fd = _acquire_inode_verified_flock(prefix_lock_p)
    try:
        manifest_path = inst_prefix / "install_manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise RuntimeError(
                f"Refusing to uninstall {inst_prefix}: verified install_manifest.json ownership ledger is missing or symlinked."
            )

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Refusing to uninstall {inst_prefix}: invalid install_manifest.json ledger: {exc}") from exc

        if not isinstance(manifest, dict) or not isinstance(manifest.get("owned_file_hashes"), dict):
            raise RuntimeError(
                f"Refusing to uninstall {inst_prefix}: install_manifest.json missing owned_file_hashes ledger."
            )

        owned_file_hashes: Dict[str, str] = {}
        for rel, expected_sha in manifest["owned_file_hashes"].items():
            if not isinstance(rel, str) or not _is_valid_sha256(expected_sha):
                raise RuntimeError(
                    f"Refusing to uninstall {inst_prefix}: missing or invalid SHA-256 hash for {rel!r} in ledger."
                )
            owned_file_hashes[rel] = expected_sha.strip().lower()
        if not owned_file_hashes:
            raise RuntimeError(f"Refusing to uninstall {inst_prefix}: install_manifest.json owned_file_hashes is empty.")

        # A31: Validate ALL planned purge side effects UP FRONT BEFORE unlinking any files or install_manifest.json!
        validated_purge_data_dir: Optional[Path] = None
        if purge_user_data:
            raw_data_dir = manifest.get("data_dir")
            if isinstance(raw_data_dir, str) and raw_data_dir.strip():
                owned_data_dir = _assert_raw_path_no_symlinks(Path(raw_data_dir), label="data_dir")
                allowed_roots = _allowed_purge_data_roots(inst_prefix)
                if owned_data_dir.resolve() not in allowed_roots:
                    raise RuntimeError(
                        f"Refusing to purge unverified data_dir {owned_data_dir} recorded in manifest."
                    )
                validated_purge_data_dir = owned_data_dir
            else:
                validated_purge_data_dir = inst_prefix

        removed: List[str] = []
        skipped_unowned: List[str] = []
        preserved_recovery_backups: List[str] = []

        allowed_bin_names = {"maya", "maya-gui"}
        allowed_desktop_names = {"maya-engine.desktop"}
        owned_ext = manifest.get("owned_external") if isinstance(manifest.get("owned_external"), dict) else {}
        for key, allowed_names in (
            ("maya_bin", allowed_bin_names),
            ("maya_gui_bin", allowed_bin_names),
            ("desktop_file", allowed_desktop_names),
        ):
            rec = owned_ext.get(key)
            if not isinstance(rec, dict):
                continue
            raw = rec.get("path")
            expected_sha = rec.get("sha256")
            if not isinstance(raw, str) or not raw or not _is_valid_sha256(expected_sha):
                if isinstance(raw, str) and raw:
                    skipped_unowned.append(raw)
                continue
            try:
                p = _assert_raw_path_no_symlinks(Path(raw), label=key)
            except RuntimeError:
                skipped_unowned.append(raw)
                continue
            if p.name not in allowed_names:
                skipped_unowned.append(str(p))
                continue
            if p.is_file():
                if _sha256_file(p) != expected_sha.strip().lower():
                    skipped_unowned.append(str(p))
                    continue
                p.unlink()
                removed.append(str(p))

        # A31: Remove ONLY verified owned files (deferring uninstall.py until AFTER late purge succeeds so retry stays runnable!).
        deferred_uninstaller_sha: Optional[str] = None
        for rel, expected_sha in sorted(owned_file_hashes.items()):
            if rel == "uninstall.py":
                deferred_uninstaller_sha = expected_sha
                continue
            target = _is_safe_child_no_symlink(inst_prefix, rel)
            if target is None:
                skipped_unowned.append(rel)
                continue
            if not target.exists():
                continue
            if not target.is_file():
                skipped_unowned.append(rel)
                continue
            if _sha256_file(target) != expected_sha:
                skipped_unowned.append(rel)
                continue
            target.unlink()
            removed.append(str(target))

        # Clean ONLY compiled Python bytecode (*.pyc/*.pyo) inside __pycache__ under owned_dirs, then prune empty dirs.
        allowed_owned_dirs = {"app", "runtime"}
        raw_owned_dirs = manifest.get("owned_dirs") if isinstance(manifest.get("owned_dirs"), list) else []
        for rel_dir in raw_owned_dirs:
            if rel_dir not in allowed_owned_dirs:
                continue
            root_sub = _is_safe_child_no_symlink(inst_prefix, str(rel_dir))
            if root_sub is None or not root_sub.is_dir():
                continue
            for dirpath, _dirnames, filenames in os.walk(root_sub, topdown=False, followlinks=False):
                dp = Path(dirpath)
                if dp.is_symlink():
                    continue
                if dp.name == "__pycache__":
                    for fn in filenames:
                        if fn.endswith((".pyc", ".pyo")):
                            fp = dp / fn
                            if fp.is_file() and not fp.is_symlink():
                                try:
                                    fp.unlink()
                                    removed.append(str(fp))
                                except OSError:
                                    pass
                try:
                    if not any(dp.iterdir()):
                        dp.rmdir()
                        removed.append(str(dp))
                except OSError:
                    pass

        # N08: Explicitly preserve unresolved recovery backup directories (containing RECOVERY.json).
        for rec_cand in sorted(inst_prefix.glob(".backup-install-*")):
            if rec_cand.is_dir() and not rec_cand.is_symlink() and (rec_cand / "RECOVERY.json").is_file():
                preserved_recovery_backups.append(str(rec_cand))

        models_preserved = True
        runtime_data_preserved = not purge_user_data
        fsync_unsupported_fallbacks: List[str] = []
        if purge_user_data and validated_purge_data_dir is not None:
            # N08 / N09: Coordinate purge under an inode-verified shared .install.lock, durably retire ALL
            # centralized journal/receipt/temp files (BOTH single-dot and double-dot!) with STRICT _fsync_dir
            # and strict os.scandir enumeration BEFORE deleting any purge targets, and NEVER unlink .install.lock!
            import fnmatch as _fnmatch

            lock_p = _is_safe_child_no_symlink(validated_purge_data_dir, ".install.lock")
            if lock_p is None:
                raise RuntimeError(f"Refusing purge through unsafe lock path under {validated_purge_data_dir}")
            lock_fd = _acquire_inode_verified_flock(lock_p)
            try:
                exact_txn_names = (
                    ".pending_commit.json",
                    ".prepared_activation_receipt.json",
                    "activation_receipt.json",
                )
                tmp_txn_globs = (
                    ".pending_commit.json.tmp.*",
                    "..pending_commit.json.tmp.*",
                    ".prepared_activation_receipt.json.tmp.*",
                    "..prepared_activation_receipt.json.tmp.*",
                    ".activation_receipt.json.tmp.*",
                    "activation_receipt.json.tmp.*",
                )
                exact_set = set(exact_txn_names)
                # 1. Strict enumeration + durable retirement of all transaction journals, receipts, and temp files FIRST!
                try:
                    dir_entries = sorted(os.scandir(validated_purge_data_dir), key=lambda e: e.name)
                except OSError as exc:
                    raise RuntimeError(
                        f"Failed enumerating transaction artifacts in {validated_purge_data_dir} before purge: {exc}"
                    ) from exc
                for ent in dir_entries:
                    ename = ent.name
                    if ename in exact_set or any(_fnmatch.fnmatchcase(ename, pat) for pat in tmp_txn_globs):
                        tp = validated_purge_data_dir / ename
                        if tp.is_symlink() or tp.is_file():
                            tp.unlink()
                            removed.append(str(tp))
                        else:
                            raise RuntimeError(f"Unexpected non-file transaction artifact during purge: {tp}")
                # Strict parent dir fsync BEFORE target deletion (aborts purge on denied access or I/O error, N08)!
                _fsync_dir(validated_purge_data_dir, report_unsupported=fsync_unsupported_fallbacks)
                try:
                    post_names = [e.name for e in os.scandir(validated_purge_data_dir)]
                except OSError as exc:
                    raise RuntimeError(
                        f"Failed post-retirement verification scan in {validated_purge_data_dir}: {exc}"
                    ) from exc
                for ename in post_names:
                    if ename in exact_set or any(_fnmatch.fnmatchcase(ename, pat) for pat in tmp_txn_globs):
                        raise RuntimeError(
                            f"Failed to retire transaction artifact {ename!r} before purge; aborting target deletion"
                        )

                # 2. Delete purge targets while holding .install.lock (preserving unresolved recovery backups).
                purge_list = [
                    "releases",
                    "release_meta",
                    "active",
                    "downloads",
                    "cache",
                    "logs",
                    "config",
                    "quarantine",
                    "active_release.json",
                    "library.json",
                ]
                if purge_models:
                    purge_list.append("models")
                for rel in purge_list:
                    target = _is_safe_child_no_symlink(validated_purge_data_dir, rel)
                    if target is None or not target.exists():
                        continue
                    if target.is_dir():
                        shutil.rmtree(target)
                        removed.append(str(target))
                        if rel == "models":
                            models_preserved = False
                    elif target.is_file():
                        target.unlink()
                        removed.append(str(target))
                _fsync_dir(validated_purge_data_dir, report_unsupported=fsync_unsupported_fallbacks)
            finally:
                _release_flock(lock_fd)
            # N09: Keep .install.lock in place (NEVER unlink active lock file during purge)!

        # A31: Remove the uninstaller script and ownership ledger VERY LAST after all files and optional purge succeed!
        if deferred_uninstaller_sha is not None:
            uninst_target = _is_safe_child_no_symlink(inst_prefix, "uninstall.py")
            if uninst_target is not None and uninst_target.is_file() and not uninst_target.is_symlink():
                if _sha256_file(uninst_target) == deferred_uninstaller_sha:
                    uninst_target.unlink()
                    removed.append(str(uninst_target))
                else:
                    skipped_unowned.append("uninstall.py")
        if manifest_path.is_file() and not manifest_path.is_symlink():
            manifest_path.unlink()
            removed.append(str(manifest_path))

        return {
            "ok": True,
            "prefix": str(inst_prefix),
            "removed": removed,
            "skipped_unowned": skipped_unowned,
            "preserved_recovery_backups": preserved_recovery_backups,
            "fsync_unsupported_fallbacks": fsync_unsupported_fallbacks,
            "runtime_data_preserved": runtime_data_preserved,
            "user_models_preserved": models_preserved,
        }
    finally:
        _release_flock(prefix_lock_fd)


def _can_use_gui() -> bool:
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    try:
        import tkinter  # noqa: F401
        return True
    except Exception:
        return False


def run_gui_installer(
    *,
    payload_dir: Path,
    prefix: Optional[Path] = None,
    bin_dir: Optional[Path] = None,
    desktop_dir: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    locale_tag: Optional[str] = None,
    catalog: Optional[Dict[str, str]] = None,
) -> int:
    """Graphical progress, recovery, and launch workflow using a thread-safe queue polled by Tk (P0-D2 / R3-07 / L2)."""
    import tkinter as tk
    from tkinter import ttk

    eff_lang = locale_tag or _linux_detect_locale(None)
    cat = dict(catalog) if catalog is not None else _load_linux_locale_catalog(eff_lang)

    root = tk.Tk()
    root.title(_linux_t(cat, "linux.guiTitle"))
    root.geometry("540x280")
    root.configure(bg="#11101a")

    status_var = tk.StringVar(value=_linux_t(cat, "linux.guiReady"))
    prog_var = tk.DoubleVar(value=0.0)
    result_holder: Dict[str, Any] = {"rc": 1, "manifest": None}
    worker_holder: Dict[str, Optional[threading.Thread]] = {"thread": None}
    ev_queue: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
    close_requested = {"flag": False}

    frame = tk.Frame(root, bg="#11101a", padx=20, pady=18)
    frame.pack(fill="both", expand=True)
    tk.Label(frame, text="MayaEngine 2.0.2", fg="#f3f1ff", bg="#11101a", font=("TkDefaultFont", 15, "bold")).pack(anchor="w")
    tk.Label(frame, textvariable=status_var, fg="#c9c3e6", bg="#11101a", wraplength=490, justify="left").pack(anchor="w", pady=(10, 12))
    bar = ttk.Progressbar(frame, variable=prog_var, maximum=100.0, length=480)
    bar.pack(fill="x", pady=(0, 16))

    btn_row = tk.Frame(frame, bg="#11101a")
    btn_row.pack(fill="x")
    launch_btn = tk.Button(btn_row, text=_linux_t(cat, "linux.guiLaunch"), state="disabled")
    retry_btn = tk.Button(btn_row, text=_linux_t(cat, "linux.guiRetry"), state="disabled")

    def _finish_close_if_stopped() -> None:
        t = worker_holder.get("thread")
        if t is None or not t.is_alive():
            if t is not None:
                t.join(timeout=0.0)
            root.destroy()

    def _request_close() -> None:
        close_requested["flag"] = True
        t = worker_holder.get("thread")
        if t is not None and t.is_alive():
            status_var.set(_linux_t(cat, "linux.guiClosing"))
            close_btn.configure(state="disabled")
            return
        _finish_close_if_stopped()

    close_btn = tk.Button(btn_row, text=_linux_t(cat, "linux.guiClose"), command=_request_close)
    launch_btn.pack(side="left")
    retry_btn.pack(side="left", padx=(8, 0))
    close_btn.pack(side="right")
    root.protocol("WM_DELETE_WINDOW", _request_close)

    def _launch_installed() -> None:
        m = result_holder.get("manifest")
        if m and m.get("maya_gui_bin"):
            cmd = [m["maya_gui_bin"], "launch"]
            if eff_lang:
                cmd.extend(["--lang", eff_lang])
            subprocess.Popen(cmd)
        _request_close()

    launch_btn.configure(command=_launch_installed)

    def _run_worker() -> None:
        ev_queue.put(("started", None))
        try:
            manifest = install_maya_linux(
                payload_dir=payload_dir,
                prefix=prefix,
                bin_dir=bin_dir,
                desktop_dir=desktop_dir,
                data_dir=data_dir,
                on_progress=lambda p, msg: ev_queue.put(("progress", (p, msg))),
                catalog=cat,
            )
            result_holder["manifest"] = manifest
            result_holder["rc"] = 0
            ev_queue.put(("done", manifest))
        except BaseException as exc:
            result_holder["rc"] = 1
            ev_queue.put(("error", str(exc)))

    def _start_worker() -> None:
        prev = worker_holder.get("thread")
        if prev is not None and prev.is_alive():
            return
        t = threading.Thread(target=_run_worker, daemon=False, name="maya-linux-installer-worker")
        worker_holder["thread"] = t
        t.start()

    def _poll_events() -> None:
        while True:
            try:
                kind, payload = ev_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "started":
                retry_btn.configure(state="disabled")
                close_btn.configure(state="disabled")
            elif kind == "progress":
                p, msg = payload
                prog_var.set(float(p) * 100.0)
                status_var.set(str(msg))
            elif kind == "done":
                prog_var.set(100.0)
                status_var.set(_linux_t(cat, "linux.guiInstalled", path=payload["prefix"]))
                launch_btn.configure(state="normal")
                close_btn.configure(state="normal")
            elif kind == "error":
                status_var.set(_linux_t(cat, "linux.guiFailed", error=payload))
                retry_btn.configure(state="normal")
                close_btn.configure(state="normal")
        if close_requested["flag"]:
            t = worker_holder.get("thread")
            if t is None or not t.is_alive():
                _finish_close_if_stopped()
                return
        root.after(50, _poll_events)

    retry_btn.configure(command=_start_worker)
    root.after(50, _poll_events)
    root.after(100, _start_worker)
    try:
        root.mainloop()
    finally:
        t = worker_holder.get("thread")
        if t is not None and t.is_alive():
            t.join()
    return int(result_holder["rc"])


_LINUX_SUPPORTED_LOCALES: Tuple[str, ...] = ("en", "pt-BR", "zh-CN", "ja", "es", "de")
_LINUX_LOCALE_LOWER: Dict[str, str] = {tag.lower(): tag for tag in _LINUX_SUPPORTED_LOCALES}
_LINUX_INTERP_RE = re.compile(r"\{([A-Za-z_][A-Za-z_0-9]*)\}")
_LINUX_FALLBACK_STRINGS: Dict[str, str] = {
    "setup.langHelp": "Language for setup and installation messages",
    "setup.badLanguage": "Unsupported language. Choose one of {languages}.",
    "linux.missing": "Installer payload missing app/maya_app under {path}",
    "linux.unsigned": "Refusing to activate unsigned pre-staged release without signed_index.json or release-bundle.zip",
    "linux.description": "MayaEngine v{version} per-user Linux installer & uninstaller",
    "linux.payload": "Extracted payload directory",
    "linux.prefix": "Install prefix (default: ~/.local/share/maya-engine)",
    "linux.bin": "Bin directory for maya shim (default: ~/.local/bin)",
    "linux.desktopDir": "Desktop entry directory",
    "linux.data": "Per-user Maya data directory",
    "linux.uninstall": "Uninstall MayaEngine (preserves user models)",
    "linux.purge": "Also remove releases/config/logs on uninstall",
    "linux.purgeModels": "With --purge-user-data, also remove downloaded models/",
    "linux.noProbe": "Skip native binary probe during isolated bundle testing",
    "linux.forcePureEd25519": "Force pure-Python RFC 8032 Ed25519 verification",
    "linux.devPublicKey": "Developer/test Ed25519 public key hex (requires isolated --data-dir)",
    "linux.headless": "Run without GUI prompts",
    "linux.gui": "Require graphical installer UI (fail if display/Tkinter unavailable)",
    "linux.json": "Print JSON summary",
    "linux.guiUnavailable": "ERROR: --gui requested but no desktop display or Tkinter runtime is available.",
    "linux.devKeyRequiresIsolated": "ERROR: --dev-public-key requires an isolated --data-dir outside the default live root.",
    "linux.removed.one": "MayaEngine uninstalled from {path} ({count} item removed).",
    "linux.removed.other": "MayaEngine uninstalled from {path} ({count} items removed).",
    "linux.installed": "MayaEngine 2.0.2 installed cleanly to {path}",
    "linux.cli": "CLI: {path}",
    "linux.desktop": "Desktop: {path}",
    "linux.guiTitle": "MayaEngine 2.0.2 Installer",
    "linux.guiReady": "Ready to install MayaEngine 2.0.2 per-user.",
    "linux.guiLaunch": "Launch MayaEngine",
    "linux.guiRetry": "Retry",
    "linux.guiClose": "Close",
    "linux.guiClosing": "Waiting for active install transaction to finish cleanly...",
    "linux.guiInstalled": "Installed to {path}.",
    "linux.guiFailed": "Install failed (previous install preserved): {error}",
    "linux.progStageApp": "Staging MayaEngine application and resources...",
    "linux.progStageRuntime": "Staging bundled private Python runtime...",
    "linux.progVerifyBundle": "Verifying and activating signed release bundle...",
    "linux.progActivateApp": "Activating MayaEngine application files...",
    "linux.progWriteLaunchers": "Writing isolated launchers and desktop entry...",
    "linux.progDone": "MayaEngine 2.0.2 installed cleanly.",
}


def _linux_match_locale(raw: Optional[str]) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    for sep in (".", "@"):
        if sep in text:
            text = text.split(sep, 1)[0]
    cleaned = text.strip().replace("_", "-")
    if not cleaned:
        return None
    low = cleaned.lower()
    if low in ("c", "posix"):
        return "en"
    if low in _LINUX_LOCALE_LOWER:
        return _LINUX_LOCALE_LOWER[low]
    parts = [p for p in low.split("-") if p]
    if not parts:
        return None
    primary, rest = parts[0], parts[1:]
    if primary == "zh":
        if any(p in ("hant", "tw", "hk", "mo") for p in rest):
            return None
        if not rest or any(p in ("hans", "cn", "sg") for p in rest):
            return "zh-CN"
        return None
    if primary == "pt":
        return "pt-BR"
    if primary in ("en", "ja", "es", "de"):
        return primary
    return None


def _linux_preparse_lang(argv: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
    selected: Optional[str] = None
    it = iter(argv)
    for item in it:
        if item == "--":
            break
        if item == "--lang":
            nxt = next(it, None)
            if nxt is None:
                return None, ""
            selected = nxt
        elif item.startswith("--lang="):
            selected = item[len("--lang="):]
    if selected is None:
        return None, None
    key = selected.strip().replace("_", "-").lower()
    resolved = _LINUX_LOCALE_LOWER.get(key)
    return (resolved, None) if resolved is not None else (None, selected)


def _linux_detect_locale(cli_lang: Optional[str]) -> str:
    if cli_lang:
        return cli_lang
    prefs: List[str] = []
    lc_all = (os.environ.get("LC_ALL") or "").strip()
    if lc_all:
        prefs.append(lc_all)
    else:
        lc_msg = (os.environ.get("LC_MESSAGES") or "").strip()
        lang = (os.environ.get("LANG") or "").strip()
        eff = lc_msg or lang
        if eff.lower() not in ("c", "posix"):
            for item in (os.environ.get("LANGUAGE") or "").split(":"):
                if item.strip():
                    prefs.append(item.strip())
        if lc_msg:
            prefs.append(lc_msg)
        if lang:
            prefs.append(lang)
    for pref in prefs:
        matched = _linux_match_locale(pref)
        if matched:
            return matched
    return "en"


def _load_linux_locale_catalog(tag: str) -> Dict[str, str]:
    """Load locale JSON strictly relative to THIS installer script (never importing user payload code, 3A)."""
    base = dict(_LINUX_FALLBACK_STRINGS)
    script_dir = Path(__file__).resolve().parent
    candidate_dirs = [
        script_dir / "app" / "maya_app" / "locales",
        script_dir.parent.parent / "maya_app" / "locales",
    ]
    for ldir in candidate_dirs:
        if ldir.is_symlink() or not ldir.is_dir():
            continue
        en_file = ldir / "en.json"
        if en_file.is_file() and not en_file.is_symlink():
            try:
                en_doc = json.loads(en_file.read_bytes().decode("utf-8", errors="strict"))
                if isinstance(en_doc, dict):
                    for k, v in en_doc.items():
                        if isinstance(k, str) and isinstance(v, str):
                            base[k] = v
            except Exception:
                pass
        if tag != "en":
            t_file = ldir / f"{tag}.json"
            if t_file.is_file() and not t_file.is_symlink():
                try:
                    t_doc = json.loads(t_file.read_bytes().decode("utf-8", errors="strict"))
                    if isinstance(t_doc, dict):
                        for k, v in t_doc.items():
                            if isinstance(k, str) and isinstance(v, str):
                                base[k] = v
                except Exception:
                    pass
        break
    return base


def _linux_t(cat: Dict[str, str], key: str, **values: Any) -> str:
    tmpl = cat.get(key, _LINUX_FALLBACK_STRINGS.get(key, key))
    if not values or "{" not in tmpl:
        return tmpl
    return _LINUX_INTERP_RE.sub(
        lambda m: str(values[m.group(1)]) if m.group(1) in values and values[m.group(1)] is not None else m.group(0),
        tmpl,
    )


def _linux_plural_removed(tag: str, cat: Dict[str, str], path_str: str, count: int) -> str:
    n = abs(int(count))
    if tag in ("ja", "zh-CN"):
        key = "linux.removed.other"
    elif tag == "pt-BR":
        key = "linux.removed.one" if n in (0, 1) else "linux.removed.other"
    else:
        key = "linux.removed.one" if n == 1 else "linux.removed.other"
    return _linux_t(cat, key, path=path_str, count=n)


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    cli_lang, bad_lang = _linux_preparse_lang(raw_argv)
    eff_lang = _linux_detect_locale(cli_lang)
    # Load all localized strings BEFORE any uninstall removes app files (3A)!
    cat = _load_linux_locale_catalog(eff_lang)
    if bad_lang is not None:
        print(_linux_t(cat, "setup.badLanguage", languages=", ".join(_LINUX_SUPPORTED_LOCALES)), file=sys.stderr)
        return 2

    version = os.environ.get("MAYA_INSTALLER_VERSION")
    if not version:
        source_version = Path(__file__).resolve().parents[2] / "VERSION"
        version = source_version.read_text(encoding="utf-8").strip() if source_version.is_file() else "2.0.2"
    # Older locale catalogs have a literal version in the success message.
    cat["linux.installed"] = re.sub(r"^MayaEngine [0-9]+\.[0-9]+\.[0-9]+", "MayaEngine {version}",
                                     cat["linux.installed"])
    ap = argparse.ArgumentParser(description=_linux_t(cat, "linux.description", version=version))
    ap.add_argument("--lang", default=None, help=_linux_t(cat, "setup.langHelp"))
    ap.add_argument("--payload-dir", default=str(Path(__file__).resolve().parent), help=_linux_t(cat, "linux.payload"))
    ap.add_argument("--prefix", default=None, help=_linux_t(cat, "linux.prefix"))
    ap.add_argument("--bin-dir", default=None, help=_linux_t(cat, "linux.bin"))
    ap.add_argument("--desktop-dir", default=None, help=_linux_t(cat, "linux.desktopDir"))
    ap.add_argument("--data-dir", default=None, help=_linux_t(cat, "linux.data"))
    ap.add_argument("--uninstall", action="store_true", help=_linux_t(cat, "linux.uninstall"))
    ap.add_argument("--purge-user-data", action="store_true", help=_linux_t(cat, "linux.purge"))
    ap.add_argument("--purge-models", action="store_true", help=_linux_t(cat, "linux.purgeModels"))
    ap.add_argument("--no-probe", action="store_true", help=_linux_t(cat, "linux.noProbe"))
    ap.add_argument("--force-pure-ed25519", action="store_true", help=_linux_t(cat, "linux.forcePureEd25519"))
    ap.add_argument("--dev-public-key", default=None, help=_linux_t(cat, "linux.devPublicKey"))
    ap.add_argument("--headless", action="store_true", help=_linux_t(cat, "linux.headless"))
    ap.add_argument("--gui", action="store_true", help=_linux_t(cat, "linux.gui"))
    ap.add_argument("--json", action="store_true", dest="json_out", help=_linux_t(cat, "linux.json"))
    ns = ap.parse_args(raw_argv)

    if ns.uninstall or Path(__file__).name.startswith("uninstall"):
        res = uninstall_maya_linux(
            prefix=Path(ns.prefix) if ns.prefix else (Path(__file__).resolve().parent if Path(__file__).name.startswith("uninstall") else None),
            purge_user_data=ns.purge_user_data,
            purge_models=bool(ns.purge_user_data and ns.purge_models),
        )
        if ns.json_out:
            print(json.dumps(res, indent=2, sort_keys=True))
        else:
            print(_linux_plural_removed(eff_lang, cat, str(res["prefix"]), len(res["removed"])))
        return 0

    if ns.gui and not _can_use_gui():
        print(_linux_t(cat, "linux.guiUnavailable"), file=sys.stderr)
        return 2
    if ns.gui and not ns.headless and not ns.json_out:
        return run_gui_installer(
            payload_dir=Path(ns.payload_dir),
            prefix=Path(ns.prefix) if ns.prefix else None,
            bin_dir=Path(ns.bin_dir) if ns.bin_dir else None,
            desktop_dir=Path(ns.desktop_dir) if ns.desktop_dir else None,
            data_dir=Path(ns.data_dir) if ns.data_dir else None,
            locale_tag=eff_lang,
            catalog=cat,
        )

    dev_keys = None
    if ns.dev_public_key:
        eff_dd = Path(ns.data_dir) if ns.data_dir else (Path(ns.prefix) if ns.prefix else _default_prefix())
        if eff_dd.resolve() == _default_prefix().resolve():
            print(_linux_t(cat, "linux.devKeyRequiresIsolated"), file=sys.stderr)
            return 2
        dev_keys = [bytes.fromhex(p.strip()) for p in str(ns.dev_public_key).split(",") if p.strip()]

    res = install_maya_linux(
        payload_dir=Path(ns.payload_dir),
        prefix=Path(ns.prefix) if ns.prefix else None,
        bin_dir=Path(ns.bin_dir) if ns.bin_dir else None,
        desktop_dir=Path(ns.desktop_dir) if ns.desktop_dir else None,
        data_dir=Path(ns.data_dir) if ns.data_dir else None,
        public_keys=dev_keys,
        probe_binary=not ns.no_probe,
        force_pure_ed25519=(True if ns.force_pure_ed25519 else None),
        catalog=cat,
    )
    if ns.json_out:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        print(_linux_t(cat, "linux.installed", version=version, path=res["prefix"]))
        print("  " + _linux_t(cat, "linux.cli", path=res["maya_bin"]))
        print("  " + _linux_t(cat, "linux.desktop", path=res["desktop_file"]))
        if res.get("outer_ed25519_backend") or res.get("inner_ed25519_backend"):
            print(
                f"  Ed25519: outer={res.get('outer_ed25519_backend') or 'none'} "
                f"inner={res.get('inner_ed25519_backend') or 'none'}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
