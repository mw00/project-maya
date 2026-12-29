"""maya.py --import-model <folder>: model files downloaded some other way (a download manager, a browser, a copy from
another PC, a Hugging Face cache) are found by what they are, not by what they are called.

A file matches a published file when its size is the published size (files whose size is not listed: a GGUF) and its
sha256 is the published one - whatever its name or folder.  Matched files are moved (same drive) or copied (another
drive, or a Hugging Face cache link) into the folder layout the setup uses, and recorded as verified.  Nothing that did
not match is touched, and nothing is deleted: a move leaves no old copy, a copy leaves the original.

The catalog is a list of dicts: {"label": the model's folder (relative to the models folder), "rel": the file's place
(relative to the models folder), "size": bytes or None, "sha": [lowercase sha256, ...]}.  No GPU, no network.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path

VERIFIED = ".maya-verified.json"          # the same record maya.py keeps: a file whose sha256 matched, by size and time
MIN_UNLISTED = 1 << 20                     # a GGUF the table lists by sha256 only is read from this size on
SHARED_SMALL = 16 << 20                    # a file below this that several models share is only placed beside a model


def _stat_id(st: os.stat_result) -> tuple:
    return (getattr(st, "st_dev", 0), getattr(st, "st_ino", 0), st.st_size, st.st_mtime_ns)


def sha256_and_stat(path: Path, progress=None) -> tuple[str, os.stat_result | None]:
    """Hash an open file descriptor once and return (hex_digest, stat_result_or_none_if_changed)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        st0 = os.fstat(f.fileno())
        for b in iter(lambda: f.read(64 << 20), b""):
            h.update(b)
            if progress:
                progress(len(b))
        st1 = os.fstat(f.fileno())
    stable = _stat_id(st0) == _stat_id(st1)
    if stable:
        try:
            cur = path.stat()
            stable = _stat_id(cur) == _stat_id(st0)
        except OSError:
            stable = False
    return h.hexdigest(), (st0 if stable else None)


def sha256_of(path: Path, progress=None) -> str:
    return sha256_and_stat(path, progress)[0]


def is_gguf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def files_under(folder: Path) -> list:
    """Every file under folder (links followed), each real file once: (the path it was found by, its real path).  A
    link (a Hugging Face cache's snapshot -> blob) is found by its link's name; Maya's own bookkeeping is skipped."""
    seen, out = {}, []
    for root, dirs, names in os.walk(folder, followlinks=True):
        dirs.sort()
        for n in sorted(names):
            p = Path(root) / n
            if n == VERIFIED or n.endswith((".maya-import", ".incomplete", ".part", ".aria2", ".td", ".xltd", ".!ut")):
                continue                       # (a download that is not finished is not a file yet)
            try:
                st = p.stat()
            except OSError:
                continue
            key = (st.st_dev, st.st_ino) if st.st_ino else (str(p.resolve()),)
            if not p.is_file():
                continue
            real = p.resolve()
            via_link = os.path.normcase(os.path.abspath(p)) != os.path.normcase(str(real))
            if key in seen:                    # (the same file twice: a link and its target - the link is kept, so the
                i = seen[key]                  #  file is copied, never moved out from under a Hugging Face cache)
                if via_link and out[i][0] == out[i][1]:
                    out[i] = (p, real, st.st_size)
                continue
            seen[key] = len(out)
            out.append((p, real, st.st_size))
    return out


def find(folder: Path, catalog: list, progress=None, hashing=None) -> dict:
    """Match the folder's files to the catalog: {"found": [(found path, real path, size, [entries])], "unmatched":
    [(path, size)], "shared": [(path, [labels])]}.  progress(text): a line before a big file is read."""
    by_size, sha_only = {}, []
    for e in catalog:
        (by_size.setdefault(e["size"], []) if e["size"] is not None else sha_only).append(e)
    by_sha = {}
    for e in catalog:
        for s in e["sha"]:
            by_sha.setdefault(s, []).append(e)
    found, unmatched = [], []
    stats_by_path: dict[str, tuple[str, os.stat_result]] = {}
    for path, real, size in files_under(folder):
        if size == 0:
            continue
        candidates = size in by_size or (sha_only and size >= MIN_UNLISTED and is_gguf(real))
        if not candidates:
            unmatched.append((path, size))
            continue
        if progress and size >= (256 << 20):
            progress(f"  reading {path.name} ({size / 1e9:.1f} GB) ...")
        digest, st_fd = sha256_and_stat(real, hashing)
        hits = [e for e in by_sha.get(digest, []) if e["size"] in (None, size)]
        if hits:
            found.append((path, real, size, hits))
            if st_fd is not None:
                stats_by_path[os.path.normcase(str(real))] = (digest, st_fd)
        else:
            unmatched.append((path, size))
    return {"found": found, "unmatched": unmatched, "stats": stats_by_path}


def choose(found: list) -> tuple:
    """Where each found file goes: ([(found path, real path, size, [entries to place])], [(path, [labels])] for the
    files shared by several models that no model of the folder claims).  A hash several models list (a shared vision
    file) goes to the models the folder holds other files of; with none it is only placed when exactly one lists it."""
    labels_with_big = {e["label"] for _, _, size, hits in found if size >= SHARED_SMALL and len(hits) == 1
                       for e in hits}
    placed, shared, taken = [], [], set()
    for path, real, size, hits in found:
        every = hits
        if len({e["label"] for e in hits}) > 1:
            hits = [e for e in hits if e["label"] in labels_with_big]
        if not hits:
            shared.append((path, sorted({e["label"] for e in every})))
            continue
        key = tuple(sorted(e["rel"] for e in hits))
        if key in taken:                       # (a second copy of the same file in the folder)
            continue
        taken.add(key)
        placed.append((path, real, size, hits))
    return placed, shared


def same_drive(a: Path, b: Path) -> bool:
    try:
        return a.stat().st_dev == b.stat().st_dev
    except OSError:
        return False


def _is_valid_verified_book(data: object) -> bool:
    """True only for a dict shaped like .maya-verified.json (never an unrelated JSON config object)."""
    if not isinstance(data, dict):
        return False
    for val in data.values():
        if not isinstance(val, dict):
            return False
        if type(val.get("size")) is not int or type(val.get("mtime_ns")) is not int:
            return False
    return True


def is_safe_regular_cache(vpath: Path, *, dest: Path | None = None,
                          protected_paths: list[Path] | tuple[Path, ...] | None = None) -> bool:
    """True when vpath is absent or a single-link regular file distinct from dest and all protected_paths."""
    guarded = ([dest] if dest is not None else []) + list(protected_paths or ())
    for gp in guarded:
        if vpath.name == gp.name and vpath.parent == gp.parent:
            return False
    if not os.path.lexists(vpath):
        return True
    try:
        st = os.lstat(vpath)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        return False
    v_real = os.path.normcase(os.path.realpath(vpath))
    for gp in guarded:
        if not os.path.lexists(gp):
            continue
        try:
            if v_real == os.path.normcase(os.path.realpath(gp)):
                return False
            if vpath.exists() and gp.exists() and os.path.samefile(vpath, gp):
                return False
        except OSError:
            return False
    return True


def read_verified_book(vpath: Path, *, dest: Path | None = None,
                       protected_paths: list[Path] | tuple[Path, ...] | None = None) -> tuple[dict | None, bool]:
    """Read a safe regular dict verification book -> (book_or_none, writable)."""
    if not is_safe_regular_cache(vpath, dest=dest, protected_paths=protected_paths):
        return None, False
    if not os.path.lexists(vpath):
        return {}, True
    try:
        data = json.loads(vpath.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, False
    if not _is_valid_verified_book(data):
        return None, False
    return data, True


def write_verified_record(dest: Path, digest: str | None = None, *,
                          stat_res: os.stat_result | None = None,
                          protected_paths: list[Path] | tuple[Path, ...] | None = None) -> bool:
    """Best-effort atomic update of dest's .maya-verified.json entry without following links, clobbering
    unrelated JSON files, or binding a digest to a different file identity."""
    vpath = dest.parent / VERIFIED
    book, writable = read_verified_book(vpath, dest=dest, protected_paths=protected_paths)
    if not writable or book is None:
        return False
    if dest.name in book and not isinstance(book[dest.name], dict):
        return False
    try:
        cur = dest.stat()
    except OSError:
        return False
    if stat_res is not None:
        if _stat_id(cur) != _stat_id(stat_res):
            return False
        st = stat_res
    else:
        st = cur
    rec = {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
           "ino": getattr(st, "st_ino", 0), "dev": getattr(st, "st_dev", 0)}
    if digest:
        rec["sha256"] = digest.lower()
    book[dest.name] = rec
    tmp_path = None
    try:
        if not is_safe_regular_cache(vpath, dest=dest, protected_paths=protected_paths):
            return False
        fd, tmp_name = tempfile.mkstemp(prefix=".maya-verified.", suffix=".tmp", dir=vpath.parent)
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(book, indent=1))
        if not is_safe_regular_cache(vpath, dest=dest, protected_paths=protected_paths):
            return False
        os.replace(tmp_path, vpath)
        tmp_path = None
        return True
    except OSError:
        return False
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def record(dest: Path, digest: str | None = None, *,
           stat_res: os.stat_result | None = None,
           protected_paths: list[Path] | tuple[Path, ...] | None = None) -> bool:
    """dest's sha256 matched: remember it as maya.py does; returns True when saved."""
    return write_verified_record(dest, digest, stat_res=stat_res, protected_paths=protected_paths)


def place(path: Path, real: Path, size: int, entries: list, models: Path, copy: bool, say, *,
          protected_paths: list[Path] | tuple[Path, ...] | None = None,
          verified_stat: os.stat_result | None = None) -> dict:
    """Put one found file at its place(s) in the models folder: moved when it can be (same drive, no link), else
    copied when copy says so (the original stays).  Verifies identity/digest so replaced files are never trusted."""
    out = {"moved": 0, "copied": 0, "matched": 0, "recorded": 0, "unrecorded": 0, "skipped": []}
    first = None                               # where the file went first: further places are copied from it
    for e in entries:
        dest = models / e["rel"]
        want_shas = {s.lower() for s in (e.get("sha") or []) if s}
        fallback_digest = next(iter(want_shas)) if len(want_shas) == 1 else None
        saved_digest = fallback_digest
        saved_stat = None
        if os.path.lexists(dest):
            if not dest.exists():
                out["skipped"].append(f"{e['rel']} is a broken link; not replaced (remove it to use {path.name})")
                continue
            try:
                same = dest.samefile(real)
            except OSError:
                same = False
            if same:
                ok_same = True
                if verified_stat is not None:
                    try:
                        if _stat_id(dest.stat()) == _stat_id(verified_stat):
                            saved_stat = verified_stat
                    except OSError:
                        ok_same = False
                if ok_same and saved_stat is None:
                    dig, st_ok = sha256_and_stat(dest)
                    if st_ok is None or (want_shas and dig.lower() not in want_shas):
                        out["skipped"].append(f"{e['rel']} changed before verification; not recorded")
                        continue
                    saved_digest = dig.lower()
                    saved_stat = st_ok
                if not ok_same:
                    out["skipped"].append(f"{e['rel']} could not be verified; not recorded")
                    continue
                out["matched"] += 1
                if record(dest, saved_digest, stat_res=saved_stat, protected_paths=protected_paths):
                    out["recorded"] += 1
                else:
                    out["unrecorded"] += 1
                continue
            out["skipped"].append(f"{e['rel']} is there already ({dest.stat().st_size:,} bytes); not replaced "
                                  f"(move it away to use {path.name})")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        source = first or real
        linked = os.path.normcase(os.path.abspath(path)) != os.path.normcase(str(real))   # (reached through a link)
        can_move = first is None and not linked and same_drive(real, dest.parent)
        if not can_move and not copy and first is None:
            out["skipped"].append(f"{path} is on another drive (or a link into a cache): pass --copy to copy it "
                                  f"into {dest.parent} (the original stays)")
            continue
        if can_move:
            src_stat = None
            if verified_stat is not None:
                try:
                    if _stat_id(real.stat()) == _stat_id(verified_stat):
                        src_stat = verified_stat
                except OSError:
                    src_stat = None
            if src_stat is None:
                try:
                    dig, src_stat = sha256_and_stat(real)
                except OSError as exc:
                    out["skipped"].append(f"{path.name}: not moved to {dest} ({exc})")
                    continue
                if src_stat is None or (want_shas and dig.lower() not in want_shas):
                    out["skipped"].append(f"{path.name}: changed since discovery; not moved")
                    continue
                saved_digest = dig.lower()
            os.replace(real, dest)
            saved_stat = src_stat
            out["moved"] += 1
        else:
            tmp_path = None
            try:
                fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".maya-import", dir=dest.parent)
                tmp_path = Path(tmp_name)
                h = hashlib.sha256()
                with os.fdopen(fd, "wb") as dst_f:
                    with open(source, "rb") as src_f:
                        while True:
                            chunk = src_f.read(1 << 20)
                            if not chunk:
                                break
                            dst_f.write(chunk)
                            h.update(chunk)
                    dst_f.flush()
                    st_fd = os.fstat(dst_f.fileno())
                if st_fd.st_size != size:
                    raise OSError("the copy is not as big as the original")
                got_digest = h.hexdigest().lower()
                if want_shas and got_digest not in want_shas:
                    raise OSError("file changed during copy")
                if os.path.lexists(dest):
                    raise OSError(f"{dest.name} appeared before the copy finished")
                os.replace(tmp_path, dest)
                tmp_path = None
                saved_digest = got_digest
                saved_stat = st_fd
            except OSError as exc:
                out["skipped"].append(f"{path.name}: not copied to {dest} ({exc})")
                continue
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
            out["copied"] += 1
        if record(dest, saved_digest, stat_res=saved_stat, protected_paths=protected_paths):
            out["recorded"] += 1
        else:
            out["unrecorded"] += 1
        first = first or dest
    return out


def report_lines(catalog: list, placed: list, models: Path) -> tuple:
    """(have, missing): per model the files found in this run or there before -> [(label, [present names], [missing
    names])] for the models at least one file of which was found."""
    got = {}
    for _, _, _, hits in placed:
        for e in hits:
            got.setdefault(e["label"], set()).add(e["rel"])
    have, missing = [], []
    for label in sorted(got):
        names = {e["rel"]: e for e in catalog if e["label"] == label}
        absent = sorted(Path(r).name for r in names if r not in got[label] and not (models / r).exists())
        have.append((label, sorted(Path(r).name for r in got[label])))
        missing.append((label, absent))
    return have, missing
