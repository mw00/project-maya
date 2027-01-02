# Spec: docs/maya-core/spec/packs.md
# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
"""Installed package resource resolution and verification for MayaEngine (P1-D3)."""
from __future__ import annotations

import base64
import configparser
import csv
import email.parser
import hashlib
import io
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REQUIRED_MODEL_MANIFESTS: Tuple[str, ...] = (
    "qwen4moe",
    "ik2",
    "nemochonk",
    "glm53",
    "ds4",
    "hy4",
)

# Complete runnable Python module inventory imported directly or transitively by maya_app (A18 / A28).
REQUIRED_APP_PYTHON_MODULES: Tuple[str, ...] = (
    "__init__.py",
    "__main__.py",
    "cli.py",
    "cli_aliases.py",
    "config_store.py",
    "i18n.py",
    "launch.py",
    "legacy_upgrade.py",
    "paths.py",
    "pricing.py",
    "registry.py",
    "runtime_parity.py",
    "tui_setup.py",
    "tui/__init__.py",
    "tui/app.py",
    "tui/bridge.py",
    "tui/dash.py",
    "tui/look.py",
    "tui/setup_flow.py",
    "chat/__init__.py",
    "chat/dialects.py",
    "chat/renderer.py",
    "install/__init__.py",
    "install/_hf_catalog.py",
    "install/bootstrap.py",
    "install/catalog.py",
    "install/crypto.py",
    "install/downloader.py",
    "install/gui.py",
    "install/hf_models.py",
    "install/local_gguf.py",
    "install/manager.py",
    "install/release_index.py",
    "install/repo_identity.py",
    "resources/__init__.py",
    "serve/__init__.py",
    # Spec: docs/maya-core/spec/web-ui.md
    "serve/attach.py",
    "serve/engine_process.py",
    "serve/http_server.py",
    "serve/image_refs.py",
    "serve/loop_guard.py",
    "serve/mcp.py",
    "serve/models_control.py",
    "serve/pdf.py",
    "serve/supervisor.py",
    "serve/web_api.py",
    "tok/__init__.py",
    "tok/bpe.py",
    "tok/gguf_loader.py",
    "tok/unigram.py",
)

REQUIRED_LOCALE_FILES: Tuple[str, ...] = (
    "en.json",
    "pt-BR.json",
    "zh-CN.json",
    "ja.json",
    "es.json",
    "de.json",
)

REQUIRED_WEB_RESOURCES: Tuple[str, ...] = (
    "index.html",
    "app.css",
    "app.js",
    "tokens.css",
    "components.css",
    "settings.css",
    "models.css",
    "monitor.css",
    "i18n.js",
    "lib.js",
    "md.js",
    "preact.js",
    "state.js",
    "ui.js",
    "chats.js",
    "chat-view.js",
    "models.js",
    "monitor.js",
    "server.js",
    "settings.js",
    "sidebar.js",
    "theme-init.js",
    "manifest.webmanifest",
    "sprite.svg",
    "icon-32.png",
    "icon-180.png",
    "icon-192.png",
    "icon-512.png",
    "logo-qwen.svg",
    "logo-deepseek.svg",
    "logo-glm.svg",
    "logo-hy4.svg",
    "logo-mistral.svg",
    "logo-thinking-machines.svg",
    "LICENSE.lucide.txt",
    "fonts/OFL.txt",
    "fonts/outfit-latin-wght.woff2",
    "fonts/outfit-latin-ext-wght.woff2",
)


def packaged_models_dir() -> Path:
    """Return the installed ``maya_app/resources/models`` directory."""
    return Path(__file__).resolve().parent / "models"


def packaged_web_dir() -> Path:
    """Return the installed ``maya_app/web`` directory."""
    return Path(__file__).resolve().parents[1] / "web"


def packaged_locales_dir() -> Path:
    """Return the installed ``maya_app/locales`` directory."""
    return Path(__file__).resolve().parents[1] / "locales"


def verify_installed_resources(
    *,
    web_dir: Path | None = None,
    models_dir: Path | None = None,
    locales_dir: Path | None = None,
) -> Tuple[bool, List[str]]:
    """Verify every required packaged model manifest, locale catalog, web asset, font, icon, and notice loads (P1-D3 / 3A)."""
    missing: List[str] = []
    w_dir = web_dir if web_dir is not None else packaged_web_dir()
    m_dir = models_dir if models_dir is not None else packaged_models_dir()
    l_dir = locales_dir if locales_dir is not None else packaged_locales_dir()

    if not w_dir.is_dir() or w_dir.is_symlink():
        missing.append(f"web_dir:{w_dir}")
    else:
        for rel in REQUIRED_WEB_RESOURCES:
            p = w_dir / rel
            if p.is_symlink() or not p.is_file() or p.stat().st_size <= 0:
                missing.append(f"web/{rel}")

    if not l_dir.is_dir() or l_dir.is_symlink():
        missing.append(f"locales_dir:{l_dir}")
    else:
        for lf in REQUIRED_LOCALE_FILES:
            lp = l_dir / lf
            if lp.is_symlink() or not lp.is_file() or lp.stat().st_size <= 0:
                missing.append(f"locales/{lf}")

    if not m_dir.is_dir() or m_dir.is_symlink():
        missing.append(f"models_dir:{m_dir}")
    else:
        for mid in REQUIRED_MODEL_MANIFESTS:
            mp = m_dir / mid / "manifest.json"
            if mp.is_symlink() or not mp.is_file() or mp.stat().st_size <= 0:
                missing.append(f"models/{mid}/manifest.json")

    return (len(missing) == 0), missing


def installed_resource_summary() -> Dict[str, object]:
    ok, missing = verify_installed_resources()
    return {
        "ok": ok,
        "missing": missing,
        "models_dir": str(packaged_models_dir()),
        "web_dir": str(packaged_web_dir()),
        "locales_dir": str(packaged_locales_dir()),
        "model_manifest_count": len(REQUIRED_MODEL_MANIFESTS),
        "locale_file_count": len(REQUIRED_LOCALE_FILES),
        "web_resource_count": len(REQUIRED_WEB_RESOURCES),
    }


def _extract_version_from_init(text: str) -> Optional[str]:
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return m.group(1).strip() if m else None


def _extract_version_from_settings_js(text: str) -> Optional[str]:
    m = re.search(r'\|\|\s*"v([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9._-]+)?)"', text, re.MULTILINE)
    return m.group(1).strip() if m else None


def _is_unsafe_zip_member(name: str) -> bool:
    if not name or "\x00" in name or "\\" in name or name.startswith("/"):
        return True
    parts = name.split("/")
    return any(p == ".." for p in parts)


def _record_sha256_b64(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")


_WHEEL_VERSION_RE = re.compile(r"^1\.\d+$")
_WHEEL_TAG_RE = re.compile(r"^[a-z0-9_.]+-[a-z0-9_.]+-[a-z0-9_.]+$")


def _validate_version_fields(
    *,
    label: str,
    init_version: Optional[str],
    ui_version: Optional[str],
    expected_version: Optional[str],
    errors: List[str],
) -> None:
    """Enforce mandatory parseable initializer + UI version fields and equality across ALL layouts (A28)."""
    if not init_version:
        errors.append(f"{label}: maya_app/__init__.py missing parseable __version__")
    if not ui_version:
        errors.append(f"{label}: maya_app/web/settings.js missing parseable UI version")
    if init_version and ui_version and init_version != ui_version:
        errors.append(
            f"{label}: maya_app/__init__.py __version__ ({init_version!r}) != web/settings.js UI version ({ui_version!r})"
        )
    if expected_version:
        exp = str(expected_version)
        if init_version and init_version != exp:
            errors.append(f"{label}: maya_app/__init__.py __version__ {init_version!r} != expected {exp!r}")
        if ui_version and ui_version != exp:
            errors.append(f"{label}: maya_app/web/settings.js UI version {ui_version!r} != expected {exp!r}")


def _validate_dist_info_metadata_text(
    meta_text: str,
    *,
    di: str,
    label: str,
    expected_version: Optional[str],
    errors: List[str],
) -> Tuple[Optional[str], Optional[str]]:
    """Shared METADATA parser & exact .dist-info case/version validator for BOTH ZIP and unpacked directories (A28)."""
    parsed = email.parser.Parser().parsestr(meta_text)
    w_name = (parsed.get("Name") or "").strip()
    dist_name: Optional[str] = w_name or None
    norm_name = re.sub(r"[-_.]+", "-", w_name).lower()
    if norm_name != "maya-engine":
        errors.append(f"{label}: METADATA Name {w_name!r} != expected 'maya-engine'")
    w_ver = (parsed.get("Version") or "").strip()
    dist_version: Optional[str] = w_ver or None
    if not w_ver:
        errors.append(f"{label}: METADATA missing Version")
    else:
        if expected_version and w_ver != str(expected_version):
            errors.append(f"{label}: METADATA Version {w_ver!r} != expected {expected_version!r}")
        exp_di = f"maya_engine-{w_ver}.dist-info"
        if di != exp_di:
            errors.append(f"{label}: dist-info directory {di!r} != expected {exp_di!r}")
    return dist_name, dist_version


def _validate_wheel_header_text(
    wheel_text: str,
    *,
    label: str,
    wheel_name: str,
    errors: List[str],
) -> None:
    """Shared PEP 427 WHEEL header parser/validator used identically for ZIP and unpacked wheels (A28)."""
    w_hdr = email.parser.Parser().parsestr(wheel_text)
    w_fmt_ver = (w_hdr.get("Wheel-Version") or "").strip()
    if not _WHEEL_VERSION_RE.match(w_fmt_ver):
        errors.append(f"{label}: {wheel_name} unsupported Wheel-Version {w_fmt_ver!r} (expected 1.x)")
    if not (w_hdr.get("Generator") or "").strip():
        errors.append(f"{label}: {wheel_name} missing Generator")
    pure_val = (w_hdr.get("Root-Is-Purelib") or "").strip().lower()
    if pure_val != "true":
        errors.append(
            f"{label}: {wheel_name} requires Root-Is-Purelib: true, got {w_hdr.get('Root-Is-Purelib')!r}"
        )
    raw_tags = [str(t).strip() for t in (w_hdr.get_all("Tag") or []) if str(t).strip()]
    if not raw_tags:
        errors.append(f"{label}: {wheel_name} missing Tag")
    else:
        has_py3_tag = False
        for tag in raw_tags:
            tlow = tag.lower()
            if not _WHEEL_TAG_RE.match(tlow):
                errors.append(f"{label}: {wheel_name} malformed Tag {tag!r}")
            elif tlow.startswith(("py3-", "py2.py3-")) and tlow.endswith("-none-any"):
                has_py3_tag = True
            else:
                errors.append(
                    f"{label}: {wheel_name} unsupported Tag {tag!r} for pure-Python wheel (expected py3-none-any)"
                )
        if not has_py3_tag:
            errors.append(f"{label}: {wheel_name} has no supported Python 3 purelib Tag ({raw_tags!r})")


def _validate_entry_points_text(
    ep_text: str,
    *,
    label: str,
    ep_name: str,
    errors: List[str],
) -> None:
    """Shared entry_points.txt parser/validator used identically for ZIP and unpacked wheels (A28)."""
    cp = configparser.ConfigParser()
    cp.read_string(ep_text)
    csec = cp["console_scripts"] if cp.has_section("console_scripts") else {}
    gsec = cp["gui_scripts"] if cp.has_section("gui_scripts") else {}
    if str(csec.get("maya", "")).strip() != "maya_app.launch:main":
        errors.append(f"{label}: {ep_name} missing [console_scripts] maya = maya_app.launch:main")
    gui_ep = str(gsec.get("maya-gui", csec.get("maya-gui", ""))).strip()
    if gui_ep != "maya_app.launch:gui_main":
        errors.append(f"{label}: {ep_name} missing maya-gui = maya_app.launch:gui_main")


def validate_wheel_zip(
    zf: zipfile.ZipFile,
    *,
    label: str,
    expected_version: Optional[str] = None,
    check_record_hashes: bool = True,
    extract_hashes: bool = False,
) -> Dict[str, Any]:
    """Single canonical wheel validator shared across manager, release_pack, version_consistency, and retirement (A18 / A28).

    Enforces:
    - Duplicate ZIP member rejection, case-collision rejection, and symlink/path-traversal rejection.
    - Single canonical ``maya_app/`` package root (rejecting dual roots or bare ``app/__init__.py`` / ``__init__.py``).
    - Single ``maya_engine-<version>.dist-info`` directory with valid ``METADATA`` (``Name`` == ``maya-engine``,
      ``Version``), supported ``WHEEL`` (Wheel-Version 1.x, Generator, Root-Is-Purelib=true, valid py3 Tag),
      ``RECORD`` (complete file membership + RECORD's own unhashed row + SHA-256 + exact byte sizes), and
      ``entry_points.txt`` (``maya`` + ``maya-gui``).
    - Required parseable ``maya_app/__init__.py`` ``__version__`` AND ``maya_app/web/settings.js`` UI version
      equality (and match against ``expected_version`` / ``METADATA`` Version).
    - Complete runnable inventory: all ``REQUIRED_APP_PYTHON_MODULES``, all 6 ``REQUIRED_MODEL_MANIFESTS``,
      and all ``REQUIRED_WEB_RESOURCES``.
    """
    errors: List[str] = []
    file_hashes: Dict[str, str] = {}
    dist_name: Optional[str] = None
    dist_version: Optional[str] = None
    dist_info_dir: Optional[str] = None
    init_version: Optional[str] = None
    ui_version: Optional[str] = None

    infos = zf.infolist()
    raw_names = [info.filename for info in infos]
    if len(raw_names) != len(set(raw_names)):
        errors.append(f"{label}: contains duplicate ZIP member names")
    seen_lower: Dict[str, str] = {}
    sizes: Dict[str, int] = {}
    for info in infos:
        fn = info.filename
        if _is_unsafe_zip_member(fn):
            errors.append(f"{label}: unsafe ZIP member path {fn!r}")
            continue
        unix_mode = (info.external_attr >> 16) & 0o170000
        if unix_mode == 0o120000:
            errors.append(f"{label}: symlink disallowed in wheel: {fn!r}")
            continue
        if info.is_dir() or fn.endswith("/"):
            continue
        fn_low = fn.lower()
        if fn_low in seen_lower and seen_lower[fn_low] != fn:
            errors.append(f"{label}: case-colliding ZIP members {seen_lower[fn_low]!r} vs {fn!r}")
        seen_lower[fn_low] = fn
        sizes[fn] = int(info.file_size)

    # Single canonical package root check (reject dual roots or bare __init__.py).
    has_direct = "maya_app/__init__.py" in sizes
    has_nested = "app/maya_app/__init__.py" in sizes
    has_bare = ("app/__init__.py" in sizes) or ("__init__.py" in sizes)
    if has_nested or has_bare:
        errors.append(f"{label}: wheel contains non-canonical or dual package root (expected maya_app/__init__.py only)")
    if not has_direct:
        errors.append(f"{label}: missing maya_app/__init__.py")
    stray_py = sorted(n for n in sizes if n.endswith(".py") and not n.startswith("maya_app/"))
    if stray_py:
        errors.append(f"{label}: wheel contains Python file(s) outside maya_app/: {', '.join(stray_py[:4])}")

    # Complete runnable inventory check.
    for rp in REQUIRED_APP_PYTHON_MODULES:
        key = f"maya_app/{rp}"
        if sizes.get(key, 0) <= 0:
            errors.append(f"{label}: missing or empty {key}")
    for mid in REQUIRED_MODEL_MANIFESTS:
        key = f"maya_app/resources/models/{mid}/manifest.json"
        if sizes.get(key, 0) <= 0:
            errors.append(f"{label}: missing or empty {key}")
    for wr in REQUIRED_WEB_RESOURCES:
        key = f"maya_app/web/{wr}"
        if sizes.get(key, 0) <= 0:
            errors.append(f"{label}: missing or empty {key}")
    for lf in REQUIRED_LOCALE_FILES:
        key = f"maya_app/locales/{lf}"
        if sizes.get(key, 0) <= 0:
            errors.append(f"{label}: missing or empty {key}")

    # Distribution metadata, WHEEL, RECORD, and entry_points.txt checks.
    dist_dirs = sorted(
        {n.split("/", 1)[0] for n in sizes if "/" in n and n.split("/", 1)[0].endswith(".dist-info")}
    )
    if len(dist_dirs) != 1:
        errors.append(f"{label}: expected exactly one .dist-info directory, found {len(dist_dirs)}")
        extra_outside = sorted(
            n for n in sizes
            if not n.startswith("maya_app/") and not ("/" in n and n.split("/", 1)[0].endswith(".dist-info"))
        )
        if extra_outside:
            errors.append(f"{label}: contains unexpected file(s) outside maya_app/: {', '.join(extra_outside[:4])}")
    else:
        di = dist_dirs[0]
        dist_info_dir = di
        extra_outside = sorted(
            n for n in sizes
            if not n.startswith("maya_app/") and not n.startswith(f"{di}/")
        )
        if extra_outside:
            errors.append(
                f"{label}: contains unexpected file(s) outside maya_app/ and {di}/: {', '.join(extra_outside[:4])}"
            )
        meta_name = f"{di}/METADATA"
        wheel_name = f"{di}/WHEEL"
        record_name = f"{di}/RECORD"
        ep_name = f"{di}/entry_points.txt"

        if sizes.get(meta_name, 0) <= 0:
            errors.append(f"{label}: missing {meta_name}")
        else:
            try:
                dist_name, dist_version = _validate_dist_info_metadata_text(
                    zf.read(meta_name).decode("utf-8", errors="strict"),
                    di=di,
                    label=label,
                    expected_version=expected_version,
                    errors=errors,
                )
            except (UnicodeDecodeError, KeyError, OSError) as exc:
                errors.append(f"{label}: unreadable {meta_name}: {exc}")

        if sizes.get(wheel_name, 0) <= 0:
            errors.append(f"{label}: missing {wheel_name}")
        else:
            try:
                _validate_wheel_header_text(
                    zf.read(wheel_name).decode("utf-8", errors="strict"),
                    label=label,
                    wheel_name=wheel_name,
                    errors=errors,
                )
            except (UnicodeDecodeError, KeyError, OSError) as exc:
                errors.append(f"{label}: unreadable {wheel_name}: {exc}")

        if sizes.get(record_name, 0) <= 0:
            errors.append(f"{label}: missing {record_name}")
        else:
            try:
                rec_text = zf.read(record_name).decode("utf-8", errors="strict")
                rows = list(csv.reader(io.StringIO(rec_text)))
                rec_map: Dict[str, Tuple[str, str]] = {}
                for row in rows:
                    if not row:
                        continue
                    if len(row) != 3:
                        errors.append(f"{label}: malformed row in {record_name}: {row!r}")
                        continue
                    rpath, rhash, rsize = row[0].strip(), row[1].strip(), row[2].strip()
                    if not rpath:
                        errors.append(f"{label}: empty path entry in {record_name}")
                        continue
                    if rpath in rec_map:
                        errors.append(f"{label}: duplicate path {rpath!r} in {record_name}")
                        continue
                    rec_map[rpath] = (rhash, rsize)
                # A28: PEP 427 requires RECORD's own unhashed row (<dist-info>/RECORD,,).
                if record_name not in rec_map:
                    errors.append(f"{label}: {record_name} omits its own unhashed row ({record_name},,)")
                else:
                    own_h, own_sz = rec_map[record_name]
                    if own_h != "" or own_sz != "":
                        errors.append(
                            f"{label}: {record_name} own row must have empty hash and empty size, got {(own_h, own_sz)!r}"
                        )
                archive_non_record = set(sizes.keys()) - {record_name}
                rec_non_record = set(rec_map.keys()) - {record_name}
                missing_from_rec = sorted(archive_non_record - rec_non_record)
                extra_in_rec = sorted(rec_non_record - archive_non_record)
                if missing_from_rec:
                    errors.append(f"{label}: {record_name} omits wheel member(s): {', '.join(missing_from_rec[:5])}")
                if extra_in_rec:
                    errors.append(f"{label}: {record_name} lists missing wheel member(s): {', '.join(extra_in_rec[:5])}")
                if check_record_hashes:
                    for mname in sorted(archive_non_record & rec_non_record):
                        exp_hash, exp_sz_s = rec_map[mname]
                        mdata = zf.read(mname)
                        if not exp_hash.startswith("sha256=") or exp_hash != _record_sha256_b64(mdata):
                            errors.append(f"{label}: {record_name} hash mismatch for {mname!r}")
                        if not exp_sz_s.isdigit() or int(exp_sz_s) != len(mdata):
                            errors.append(f"{label}: {record_name} size mismatch for {mname!r}")
            except (UnicodeDecodeError, csv.Error, KeyError, OSError) as exc:
                errors.append(f"{label}: unreadable {record_name}: {exc}")

        if sizes.get(ep_name, 0) <= 0:
            errors.append(f"{label}: missing {ep_name}")
        else:
            try:
                _validate_entry_points_text(
                    zf.read(ep_name).decode("utf-8", errors="strict"),
                    label=label,
                    ep_name=ep_name,
                    errors=errors,
                )
            except (UnicodeDecodeError, configparser.Error, KeyError, OSError) as exc:
                errors.append(f"{label}: unreadable {ep_name}: {exc}")

    if "maya_app/__init__.py" in sizes:
        try:
            init_version = _extract_version_from_init(zf.read("maya_app/__init__.py").decode("utf-8", errors="replace"))
        except OSError as exc:
            errors.append(f"{label}: failed reading maya_app/__init__.py: {exc}")
    if "maya_app/web/settings.js" in sizes:
        try:
            ui_version = _extract_version_from_settings_js(zf.read("maya_app/web/settings.js").decode("utf-8", errors="replace"))
        except OSError as exc:
            errors.append(f"{label}: failed reading maya_app/web/settings.js: {exc}")
    _validate_version_fields(
        label=label,
        init_version=init_version,
        ui_version=ui_version,
        expected_version=(expected_version or dist_version),
        errors=errors,
    )
    if dist_version and init_version and dist_version != init_version:
        errors.append(f"{label}: METADATA Version {dist_version!r} != maya_app/__init__.py __version__ {init_version!r}")

    if extract_hashes:
        for fn in sorted(sizes):
            if fn.startswith("maya_app/"):
                try:
                    file_hashes[fn] = hashlib.sha256(zf.read(fn)).hexdigest()
                except OSError as exc:
                    errors.append(f"{label}: failed hashing {fn}: {exc}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "layout": "wheel",
        "direct_wheel": True,
        "dist_name": dist_name,
        "dist_version": dist_version,
        "dist_info_dir": dist_info_dir,
        "init_version": init_version,
        "ui_version": ui_version,
        "file_hashes": file_hashes,
    }


def validate_app_zip(
    zf: zipfile.ZipFile,
    *,
    label: str,
    expected_version: Optional[str] = None,
    is_wheel_file: bool = False,
    check_record_hashes: bool = True,
    extract_hashes: bool = False,
) -> Dict[str, Any]:
    """Validate an app ``.whl`` OR app ``.zip`` (direct wheel, single nested wheel, OR single canonical package tree) uniformly (A18 / A28)."""
    infos = zf.infolist()
    raw_names = [info.filename for info in infos]
    has_direct_dist_info = any(
        "/" in fn and fn.split("/", 1)[0].endswith(".dist-info")
        for fn in raw_names
    )
    if is_wheel_file or has_direct_dist_info:
        wres = validate_wheel_zip(
            zf,
            label=label,
            expected_version=expected_version,
            check_record_hashes=check_record_hashes,
            extract_hashes=extract_hashes,
        )
        wres["direct_wheel"] = True
        return wres

    errors: List[str] = []
    file_hashes: Dict[str, str] = {}
    if len(raw_names) != len(set(raw_names)):
        errors.append(f"{label}: contains duplicate ZIP member names")
    seen_lower: Dict[str, str] = {}
    sizes: Dict[str, int] = {}
    for info in infos:
        fn = info.filename
        if _is_unsafe_zip_member(fn):
            errors.append(f"{label}: unsafe ZIP member path {fn!r}")
            continue
        unix_mode = (info.external_attr >> 16) & 0o170000
        if unix_mode == 0o120000:
            errors.append(f"{label}: symlink disallowed in archive: {fn!r}")
            continue
        if info.is_dir() or fn.endswith("/"):
            continue
        fn_low = fn.lower()
        if fn_low in seen_lower and seen_lower[fn_low] != fn:
            errors.append(f"{label}: case-colliding ZIP members {seen_lower[fn_low]!r} vs {fn!r}")
        seen_lower[fn_low] = fn
        sizes[fn] = int(info.file_size)

    wheel_members = sorted(n for n in sizes if n.lower().endswith(".whl"))
    py_members = sorted(n for n in sizes if n.endswith(".py"))
    if len(wheel_members) > 1:
        errors.append(f"{label}: contains {len(wheel_members)} wheels (expected exactly 1)")
        return {"ok": False, "errors": errors, "layout": "ambiguous", "file_hashes": {}}
    if wheel_members and py_members:
        errors.append(f"{label}: ambiguously mixes wheel with Python source file(s): {', '.join(py_members[:4])}")
        return {"ok": False, "errors": errors, "layout": "ambiguous", "file_hashes": {}}
    if len(wheel_members) == 1:
        extra_non_whl = sorted(n for n in sizes if n != wheel_members[0])
        if extra_non_whl:
            errors.append(f"{label}: unexpected extra file(s) beside wheel: {', '.join(extra_non_whl[:4])}")
        try:
            with zipfile.ZipFile(io.BytesIO(zf.read(wheel_members[0])), "r") as wzf:
                wres = validate_wheel_zip(
                    wzf,
                    label=f"{label}!{wheel_members[0]}",
                    expected_version=expected_version,
                    check_record_hashes=check_record_hashes,
                    extract_hashes=extract_hashes,
                )
        except (zipfile.BadZipFile, OSError) as exc:
            errors.append(f"{label}: corrupt nested wheel {wheel_members[0]!r}: {exc}")
            return {"ok": False, "errors": errors, "layout": "wheel", "direct_wheel": False, "file_hashes": {}}
        all_errs = errors + list(wres["errors"])
        wres["errors"] = all_errs
        wres["ok"] = len(all_errs) == 0
        wres["direct_wheel"] = False
        return wres

    has_nested = "app/maya_app/__init__.py" in sizes
    has_direct = "maya_app/__init__.py" in sizes
    has_bare = ("app/__init__.py" in sizes) or ("__init__.py" in sizes)
    if has_nested and has_direct:
        errors.append(f"{label}: dual package roots (both app/maya_app/__init__.py and maya_app/__init__.py present)")
    if has_bare:
        errors.append(f"{label}: non-canonical bare app/__init__.py or __init__.py layout disallowed")
    if not (has_nested or has_direct):
        errors.append(f"{label}: missing canonical app/maya_app/__init__.py or maya_app/__init__.py")
        return {"ok": False, "errors": errors, "layout": "invalid", "file_hashes": {}}

    prefix = "app/maya_app/" if has_nested and not has_direct else "maya_app/"
    if not (has_nested and has_direct):
        stray_py = sorted(n for n in py_members if not n.startswith(prefix))
        if stray_py:
            errors.append(f"{label}: contains Python file(s) outside {prefix}: {', '.join(stray_py[:4])}")
        # A28: Apply ONE consistent root policy rejecting ANY extra file (Python or non-Python) outside prefix!
        extra_outside = sorted(n for n in sizes if not n.startswith(prefix))
        if extra_outside:
            errors.append(f"{label}: contains unexpected file(s) outside {prefix}: {', '.join(extra_outside[:4])}")

    for rp in REQUIRED_APP_PYTHON_MODULES:
        key = f"{prefix}{rp}"
        if sizes.get(key, 0) <= 0:
            errors.append(f"{label}: missing or empty {key}")
    for mid in REQUIRED_MODEL_MANIFESTS:
        key = f"{prefix}resources/models/{mid}/manifest.json"
        if sizes.get(key, 0) <= 0:
            errors.append(f"{label}: missing or empty {key}")
    for wr in REQUIRED_WEB_RESOURCES:
        key = f"{prefix}web/{wr}"
        if sizes.get(key, 0) <= 0:
            errors.append(f"{label}: missing or empty {key}")
    for lf in REQUIRED_LOCALE_FILES:
        key = f"{prefix}locales/{lf}"
        if sizes.get(key, 0) <= 0:
            errors.append(f"{label}: missing or empty {key}")

    init_version: Optional[str] = None
    ui_version: Optional[str] = None
    if f"{prefix}__init__.py" in sizes:
        init_version = _extract_version_from_init(zf.read(f"{prefix}__init__.py").decode("utf-8", errors="replace"))
    if f"{prefix}web/settings.js" in sizes:
        ui_version = _extract_version_from_settings_js(zf.read(f"{prefix}web/settings.js").decode("utf-8", errors="replace"))
    _validate_version_fields(
        label=label,
        init_version=init_version,
        ui_version=ui_version,
        expected_version=expected_version,
        errors=errors,
    )

    if extract_hashes:
        for fn in sorted(sizes):
            if fn.startswith(prefix):
                norm_rel = "maya_app/" + fn[len(prefix):]
                try:
                    file_hashes[norm_rel] = hashlib.sha256(zf.read(fn)).hexdigest()
                except OSError as exc:
                    errors.append(f"{label}: failed hashing {fn}: {exc}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "layout": "nested_tree" if has_nested else "direct_tree",
        "dist_name": None,
        "dist_version": None,
        "dist_info_dir": None,
        "init_version": init_version,
        "ui_version": ui_version,
        "file_hashes": file_hashes,
    }


def validate_app_directory(
    app_dir: Path,
    *,
    label: Optional[str] = None,
    expected_version: Optional[str] = None,
    check_record_hashes: bool = True,
    extract_hashes: bool = False,
    allow_direct_package_dir: bool = False,
    ignore_bytecode: bool = False,
    allow_wheel: bool = True,
) -> Dict[str, Any]:
    """Validate a staged/extracted/source app directory (single wheel OR single canonical maya_app tree) uniformly (A18 / A28)."""
    lbl = label or str(app_dir)
    if app_dir.is_symlink() or not app_dir.is_dir():
        return {"ok": False, "errors": [f"{lbl}: app directory missing or symlink"], "layout": "invalid", "file_hashes": {}}

    errors: List[str] = []
    rel_sizes: Dict[str, int] = {}
    seen_lower: Dict[str, str] = {}
    for child in sorted(app_dir.rglob("*")):
        rel = child.relative_to(app_dir).as_posix()
        if ignore_bytecode and ("__pycache__/" in rel or rel.endswith((".pyc", ".pyo", ".spec"))):
            continue
        if child.is_symlink():
            errors.append(f"{lbl}: symlink disallowed inside app directory: {rel}")
            continue
        if child.is_file():
            rel_low = rel.lower()
            if rel_low in seen_lower and seen_lower[rel_low] != rel:
                errors.append(f"{lbl}: case-colliding files {seen_lower[rel_low]!r} vs {rel!r}")
            seen_lower[rel_low] = rel
            try:
                rel_sizes[rel] = int(child.stat().st_size)
            except OSError as exc:
                errors.append(f"{lbl}: failed stat on {rel}: {exc}")

    if not rel_sizes:
        errors.append(f"{lbl}: app directory is empty")
        return {"ok": False, "errors": errors, "layout": "empty", "file_hashes": {}}

    wheel_rels = sorted(r for r in rel_sizes if r.lower().endswith(".whl"))
    py_rels = sorted(r for r in rel_sizes if r.endswith(".py"))
    if len(wheel_rels) > 1:
        errors.append(f"{lbl}: contains {len(wheel_rels)} wheels (expected exactly 1)")
        return {"ok": False, "errors": errors, "layout": "ambiguous", "file_hashes": {}}
    if wheel_rels and py_rels:
        errors.append(f"{lbl}: mixes wheel with Python source file(s): {', '.join(py_rels[:4])}")
        return {"ok": False, "errors": errors, "layout": "ambiguous", "file_hashes": {}}
    if len(wheel_rels) == 1:
        if not allow_wheel:
            errors.append(
                f"{lbl}: wheel-only layout ({wheel_rels[0]!r}) is disallowed here (expected unpacked maya_app/ directory)"
            )
            return {"ok": False, "errors": errors, "layout": "wheel", "file_hashes": {}}
        extra_non_whl = sorted(r for r in rel_sizes if r != wheel_rels[0])
        if extra_non_whl:
            errors.append(f"{lbl}: unexpected extra file(s) beside wheel: {', '.join(extra_non_whl[:4])}")
        wf = app_dir / wheel_rels[0]
        try:
            with zipfile.ZipFile(wf, "r") as wzf:
                wres = validate_wheel_zip(
                    wzf,
                    label=f"{lbl}/{wheel_rels[0]}",
                    expected_version=expected_version,
                    check_record_hashes=check_record_hashes,
                    extract_hashes=extract_hashes,
                )
        except (zipfile.BadZipFile, OSError) as exc:
            errors.append(f"{lbl}: corrupt wheel {wheel_rels[0]!r}: {exc}")
            return {"ok": False, "errors": errors, "layout": "wheel", "wheel_path": wf, "file_hashes": {}}
        all_errs = errors + list(wres["errors"])
        wres["errors"] = all_errs
        wres["ok"] = len(all_errs) == 0
        wres["wheel_path"] = wf
        return wres

    has_nested = "app/maya_app/__init__.py" in rel_sizes
    has_direct = "maya_app/__init__.py" in rel_sizes
    has_pkg_self = bool(allow_direct_package_dir and app_dir.name == "maya_app" and "__init__.py" in rel_sizes)
    has_bare = ("app/__init__.py" in rel_sizes) or (("__init__.py" in rel_sizes) and not has_pkg_self)
    root_count = int(has_nested) + int(has_direct) + int(has_pkg_self)
    if root_count > 1:
        errors.append(f"{lbl}: dual package roots present (expected one canonical maya_app root)")
    if has_bare:
        errors.append(f"{lbl}: non-canonical bare app/__init__.py or __init__.py layout disallowed")
    if root_count == 0:
        errors.append(f"{lbl}: must contain canonical maya_app/__init__.py or app/maya_app/__init__.py")
        return {"ok": False, "errors": errors, "layout": "invalid", "file_hashes": {}}

    if has_pkg_self and not has_direct and not has_nested:
        prefix = ""
        layout_name = "package_dir"
    elif has_nested and not has_direct:
        prefix = "app/maya_app/"
        layout_name = "nested_tree"
    else:
        prefix = "maya_app/"
        layout_name = "direct_tree"

    dist_name: Optional[str] = None
    dist_version: Optional[str] = None
    dist_info_dir: Optional[str] = None

    if root_count == 1 and prefix:
        stray_py = sorted(r for r in py_rels if not r.startswith(prefix))
        if stray_py:
            errors.append(f"{lbl}: contains Python file(s) outside {prefix}: {', '.join(stray_py[:4])}")
        # A28: Enforce ONE consistent root policy across direct wheel, nested wheel, ZIP tree, and unpacked directory!
        # An unpacked wheel directory (prefix == "maya_app/") may contain ONE valid *.dist-info/ directory whose
        # METADATA, WHEEL, entry_points.txt, and RECORD (including self-row & file hashes) verify cleanly;
        # ALL other extra files (Python or non-Python) outside prefix (and optional verified dist-info) are rejected!
        dist_dirs_dir = (
            sorted({r.split("/", 1)[0] for r in rel_sizes if "/" in r and r.split("/", 1)[0].endswith(".dist-info")})
            if prefix == "maya_app/"
            else []
        )
        if len(dist_dirs_dir) == 1:
            di = dist_dirs_dir[0]
            dist_info_dir = di
            extra_outside = sorted(r for r in rel_sizes if not r.startswith(prefix) and not r.startswith(f"{di}/"))
            if extra_outside:
                errors.append(
                    f"{lbl}: contains unexpected file(s) outside {prefix} and {di}/: {', '.join(extra_outside[:4])}"
                )
            # Validate unpacked wheel metadata/RECORD identically to validate_wheel_zip!
            meta_p = app_dir / di / "METADATA"
            wheel_p = app_dir / di / "WHEEL"
            rec_p = app_dir / di / "RECORD"
            ep_p = app_dir / di / "entry_points.txt"
            if not meta_p.is_file() or meta_p.stat().st_size <= 0:
                errors.append(f"{lbl}: missing {di}/METADATA")
            else:
                try:
                    dist_name, dist_version = _validate_dist_info_metadata_text(
                        meta_p.read_bytes().decode("utf-8", errors="strict"),
                        di=di,
                        label=lbl,
                        expected_version=expected_version,
                        errors=errors,
                    )
                except (UnicodeDecodeError, OSError) as exc:
                    errors.append(f"{lbl}: unreadable {di}/METADATA: {exc}")
            if not wheel_p.is_file() or wheel_p.stat().st_size <= 0:
                errors.append(f"{lbl}: missing {di}/WHEEL")
            else:
                try:
                    _validate_wheel_header_text(
                        wheel_p.read_bytes().decode("utf-8", errors="strict"),
                        label=lbl,
                        wheel_name=f"{di}/WHEEL",
                        errors=errors,
                    )
                except (UnicodeDecodeError, OSError) as exc:
                    errors.append(f"{lbl}: unreadable {di}/WHEEL: {exc}")
            if not ep_p.is_file() or ep_p.stat().st_size <= 0:
                errors.append(f"{lbl}: missing {di}/entry_points.txt")
            else:
                try:
                    _validate_entry_points_text(
                        ep_p.read_bytes().decode("utf-8", errors="strict"),
                        label=lbl,
                        ep_name=f"{di}/entry_points.txt",
                        errors=errors,
                    )
                except (UnicodeDecodeError, configparser.Error, OSError) as exc:
                    errors.append(f"{lbl}: unreadable {di}/entry_points.txt: {exc}")
            if not rec_p.is_file() or rec_p.stat().st_size <= 0:
                errors.append(f"{lbl}: missing {di}/RECORD")
            else:
                try:
                    rec_rel = f"{di}/RECORD"
                    rec_seen: set[str] = set()
                    has_self_row = False
                    for row in csv.reader(io.StringIO(rec_p.read_bytes().decode("utf-8", errors="strict"))):
                        if not row:
                            continue
                        if len(row) != 3:
                            errors.append(f"{lbl}: malformed RECORD row {row!r}")
                            continue
                        rpath, rhash, rsize = row[0].strip(), row[1].strip(), row[2].strip()
                        if not rpath:
                            errors.append(f"{lbl}: empty path entry in {di}/RECORD")
                            continue
                        if rpath in rec_seen:
                            errors.append(f"{lbl}: duplicate RECORD entry {rpath!r}")
                            continue
                        rec_seen.add(rpath)
                        if rpath == rec_rel:
                            if rhash or rsize:
                                errors.append(f"{lbl}: RECORD self-entry must have empty hash and size")
                            has_self_row = True
                            continue
                        if rpath not in rel_sizes:
                            errors.append(f"{lbl}: RECORD references missing file {rpath!r}")
                            continue
                        if not rhash.startswith("sha256=") or not rsize.isdigit():
                            errors.append(f"{lbl}: RECORD row for {rpath!r} missing sha256 or byte size")
                            continue
                        if int(rsize) != rel_sizes[rpath]:
                            errors.append(f"{lbl}: RECORD size mismatch for {rpath!r}")
                        if check_record_hashes:
                            actual_b64 = base64.urlsafe_b64encode(
                                hashlib.sha256((app_dir / rpath).read_bytes()).digest()
                            ).rstrip(b"=").decode("ascii")
                            if actual_b64 != rhash[len("sha256="):]:
                                errors.append(f"{lbl}: RECORD sha256 mismatch for {rpath!r}")
                    if not has_self_row:
                        errors.append(f"{lbl}: {di}/RECORD missing its own unhashed self-row")
                    unrecorded = sorted(set(rel_sizes.keys()) - rec_seen)
                    if unrecorded:
                        errors.append(f"{lbl}: unpacked wheel has file(s) omitted from RECORD: {', '.join(unrecorded[:4])}")
                except (UnicodeDecodeError, csv.Error, OSError) as exc:
                    errors.append(f"{lbl}: unreadable {di}/RECORD: {exc}")
        else:
            extra_outside = sorted(r for r in rel_sizes if not r.startswith(prefix))
            if extra_outside:
                errors.append(f"{lbl}: contains unexpected file(s) outside {prefix}: {', '.join(extra_outside[:4])}")

    for rp in REQUIRED_APP_PYTHON_MODULES:
        key = f"{prefix}{rp}"
        if rel_sizes.get(key, 0) <= 0:
            errors.append(f"{lbl}: missing or empty {key}")
    for mid in REQUIRED_MODEL_MANIFESTS:
        key = f"{prefix}resources/models/{mid}/manifest.json"
        if rel_sizes.get(key, 0) <= 0:
            errors.append(f"{lbl}: missing or empty {key}")
    for wr in REQUIRED_WEB_RESOURCES:
        key = f"{prefix}web/{wr}"
        if rel_sizes.get(key, 0) <= 0:
            errors.append(f"{lbl}: missing or empty {key}")
    for lf in REQUIRED_LOCALE_FILES:
        key = f"{prefix}locales/{lf}"
        if rel_sizes.get(key, 0) <= 0:
            errors.append(f"{lbl}: missing or empty {key}")

    init_version: Optional[str] = None
    ui_version: Optional[str] = None
    init_p = app_dir / f"{prefix}__init__.py"
    if init_p.is_file():
        init_version = _extract_version_from_init(init_p.read_text(encoding="utf-8", errors="replace"))
    ui_p = app_dir / f"{prefix}web/settings.js"
    if ui_p.is_file():
        ui_version = _extract_version_from_settings_js(ui_p.read_text(encoding="utf-8", errors="replace"))
    _validate_version_fields(
        label=lbl,
        init_version=init_version,
        ui_version=ui_version,
        expected_version=(expected_version or dist_version),
        errors=errors,
    )
    if dist_version and init_version and dist_version != init_version:
        errors.append(f"{lbl}: METADATA Version {dist_version!r} != maya_app/__init__.py __version__ {init_version!r}")

    file_hashes: Dict[str, str] = {}
    if extract_hashes:
        for rel in sorted(rel_sizes):
            if not prefix or rel.startswith(prefix):
                norm_rel = "maya_app/" + rel[len(prefix):]
                try:
                    file_hashes[norm_rel] = hashlib.sha256((app_dir / rel).read_bytes()).hexdigest()
                except OSError as exc:
                    errors.append(f"{lbl}: failed hashing {rel}: {exc}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "layout": layout_name,
        "prefix": prefix,
        "dist_name": dist_name,
        "dist_version": dist_version,
        "dist_info_dir": dist_info_dir,
        "init_version": init_version,
        "ui_version": ui_version,
        "file_hashes": file_hashes,
        "rel_files": sorted(rel_sizes.keys()),
    }
