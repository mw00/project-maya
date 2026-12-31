# SPDX-License-Identifier: MIT
"""Unified production release-index schema and canonical UTF-8 Ed25519 signing.

Shared by:
  - ``tools/maya_core_release_pack.py`` (release producer & verifier)
  - ``tools/maya_core_release_dryrun.py`` (end-to-end release rehearsal)
  - ``maya_app/install/manager.py`` (online & offline installer)

Guarantees:
  - One canonical UTF-8 JSON signing representation (``ensure_ascii=False``,
    ``sort_keys=True``, compact separators, ``allow_nan=False``) across producer,
    rehearsal, and verifier so non-ASCII Unicode metadata always round-trips
    deterministically.
  - Strict 6-model scope (``qwen4moe``, ``ik2``, ``nemochonk``, ``glm53``,
    ``ds4``, ``hy4``) with explicit out-of-scope rejection.
  - Unified ``core``, ``packs``, ``modules``, optional ``app`` bundle, and
    ``releases`` set mapping with repo identity (``1407997858``), ABI/platform
    contracts, and download URLs.
  - Production mode fails closed on ``dry_run=True``, ephemeral/test channels,
    or dry-run placeholder payloads (e.g. ``MAYA_MODULE_DRYRUN_V1``).
"""

from __future__ import annotations

import json
import platform as _platform
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .crypto import (
    CryptoError,
    PublicKeyInput,
    SignatureError,
    canonical_json_bytes,
    normalize_sha256,
    strict_json_loads,
    sign_index,
    verify_index_signature,
    verify_index_signature_with_backend,
)
from .repo_identity import (
    CANONICAL_REPO_SLUG,
    OFFICIAL_REPO_SLUGS,
    PUBLIC_REPO_ID,
    RepoIdentityError,
    require_official_slug,
    verify_index_repo_identity,
)

RELEASE_INDEX_SCHEMA_VERSION: int = 2
LEGACY_INDEX_SCHEMA_VERSION: int = 1
SUPPORTED_INDEX_SCHEMAS: Tuple[int, ...] = (LEGACY_INDEX_SCHEMA_VERSION, RELEASE_INDEX_SCHEMA_VERSION)

MODULE_ABI_MAJOR: int = 1
MODULE_ABI_MINOR: int = 0
BACKEND_ABI_MAJOR: int = 1
DEFAULT_ABI_SEMVER: str = f"{MODULE_ABI_MAJOR}.{MODULE_ABI_MINOR}.0"

IN_SCOPE_MODELS: Tuple[str, ...] = (
    "qwen4moe",
    "ik2",
    "nemochonk",
    "glm53",
    "ds4",
    "hy4",
)
IN_SCOPE_MODEL_SET = frozenset(IN_SCOPE_MODELS)

OUT_OF_SCOPE_MODELS: Tuple[str, ...] = (
    "mm3",
    "ling",
    "qwen38",
    "glm53-744b",
    "ik2-small",
)
OUT_OF_SCOPE_MODEL_SET = frozenset(OUT_OF_SCOPE_MODELS)

ALLOWED_BACKENDS: Tuple[str, ...] = (
    "cuda13",
    "cuda12",
    "hip",
    "hip-win",
    "sycl",
    "metal",
)
_HIP_ROCM_RE = re.compile(r"^hip-rocm[0-9]+$")

PRODUCTION_CHANNEL: str = "production"
DRY_RUN_CHANNEL: str = "dry-run"
ALLOWED_CHANNELS: Tuple[str, ...] = (PRODUCTION_CHANNEL, DRY_RUN_CHANNEL)

CORE_BUILD_MODE_MODULAR: str = "modular"
CORE_BUILD_MODE_BUILTIN: str = "builtin"
ALLOWED_CORE_BUILD_MODES: Tuple[str, ...] = (CORE_BUILD_MODE_MODULAR, CORE_BUILD_MODE_BUILTIN)

CATALOGUE_MAX_BYTES: int = 1024 * 1024

DRY_RUN_PLACEHOLDER_MARKERS: Tuple[bytes, ...] = (
    b"MAYA_MODULE_DRYRUN_V1:",
    b"MAYA_DRYRUN_PLACEHOLDER",
    b"PLACEHOLDER_SO",
)

_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
_SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_MODULE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class ReleaseIndexError(ValueError):
    """Raised when a release index violates schema, scope, platform, ABI, or production rules."""


class VerifiedReleaseIndex(dict):
    """Non-mutated verified signed index dict carrying derived metadata separately (P0-04).

    Iterating, JSON-serialising, or re-verifying this dict sees ONLY the exact
    signed input keys without any injected derived fields.
    """

    def __init__(
        self,
        signed_doc: Mapping[str, Any],
        *,
        verified_repo: Optional[str] = None,
        canonical_repo: Optional[str] = None,
        verified_repo_id: Optional[int] = None,
        verified_platform: Optional[str] = None,
        ed25519_backend: Optional[str] = None,
    ) -> None:
        super().__init__(signed_doc)
        self.signed_document: Dict[str, Any] = dict(signed_doc)
        self.verified_repo: Optional[str] = verified_repo
        self.canonical_repo: Optional[str] = canonical_repo
        self.verified_repo_id: Optional[int] = verified_repo_id
        self.verified_platform: Optional[str] = verified_platform
        self.ed25519_backend: Optional[str] = ed25519_backend
        self.meta: Dict[str, Any] = {
            "verified_repo": verified_repo,
            "canonical_repo": canonical_repo,
            "verified_repo_id": verified_repo_id,
            "verified_platform": verified_platform,
            "ed25519_backend": ed25519_backend,
        }


def current_platform_id() -> str:
    """Return the normalized Maya platform ID for the current host."""
    sys_name = _platform.system().lower()
    machine = _platform.machine().lower()
    arch_map = {
        "amd64": "x86_64",
        "x86_64": "x86_64",
        "x64": "x86_64",
        "arm64": "arm64",
        "aarch64": "arm64",
    }
    arch = arch_map.get(machine, machine or "unknown")
    if sys_name.startswith("linux"):
        return f"linux-{arch}"
    if sys_name.startswith("darwin"):
        return f"macos-{arch}"
    if sys_name.startswith("win"):
        return f"windows-{arch}"
    return f"{sys_name}-{arch}"


def normalize_platform_id(platform_id: str) -> str:
    """Normalize equivalent platform identifiers (e.g. ``win-x64`` -> ``windows-x86_64``)."""
    if not isinstance(platform_id, str) or not platform_id.strip():
        raise ReleaseIndexError(f"invalid platform identifier: {platform_id!r}")
    low = platform_id.strip().lower()
    aliases = {
        "win-x64": "windows-x86_64",
        "win-x86_64": "windows-x86_64",
        "windows-x64": "windows-x86_64",
        "windows-amd64": "windows-x86_64",
        "win32-x64": "windows-x86_64",
        "win-arm64": "windows-arm64",
        "linux-amd64": "linux-x86_64",
        "linux-aarch64": "linux-arm64",
        "darwin-arm64": "macos-arm64",
        "darwin-x86_64": "macos-x86_64",
    }
    norm = aliases.get(low, low)
    if not _TOKEN_RE.match(norm) or ".." in norm:
        raise ReleaseIndexError(f"malformed platform identifier: {platform_id!r}")
    return norm


def platforms_compatible(target_platform: str, host_platform: Optional[str] = None) -> bool:
    """Return True if ``target_platform`` matches ``host_platform`` after alias normalization."""
    host = normalize_platform_id(host_platform or current_platform_id())
    target = normalize_platform_id(target_platform)
    return host == target


def is_allowed_backend_id(backend_id: str) -> bool:
    """Return True if ``backend_id`` is a valid Maya-Core GPU backend pack ID."""
    if not isinstance(backend_id, str) or not backend_id:
        return False
    return backend_id in ALLOWED_BACKENDS or bool(_HIP_ROCM_RE.match(backend_id))


def backend_vendor_for(backend_id: str) -> str:
    """Map a backend pack ID to its single-vendor family (``cuda``, ``hip``, ``sycl``, ``metal``)."""
    if backend_id in ("cuda12", "cuda13"):
        return "cuda"
    if backend_id in ("hip", "hip-win") or _HIP_ROCM_RE.match(backend_id):
        return "hip"
    if backend_id == "sycl":
        return "sycl"
    if backend_id == "metal":
        return "metal"
    raise ReleaseIndexError(f"unsupported backend pack id: {backend_id!r}")


def validate_in_scope_model_id(module_id: str) -> str:
    """Enforce the strict 6-model scope."""
    if not isinstance(module_id, str) or not _MODULE_ID_RE.match(module_id):
        raise ReleaseIndexError(f"invalid module id: {module_id!r}")
    if module_id not in IN_SCOPE_MODEL_SET:
        if module_id in OUT_OF_SCOPE_MODEL_SET:
            raise ReleaseIndexError(
                f"model {module_id!r} is retired from Maya v2.0.0; use v1.2.48 for this model"
            )
        raise ReleaseIndexError(
            f"model {module_id!r} is not in the 6 in-scope Maya-Core models ({', '.join(IN_SCOPE_MODELS)})"
        )
    return module_id


def normalize_core_build_mode(
    raw: Any,
    *,
    default: str = CORE_BUILD_MODE_MODULAR,
) -> str:
    """Validate and normalize core build mode (``modular`` or ``builtin``; defaults to ``modular``, M1)."""
    if raw is None:
        return default
    if not isinstance(raw, str):
        raise ReleaseIndexError(
            f"invalid core_build_mode {raw!r}; expected one of {ALLOWED_CORE_BUILD_MODES}"
        )
    cleaned = raw.strip().lower()
    if cleaned not in ALLOWED_CORE_BUILD_MODES:
        raise ReleaseIndexError(
            f"unsupported core_build_mode {raw!r}; expected one of {ALLOWED_CORE_BUILD_MODES}"
        )
    return cleaned


def extract_core_build_mode(
    index_obj: Mapping[str, Any],
    version: str,
) -> str:
    """Extract and cross-check signed ``core_build_mode`` for ``version`` (defaulting to ``modular``, M1)."""
    core_sec = index_obj.get("core") if isinstance(index_obj.get("core"), Mapping) else {}
    core_entry = core_sec.get(version) if isinstance(core_sec.get(version), Mapping) else {}
    rel_sec = index_obj.get("releases") if isinstance(index_obj.get("releases"), Mapping) else {}
    rel_entry = rel_sec.get(version) if isinstance(rel_sec.get(version), Mapping) else {}

    has_core_mode = "core_build_mode" in core_entry and core_entry.get("core_build_mode") is not None
    has_rel_mode = "core_build_mode" in rel_entry and rel_entry.get("core_build_mode") is not None
    core_mode = normalize_core_build_mode(core_entry.get("core_build_mode")) if has_core_mode else None
    rel_mode = normalize_core_build_mode(rel_entry.get("core_build_mode")) if has_rel_mode else None
    if core_mode is not None and rel_mode is not None and core_mode != rel_mode:
        raise ReleaseIndexError(
            f"release {version!r} disagrees on core_build_mode: core={core_mode!r}, releases={rel_mode!r}"
        )
    if core_mode is not None:
        return core_mode
    if rel_mode is not None:
        return rel_mode
    return CORE_BUILD_MODE_MODULAR


def normalize_builtin_models(
    raw: Any,
    *,
    core_build_mode: str = CORE_BUILD_MODE_MODULAR,
    require_non_empty_for_builtin: bool = False,
) -> Tuple[str, ...]:
    """Validate and normalize verified built-in model IDs bound to a core release (M1)."""
    mode = normalize_core_build_mode(core_build_mode)
    if mode != CORE_BUILD_MODE_BUILTIN:
        if raw is None:
            return ()
        if not isinstance(raw, (list, tuple)) or len(raw) > 0:
            raise ReleaseIndexError(
                f"modular core cannot declare builtin_models (got {raw!r})"
            )
        return ()
    if raw is None:
        if require_non_empty_for_builtin:
            raise ReleaseIndexError(
                "built-in core must explicitly declare non-empty builtin_models"
            )
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ReleaseIndexError(
            f"builtin_models must be a list of in-scope model IDs, got {type(raw).__name__}"
        )
    seen: set[str] = set()
    out: List[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ReleaseIndexError(f"builtin_models contains non-string entry {item!r}")
        mid = validate_in_scope_model_id(item.strip())
        if mid in seen:
            raise ReleaseIndexError(f"builtin_models contains duplicate model id {mid!r}")
        seen.add(mid)
        out.append(mid)
    if require_non_empty_for_builtin and not out:
        raise ReleaseIndexError("built-in core builtin_models must be non-empty")
    return tuple(sorted(out))


def extract_builtin_models(
    index_obj: Mapping[str, Any],
    version: str,
    *,
    require_for_builtin: bool = False,
) -> Tuple[str, ...]:
    """Extract and cross-check signed ``builtin_models`` bound to ``core[version]`` and ``releases[version]`` (M1)."""
    mode = extract_core_build_mode(index_obj, version)
    core_sec = index_obj.get("core") if isinstance(index_obj.get("core"), Mapping) else {}
    core_entry = core_sec.get(version) if isinstance(core_sec.get(version), Mapping) else {}
    rel_sec = index_obj.get("releases") if isinstance(index_obj.get("releases"), Mapping) else {}
    rel_entry = rel_sec.get(version) if isinstance(rel_sec.get(version), Mapping) else {}

    has_core_bm = "builtin_models" in core_entry and core_entry.get("builtin_models") is not None
    has_rel_bm = "builtin_models" in rel_entry and rel_entry.get("builtin_models") is not None
    if mode != CORE_BUILD_MODE_BUILTIN:
        if has_core_bm:
            normalize_builtin_models(core_entry.get("builtin_models"), core_build_mode=mode)
        if has_rel_bm:
            normalize_builtin_models(rel_entry.get("builtin_models"), core_build_mode=mode)
        return ()

    core_bm = (
        normalize_builtin_models(
            core_entry.get("builtin_models"),
            core_build_mode=mode,
            require_non_empty_for_builtin=require_for_builtin,
        )
        if has_core_bm
        else None
    )
    rel_bm = (
        normalize_builtin_models(
            rel_entry.get("builtin_models"),
            core_build_mode=mode,
            require_non_empty_for_builtin=require_for_builtin,
        )
        if has_rel_bm
        else None
    )
    if core_bm is not None and rel_bm is not None and core_bm != rel_bm:
        raise ReleaseIndexError(
            f"release {version!r} disagrees on builtin_models: core={list(core_bm)!r}, releases={list(rel_bm)!r}"
        )
    if core_bm is not None:
        return core_bm
    if rel_bm is not None:
        return rel_bm
    if require_for_builtin:
        raise ReleaseIndexError(
            f"built-in release {version!r} is missing required signed builtin_models inventory"
        )
    return ()


def available_model_families(
    external_modules: Union[Mapping[str, Any], Iterable[str], None] = None,
    builtin_models: Optional[Iterable[str]] = None,
) -> Tuple[str, ...]:
    """Return sorted unique model families available from external module archives or verified built-in core models (M1)."""
    avail: set[str] = set()
    if isinstance(external_modules, Mapping):
        for k in external_modules.keys():
            s = str(k).strip()
            if s:
                avail.add(s)
    elif external_modules is not None:
        for k in external_modules:
            s = str(k).split("@", 1)[0].strip()
            if s:
                avail.add(s)
    if builtin_models is not None:
        for k in builtin_models:
            s = str(k).strip()
            if s:
                avail.add(s)
    return tuple(sorted(avail))


def is_placeholder_payload(data: bytes) -> bool:
    """Return True when raw library bytes match a dry-run ASCII placeholder marker."""
    if not data:
        return True
    head = data[:128]
    for marker in DRY_RUN_PLACEHOLDER_MARKERS:
        if marker in head:
            return True
    return False


def has_native_binary_magic(data: bytes, platform_id: Optional[str] = None) -> bool:
    """Verify native binary header magic (ELF on Linux, PE/MZ on Windows, Mach-O on macOS)."""
    if len(data) < 4:
        return False
    plat = normalize_platform_id(platform_id or current_platform_id())
    if plat.startswith("windows-"):
        return data[:2] == b"MZ"
    if plat.startswith("linux-"):
        return data[:4] == b"\x7fELF"
    if plat.startswith("macos-"):
        return data[:4] in (
            b"\xfe\xed\xfa\xce",
            b"\xce\xfa\xed\xfe",
            b"\xfe\xed\xfa\xcf",
            b"\xcf\xfa\xed\xfe",
            b"\xca\xfe\xba\xbe",
            b"\xbe\xba\xfe\xca",
        )
    return not is_placeholder_payload(data)


def canonical_index_bytes(index_doc: Mapping[str, Any]) -> bytes:
    """Return canonical UTF-8 JSON bytes (excluding ``signature``) using ``ensure_ascii=False``."""
    unsigned = {k: v for k, v in index_doc.items() if k != "signature"}
    return canonical_json_bytes(unsigned)


def render_index_json(index_doc: Mapping[str, Any]) -> bytes:
    """Render deterministic pretty-printed UTF-8 JSON bytes (preserving non-ASCII Unicode)."""
    return (
        json.dumps(
            index_doc,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def sign_release_index(
    index_doc: Mapping[str, Any],
    private_key: Union[bytes, bytearray, str],
    *,
    key_id: Optional[str] = None,
    force_pure_python: bool = False,
) -> Dict[str, Any]:
    """Sign a release index using canonical UTF-8 JSON bytes and Ed25519."""
    return sign_index(
        index_doc,
        private_key,
        key_id=key_id,
        encoding="hex",
        force_pure_python=force_pure_python,
    )


def build_release_index(
    *,
    version: str,
    platform_id: str,
    core_entries: Mapping[str, Mapping[str, Any]],
    pack_entries: Optional[Mapping[str, Mapping[str, Mapping[str, Any]]]] = None,
    module_entries: Optional[Mapping[str, Mapping[str, Mapping[str, Any]]]] = None,
    app_entries: Optional[Mapping[str, Mapping[str, Any]]] = None,
    public_key_hex: str,
    key_id: str = "maya-v2-release-2026",
    repo: str = CANONICAL_REPO_SLUG,
    repo_id: int = PUBLIC_REPO_ID,
    channel: str = PRODUCTION_CHANNEL,
    abi_major: int = MODULE_ABI_MAJOR,
    abi_minor: int = MODULE_ABI_MINOR,
    abi_semver: Optional[str] = None,
    backend_abi_major: int = BACKEND_ABI_MAJOR,
    ephemeral_key: bool = False,
    metadata: Optional[Mapping[str, Any]] = None,
    latest_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct a unified v2 release index dict ready for canonical UTF-8 Ed25519 signing."""
    if not isinstance(version, str) or not _TOKEN_RE.match(version) or ".." in version:
        raise ReleaseIndexError(f"invalid release version: {version!r}")
    norm_plat = normalize_platform_id(platform_id)
    if channel not in ALLOWED_CHANNELS:
        raise ReleaseIndexError(f"unsupported release channel {channel!r}; expected one of {ALLOWED_CHANNELS}")
    is_dry_run = channel != PRODUCTION_CHANNEL
    if not is_dry_run and ephemeral_key:
        raise ReleaseIndexError("ephemeral signing keys are strictly forbidden for production releases")

    matched_repo = require_official_slug(repo)
    if type(repo_id) is not int or repo_id != PUBLIC_REPO_ID:
        raise ReleaseIndexError(f"invalid public repo_id {repo_id!r} (expected {PUBLIC_REPO_ID})")

    eff_abi_semver = abi_semver or f"{abi_major}.{abi_minor}.0"
    if not _SEMVER_RE.match(eff_abi_semver):
        raise ReleaseIndexError(f"invalid abi_semver: {eff_abi_semver!r}")

    if not core_entries:
        raise ReleaseIndexError("release index requires at least one core version entry")

    core_map: Dict[str, Any] = {}
    core_vers: List[str] = []
    for ver, entry in sorted(core_entries.items()):
        if ver == "latest":
            continue
        core_vers.append(ver)
        c_copy = dict(entry)
        c_mode = normalize_core_build_mode(c_copy.get("core_build_mode"))
        c_copy["core_build_mode"] = c_mode
        if c_mode == CORE_BUILD_MODE_BUILTIN:
            raw_bm = c_copy.get("builtin_models")
            bm_tuple = (
                normalize_builtin_models(raw_bm, core_build_mode=c_mode, require_non_empty_for_builtin=True)
                if raw_bm is not None
                else tuple(sorted(IN_SCOPE_MODELS))
            )
            c_copy["builtin_models"] = list(bm_tuple)
        elif "builtin_models" in c_copy:
            normalize_builtin_models(c_copy.get("builtin_models"), core_build_mode=c_mode)
            c_copy.pop("builtin_models", None)
        core_map[ver] = c_copy
    eff_latest = latest_version or (version if version in core_map else core_vers[-1])
    core_map["latest"] = eff_latest

    packs_map: Dict[str, Dict[str, Any]] = {}
    for bid, ver_map in sorted((pack_entries or {}).items()):
        if not is_allowed_backend_id(bid):
            raise ReleaseIndexError(f"unsupported backend pack id {bid!r}")
        pm: Dict[str, Any] = {}
        p_vers: List[str] = []
        for ver, entry in sorted(ver_map.items()):
            if ver == "latest":
                continue
            p_vers.append(ver)
            pm[ver] = dict(entry)
        if p_vers:
            pm["latest"] = eff_latest if eff_latest in pm else p_vers[-1]
            packs_map[bid] = pm

    modules_map: Dict[str, Dict[str, Any]] = {}
    for mid, ver_map in sorted((module_entries or {}).items()):
        validate_in_scope_model_id(mid)
        mm: Dict[str, Any] = {}
        m_vers: List[str] = []
        for ver, entry in sorted(ver_map.items()):
            if ver == "latest":
                continue
            m_vers.append(ver)
            mm[ver] = dict(entry)
        if m_vers:
            mm["latest"] = eff_latest if eff_latest in mm else m_vers[-1]
            modules_map[mid] = mm

    app_map: Dict[str, Any] = {}
    if app_entries:
        a_vers: List[str] = []
        for ver, entry in sorted(app_entries.items()):
            if ver == "latest":
                continue
            a_vers.append(ver)
            app_map[ver] = dict(entry)
        if a_vers:
            app_map["latest"] = eff_latest if eff_latest in app_map else a_vers[-1]

    releases_map: Dict[str, Dict[str, Any]] = {}
    for ver in core_vers:
        rel_packs = sorted(bid for bid, pm in packs_map.items() if ver in pm)
        rel_mods = {mid: ver for mid, mm in sorted(modules_map.items()) if ver in mm}
        rel_entry: Dict[str, Any] = {
            "version": ver,
            "platform": norm_plat,
            "abi": {"major": abi_major, "minor": abi_minor, "semver": eff_abi_semver},
            "core": ver,
            "core_build_mode": core_map[ver]["core_build_mode"],
            "packs": rel_packs,
            "modules": rel_mods,
        }
        if core_map[ver]["core_build_mode"] == CORE_BUILD_MODE_BUILTIN:
            rel_entry["builtin_models"] = list(core_map[ver]["builtin_models"])
        if ver in app_map:
            rel_entry["app"] = ver
        releases_map[ver] = rel_entry

    doc: Dict[str, Any] = {
        "schema": RELEASE_INDEX_SCHEMA_VERSION,
        "version": eff_latest,
        "platform": norm_plat,
        "abi_semver": eff_abi_semver,
        "module_abi": {"major": abi_major, "minor": abi_minor},
        "backend_abi_major": backend_abi_major,
        "repo": matched_repo,
        "repo_id": PUBLIC_REPO_ID,
        "channel": channel,
        "dry_run": is_dry_run,
        "ephemeral_key": bool(ephemeral_key),
        "in_scope_models": list(IN_SCOPE_MODELS),
        "key_id": key_id,
        "public_key": public_key_hex.lower(),
        "signature_algorithm": "ed25519",
        "core": core_map,
        "packs": packs_map,
        "modules": modules_map,
        "releases": releases_map,
    }
    if app_map:
        doc["app"] = app_map
    if metadata:
        doc["metadata"] = dict(metadata)
    return doc


def _validate_artifact_entry(
    entry: Mapping[str, Any],
    *,
    label: str,
    require_urls: bool,
    production: bool,
) -> None:
    if not isinstance(entry, Mapping):
        raise ReleaseIndexError(f"{label}: entry must be a JSON object")
    sha = entry.get("sha256")
    try:
        normalize_sha256(str(sha or ""))
    except ValueError as exc:
        raise ReleaseIndexError(f"{label}: invalid sha256 ({exc})") from exc
    size = entry.get("size")
    if size is not None:
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ReleaseIndexError(f"{label}: size must be a positive integer")
    elif production:
        raise ReleaseIndexError(f"{label}: production artifact entry requires positive integer 'size'")
    if require_urls:
        url = entry.get("url")
        urls = entry.get("urls")
        has_url = isinstance(url, str) and bool(url.strip())
        has_urls = isinstance(urls, list) and bool(urls) and all(isinstance(u, str) and u.strip() for u in urls)
        if not has_url and not has_urls:
            raise ReleaseIndexError(f"{label}: missing download 'url' or 'urls'")
    if production and entry.get("dry_run") is True:
        raise ReleaseIndexError(f"{label}: dry_run artifact entry is forbidden in production")
    if production and entry.get("placeholder") is True:
        raise ReleaseIndexError(f"{label}: placeholder artifact entry is forbidden in production")


def verify_release_index(
    index_obj: Mapping[str, Any],
    *,
    public_key: PublicKeyInput,
    production: bool = False,
    expected_platform: Optional[str] = None,
    expected_repo: Optional[str] = None,
    allowed_repos: Sequence[str] = OFFICIAL_REPO_SLUGS,
    engine_abi: Tuple[int, int] = (MODULE_ABI_MAJOR, MODULE_ABI_MINOR),
    backend_abi_major: int = BACKEND_ABI_MAJOR,
    allow_loopback_urls: bool = False,
    force_pure_python: bool = False,
    require_all_in_scope_models: Optional[bool] = None,
) -> VerifiedReleaseIndex:
    """Verify Ed25519 signature, schema, repo identity, platform, ABI, and production rules.

    Retains the exact signed input document unmodified (derived verification
    metadata is attached on ``.meta`` / ``.verified_repo`` / ``.verified_repo_id``).

    When ``production=True``:
    - Requires exact production schema version (``RELEASE_INDEX_SCHEMA_VERSION == 2``).
    - Requires explicit non-empty ``key_id`` matching a pinned key.
    - Rejects ``dry_run=True``, ``channel != "production"``, or ``ephemeral_key=True``.
    - Requires numeric ``repo_id == 1407997858`` and official public repo slug.
    - Requires host platform match (defaults ``expected_platform`` to ``current_platform_id()``).
    - Requires complete ``module_abi``, ``backend_abi_major``, ``abi_semver``, and entry points.
    - Validates ``core``, ``packs``, ``modules``, ``app``, and ``releases`` sections completely,
      enforcing the full 6-model compatibility catalogue by default in production unless
      an explicit fixture passes ``require_all_in_scope_models=False``.
    """
    if not isinstance(index_obj, Mapping):
        raise ReleaseIndexError("release index must be a JSON object")

    # 1. Fail closed on Ed25519 signature over canonical UTF-8 JSON bytes and record active backend.
    _canon_bytes, used_ed25519_backend = verify_index_signature_with_backend(
        index_obj,
        public_key,
        require_key_id=production,
        force_pure_python=force_pure_python,
    )

    schema = index_obj.get("schema")
    if production:
        if not isinstance(schema, int) or isinstance(schema, bool) or schema != RELEASE_INDEX_SCHEMA_VERSION:
            raise ReleaseIndexError(
                f"production release index requires schema {RELEASE_INDEX_SCHEMA_VERSION}, got {schema!r}"
            )
    elif not isinstance(schema, int) or isinstance(schema, bool) or schema not in SUPPORTED_INDEX_SCHEMAS:
        raise ReleaseIndexError(f"unsupported release index schema: {schema!r}")

    # 2. Enforce production hygiene gates.
    if production:
        if index_obj.get("dry_run") is not False:
            raise ReleaseIndexError("production installer rejects dry_run release index")
        if index_obj.get("channel") != PRODUCTION_CHANNEL:
            raise ReleaseIndexError(
                f"production installer rejects channel {index_obj.get('channel')!r} (expected 'production')"
            )
        if index_obj.get("ephemeral_key") is True:
            raise ReleaseIndexError("production installer rejects ephemeral-key release index")

    # 3. Repository identity validation (mandatory in production or when repo fields/expected_repo present).
    has_repo_fields = any(k in index_obj for k in ("repo", "verified_repo", "repo_id", "github_repo_id"))
    identity_info: Optional[Dict[str, Any]] = None
    if production or expected_repo is not None or has_repo_fields:
        try:
            identity_info = verify_index_repo_identity(
                index_obj,
                expected_repo=expected_repo,
                allowed_repos=allowed_repos,
                require_numeric_repo_id=production,
                allow_loopback_urls=allow_loopback_urls,
            )
        except RepoIdentityError as exc:
            raise SignatureError(str(exc)) from exc

    # 4. Platform and complete ABI contract validation.
    eff_expected_platform = expected_platform if expected_platform is not None else (
        current_platform_id() if production else None
    )
    norm_idx_plat: Optional[str] = None
    idx_platform = index_obj.get("platform")
    if idx_platform is not None:
        norm_idx_plat = normalize_platform_id(str(idx_platform))
        if eff_expected_platform is not None and not platforms_compatible(norm_idx_plat, eff_expected_platform):
            raise ReleaseIndexError(
                f"release index platform {norm_idx_plat!r} does not match target platform "
                f"{normalize_platform_id(eff_expected_platform)!r}"
            )
    elif production:
        raise ReleaseIndexError("production release index is missing required 'platform' field")

    mod_abi = index_obj.get("module_abi")
    if mod_abi is not None:
        if (
            not isinstance(mod_abi, Mapping)
            or not isinstance(mod_abi.get("major"), int)
            or isinstance(mod_abi.get("major"), bool)
            or not isinstance(mod_abi.get("minor"), int)
            or isinstance(mod_abi.get("minor"), bool)
        ):
            raise ReleaseIndexError(f"malformed module_abi in release index: {mod_abi!r}")
        eng_major, eng_minor = engine_abi
        if mod_abi["major"] != eng_major or mod_abi["minor"] > eng_minor:
            raise ReleaseIndexError(
                f"incompatible release index module_abi {mod_abi['major']}.{mod_abi['minor']} "
                f"(host ABI {eng_major}.{eng_minor})"
            )
    elif production:
        raise ReleaseIndexError("production release index is missing required 'module_abi' field")

    idx_backend_abi = index_obj.get("backend_abi_major")
    if idx_backend_abi is not None:
        if not isinstance(idx_backend_abi, int) or isinstance(idx_backend_abi, bool) or idx_backend_abi != backend_abi_major:
            raise ReleaseIndexError(
                f"incompatible backend_abi_major {idx_backend_abi!r} (expected {backend_abi_major})"
            )
    elif production:
        raise ReleaseIndexError("production release index is missing required 'backend_abi_major' field")

    idx_abi_semver = index_obj.get("abi_semver")
    if idx_abi_semver is not None:
        if not isinstance(idx_abi_semver, str) or not _SEMVER_RE.match(idx_abi_semver):
            raise ReleaseIndexError(f"malformed abi_semver in release index: {idx_abi_semver!r}")
    elif production:
        raise ReleaseIndexError("production release index is missing required 'abi_semver' field")

    # 5. Validate sections (core, packs, modules, app, releases).
    core_sec = index_obj.get("core")
    if isinstance(core_sec, Mapping):
        for ver, entry in core_sec.items():
            if ver == "latest":
                continue
            _validate_artifact_entry(
                entry,
                label=f"core[{ver}]",
                require_urls=production,
                production=production,
            )
            if production:
                ep = entry.get("entrypoint")
                if not isinstance(ep, str) or not ep.strip():
                    raise ReleaseIndexError(f"core[{ver}]: production core entry requires non-empty 'entrypoint'")
            if "core_build_mode" in entry and entry.get("core_build_mode") is not None:
                c_mode_val = normalize_core_build_mode(entry.get("core_build_mode"))
            else:
                c_mode_val = CORE_BUILD_MODE_MODULAR
            if "builtin_models" in entry or (production and c_mode_val == CORE_BUILD_MODE_BUILTIN):
                normalize_builtin_models(
                    entry.get("builtin_models"),
                    core_build_mode=c_mode_val,
                    require_non_empty_for_builtin=(production and c_mode_val == CORE_BUILD_MODE_BUILTIN),
                )
    elif production:
        raise ReleaseIndexError("production release index is missing required 'core' section")

    packs_sec = index_obj.get("packs")
    if isinstance(packs_sec, Mapping):
        for bid, p_vers in packs_sec.items():
            if not is_allowed_backend_id(bid):
                raise ReleaseIndexError(f"release index contains unsupported backend pack {bid!r}")
            if not isinstance(p_vers, Mapping):
                raise ReleaseIndexError(f"packs[{bid}] must be a version mapping")
            for ver, entry in p_vers.items():
                if ver == "latest":
                    continue
                _validate_artifact_entry(
                    entry,
                    label=f"packs[{bid}][{ver}]",
                    require_urls=production,
                    production=production,
                )
                if production:
                    if "backend_abi_major" not in entry:
                        raise ReleaseIndexError(
                            f"packs[{bid}][{ver}]: production pack entry requires 'backend_abi_major'"
                        )
                    p_abi = entry.get("backend_abi_major")
                    if not isinstance(p_abi, int) or isinstance(p_abi, bool) or p_abi != backend_abi_major:
                        raise ReleaseIndexError(
                            f"packs[{bid}][{ver}]: incompatible backend_abi_major {p_abi!r}"
                        )

    mods_sec = index_obj.get("modules")
    if "modules" in index_obj and not isinstance(mods_sec, Mapping):
        raise ReleaseIndexError("release index 'modules' section must be a mapping")
    if isinstance(mods_sec, Mapping):
        for mid, m_vers in mods_sec.items():
            if production or schema >= RELEASE_INDEX_SCHEMA_VERSION:
                validate_in_scope_model_id(mid)
            if not isinstance(m_vers, Mapping):
                raise ReleaseIndexError(f"modules[{mid}] must be a version mapping")
            non_latest_vers = [k for k in m_vers.keys() if k != "latest"]
            if production and not non_latest_vers:
                raise ReleaseIndexError(f"modules[{mid}] has no signed version entries")
            for ver, entry in m_vers.items():
                if ver == "latest":
                    continue
                _validate_artifact_entry(
                    entry,
                    label=f"modules[{mid}][{ver}]",
                    require_urls=production,
                    production=production,
                )

    app_sec = index_obj.get("app")
    if app_sec is not None:
        if not isinstance(app_sec, Mapping):
            raise ReleaseIndexError("release index 'app' section must be a version mapping")
        for ver, entry in app_sec.items():
            if ver == "latest":
                continue
            _validate_artifact_entry(
                entry,
                label=f"app[{ver}]",
                require_urls=production,
                production=production,
            )
    elif production:
        raise ReleaseIndexError("production release index requires signed 'app' section")

    if production:
        rel_sec = index_obj.get("releases")
        if not isinstance(rel_sec, Mapping) or not rel_sec:
            raise ReleaseIndexError("production release index requires non-empty 'releases' mapping")
        for rver, rmeta in rel_sec.items():
            if not isinstance(rmeta, Mapping):
                raise ReleaseIndexError(f"releases[{rver}] must be a mapping")
            if (
                rver == "latest"
                or rmeta.get("core") != rver
                or not isinstance(core_sec, Mapping)
                or rver not in core_sec
                or not isinstance(core_sec[rver], Mapping)
            ):
                raise ReleaseIndexError(f"releases[{rver}] core pointer does not match signed core section")
            r_plat = rmeta.get("platform")
            if not isinstance(r_plat, str) or not r_plat.strip():
                raise ReleaseIndexError(f"releases[{rver}] is missing required 'platform' field")
            if norm_idx_plat is not None and not platforms_compatible(str(r_plat), norm_idx_plat):
                raise ReleaseIndexError(f"releases[{rver}] platform {r_plat!r} disagrees with index platform {norm_idx_plat!r}")
            r_packs = rmeta.get("packs")
            if not isinstance(r_packs, list):
                raise ReleaseIndexError(f"releases[{rver}] requires explicit signed 'packs' list")
            if isinstance(packs_sec, Mapping) and any(k != "latest" for k in packs_sec) and not r_packs:
                raise ReleaseIndexError(f"releases[{rver}] requires non-empty signed 'packs' compatibility list")
            for p_id in r_packs:
                if not isinstance(p_id, str) or not is_allowed_backend_id(p_id):
                    raise ReleaseIndexError(f"releases[{rver}] contains unsupported pack id {p_id!r}")
                if (
                    not isinstance(packs_sec, Mapping)
                    or p_id not in packs_sec
                    or rver not in packs_sec[p_id]
                    or not isinstance(packs_sec[p_id][rver], Mapping)
                ):
                    raise ReleaseIndexError(f"releases[{rver}] references missing pack {p_id!r}@{rver}")
            eff_build_mode = extract_core_build_mode(index_obj, str(rver))
            is_builtin_core = eff_build_mode == CORE_BUILD_MODE_BUILTIN
            extract_builtin_models(index_obj, str(rver), require_for_builtin=is_builtin_core)
            r_mods = rmeta.get("modules")
            if not isinstance(r_mods, Mapping):
                raise ReleaseIndexError(f"releases[{rver}] requires signed 'modules' compatibility map")
            if not is_builtin_core and not r_mods:
                raise ReleaseIndexError(f"releases[{rver}] requires non-empty signed 'modules' compatibility map")
            for m_id, m_ver in r_mods.items():
                validate_in_scope_model_id(str(m_id))
                if not isinstance(m_ver, str) or not m_ver.strip():
                    raise ReleaseIndexError(f"releases[{rver}] module {m_id!r} requires non-empty version pin")
                if (
                    m_ver == "latest"
                    or not isinstance(mods_sec, Mapping)
                    or m_id not in mods_sec
                    or m_ver not in mods_sec[m_id]
                    or not isinstance(mods_sec[m_id][m_ver], Mapping)
                ):
                    raise ReleaseIndexError(
                        f"releases[{rver}] module {m_id!r} pin {m_ver!r} must reference a concrete signed module artifact"
                    )
            # L1 P0-05 / M1: Enforce the packer's exact empty-or-complete rule for EVERY production release.
            # A modular core MUST declare all 6 external modules; a built-in core may declare either 0 or all 6
            # external modules, NEVER a partial non-empty subset (e.g. 1-of-6).
            if production and require_all_in_scope_models is False:
                raise ReleaseIndexError(
                    "production release verification forbids disabling full 6-model catalogue completeness"
                )
            declared_for_ver = (
                {
                    str(mid)
                    for mid, mvers in mods_sec.items()
                    if isinstance(mvers, Mapping) and str(rver) in mvers and isinstance(mvers[str(rver)], Mapping)
                }
                if isinstance(mods_sec, Mapping)
                else set()
            )
            r_mod_keys = {str(k) for k in r_mods.keys()}
            if not is_builtin_core or r_mod_keys or declared_for_ver:
                missing_rel_mods = sorted(IN_SCOPE_MODEL_SET - r_mod_keys)
                if missing_rel_mods:
                    raise ReleaseIndexError(
                        f"releases[{rver}] modules compatibility map is missing required production module(s): "
                        + ", ".join(missing_rel_mods)
                    )
                missing_compat = sorted(declared_for_ver - r_mod_keys)
                if missing_compat:
                    raise ReleaseIndexError(
                        f"releases[{rver}] modules compatibility map omits declared module(s): {', '.join(missing_compat)}"
                    )
            r_app = rmeta.get("app")
            if not isinstance(r_app, str) or not r_app.strip():
                raise ReleaseIndexError(f"releases[{rver}] is missing required signed 'app' compatibility entry")
            if r_app == "latest" or not isinstance(app_sec, Mapping) or r_app not in app_sec or not isinstance(app_sec[r_app], Mapping):
                raise ReleaseIndexError(f"releases[{rver}] references missing app version {r_app!r}")

        # L1 P0-05: Top-level modules catalogue must also satisfy empty-or-complete across all versions,
        # allowing mixed-version indexes (e.g. modular 2.0.0 + built-in 2.0.1) while rejecting any
        # partial top-level catalogue or partial unreferenced module version.
        top_mods_set = (
            {
                str(mid)
                for mid, mvers in mods_sec.items()
                if isinstance(mvers, Mapping) and any(k != "latest" for k in mvers)
            }
            if isinstance(mods_sec, Mapping)
            else set()
        )
        any_modular_release = any(
            extract_core_build_mode(index_obj, str(rv)) != CORE_BUILD_MODE_BUILTIN
            for rv in rel_sec.keys()
        )
        if any_modular_release or top_mods_set:
            missing_top_mods = sorted(IN_SCOPE_MODEL_SET - top_mods_set)
            if missing_top_mods:
                raise ReleaseIndexError(
                    "production release index top-level modules catalogue is missing required model(s): "
                    + ", ".join(missing_top_mods)
                )
        if isinstance(mods_sec, Mapping) and top_mods_set:
            referenced_mod_pairs: set[Tuple[str, str]] = set()
            for rmeta in rel_sec.values():
                rm = rmeta.get("modules") if isinstance(rmeta, Mapping) else None
                if isinstance(rm, Mapping):
                    for mid, mver in rm.items():
                        referenced_mod_pairs.add((str(mid), str(mver)))
            unreferenced_by_ver: Dict[str, set[str]] = {}
            for mid, mvers in mods_sec.items():
                if not isinstance(mvers, Mapping):
                    continue
                for mver in mvers.keys():
                    if mver == "latest":
                        continue
                    if (str(mid), str(mver)) not in referenced_mod_pairs:
                        unreferenced_by_ver.setdefault(str(mver), set()).add(str(mid))
            for mver, mids in sorted(unreferenced_by_ver.items()):
                missing_unref = sorted(IN_SCOPE_MODEL_SET - mids)
                if missing_unref:
                    raise ReleaseIndexError(
                        f"production release index top-level modules version {mver!r} is incomplete and unreferenced "
                        f"(missing: {', '.join(missing_unref)})"
                    )
    elif require_all_in_scope_models:
        rel_sec_opt = index_obj.get("releases")
        top_mods_opt = (
            {
                str(mid)
                for mid, mvers in mods_sec.items()
                if isinstance(mvers, Mapping) and any(k != "latest" for k in mvers)
            }
            if isinstance(mods_sec, Mapping)
            else set()
        )
        if isinstance(rel_sec_opt, Mapping) and rel_sec_opt:
            any_mod_opt = False
            for rver, rmeta in rel_sec_opt.items():
                if not isinstance(rmeta, Mapping):
                    continue
                r_mode_opt = extract_core_build_mode(index_obj, str(rver))
                r_is_bi_opt = r_mode_opt == CORE_BUILD_MODE_BUILTIN
                if not r_is_bi_opt:
                    any_mod_opt = True
                r_mods_opt = rmeta.get("modules") if isinstance(rmeta.get("modules"), Mapping) else {}
                for om_id, om_ver in r_mods_opt.items():
                    if not isinstance(om_ver, str) or not om_ver.strip() or om_ver == "latest":
                        raise ReleaseIndexError(
                            f"releases[{rver}] module {om_id!r} pin {om_ver!r} must reference a concrete module artifact"
                        )
                    if isinstance(mods_sec, Mapping) and (
                        om_id not in mods_sec
                        or om_ver not in mods_sec[om_id]
                        or not isinstance(mods_sec[om_id][om_ver], Mapping)
                    ):
                        raise ReleaseIndexError(
                            f"releases[{rver}] module {om_id!r} pin {om_ver!r} must reference a concrete module artifact"
                        )
                r_mod_keys_opt = {str(k) for k in r_mods_opt.keys()}
                decl_opt = (
                    {
                        str(mid)
                        for mid, mvers in mods_sec.items()
                        if isinstance(mvers, Mapping) and str(rver) in mvers and isinstance(mvers[str(rver)], Mapping)
                    }
                    if isinstance(mods_sec, Mapping)
                    else set()
                )
                if not r_is_bi_opt or r_mod_keys_opt or decl_opt:
                    missing_opt = sorted(IN_SCOPE_MODEL_SET - r_mod_keys_opt)
                    if missing_opt:
                        raise ReleaseIndexError(
                            f"releases[{rver}] modules compatibility map is missing required model(s): {', '.join(missing_opt)}"
                        )
            if any_mod_opt or top_mods_opt:
                missing_top_opt = sorted(IN_SCOPE_MODEL_SET - top_mods_opt)
                if missing_top_opt:
                    raise ReleaseIndexError(
                        "release index top-level modules catalogue is missing required model(s): "
                        + ", ".join(missing_top_opt)
                    )
        elif top_mods_opt:
            missing_top_opt = sorted(IN_SCOPE_MODEL_SET - top_mods_opt)
            if missing_top_opt:
                raise ReleaseIndexError(
                    "release index top-level modules catalogue is missing required model(s): "
                    + ", ".join(missing_top_opt)
                )

    return VerifiedReleaseIndex(
        index_obj,
        verified_repo=identity_info["verified_repo"] if identity_info else None,
        canonical_repo=identity_info["canonical_repo"] if identity_info else None,
        verified_repo_id=identity_info.get("repo_id") if identity_info else None,
        verified_platform=norm_idx_plat,
        ed25519_backend=used_ed25519_backend,
    )


def _default_pack_ids(
    available: Iterable[str], platform_id: str, preferred_packs: Sequence[str],
) -> List[str]:
    """Choose among the validated alternatives for each vendor in this release."""
    windows = normalize_platform_id(platform_id).startswith("windows-")
    by_vendor: Dict[str, List[str]] = {}
    for bid in available:
        vendor = backend_vendor_for(bid)
        if (bid == "hip-win" and not windows) or (bid.startswith("hip-rocm") and windows):
            continue
        by_vendor.setdefault(vendor, []).append(bid)

    def priority(bid: str) -> Tuple[bool, int, str]:
        if bid.startswith("hip-rocm"):
            return bid in preferred_packs, int(bid[len("hip-rocm"):]), bid
        return bid in preferred_packs, int(bid in ("cuda13", "hip-win")), bid

    return [max(by_vendor[vendor], key=priority) for vendor in sorted(by_vendor)]


def resolve_release_set(
    index_obj: Mapping[str, Any],
    *,
    version: Optional[str] = None,
    packs: Optional[Sequence[str]] = None,
    preferred_packs: Sequence[str] = (),
    modules: Optional[Sequence[str]] = None,
    include_app: bool = False,
    production: Optional[bool] = None,
) -> Dict[str, Any]:
    """Resolve one coherent release set (core + packs + modules + optional app) before any download."""
    core_sec = index_obj.get("core")
    if not isinstance(core_sec, Mapping) or not core_sec:
        raise ReleaseIndexError("index.json is missing 'core' section")

    if version is not None:
        rel_ver = str(version)
        if rel_ver not in core_sec or not isinstance(core_sec[rel_ver], Mapping):
            raise ReleaseIndexError(f"core version {rel_ver!r} not found in release index")
    else:
        latest = core_sec.get("latest")
        if isinstance(latest, str) and latest in core_sec and isinstance(core_sec[latest], Mapping):
            rel_ver = latest
        else:
            candidates = sorted(k for k, v in core_sec.items() if k != "latest" and isinstance(v, Mapping))
            if not candidates:
                raise ReleaseIndexError("index.json has no selectable core version")
            rel_ver = candidates[-1]

    releases_sec = index_obj.get("releases")
    is_strict_rel = (
        index_obj.get("channel") == PRODUCTION_CHANNEL
        or index_obj.get("schema", 1) >= RELEASE_INDEX_SCHEMA_VERSION
    )
    rel_meta: Mapping[str, Any] = {}
    if isinstance(releases_sec, Mapping) and isinstance(releases_sec.get(rel_ver), Mapping):
        rel_meta = releases_sec[rel_ver]
    elif is_strict_rel:
        raise ReleaseIndexError(
            f"signed release index is missing required releases[{rel_ver!r}] compatibility record"
        )

    core_build_mode = extract_core_build_mode(index_obj, rel_ver)
    is_builtin_core = core_build_mode == CORE_BUILD_MODE_BUILTIN
    packs_sec = index_obj.get("packs") if isinstance(index_obj.get("packs"), Mapping) else {}
    chosen_packs: Dict[str, Tuple[str, Mapping[str, Any]]] = {}
    if is_strict_rel and not isinstance(rel_meta.get("packs"), list):
        raise ReleaseIndexError(f"signed release {rel_ver!r} is missing required 'packs' compatibility list")
    if is_strict_rel:
        if not isinstance(rel_meta.get("modules"), Mapping):
            raise ReleaseIndexError(f"signed release {rel_ver!r} is missing required 'modules' compatibility map")
        if not is_builtin_core and not rel_meta.get("modules"):
            raise ReleaseIndexError(f"signed release {rel_ver!r} is missing required non-empty 'modules' compatibility map")
    allowed_rel_packs = set(rel_meta.get("packs")) if isinstance(rel_meta.get("packs"), list) else None
    requested_packs: Sequence[str] = (
        packs
        if packs is not None
        else (rel_meta.get("packs") if isinstance(rel_meta.get("packs"), list) else [])
    )
    seen_pack_ids: set[str] = set()
    seen_vendors: Dict[str, str] = {}
    for bid in requested_packs:
        if not is_allowed_backend_id(bid):
            raise ReleaseIndexError(f"unsupported backend pack {bid!r}")
        if bid in seen_pack_ids:
            raise ReleaseIndexError(f"duplicate backend pack {bid!r} in release selection")
        seen_pack_ids.add(bid)
        if allowed_rel_packs is not None and bid not in allowed_rel_packs:
            raise ReleaseIndexError(f"backend pack {bid!r} is not authorised by signed release {rel_ver!r}")
        vendor = backend_vendor_for(bid)
        if packs is not None and vendor in seen_vendors and seen_vendors[vendor] != bid:
            raise ReleaseIndexError(
                f"conflicting backend packs for vendor {vendor!r}: {seen_vendors[vendor]!r} and {bid!r} "
                "(only one pack per GPU vendor may be installed)"
            )
        seen_vendors[vendor] = bid
        p_vers = packs_sec.get(bid)
        if not isinstance(p_vers, Mapping):
            raise ReleaseIndexError(f"backend pack {bid!r} not found in release index")
        if rel_ver in p_vers and isinstance(p_vers[rel_ver], Mapping):
            p_ver = rel_ver
        elif not is_strict_rel and isinstance(p_vers.get("latest"), str):
            p_ver = p_vers["latest"]
        else:
            raise ReleaseIndexError(
                f"backend pack {bid!r} has no exact version {rel_ver!r} authorised by signed release (independent latest fallback forbidden)"
            )
        if not isinstance(p_ver, str) or p_ver not in p_vers or not isinstance(p_vers[p_ver], Mapping):
            raise ReleaseIndexError(f"backend pack {bid!r} has no compatible version for release {rel_ver!r}")
        chosen_packs[bid] = (p_ver, p_vers[p_ver])

    if packs is None:
        platform_id = index_obj.get("platform") or current_platform_id()
        selected = _default_pack_ids(chosen_packs, platform_id, preferred_packs)
        chosen_packs = {bid: chosen_packs[bid] for bid in selected}

    raw_mods_sec = index_obj.get("modules")
    if "modules" in index_obj and not isinstance(raw_mods_sec, Mapping):
        raise ReleaseIndexError("index.json 'modules' section must be a mapping")
    mods_sec = raw_mods_sec if isinstance(raw_mods_sec, Mapping) else {}
    chosen_modules: Dict[str, Tuple[str, Mapping[str, Any]]] = {}
    if modules is not None:
        requested_mods: List[Tuple[str, Optional[str]]] = []
        seen_mod_ids: set[str] = set()
        for spec in modules:
            if "@" in spec:
                mid, mver = spec.split("@", 1)
                mid_c, mver_c = mid.strip(), mver.strip() or None
            else:
                mid_c, mver_c = spec.strip(), None
            if not mid_c:
                raise ReleaseIndexError("empty module ID in selection")
            if mid_c in seen_mod_ids:
                raise ReleaseIndexError(f"duplicate module {mid_c!r} in release selection")
            seen_mod_ids.add(mid_c)
            requested_mods.append((mid_c, mver_c))
    elif isinstance(rel_meta.get("modules"), Mapping):
        requested_mods = [(str(mid), str(mver)) for mid, mver in sorted(rel_meta["modules"].items())]
    else:
        requested_mods = [(str(mid), None) for mid in sorted(mods_sec)]

    rel_mod_pins = rel_meta.get("modules") if isinstance(rel_meta.get("modules"), Mapping) else None
    for mid, pinned_ver in requested_mods:
        if index_obj.get("schema", 1) >= RELEASE_INDEX_SCHEMA_VERSION or mid in OUT_OF_SCOPE_MODEL_SET:
            validate_in_scope_model_id(mid)
        m_vers = mods_sec.get(mid)
        if not isinstance(m_vers, Mapping):
            raise ReleaseIndexError(f"module {mid!r} not found in release index")
        if rel_mod_pins is not None and mid in rel_mod_pins and isinstance(rel_mod_pins[mid], str):
            auth_ver = rel_mod_pins[mid]
            if pinned_ver is not None and pinned_ver != auth_ver:
                raise ReleaseIndexError(
                    f"module {mid!r} requested version {pinned_ver!r} conflicts with signed release pin {auth_ver!r}"
                )
            m_ver = auth_ver
        elif pinned_ver is not None:
            if rel_mod_pins is not None and mid not in rel_mod_pins:
                raise ReleaseIndexError(f"module {mid!r} is not authorised by signed release {rel_ver!r}")
            m_ver = pinned_ver
        elif rel_ver in m_vers and isinstance(m_vers[rel_ver], Mapping):
            if rel_mod_pins is not None and mid not in rel_mod_pins:
                raise ReleaseIndexError(f"module {mid!r} is not authorised by signed release {rel_ver!r}")
            m_ver = rel_ver
        elif index_obj.get("channel") != PRODUCTION_CHANNEL and rel_mod_pins is None and isinstance(m_vers.get("latest"), str):
            m_ver = m_vers["latest"]
        else:
            raise ReleaseIndexError(
                f"module {mid!r} has no exact version authorised for release {rel_ver!r} (independent latest fallback forbidden)"
            )
        if not m_ver or m_ver not in m_vers or not isinstance(m_vers[m_ver], Mapping):
            raise ReleaseIndexError(f"module {mid!r} version {m_ver!r} not found in release index")
        chosen_modules[mid] = (m_ver, m_vers[m_ver])

    eff_prod = bool(production) if production is not None else (index_obj.get("channel") == PRODUCTION_CHANNEL)
    builtin_models = extract_builtin_models(
        index_obj,
        rel_ver,
        require_for_builtin=(eff_prod and is_builtin_core),
    )
    if eff_prod and (not is_builtin_core or chosen_modules):
        missing_prod_mods = sorted(IN_SCOPE_MODEL_SET - set(chosen_modules.keys()))
        if missing_prod_mods:
            raise ReleaseIndexError(
                f"modular production release {rel_ver!r} requires all {len(IN_SCOPE_MODELS)} production modules; "
                f"missing: {', '.join(missing_prod_mods)}"
            )

    chosen_app: Optional[Tuple[str, Mapping[str, Any]]] = None
    app_sec = index_obj.get("app") if isinstance(index_obj.get("app"), Mapping) else {}
    if is_strict_rel or (include_app and (app_sec or "app" in rel_meta)):
        rel_app_ver = rel_meta.get("app")
        if is_strict_rel:
            if isinstance(rel_app_ver, str) and rel_app_ver:
                if rel_app_ver not in app_sec or not isinstance(app_sec[rel_app_ver], Mapping):
                    raise ReleaseIndexError(
                        f"signed release {rel_ver!r} references missing app version {rel_app_ver!r}"
                    )
                chosen_app = (rel_app_ver, app_sec[rel_app_ver])
            elif include_app or app_sec or index_obj.get("channel") == PRODUCTION_CHANNEL:
                raise ReleaseIndexError(
                    f"signed release {rel_ver!r} does not authorise a signed app version (independent latest fallback forbidden)"
                )
        else:
            a_ver = rel_app_ver if isinstance(rel_app_ver, str) else (
                rel_ver if rel_ver in app_sec else app_sec.get("latest")
            )
            if isinstance(a_ver, str) and a_ver in app_sec and isinstance(app_sec[a_ver], Mapping):
                chosen_app = (a_ver, app_sec[a_ver])

    return {
        "version": rel_ver,
        "platform": str(index_obj.get("platform") or ""),
        "core": (rel_ver, core_sec[rel_ver]),
        "core_build_mode": core_build_mode,
        "builtin_models": builtin_models,
        "available_models": available_model_families(chosen_modules, builtin_models),
        "packs": chosen_packs,
        "modules": chosen_modules,
        "app": chosen_app,
    }


PRODUCTION_CATALOGUE_FILENAME: str = "production-catalogue.json"

# Canonical reviewed 6-model production catalogue matching Phase 5B native R4-P0-01
# (maya-core/src/loader/modules.cpp + maya-core/src/exec/inspect.cpp:3364-3521).
PRODUCTION_CATALOGUE_DOC: Mapping[str, Any] = {
    "spec": "docs/maya-core/spec/modules.md",
    "schema": 1,
    "catalogue_version": "2.0.0",
    "module_abi": {
        "major": MODULE_ABI_MAJOR,
        "minor": MODULE_ABI_MINOR,
    },
    "models": [
        {
            "id": "qwen4moe",
            "display_name": "Qwen4 MoE",
            "module_version": "1.0",
            "formats": ["gguf", "fitq"],
            "gguf_architecture": ["qwen4exp"],
            "hf_model_types": ["qwen4exp", "qwen4_moe"],
            "variants": ["moe"],
        },
        {
            "id": "ik2",
            "display_name": "Inkling 2 Mini",
            "module_version": "1.0",
            "formats": ["gguf"],
            "gguf_architecture": ["inkling2", "inkling2_loop"],
            "hf_model_types": ["inkling2"],
            "variants": ["inkling2-mini"],
        },
        {
            "id": "nemochonk",
            "display_name": "NemoChonk (Mistral 5 Nano)",
            "module_version": "1.0",
            "formats": ["gguf"],
            "gguf_architecture": ["nemochonk"],
            "hf_model_types": ["nemochonk", "mistral5"],
            "variants": ["nemochonk-nano-95b"],
        },
        {
            "id": "glm53",
            "display_name": "GLM-5.3-Flash",
            "module_version": "1.0",
            "formats": ["gguf", "exl3"],
            "gguf_architecture": ["glm53", "glm5-next", "glm5next"],
            "hf_model_types": ["glm5_3"],
            "variants": ["glm53-flash"],
        },
        {
            "id": "ds4",
            "display_name": "DeepSeek-V4.1-Flash",
            "module_version": "1.0",
            "formats": ["gguf", "exl3"],
            "gguf_architecture": ["deepseek4", "deepseek41"],
            "hf_model_types": ["deepseek4", "deepseek41"],
            "variants": ["deepseek-v4.1-flash"],
        },
        {
            "id": "hy4",
            "display_name": "Hy4-Flash",
            "module_version": "1.0",
            "formats": ["gguf"],
            "gguf_architecture": ["hy4_flash", "hy_v4_flash", "hy4"],
            "hf_model_types": ["hy4"],
            "variants": ["hy4-flash"],
        },
    ],
}

_PRODUCTION_CATALOGUE_BY_ID: Mapping[str, Mapping[str, Any]] = {
    str(entry["id"]): entry for entry in PRODUCTION_CATALOGUE_DOC["models"]
}
PRODUCTION_CATALOGUE_VERSION: str = str(PRODUCTION_CATALOGUE_DOC["catalogue_version"])


def validate_production_catalogue_doc(doc: Any) -> Dict[str, Any]:
    """Validate ``production-catalogue.json`` identically to native ``validate_staged_catalogue_file`` (R4-P0-01 / M2)."""
    if not isinstance(doc, Mapping):
        raise ReleaseIndexError("production-catalogue.json must be a JSON object")
    schema_val = doc.get("schema")
    if type(schema_val) is not int or schema_val != 1:
        raise ReleaseIndexError(f"production-catalogue.json has invalid schema: {schema_val!r}")
    cver = doc.get("catalogue_version")
    if not isinstance(cver, str) or cver != PRODUCTION_CATALOGUE_VERSION:
        raise ReleaseIndexError(
            f"production-catalogue.json catalogue_version {cver!r} disagrees with compiled production catalogue ({PRODUCTION_CATALOGUE_VERSION!r})"
        )
    abi = doc.get("module_abi")
    if not isinstance(abi, Mapping):
        raise ReleaseIndexError("production-catalogue.json missing module_abi object")
    amaj, amin = abi.get("major"), abi.get("minor")
    if (
        type(amaj) is not int
        or type(amin) is not int
        or amaj != MODULE_ABI_MAJOR
        or amin != MODULE_ABI_MINOR
    ):
        raise ReleaseIndexError(
            f"production-catalogue.json module_abi {abi!r} disagrees with engine ABI {MODULE_ABI_MAJOR}.{MODULE_ABI_MINOR}"
        )
    models = doc.get("models")
    if not isinstance(models, list) or len(models) != len(IN_SCOPE_MODELS):
        raise ReleaseIndexError(
            f"production-catalogue.json models array must declare exactly {len(IN_SCOPE_MODELS)} production models"
        )
    seen: set[str] = set()
    for entry in models:
        if not isinstance(entry, Mapping):
            raise ReleaseIndexError("production-catalogue.json contains non-object model entry")
        mid = entry.get("id")
        mver = entry.get("module_version")
        if not isinstance(mid, str) or not isinstance(mver, str) or not mid or not mver:
            raise ReleaseIndexError("production-catalogue.json entry missing string id or module_version")
        spec = _PRODUCTION_CATALOGUE_BY_ID.get(mid)
        if spec is None:
            raise ReleaseIndexError(f"production-catalogue.json lists out-of-catalogue model {mid!r}")
        if mid in seen:
            raise ReleaseIndexError(f"production-catalogue.json contains duplicate model {mid!r}")
        seen.add(mid)
        if mver != spec["module_version"]:
            raise ReleaseIndexError(
                f"production-catalogue.json module_version mismatch for {mid!r}: {mver!r} != {spec['module_version']!r}"
            )
        for field_name in ("formats", "gguf_architecture", "hf_model_types", "variants"):
            vals = entry.get(field_name)
            if not isinstance(vals, list) or not all(isinstance(v, str) and v for v in vals):
                raise ReleaseIndexError(f"production-catalogue.json bad array {field_name!r} for {mid!r}")
            if sorted(vals) != sorted(spec[field_name]):
                raise ReleaseIndexError(
                    f"production-catalogue.json {field_name} mismatch for {mid!r}: {vals!r} != {spec[field_name]!r}"
                )
    if seen != IN_SCOPE_MODEL_SET:
        raise ReleaseIndexError(
            f"production-catalogue.json incomplete models set: missing {sorted(IN_SCOPE_MODEL_SET - seen)!r}"
        )
    return dict(doc)


def read_bounded_json_file(
    path: Any,
    *,
    max_bytes: int = CATALOGUE_MAX_BYTES,
    label: str = "JSON",
) -> Tuple[bytes, Any]:
    """Read and strictly decode a regular non-symlink UTF-8 JSON file bounded by ``max_bytes`` (1 MiB native cap, M2)."""
    from pathlib import Path as _Path

    file_path = _Path(path)
    if file_path.is_symlink() or not file_path.is_file():
        raise ReleaseIndexError(f"{label} is missing, symlinked, or not a regular file: {file_path}")
    try:
        with file_path.open("rb") as fh:
            raw = fh.read(max_bytes + 1)
    except OSError as exc:
        raise ReleaseIndexError(f"failed reading {label} {file_path}: {exc}") from exc
    if not raw:
        raise ReleaseIndexError(f"{label} is empty: {file_path}")
    if len(raw) > max_bytes:
        raise ReleaseIndexError(f"{label} {file_path} exceeds {max_bytes} byte limit")
    try:
        doc = strict_json_loads(raw.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ReleaseIndexError(f"malformed {label} {file_path}: {exc}") from exc
    return raw, doc


def load_production_catalogue_bytes(models_dir: Optional[Any] = None) -> bytes:
    """Load and validate ``production-catalogue.json`` from ``models_dir`` when present, else canonical built-in bytes (R4-P0-01 / M2)."""
    from pathlib import Path as _Path

    if models_dir is not None:
        base_p = _Path(models_dir)
        cand = base_p if base_p.name == PRODUCTION_CATALOGUE_FILENAME else (base_p / PRODUCTION_CATALOGUE_FILENAME)
        if cand.exists() or cand.is_symlink():
            raw, doc = read_bounded_json_file(
                cand,
                max_bytes=CATALOGUE_MAX_BYTES,
                label=PRODUCTION_CATALOGUE_FILENAME,
            )
            validate_production_catalogue_doc(doc)
            return raw
    return (json.dumps(PRODUCTION_CATALOGUE_DOC, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def validate_production_manifest_data(
    data: Any,
    *,
    expected_module_id: Optional[str] = None,
    require_build_id: bool = True,
    version_dir: str = "",
    origin: str = "manifest.json",
    engine_abi: Tuple[int, int] = (MODULE_ABI_MAJOR, MODULE_ABI_MINOR),
) -> Any:
    """Shared strict production manifest validator matching native ``manifest.cpp`` + ``modules.cpp`` (M2).

    Enforces:
    - Schema 1, valid ID, non-empty display_name, safe_version_token on ``module_version`` & ``build_id``
    - Non-empty ``build_id`` when ``require_build_id=True``
    - Exact membership in ``PRODUCTION_CATALOGUE_DOC``
    - Exact ABI match (``1.0``) and compatibility with ``engine_abi``
    - Required ``module_version`` matching catalogue (``"1.0"``) and optional ``version_dir``
    - Exact sorted equality of ``formats``, ``gguf_architecture``, and ``hf_model_types`` against catalogue
    """
    from .. import registry as _registry

    try:
        manifest = _registry.Manifest.from_dict(
            data,
            path=origin,
            installed=True,
            source="production",
            require_build_id=require_build_id,
        )
    except _registry.ManifestError as exc:
        raise ReleaseIndexError(f"invalid manifest ({origin}): {exc}") from exc

    if expected_module_id is not None and manifest.id != expected_module_id:
        raise ReleaseIndexError(
            f"manifest id {manifest.id!r} disagrees with expected module id {expected_module_id!r}"
        )

    spec = _PRODUCTION_CATALOGUE_BY_ID.get(manifest.id)
    if spec is None:
        raise ReleaseIndexError(
            f"module id {manifest.id!r} is outside the 6-model production catalogue"
        )

    if manifest.abi.major != MODULE_ABI_MAJOR or manifest.abi.minor != MODULE_ABI_MINOR:
        raise ReleaseIndexError(
            f"{manifest.id}: manifest ABI {manifest.abi.major}.{manifest.abi.minor} "
            f"disagrees with production catalogue ABI {MODULE_ABI_MAJOR}.{MODULE_ABI_MINOR}"
        )
    eng_major, eng_minor = engine_abi
    if manifest.abi.major != eng_major or manifest.abi.minor > eng_minor:
        raise ReleaseIndexError(
            f"{manifest.id}: manifest ABI {manifest.abi.major}.{manifest.abi.minor} "
            f"incompatible with host engine ABI {eng_major}.{eng_minor}"
        )

    want_mver = str(spec["module_version"])
    if not manifest.module_version or manifest.module_version != want_mver:
        raise ReleaseIndexError(
            f"{manifest.id}: manifest module_version {manifest.module_version!r} "
            f"disagrees with production catalogue version {want_mver!r}"
        )
    if version_dir and version_dir != manifest.module_version:
        raise ReleaseIndexError(
            f"{manifest.id}: version directory {version_dir!r} "
            f"disagrees with manifest module_version {manifest.module_version!r}"
        )

    if sorted(manifest.formats) != sorted(spec["formats"]):
        raise ReleaseIndexError(
            f"{manifest.id}: formats {manifest.formats!r} in production manifest "
            f"do not match production catalogue {list(spec['formats'])!r}"
        )
    if sorted(manifest.gguf_architectures) != sorted(spec["gguf_architecture"]):
        raise ReleaseIndexError(
            f"{manifest.id}: gguf_architecture {manifest.gguf_architectures!r} in production manifest "
            f"do not match production catalogue {list(spec['gguf_architecture'])!r}"
        )
    if sorted(manifest.hf_model_types) != sorted(spec["hf_model_types"]):
        raise ReleaseIndexError(
            f"{manifest.id}: hf_model_types {manifest.hf_model_types!r} in production manifest "
            f"do not match production catalogue {list(spec['hf_model_types'])!r}"
        )
    return manifest


def validate_production_manifest_bytes(
    raw: bytes,
    *,
    expected_module_id: Optional[str] = None,
    require_build_id: bool = True,
    version_dir: str = "",
    origin: str = "manifest.json",
    engine_abi: Tuple[int, int] = (MODULE_ABI_MAJOR, MODULE_ABI_MINOR),
    max_bytes: int = CATALOGUE_MAX_BYTES,
) -> Any:
    """Validate raw manifest bytes with native 1 MiB cap and exact production catalogue parity (M2)."""
    if not raw:
        raise ReleaseIndexError(f"manifest ({origin}) is empty")
    if len(raw) > max_bytes:
        raise ReleaseIndexError(f"manifest ({origin}) exceeds {max_bytes} byte limit")
    try:
        doc = strict_json_loads(raw.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ReleaseIndexError(f"malformed manifest ({origin}): {exc}") from exc
    return validate_production_manifest_data(
        doc,
        expected_module_id=expected_module_id,
        require_build_id=require_build_id,
        version_dir=version_dir,
        origin=origin,
        engine_abi=engine_abi,
    )


def validate_production_manifest_file(
    path: Any,
    *,
    expected_module_id: Optional[str] = None,
    require_build_id: bool = True,
    version_dir: str = "",
    engine_abi: Tuple[int, int] = (MODULE_ABI_MAJOR, MODULE_ABI_MINOR),
    max_bytes: int = CATALOGUE_MAX_BYTES,
) -> Any:
    """Read and validate a production manifest file with native 1 MiB cap and exact catalogue parity (M2)."""
    _raw, doc = read_bounded_json_file(path, max_bytes=max_bytes, label="module manifest")
    return validate_production_manifest_data(
        doc,
        expected_module_id=expected_module_id,
        require_build_id=require_build_id,
        version_dir=version_dir,
        origin=str(path),
        engine_abi=engine_abi,
    )


__all__ = [
    "ALLOWED_BACKENDS",
    "ALLOWED_CHANNELS",
    "ALLOWED_CORE_BUILD_MODES",
    "BACKEND_ABI_MAJOR",
    "CATALOGUE_MAX_BYTES",
    "CORE_BUILD_MODE_BUILTIN",
    "CORE_BUILD_MODE_MODULAR",
    "DEFAULT_ABI_SEMVER",
    "DRY_RUN_CHANNEL",
    "DRY_RUN_PLACEHOLDER_MARKERS",
    "IN_SCOPE_MODELS",
    "IN_SCOPE_MODEL_SET",
    "LEGACY_INDEX_SCHEMA_VERSION",
    "MODULE_ABI_MAJOR",
    "MODULE_ABI_MINOR",
    "OUT_OF_SCOPE_MODELS",
    "OUT_OF_SCOPE_MODEL_SET",
    "PRODUCTION_CATALOGUE_DOC",
    "PRODUCTION_CATALOGUE_FILENAME",
    "PRODUCTION_CHANNEL",
    "RELEASE_INDEX_SCHEMA_VERSION",
    "ReleaseIndexError",
    "SUPPORTED_INDEX_SCHEMAS",
    "VerifiedReleaseIndex",
    "available_model_families",
    "backend_vendor_for",
    "build_release_index",
    "canonical_index_bytes",
    "current_platform_id",
    "extract_builtin_models",
    "extract_core_build_mode",
    "has_native_binary_magic",
    "is_allowed_backend_id",
    "normalize_builtin_models",
    "is_placeholder_payload",
    "load_production_catalogue_bytes",
    "normalize_core_build_mode",
    "normalize_platform_id",
    "platforms_compatible",
    "read_bounded_json_file",
    "render_index_json",
    "resolve_release_set",
    "sign_release_index",
    "validate_in_scope_model_id",
    "validate_production_catalogue_doc",
    "validate_production_manifest_bytes",
    "validate_production_manifest_data",
    "validate_production_manifest_file",
    "verify_release_index",
]
