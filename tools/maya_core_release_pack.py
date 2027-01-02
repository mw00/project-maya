#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md, docs/maya-core/spec/modules.md
"""Local dry-run release packager and verifier for Maya-Core.

Strictly local dry-run staging only:
  - ZERO network uploads, ZERO remote publishing, ZERO CI/workflow edits.
  - Assembles deterministic zip archives with fixed timestamps and sorted
    member ordering so repeated builds produce identical SHA256 digests:
      * maya-core-<ver>-<platform>.zip
          (engine binary, LICENSE, LICENSES.md, SDK headers maya-core/include/maya/*.h[pp])
      * maya-pack-<backend>-<ver>-<platform>.zip
          (cuda13, hip, sycl, metal backend pack libraries)
      * maya-module-<id>-<ver>-<platform>.zip
          (strictly limited to the 6 in-scope models:
           qwen4moe, ik2, nemochonk, glm53, ds4, hy4)
  - Emits index.json + Ed25519 signature (index.json.sig and embedded
    "signature" field) using cryptography when installed, with a built-in
    pure-Python RFC 8032 Ed25519 sign/verify fallback (zero external deps).
  - Provides --verify <staging_dir> --pubkey <hex> to validate signatures,
    every SHA256 digest, zip CRC/structure integrity, and module manifest
    schemas (directly compatible with the H17 fast installer).
"""

from __future__ import annotations

import argparse
import configparser
import contextlib
import email.parser
import errno as _errno
import hashlib
import io
import json
import os
import platform as _platform
import re
import secrets
import shutil
import struct
import subprocess
import sys
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_REG_DIR = REPO_ROOT / "maya-core" / "python"
if str(_PY_REG_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_REG_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import registry as cr  # noqa: E402
from maya_app.install import release_index as ri  # noqa: E402
from maya_app.install.crypto import canonical_json_bytes as _canonical_json_bytes  # noqa: E402
from maya_app.install.repo_identity import (  # noqa: E402
    CANONICAL_REPO_SLUG,
    PUBLIC_REPO_ID,
    RepoIdentityError,
    require_official_slug,
)

try:
    from cryptography.exceptions import InvalidSignature as _CryptoInvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey as _CryptoEd25519PrivateKey,
        Ed25519PublicKey as _CryptoEd25519PublicKey,
    )
    from cryptography.hazmat.primitives.serialization import (
        Encoding as _CryptoEncoding,
        PublicFormat as _CryptoPublicFormat,
    )

    HAS_CRYPTOGRAPHY = True
except Exception:  # pragma: no cover - fallback tested directly via backend="pure"
    HAS_CRYPTOGRAPHY = False
    _CryptoInvalidSignature = Exception  # type: ignore[assignment,misc]
    _CryptoEd25519PrivateKey = None  # type: ignore[assignment]
    _CryptoEd25519PublicKey = None  # type: ignore[assignment]
    _CryptoEncoding = None  # type: ignore[assignment]
    _CryptoPublicFormat = None  # type: ignore[assignment]


INDEX_SCHEMA_VERSION = 1
MODULE_ABI_MAJOR = cr.ENGINE_ABI_MAJOR
MODULE_ABI_MINOR = cr.ENGINE_ABI_MINOR
BACKEND_ABI_MAJOR = 1
DEFAULT_ABI_SEMVER = f"{MODULE_ABI_MAJOR}.{MODULE_ABI_MINOR}.0"

# Fixed deterministic DOS timestamp (UTC 2026-01-01 00:00:00) for reproducible zips.
FIXED_ZIP_DATE_TIME: Tuple[int, int, int, int, int, int] = (2026, 1, 1, 0, 0, 0)
DEFAULT_PRODUCTION_KEY_ID: str = "maya-v2-release-2026"

# Strictly enforced 6 in-scope model modules and known retired modules for Maya-Core releases.
IN_SCOPE_MODELS: Tuple[str, ...] = ("qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4")
IN_SCOPE_MODEL_SET = frozenset(IN_SCOPE_MODELS)
OUT_OF_SCOPE_MODELS: Tuple[str, ...] = ("mm3", "ling", "qwen38", "glm53-744b", "ik2-small")

# Supported GPU backend pack identities.
ALLOWED_BACKENDS: Tuple[str, ...] = ("cuda13", "hip", "sycl", "metal")
ALLOWED_BACKEND_SET = frozenset(ALLOWED_BACKENDS)

_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_BUILD_ID_RE = re.compile(r"^[A-Za-z0-9_.+-]+$")
_SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_Q4_BUILD_ID_EXTS = frozenset({".cpp", ".h", ".inc", ".cu", ".cuh", ".cmake"})
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX128_RE = re.compile(r"^[0-9a-fA-F]{128}$")
_LIB_SUFFIXES = (".so", ".dll", ".dylib")

# L1 P0-05: Complete reconciled core notice & SDK header inventory for production releases.
REQUIRED_CORE_NOTICE_MAP: Tuple[Tuple[str, str], ...] = (
    ("LICENSE", "LICENSE"),
    ("LICENSES.md", "LICENSES.md"),
    ("NOTICE", "NOTICE"),
    ("TRADEMARKS.md", "TRADEMARKS.md"),
    ("LICENSE.maya-core", "maya-core/LICENSE"),
    ("notices/LICENSE.qwen4", "LICENSE.qwen4"),
    ("notices/LICENSE.qwen-community-1.0", "LICENSE.qwen-community-1.0"),
    ("notices/LICENSE.deepseek-v41", "LICENSE.deepseek-v41"),
    ("notices/LICENSE.hy4-flash", "LICENSE.hy4-flash"),
    ("notices/third_party/ggml/LICENSE", "third_party/ggml/LICENSE"),
    ("notices/third_party/exllamav3/LICENSE", "third_party/exllamav3/LICENSE"),
    ("notices/third_party/beellama.cpp/LICENSE", "third_party/beellama.cpp/LICENSE"),
)

REQUIRED_SDK_HEADERS: Tuple[str, ...] = (
    "blocks.h",
    "core_blocks.h",
    "drafter.h",
    "gguf_view.h",
    "kv_cache.h",
    "maya_gpu.h",
    "mod.hpp",
    "model_recipe.h",
    "module_abi.h",
    "module_hooks.h",
    "multi_gpu.h",
    "ops.h",
    "quant_registry.h",
    "quant_types.h",
    "side_table.h",
    "vision_lend.h",
)


def _expected_module_lib_filename(module_id: str, platform_id: str) -> str:
    """Exact platform load filename opened by 5B inspect.cpp:2858-2937 at direct module root (L1 P0-05)."""
    plat = str(platform_id or "").strip().lower()
    if plat.startswith("win"):
        suffix = ".dll"
    elif plat.startswith("macos") or plat.startswith("darwin"):
        suffix = ".dylib"
    else:
        suffix = ".so"
    return f"maya-model-{module_id}{suffix}"


def _expected_pack_lib_filename(backend_id: str, platform_id: str) -> str:
    """Canonical backend pack shared library filename for a backend_id and platform."""
    plat = str(platform_id or "").strip().lower()
    if plat.startswith("win"):
        suffix = ".dll"
    elif plat.startswith("macos") or plat.startswith("darwin"):
        suffix = ".dylib"
    else:
        suffix = ".so"
    return f"maya-backend-{backend_id}{suffix}"


def compute_q4_pack_build_id(repo_root: Path = REPO_ROOT) -> str:
    """Compute Q4_PACK_BUILD_ID matching cmake/maya-core.cmake bit-for-bit.

    Hashes cmake/maya-core.cmake followed by sorted relative POSIX paths and
    SHA-256 digests of all *.cpp, *.h, *.inc, *.cu, *.cuh, *.cmake, and
    CMakeLists.txt files under maya-core/.
    """
    root = Path(repo_root)
    cmake_file = root / "cmake" / "maya-core.cmake"
    q4_src = root / "maya-core"
    if cmake_file.is_symlink() or not cmake_file.is_file():
        raise ReleasePackError(f"cannot compute Q4_PACK_BUILD_ID: missing {cmake_file}")
    if q4_src.is_symlink() or not q4_src.is_dir():
        raise ReleasePackError(f"cannot compute Q4_PACK_BUILD_ID: missing {q4_src}")

    rels: List[str] = []
    for p in q4_src.rglob("*"):
        if p.is_file() and (p.suffix in _Q4_BUILD_ID_EXTS or p.name == "CMakeLists.txt"):
            rels.append(p.relative_to(q4_src).as_posix())
    rels.sort()
    if not rels:
        raise ReleasePackError(f"cannot compute Q4_PACK_BUILD_ID: no engine sources found under {q4_src}")

    parts: List[str] = [hashlib.sha256(cmake_file.read_bytes()).hexdigest()]
    for rel in rels:
        file_hash = hashlib.sha256((q4_src / rel).read_bytes()).hexdigest()
        parts.append(f"{rel}={file_hash}\n")
    return hashlib.sha256("".join(parts).encode("utf-8")).hexdigest()


def _try_compute_q4_pack_build_id(repo_root: Path) -> Optional[str]:
    """Return Q4_PACK_BUILD_ID when repo_root contains maya-core sources, else None."""
    root = Path(repo_root)
    if not (root / "cmake" / "maya-core.cmake").is_file() or not (root / "maya-core").is_dir():
        return None
    return compute_q4_pack_build_id(root)


def _has_valid_pe_header(data: bytes) -> bool:
    """Validate Windows PE executable header magic (MZ DOS header + PE\\x00\\x00 signature)."""
    if len(data) < 64 or data[:2] != b"MZ":
        return False
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    if e_lfanew < 0x40 or e_lfanew + 4 > len(data):
        return False
    return data[e_lfanew:e_lfanew + 4] == b"PE\x00\x00"


def _is_cross_os_target(platform_id: str) -> bool:
    """Return True when the current host OS cannot natively execute binaries for platform_id."""
    host_os = ri.current_platform_id().split("-", 1)[0]
    target_os = ri.normalize_platform_id(platform_id).split("-", 1)[0]
    return host_os != target_os


def _validate_cross_os_core_binary(
    engine_bin: Path,
    *,
    platform_id: str,
    version: str,
    expected_core_version: str,
    expected_build_id: str,
) -> None:
    """Validate a target-OS core binary before cross-OS signing or verification.

    Checks file presence (regular non-symlink), non-empty non-placeholder payload,
    matching version, Windows PE header magic (MZ + PE\\x00\\x00), and embedded
    Q4_PACK_BUILD_ID matching the current C++ tree.
    """
    exp_ver = validate_version(expected_core_version)
    if exp_ver != version:
        raise ReleasePackError(
            f"--expected-core-version {exp_ver!r} does not match release version {version!r}"
        )
    if not expected_build_id or not _BUILD_ID_RE.match(expected_build_id):
        raise ReleasePackError("cross-OS core validation requires a valid expected Q4_PACK_BUILD_ID")
    raw = _read_regular_file(engine_bin, label="core binary")
    if not raw:
        raise ReleasePackError(f"core binary is empty: {engine_bin}")
    if ri.is_placeholder_payload(raw):
        raise ReleasePackError(f"core binary is a placeholder payload: {engine_bin}")
    if not ri.has_native_binary_magic(raw, platform_id):
        raise ReleasePackError(f"core binary {engine_bin.name!r} lacks native header magic for {platform_id}")
    if ri.normalize_platform_id(platform_id).startswith("windows-") and not _has_valid_pe_header(raw):
        raise ReleasePackError(
            f"cross-OS Windows core binary {engine_bin.name!r} failed PE header magic validation (MZ + PE\\0\\0 required)"
        )
    if expected_build_id.encode("ascii") not in raw:
        raise ReleasePackError(
            f"core binary {engine_bin.name!r} does not carry expected Q4_PACK_BUILD_ID {expected_build_id!r}"
        )


@contextlib.contextmanager
def _cross_os_version_probe_guard(
    core_bin: Path,
    expected_core_version: str,
) -> Iterator[None]:
    """Intercept ONLY `[core_bin, '--version']` inside check_version_consistency for verified cross-OS payloads."""
    from tools import check_version_consistency as cvc

    target_resolved = Path(core_bin).resolve()
    orig_run = cvc.subprocess.run

    def _guarded_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            isinstance(cmd, (list, tuple))
            and len(cmd) == 2
            and str(cmd[1]) == "--version"
        ):
            try:
                if Path(str(cmd[0])).resolve() == target_resolved:
                    return subprocess.CompletedProcess(
                        list(cmd), 0, f"maya-core {expected_core_version}\n", ""
                    )
            except OSError:
                pass
        return orig_run(cmd, *args, **kwargs)

    cvc.subprocess.run = _guarded_run  # type: ignore[assignment]
    try:
        yield
    finally:
        cvc.subprocess.run = orig_run  # type: ignore[assignment]


def _resolve_pack_declared_library(
    backend_id: str,
    platform_id: str,
    lib_rels: Sequence[str],
) -> str:
    """Select the canonical pack entrypoint library when pack_manifest.json is absent.

    Handles single-library packs as well as Windows runtime-bundled packs (such as
    packs/sycl/ carrying maya-backend-sycl.dll alongside oneAPI runtime DLLs).
    Fails closed on any ambiguity.
    """
    if len(lib_rels) == 1:
        return lib_rels[0]
    expected_lib = _expected_pack_lib_filename(backend_id, platform_id)
    backend_libs = [
        rel for rel in lib_rels
        if Path(rel).name.lower().startswith("maya-backend-")
    ]
    if expected_lib in lib_rels and backend_libs == [expected_lib]:
        return expected_lib
    raise ReleasePackError(
        f"pack {backend_id!r}: ambiguous multiple libraries {list(lib_rels)!r} without pack_manifest.json"
    )


def ensure_pack_manifest(
    pack_dir: Path,
    *,
    backend_id: str,
    version: str,
    platform_id: str,
    build_id: str,
    write_to_dir: bool = True,
) -> Tuple[Dict[str, Any], bytes]:
    """Ensure packs/<backend_id>/pack_manifest.json exists with valid schema and matching build_id.

    Used during Windows SYCL staging/packing (and general backend pack staging) to
    auto-generate or backfill pack_manifest.json matching the cuda12/cuda13 schema.
    Fails closed if an existing manifest has a conflicting build_id or invalid fields.
    """
    pack_dir = Path(pack_dir)
    if pack_dir.is_symlink() or not pack_dir.is_dir():
        raise ReleasePackError(f"pack {backend_id!r}: directory missing or symlink: {pack_dir}")
    version = validate_version(version)
    platform_id = ri.normalize_platform_id(platform_id)
    if not isinstance(build_id, str) or not _BUILD_ID_RE.match(build_id.strip()):
        raise ReleasePackError(f"pack {backend_id!r}: invalid build_id {build_id!r}")
    build_id = build_id.strip()

    p_entries = _collect_pack_entries(backend_id, pack_dir)
    rel_prefix = f"packs/{backend_id}/"
    avail_rels: set[str] = set()
    lib_rels: List[str] = []
    for pe in p_entries:
        rel_in_pack = pe.arcname[len(rel_prefix):] if pe.arcname.startswith(rel_prefix) else pe.arcname
        avail_rels.add(rel_in_pack)
        if pe.arcname.lower().endswith(_LIB_SUFFIXES):
            lib_rels.append(rel_in_pack)

    pm_path = pack_dir / "pack_manifest.json"
    if pm_path.is_symlink():
        raise ReleasePackError(f"pack {backend_id!r}: refusing symlinked pack_manifest.json: {pm_path}")
    if pm_path.exists():
        raw = _read_regular_file(pm_path, label=f"packs/{backend_id}/pack_manifest.json", max_bytes=ri.CATALOGUE_MAX_BYTES)
        declared_lib_rel = _validate_pack_manifest_bytes(
            raw,
            backend_id=backend_id,
            version=version,
            platform_id=platform_id,
            available_rel_files=avail_rels,
            origin=str(pm_path),
            expected_build_id=build_id,
            require_build_id=False,
        )
        doc = cr.strict_json_loads(raw.decode("utf-8"))
        if doc.get("build_id") == build_id:
            return doc, raw
        doc["build_id"] = build_id
        doc.setdefault("vendor", ri.backend_vendor_for(backend_id))
        doc.setdefault("schema", 1)
        doc["library"] = declared_lib_rel
        pm_bytes = (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        if write_to_dir:
            tmp_pm = pack_dir / f".pack_manifest.json.tmp-{secrets.token_hex(4)}"
            tmp_pm.write_bytes(pm_bytes)
            tmp_pm.replace(pm_path)
        return doc, pm_bytes

    declared_lib_rel = _resolve_pack_declared_library(backend_id, platform_id, lib_rels)
    pm_doc: Dict[str, Any] = {
        "schema": 1,
        "id": backend_id,
        "version": version,
        "platform": platform_id,
        "vendor": ri.backend_vendor_for(backend_id),
        "backend_abi_major": BACKEND_ABI_MAJOR,
        "library": declared_lib_rel,
        "build_id": build_id,
    }
    pm_bytes = (json.dumps(pm_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    if write_to_dir:
        tmp_pm = pack_dir / f".pack_manifest.json.tmp-{secrets.token_hex(4)}"
        tmp_pm.write_bytes(pm_bytes)
        tmp_pm.replace(pm_path)
    return pm_doc, pm_bytes


def _collect_core_notices(repo_root: Path, *, require_all: bool) -> List[ZipEntry]:
    """Collect and verify core/model/third-party notices for production core archive (L1 P0-05)."""
    entries: List[ZipEntry] = []
    for arcname, repo_rel in REQUIRED_CORE_NOTICE_MAP:
        src = repo_root / repo_rel
        if not src.exists():
            if require_all or arcname in ("LICENSE", "LICENSES.md"):
                raise ReleasePackError(f"required release notice missing: {repo_rel}")
            continue
        data = _read_regular_file(src, label=repo_rel)
        if not data.strip():
            raise ReleasePackError(f"required release notice is empty: {repo_rel}")
        entries.append(ZipEntry(arcname=arcname, data=data, executable=False))
    return entries


class ReleasePackError(Exception):
    """Base error raised by the local dry-run release packager."""


class OutOfScopeModuleError(ReleasePackError):
    """Raised when an out-of-scope or unknown model module ID is supplied."""


class VerificationError(ReleasePackError):
    """Raised when staging directory verification fails closed."""


# ---------------------------------------------------------------------------
# Pure-Python RFC 8032 Ed25519 implementation (zero external dependencies)
# ---------------------------------------------------------------------------

_ED_P = (1 << 255) - 19
_ED_L = (1 << 252) + 27742317777372353535851937790883648493
_ED_D = (-121665 * pow(121666, _ED_P - 2, _ED_P)) % _ED_P
_ED_2D = (2 * _ED_D) % _ED_P
_ED_I = pow(2, (_ED_P - 1) // 4, _ED_P)


def _ed_xrecover(y: int) -> int:
    xx = ((y * y - 1) * pow(_ED_D * y * y + 1, _ED_P - 2, _ED_P)) % _ED_P
    x = pow(xx, (_ED_P + 3) // 8, _ED_P)
    if (x * x - xx) % _ED_P != 0:
        x = (x * _ED_I) % _ED_P
    if x % 2 != 0:
        x = _ED_P - x
    return x


_ED_BY = (4 * pow(5, _ED_P - 2, _ED_P)) % _ED_P
_ED_BX = _ed_xrecover(_ED_BY)
_ED_B: Tuple[int, int, int, int] = (_ED_BX, _ED_BY, 1, (_ED_BX * _ED_BY) % _ED_P)
_ED_NEUTRAL: Tuple[int, int, int, int] = (0, 1, 1, 0)


def _ed_point_add(
    p: Tuple[int, int, int, int],
    q: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = ((y1 - x1) * (y2 - x2)) % _ED_P
    b = ((y1 + x1) * (y2 + x2)) % _ED_P
    c = (t1 * _ED_2D * t2) % _ED_P
    d = (z1 * 2 * z2) % _ED_P
    e = (b - a) % _ED_P
    f = (d - c) % _ED_P
    g = (d + c) % _ED_P
    h = (b + a) % _ED_P
    return ((e * f) % _ED_P, (g * h) % _ED_P, (f * g) % _ED_P, (e * h) % _ED_P)


def _ed_point_double(p: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    return _ed_point_add(p, p)


def _ed_scalarmult(p: Tuple[int, int, int, int], e: int) -> Tuple[int, int, int, int]:
    result = _ED_NEUTRAL
    addend = p
    k = e
    while k > 0:
        if k & 1:
            result = _ed_point_add(result, addend)
        addend = _ed_point_double(addend)
        k >>= 1
    return result


def _ed_encode_point(p: Tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = p
    zinv = pow(z, _ED_P - 2, _ED_P)
    x_aff = (x * zinv) % _ED_P
    y_aff = (y * zinv) % _ED_P
    encoded = y_aff | ((x_aff & 1) << 255)
    return encoded.to_bytes(32, "little")


def _ed_decode_point(raw: bytes) -> Tuple[int, int, int, int]:
    if len(raw) != 32:
        raise ValueError("Ed25519 point encoding must be 32 bytes")
    y = int.from_bytes(raw, "little")
    sign = (y >> 255) & 1
    y &= (1 << 255) - 1
    if y >= _ED_P:
        raise ValueError("Ed25519 y coordinate out of range")
    u = (y * y - 1) % _ED_P
    v = (_ED_D * y * y + 1) % _ED_P
    v3 = (v * v * v) % _ED_P
    v7 = (v3 * v3 * v) % _ED_P
    x = (u * v3 * pow((u * v7) % _ED_P, (_ED_P - 5) // 8, _ED_P)) % _ED_P
    vx2 = (v * x * x) % _ED_P
    if vx2 == u:
        pass
    elif vx2 == (-u) % _ED_P:
        x = (x * _ED_I) % _ED_P
    else:
        raise ValueError("Ed25519 point is not on curve")
    if x == 0 and sign == 1:
        raise ValueError("Ed25519 invalid sign bit for x == 0")
    if (x & 1) != sign:
        x = (_ED_P - x) % _ED_P
    return (x, y, 1, (x * y) % _ED_P)


def _ed_point_equal(
    p: Tuple[int, int, int, int],
    q: Tuple[int, int, int, int],
) -> bool:
    x1, y1, z1, _ = p
    x2, y2, z2, _ = q
    return ((x1 * z2 - x2 * z1) % _ED_P == 0) and ((y1 * z2 - y2 * z1) % _ED_P == 0)


def _ed_expand_seed(seed: bytes) -> Tuple[int, bytes, bytes]:
    if len(seed) != 32:
        raise ValueError("Ed25519 seed must be 32 bytes")
    digest = hashlib.sha512(seed).digest()
    clamped = bytearray(digest[:32])
    clamped[0] &= 248
    clamped[31] &= 127
    clamped[31] |= 64
    scalar = int.from_bytes(clamped, "little")
    prefix = digest[32:]
    pub = _ed_encode_point(_ed_scalarmult(_ED_B, scalar))
    return scalar, prefix, pub


def _ed_pure_public_key(seed: bytes) -> bytes:
    _, _, pub = _ed_expand_seed(seed)
    return pub


def _ed_pure_sign(seed: bytes, message: bytes) -> bytes:
    scalar, prefix, pub = _ed_expand_seed(seed)
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _ED_L
    r_bytes = _ed_encode_point(_ed_scalarmult(_ED_B, r))
    k = int.from_bytes(hashlib.sha512(r_bytes + pub + message).digest(), "little") % _ED_L
    s = (r + k * scalar) % _ED_L
    return r_bytes + s.to_bytes(32, "little")


def _ed_pure_verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    if len(public_key) != 32 or len(signature) != 64:
        return False
    try:
        a_point = _ed_decode_point(public_key)
        r_point = _ed_decode_point(signature[:32])
    except ValueError:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _ED_L:
        return False
    k = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % _ED_L
    lhs = _ed_scalarmult(_ED_B, s)
    rhs = _ed_point_add(r_point, _ed_scalarmult(a_point, k))
    return _ed_point_equal(lhs, rhs)


def _select_ed25519_backend(backend: str) -> str:
    if backend not in ("auto", "cryptography", "pure"):
        raise ValueError(f"unsupported ed25519 backend: {backend!r}")
    if backend == "auto":
        return "cryptography" if HAS_CRYPTOGRAPHY else "pure"
    if backend == "cryptography" and not HAS_CRYPTOGRAPHY:
        raise ReleasePackError("cryptography backend requested but cryptography is not installed")
    return backend


def ed25519_generate_seed() -> bytes:
    """Return a fresh 32-byte Ed25519 private seed."""
    return secrets.token_bytes(32)


def ed25519_public_key_from_seed(seed: bytes, *, backend: str = "auto") -> bytes:
    """Derive the 32-byte Ed25519 public key from a 32-byte seed."""
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
        raise ValueError("Ed25519 signing seed must be exactly 32 bytes")
    chosen = _select_ed25519_backend(backend)
    if chosen == "cryptography":
        priv = _CryptoEd25519PrivateKey.from_private_bytes(bytes(seed))
        return priv.public_key().public_bytes(
            encoding=_CryptoEncoding.Raw,
            format=_CryptoPublicFormat.Raw,
        )
    return _ed_pure_public_key(bytes(seed))


def ed25519_sign(seed: bytes, message: bytes, *, backend: str = "auto") -> bytes:
    """Produce a deterministic 64-byte RFC 8032 Ed25519 signature."""
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
        raise ValueError("Ed25519 signing seed must be exactly 32 bytes")
    chosen = _select_ed25519_backend(backend)
    if chosen == "cryptography":
        priv = _CryptoEd25519PrivateKey.from_private_bytes(bytes(seed))
        return priv.sign(message)
    return _ed_pure_sign(bytes(seed), message)


def ed25519_verify(
    public_key: bytes,
    message: bytes,
    signature: bytes,
    *,
    backend: str = "auto",
) -> bool:
    """Verify a 64-byte RFC 8032 Ed25519 signature against a 32-byte public key."""
    if not isinstance(public_key, (bytes, bytearray)) or len(public_key) != 32:
        return False
    if not isinstance(signature, (bytes, bytearray)) or len(signature) != 64:
        return False
    chosen = _select_ed25519_backend(backend)
    if chosen == "cryptography":
        try:
            pub = _CryptoEd25519PublicKey.from_public_bytes(bytes(public_key))
            pub.verify(bytes(signature), message)
            return True
        except (_CryptoInvalidSignature, ValueError):
            return False
    return _ed_pure_verify(bytes(public_key), message, bytes(signature))


# ---------------------------------------------------------------------------
# Deterministic zip packaging and hashing helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ZipEntry:
    arcname: str
    data: bytes
    executable: bool = False


@dataclass(frozen=True)
class ZipArtifact:
    filename: str
    path: Path
    size: int
    sha256: str
    entries: Tuple[str, ...]


def _validate_arcname(arcname: str) -> str:
    if not arcname or "\x00" in arcname or "\\" in arcname:
        raise ReleasePackError(f"invalid archive member path: {arcname!r}")
    if arcname.startswith("/") or arcname.endswith("/"):
        raise ReleasePackError(f"archive member path must be relative file path: {arcname!r}")
    parts = arcname.split("/")
    for part in parts:
        if not part or part in (".", ".."):
            raise ReleasePackError(f"unsafe archive member path: {arcname!r}")
    return arcname


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> Tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _read_regular_file(path: Path, *, label: str, max_bytes: Optional[int] = None) -> bytes:
    if path.is_symlink():
        raise ReleasePackError(f"{label}: symlinks are not allowed ({path})")
    if not path.is_file():
        raise ReleasePackError(f"{label}: regular file not found ({path})")
    if max_bytes is not None:
        try:
            st_size = path.lstat().st_size
        except OSError as exc:
            raise ReleasePackError(f"{label}: unable to stat {path}: {exc}") from exc
        if st_size > max_bytes:
            raise ReleasePackError(
                f"{label}: file {path} size {st_size} exceeds {max_bytes} byte limit"
            )
    with path.open("rb") as f:
        if max_bytes is not None:
            data = f.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ReleasePackError(
                    f"{label}: file {path} exceeds {max_bytes} byte limit"
                )
            return data
        return f.read()


def _read_zip_member_bounded(
    zf: zipfile.ZipFile,
    member: str,
    *,
    max_bytes: int,
    label: str,
) -> bytes:
    """Read a ZIP archive member strictly bounded to ``max_bytes`` before loading into memory (M2)."""
    try:
        info = zf.getinfo(member)
    except KeyError as exc:
        raise ReleasePackError(f"{label}: missing archive member {member!r}") from exc
    if info.file_size > max_bytes:
        raise ReleasePackError(
            f"{label}: member {member!r} size {info.file_size} exceeds {max_bytes} byte limit"
        )
    with zf.open(info, "r") as src:
        raw = src.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ReleasePackError(
            f"{label}: member {member!r} exceeds {max_bytes} byte limit"
        )
    return raw


def build_deterministic_zip(out_path: Path, entries: Sequence[ZipEntry]) -> ZipArtifact:
    """Create a reproducible zip archive with sorted members and fixed metadata."""
    if not entries:
        raise ReleasePackError(f"cannot create empty archive: {out_path.name}")
    seen: set[str] = set()
    normalized: List[ZipEntry] = []
    for entry in entries:
        arc = _validate_arcname(entry.arcname)
        if arc in seen:
            raise ReleasePackError(f"duplicate archive member {arc!r} in {out_path.name}")
        seen.add(arc)
        normalized.append(ZipEntry(arcname=arc, data=entry.data, executable=entry.executable))
    normalized.sort(key=lambda e: e.arcname)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for entry in normalized:
            zi = zipfile.ZipInfo(filename=entry.arcname, date_time=FIXED_ZIP_DATE_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 3  # Unix permissions in external_attr
            mode = 0o100755 if entry.executable else 0o100644
            zi.external_attr = mode << 16
            zi.flag_bits = 0
            zi.extra = b""
            zi.comment = b""
            zf.writestr(zi, entry.data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)

    digest, size = sha256_file(out_path)
    return ZipArtifact(
        filename=out_path.name,
        path=out_path,
        size=size,
        sha256=digest,
        entries=tuple(e.arcname for e in normalized),
    )


# ---------------------------------------------------------------------------
# Index canonicalization and validation helpers
# ---------------------------------------------------------------------------

def canonical_unsigned_bytes(index_doc: Mapping[str, Any]) -> bytes:
    """Serialize index payload (excluding 'signature') to canonical UTF-8 bytes (ensure_ascii=False)."""
    unsigned = {k: v for k, v in index_doc.items() if k != "signature"}
    return _canonical_json_bytes(unsigned)


def render_index_json(index_doc: Mapping[str, Any]) -> bytes:
    """Render deterministic pretty-printed UTF-8 index.json bytes (preserving Unicode)."""
    return (
        json.dumps(index_doc, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")


def default_platform_id() -> str:
    sys_name, machine = _platform.system().lower(), _platform.machine().lower()
    arch = {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}.get(machine, machine or "unknown")
    if sys_name.startswith("win"):
        return f"win-{'x64' if arch == 'x86_64' else arch}"
    os_tag = "linux" if sys_name.startswith("linux") else ("macos" if sys_name.startswith("darwin") else sys_name)
    return f"{os_tag}-{arch}"


def default_version(repo_root: Path) -> str:
    ver_file = repo_root / "VERSION"
    try:
        is_reg = ver_file.is_file()
    except OSError as exc:
        raise ReleasePackError(f"unable to inspect VERSION file {ver_file}: {exc}") from exc
    if is_reg:
        try:
            text = ver_file.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise ReleasePackError(f"unable to read VERSION file {ver_file}: {exc}") from exc
        if text:
            return text
    return "0.0.0"


def validate_version(version: str) -> str:
    if not isinstance(version, str) or not _TOKEN_RE.match(version) or ".." in version:
        raise ReleasePackError(f"invalid release version: {version!r}")
    return version


def validate_platform(platform_id: str) -> str:
    if not isinstance(platform_id, str) or not _TOKEN_RE.match(platform_id) or ".." in platform_id:
        raise ReleasePackError(f"invalid platform identifier: {platform_id!r}")
    return platform_id


def validate_abi_semver(abi_semver: str) -> Tuple[int, int, int]:
    if not isinstance(abi_semver, str):
        raise ReleasePackError("abi_semver must be a string")
    m = _SEMVER_RE.match(abi_semver)
    if not m:
        raise ReleasePackError(f"invalid ABI semver {abi_semver!r} (expected MAJOR.MINOR.PATCH)")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def validate_in_scope_model_id(module_id: str) -> str:
    if not isinstance(module_id, str) or not module_id:
        raise OutOfScopeModuleError("module id must be a non-empty string")
    if module_id not in IN_SCOPE_MODEL_SET:
        allowed = ", ".join(IN_SCOPE_MODELS)
        if module_id in OUT_OF_SCOPE_MODELS:
            raise OutOfScopeModuleError(
                f"module {module_id!r} is explicitly out-of-scope for maya-core releases "
                f"(allowed in-scope models: {allowed})"
            )
        raise OutOfScopeModuleError(
            f"module {module_id!r} is not in the 6 in-scope maya-core models ({allowed})"
        )
    return module_id


def validate_backend_id(backend_id: str) -> str:
    if not isinstance(backend_id, str) or backend_id not in ALLOWED_BACKEND_SET:
        allowed = ", ".join(ALLOWED_BACKENDS)
        raise ReleasePackError(
            f"unsupported backend pack {backend_id!r} (allowed: {allowed})"
        )
    return backend_id


def _is_executable_name(name: str) -> bool:
    low = name.lower()
    return low.endswith((".so", ".dll", ".dylib", ".exe")) or "." not in name


def _collect_sdk_headers(repo_root: Path, *, require_complete: bool = False) -> List[ZipEntry]:
    include_dir = repo_root / "maya-core" / "include" / "maya"
    if not include_dir.is_dir():
        raise ReleasePackError(f"SDK header directory not found: {include_dir}")
    entries: List[ZipEntry] = []
    found_names: set[str] = set()
    h_count = 0
    for child in sorted(include_dir.iterdir(), key=lambda p: p.name):
        if child.suffix not in (".h", ".hpp"):
            continue
        data = _read_regular_file(child, label=f"SDK header {child.name}")
        if not data.strip():
            raise ReleasePackError(f"SDK header is empty: {child.name}")
        if child.suffix == ".h":
            h_count += 1
        found_names.add(child.name)
        entries.append(ZipEntry(arcname=f"include/maya/{child.name}", data=data, executable=False))
    if h_count == 0:
        raise ReleasePackError(f"no .h SDK headers found under {include_dir}")
    if "module_abi.h" not in found_names:
        raise ReleasePackError(f"required SDK header module_abi.h missing under {include_dir}")
    if require_complete:
        missing_hdrs = sorted(set(REQUIRED_SDK_HEADERS) - found_names)
        if missing_hdrs:
            raise ReleasePackError(
                f"production release missing required SDK header(s) under maya-core/include/maya/: {', '.join(missing_hdrs)}"
            )
    return entries


def _collect_pack_entries(backend_id: str, source: Path) -> List[ZipEntry]:
    if source.is_symlink():
        raise ReleasePackError(f"pack {backend_id}: symlinks are not allowed ({source})")
    entries: List[ZipEntry] = []
    if source.is_file():
        # L1 P0-05: Consumer-equivalent rule for single-file inputs: MUST have a native library suffix!
        if not source.name.lower().endswith(_LIB_SUFFIXES):
            raise ReleasePackError(
                f"pack {backend_id}: single-file input {source.name!r} must have a native library suffix ({', '.join(_LIB_SUFFIXES)})"
            )
        data = _read_regular_file(source, label=f"pack {backend_id}")
        if not data:
            raise ReleasePackError(f"pack {backend_id}: library file is empty ({source})")
        entries.append(
            ZipEntry(
                arcname=f"packs/{backend_id}/{source.name}",
                data=data,
                executable=_is_executable_name(source.name),
            )
        )
        return entries
    if source.is_dir():
        has_lib = False
        for child in sorted(source.rglob("*"), key=lambda p: p.relative_to(source).as_posix()):
            if child.is_symlink():
                raise ReleasePackError(f"pack {backend_id}: symlink inside directory is not allowed ({child})")
            if child.is_dir():
                continue
            rel = child.relative_to(source).as_posix()
            data = _read_regular_file(
                child,
                label=f"pack {backend_id}/{rel}",
                max_bytes=(ri.CATALOGUE_MAX_BYTES if rel == "pack_manifest.json" else None),
            )
            if child.name.lower().endswith(_LIB_SUFFIXES):
                has_lib = True
            entries.append(
                ZipEntry(
                    arcname=f"packs/{backend_id}/{rel}",
                    data=data,
                    executable=_is_executable_name(child.name),
                )
            )
        if not entries or not has_lib:
            raise ReleasePackError(
                f"pack {backend_id}: directory {source} must contain at least one native library ({', '.join(_LIB_SUFFIXES)})"
            )
        return entries
    raise ReleasePackError(f"pack {backend_id}: path does not exist ({source})")


def _validate_manifest_bytes(
    raw: bytes,
    module_id: str,
    *,
    origin: str,
    require_build_id: bool = False,
    production_manifest: bool = False,
) -> cr.Manifest:
    if not raw:
        raise ReleasePackError(f"module {module_id}: manifest ({origin}) is empty")
    if len(raw) > ri.CATALOGUE_MAX_BYTES:
        raise ReleasePackError(
            f"module {module_id}: manifest ({origin}) exceeds {ri.CATALOGUE_MAX_BYTES} byte limit"
        )
    if production_manifest or require_build_id:
        try:
            manifest = ri.validate_production_manifest_bytes(
                raw,
                expected_module_id=module_id,
                require_build_id=require_build_id,
                origin=origin,
                engine_abi=(MODULE_ABI_MAJOR, MODULE_ABI_MINOR),
            )
        except (UnicodeDecodeError, ValueError, cr.ManifestError, ri.ReleaseIndexError) as exc:
            raise ReleasePackError(f"module {module_id}: invalid production manifest ({origin}): {exc}") from exc
        return manifest
    try:
        text = raw.decode("utf-8")
        data = cr.strict_json_loads(text)
        manifest = cr.Manifest.from_dict(
            data,
            path=origin,
            installed=True,
            source="release-pack",
            require_build_id=False,
        )
    except (UnicodeDecodeError, ValueError, cr.ManifestError) as exc:
        raise ReleasePackError(f"module {module_id}: invalid manifest ({origin}): {exc}") from exc
    if manifest.id != module_id:
        raise ReleasePackError(
            f"module {module_id}: manifest id {manifest.id!r} does not match expected {module_id!r}"
        )
    if not manifest.abi_compatible(MODULE_ABI_MAJOR, MODULE_ABI_MINOR):
        raise ReleasePackError(
            f"module {module_id}: incompatible ABI {manifest.abi.major}.{manifest.abi.minor} "
            f"(host ABI {MODULE_ABI_MAJOR}.{MODULE_ABI_MINOR})"
        )
    return manifest


def _validate_catalog_bytes(raw: bytes, module_id: str, *, origin: str) -> None:
    try:
        data = cr.strict_json_loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ReleasePackError(f"module {module_id}: invalid catalog ({origin}): {exc}") from exc
    if not isinstance(data, dict):
        raise ReleasePackError(f"module {module_id}: catalog must be a JSON object")
    quants = data.get("quants", {})
    if not isinstance(quants, dict):
        raise ReleasePackError(f"module {module_id}: catalog quants must be a JSON object")


def _collect_module_entries(
    module_id: str,
    source: Path,
    models_dir: Path,
    *,
    require_generated_manifest: bool = False,
    platform_id: Optional[str] = None,
) -> Tuple[List[ZipEntry], cr.Manifest, str]:
    validate_in_scope_model_id(module_id)
    if source.is_symlink():
        raise ReleasePackError(f"module {module_id}: symlinks are not allowed ({source})")

    entries: List[ZipEntry] = []
    manifest_bytes: Optional[bytes] = None
    manifest_origin = ""
    catalog_bytes: Optional[bytes] = None
    catalog_origin = ""
    expected_lib = _expected_module_lib_filename(module_id, platform_id) if platform_id else None

    if source.is_file():
        # L1 P0-05: Consumer-equivalent rule for single-file module inputs: MUST have a native library suffix!
        if not source.name.lower().endswith(_LIB_SUFFIXES):
            raise ReleasePackError(
                f"module {module_id}: single-file input {source.name!r} must have a native library suffix ({', '.join(_LIB_SUFFIXES)})"
            )
        if require_generated_manifest:
            raise ReleasePackError(
                f"module {module_id}: production packaging requires a generated manifest.json with build_id "
                f"(bare library {source.name!r} without generated manifest is not allowed)"
            )
        lib_data = _read_regular_file(source, label=f"module {module_id}")
        if not lib_data:
            raise ReleasePackError(f"module {module_id}: library file is empty ({source})")
        entries.append(
            ZipEntry(
                arcname=f"modules/{module_id}/{source.name}",
                data=lib_data,
                executable=_is_executable_name(source.name),
            )
        )
        mpath = models_dir / module_id / "manifest.json"
        manifest_bytes = _read_regular_file(
            mpath,
            label=f"module {module_id} manifest",
            max_bytes=ri.CATALOGUE_MAX_BYTES,
        )
        manifest_origin = str(mpath)
        cpath = models_dir / module_id / "catalog.json"
        if cpath.exists():
            catalog_bytes = _read_regular_file(
                cpath,
                label=f"module {module_id} catalog",
                max_bytes=ri.CATALOGUE_MAX_BYTES,
            )
            catalog_origin = str(cpath)
    elif source.is_dir():
        has_lib = False
        for child in sorted(source.iterdir(), key=lambda p: p.name):
            if child.is_symlink():
                raise ReleasePackError(f"module {module_id}: symlink inside directory is not allowed ({child})")
            if child.is_dir():
                raise ReleasePackError(
                    f"module {module_id}: subdirectory {child.name!r} is not allowed inside module directory"
                )
            rel = child.name
            if rel == "manifest.json":
                manifest_bytes = _read_regular_file(
                    child,
                    label=f"module {module_id}/{rel}",
                    max_bytes=ri.CATALOGUE_MAX_BYTES,
                )
                manifest_origin = str(child)
                continue
            if rel == "catalog.json":
                catalog_bytes = _read_regular_file(
                    child,
                    label=f"module {module_id}/{rel}",
                    max_bytes=ri.CATALOGUE_MAX_BYTES,
                )
                catalog_origin = str(child)
                continue
            is_allowed_lib = (
                (rel == expected_lib)
                if expected_lib is not None
                else (child.name.lower().endswith(_LIB_SUFFIXES) and child.stem.lower() == f"maya-model-{module_id}".lower())
            )
            if not is_allowed_lib:
                raise ReleasePackError(
                    f"module {module_id}: unapproved extra file {rel!r} inside module directory "
                    f"(allowed: manifest.json, {expected_lib or f'maya-model-{module_id}.<ext>'}, optional catalog.json)"
                )
            data = _read_regular_file(child, label=f"module {module_id}/{rel}")
            has_lib = True
            entries.append(
                ZipEntry(
                    arcname=f"modules/{module_id}/{rel}",
                    data=data,
                    executable=_is_executable_name(child.name),
                )
            )
        if not has_lib:
            raise ReleasePackError(
                f"module {module_id}: directory {source} must contain a native module library ({', '.join(_LIB_SUFFIXES)})"
            )
        if manifest_bytes is None:
            if require_generated_manifest:
                raise ReleasePackError(
                    f"module {module_id}: production directory {source} is missing generated manifest.json with build_id "
                    "(fallback to bare source manifest is forbidden in production)"
                )
            mpath = models_dir / module_id / "manifest.json"
            manifest_bytes = _read_regular_file(
                mpath,
                label=f"module {module_id} manifest",
                max_bytes=ri.CATALOGUE_MAX_BYTES,
            )
            manifest_origin = str(mpath)
    else:
        raise ReleasePackError(f"module {module_id}: path does not exist ({source})")

    manifest = _validate_manifest_bytes(
        manifest_bytes,
        module_id,
        origin=manifest_origin,
        require_build_id=require_generated_manifest,
        production_manifest=require_generated_manifest,
    )
    entries.append(ZipEntry(arcname=f"modules/{module_id}/manifest.json", data=manifest_bytes, executable=False))
    if catalog_bytes is not None:
        _validate_catalog_bytes(catalog_bytes, module_id, origin=catalog_origin)
        entries.append(ZipEntry(arcname=f"modules/{module_id}/catalog.json", data=catalog_bytes, executable=False))

    return entries, manifest, sha256_bytes(manifest_bytes)


# ---------------------------------------------------------------------------
# Staging assembly & verification entrypoints
# ---------------------------------------------------------------------------

@dataclass
class StageResult:
    out_dir: Path
    version: str
    platform: str
    abi_semver: str
    public_key_hex: str
    signature_hex: str
    ed25519_backend: str
    ephemeral_key: bool
    index_path: Path
    sig_path: Path
    index: Dict[str, Any]


@dataclass
class VerifyResult:
    ok: bool
    staging_dir: Path
    version: str = ""
    platform: str = ""
    abi_semver: str = ""
    channel: str = ""
    checked_archives: int = 0
    checked_packs: List[str] = field(default_factory=list)
    checked_modules: List[str] = field(default_factory=list)
    ed25519_backend: str = ""
    test_mode: bool = False
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "staging_dir": str(self.staging_dir),
            "version": self.version,
            "platform": self.platform,
            "abi_semver": self.abi_semver,
            "channel": self.channel,
            "checked_archives": self.checked_archives,
            "checked_packs": list(self.checked_packs),
            "checked_modules": list(self.checked_modules),
            "ed25519_backend": self.ed25519_backend,
            "test_mode": self.test_mode,
            "errors": list(self.errors),
        }


def _validate_wheel_bytes(
    wf_data: bytes,
    wf_label: str,
    *,
    expected_version: Optional[str] = None,
) -> List[str]:
    """Validate ONE wheel archive via the single canonical validator in maya_app.resources (A18 / A28 / L1 P0-05)."""
    from maya_app.resources import validate_wheel_zip

    try:
        with zipfile.ZipFile(io.BytesIO(wf_data), "r") as zf:
            res = validate_wheel_zip(
                zf,
                label=wf_label,
                expected_version=expected_version,
                check_record_hashes=True,
                extract_hashes=False,
            )
            return list(res["errors"])
    except (zipfile.BadZipFile, OSError) as exc:
        return [f"{wf_label}: corrupt or malformed wheel: {exc}"]


def _validate_pack_manifest_bytes(
    raw: bytes,
    *,
    backend_id: str,
    version: str,
    platform_id: str,
    available_rel_files: set[str],
    origin: str,
    expected_build_id: Optional[str] = None,
    require_build_id: bool = False,
) -> str:
    """Consumer-equivalent pack_manifest.json validator returning exact declared library relative path (L1 P0-05 / R4-3)."""
    if not raw:
        raise ReleasePackError(f"pack {backend_id}: pack_manifest.json ({origin}) is empty")
    if len(raw) > ri.CATALOGUE_MAX_BYTES:
        raise ReleasePackError(
            f"pack {backend_id}: pack_manifest.json ({origin}) exceeds {ri.CATALOGUE_MAX_BYTES} byte limit"
        )
    try:
        doc = cr.strict_json_loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ReleasePackError(f"pack {backend_id}: invalid pack_manifest.json ({origin}): {exc}") from exc
    if not isinstance(doc, dict):
        raise ReleasePackError(f"pack {backend_id}: pack_manifest.json must be a JSON object ({origin})")
    if doc.get("id") != backend_id:
        raise ReleasePackError(f"pack {backend_id}: pack_manifest id {doc.get('id')!r} != {backend_id!r}")
    if str(doc.get("version") or "") != version:
        raise ReleasePackError(f"pack {backend_id}: pack_manifest version {doc.get('version')!r} != {version!r}")
    if str(doc.get("platform") or "") != platform_id:
        raise ReleasePackError(f"pack {backend_id}: pack_manifest platform {doc.get('platform')!r} != {platform_id!r}")
    if doc.get("backend_abi_major") != BACKEND_ABI_MAJOR:
        raise ReleasePackError(f"pack {backend_id}: pack_manifest backend_abi_major mismatch")
    lib_rel = doc.get("library")
    if not isinstance(lib_rel, str) or not lib_rel.strip() or not lib_rel.lower().endswith(_LIB_SUFFIXES):
        raise ReleasePackError(f"pack {backend_id}: pack_manifest library {lib_rel!r} must name a native library")
    lib_clean = lib_rel.strip()
    if lib_clean not in available_rel_files:
        raise ReleasePackError(f"pack {backend_id}: pack_manifest library {lib_clean!r} not present in pack archive")
    raw_bid = doc.get("build_id")
    if raw_bid is not None:
        if not isinstance(raw_bid, str) or not raw_bid.strip() or not _BUILD_ID_RE.match(raw_bid.strip()):
            raise ReleasePackError(f"pack {backend_id}: pack_manifest invalid build_id {raw_bid!r} ({origin})")
        if expected_build_id is not None and raw_bid.strip() != expected_build_id:
            raise ReleasePackError(
                f"pack {backend_id}: pack_manifest build_id {raw_bid.strip()!r} != expected {expected_build_id!r} ({origin})"
            )
    elif require_build_id:
        raise ReleasePackError(f"pack {backend_id}: pack_manifest.json ({origin}) missing required build_id")
    return lib_clean


def _validate_module_manifest_inventory(
    raw: bytes,
    *,
    module_id: str,
    available_rel_files: set[str],
    origin: str,
    platform_id: Optional[str] = None,
    require_build_id: bool = False,
    production_manifest: Optional[bool] = None,
) -> Tuple[cr.Manifest, str]:
    """Validate module manifest plus exact 5B platform load filename and strict file allowlist at direct module root (L1 P0-05 / M2)."""
    eff_prod_man = bool(require_build_id) if production_manifest is None else bool(production_manifest)
    manifest = _validate_manifest_bytes(
        raw,
        module_id,
        origin=origin,
        require_build_id=require_build_id,
        production_manifest=eff_prod_man,
    )
    doc = cr.strict_json_loads(raw.decode("utf-8"))
    declared_files = doc.get("files") if isinstance(doc, dict) else None
    if declared_files is not None:
        if not isinstance(declared_files, list) or not all(isinstance(x, str) and x.strip() for x in declared_files):
            raise ReleasePackError(f"module {module_id}: manifest 'files' must be a list of non-empty paths ({origin})")
        for frel in declared_files:
            if frel.strip() not in available_rel_files:
                raise ReleasePackError(
                    f"module {module_id}: manifest declared file {frel!r} missing from archive ({origin})"
                )
    declared_lib = doc.get("library") if isinstance(doc, dict) else None
    lib_members = sorted(r for r in available_rel_files if r.lower().endswith(_LIB_SUFFIXES))
    if not lib_members:
        raise ReleasePackError(f"module {module_id}: archive contains no native library ({origin})")

    def _reject_unapproved_extras(chosen_lib: str) -> None:
        allowed_rels = {"manifest.json", chosen_lib, "catalog.json"}
        extras = sorted(r for r in available_rel_files if r not in allowed_rels)
        if extras:
            raise ReleasePackError(
                f"module {module_id}: archive contains unapproved extra file(s) {extras!r} "
                f"(allowed: manifest.json, {chosen_lib}, optional catalog.json) ({origin})"
            )

    # L1 P0-05 / M2: Match native 5B inspect.cpp + modules.cpp:104-127 exact direct-child load filename
    # ``maya-model-<id><platform suffix>`` and forbid loose extra files!
    if platform_id is not None:
        expected_lib = _expected_module_lib_filename(module_id, platform_id)
        if expected_lib not in available_rel_files:
            raise ReleasePackError(
                f"module {module_id}: missing required direct-root platform load library {expected_lib!r} "
                f"(found {lib_members!r}) ({origin})"
            )
        if declared_lib is not None:
            if not isinstance(declared_lib, str) or declared_lib.strip() != expected_lib:
                raise ReleasePackError(
                    f"module {module_id}: manifest library {declared_lib!r} != required platform load filename {expected_lib!r} ({origin})"
                )
        _reject_unapproved_extras(expected_lib)
        return manifest, expected_lib

    if declared_lib is not None:
        if not isinstance(declared_lib, str) or not declared_lib.strip() or not declared_lib.lower().endswith(_LIB_SUFFIXES):
            raise ReleasePackError(f"module {module_id}: manifest library {declared_lib!r} must name a native library ({origin})")
        lib_clean = declared_lib.strip()
        if lib_clean not in available_rel_files:
            raise ReleasePackError(
                f"module {module_id}: manifest declared library {lib_clean!r} missing from archive ({origin})"
            )
        _reject_unapproved_extras(lib_clean)
        return manifest, lib_clean
    if len(lib_members) > 1:
        canonical_hits = [r for r in lib_members if Path(r).stem.lower() == f"maya-model-{module_id}".lower()]
        if len(canonical_hits) == 1:
            _reject_unapproved_extras(canonical_hits[0])
            return manifest, canonical_hits[0]
        raise ReleasePackError(
            f"module {module_id}: ambiguous multiple native libraries {lib_members!r} without manifest 'library' declaration ({origin})"
        )
    _reject_unapproved_extras(lib_members[0])
    return manifest, lib_members[0]


def _collect_app_entries(app_source: Path, *, expected_version: Optional[str] = None) -> List[ZipEntry]:
    """Collect ONE canonical runnable maya_app package or single wheel via the ONE shared validator (A18 / A28 / L1 P0-05).

    ALWAYS emits either:
      - ``app/maya_app/<rel>`` (canonical package tree, NEVER bare ``app/__init__.py``), OR
      - a single ``app/<wheel>.whl`` (validated via maya_app.resources).
    """
    from maya_app.resources import validate_app_directory, validate_app_zip

    if app_source.is_symlink():
        raise ReleasePackError(f"app bundle: symlinks are not allowed ({app_source})")
    if app_source.is_file() and app_source.name.lower().endswith(".whl"):
        try:
            with zipfile.ZipFile(app_source, "r") as wzf:
                vres_w = validate_app_zip(
                    wzf,
                    label=f"app wheel {app_source}",
                    expected_version=expected_version,
                    is_wheel_file=True,
                    check_record_hashes=True,
                    extract_hashes=False,
                )
        except (zipfile.BadZipFile, OSError) as exc:
            raise ReleasePackError(f"app wheel {app_source} unreadable: {exc}") from exc
        if not vres_w["ok"]:
            raise ReleasePackError("; ".join(vres_w["errors"][:6]))
        wf_data = _read_regular_file(app_source, label=f"app/{app_source.name}")
        return [ZipEntry(arcname=f"app/{app_source.name}", data=wf_data, executable=False)]
    if not app_source.is_dir():
        raise ReleasePackError(f"app bundle directory or wheel not found: {app_source}")
    for legacy_serve_web in (
        app_source / "serve" / "web",
        app_source / "maya_app" / "serve" / "web",
        app_source / "app" / "maya_app" / "serve" / "web",
    ):
        if legacy_serve_web.exists():
            raise ReleasePackError(
                f"app bundle: legacy serve/web/ fallback directory is disallowed ({legacy_serve_web})"
            )

    vres = validate_app_directory(
        app_source,
        label=f"app bundle {app_source}",
        expected_version=expected_version,
        check_record_hashes=True,
        extract_hashes=False,
        allow_direct_package_dir=True,
        ignore_bytecode=True,
    )
    if not vres["ok"]:
        raise ReleasePackError("; ".join(vres["errors"][:6]))

    layout = vres.get("layout")
    if layout == "wheel":
        wf = Path(vres["wheel_path"])
        wf_data = _read_regular_file(wf, label=f"app/{wf.name}")
        return [ZipEntry(arcname=f"app/{wf.name}", data=wf_data, executable=False)]

    prefix = str(vres.get("prefix") or "")
    rel_files = list(vres.get("rel_files") or [])
    entries: List[ZipEntry] = []
    for rel in sorted(rel_files):
        if prefix and not rel.startswith(prefix):
            continue
        sub = rel[len(prefix):] if prefix else rel
        data = _read_regular_file(app_source / rel, label=f"app/maya_app/{sub}")
        entries.append(ZipEntry(arcname=f"app/maya_app/{sub}", data=data, executable=False))
    return entries


_STAGE_OWNERSHIP_MARKER = ".maya-release-stage.json"
_STAGE_CURRENT_GEN_FILE = ".current-generation"
_STAGE_GENERATIONS_DIR = ".generations"
_STAGE_LEASES_DIR = ".leases"
_SAFE_GEN_DIR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _lock_fd_platform(fd: int, *, exclusive: bool, nonblocking: bool) -> bool:
    """Acquire shared or exclusive flock/LockFileEx on an open file descriptor (I01).

    Returns True when the lock is acquired, False when nonblocking=True and the lock is held.
    """
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        import msvcrt

        class _OVERLAPPED(ctypes.Structure):
            _fields_ = [
                ("Internal", ctypes.c_void_p),
                ("InternalHigh", ctypes.c_void_p),
                ("Offset", wintypes.DWORD),
                ("OffsetHigh", wintypes.DWORD),
                ("hEvent", wintypes.HANDLE),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.LockFileEx.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(_OVERLAPPED),
        ]
        kernel32.LockFileEx.restype = wintypes.BOOL
        handle = msvcrt.get_osfhandle(fd)
        flags = 0
        if exclusive:
            flags |= 0x00000002  # LOCKFILE_EXCLUSIVE_LOCK
        if nonblocking:
            flags |= 0x00000001  # LOCKFILE_FAIL_IMMEDIATELY
        ov = _OVERLAPPED()
        ok = kernel32.LockFileEx(handle, flags, 0, 1, 0, ctypes.byref(ov))
        if ok:
            return True
        err = ctypes.get_last_error()
        if nonblocking and err in (33, 997):  # ERROR_LOCK_VIOLATION / ERROR_IO_PENDING
            return False
        raise ctypes.WinError(err)

    import fcntl

    op = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    if nonblocking:
        op |= fcntl.LOCK_NB
    try:
        fcntl.flock(fd, op)
        return True
    except BlockingIOError:
        if nonblocking:
            return False
        raise
    except OSError as exc:
        if nonblocking and getattr(exc, "errno", None) in (_errno.EACCES, _errno.EAGAIN, _errno.EWOULDBLOCK):
            return False
        raise


def _unlock_and_close_lease_fd(fd: int) -> None:
    if fd < 0:
        return
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            import msvcrt

            class _OVERLAPPED(ctypes.Structure):
                _fields_ = [
                    ("Internal", ctypes.c_void_p),
                    ("InternalHigh", ctypes.c_void_p),
                    ("Offset", wintypes.DWORD),
                    ("OffsetHigh", wintypes.DWORD),
                    ("hEvent", wintypes.HANDLE),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.UnlockFileEx.argtypes = [
                wintypes.HANDLE,
                wintypes.DWORD,
                wintypes.DWORD,
                wintypes.DWORD,
                ctypes.POINTER(_OVERLAPPED),
            ]
            kernel32.UnlockFileEx.restype = wintypes.BOOL
            ov = _OVERLAPPED()
            kernel32.UnlockFileEx(msvcrt.get_osfhandle(fd), 0, 1, 0, ctypes.byref(ov))
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


def _is_dir_confirmed_immutable(path: Path) -> bool:
    """Return True ONLY when ``path`` is confirmed immutable (read-only filesystem or zero POSIX write bits for all users) (N23).

    NEVER uses ``os.access(path, os.W_OK)`` (which returns False for a non-owner reader even on a
    publisher-writable 0o755 stage, where the publisher can still retire generations).
    """
    try:
        st = os.lstat(str(path))
    except OSError:
        return False
    if os.name == "nt":
        return False
    if hasattr(os, "statvfs"):
        try:
            vfs = os.statvfs(str(path))
            st_rdonly = getattr(os, "ST_RDONLY", 1)
            if bool(vfs.f_flag & st_rdonly):
                return True
        except OSError:
            pass
    # Zero write bits for owner, group, and other (e.g. 0o555/0o550/0o500): neither reader nor non-root publisher can mutate.
    return (st.st_mode & 0o222) == 0


def _provision_generation_lease_lock(gens_root: Path, gen_name: str) -> Path:
    """Provision a readable (0o644) lease lock file at publication time so read-only readers can flock O_RDONLY (N23)."""
    leases_dir = gens_root / _STAGE_LEASES_DIR
    try:
        if leases_dir.is_symlink():
            raise ReleasePackError(f"invalid symlinked lease directory: {leases_dir}")
        leases_dir.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(str(leases_dir), 0o755)
            except OSError:
                pass
        lock_path = leases_dir / f"{gen_name}.lock"
        if lock_path.is_symlink():
            raise ReleasePackError(f"invalid symlinked generation lease lock: {lock_path}")
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(str(lock_path), flags, 0o644)
        try:
            if os.name != "nt":
                try:
                    os.fchmod(fd, 0o644)
                except OSError:
                    try:
                        os.chmod(str(lock_path), 0o644)
                    except OSError:
                        pass
        finally:
            os.close(fd)
        return lock_path
    except ReleasePackError:
        raise
    except OSError as exc:
        raise ReleasePackError(
            f"unable to provision generation lease lock for {gen_name} in {leases_dir}: {exc}"
        ) from exc


def _open_lease_fd_at_path(
    lock_path: Path,
    *,
    exclusive: bool,
    nonblocking: bool,
    allow_readonly_skip: bool = False,
    immutable_check_dirs: Sequence[Path] = (),
    chmod_parent_dir: bool = False,
    readonly_snapshot: bool = False,
) -> Tuple[Optional[int], bool]:
    """Open and lock ``lock_path`` verifying inode identity after lock (I01 / N23 / N26).

    - Readers (``exclusive=False``) open pre-existing locks with ``O_RDONLY`` so read-only volumes and
      separate read-only accounts acquire real shared ``flock``/``LockFileEx`` without write permission.
    - If a lock file is absent on a CONFIRMED immutable/read-only-filesystem stage (or explicit
      ``readonly_snapshot=True``), returns ``(None, True)`` ONLY when ``allow_readonly_skip=True``.
      Refuses lockless reads on mutable publisher-writable directories even if ``EACCES``/``EPERM`` occurs.
    - NEVER changes permissions on caller-owned parent directories (``chmod_parent_dir=True`` is restricted
      strictly to packer-owned ``.leases`` directories) (N26).
    - Converts all ``OSError`` lock failures into ``ReleasePackError`` for structured JSON reporting.
    """
    parent_dir = lock_path.parent
    try:
        if parent_dir.is_symlink():
            raise ReleasePackError(f"invalid symlinked lease directory: {parent_dir}")
    except OSError as exc:
        raise ReleasePackError(f"unable to inspect lease directory {parent_dir}: {exc}") from exc

    if exclusive:
        try:
            parent_existed = parent_dir.exists()
            if not parent_existed:
                parent_dir.mkdir(parents=True, exist_ok=True)
            if chmod_parent_dir and os.name != "nt":
                try:
                    os.chmod(str(parent_dir), 0o755)
                except OSError:
                    pass
        except OSError as exc:
            raise ReleasePackError(f"unable to prepare lease directory {parent_dir}: {exc}") from exc

    rw_flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
    ro_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    if hasattr(os, "O_NOFOLLOW"):
        rw_flags |= os.O_NOFOLLOW
        ro_flags |= os.O_NOFOLLOW

    for _ in range(16):
        try:
            if lock_path.is_symlink():
                raise ReleasePackError(f"invalid symlinked generation lease lock: {lock_path}")
        except OSError as exc:
            raise ReleasePackError(f"unable to inspect lease lock {lock_path}: {exc}") from exc

        fd = -1
        opened_ro = False
        if not exclusive:
            # Prefer read-only open of an existing lock file so read-only mounts/accounts succeed cleanly (N23)!
            try:
                fd = os.open(str(lock_path), ro_flags)
                opened_ro = True
            except FileNotFoundError:
                fd = -1
            except OSError as exc:
                raise ReleasePackError(f"unable to open generation lease lock {lock_path} read-only: {exc}") from exc

        if fd < 0:
            try:
                if not parent_dir.exists():
                    parent_dir.mkdir(parents=True, exist_ok=True)
                    if chmod_parent_dir and os.name != "nt":
                        try:
                            os.chmod(str(parent_dir), 0o755)
                        except OSError:
                            pass
                fd = os.open(str(lock_path), rw_flags, 0o644)
                if os.name != "nt":
                    try:
                        os.fchmod(fd, 0o644)
                    except OSError:
                        pass
            except OSError as exc:
                err_no = getattr(exc, "errno", None)
                if (not exclusive) and allow_readonly_skip and err_no in (_errno.EROFS, _errno.EACCES, _errno.EPERM):
                    dirs_to_verify = list(immutable_check_dirs)
                    try:
                        if parent_dir.exists() and parent_dir not in dirs_to_verify:
                            dirs_to_verify.append(parent_dir)
                    except OSError:
                        pass
                    is_confirmed_ro = (
                        err_no == _errno.EROFS
                        or readonly_snapshot
                        or (bool(dirs_to_verify) and all(_is_dir_confirmed_immutable(d) for d in dirs_to_verify))
                    )
                    if is_confirmed_ro:
                        return None, True
                raise ReleasePackError(f"unable to create or open generation lease lock {lock_path}: {exc}") from exc

        try:
            try:
                got_lock = _lock_fd_platform(fd, exclusive=exclusive, nonblocking=nonblocking)
            except OSError as exc:
                if opened_ro and getattr(exc, "errno", None) in (_errno.EBADF, _errno.EACCES, _errno.EINVAL):
                    # Rare platform where shared lock requires O_RDWR; retry once if writable.
                    os.close(fd)
                    fd = -1
                    try:
                        fd = os.open(str(lock_path), rw_flags, 0o644)
                        got_lock = _lock_fd_platform(fd, exclusive=exclusive, nonblocking=nonblocking)
                    except OSError as rw_exc:
                        raise ReleasePackError(f"unable to lock generation lease {lock_path}: {rw_exc}") from rw_exc
                else:
                    raise ReleasePackError(f"unable to lock generation lease {lock_path}: {exc}") from exc
            if not got_lock:
                os.close(fd)
                return None, False
            # Verify the locked fd still points to the live path (protects against unlink-after-open race).
            try:
                f_st = os.fstat(fd)
                p_st = os.lstat(str(lock_path))
                if (int(f_st.st_dev), int(f_st.st_ino)) == (int(p_st.st_dev), int(p_st.st_ino)):
                    return fd, False
            except OSError:
                pass
            _unlock_and_close_lease_fd(fd)
        except BaseException:
            if fd >= 0:
                _unlock_and_close_lease_fd(fd)
            raise
    if nonblocking:
        return None, False
    raise ReleasePackError(f"unable to stabilize generation lease lock for {lock_path.name}")


def _open_generation_lease_fd(gens_root: Path, gen_name: str, *, exclusive: bool, nonblocking: bool) -> Optional[int]:
    """Open and lock ``<gens_root>/.leases/<gen_name>.lock`` verifying inode identity after lock (I01 / N23 / N26)."""
    lock_path = gens_root / _STAGE_LEASES_DIR / f"{gen_name}.lock"
    fd, _skipped = _open_lease_fd_at_path(
        lock_path,
        exclusive=exclusive,
        nonblocking=nonblocking,
        allow_readonly_skip=False,
        chmod_parent_dir=True,
    )
    return fd


def _renameat2_flags(src_p: Path, dst_p: Path, flags: int) -> None:
    """Invoke Linux ``renameat2`` with explicit flags (1=RENAME_NOREPLACE, 2=RENAME_EXCHANGE) (N13/I01)."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    AT_FDCWD = -100
    src_b = os.fsencode(str(src_p))
    dst_b = os.fsencode(str(dst_p))
    if hasattr(libc, "renameat2"):
        libc.renameat2.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        libc.renameat2.restype = ctypes.c_int
        rc = libc.renameat2(AT_FDCWD, src_b, AT_FDCWD, dst_b, int(flags))
    else:
        arch = _platform.machine().lower()
        sysno_map = {"x86_64": 316, "amd64": 316, "aarch64": 276, "arm64": 276}
        sysno = sysno_map.get(arch)
        if sysno is None:
            raise OSError(_errno.ENOSYS, "renameat2 syscall number unavailable")
        libc.syscall.restype = ctypes.c_long
        rc = int(
            libc.syscall(
                ctypes.c_long(sysno),
                ctypes.c_int(AT_FDCWD),
                ctypes.c_char_p(src_b),
                ctypes.c_int(AT_FDCWD),
                ctypes.c_char_p(dst_b),
                ctypes.c_uint(int(flags)),
            )
        )
    if rc != 0:
        err = ctypes.get_errno()
        if err == _errno.EEXIST:
            raise FileExistsError(err, os.strerror(err), str(dst_p))
        if err == _errno.ENOENT:
            raise FileNotFoundError(err, os.strerror(err), str(dst_p))
        raise OSError(err, os.strerror(err), str(dst_p))


def _renameat2_noreplace(src_p: Path, dst_p: Path) -> None:
    """Atomic no-replace rename on Linux via renameat2(RENAME_NOREPLACE) (N13)."""
    _renameat2_flags(src_p, dst_p, 1)


def _exchange_files_linux(src_p: Path, dst_p: Path) -> None:
    """Atomic two-way file swap on Linux via renameat2(RENAME_EXCHANGE) with zero ENOENT window (N13/I01)."""
    _renameat2_flags(src_p, dst_p, 2)


def _publish_file_no_replace(src_p: Path, dst_p: Path) -> None:
    """Publish private file ``src_p`` to ``dst_p`` atomically WITHOUT replacing any existing occupant (N13)."""
    if dst_p.is_symlink():
        raise FileExistsError(_errno.EEXIST, f"refusing to overwrite symlink {dst_p}", str(dst_p))
    if os.name == "nt":
        # On Windows os.rename / MoveFileExW without MOVEFILE_REPLACE_EXISTING fails with FileExistsError if dst exists.
        os.rename(src_p, dst_p)
        return
    if sys.platform.startswith("linux"):
        try:
            _renameat2_noreplace(src_p, dst_p)
            return
        except FileExistsError:
            raise
        except OSError as exc:
            if getattr(exc, "errno", None) not in (
                _errno.ENOSYS,
                _errno.EINVAL,
                _errno.EOPNOTSUPP,
                getattr(_errno, "ENOTSUP", _errno.EOPNOTSUPP),
            ):
                raise
    try:
        os.link(src_p, dst_p)
    except OSError as exc:
        err = getattr(exc, "errno", None)
        if err == _errno.EEXIST:
            raise FileExistsError(err, os.strerror(err), str(dst_p)) from exc
        raise
    try:
        src_p.unlink()
    except OSError:
        pass


def _move_aside_exclusive(src_p: Path, tag: str) -> Path:
    """Move a LIVE ``src_p`` aside in ONE atomic non-replacing step so a rename-saved edit can NEVER be lost (N13).

    NEVER uses ``os.link`` + ``unlink`` on a live source (which would delete a replacement renamed onto
    ``src_p`` between link and unlink!). Uses:
    - Windows: ``os.rename`` (atomic no-replace move).
    - Linux: ``renameat2(RENAME_NOREPLACE)`` (single atomic syscall).
    - POSIX fallback when ``renameat2`` is unsupported: creates a freshly created exclusive private
      directory (``mkdir(..., 0o700)``) and performs one atomic ``os.replace(src_p, priv_dir / src_p.name)``
      into that guaranteed-empty directory.
    """
    if os.name == "nt":
        for _ in range(64):
            disp_p = src_p.parent / f".{src_p.name}.{tag}-{secrets.token_hex(8)}.tmp"
            if disp_p.exists() or disp_p.is_symlink():
                continue
            try:
                os.rename(src_p, disp_p)
                return disp_p
            except FileExistsError:
                continue
        raise ReleasePackError(f"failed to allocate unique side-move target for {src_p}")

    if sys.platform.startswith("linux"):
        use_renameat2 = True
        for _ in range(64):
            disp_p = src_p.parent / f".{src_p.name}.{tag}-{secrets.token_hex(8)}.tmp"
            if disp_p.exists() or disp_p.is_symlink():
                continue
            try:
                _renameat2_noreplace(src_p, disp_p)
                return disp_p
            except FileExistsError:
                continue
            except OSError as exc:
                if getattr(exc, "errno", None) in (
                    _errno.ENOSYS,
                    _errno.EINVAL,
                    _errno.EOPNOTSUPP,
                    getattr(_errno, "ENOTSUP", _errno.EOPNOTSUPP),
                ):
                    use_renameat2 = False
                    break
                raise
        if use_renameat2:
            raise ReleasePackError(f"failed to allocate unique side-move target for {src_p}")

    # Universal single-step atomic POSIX move: fresh exclusive private 0o700 directory + atomic rename(2)!
    for _ in range(64):
        priv_dir = src_p.parent / f".{src_p.name}.{tag}-{secrets.token_hex(8)}.d"
        try:
            os.mkdir(str(priv_dir), 0o700)
        except FileExistsError:
            continue
        disp_p = priv_dir / src_p.name
        try:
            os.replace(str(src_p), str(disp_p))
            return disp_p
        except BaseException:
            try:
                priv_dir.rmdir()
            except OSError:
                pass
            raise
    raise ReleasePackError(f"failed to allocate exclusive private side-move directory for {src_p}")


def _cleanup_side_moved(disp_p: Path, orig_parent: Path, *, unlink_file: bool = True) -> None:
    """Remove a verified side-moved file and its exclusive private directory if one was used (N13)."""
    if unlink_file and (disp_p.exists() or disp_p.is_symlink()):
        disp_p.unlink()
    if disp_p.parent != orig_parent:
        try:
            disp_p.parent.rmdir()
        except OSError:
            pass


def _restore_side_moved_no_replace(disp_p: Path, dst_p: Path, orig_parent: Path) -> None:
    """Restore ``disp_p`` to ``dst_p`` without replacing any later occupant and remove empty private dir (N13)."""
    _publish_file_no_replace(disp_p, dst_p)
    if disp_p.parent != orig_parent:
        try:
            disp_p.parent.rmdir()
        except OSError:
            pass


def _write_file_no_replace_durable(dst_p: Path, data: bytes) -> None:
    """Write ``data`` to a private fsynced temp file and publish to ``dst_p`` WITHOUT replacing any occupant (N13 / I01)."""
    from maya_app.install.manager import _fsync_dir as _mgr_fsync_dir

    tmp_p: Optional[Path] = None
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    for _ in range(64):
        cand = dst_p.parent / f".{dst_p.name}.nr-{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(str(cand), flags, 0o644)
            tmp_p = cand
            break
        except FileExistsError:
            continue
    if tmp_p is None:
        raise ReleasePackError(f"failed to allocate temp file for no-replace write of {dst_p}")
    published = False
    try:
        with os.fdopen(fd, "wb", closefd=True) as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        _publish_file_no_replace(tmp_p, dst_p)
        published = True
        _mgr_fsync_dir(dst_p.parent)
    finally:
        if (not published) and (tmp_p.exists() or tmp_p.is_symlink()):
            try:
                tmp_p.unlink()
            except OSError:
                pass


def resolve_stage_generation_dir(stage_dir: Path) -> Path:
    """Resolve ``stage_dir`` ONCE to its active immutable generation directory via ``.current-generation`` (I01 / N23).

    If ``stage_dir`` contains a ``.current-generation`` pointer, validates it strictly (no symlinks,
    single-level child under ``.generations/``) and returns that immutable generation directory so
    readers observe one atomic, complete release snapshot without race windows during replacement.
    Falls back to ``stage_dir`` directly only when ``.current-generation`` is absent (legacy flat stage
    or already-resolved concrete generation directory).
    """
    base = Path(stage_dir)
    try:
        if base.is_symlink() or not base.is_dir():
            raise ReleasePackError(f"staging directory missing or symlinked: {base}")
        ref_p = base / _STAGE_CURRENT_GEN_FILE
        if ref_p.is_symlink():
            raise ReleasePackError(f"invalid symlinked {_STAGE_CURRENT_GEN_FILE} in {base}")
        if not ref_p.exists():
            return base
        if not ref_p.is_file():
            raise ReleasePackError(f"invalid non-file {_STAGE_CURRENT_GEN_FILE} in {base}")
    except ReleasePackError:
        raise
    except OSError as exc:
        raise ReleasePackError(f"unable to inspect staging directory {base}: {exc}") from exc
    try:
        ref_doc = cr.strict_json_loads(ref_p.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ReleasePackError(f"malformed {_STAGE_CURRENT_GEN_FILE} in {base}: {exc}") from exc
    if not isinstance(ref_doc, dict):
        raise ReleasePackError(f"{_STAGE_CURRENT_GEN_FILE} must be a JSON object")
    rel_dir = ref_doc.get("dir")
    gen_id = ref_doc.get("generation_id")
    if not isinstance(rel_dir, str) or not isinstance(gen_id, str) or not gen_id.strip():
        raise ReleasePackError(f"{_STAGE_CURRENT_GEN_FILE} missing valid 'dir' or 'generation_id'")
    prefix = f"{_STAGE_GENERATIONS_DIR}/"
    if not rel_dir.startswith(prefix):
        raise ReleasePackError(f"{_STAGE_CURRENT_GEN_FILE} dir must reside under {prefix}: {rel_dir!r}")
    gen_name = rel_dir[len(prefix):]
    if "/" in gen_name or "\\" in gen_name or not _SAFE_GEN_DIR_RE.match(gen_name):
        raise ReleasePackError(f"unsafe generation directory name in {_STAGE_CURRENT_GEN_FILE}: {rel_dir!r}")
    gens_root = base / _STAGE_GENERATIONS_DIR
    try:
        if gens_root.is_symlink() or not gens_root.is_dir():
            raise ReleasePackError(f"missing or symlinked {_STAGE_GENERATIONS_DIR} in {base}")
        gen_dir = gens_root / gen_name
        if gen_dir.is_symlink() or not gen_dir.is_dir():
            raise ReleasePackError(f"referenced generation directory missing or symlinked: {gen_dir}")
        if gen_dir.resolve().parent != gens_root.resolve():
            raise ReleasePackError(f"referenced generation escapes {_STAGE_GENERATIONS_DIR}: {gen_dir}")
    except ReleasePackError:
        raise
    except OSError as exc:
        raise ReleasePackError(f"unable to inspect generation directory under {base}: {exc}") from exc
    return gen_dir


@contextlib.contextmanager
def acquire_stage_generation_lease(stage_dir: Path, *, readonly_snapshot: bool = False) -> Iterator[Path]:
    """Resolve ``stage_dir`` ONCE and hold a shared reader lease protecting the generation from retirement (I01 / N23 / N28).

    - Pointer stage: holds shared lock on ``.generations/.leases/<gen_name>.lock`` (opened ``O_RDONLY`` when
      provisioned so read-only volumes/accounts work without write access).
    - Direct generation path (``<stage>/.generations/<gen_name>``): holds the same generation reader lease.
    - Legacy flat stage (no ``.current-generation``): holds shared lock on ``.<stage_name>.flat-read.lock``
      protecting flat-stage reads during first conversion until the last archive read completes.
    - Confirmed immutable/read-only-filesystem stages (or explicit ``readonly_snapshot=True``) lacking a lock
      file yield safely without requiring write permissions; missing locks on mutable directories fail closed.
    - Every acquired lease fd is wrapped immediately in ``try/finally`` before any path recheck so a lookup
      error can NEVER leak an open lock descriptor (N28).
    """
    base = Path(stage_dir)
    try:
        if base.is_symlink() or not base.is_dir():
            raise ReleasePackError(f"staging directory missing or symlinked: {base}")
        is_direct_gen = (
            not (base / _STAGE_CURRENT_GEN_FILE).exists()
            and base.parent.name == _STAGE_GENERATIONS_DIR
            and not base.parent.is_symlink()
            and bool(_SAFE_GEN_DIR_RE.match(base.name))
        )
    except ReleasePackError:
        raise
    except OSError as exc:
        raise ReleasePackError(f"unable to inspect staging directory {base}: {exc}") from exc

    # Direct already-resolved generation dir under .generations/<gen_name>
    if is_direct_gen:
        lock_p = base.parent / _STAGE_LEASES_DIR / f"{base.name}.lock"
        lease_fd, skipped_ro = _open_lease_fd_at_path(
            lock_p,
            exclusive=False,
            nonblocking=False,
            allow_readonly_skip=True,
            immutable_check_dirs=(base.parent, base.parent.parent),
            chmod_parent_dir=True,
            readonly_snapshot=readonly_snapshot,
        )
        try:
            if not skipped_ro and (lease_fd is None or lease_fd < 0):
                raise ReleasePackError(f"failed to acquire generation reader lease for {base}")
            try:
                if base.is_symlink() or not base.is_dir():
                    raise ReleasePackError(f"generation directory disappeared while acquiring lease: {base}")
            except ReleasePackError:
                raise
            except OSError as exc:
                raise ReleasePackError(f"unable to verify generation directory {base} under lease: {exc}") from exc
            yield base
        finally:
            if lease_fd is not None and lease_fd >= 0:
                _unlock_and_close_lease_fd(lease_fd)
        return

    lease_fd: Optional[int] = None
    resolved: Optional[Path] = None
    is_immutable_ro = False
    try:
        for _ in range(16):
            cand = resolve_stage_generation_dir(base)
            if cand == base:
                # Legacy flat stage with no .current-generation pointer: protect flat reads against first conversion!
                flat_lock_p = base.parent / f".{base.name}.flat-read.lock"
                fd_opt, skipped_ro = _open_lease_fd_at_path(
                    flat_lock_p,
                    exclusive=False,
                    nonblocking=False,
                    allow_readonly_skip=True,
                    immutable_check_dirs=(base, base.parent),
                    chmod_parent_dir=False,
                    readonly_snapshot=readonly_snapshot,
                )
                try:
                    # Re-check whether a concurrent publisher just created .current-generation before we got flat_lock_p!
                    try:
                        ptr_now = (base / _STAGE_CURRENT_GEN_FILE).exists()
                    except OSError as exc:
                        raise ReleasePackError(
                            f"unable to recheck {_STAGE_CURRENT_GEN_FILE} in {base} under flat lease: {exc}"
                        ) from exc
                    if ptr_now:
                        continue
                    lease_fd = fd_opt
                    fd_opt = None
                    is_immutable_ro = skipped_ro
                    resolved = base
                    break
                finally:
                    if fd_opt is not None and fd_opt >= 0:
                        _unlock_and_close_lease_fd(fd_opt)
            else:
                gens_root = base / _STAGE_GENERATIONS_DIR
                lock_p = gens_root / _STAGE_LEASES_DIR / f"{cand.name}.lock"
                fd_opt, skipped_ro = _open_lease_fd_at_path(
                    lock_p,
                    exclusive=False,
                    nonblocking=False,
                    allow_readonly_skip=True,
                    immutable_check_dirs=(base, gens_root),
                    chmod_parent_dir=True,
                    readonly_snapshot=readonly_snapshot,
                )
                try:
                    try:
                        gen_valid = cand.is_dir() and not cand.is_symlink() and (cand / "index.json").is_file()
                    except OSError as exc:
                        raise ReleasePackError(
                            f"unable to recheck generation directory {cand} under lease: {exc}"
                        ) from exc
                    if gen_valid:
                        lease_fd = fd_opt
                        fd_opt = None
                        is_immutable_ro = skipped_ro
                        resolved = cand
                        break
                finally:
                    if fd_opt is not None and fd_opt >= 0:
                        _unlock_and_close_lease_fd(fd_opt)

        if resolved is None or ((not is_immutable_ro) and (lease_fd is None or lease_fd < 0)):
            raise ReleasePackError(f"failed to acquire stable generation reader lease for {stage_dir}")
        yield resolved
    finally:
        if lease_fd is not None and lease_fd >= 0:
            _unlock_and_close_lease_fd(lease_fd)


def _collect_indexed_archive_hashes(idoc: Mapping[str, Any]) -> Dict[str, str]:
    """Extract verified ``{basename: sha256_lower}`` for every archive referenced in an index document."""
    out: Dict[str, str] = {}

    def _walk(sec: Any) -> None:
        if not isinstance(sec, Mapping):
            return
        fn = sec.get("filename")
        sha = sec.get("sha256")
        if (
            isinstance(fn, str)
            and fn
            and "/" not in fn
            and "\\" not in fn
            and fn not in (".", "..")
            and isinstance(sha, str)
            and _HEX64_RE.match(sha.strip())
        ):
            out[fn] = sha.strip().lower()
        for v in sec.values():
            if isinstance(v, Mapping):
                _walk(v)

    for sec_k in ("engine", "core", "packs", "modules", "app"):
        _walk(idoc.get(sec_k))
    return out


def verify_platform_index_files(target_dir: Path, doc: Mapping[str, Any]) -> Dict[str, str]:
    """Check the signed opt-in to platform aliases before treating either file as packer-owned."""
    meta = doc.get("metadata")
    if not isinstance(meta, Mapping) or meta.get("platform_index") is not True:
        return {}
    name = f"index-{validate_platform(doc.get('platform'))}.json"
    expected = {name: render_index_json(doc), name + ".sig": (str(doc["signature"]) + "\n").encode("ascii")}
    for filename, data in expected.items():
        path = target_dir / filename
        if path.is_symlink() or not path.is_file() or path.stat().st_size != len(data) or path.read_bytes() != data:
            raise ReleasePackError(f"missing or mismatched platform index artifact: {filename}")
    return {filename: sha256_bytes(data) for filename, data in expected.items()}


def _verify_index_pair_in_dir(target_dir: Path) -> Tuple[Dict[str, Any], bytes, bytes, Dict[str, str]]:
    """Cryptographically verify ``index.json`` + ``index.json.sig`` inside ``target_dir`` (N13).

    Returns ``(decoded_doc, raw_index_bytes, raw_sig_bytes, file_sha256_map)``.
    """
    idx_p = target_dir / "index.json"
    sig_p = target_dir / "index.json.sig"
    if idx_p.is_symlink() or not idx_p.is_file() or sig_p.is_symlink() or not sig_p.is_file():
        raise ReleasePackError(f"missing or symlinked index.json / index.json.sig in {target_dir}")
    try:
        raw_idx = idx_p.read_bytes()
        raw_sig = sig_p.read_bytes()
        idoc = cr.strict_json_loads(raw_idx.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ReleasePackError(f"unreadable or invalid index.json in {target_dir}: {exc}") from exc
    if not isinstance(idoc, dict) or idoc.get("schema") not in ri.SUPPORTED_INDEX_SCHEMAS:
        raise ReleasePackError(f"unsupported index schema in {target_dir}")
    if raw_idx != render_index_json(idoc):
        raise ReleasePackError(f"index.json in {target_dir} is not canonical rendered JSON")
    sig_hex = str(idoc.get("signature") or "").strip().lower()
    pub_hex = str(idoc.get("public_key") or "").strip().lower()
    try:
        sig_file_hex = raw_sig.decode("ascii").strip().lower()
    except UnicodeDecodeError as exc:
        raise ReleasePackError(f"index.json.sig in {target_dir} is not ASCII") from exc
    if not _HEX128_RE.match(sig_hex) or sig_file_hex != sig_hex or not _HEX64_RE.match(pub_hex):
        raise ReleasePackError(f"index.json signature/public_key mismatch in {target_dir}")
    try:
        if not ed25519_verify(bytes.fromhex(pub_hex), canonical_unsigned_bytes(idoc), bytes.fromhex(sig_hex)):
            raise ReleasePackError("Ed25519 signature invalid")
    except ReleasePackError:
        raise
    except Exception as exc:
        raise ReleasePackError(f"Ed25519 signature verification failed in {target_dir}: {exc}") from exc
    archive_hashes = _collect_indexed_archive_hashes(idoc)
    if not archive_hashes:
        raise ReleasePackError(f"verified index.json in {target_dir} lists no archives")
    file_hashes = dict(archive_hashes)
    file_hashes["index.json"] = sha256_bytes(raw_idx)
    file_hashes["index.json.sig"] = sha256_bytes(raw_sig)
    file_hashes.update(verify_platform_index_files(target_dir, idoc))
    return idoc, raw_idx, raw_sig, file_hashes


def _verify_unchanged_generation_dir_files(gen_dir: Path) -> Optional[Dict[str, str]]:
    """Verify ``gen_dir`` is a 100% unchanged packer generation and return exact ``{child_name: sha256}`` (N13)."""
    if gen_dir.is_symlink() or not gen_dir.is_dir():
        return None
    marker_p = gen_dir / _STAGE_OWNERSHIP_MARKER
    if marker_p.is_symlink() or not marker_p.is_file():
        return None
    try:
        marker_raw = marker_p.read_bytes()
        mdoc = cr.strict_json_loads(marker_raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if (
        not isinstance(mdoc, dict)
        or mdoc.get("packer") != "maya_core_release_pack"
        or mdoc.get("generation_dir") != f"{_STAGE_GENERATIONS_DIR}/{gen_dir.name}"
        or not isinstance(mdoc.get("files"), dict)
    ):
        return None
    try:
        _idoc, _raw_idx, _raw_sig, verified_hashes = _verify_index_pair_in_dir(gen_dir)
    except ReleasePackError:
        return None
    marker_files = mdoc["files"]
    if set(marker_files.keys()) != set(verified_hashes.keys()):
        return None
    for fn, exp_sha in verified_hashes.items():
        if str(marker_files.get(fn) or "").strip().lower() != exp_sha:
            return None
    expected_entries = set(verified_hashes.keys()) | {_STAGE_OWNERSHIP_MARKER}
    try:
        children = list(gen_dir.iterdir())
    except OSError:
        return None
    actual_names: set[str] = set()
    for child in children:
        if child.is_symlink() or not child.is_file():
            return None
        actual_names.add(child.name)
    if actual_names != expected_entries:
        return None
    for fn, exp_sha in verified_hashes.items():
        try:
            got_sha, _ = sha256_file(gen_dir / fn)
        except OSError:
            return None
        if got_sha != exp_sha:
            return None
    out_map = dict(verified_hashes)
    out_map[_STAGE_OWNERSHIP_MARKER] = sha256_bytes(marker_raw)
    return out_map


def _is_verified_unchanged_generation_dir(gen_dir: Path) -> bool:
    """Return True ONLY when ``gen_dir`` is a positively identified, 100% unchanged packer generation (N13)."""
    return _verify_unchanged_generation_dir_files(gen_dir) is not None


@dataclass(frozen=True)
class _VerifiedPriorStage:
    active_gen_dir: Optional[Path]
    active_gen_name: Optional[str]
    file_hashes: Dict[str, str]
    owned_names: frozenset[str]
    pointer_existed: bool = False
    top_marker_sha: Optional[str] = None
    interrupted_snap_tmps: Tuple[Tuple[Path, Dict[str, str]], ...] = ()


def _verify_interrupted_snap_dir_files(snap_dir: Path, prior_id: str, flat_hashes: Mapping[str, str]) -> Optional[Dict[str, str]]:
    """Return exact ``{child_name: sha256}`` ONLY when ``snap_dir`` is a matching interrupted flat-stage snap temp (N13 / I01)."""
    if snap_dir.is_symlink() or not snap_dir.is_dir():
        return None
    if not snap_dir.name.startswith(f".gen-{prior_id}.snap-"):
        return None
    try:
        children = list(snap_dir.iterdir())
    except OSError:
        return None
    allowed_names = set(flat_hashes.keys()) | {_STAGE_OWNERSHIP_MARKER}
    verified_map: Dict[str, str] = {}
    for child in children:
        if child.is_symlink() or not child.is_file():
            return None
        if child.name not in allowed_names:
            return None
        if child.name == _STAGE_OWNERSHIP_MARKER:
            try:
                m_raw = child.read_bytes()
                mdoc = cr.strict_json_loads(m_raw.decode("utf-8"))
            except (OSError, UnicodeDecodeError, ValueError):
                return None
            if not isinstance(mdoc, dict) or mdoc.get("packer") != "maya_core_release_pack":
                return None
            verified_map[child.name] = sha256_bytes(m_raw)
        else:
            try:
                got_sha, _ = sha256_file(child)
            except OSError:
                return None
            if got_sha != flat_hashes[child.name]:
                return None
            verified_map[child.name] = got_sha
    return verified_map


def _inspect_verified_packer_stage(out_dir: Path) -> Optional[_VerifiedPriorStage]:
    """Positively verify ``out_dir`` belongs to a prior packer output and extract exact signed file hashes (N13 / I01).

    Returns ``None`` on unmanaged or ambiguous directories so ``--allow-replace`` fails closed.
    Allows verified retry recovery ONLY when an interrupted flat-stage conversion left a verified
    snapshot (matching the exact flat stage index) and/or matching temp snapshot directory under
    ``.generations/`` without ``.current-generation``; rejects all ambiguous ``.generations/`` trees.
    """
    if out_dir.is_symlink() or not out_dir.is_dir():
        return None
    gens_root = out_dir / _STAGE_GENERATIONS_DIR
    if gens_root.is_symlink() or (gens_root.exists() and not gens_root.is_dir()):
        return None
    cur_ref_p = out_dir / _STAGE_CURRENT_GEN_FILE
    if cur_ref_p.is_symlink():
        return None

    active_gen_dir: Optional[Path] = None
    active_gen_name: Optional[str] = None
    interrupted_tmps: List[Tuple[Path, Dict[str, str]]] = []
    pointer_existed = cur_ref_p.exists()
    if pointer_existed:
        if not cur_ref_p.is_file():
            return None
        try:
            active_gen_dir = resolve_stage_generation_dir(out_dir)
            ref_doc = cr.strict_json_loads(cur_ref_p.read_bytes().decode("utf-8"))
            _idoc, raw_idx, raw_sig, file_hashes = _verify_index_pair_in_dir(active_gen_dir)
        except (ReleasePackError, OSError, UnicodeDecodeError, ValueError):
            return None
        active_gen_name = active_gen_dir.name
        exp_ref_idx = ref_doc.get("index_sha256")
        if exp_ref_idx is not None and str(exp_ref_idx).strip().lower() != sha256_bytes(raw_idx):
            return None
        exp_ref_sig = ref_doc.get("sig_sha256")
        if exp_ref_sig is not None and str(exp_ref_sig).strip().lower() != sha256_bytes(raw_sig):
            return None
        # Confirm every indexed archive exists unchanged in active_gen_dir!
        for fn, exp_sha in file_hashes.items():
            fp = active_gen_dir / fn
            if fp.is_symlink() or not fp.is_file():
                return None
            try:
                got_sha, _ = sha256_file(fp)
            except OSError:
                return None
            if got_sha != exp_sha:
                return None
    else:
        try:
            _idoc, _raw_idx, _raw_sig, file_hashes = _verify_index_pair_in_dir(out_dir)
        except ReleasePackError:
            return None
        # Confirm every indexed archive present in this flat stage matches its signed SHA-256 (and at least one archive exists).
        verified_archive_count = 0
        for fn, exp_sha in file_hashes.items():
            if fn in ("index.json", "index.json.sig"):
                continue
            fp = out_dir / fn
            if fp.is_symlink() or not fp.is_file():
                return None
            try:
                got_sha, _ = sha256_file(fp)
            except OSError:
                return None
            if got_sha != exp_sha:
                return None
            verified_archive_count += 1
        if verified_archive_count == 0:
            return None

        # I01: If .generations/ exists without .current-generation, allow retry recovery ONLY when EVERY entry
        # inside .generations/ is a verified snapshot of THIS exact flat stage or a matching interrupted snap temp!
        # Refuse ALL ambiguous directories (e.g. multiple generations, mismatched indices, notes/, unknown files).
        if gens_root.exists():
            flat_idx_sha = file_hashes["index.json"]
            prior_id = flat_idx_sha[:16]
            try:
                gen_children = sorted(gens_root.iterdir())
            except OSError:
                return None
            matched_snaps: List[Path] = []
            for child in gen_children:
                if child.name == _STAGE_LEASES_DIR and child.is_dir() and not child.is_symlink():
                    continue
                if child.is_symlink() or not child.is_dir():
                    return None
                vfiles = _verify_unchanged_generation_dir_files(child)
                if vfiles is not None and vfiles.get("index.json") == flat_idx_sha:
                    matched_snaps.append(child)
                    continue
                snap_files = _verify_interrupted_snap_dir_files(child, prior_id, file_hashes)
                if snap_files is not None:
                    interrupted_tmps.append((child, snap_files))
                    continue
                # Unexplained or non-matching directory inside .generations/ -> ambiguous, FAIL CLOSED!
                return None
            if len(matched_snaps) > 1:
                return None
            if len(matched_snaps) == 1:
                active_gen_dir = matched_snaps[0]
                active_gen_name = matched_snaps[0].name

    top_marker_sha: Optional[str] = None
    marker_p = out_dir / _STAGE_OWNERSHIP_MARKER
    if marker_p.is_symlink():
        return None
    if marker_p.exists():
        if not marker_p.is_file():
            return None
        try:
            m_raw = marker_p.read_bytes()
            mdoc = cr.strict_json_loads(m_raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            return None
        if not isinstance(mdoc, dict) or mdoc.get("packer") != "maya_core_release_pack":
            return None
        top_marker_sha = sha256_bytes(m_raw)

    owned_names = frozenset(file_hashes.keys()) | {_STAGE_OWNERSHIP_MARKER, _STAGE_CURRENT_GEN_FILE}
    return _VerifiedPriorStage(
        active_gen_dir=active_gen_dir,
        active_gen_name=active_gen_name,
        file_hashes=file_hashes,
        owned_names=owned_names,
        pointer_existed=pointer_existed,
        top_marker_sha=top_marker_sha,
        interrupted_snap_tmps=tuple(interrupted_tmps),
    )


def migrate_stage_layout(stage_dir: Path) -> Path:
    """Explicitly migrate a verified legacy flat stage or broken Round-9 fresh stage pointer to immutable ``.generations/`` (I01).

    Refuses unexplained missing generations whose recorded ``index_sha256``/``sig_sha256`` disagree
    with verified top-level files, refuses unverified or tampered stages, and waits on the exclusive
    flat-stage reader lease (``.flat-read.lock``) before installing ``.current-generation`` on a flat stage.
    """
    from maya_app.install.manager import (
        _exclusive_install_lock,
        _fsync_dir as _mgr_fsync_dir,
        _fsync_tree as _mgr_fsync_tree,
        atomic_write_bytes,
    )

    out_dir = Path(stage_dir)
    if out_dir.is_symlink() or not out_dir.is_dir():
        raise ReleasePackError(f"cannot migrate missing or symlinked staging directory: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    pub_lock_path = out_dir.parent / f".{out_dir.name}.publish.lock"

    with _exclusive_install_lock(pub_lock_path):
        ref_p = out_dir / _STAGE_CURRENT_GEN_FILE
        if ref_p.is_symlink():
            raise ReleasePackError(f"refusing migration on symlinked {_STAGE_CURRENT_GEN_FILE} in {out_dir}")
        gens_root = out_dir / _STAGE_GENERATIONS_DIR
        if gens_root.is_symlink() or (gens_root.exists() and not gens_root.is_dir()):
            raise ReleasePackError(f"refusing migration on ambiguous {_STAGE_GENERATIONS_DIR} in {out_dir}")

        # If pointer already resolves cleanly to an existing verified generation, ensure lease lock & return it.
        pointer_initially_present = ref_p.exists()
        mig_flat_lock_fd: Optional[int] = None
        if not pointer_initially_present:
            # I01: Acquire blocking exclusive .flat-read.lock so explicit migration WAITS for all active
            # flat create_bundle/verify readers before installing .current-generation!
            flat_lock_p = out_dir.parent / f".{out_dir.name}.flat-read.lock"
            mig_flat_lock_fd, _ = _open_lease_fd_at_path(
                flat_lock_p,
                exclusive=True,
                nonblocking=False,
                chmod_parent_dir=False,
            )
            if mig_flat_lock_fd is None or mig_flat_lock_fd < 0:
                raise ReleasePackError(f"failed acquiring exclusive flat-stage reader lease for migration of {out_dir}")

        try:
            if (not pointer_initially_present) and (ref_p.exists() or ref_p.is_symlink()):
                raise ReleasePackError(
                    f"refusing to replace intervening {_STAGE_CURRENT_GEN_FILE} occupant that appeared before migration lease on {out_dir}"
                )
            if pointer_initially_present:
                if not ref_p.is_file():
                    raise ReleasePackError(f"refusing migration on non-file {_STAGE_CURRENT_GEN_FILE} in {out_dir}")
                try:
                    existing_gen = resolve_stage_generation_dir(out_dir)
                    _verify_index_pair_in_dir(existing_gen)
                    _provision_generation_lease_lock(gens_root, existing_gen.name)
                    return existing_gen
                except ReleasePackError:
                    pass
                # Verify this is either a genuine Round-9 two-field pointer (paired with top-level marker)
                # OR a modern schema-2 pointer whose recorded digests match the verified top-level files!
                try:
                    ref_doc = cr.strict_json_loads(ref_p.read_bytes().decode("utf-8"))
                except (OSError, UnicodeDecodeError, ValueError) as exc:
                    raise ReleasePackError(f"cannot migrate malformed {_STAGE_CURRENT_GEN_FILE}: {exc}") from exc
                if not isinstance(ref_doc, dict):
                    raise ReleasePackError(f"cannot migrate non-object {_STAGE_CURRENT_GEN_FILE} in {out_dir}")
                rel_dir = ref_doc.get("dir")
                ref_gen_id = ref_doc.get("generation_id")
                prefix = f"{_STAGE_GENERATIONS_DIR}/"
                if (
                    not isinstance(rel_dir, str)
                    or not rel_dir.startswith(prefix)
                    or not isinstance(ref_gen_id, str)
                    or not ref_gen_id.strip()
                ):
                    raise ReleasePackError(f"cannot migrate invalid generation dir/id in {_STAGE_CURRENT_GEN_FILE}")
                target_gen_name = rel_dir[len(prefix):]
                if "/" in target_gen_name or "\\" in target_gen_name or not _SAFE_GEN_DIR_RE.match(target_gen_name):
                    raise ReleasePackError(f"cannot migrate unsafe generation name {target_gen_name!r}")

                # Cryptographically verify top-level files first!
                _idoc, raw_idx, raw_sig, file_hashes = _verify_index_pair_in_dir(out_dir)
                top_idx_sha = sha256_bytes(raw_idx)
                top_sig_sha = sha256_bytes(raw_sig)
                expected_gen_id = top_idx_sha[:16]

                is_round9_two_field = set(ref_doc.keys()) == {"generation_id", "dir"}
                if is_round9_two_field:
                    # Genuine Round 9 layout (9089521a7): pointer has ONLY {generation_id, dir}, paired with separate
                    # top-level .maya-release-stage.json carrying packer="maya_core_release_pack", generation_id, owned_files!
                    if ref_gen_id != expected_gen_id or target_gen_name != f"gen-{expected_gen_id}":
                        raise ReleasePackError(
                            f"refusing migration for unexplained missing generation {rel_dir!r}: "
                            f"Round 9 pointer generation_id/dir disagrees with verified top-level index {expected_gen_id!r}"
                        )
                    top_marker_p = out_dir / _STAGE_OWNERSHIP_MARKER
                    if top_marker_p.is_symlink() or not top_marker_p.is_file():
                        raise ReleasePackError(
                            f"refusing Round 9 migration: missing or symlinked {_STAGE_OWNERSHIP_MARKER} in {out_dir}"
                        )
                    try:
                        top_mdoc = cr.strict_json_loads(top_marker_p.read_bytes().decode("utf-8"))
                    except (OSError, UnicodeDecodeError, ValueError) as exc:
                        raise ReleasePackError(f"cannot migrate malformed {_STAGE_OWNERSHIP_MARKER}: {exc}") from exc
                    if (
                        not isinstance(top_mdoc, dict)
                        or top_mdoc.get("packer") != "maya_core_release_pack"
                        or top_mdoc.get("generation_id") != expected_gen_id
                        or not isinstance(top_mdoc.get("owned_files"), list)
                        or not set(file_hashes.keys()).issubset({str(x) for x in top_mdoc["owned_files"]})
                    ):
                        raise ReleasePackError(
                            f"refusing Round 9 migration for {rel_dir!r}: top-level {_STAGE_OWNERSHIP_MARKER} "
                            "does not verify packer ownership and generation identity"
                        )
                    if gens_root.exists():
                        for gchild in sorted(gens_root.iterdir()):
                            if gchild.name == _STAGE_LEASES_DIR and gchild.is_dir() and not gchild.is_symlink():
                                continue
                            if gchild.is_dir() and not gchild.is_symlink() and gchild.name.startswith(f".{target_gen_name}.mig-"):
                                continue
                            raise ReleasePackError(
                                f"refusing Round 9 migration: unexpected entry {gchild.name!r} inside {_STAGE_GENERATIONS_DIR}"
                            )
                else:
                    if ref_doc.get("packer") != "maya_core_release_pack":
                        raise ReleasePackError(f"cannot migrate unowned {_STAGE_CURRENT_GEN_FILE} in {out_dir}")
                    rec_idx_sha = str(ref_doc.get("index_sha256") or "").strip().lower()
                    rec_sig_sha = str(ref_doc.get("sig_sha256") or "").strip().lower()
                    if not _HEX64_RE.match(rec_idx_sha) or rec_idx_sha != top_idx_sha:
                        raise ReleasePackError(
                            f"refusing migration for unexplained missing generation {rel_dir!r}: "
                            f"recorded index_sha256 {rec_idx_sha!r} does not match verified top-level index {top_idx_sha!r}"
                        )
                    if rec_sig_sha and rec_sig_sha != top_sig_sha:
                        raise ReleasePackError(
                            f"refusing migration for unexplained missing generation {rel_dir!r}: "
                            f"recorded sig_sha256 {rec_sig_sha!r} does not match verified top-level sig {top_sig_sha!r}"
                        )
            else:
                _idoc, raw_idx, raw_sig, file_hashes = _verify_index_pair_in_dir(out_dir)
                top_idx_sha = sha256_bytes(raw_idx)
                top_sig_sha = sha256_bytes(raw_sig)
                target_gen_name = f"gen-{top_idx_sha[:16]}"

            # Verify every indexed archive exists unchanged at top level before materializing the generation snapshot!
            for fn, exp_sha in file_hashes.items():
                fp = out_dir / fn
                if fp.is_symlink() or not fp.is_file():
                    raise ReleasePackError(f"cannot migrate {out_dir}: missing or symlinked archive {fn!r}")
                got_sha, _ = sha256_file(fp)
                if got_sha != exp_sha:
                    raise ReleasePackError(f"cannot migrate {out_dir}: archive {fn!r} SHA-256 mismatch")

            gens_root.mkdir(parents=True, exist_ok=True)
            target_gen_dir = gens_root / target_gen_name
            gen_id = top_idx_sha[:16]
            gen_rel = f"{_STAGE_GENERATIONS_DIR}/{target_gen_name}"
            owned_set = sorted(set(file_hashes.keys()) | {_STAGE_OWNERSHIP_MARKER, _STAGE_CURRENT_GEN_FILE})
            marker_doc = {
                "schema": 2,
                "packer": "maya_core_release_pack",
                "generation_id": gen_id,
                "generation_dir": gen_rel,
                "files": dict(file_hashes),
                "owned_files": owned_set,
            }
            cur_doc = {
                "schema": 2,
                "packer": "maya_core_release_pack",
                "generation_id": gen_id,
                "dir": gen_rel,
                "index_sha256": top_idx_sha,
                "sig_sha256": top_sig_sha,
                "files": dict(file_hashes),
            }
            marker_bytes = (json.dumps(marker_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
            cur_bytes = (json.dumps(cur_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")

            need_materialize = True
            if target_gen_dir.exists():
                # I01: On retry after a crash right before writing .current-generation, reuse the verified
                # target_gen_dir ONLY if its index matches top_idx_sha, AND still write .current-generation below!
                existing_verified = _verify_unchanged_generation_dir_files(target_gen_dir)
                if existing_verified is not None and existing_verified.get("index.json") == top_idx_sha:
                    need_materialize = False
                else:
                    raise ReleasePackError(
                        f"cannot migrate {out_dir}: target generation path {target_gen_dir} already exists and is invalid"
                    )

            if need_materialize:
                snap_tmp = gens_root / f".{target_gen_name}.mig-{secrets.token_hex(6)}"
                snap_tmp.mkdir(parents=True, exist_ok=False)
                try:
                    for fn in sorted(file_hashes.keys()):
                        shutil.copy2(out_dir / fn, snap_tmp / fn)
                    (snap_tmp / _STAGE_OWNERSHIP_MARKER).write_bytes(marker_bytes)
                    _mgr_fsync_tree(snap_tmp)
                    os.rename(snap_tmp, target_gen_dir)
                    _mgr_fsync_dir(gens_root)
                finally:
                    if snap_tmp.exists():
                        for child in sorted(snap_tmp.iterdir()):
                            if child.is_file() or child.is_symlink():
                                try:
                                    child.unlink()
                                except OSError:
                                    pass
                        try:
                            snap_tmp.rmdir()
                        except OSError:
                            pass

            # Always provision readable lease lock AND durably establish/upgrade .current-generation!
            _provision_generation_lease_lock(gens_root, target_gen_name)
            _mgr_fsync_dir(gens_root / _STAGE_LEASES_DIR)
            if pointer_initially_present:
                atomic_write_bytes(out_dir / _STAGE_CURRENT_GEN_FILE, cur_bytes)
            else:
                try:
                    _write_file_no_replace_durable(out_dir / _STAGE_CURRENT_GEN_FILE, cur_bytes)
                except FileExistsError as exc:
                    raise ReleasePackError(
                        f"refusing to replace intervening {_STAGE_CURRENT_GEN_FILE} occupant during migration of {out_dir}"
                    ) from exc
            if not (out_dir / _STAGE_OWNERSHIP_MARKER).exists():
                try:
                    _write_file_no_replace_durable(out_dir / _STAGE_OWNERSHIP_MARKER, marker_bytes)
                except FileExistsError:
                    pass
            _mgr_fsync_dir(out_dir)
            return target_gen_dir
        finally:
            if mig_flat_lock_fd is not None and mig_flat_lock_fd >= 0:
                _unlock_and_close_lease_fd(mig_flat_lock_fd)


def _extract_verified_packer_owned_names(out_dir: Path) -> Optional[set[str]]:
    """Backwards-compatible helper returning verified packer-owned basenames or ``None`` (N13)."""
    info = _inspect_verified_packer_stage(out_dir)
    if info is None:
        return None
    return set(info.owned_names)


def _stage_link_or_copy_exclusive(
    src: Path,
    dst_dir: Path,
    dst_name: str,
    *,
    allow_hardlink: bool = True,
) -> Path:
    """Create an exclusive sibling staging file in ``dst_dir`` via hard-link or O_CREAT|O_EXCL copy (N13)."""
    import errno as _errno

    for _ in range(64):
        tmp_p = dst_dir / f".{dst_name}.pub-{secrets.token_hex(8)}.tmp"
        if allow_hardlink:
            try:
                os.link(src, tmp_p)
                return tmp_p
            except OSError as exc:
                if getattr(exc, "errno", None) == _errno.EEXIST:
                    continue
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            fd = os.open(str(tmp_p), flags, 0o644)
        except FileExistsError:
            continue
        try:
            with os.fdopen(fd, "wb", closefd=True) as dfh:
                fd = -1
                with src.open("rb") as sfh:
                    shutil.copyfileobj(sfh, dfh, 1024 * 1024)
                dfh.flush()
                os.fsync(dfh.fileno())
            return tmp_p
        except BaseException:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                tmp_p.unlink()
            except OSError:
                pass
            raise
    raise ReleasePackError(f"failed to allocate exclusive staging sibling for {dst_name} in {dst_dir}")


def _validate_out_dir_no_input_overlap(
    out_dir: Path,
    *,
    input_paths: Sequence[Path],
    repo_root: Path,
) -> None:
    """Reject any overlap between destination directory and input files/directories (N13)."""
    if out_dir.is_symlink():
        raise ReleasePackError(f"staging output directory cannot be a symlink: {out_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise ReleasePackError(f"staging output path exists and is not a directory: {out_dir}")
    out_res = out_dir.resolve()
    repo_res = repo_root.resolve()
    if out_res == repo_res or out_res in repo_res.parents:
        raise ReleasePackError(f"staging output directory {out_dir} overlaps repository root {repo_root}")
    for raw_inp in input_paths:
        inp_p = Path(raw_inp)
        inp_res = inp_p.resolve()
        if out_res == inp_res or out_res in inp_res.parents or inp_res in out_res.parents:
            raise ReleasePackError(
                f"staging output directory {out_dir} overlaps input path {inp_p}; choose an isolated output directory"
            )


def _publish_staged_generation(
    *,
    tmp_stage: Path,
    out_dir: Path,
    owned_filenames: Sequence[str],
    allow_replace: bool,
) -> None:
    """Atomically publish a verified immutable generation with strict ownership and ONE reference switch (N13 / I01).

    - Fresh destination (absent or empty): creates ``.generations/gen-<id>/`` inside ``tmp_stage`` with all
      generation files, writes matching ``.current-generation`` and ``.maya-release-stage.json``, fsyncs the
      entire tree, and publishes with ONE atomic directory rename + parent fsync.
    - Populated destination: REFUSED by default (``allow_replace=False``).
    - Populated destination with ``allow_replace=True``: cryptographically verifies prior packer ownership,
      refuses ambiguous ``.generations/`` layouts, stages the complete immutable generation under
      ``out_dir/.generations/<gen_dir_name>/`` WITHOUT touching any live archive/index/sig before the switch,
      switches ONE durable reference (``.current-generation``) with ``on_replaced`` marking ``switched=True``
      BEFORE parent fsync, updates top-level convenience files strictly via exclusive temp names AFTER the
      switch, keeps the immediate prior generation intact for concurrent readers, and retires ONLY positively
      identified, hash-verified unchanged packer outputs (NEVER touching unexpected occupants such as
      ``.generations/notes/`` or modified stale files!).
    """
    from maya_app.install.manager import (
        _exclusive_install_lock,
        _fsync_dir as _mgr_fsync_dir,
        _fsync_tree as _mgr_fsync_tree,
        atomic_write_bytes,
    )

    idx_file_tmp = tmp_stage / "index.json"
    sig_file_tmp = tmp_stage / "index.json.sig"
    idx_bytes = idx_file_tmp.read_bytes()
    sig_bytes = sig_file_tmp.read_bytes()
    idx_sha = sha256_bytes(idx_bytes)
    sig_sha = sha256_bytes(sig_bytes)
    gen_id = idx_sha[:16]

    payload_files = sorted(
        set(owned_filenames) - {"index.json", "index.json.sig", _STAGE_OWNERSHIP_MARKER, _STAGE_CURRENT_GEN_FILE}
    )
    all_gen_files = sorted(set(payload_files) | {"index.json", "index.json.sig"})
    new_file_hashes: Dict[str, str] = {}
    for fn in all_gen_files:
        new_file_hashes[fn] = sha256_file(tmp_stage / fn)[0]

    new_owned_set = sorted(set(all_gen_files) | {_STAGE_OWNERSHIP_MARKER, _STAGE_CURRENT_GEN_FILE})

    def _build_metadata_bytes(gen_dir_name: str) -> Tuple[bytes, bytes]:
        gen_rel = f"{_STAGE_GENERATIONS_DIR}/{gen_dir_name}"
        marker_doc = {
            "schema": 2,
            "packer": "maya_core_release_pack",
            "generation_id": gen_id,
            "generation_dir": gen_rel,
            "files": new_file_hashes,
            "owned_files": new_owned_set,
        }
        cur_doc = {
            "schema": 2,
            "packer": "maya_core_release_pack",
            "generation_id": gen_id,
            "dir": gen_rel,
            "index_sha256": idx_sha,
            "sig_sha256": sig_sha,
            "files": new_file_hashes,
        }
        m_bytes = (json.dumps(marker_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
        c_bytes = (json.dumps(cur_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
        return m_bytes, c_bytes

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    pub_lock_path = out_dir.parent / f".{out_dir.name}.publish.lock"

    with _exclusive_install_lock(pub_lock_path):
        if out_dir.is_symlink():
            raise ReleasePackError(f"staging output directory cannot be a symlink: {out_dir}")
        is_populated = out_dir.exists() and any(out_dir.iterdir())
        if not is_populated:
            # Fresh destination: create matching .generations/gen-<id>/ inside tmp_stage BEFORE single atomic rename!
            # Copy (never hard-link) into fresh_gen_dir so in-place edits at top level can NEVER corrupt the immutable generation!
            gen_dir_name = f"gen-{gen_id}"
            marker_bytes, current_gen_bytes = _build_metadata_bytes(gen_dir_name)
            fresh_gen_dir = tmp_stage / _STAGE_GENERATIONS_DIR / gen_dir_name
            fresh_gen_dir.mkdir(parents=True, exist_ok=False)
            for fn in all_gen_files:
                src_p = tmp_stage / fn
                dst_p = fresh_gen_dir / fn
                shutil.copy2(src_p, dst_p)
            (fresh_gen_dir / _STAGE_OWNERSHIP_MARKER).write_bytes(marker_bytes)
            _provision_generation_lease_lock(tmp_stage / _STAGE_GENERATIONS_DIR, gen_dir_name)
            (tmp_stage / _STAGE_OWNERSHIP_MARKER).write_bytes(marker_bytes)
            (tmp_stage / _STAGE_CURRENT_GEN_FILE).write_bytes(current_gen_bytes)
            _mgr_fsync_tree(tmp_stage)

            if out_dir.exists():
                if os.name == "nt":
                    out_dir.rmdir()
            os.rename(tmp_stage, out_dir)
            try:
                _mgr_fsync_dir(out_dir.parent)
            except OSError as exc:
                raise ReleasePackError(
                    f"UNCERTAIN_PUBLISH_STATE: fresh stage published at {out_dir} (gen={gen_dir_name}) "
                    f"but parent directory sync failed: {exc}"
                ) from exc
            return

        # Populated destination!
        if not allow_replace:
            raise ReleasePackError(
                f"destination directory {out_dir} is already populated; "
                "use a fresh destination or pass --allow-replace for a verified packer-owned stage"
            )
        prior_info = _inspect_verified_packer_stage(out_dir)
        if prior_info is None:
            raise ReleasePackError(
                f"refusing --allow-replace on unmanaged or ambiguous destination directory {out_dir}: "
                "no verified packer generation or matching signed index found"
            )

        # Verify no unowned or externally-modified top-level occupant collides with our target filenames BEFORE touching anything!
        # Record exact initial top-level presence & verified prior hashes (None = absent at initial scan, N13).
        initial_top_expected: Dict[str, Optional[str]] = {}
        for fn in all_gen_files:
            dst_f = out_dir / fn
            if dst_f.is_symlink():
                raise ReleasePackError(f"refusing to replace symlinked file {dst_f} during --allow-replace")
            if dst_f.exists():
                if not dst_f.is_file():
                    raise ReleasePackError(f"refusing to replace non-file {dst_f} during --allow-replace")
                if fn not in prior_info.file_hashes:
                    raise ReleasePackError(f"refusing to overwrite unowned file {dst_f} during --allow-replace")
                cur_sha, _ = sha256_file(dst_f)
                if cur_sha != prior_info.file_hashes[fn] and cur_sha != new_file_hashes[fn]:
                    raise ReleasePackError(
                        f"refusing to overwrite modified file {dst_f} during --allow-replace "
                        "(on-disk SHA-256 differs from verified prior output)"
                    )
                initial_top_expected[fn] = cur_sha
            else:
                initial_top_expected[fn] = None
        top_marker_p = out_dir / _STAGE_OWNERSHIP_MARKER
        if top_marker_p.exists():
            initial_top_expected[_STAGE_OWNERSHIP_MARKER] = prior_info.top_marker_sha
        else:
            initial_top_expected[_STAGE_OWNERSHIP_MARKER] = None

        gens_root = out_dir / _STAGE_GENERATIONS_DIR
        if gens_root.is_symlink() or (gens_root.exists() and not gens_root.is_dir()):
            raise ReleasePackError(f"ambiguous {_STAGE_GENERATIONS_DIR} entry in {out_dir}")

        # I01 / N13 / N26: Use pointer_existed recorded during inspection (NEVER silently switching away from
        # flat conversion if .current-generation appeared between inspection and here!).
        flat_lock_fd: Optional[int] = None
        is_flat_conversion = not prior_info.pointer_existed
        if is_flat_conversion:
            flat_lock_p = out_dir.parent / f".{out_dir.name}.flat-read.lock"
            flat_lock_fd, _ = _open_lease_fd_at_path(
                flat_lock_p,
                exclusive=True,
                nonblocking=True,
                chmod_parent_dir=False,
            )
            if flat_lock_fd is None:
                raise ReleasePackError(
                    f"refusing flat-stage conversion on {out_dir}: an active flat-stage reader holds a lease"
                )
        else:
            cur_ptr_now = out_dir / _STAGE_CURRENT_GEN_FILE
            if cur_ptr_now.is_symlink() or not cur_ptr_now.is_file():
                raise ReleasePackError(
                    f"refusing --allow-replace on {out_dir}: {_STAGE_CURRENT_GEN_FILE} disappeared or changed after inspection"
                )

        def _retire_generation_dir_verified(
            target_gen: Path,
            expected_hashes: Mapping[str, str],
            err_list: List[str],
            *,
            tag: str = "gundo",
        ) -> bool:
            """Retire ``target_gen`` ONLY under exclusive generation lease with per-file side-move + SHA-256 verification (N13)."""
            g_lease_fd = _open_generation_lease_fd(gens_root, target_gen.name, exclusive=True, nonblocking=True)
            if g_lease_fd is None:
                err_list.append(f"preserving {target_gen}: active reader holds generation lease")
                return False
            try:
                if target_gen.is_symlink() or not target_gen.is_dir():
                    err_list.append(f"preserving {target_gen}: missing or symlinked generation dir")
                    return False
                moved_pairs: List[Tuple[str, Path]] = []
                abort_retire = False
                abort_reason = ""

                def _restore_moved_pairs_reverse() -> List[str]:
                    remaining: List[str] = []
                    for orig_cfn, rmp in reversed(moved_pairs):
                        dst_orig = target_gen / orig_cfn
                        try:
                            rmp_exists = rmp.exists() and not rmp.is_symlink()
                        except OSError as sexc:
                            remaining.append(str(rmp))
                            err_list.append(f"inspect moved file {rmp} for {dst_orig}: {sexc}")
                            continue
                        if rmp_exists:
                            try:
                                _restore_side_moved_no_replace(rmp, dst_orig, target_gen)
                            except OSError as rexc:
                                remaining.append(str(rmp))
                                err_list.append(f"restore {dst_orig} (retained at {rmp}): {rexc}")
                    try:
                        _mgr_fsync_dir(target_gen)
                    except OSError as fexc:
                        err_list.append(f"fsync {target_gen} after restore: {fexc}")
                    return remaining

                try:
                    for cfn, exp_csha in sorted(expected_hashes.items()):
                        cp = target_gen / cfn
                        if not (cp.exists() or cp.is_symlink()):
                            continue
                        if cp.is_symlink() or not cp.is_file():
                            abort_retire = True
                            abort_reason = f"symlink or non-file child {cp}"
                            break
                        rmp = _move_aside_exclusive(cp, tag)
                        moved_pairs.append((cfn, rmp))
                        got_csha, _ = sha256_file(rmp)
                        if got_csha != exp_csha:
                            abort_retire = True
                            abort_reason = f"edited child {cp} (digest {got_csha[:12]} != expected {exp_csha[:12]})"
                            break
                    if not abort_retire:
                        moved_top_names = {
                            (rmp.parent.name if rmp.parent != target_gen else rmp.name) for _, rmp in moved_pairs
                        }
                        for entry in target_gen.iterdir():
                            if entry.name not in moved_top_names:
                                abort_retire = True
                                abort_reason = f"unexpected entry {target_gen / entry.name}"
                                break
                except OSError as io_exc:
                    remaining_paths = _restore_moved_pairs_reverse()
                    rem_note = (
                        f"; unrecovered moved paths: {', '.join(remaining_paths)}"
                        if remaining_paths
                        else ""
                    )
                    err_list.append(
                        f"preserving {target_gen}: I/O error before deletion ({io_exc}){rem_note}"
                    )
                    return False
                if abort_retire:
                    remaining_paths = _restore_moved_pairs_reverse()
                    rem_note = (
                        f"; unrecovered moved paths: {', '.join(remaining_paths)}"
                        if remaining_paths
                        else ""
                    )
                    err_list.append(f"preserving {target_gen}: {abort_reason}{rem_note}")
                    return False
                for _orig_cfn, rmp in moved_pairs:
                    _cleanup_side_moved(rmp, target_gen, unlink_file=True)
                _mgr_fsync_dir(target_gen)
                try:
                    target_gen.rmdir()
                except OSError as rexc:
                    if getattr(rexc, "errno", None) in (_errno.ENOTEMPTY, _errno.EEXIST):
                        err_list.append(f"preserving non-empty {target_gen}: {rexc}")
                        return False
                    raise
                lock_p = gens_root / _STAGE_LEASES_DIR / f"{target_gen.name}.lock"
                try:
                    if lock_p.exists() and not lock_p.is_symlink():
                        lock_p.unlink()
                except OSError:
                    pass
                return True
            finally:
                _unlock_and_close_lease_fd(g_lease_fd)

        try:
            if is_flat_conversion:
                cur_ptr_now = out_dir / _STAGE_CURRENT_GEN_FILE
                if cur_ptr_now.exists() or cur_ptr_now.is_symlink():
                    raise ReleasePackError(
                        f"refusing to replace intervening {_STAGE_CURRENT_GEN_FILE} occupant that appeared after inspection of {out_dir}"
                    )

            gens_root.mkdir(parents=True, exist_ok=True)
            prior_gen_name = prior_info.active_gen_name
            created_prior_snap = False
            prior_snap_expected_hashes: Optional[Dict[str, str]] = None
            if prior_gen_name is None:
                prior_id = prior_info.file_hashes["index.json"][:16]
                snap_name = f"gen-{prior_id}"
                while (gens_root / snap_name).exists():
                    snap_name = f"gen-{prior_id}-p{secrets.token_hex(4)}"
                snap_tmp = gens_root / f".{snap_name}.snap-{secrets.token_hex(6)}"
                snap_tmp.mkdir(parents=True, exist_ok=False)
                try:
                    for pfn, _psha in prior_info.file_hashes.items():
                        psrc = out_dir / pfn
                        pdst = snap_tmp / pfn
                        shutil.copy2(psrc, pdst)
                    p_marker = {
                        "schema": 2,
                        "packer": "maya_core_release_pack",
                        "generation_id": prior_id,
                        "generation_dir": f"{_STAGE_GENERATIONS_DIR}/{snap_name}",
                        "files": dict(prior_info.file_hashes),
                        "owned_files": sorted(set(prior_info.file_hashes.keys()) | {_STAGE_OWNERSHIP_MARKER, _STAGE_CURRENT_GEN_FILE}),
                    }
                    p_marker_bytes = (json.dumps(p_marker, indent=2, sort_keys=True) + "\n").encode("utf-8")
                    (snap_tmp / _STAGE_OWNERSHIP_MARKER).write_bytes(p_marker_bytes)
                    _mgr_fsync_tree(snap_tmp)
                    os.rename(snap_tmp, gens_root / snap_name)
                    _mgr_fsync_dir(gens_root)
                    prior_gen_name = snap_name
                    created_prior_snap = True
                    prior_snap_expected_hashes = dict(prior_info.file_hashes)
                    prior_snap_expected_hashes[_STAGE_OWNERSHIP_MARKER] = sha256_bytes(p_marker_bytes)
                finally:
                    if snap_tmp.exists():
                        for sc in sorted(snap_tmp.iterdir()):
                            if sc.is_file() or sc.is_symlink():
                                try:
                                    sc.unlink()
                                except OSError:
                                    pass
                        try:
                            snap_tmp.rmdir()
                        except OSError:
                            pass

            if is_flat_conversion:
                assert prior_gen_name is not None
                _provision_generation_lease_lock(gens_root, prior_gen_name)
                _mgr_fsync_dir(gens_root / _STAGE_LEASES_DIR)
                prior_idx_sha = prior_info.file_hashes["index.json"]
                prior_sig_sha = prior_info.file_hashes["index.json.sig"]
                prior_cur_doc = {
                    "schema": 2,
                    "packer": "maya_core_release_pack",
                    "generation_id": prior_idx_sha[:16],
                    "dir": f"{_STAGE_GENERATIONS_DIR}/{prior_gen_name}",
                    "index_sha256": prior_idx_sha,
                    "sig_sha256": prior_sig_sha,
                    "files": dict(prior_info.file_hashes),
                }
                prior_cur_bytes = (json.dumps(prior_cur_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
                try:
                    _write_file_no_replace_durable(out_dir / _STAGE_CURRENT_GEN_FILE, prior_cur_bytes)
                except FileExistsError as exc:
                    undo_a_errs: List[str] = []
                    if created_prior_snap and prior_snap_expected_hashes is not None:
                        snap_dir_undo = gens_root / prior_gen_name
                        try:
                            _retire_generation_dir_verified(
                                snap_dir_undo,
                                prior_snap_expected_hashes,
                                undo_a_errs,
                                tag="gundoA",
                            )
                        except OSError as uexc:
                            undo_a_errs.append(f"cleanup {snap_dir_undo}: {uexc}")
                    extra_msg = f"; snapshot undo notes: {'; '.join(undo_a_errs)}" if undo_a_errs else ""
                    raise ReleasePackError(
                        f"refusing to replace intervening {_STAGE_CURRENT_GEN_FILE} occupant that appeared during flat-stage conversion of {out_dir}{extra_msg}"
                    ) from exc

            # Choose final immutable generation directory name BEFORE writing marker & .current-generation (I01)!
            gen_dir_name = f"gen-{gen_id}"
            while (gens_root / gen_dir_name).exists():
                gen_dir_name = f"gen-{gen_id}-r{secrets.token_hex(4)}"
            marker_bytes, current_gen_bytes = _build_metadata_bytes(gen_dir_name)
            (tmp_stage / _STAGE_OWNERSHIP_MARKER).write_bytes(marker_bytes)
            _mgr_fsync_tree(tmp_stage)

            _provision_generation_lease_lock(gens_root, gen_dir_name)
            _mgr_fsync_dir(gens_root / _STAGE_LEASES_DIR)

            gen_dir = gens_root / gen_dir_name
            os.rename(tmp_stage, gen_dir)
            _mgr_fsync_dir(gens_root)

            def _publish_top_level_file_checked(
                src_file: Path,
                dst_file: Path,
                *,
                expected_prior_sha: Optional[str],
                expected_new_sha: str,
            ) -> None:
                """Publish a top-level convenience file WITHOUT overwriting newly appeared or concurrently modified files (N13/I01)."""
                tmp_dst = _stage_link_or_copy_exclusive(src_file, out_dir, dst_file.name, allow_hardlink=False)
                disp_p: Optional[Path] = None
                published = False
                exchanged = False
                displaced_verified = False
                tmp_dst_safe_to_unlink = True
                try:
                    if expected_prior_sha is None:
                        # Absent at initial scan: publish strictly WITHOUT replacement!
                        try:
                            _publish_file_no_replace(tmp_dst, dst_file)
                            published = True
                        except FileExistsError as exc:
                            raise ReleasePackError(
                                f"refusing to overwrite newly created file {dst_file} that appeared during publish"
                            ) from exc
                        _mgr_fsync_dir(out_dir)
                        return

                    if dst_file.is_symlink():
                        raise ReleasePackError(f"refusing to replace symlinked file {dst_file} during publish")
                    if not dst_file.exists():
                        try:
                            _publish_file_no_replace(tmp_dst, dst_file)
                            published = True
                        except FileExistsError as exc:
                            raise ReleasePackError(
                                f"refusing to overwrite newly appeared file {dst_file} during publish"
                            ) from exc
                        _mgr_fsync_dir(out_dir)
                        return
                    if not dst_file.is_file():
                        raise ReleasePackError(f"refusing to replace non-file {dst_file} during publish")

                    use_exchange = sys.platform.startswith("linux")
                    if use_exchange:
                        tmp_dst_safe_to_unlink = False
                        try:
                            _exchange_files_linux(tmp_dst, dst_file)
                            exchanged = True
                            published = True
                        except FileNotFoundError:
                            tmp_dst_safe_to_unlink = True
                            # Target vanished right before swap: publish strictly without replacement!
                            try:
                                _publish_file_no_replace(tmp_dst, dst_file)
                                published = True
                            except FileExistsError as exc:
                                raise ReleasePackError(
                                    f"refusing to overwrite newly appeared file {dst_file} during publish"
                                ) from exc
                            _mgr_fsync_dir(out_dir)
                            return
                        except OSError as exc:
                            if getattr(exc, "errno", None) in (
                                _errno.ENOSYS,
                                _errno.EINVAL,
                                _errno.EOPNOTSUPP,
                                getattr(_errno, "ENOTSUP", _errno.EOPNOTSUPP),
                            ):
                                tmp_dst_safe_to_unlink = True
                                use_exchange = False
                            else:
                                raise

                    if exchanged:
                        # Exact displaced occupant is now at tmp_dst (zero ENOENT window for readers!).
                        # NEVER delete tmp_dst until ITS OWN bytes have been verified!
                        bad_reason: Optional[str] = None
                        if tmp_dst.is_symlink() or not tmp_dst.is_file():
                            bad_reason = "displaced entry is symlink or non-file"
                        else:
                            disp_sha, _ = sha256_file(tmp_dst)
                            if disp_sha != expected_prior_sha and disp_sha != expected_new_sha:
                                bad_reason = (
                                    f"moved digest {disp_sha[:12]} != expected {expected_prior_sha[:12]}"
                                )
                        if bad_reason is not None:
                            # Swap back ONLY if dst_file currently holds our newly published bytes, AND
                            # verify tmp_dst's OWN bytes AFTER swap-back before permitting tmp_dst unlink (N13)!
                            if dst_file.is_file() and not dst_file.is_symlink() and sha256_file(dst_file)[0] == expected_new_sha:
                                try:
                                    _exchange_files_linux(tmp_dst, dst_file)
                                    _mgr_fsync_dir(out_dir)
                                except OSError as rexc:
                                    raise ReleasePackError(
                                        f"refusing to overwrite concurrently modified file {dst_file} ({bad_reason}); "
                                        f"displaced copy preserved at {tmp_dst} (swap-back failed: {rexc})"
                                    ) from rexc
                                # Check what landed back at tmp_dst after swap-back!
                                if (
                                    tmp_dst.is_file()
                                    and not tmp_dst.is_symlink()
                                    and sha256_file(tmp_dst)[0] == expected_new_sha
                                ):
                                    exchanged = False
                                    published = False
                                    tmp_dst_safe_to_unlink = True
                                    raise ReleasePackError(
                                        f"refusing to overwrite concurrently modified file {dst_file} ({bad_reason}; edit restored)"
                                    )
                                # A second concurrent edit landed on dst_file before swap-back -> RETAIN tmp_dst!
                                tmp_dst_safe_to_unlink = False
                                raise ReleasePackError(
                                    f"refusing to overwrite concurrently modified file {dst_file} ({bad_reason}); "
                                    f"first edit restored and second concurrent edit preserved at {tmp_dst}"
                                )
                            tmp_dst_safe_to_unlink = False
                            raise ReleasePackError(
                                f"refusing to overwrite concurrently modified file {dst_file} ({bad_reason}); "
                                f"displaced copy preserved at {tmp_dst}"
                            )
                        displaced_verified = True
                        _mgr_fsync_dir(out_dir)
                        obs_sha, _ = sha256_file(dst_file)
                        if obs_sha != expected_new_sha:
                            tmp_dst_safe_to_unlink = False
                            raise ReleasePackError(
                                f"published file {dst_file} digest mismatch after publish (verified prior copy at {tmp_dst})"
                            )
                        tmp_dst_safe_to_unlink = True
                        tmp_dst.unlink()
                        exchanged = False
                        _mgr_fsync_dir(out_dir)
                        return

                    # Fallback path (non-Linux or filesystem without RENAME_EXCHANGE): single-step atomic side-move + no-replace!
                    disp_p = _move_aside_exclusive(dst_file, "disp")
                    disp_sha, _ = sha256_file(disp_p)
                    if disp_sha != expected_prior_sha and disp_sha != expected_new_sha:
                        try:
                            _restore_side_moved_no_replace(disp_p, dst_file, out_dir)
                            disp_p = None
                            _mgr_fsync_dir(out_dir)
                        except OSError as rexc:
                            raise ReleasePackError(
                                f"refusing to overwrite concurrently modified file {dst_file} "
                                f"(moved copy preserved at {disp_p}; restore failed: {rexc})"
                            ) from rexc
                        raise ReleasePackError(
                            f"refusing to overwrite concurrently modified file {dst_file} "
                            f"(moved digest {disp_sha[:12]} != expected {expected_prior_sha[:12]}; edit restored)"
                        )
                    displaced_verified = True
                    try:
                        _publish_file_no_replace(tmp_dst, dst_file)
                        published = True
                    except FileExistsError as exc:
                        raise ReleasePackError(
                            f"refusing to overwrite competing file {dst_file} appeared during replace "
                            f"(verified displaced file preserved at {disp_p})"
                        ) from exc
                    _mgr_fsync_dir(out_dir)
                    obs_sha, _ = sha256_file(dst_file)
                    if obs_sha != expected_new_sha:
                        raise ReleasePackError(
                            f"published file {dst_file} digest mismatch after publish (verified prior copy at {disp_p})"
                        )
                    _cleanup_side_moved(disp_p, out_dir, unlink_file=True)
                    disp_p = None
                    _mgr_fsync_dir(out_dir)
                except BaseException:
                    if (not published) and disp_p is not None and (disp_p.exists() or disp_p.is_symlink()):
                        if not (dst_file.exists() or dst_file.is_symlink()):
                            try:
                                _restore_side_moved_no_replace(disp_p, dst_file, out_dir)
                                disp_p = None
                            except OSError:
                                pass
                    raise
                finally:
                    if tmp_dst_safe_to_unlink and (tmp_dst.exists() or tmp_dst.is_symlink()):
                        try:
                            tmp_dst.unlink()
                        except OSError:
                            pass
                    if published and displaced_verified and disp_p is not None and (disp_p.exists() or disp_p.is_symlink()):
                        try:
                            _cleanup_side_moved(disp_p, out_dir, unlink_file=True)
                        except OSError:
                            pass

            # ZERO live top-level archives/index/sig have been modified yet!
            # .current-generation ALREADY exists (either pre-existing or durably established -> A above).
            # Perform ONE atomic durable switch of .current-generation -> B, marking switched=True BEFORE parent fsync (I01)!
            switched = False

            def _mark_switched() -> None:
                nonlocal switched
                switched = True

            try:
                atomic_write_bytes(
                    out_dir / _STAGE_CURRENT_GEN_FILE,
                    current_gen_bytes,
                    on_replaced=_mark_switched,
                )

                # ONLY AFTER the durable .current-generation switch succeeded: update top-level convenience files
                # without unconditional replacement (N13)!
                for fn in payload_files:
                    _publish_top_level_file_checked(
                        gen_dir / fn,
                        out_dir / fn,
                        expected_prior_sha=initial_top_expected.get(fn),
                        expected_new_sha=new_file_hashes[fn],
                    )
                _publish_top_level_file_checked(
                    gen_dir / "index.json.sig",
                    out_dir / "index.json.sig",
                    expected_prior_sha=initial_top_expected.get("index.json.sig"),
                    expected_new_sha=sig_sha,
                )
                _publish_top_level_file_checked(
                    gen_dir / "index.json",
                    out_dir / "index.json",
                    expected_prior_sha=initial_top_expected.get("index.json"),
                    expected_new_sha=idx_sha,
                )
                _publish_top_level_file_checked(
                    gen_dir / _STAGE_OWNERSHIP_MARKER,
                    out_dir / _STAGE_OWNERSHIP_MARKER,
                    expected_prior_sha=initial_top_expected.get(_STAGE_OWNERSHIP_MARKER),
                    expected_new_sha=sha256_bytes(marker_bytes),
                )
            except BaseException as pub_exc:
                if switched:
                    raise ReleasePackError(
                        f"UNCERTAIN_PUBLISH_STATE: .current-generation switched to {gen_dir_name} at {out_dir} "
                        f"but post-switch sync/mirror failed: {pub_exc}; complete immutable generation at {gen_dir}"
                    ) from pub_exc
                # Pre-switch failure: ZERO live files were modified! Retire ONLY verified unchanged children of
                # new gen_dir under exclusive generation lease (preserving any edited known child or unexpected file, N13)!
                rollback_errs: List[str] = []
                expected_new_gen_hashes = dict(new_file_hashes)
                expected_new_gen_hashes[_STAGE_OWNERSHIP_MARKER] = sha256_bytes(marker_bytes)
                try:
                    _retire_generation_dir_verified(
                        gen_dir,
                        expected_new_gen_hashes,
                        rollback_errs,
                        tag="gundoB",
                    )
                except OSError as rexc:
                    rollback_errs.append(f"cleanup {gen_dir}: {rexc}")
                try:
                    _mgr_fsync_dir(gens_root)
                except OSError as rexc:
                    rollback_errs.append(f"fsync {gens_root}: {rexc}")
                if rollback_errs:
                    raise ReleasePackError(
                        f"UNCERTAIN_PUBLISH_STATE: publish failed ({pub_exc}) AND compensating cleanup failed "
                        f"({'; '.join(rollback_errs)}); inspect {out_dir}"
                    ) from pub_exc
                raise

            # ONLY AFTER switch + mirror succeeded: retire ONLY positively identified, hash-verified unchanged stale files!
            stale_candidates = sorted(
                (set(prior_info.file_hashes.keys()) - set(all_gen_files))
                - {_STAGE_OWNERSHIP_MARKER, _STAGE_CURRENT_GEN_FILE}
            )
            cleanup_errs: List[str] = []
            for sname in stale_candidates:
                sp = out_dir / sname
                if sp.is_symlink() or not sp.is_file():
                    continue
                retire_p: Optional[Path] = None
                try:
                    retire_p = _move_aside_exclusive(sp, "retire")
                    _mgr_fsync_dir(out_dir)
                    moved_sha, _ = sha256_file(retire_p)
                    if moved_sha != prior_info.file_hashes[sname]:
                        # Modified externally before or during retirement: restore without replacement!
                        try:
                            _restore_side_moved_no_replace(retire_p, sp, out_dir)
                            retire_p = None
                            _mgr_fsync_dir(out_dir)
                        except OSError as rexc:
                            cleanup_errs.append(
                                f"preserving modified stale file {sp} at retained path {retire_p} (restore failed: {rexc})"
                            )
                        continue
                    _cleanup_side_moved(retire_p, out_dir, unlink_file=True)
                    retire_p = None
                except OSError as cexc:
                    cleanup_errs.append(f"retire stale {sp}: {cexc}")

            # Clean up any verified interrupted flat-stage conversion temp directories (N13 / I01):
            # side-move EVERY child and verify ITS OWN bytes before unlinking (never unlink by basename!).
            for itmp, exp_itmp_hashes in prior_info.interrupted_snap_tmps:
                if itmp.is_dir() and not itmp.is_symlink():
                    try:
                        abort_itmp = False
                        for ic in sorted(itmp.iterdir()):
                            if ic.is_symlink() or not ic.is_file():
                                abort_itmp = True
                                continue
                            if ic.name not in exp_itmp_hashes:
                                abort_itmp = True
                                continue
                            irm = _move_aside_exclusive(ic, "isnap")
                            got_isha, _ = sha256_file(irm)
                            if got_isha != exp_itmp_hashes[ic.name]:
                                abort_itmp = True
                                try:
                                    _restore_side_moved_no_replace(irm, ic, itmp)
                                except OSError as rexc:
                                    cleanup_errs.append(
                                        f"preserving modified interrupted snap file {ic} at {irm} (restore failed: {rexc})"
                                    )
                                continue
                            _cleanup_side_moved(irm, itmp, unlink_file=True)
                        if not abort_itmp:
                            try:
                                itmp.rmdir()
                            except OSError as rexc:
                                if getattr(rexc, "errno", None) not in (_errno.ENOTEMPTY, _errno.EEXIST):
                                    cleanup_errs.append(f"rmdir interrupted snap {itmp}: {rexc}")
                    except OSError as cexc:
                        cleanup_errs.append(f"clean interrupted snap {itmp}: {cexc}")

            def _retire_old_generation_dir_checked(old_g: Path) -> None:
                lease_fd = _open_generation_lease_fd(gens_root, old_g.name, exclusive=True, nonblocking=True)
                if lease_fd is None:
                    # Active reader holds a shared lease on old_g -> defer collection cleanly (I01)!
                    return
                try:
                    verified_children = _verify_unchanged_generation_dir_files(old_g)
                    if verified_children is None:
                        return
                    # Side-move every known verified child inside old_g and re-verify exact moved bytes BEFORE unlinking (N13/N30)!
                    moved_pairs: List[Tuple[str, Path]] = []
                    abort_retire = False
                    abort_reason = ""

                    def _restore_old_gen_pairs_reverse() -> List[str]:
                        remaining: List[str] = []
                        for orig_cfn, rmp in reversed(moved_pairs):
                            dst_orig = old_g / orig_cfn
                            try:
                                rmp_exists = rmp.exists() and not rmp.is_symlink()
                            except OSError as sexc:
                                remaining.append(str(rmp))
                                cleanup_errs.append(f"inspect moved file {rmp} for {dst_orig}: {sexc}")
                                continue
                            if rmp_exists:
                                try:
                                    _restore_side_moved_no_replace(rmp, dst_orig, old_g)
                                except OSError as rexc:
                                    remaining.append(str(rmp))
                                    cleanup_errs.append(f"restore {dst_orig} (retained at {rmp}): {rexc}")
                        try:
                            _mgr_fsync_dir(old_g)
                        except OSError as fexc:
                            cleanup_errs.append(f"fsync {old_g} after restore: {fexc}")
                        return remaining

                    try:
                        for cfn, exp_csha in sorted(verified_children.items()):
                            cp = old_g / cfn
                            if cp.is_symlink() or not cp.is_file():
                                abort_retire = True
                                abort_reason = f"symlink or non-file child {cp}"
                                break
                            rmp = _move_aside_exclusive(cp, "gret")
                            moved_pairs.append((cfn, rmp))
                            got_csha, _ = sha256_file(rmp)
                            if got_csha != exp_csha:
                                abort_retire = True
                                abort_reason = f"edited child {cp}"
                                break
                        # Check if ANY unexpected entry (e.g. operator note added concurrently during hashing!) exists in old_g!
                        if not abort_retire:
                            moved_top_names = {
                                (rmp.parent.name if rmp.parent != old_g else rmp.name) for _, rmp in moved_pairs
                            }
                            for entry in old_g.iterdir():
                                if entry.name not in moved_top_names:
                                    abort_retire = True
                                    abort_reason = f"unexpected entry {old_g / entry.name}"
                                    break
                    except OSError as io_exc:
                        remaining_paths = _restore_old_gen_pairs_reverse()
                        rem_note = (
                            f"; unrecovered moved paths: {', '.join(remaining_paths)}"
                            if remaining_paths
                            else ""
                        )
                        cleanup_errs.append(
                            f"preserving {old_g}: I/O error before deletion ({io_exc}){rem_note}"
                        )
                        return
                    if abort_retire:
                        remaining_paths = _restore_old_gen_pairs_reverse()
                        if remaining_paths:
                            cleanup_errs.append(
                                f"preserving {old_g}: {abort_reason or 'aborted'}; "
                                f"unrecovered moved paths: {', '.join(remaining_paths)}"
                            )
                        return
                    # Unlink ONLY the verified moved children individually (NEVER shutil.rmtree!)
                    for _orig_cfn, rmp in moved_pairs:
                        _cleanup_side_moved(rmp, old_g, unlink_file=True)
                    _mgr_fsync_dir(old_g)
                    # Remove generation directory ONLY if empty! Preserve directory + any late-arriving note on ENOTEMPTY!
                    try:
                        old_g.rmdir()
                    except OSError as rexc:
                        if getattr(rexc, "errno", None) in (_errno.ENOTEMPTY, _errno.EEXIST):
                            return
                        raise
                    # Generation directory cleanly removed while we hold exclusive lease -> remove lease lock file too.
                    lock_p = gens_root / _STAGE_LEASES_DIR / f"{old_g.name}.lock"
                    try:
                        if lock_p.exists() and not lock_p.is_symlink():
                            lock_p.unlink()
                    except OSError:
                        pass
                finally:
                    _unlock_and_close_lease_fd(lease_fd)

            keep_gens = {gen_dir_name}
            if prior_gen_name:
                keep_gens.add(prior_gen_name)
            if gens_root.is_dir() and not gens_root.is_symlink():
                for old_g in sorted(gens_root.iterdir()):
                    if old_g.name == _STAGE_LEASES_DIR or old_g.name in keep_gens:
                        continue
                    if old_g.is_symlink() or not old_g.is_dir():
                        continue
                    try:
                        _retire_old_generation_dir_checked(old_g)
                    except OSError as cexc:
                        cleanup_errs.append(f"retire old gen {old_g}: {cexc}")
            try:
                _mgr_fsync_dir(out_dir)
                _mgr_fsync_dir(gens_root)
            except OSError as cexc:
                cleanup_errs.append(f"post-cleanup fsync: {cexc}")
            if cleanup_errs:
                raise ReleasePackError(
                    f"UNCERTAIN_PUBLISH_STATE: new generation {gen_dir_name} published at {out_dir} "
                    f"but stale generation cleanup reported errors: {'; '.join(cleanup_errs)}"
                )
        finally:
            if flat_lock_fd is not None and flat_lock_fd >= 0:
                _unlock_and_close_lease_fd(flat_lock_fd)


def _load_reused_native_inputs(
    reuse_dir: Path,
    *,
    version: str,
    platform_id: str,
    current_build_id: str,
    is_builtin_core: bool,
    allow_partial_modules: bool,
    require_native_binaries: bool,
) -> Tuple[
    str,
    bytes,
    Optional[Path],
    Dict[str, Tuple[List[ZipEntry], str, Optional[Path]]],
    Dict[str, Tuple[List[ZipEntry], cr.Manifest, str, str, Optional[Path]]],
]:
    """Verify and collect reusable native host/module/pack artifacts matching current_build_id.

    Supports both:
    - A prior packed release staging directory (with index.json / .current-generation and zips).
    - A raw native staging directory (maya-core[.exe], modules/<id>/, packs/<backend>/).

    Fails closed on any missing or mismatched build_id across host binary, modules, or packs.
    Returns (engine_name, engine_bytes, raw_engine_path_or_none, pack_inputs, module_inputs).
    """
    reuse_dir = Path(reuse_dir)
    if reuse_dir.is_symlink() or not reuse_dir.is_dir():
        raise ReleasePackError(f"--reuse-native-from directory does not exist or is a symlink: {reuse_dir}")
    if not current_build_id or not _BUILD_ID_RE.match(current_build_id):
        raise ReleasePackError(f"invalid expected Q4_PACK_BUILD_ID for reuse: {current_build_id!r}")
    build_id_bytes = current_build_id.encode("ascii")

    is_packed_stage = (reuse_dir / "index.json").is_file() or (reuse_dir / ".current-generation").is_file()
    pack_inputs: Dict[str, Tuple[List[ZipEntry], str, Optional[Path]]] = {}
    module_inputs: Dict[str, Tuple[List[ZipEntry], cr.Manifest, str, str, Optional[Path]]] = {}

    if is_packed_stage:
        src_dir = resolve_stage_generation_dir(reuse_dir)
        idx_path = src_dir / "index.json"
        raw_idx = _read_regular_file(idx_path, label="reuse index.json", max_bytes=ri.CATALOGUE_MAX_BYTES * 8)
        try:
            prev_doc = cr.strict_json_loads(raw_idx.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ReleasePackError(f"--reuse-native-from invalid index.json: {exc}") from exc
        if not isinstance(prev_doc, dict) or prev_doc.get("schema") != ri.RELEASE_INDEX_SCHEMA_VERSION:
            raise ReleasePackError("--reuse-native-from requires a schema v2 staged release directory")
        prev_plat = ri.normalize_platform_id(str(prev_doc.get("platform") or ""))
        if prev_plat != platform_id:
            raise ReleasePackError(
                f"--reuse-native-from platform {prev_plat!r} does not match target platform {platform_id!r}"
            )
        prev_ver = validate_version(str(prev_doc.get("version") or ""))
        same_version = prev_ver == version

        core_meta = (prev_doc.get("core") or {}).get(prev_ver)
        if not isinstance(core_meta, dict) or not core_meta.get("filename"):
            raise ReleasePackError(f"--reuse-native-from missing core[{prev_ver!r}] entry")
        core_zip = src_dir / str(core_meta["filename"])
        if core_zip.is_symlink() or not core_zip.is_file():
            raise ReleasePackError(f"--reuse-native-from missing core archive: {core_zip}")
        if core_meta.get("sha256"):
            got_sha, _ = sha256_file(core_zip)
            if got_sha != str(core_meta["sha256"]):
                raise ReleasePackError(f"--reuse-native-from core archive digest mismatch: {core_zip.name}")
        with zipfile.ZipFile(core_zip, "r") as zf:
            names = set(zf.namelist())
            if "core_manifest.json" not in names:
                raise ReleasePackError(f"--reuse-native-from {core_zip.name} missing core_manifest.json")
            cm_raw = _read_zip_member_bounded(
                zf, "core_manifest.json", max_bytes=ri.CATALOGUE_MAX_BYTES, label="reuse core"
            )
            cm_doc = cr.strict_json_loads(cm_raw.decode("utf-8"))
            if not isinstance(cm_doc, dict):
                raise ReleasePackError("--reuse-native-from core_manifest.json must be an object")
            cm_bid = cm_doc.get("build_id")
            if cm_bid is not None and str(cm_bid).strip() != current_build_id:
                raise ReleasePackError(
                    f"--reuse-native-from host core_manifest.json build_id {cm_bid!r} != current {current_build_id!r}"
                )
            engine_name = str(cm_doc.get("entrypoint") or "").strip()
            if not engine_name or engine_name not in names:
                raise ReleasePackError(f"--reuse-native-from {core_zip.name} missing entrypoint {engine_name!r}")
            engine_bytes = zf.read(engine_name)
        if not engine_bytes or ri.is_placeholder_payload(engine_bytes):
            raise ReleasePackError("--reuse-native-from host binary is empty or placeholder")
        if require_native_binaries and not ri.has_native_binary_magic(engine_bytes, platform_id):
            raise ReleasePackError(f"--reuse-native-from host binary {engine_name!r} lacks native magic for {platform_id}")
        if build_id_bytes not in engine_bytes:
            raise ReleasePackError(
                f"--reuse-native-from host binary {engine_name!r} build_id does not match current Q4_PACK_BUILD_ID {current_build_id!r}"
            )

        prev_mods = prev_doc.get("modules") if isinstance(prev_doc.get("modules"), dict) else {}
        if not allow_partial_modules and (not is_builtin_core or prev_mods):
            missing_models = sorted(set(IN_SCOPE_MODELS) - set(prev_mods.keys()))
            if missing_models:
                raise ReleasePackError(
                    f"--reuse-native-from missing in-scope model module(s): {', '.join(missing_models)}"
                )
        for mod_id in sorted(prev_mods):
            validate_in_scope_model_id(mod_id)
            mvers = prev_mods[mod_id]
            mmeta = mvers.get(prev_ver) if isinstance(mvers, dict) else None
            if not isinstance(mmeta, dict) or not mmeta.get("filename"):
                raise ReleasePackError(f"--reuse-native-from missing module {mod_id!r}@{prev_ver}")
            mzip = src_dir / str(mmeta["filename"])
            if mzip.is_symlink() or not mzip.is_file():
                raise ReleasePackError(f"--reuse-native-from missing module archive: {mzip}")
            if mmeta.get("sha256"):
                got_sha, _ = sha256_file(mzip)
                if got_sha != str(mmeta["sha256"]):
                    raise ReleasePackError(f"--reuse-native-from module archive digest mismatch: {mzip.name}")
            root_entries: List[ZipEntry] = []
            avail_rels: set[str] = set()
            manifest_raw = b""
            with zipfile.ZipFile(mzip, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    rel = _validate_arcname(info.filename)
                    data = zf.read(info.filename)
                    avail_rels.add(rel)
                    if rel == "manifest.json":
                        manifest_raw = data
                    if rel.lower().endswith(_LIB_SUFFIXES):
                        if ri.is_placeholder_payload(data):
                            raise ReleasePackError(f"--reuse-native-from module {mod_id!r} contains placeholder library {rel!r}")
                        if require_native_binaries and not ri.has_native_binary_magic(data, platform_id):
                            raise ReleasePackError(
                                f"--reuse-native-from module {mod_id!r} library {rel!r} lacks native magic for {platform_id}"
                            )
                    root_entries.append(ZipEntry(arcname=rel, data=data, executable=_is_executable_name(rel)))
            manifest, lib_rel = _validate_module_manifest_inventory(
                manifest_raw,
                module_id=mod_id,
                available_rel_files=avail_rels,
                origin=f"{mzip.name}!manifest.json",
                platform_id=platform_id,
                require_build_id=True,
            )
            if str(manifest.build_id or "").strip() != current_build_id:
                raise ReleasePackError(
                    f"--reuse-native-from module {mod_id!r} manifest build_id {manifest.build_id!r} "
                    f"!= current Q4_PACK_BUILD_ID {current_build_id!r}"
                )
            module_inputs[mod_id] = (
                root_entries,
                manifest,
                sha256_bytes(manifest_raw),
                lib_rel,
                (mzip if same_version else None),
            )

        prev_packs = prev_doc.get("packs") if isinstance(prev_doc.get("packs"), dict) else {}
        if not prev_packs:
            raise ReleasePackError("--reuse-native-from contains no GPU backend packs")
        for backend_id in sorted(prev_packs):
            if not ri.is_allowed_backend_id(backend_id):
                validate_backend_id(backend_id)
            pvers = prev_packs[backend_id]
            pmeta = pvers.get(prev_ver) if isinstance(pvers, dict) else None
            if not isinstance(pmeta, dict) or not pmeta.get("filename"):
                raise ReleasePackError(f"--reuse-native-from missing pack {backend_id!r}@{prev_ver}")
            pzip = src_dir / str(pmeta["filename"])
            if pzip.is_symlink() or not pzip.is_file():
                raise ReleasePackError(f"--reuse-native-from missing pack archive: {pzip}")
            if pmeta.get("sha256"):
                got_sha, _ = sha256_file(pzip)
                if got_sha != str(pmeta["sha256"]):
                    raise ReleasePackError(f"--reuse-native-from pack archive digest mismatch: {pzip.name}")
            rel_prefix = f"packs/{backend_id}/"
            p_entries: List[ZipEntry] = []
            avail_rels_p: set[str] = set()
            pm_bytes: Optional[bytes] = None
            with zipfile.ZipFile(pzip, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    arc = _validate_arcname(info.filename)
                    data = zf.read(info.filename)
                    rel_in_pack = arc[len(rel_prefix):] if arc.startswith(rel_prefix) else arc
                    avail_rels_p.add(rel_in_pack)
                    if arc == f"{rel_prefix}pack_manifest.json":
                        pm_bytes = data
                    if arc.lower().endswith(_LIB_SUFFIXES):
                        if ri.is_placeholder_payload(data):
                            raise ReleasePackError(f"--reuse-native-from pack {backend_id!r} placeholder library {arc!r}")
                        if require_native_binaries and not ri.has_native_binary_magic(data, platform_id):
                            raise ReleasePackError(
                                f"--reuse-native-from pack {backend_id!r} library {arc!r} lacks native magic for {platform_id}"
                            )
                    p_entries.append(ZipEntry(arcname=arc, data=data, executable=_is_executable_name(arc)))
            if pm_bytes is None:
                raise ReleasePackError(f"--reuse-native-from pack {backend_id!r} missing pack_manifest.json")
            declared_lib_rel = _validate_pack_manifest_bytes(
                pm_bytes,
                backend_id=backend_id,
                version=prev_ver,
                platform_id=platform_id,
                available_rel_files=avail_rels_p,
                origin=f"{pzip.name}!{rel_prefix}pack_manifest.json",
                expected_build_id=current_build_id,
                require_build_id=True,
            )
            if not same_version:
                pm_doc = cr.strict_json_loads(pm_bytes.decode("utf-8"))
                pm_doc["version"] = version
                new_pm_bytes = (json.dumps(pm_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
                p_entries = [
                    (ZipEntry(arcname=e.arcname, data=new_pm_bytes, executable=False)
                     if e.arcname == f"{rel_prefix}pack_manifest.json" else e)
                    for e in p_entries
                ]
            pack_inputs[backend_id] = (
                p_entries,
                f"{rel_prefix}{declared_lib_rel}",
                (pzip if same_version else None),
            )
        return engine_name, engine_bytes, None, pack_inputs, module_inputs

    # Raw native staging directory mode: maya-core[.exe], modules/<id>/, packs/<backend>/.
    engine_name = "maya-core.exe" if platform_id.startswith("windows-") else "maya-core"
    raw_engine = reuse_dir / engine_name
    engine_bytes = _read_regular_file(raw_engine, label="reused host binary")
    if not engine_bytes or ri.is_placeholder_payload(engine_bytes):
        raise ReleasePackError(f"--reuse-native-from host binary is empty or placeholder: {raw_engine}")
    if require_native_binaries and not ri.has_native_binary_magic(engine_bytes, platform_id):
        raise ReleasePackError(f"--reuse-native-from host binary {engine_name!r} lacks native magic for {platform_id}")
    if build_id_bytes not in engine_bytes:
        raise ReleasePackError(
            f"--reuse-native-from host binary {raw_engine} build_id does not match current Q4_PACK_BUILD_ID {current_build_id!r}"
        )

    raw_mods_dir = reuse_dir / "modules"
    found_mods: Dict[str, Path] = {}
    if raw_mods_dir.is_dir() and not raw_mods_dir.is_symlink():
        for child in sorted(raw_mods_dir.iterdir()):
            if child.is_dir() and not child.is_symlink():
                validate_in_scope_model_id(child.name)
                found_mods[child.name] = child
    if not allow_partial_modules and (not is_builtin_core or found_mods):
        missing_models = sorted(set(IN_SCOPE_MODELS) - set(found_mods.keys()))
        if missing_models:
            raise ReleasePackError(
                f"--reuse-native-from missing in-scope model module(s): {', '.join(missing_models)}"
            )
    for mod_id, mdir in sorted(found_mods.items()):
        raw_entries, _prelim, manifest_sha = _collect_module_entries(
            mod_id, mdir, reuse_dir / "modules", require_generated_manifest=True, platform_id=platform_id
        )
        root_entries = []
        avail_rels = set()
        manifest_raw = b""
        prefix = f"modules/{mod_id}/"
        for e in raw_entries:
            rel = e.arcname[len(prefix):] if e.arcname.startswith(prefix) else e.arcname
            avail_rels.add(rel)
            if rel == "manifest.json":
                manifest_raw = e.data
            if rel.lower().endswith(_LIB_SUFFIXES):
                if ri.is_placeholder_payload(e.data):
                    raise ReleasePackError(f"--reuse-native-from module {mod_id!r} placeholder library {rel!r}")
                if require_native_binaries and not ri.has_native_binary_magic(e.data, platform_id):
                    raise ReleasePackError(
                        f"--reuse-native-from module {mod_id!r} library {rel!r} lacks native magic for {platform_id}"
                    )
            root_entries.append(ZipEntry(arcname=rel, data=e.data, executable=e.executable))
        manifest, lib_rel = _validate_module_manifest_inventory(
            manifest_raw,
            module_id=mod_id,
            available_rel_files=avail_rels,
            origin=f"{mdir / 'manifest.json'}",
            platform_id=platform_id,
            require_build_id=True,
        )
        if str(manifest.build_id or "").strip() != current_build_id:
            raise ReleasePackError(
                f"--reuse-native-from module {mod_id!r} manifest build_id {manifest.build_id!r} "
                f"!= current Q4_PACK_BUILD_ID {current_build_id!r}"
            )
        module_inputs[mod_id] = (root_entries, manifest, manifest_sha, lib_rel, None)

    raw_packs_dir = reuse_dir / "packs"
    if raw_packs_dir.is_symlink() or not raw_packs_dir.is_dir():
        raise ReleasePackError(f"--reuse-native-from missing packs directory: {raw_packs_dir}")
    pack_subdirs = sorted(
        p for p in raw_packs_dir.iterdir() if p.is_dir() and not p.is_symlink()
    )
    if not pack_subdirs:
        raise ReleasePackError(f"--reuse-native-from contains no backend packs under {raw_packs_dir}")
    for pdir in pack_subdirs:
        backend_id = pdir.name
        if not ri.is_allowed_backend_id(backend_id):
            validate_backend_id(backend_id)
        p_entries = _collect_pack_entries(backend_id, pdir)
        rel_prefix = f"packs/{backend_id}/"
        avail_rels_p = set()
        lib_rels: List[str] = []
        pm_bytes = None
        lib_bytes_map: Dict[str, bytes] = {}
        for pe in p_entries:
            rel_in_pack = pe.arcname[len(rel_prefix):] if pe.arcname.startswith(rel_prefix) else pe.arcname
            avail_rels_p.add(rel_in_pack)
            if pe.arcname == f"{rel_prefix}pack_manifest.json":
                pm_bytes = pe.data
            if pe.arcname.lower().endswith(_LIB_SUFFIXES):
                if ri.is_placeholder_payload(pe.data):
                    raise ReleasePackError(f"--reuse-native-from pack {backend_id!r} placeholder library {pe.arcname!r}")
                if require_native_binaries and not ri.has_native_binary_magic(pe.data, platform_id):
                    raise ReleasePackError(
                        f"--reuse-native-from pack {backend_id!r} library {pe.arcname!r} lacks native magic for {platform_id}"
                    )
                lib_rels.append(rel_in_pack)
                lib_bytes_map[rel_in_pack] = pe.data
        if pm_bytes is not None:
            declared_lib_rel = _validate_pack_manifest_bytes(
                pm_bytes,
                backend_id=backend_id,
                version=version,
                platform_id=platform_id,
                available_rel_files=avail_rels_p,
                origin=f"{pdir / 'pack_manifest.json'}",
                expected_build_id=current_build_id,
                require_build_id=True,
            )
        elif backend_id == "sycl" and platform_id.startswith("windows-"):
            declared_lib_rel = _resolve_pack_declared_library(backend_id, platform_id, lib_rels)
            if build_id_bytes not in lib_bytes_map.get(declared_lib_rel, b""):
                raise ReleasePackError(
                    f"--reuse-native-from pack 'sycl' library {declared_lib_rel!r} build_id does not match {current_build_id!r}"
                )
            pm_doc = {
                "schema": 1,
                "id": backend_id,
                "version": version,
                "platform": platform_id,
                "vendor": ri.backend_vendor_for(backend_id),
                "backend_abi_major": BACKEND_ABI_MAJOR,
                "library": declared_lib_rel,
                "build_id": current_build_id,
            }
            pm_bytes = (json.dumps(pm_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
            p_entries = [*p_entries, ZipEntry(arcname=f"{rel_prefix}pack_manifest.json", data=pm_bytes, executable=False)]
        else:
            raise ReleasePackError(
                f"--reuse-native-from pack {backend_id!r} is missing required pack_manifest.json with build_id"
            )
        pack_inputs[backend_id] = (p_entries, f"{rel_prefix}{declared_lib_rel}", None)

    return engine_name, engine_bytes, raw_engine, pack_inputs, module_inputs


def stage_production_release(
    *,
    out_dir: Path,
    engine_bin: Optional[Path] = None,
    version: str,
    platform_id: str,
    base_url: str,
    signing_seed: bytes,
    packs: Optional[Mapping[str, Path]] = None,
    modules: Optional[Mapping[str, Path]] = None,
    app_dir: Optional[Path] = None,
    repo_root: Path = REPO_ROOT,
    models_dir: Optional[Path] = None,
    abi_semver: str = DEFAULT_ABI_SEMVER,
    repo: str = CANONICAL_REPO_SLUG,
    key_id: str = "maya-v2-release-2026",
    ed25519_backend: str = "auto",
    metadata: Optional[Mapping[str, Any]] = None,
    require_native_binaries: bool = True,
    enforce_pinned_key: bool = True,
    allow_loopback_urls: bool = False,
    allow_partial_modules: bool = False,
    enforce_version_consistency: bool = True,
    allow_replace: bool = False,
    emit_platform_index: bool = False,
    core_build_mode: str = ri.CORE_BUILD_MODE_MODULAR,
    builtin_models: Optional[Sequence[str]] = None,
    reuse_native_from: Optional[Path] = None,
    expected_core_version: Optional[str] = None,
    expected_build_id: Optional[str] = None,
) -> StageResult:
    """Assemble a unified schema-v2 release directly consumable by ``InstallManager`` (A16 / L1 P0-04 / P0-05).

    Strictly separates production outputs from unpinned/test fixtures:
    - Real production (pinned key, official non-loopback URL, native binaries, all 6 in-scope
      models reconciled, version consistency enforced): emits ``channel="production", dry_run=False,
      ephemeral_key=False``.
    - Fixture/unpinned mode (any of ``enforce_pinned_key=False``, ``allow_loopback_urls=True``,
      ``require_native_binaries=False``, or ``allow_partial_modules=True``): NEVER emits
      ``channel="production", dry_run=False, ephemeral_key=False``; instead marks the index
      ``channel="dry-run", dry_run=True, ephemeral_key=True, metadata.test_mode=True``.
    """
    from maya_app.install.repo_identity import validate_official_url

    version = validate_version(version)
    platform_id = ri.normalize_platform_id(platform_id)
    try:
        core_build_mode = ri.normalize_core_build_mode(core_build_mode)
    except ri.ReleaseIndexError as exc:
        raise ReleasePackError(str(exc)) from exc
    is_builtin_core = core_build_mode == ri.CORE_BUILD_MODE_BUILTIN
    try:
        if is_builtin_core:
            eff_builtin_models = (
                ri.normalize_builtin_models(
                    list(builtin_models),
                    core_build_mode=core_build_mode,
                    require_non_empty_for_builtin=True,
                )
                if builtin_models is not None
                else tuple(sorted(IN_SCOPE_MODELS))
            )
        else:
            if builtin_models is not None and len(list(builtin_models)) > 0:
                raise ReleasePackError("modular core cannot declare builtin_models")
            eff_builtin_models = ()
    except ri.ReleaseIndexError as exc:
        raise ReleasePackError(str(exc)) from exc
    abi_major, abi_minor, _ = validate_abi_semver(abi_semver)
    if abi_major != MODULE_ABI_MAJOR or abi_minor > MODULE_ABI_MINOR:
        raise ReleasePackError(
            f"unsupported ABI semver {abi_semver!r} for host ABI {MODULE_ABI_MAJOR}.{MODULE_ABI_MINOR}"
        )
    if not isinstance(base_url, str) or not base_url.strip():
        raise ReleasePackError("production release requires non-empty --base-url")
    base_clean = base_url.strip().rstrip("/")
    try:
        matched_repo = require_official_slug(repo)
    except RepoIdentityError as exc:
        raise ReleasePackError(str(exc)) from exc

    try:
        validate_official_url(
            f"{base_clean}/maya-core-{version}-{platform_id}.zip",
            allowed_slugs=(matched_repo,),
            allow_cdn=False,
            allow_api=False,
            allow_web=True,
            allow_loopback=allow_loopback_urls,
        )
    except RepoIdentityError as exc:
        raise ReleasePackError(f"production --base-url failed official URL check: {exc}") from exc

    if signing_seed is None or len(signing_seed) != 32:
        raise ReleasePackError("production release requires an explicit 32-byte Ed25519 signing seed (no ephemeral keys)")

    chosen_backend = _select_ed25519_backend(ed25519_backend)
    pubkey_bytes = ed25519_public_key_from_seed(bytes(signing_seed), backend=chosen_backend)
    pubkey_hex = pubkey_bytes.hex()
    if not isinstance(key_id, str) or not key_id.strip():
        raise ReleasePackError("production release requires an explicit non-empty key_id")
    if enforce_pinned_key:
        from maya_app.install.repo_identity import PINNED_RELEASE_PUBLIC_KEYS
        pinned_hex = PINNED_RELEASE_PUBLIC_KEYS.get(key_id)
        if not pinned_hex:
            raise ReleasePackError(f"key_id {key_id!r} is not present in PINNED_RELEASE_PUBLIC_KEYS")
        if pubkey_hex.lower() != pinned_hex.lower():
            raise ReleasePackError(
                f"derived Ed25519 public key {pubkey_hex} does not match pinned production key for {key_id!r}"
            )

    fixture_reasons: List[str] = []
    if not enforce_pinned_key:
        fixture_reasons.append("unpinned_key")
    if allow_loopback_urls:
        fixture_reasons.append("loopback_urls")
    if not require_native_binaries:
        fixture_reasons.append("native_magic_disabled")
    if allow_partial_modules:
        fixture_reasons.append("partial_modules")
    if not enforce_version_consistency:
        fixture_reasons.append("version_consistency_disabled")
    is_fixture_mode = bool(fixture_reasons)

    packs_map = dict(packs or {})
    modules_map = dict(modules or {})
    resolved_models_dir = models_dir if models_dir is not None else (repo_root / "models")
    current_build_id: Optional[str] = (
        expected_build_id.strip() if isinstance(expected_build_id, str) and expected_build_id.strip() else None
    )
    if current_build_id is None:
        if reuse_native_from is not None:
            current_build_id = compute_q4_pack_build_id(repo_root)
        else:
            current_build_id = _try_compute_q4_pack_build_id(repo_root)

    reuse_path = Path(reuse_native_from) if reuse_native_from is not None else None
    reused_pack_zips: Dict[str, Optional[Path]] = {}
    reused_module_zips: Dict[str, Optional[Path]] = {}
    reused_raw_engine_path: Optional[Path] = None

    if reuse_path is not None:
        if packs_map or modules_map:
            raise ReleasePackError("--reuse-native-from cannot be combined with explicit --pack or --module inputs")
        if engine_bin is not None:
            raise ReleasePackError("--reuse-native-from cannot be combined with explicit --engine-bin")
        assert current_build_id is not None
        engine_name, engine_bytes, reused_raw_engine_path, reused_packs, reused_mods = _load_reused_native_inputs(
            reuse_path,
            version=version,
            platform_id=platform_id,
            current_build_id=current_build_id,
            is_builtin_core=is_builtin_core,
            allow_partial_modules=allow_partial_modules,
            require_native_binaries=require_native_binaries,
        )
        pack_inputs: Dict[str, Tuple[List[ZipEntry], str]] = {}
        for bid, (entries_p, decl_arc, rz_path) in reused_packs.items():
            pack_inputs[bid] = (entries_p, decl_arc)
            reused_pack_zips[bid] = rz_path
        module_inputs: Dict[str, Tuple[List[ZipEntry], cr.Manifest, str, str]] = {}
        for mid, (entries_m, man_m, msha_m, lrel_m, rz_path) in reused_mods.items():
            module_inputs[mid] = (entries_m, man_m, msha_m, lrel_m)
            reused_module_zips[mid] = rz_path
    else:
        if engine_bin is None:
            raise ReleasePackError("stage_production_release requires engine_bin (or reuse_native_from)")
        for backend_id in sorted(packs_map):
            if not ri.is_allowed_backend_id(backend_id):
                validate_backend_id(backend_id)
        for mod_id in sorted(modules_map):
            validate_in_scope_model_id(mod_id)

        # L1 P0-05 / M1: Full modular production releases MUST reconcile ALL 6 declared in-scope models!
        # Positively signed built-in cores may ship zero external modules.
        if not allow_partial_modules:
            if not is_builtin_core or modules_map:
                missing_models = sorted(set(IN_SCOPE_MODELS) - set(modules_map.keys()))
                if missing_models:
                    raise ReleasePackError(
                        f"full production release missing declared in-scope model module(s): {', '.join(missing_models)}"
                    )
            if not packs_map:
                raise ReleasePackError("full production release requires at least one verified GPU backend pack")

        engine_name = Path(engine_bin).name
        engine_bytes = _read_regular_file(Path(engine_bin), label="engine binary")
        if not engine_bytes:
            raise ReleasePackError(f"engine binary is empty: {engine_bin}")
        if ri.is_placeholder_payload(engine_bytes):
            raise ReleasePackError(f"production release rejects placeholder engine binary: {engine_bin}")
        if require_native_binaries and not ri.has_native_binary_magic(engine_bytes, platform_id):
            raise ReleasePackError(
                f"production engine binary {engine_name!r} does not match native header for {platform_id}"
            )

        pack_inputs = {}
        for backend_id in sorted(packs_map):
            p_entries = _collect_pack_entries(backend_id, Path(packs_map[backend_id]))
            pack_manifest_bytes: Optional[bytes] = None
            rel_prefix = f"packs/{backend_id}/"
            avail_rels: set[str] = set()
            lib_rels: List[str] = []
            for pe in p_entries:
                rel_in_pack = pe.arcname[len(rel_prefix):] if pe.arcname.startswith(rel_prefix) else pe.arcname
                avail_rels.add(rel_in_pack)
                if pe.arcname == f"packs/{backend_id}/pack_manifest.json":
                    pack_manifest_bytes = pe.data
                if pe.arcname.lower().endswith(_LIB_SUFFIXES):
                    if ri.is_placeholder_payload(pe.data):
                        raise ReleasePackError(f"production pack {backend_id!r} contains placeholder library {pe.arcname!r}")
                    if require_native_binaries and not ri.has_native_binary_magic(pe.data, platform_id):
                        raise ReleasePackError(
                            f"production pack {backend_id!r} library {pe.arcname!r} lacks native magic for {platform_id}"
                        )
                    lib_rels.append(rel_in_pack)
            if pack_manifest_bytes is not None:
                # L1 P0-05: Use the EXACT library path declared in supplied pack_manifest.json!
                # Fail closed if an existing pack_manifest.json declares a conflicting build_id.
                declared_lib_rel = _validate_pack_manifest_bytes(
                    pack_manifest_bytes,
                    backend_id=backend_id,
                    version=version,
                    platform_id=platform_id,
                    available_rel_files=avail_rels,
                    origin=f"packs/{backend_id}/pack_manifest.json",
                    expected_build_id=current_build_id,
                    require_build_id=False,
                )
            else:
                declared_lib_rel = _resolve_pack_declared_library(backend_id, platform_id, lib_rels)
                pm_doc: Dict[str, Any] = {
                    "schema": 1,
                    "id": backend_id,
                    "version": version,
                    "platform": platform_id,
                    "vendor": ri.backend_vendor_for(backend_id),
                    "backend_abi_major": BACKEND_ABI_MAJOR,
                    "library": declared_lib_rel,
                }
                if current_build_id is not None:
                    pm_doc["build_id"] = current_build_id
                pm_bytes = (json.dumps(pm_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
                p_entries = [*p_entries, ZipEntry(arcname=f"packs/{backend_id}/pack_manifest.json", data=pm_bytes, executable=False)]
            pack_inputs[backend_id] = (p_entries, f"{rel_prefix}{declared_lib_rel}")

        module_inputs = {}
        for mod_id in sorted(modules_map):
            raw_entries, _manifest_prelim, manifest_sha = _collect_module_entries(
                mod_id,
                Path(modules_map[mod_id]),
                resolved_models_dir,
                require_generated_manifest=(not is_fixture_mode),
                platform_id=platform_id,
            )
            # Place module files at archive root (manifest.json + maya-model-<id>.<ext>)
            # so InstallManager extracts directly to <data>/modules/<id>/<ver>/manifest.json!
            root_entries: List[ZipEntry] = []
            avail_mod_rels: set[str] = set()
            manifest_raw_bytes = b""
            prefix = f"modules/{mod_id}/"
            for e in raw_entries:
                rel = e.arcname[len(prefix):] if e.arcname.startswith(prefix) else e.arcname
                avail_mod_rels.add(rel)
                if rel == "manifest.json":
                    manifest_raw_bytes = e.data
                if rel.lower().endswith(_LIB_SUFFIXES):
                    if ri.is_placeholder_payload(e.data):
                        raise ReleasePackError(f"production module {mod_id!r} contains placeholder library {rel!r}")
                    if require_native_binaries and not ri.has_native_binary_magic(e.data, platform_id):
                        raise ReleasePackError(
                            f"production module {mod_id!r} library {rel!r} lacks native magic for {platform_id}"
                        )
                root_entries.append(ZipEntry(arcname=rel, data=e.data, executable=e.executable))
            manifest, lib_rel = _validate_module_manifest_inventory(
                manifest_raw_bytes,
                module_id=mod_id,
                available_rel_files=avail_mod_rels,
                origin=f"modules/{mod_id}/manifest.json",
                platform_id=platform_id,
                require_build_id=(not is_fixture_mode),
            )
            module_inputs[mod_id] = (root_entries, manifest, manifest_sha, lib_rel)

    cross_os_core_ver: Optional[str] = None
    if expected_core_version is not None:
        cross_os_core_ver = validate_version(expected_core_version)
        if cross_os_core_ver != version:
            raise ReleasePackError(
                f"--expected-core-version {cross_os_core_ver!r} does not match release version {version!r}"
            )
        if _is_cross_os_target(platform_id):
            eff_bid = current_build_id or compute_q4_pack_build_id(repo_root)
            if platform_id.startswith("windows-") and not _has_valid_pe_header(engine_bytes):
                raise ReleasePackError(
                    f"cross-OS Windows core binary {engine_name!r} failed PE header magic validation (MZ + PE\\0\\0 required)"
                )
            if eff_bid.encode("ascii") not in engine_bytes:
                raise ReleasePackError(
                    f"cross-OS core binary {engine_name!r} does not carry expected Q4_PACK_BUILD_ID {eff_bid!r}"
                )

    notice_entries = _collect_core_notices(repo_root, require_all=(not is_fixture_mode))
    sdk_entries = _collect_sdk_headers(repo_root, require_complete=(not is_fixture_mode))

    effective_channel = ri.DRY_RUN_CHANNEL if is_fixture_mode else ri.PRODUCTION_CHANNEL
    core_manifest_doc: Dict[str, Any] = {
        "schema": 1,
        "version": version,
        "platform": platform_id,
        "channel": effective_channel,
        "core_build_mode": core_build_mode,
        "abi": {"major": abi_major, "minor": abi_minor},
        "entrypoint": engine_name,
        "probe_args": ["--packs"],
    }
    if current_build_id is not None:
        core_manifest_doc["build_id"] = current_build_id
    if is_builtin_core:
        core_manifest_doc["builtin_models"] = list(eff_builtin_models)
    core_manifest_bytes = (
        json.dumps(core_manifest_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    engine_entries: List[ZipEntry] = [
        ZipEntry(arcname=engine_name, data=engine_bytes, executable=True),
        ZipEntry(arcname="core_manifest.json", data=core_manifest_bytes, executable=False),
    ]
    if not is_builtin_core or module_inputs:
        try:
            prod_catalogue_bytes = ri.load_production_catalogue_bytes(resolved_models_dir)
        except Exception as exc:
            raise ReleasePackError(f"invalid production catalogue: {exc}") from exc
        engine_entries.append(
            ZipEntry(
                arcname=f"modules/{ri.PRODUCTION_CATALOGUE_FILENAME}",
                data=prod_catalogue_bytes,
                executable=False,
            )
        )
    engine_entries.extend(notice_entries)
    engine_entries.extend(sdk_entries)

    app_entries_list: Optional[List[ZipEntry]] = None
    eff_app_dir = Path(app_dir) if app_dir is not None else (repo_root / "maya_app")
    if not eff_app_dir.exists():
        raise ReleasePackError(
            f"production release requires complete signed app bundle (--app-bundle or {repo_root / 'maya_app'})"
        )
    app_entries_list = _collect_app_entries(eff_app_dir, expected_version=version)

    out_dir = Path(out_dir)
    all_inputs: List[Path] = [eff_app_dir, resolved_models_dir]
    if engine_bin is not None:
        all_inputs.append(Path(engine_bin))
    if reuse_path is not None:
        all_inputs.append(reuse_path)
    all_inputs.extend(Path(p) for p in packs_map.values())
    all_inputs.extend(Path(p) for p in modules_map.values())
    _validate_out_dir_no_input_overlap(out_dir, input_paths=all_inputs, repo_root=repo_root)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not allow_replace:
            raise ReleasePackError(
                f"destination directory {out_dir} is already populated; "
                "use a fresh destination or pass --allow-replace for a verified packer-owned stage"
            )
        if _extract_verified_packer_owned_names(out_dir) is None:
            raise ReleasePackError(
                f"refusing --allow-replace on unmanaged destination directory {out_dir}: "
                "no verified packer ownership marker or matching signed index found"
            )
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    # I01 / N13 / N29 / L1 P0-04: Keep temporary pre-publication stage and any private pre-publication lock
    # inside a disposable 0o700 sibling wrapper directory so neither successful nor failed staging runs
    # leave orphaned lock files in out_dir.parent!
    staging_work = out_dir.parent / f".{out_dir.name}.work-{secrets.token_hex(8)}"
    staging_work.mkdir(mode=0o700, parents=False, exist_ok=False)
    staged_filenames: List[str] = []
    published_atomic = False
    active_exc: Optional[BaseException] = None

    try:
        tmp_stage = staging_work / "stage"
        tmp_stage.mkdir(parents=False, exist_ok=False)
        engine_zip_name = f"maya-core-{version}-{platform_id}.zip"
        engine_art = build_deterministic_zip(tmp_stage / engine_zip_name, engine_entries)
        staged_filenames.append(engine_art.filename)
        core_url = f"{base_clean}/{engine_art.filename}"
        core_entry_doc: Dict[str, Any] = {
            "abi": {"major": abi_major, "minor": abi_minor},
            "core_build_mode": core_build_mode,
            "entrypoint": engine_name,
            "entries": list(engine_art.entries),
            "filename": engine_art.filename,
            "platform": platform_id,
            "probe_args": ["--packs"],
            "sha256": engine_art.sha256,
            "size": engine_art.size,
            "url": core_url,
            "urls": [core_url],
            "version": version,
        }
        if is_builtin_core:
            core_entry_doc["builtin_models"] = list(eff_builtin_models)
        core_entries_map: Dict[str, Dict[str, Any]] = {version: core_entry_doc}

        pack_entries_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for backend_id in sorted(pack_inputs):
            p_entries, declared_lib_arc = pack_inputs[backend_id]
            zip_name = f"maya-pack-{backend_id}-{version}-{platform_id}.zip"
            reusable_pzip = reused_pack_zips.get(backend_id)
            if reusable_pzip is not None and reusable_pzip.name == zip_name:
                dest_pzip = tmp_stage / zip_name
                shutil.copyfile(reusable_pzip, dest_pzip)
                p_sha, p_size = sha256_file(dest_pzip)
                with zipfile.ZipFile(dest_pzip, "r") as zf:
                    p_names = tuple(zf.namelist())
                art = ZipArtifact(filename=zip_name, path=dest_pzip, sha256=p_sha, size=p_size, entries=p_names)
            else:
                art = build_deterministic_zip(tmp_stage / zip_name, p_entries)
            staged_filenames.append(art.filename)
            purl = f"{base_clean}/{art.filename}"
            pack_entries_map[backend_id] = {
                version: {
                    "backend_abi_major": BACKEND_ABI_MAJOR,
                    "descriptor_only": False,
                    "entries": list(art.entries),
                    "filename": art.filename,
                    "id": backend_id,
                    "library": declared_lib_arc,
                    "platform": platform_id,
                    "sha256": art.sha256,
                    "size": art.size,
                    "url": purl,
                    "urls": [purl],
                    "vendor": ri.backend_vendor_for(backend_id),
                    "version": version,
                }
            }

        mod_entries_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for mod_id in sorted(module_inputs):
            entries, manifest, manifest_sha, lib_rel = module_inputs[mod_id]
            zip_name = f"maya-module-{mod_id}-{version}-{platform_id}.zip"
            reusable_mzip = reused_module_zips.get(mod_id)
            if reusable_mzip is not None and reusable_mzip.name == zip_name:
                dest_mzip = tmp_stage / zip_name
                shutil.copyfile(reusable_mzip, dest_mzip)
                m_sha, m_size = sha256_file(dest_mzip)
                with zipfile.ZipFile(dest_mzip, "r") as zf:
                    m_names = tuple(zf.namelist())
                art = ZipArtifact(filename=zip_name, path=dest_mzip, sha256=m_sha, size=m_size, entries=m_names)
            else:
                art = build_deterministic_zip(tmp_stage / zip_name, entries)
            staged_filenames.append(art.filename)
            murl = f"{base_clean}/{art.filename}"
            mod_entries_map[mod_id] = {
                version: {
                    "display_name": manifest.display_name,
                    "entries": list(art.entries),
                    "filename": art.filename,
                    "formats": list(manifest.formats),
                    "gguf_architecture": list(manifest.gguf_architectures),
                    "hf_model_types": list(manifest.hf_model_types),
                    "id": mod_id,
                    "library": lib_rel,
                    "manifest_sha256": manifest_sha,
                    "module_abi": {"major": manifest.abi.major, "minor": manifest.abi.minor},
                    "platform": platform_id,
                    "sha256": art.sha256,
                    "size": art.size,
                    "url": murl,
                    "urls": [murl],
                    "version": version,
                }
            }

        app_entries_map: Optional[Dict[str, Dict[str, Any]]] = None
        if app_entries_list is not None:
            app_zip_name = f"maya-app-{version}-{platform_id}.zip"
            app_art = build_deterministic_zip(tmp_stage / app_zip_name, app_entries_list)
            staged_filenames.append(app_art.filename)
            aurl = f"{base_clean}/{app_art.filename}"
            app_entries_map = {
                version: {
                    "entries": list(app_art.entries),
                    "filename": app_art.filename,
                    "platform": platform_id,
                    "sha256": app_art.sha256,
                    "size": app_art.size,
                    "url": aurl,
                    "urls": [aurl],
                    "version": version,
                }
            }

        eff_meta: Optional[Dict[str, Any]] = dict(metadata) if metadata else None
        if emit_platform_index:
            eff_meta = dict(eff_meta or {}, platform_index=True)
        if is_fixture_mode:
            eff_meta = dict(eff_meta or {})
            eff_meta["test_mode"] = True
            eff_meta["fixture_reasons"] = list(fixture_reasons)

        index_doc = ri.build_release_index(
            version=version,
            platform_id=platform_id,
            core_entries=core_entries_map,
            pack_entries=pack_entries_map,
            module_entries=mod_entries_map,
            app_entries=app_entries_map,
            public_key_hex=pubkey_hex,
            key_id=key_id,
            repo=matched_repo,
            repo_id=PUBLIC_REPO_ID,
            channel=effective_channel,
            abi_major=abi_major,
            abi_minor=abi_minor,
            abi_semver=abi_semver,
            backend_abi_major=BACKEND_ABI_MAJOR,
            ephemeral_key=is_fixture_mode,
            metadata=eff_meta,
        )

        payload_bytes = canonical_unsigned_bytes(index_doc)
        sig_bytes = ed25519_sign(bytes(signing_seed), payload_bytes, backend=chosen_backend)
        sig_hex = sig_bytes.hex()
        index_doc["signature"] = sig_hex

        rendered_bytes = render_index_json(index_doc)
        (tmp_stage / "index.json").write_bytes(rendered_bytes)
        detached = (sig_hex + "\n").encode("ascii")
        (tmp_stage / "index.json.sig").write_bytes(detached)
        if emit_platform_index:
            name = f"index-{platform_id}.json"
            (tmp_stage / name).write_bytes(rendered_bytes)
            (tmp_stage / (name + ".sig")).write_bytes(detached)
            staged_filenames.extend((name, name + ".sig"))

        # Re-decode strictly and re-verify against the installed trust map BEFORE publishing final files.
        from maya_app.install.crypto import strict_json_loads
        from maya_app.install.repo_identity import PINNED_RELEASE_PUBLIC_KEYS

        decoded_back = strict_json_loads(rendered_bytes)
        trust_map = dict(PINNED_RELEASE_PUBLIC_KEYS) if enforce_pinned_key else {key_id: pubkey_hex}
        try:
            ri.verify_release_index(
                decoded_back,
                public_key=trust_map,
                production=(not is_fixture_mode),
                expected_platform=platform_id,
                expected_repo=matched_repo,
                engine_abi=(abi_major, abi_minor),
                allow_loopback_urls=allow_loopback_urls,
                force_pure_python=(chosen_backend == "pure"),
                require_all_in_scope_models=(not is_fixture_mode),
            )
        except Exception as exc:
            raise ReleasePackError(f"post-sign trust-map reverification failed: {exc}") from exc

        if not is_fixture_mode:
            from tools.check_version_consistency import check_version_consistency

            if engine_bin is not None:
                eff_core_bin = Path(engine_bin)
            elif reused_raw_engine_path is not None:
                eff_core_bin = reused_raw_engine_path
            else:
                eff_core_bin = staging_work / engine_name
                eff_core_bin.write_bytes(engine_bytes)
                eff_core_bin.chmod(0o755)

            use_cross_os_guard = bool(cross_os_core_ver is not None and _is_cross_os_target(platform_id))
            guard_cm = (
                _cross_os_version_probe_guard(eff_core_bin, cross_os_core_ver)
                if use_cross_os_guard and cross_os_core_ver is not None
                else contextlib.nullcontext()
            )
            with guard_cm:
                vc = check_version_consistency(
                    repo_root,
                    staged_release_dir=tmp_stage,
                    public_key=trust_map,
                    expected_platform=platform_id,
                    allow_loopback_urls=allow_loopback_urls,
                    core_bin=eff_core_bin,
                    binary_version=cross_os_core_ver,
                    release_gate=True,
                    production_index=True,
                )
            if not (vc["passed"] and vc.get("release_approved")):
                errs = "; ".join(f.get("error", "") for f in vc.get("findings") or [])
                if not errs:
                    errs = "release_approved=False (production policy, native binary, or full app inventory not met)"
                raise ReleasePackError(f"production version consistency gate failed: {errs}")

        # I01 / N13: Publish safely via single no-replace rename (fresh dir) or immutable generation
        # + atomic reference switch preserving all unrelated files (verified packer-owned --allow-replace)!
        _publish_staged_generation(
            tmp_stage=tmp_stage,
            out_dir=out_dir,
            owned_filenames=staged_filenames,
            allow_replace=allow_replace,
        )
        published_atomic = True
    except BaseException as exc:
        active_exc = exc
        raise
    finally:
        if staging_work.exists() or staging_work.is_symlink():
            try:
                shutil.rmtree(staging_work)
            except OSError as rm_exc:
                if active_exc is not None:
                    raise ReleasePackError(
                        f"{active_exc}; failed removing temporary staging working directory {staging_work}: {rm_exc}"
                    ) from active_exc
                raise ReleasePackError(
                    f"failed removing temporary staging working directory {staging_work}: {rm_exc}"
                ) from rm_exc

    index_path = out_dir / (f"index-{platform_id}.json" if emit_platform_index else "index.json")
    sig_path = out_dir / (index_path.name + ".sig")

    return StageResult(
        out_dir=out_dir,
        version=version,
        platform=platform_id,
        abi_semver=abi_semver,
        public_key_hex=pubkey_hex,
        signature_hex=sig_hex,
        ed25519_backend=chosen_backend,
        ephemeral_key=is_fixture_mode,
        index_path=index_path,
        sig_path=sig_path,
        index=index_doc,
    )


def stage_release(
    *,
    out_dir: Path,
    engine_bin: Path,
    version: str,
    platform_id: str,
    packs: Optional[Mapping[str, Path]] = None,
    modules: Optional[Mapping[str, Path]] = None,
    repo_root: Path = REPO_ROOT,
    models_dir: Optional[Path] = None,
    abi_semver: str = DEFAULT_ABI_SEMVER,
    enforce_pinned_key: bool = False,
    signing_seed: Optional[bytes] = None,
    ed25519_backend: str = "auto",
    repo: str = CANONICAL_REPO_SLUG,
    metadata: Optional[Mapping[str, Any]] = None,
    allow_replace: bool = False,
) -> StageResult:
    """Assemble local dry-run release zips, index.json, and Ed25519 signature."""
    version = validate_version(version)
    platform_id = validate_platform(platform_id)
    abi_major, abi_minor, _ = validate_abi_semver(abi_semver)
    if abi_major != MODULE_ABI_MAJOR or abi_minor > MODULE_ABI_MINOR:
        raise ReleasePackError(
            f"unsupported ABI semver {abi_semver!r} for host ABI {MODULE_ABI_MAJOR}.{MODULE_ABI_MINOR}"
        )

    packs_map = dict(packs or {})
    modules_map = dict(modules or {})
    resolved_models_dir = models_dir if models_dir is not None else (repo_root / "models")

    # Validate all pack and module IDs upfront before writing any output files.
    for backend_id in sorted(packs_map):
        validate_backend_id(backend_id)
    for mod_id in sorted(modules_map):
        validate_in_scope_model_id(mod_id)

    # Validate signing key upfront.
    chosen_backend = _select_ed25519_backend(ed25519_backend)
    ephemeral = signing_seed is None
    seed = ed25519_generate_seed() if signing_seed is None else bytes(signing_seed)
    if len(seed) != 32:
        raise ReleasePackError("Ed25519 signing seed must be exactly 32 bytes")
    pubkey_bytes = ed25519_public_key_from_seed(seed, backend=chosen_backend)
    pubkey_hex = pubkey_bytes.hex()

    # Collect engine archive inputs before touching out_dir.
    engine_bytes = _read_regular_file(engine_bin, label="engine binary")
    if not engine_bytes:
        raise ReleasePackError(f"engine binary is empty: {engine_bin}")
    license_bytes = _read_regular_file(repo_root / "LICENSE", label="LICENSE")
    licenses_md_bytes = _read_regular_file(repo_root / "LICENSES.md", label="LICENSES.md")
    sdk_entries = _collect_sdk_headers(repo_root)

    engine_entries: List[ZipEntry] = [
        ZipEntry(arcname=f"bin/{engine_bin.name}", data=engine_bytes, executable=True),
        ZipEntry(arcname="LICENSE", data=license_bytes, executable=False),
        ZipEntry(arcname="LICENSES.md", data=licenses_md_bytes, executable=False),
        *sdk_entries,
    ]
    maya_core_lic = repo_root / "maya-core" / "LICENSE"
    if maya_core_lic.is_file():
        mc_lic_bytes = _read_regular_file(maya_core_lic, label="maya-core/LICENSE")
        if mc_lic_bytes.strip():
            engine_entries.append(ZipEntry(arcname="LICENSE.maya-core", data=mc_lic_bytes, executable=False))
    for opt_name in ("NOTICE", "TRADEMARKS.md"):
        opt_p = repo_root / opt_name
        if opt_p.is_file():
            opt_b = _read_regular_file(opt_p, label=opt_name)
            if opt_b.strip():
                engine_entries.append(ZipEntry(arcname=opt_name, data=opt_b, executable=False))

    pack_inputs: Dict[str, List[ZipEntry]] = {}
    for backend_id in sorted(packs_map):
        pack_inputs[backend_id] = _collect_pack_entries(backend_id, Path(packs_map[backend_id]))

    module_inputs: Dict[str, Tuple[List[ZipEntry], cr.Manifest, str]] = {}
    for mod_id in sorted(modules_map):
        module_inputs[mod_id] = _collect_module_entries(
            mod_id, Path(modules_map[mod_id]), resolved_models_dir
        )

    out_dir = Path(out_dir)
    all_inputs_dr: List[Path] = [Path(engine_bin), resolved_models_dir]
    all_inputs_dr.extend(Path(p) for p in packs_map.values())
    all_inputs_dr.extend(Path(p) for p in modules_map.values())
    _validate_out_dir_no_input_overlap(out_dir, input_paths=all_inputs_dr, repo_root=repo_root)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not allow_replace:
            raise ReleasePackError(
                f"destination directory {out_dir} is already populated; "
                "use a fresh destination or pass --allow-replace for a verified packer-owned stage"
            )
        if _extract_verified_packer_owned_names(out_dir) is None:
            raise ReleasePackError(
                f"refusing --allow-replace on unmanaged destination directory {out_dir}: "
                "no verified packer ownership marker or matching signed index found"
            )
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_work_dr = out_dir.parent / f".{out_dir.name}.work-{secrets.token_hex(8)}"
    staging_work_dr.mkdir(mode=0o700, parents=False, exist_ok=False)
    staged_dr_files: List[str] = []
    published_dr = False
    active_exc_dr: Optional[BaseException] = None

    try:
        tmp_stage = staging_work_dr / "stage"
        tmp_stage.mkdir(parents=False, exist_ok=False)
        # 1. Engine zip
        engine_zip_name = f"maya-core-{version}-{platform_id}.zip"
        engine_art = build_deterministic_zip(tmp_stage / engine_zip_name, engine_entries)
        staged_dr_files.append(engine_art.filename)

        # 2. Backend pack zips
        packs_index: Dict[str, Dict[str, Any]] = {}
        for backend_id in sorted(pack_inputs):
            zip_name = f"maya-pack-{backend_id}-{version}-{platform_id}.zip"
            art = build_deterministic_zip(tmp_stage / zip_name, pack_inputs[backend_id])
            staged_dr_files.append(art.filename)
            packs_index[backend_id] = {
                "backend_abi_major": BACKEND_ABI_MAJOR,
                "entries": list(art.entries),
                "filename": art.filename,
                "id": backend_id,
                "sha256": art.sha256,
                "size": art.size,
            }

        # 3. Model module zips (strictly in-scope)
        modules_index: Dict[str, Dict[str, Any]] = {}
        for mod_id in sorted(module_inputs):
            entries, manifest, manifest_sha = module_inputs[mod_id]
            zip_name = f"maya-module-{mod_id}-{version}-{platform_id}.zip"
            art = build_deterministic_zip(tmp_stage / zip_name, entries)
            staged_dr_files.append(art.filename)
            modules_index[mod_id] = {
                "display_name": manifest.display_name,
                "entries": list(art.entries),
                "filename": art.filename,
                "formats": list(manifest.formats),
                "gguf_architecture": list(manifest.gguf_architectures),
                "hf_model_types": list(manifest.hf_model_types),
                "id": mod_id,
                "manifest_sha256": manifest_sha,
                "module_abi": {"major": manifest.abi.major, "minor": manifest.abi.minor},
                "sha256": art.sha256,
                "size": art.size,
            }

        # 4. Build and sign index.json + index.json.sig (UTF-8 canonical)
        try:
            matched_repo = require_official_slug(repo)
        except RepoIdentityError as exc:
            raise ReleasePackError(str(exc)) from exc

        index_doc: Dict[str, Any] = {
            "abi_semver": abi_semver,
            "backend_abi_major": BACKEND_ABI_MAJOR,
            "channel": ri.DRY_RUN_CHANNEL,
            "dry_run": True,
            "engine": {
                "entries": list(engine_art.entries),
                "filename": engine_art.filename,
                "sha256": engine_art.sha256,
                "size": engine_art.size,
            },
            "in_scope_models": sorted(IN_SCOPE_MODELS),
            "module_abi": {"major": abi_major, "minor": abi_minor},
            "modules": modules_index,
            "packs": packs_index,
            "platform": platform_id,
            "public_key": pubkey_hex,
            "repo": matched_repo,
            "repo_id": PUBLIC_REPO_ID,
            "schema": INDEX_SCHEMA_VERSION,
            "signature_algorithm": "ed25519",
            "version": version,
        }
        if metadata:
            index_doc["metadata"] = dict(metadata)

        payload_bytes = canonical_unsigned_bytes(index_doc)
        sig_bytes = ed25519_sign(seed, payload_bytes, backend=chosen_backend)
        sig_hex = sig_bytes.hex()
        index_doc["signature"] = sig_hex

        rendered_bytes = render_index_json(index_doc)
        (tmp_stage / "index.json").write_bytes(rendered_bytes)
        (tmp_stage / "index.json.sig").write_bytes((sig_hex + "\n").encode("ascii"))

        # Re-decode strictly and re-verify signature before publishing.
        from maya_app.install.crypto import strict_json_loads, verify_index_signature

        decoded_back = strict_json_loads(rendered_bytes)
        try:
            verify_index_signature(decoded_back, pubkey_hex, force_pure_python=(chosen_backend == "pure"))
        except Exception as exc:
            raise ReleasePackError(f"post-sign signature reverification failed: {exc}") from exc

        _publish_staged_generation(
            tmp_stage=tmp_stage,
            out_dir=out_dir,
            owned_filenames=staged_dr_files,
            allow_replace=allow_replace,
        )
        published_dr = True
    except BaseException as exc:
        active_exc_dr = exc
        raise
    finally:
        if staging_work_dr.exists() or staging_work_dr.is_symlink():
            try:
                shutil.rmtree(staging_work_dr)
            except OSError as rm_exc:
                if active_exc_dr is not None:
                    raise ReleasePackError(
                        f"{active_exc_dr}; failed removing temporary staging working directory {staging_work_dr}: {rm_exc}"
                    ) from active_exc_dr
                raise ReleasePackError(
                    f"failed removing temporary staging working directory {staging_work_dr}: {rm_exc}"
                ) from rm_exc

    index_path = out_dir / "index.json"
    sig_path = out_dir / "index.json.sig"

    return StageResult(
        out_dir=out_dir,
        version=version,
        platform=platform_id,
        abi_semver=abi_semver,
        public_key_hex=pubkey_hex,
        signature_hex=sig_hex,
        ed25519_backend=chosen_backend,
        ephemeral_key=ephemeral,
        index_path=index_path,
        sig_path=sig_path,
        index=index_doc,
    )


def _verify_zip_file(
    staging_dir: Path,
    *,
    expected_filename: str,
    expected_size: Any,
    expected_sha256: Any,
    expected_entries: Any,
    label: str,
    errors: List[str],
) -> Optional[Path]:
    if not isinstance(expected_filename, str) or "/" in expected_filename or "\\" in expected_filename or ".." in expected_filename:
        errors.append(f"{label}: invalid filename {expected_filename!r}")
        return None
    if not isinstance(expected_size, int) or isinstance(expected_size, bool) or expected_size <= 0:
        errors.append(f"{label}: invalid size {expected_size!r}")
        return None
    if not isinstance(expected_sha256, str) or not _HEX64_RE.match(expected_sha256):
        errors.append(f"{label}: invalid sha256 {expected_sha256!r}")
        return None
    if not isinstance(expected_entries, list) or not all(isinstance(x, str) for x in expected_entries):
        errors.append(f"{label}: invalid entries list")
        return None

    zpath = staging_dir / expected_filename
    if zpath.is_symlink():
        errors.append(f"{label}: archive is a symlink ({expected_filename})")
        return None
    if not zpath.is_file():
        errors.append(f"{label}: archive missing ({expected_filename})")
        return None

    actual_sha, actual_size = sha256_file(zpath)
    if actual_size != expected_size:
        errors.append(f"{label}: size mismatch for {expected_filename} (expected {expected_size}, got {actual_size})")
    if actual_sha != expected_sha256.lower():
        errors.append(f"{label}: sha256 mismatch for {expected_filename} (expected {expected_sha256.lower()}, got {actual_sha})")

    try:
        with zipfile.ZipFile(zpath, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                errors.append(f"{label}: corrupt zip member {bad!r} in {expected_filename}")
                return None
            names = zf.namelist()
            if len(names) != len(set(names)):
                errors.append(f"{label}: duplicate member names in {expected_filename}")
            for name in names:
                try:
                    _validate_arcname(name)
                except ReleasePackError as exc:
                    errors.append(f"{label}: {exc}")
            if names != sorted(names):
                errors.append(f"{label}: zip members in {expected_filename} are not in deterministic sorted order")
            if names != list(expected_entries):
                errors.append(f"{label}: zip members in {expected_filename} do not match index entries")
    except (zipfile.BadZipFile, zlib.error, EOFError, OSError) as exc:
        errors.append(f"{label}: bad zip file {expected_filename}: {exc}")
        return None

    return zpath


def verify_staging_dir(
    staging_dir: Path,
    pubkey_hex: str,
    *,
    ed25519_backend: str = "auto",
    production: bool = False,
    enforce_pinned_key: bool = True,
    expected_repo: Optional[str] = None,
    expected_platform: Optional[str] = None,
    allow_loopback_urls: bool = False,
    require_native_binaries: bool = True,
    allow_partial_modules: bool = False,
    repo_root: Optional[Path] = None,
    core_bin: Optional[Path] = None,
    linux_installer: Optional[Path] = None,
    enforce_version_consistency: bool = True,
    readonly_snapshot: bool = False,
    expected_core_version: Optional[str] = None,
    expected_build_id: Optional[str] = None,
) -> VerifyResult:
    """Fail-closed verification of a local dry-run or production release staging directory (A16 / L1 P0-04 / P0-05).

    Enforces FULL production policy whenever EITHER ``production=True`` is requested OR the
    observed ``index.json`` declares ``channel == "production"`` (never silently applying
    dry-run or disabled-check policy to a production index!).
    """
    staging_dir = Path(staging_dir)
    chosen_backend = _select_ed25519_backend(ed25519_backend)
    res = VerifyResult(
        ok=False,
        staging_dir=staging_dir,
        ed25519_backend=chosen_backend,
        test_mode=bool(
            (not production)
            or (not enforce_pinned_key)
            or allow_partial_modules
            or (not require_native_binaries)
            or (not enforce_version_consistency)
            or allow_loopback_urls
        ),
    )

    if not isinstance(pubkey_hex, str) or not _HEX64_RE.match(pubkey_hex.strip()):
        res.errors.append("pubkey must be a 64-character hex-encoded Ed25519 public key")
        return res
    norm_pubkey_hex = pubkey_hex.strip().lower()
    pubkey_bytes = bytes.fromhex(norm_pubkey_hex)

    try:
        if not staging_dir.is_dir() or staging_dir.is_symlink():
            res.errors.append(f"staging directory does not exist: {staging_dir}")
            return res
    except OSError as exc:
        res.errors.append(f"unable to inspect staging directory {staging_dir}: {exc}")
        return res

    # I01 / N23: Resolve .current-generation ONCE and hold a shared reader lease across the ENTIRE verification!
    try:
        with acquire_stage_generation_lease(staging_dir, readonly_snapshot=readonly_snapshot) as resolved_stage_dir:
            return _verify_staging_dir_resolved(
                resolved_stage_dir,
                res=res,
                norm_pubkey_hex=norm_pubkey_hex,
                pubkey_bytes=pubkey_bytes,
                chosen_backend=chosen_backend,
                ed25519_backend=ed25519_backend,
                production=production,
                enforce_pinned_key=enforce_pinned_key,
                expected_repo=expected_repo,
                expected_platform=expected_platform,
                allow_loopback_urls=allow_loopback_urls,
                require_native_binaries=require_native_binaries,
                allow_partial_modules=allow_partial_modules,
                repo_root=repo_root,
                core_bin=core_bin,
                linux_installer=linux_installer,
                enforce_version_consistency=enforce_version_consistency,
                readonly_snapshot=readonly_snapshot,
                expected_core_version=expected_core_version,
                expected_build_id=expected_build_id,
            )
    except (ReleasePackError, OSError) as exc:
        res.errors.append(str(exc))
        return res


def _verify_staging_dir_resolved(
    staging_dir: Path,
    *,
    res: VerifyResult,
    norm_pubkey_hex: str,
    pubkey_bytes: bytes,
    chosen_backend: str,
    ed25519_backend: str,
    production: bool,
    enforce_pinned_key: bool,
    expected_repo: Optional[str],
    expected_platform: Optional[str],
    allow_loopback_urls: bool,
    require_native_binaries: bool,
    allow_partial_modules: bool,
    repo_root: Optional[Path],
    core_bin: Optional[Path],
    linux_installer: Optional[Path],
    enforce_version_consistency: bool,
    readonly_snapshot: bool = False,
    expected_core_version: Optional[str] = None,
    expected_build_id: Optional[str] = None,
) -> VerifyResult:

    index_path = staging_dir / "index.json"
    sig_path = staging_dir / "index.json.sig"
    if index_path.is_symlink() or not index_path.is_file():
        res.errors.append("missing or invalid index.json")
        return res
    if sig_path.is_symlink() or not sig_path.is_file():
        res.errors.append("missing or invalid index.json.sig")
        return res

    raw_index_bytes = index_path.read_bytes()
    try:
        raw_index_text = raw_index_bytes.decode("utf-8")
        doc = cr.strict_json_loads(raw_index_text)
    except (UnicodeDecodeError, ValueError) as exc:
        res.errors.append(f"index.json parse failed: {exc}")
        return res

    if not isinstance(doc, dict):
        res.errors.append("index.json must be a JSON object")
        return res

    # Fail closed on any raw byte modification to index.json (even whitespace).
    if raw_index_bytes != render_index_json(doc):
        res.errors.append("index.json raw bytes differ from canonical rendered format (possible tampering)")

    # Validate top-level schema fields and auto-enforce production policy when observed channel is production (L1 P0-04).
    schema_ver = doc.get("schema")
    if schema_ver not in ri.SUPPORTED_INDEX_SCHEMAS:
        res.errors.append(f"unsupported index schema: {schema_ver!r}")
    if not isinstance(doc.get("dry_run"), bool):
        res.errors.append("index.json missing boolean dry_run field")
    observed_channel = str(doc.get("channel") or "").strip()
    res.channel = observed_channel
    observed_production = (observed_channel == ri.PRODUCTION_CHANNEL)
    effective_production = bool(production or observed_production)
    res.test_mode = bool(
        (not effective_production)
        or (not enforce_pinned_key)
        or allow_partial_modules
        or (not require_native_binaries)
        or (not enforce_version_consistency)
        or allow_loopback_urls
    )

    if effective_production:
        if doc.get("dry_run") is not False:
            res.errors.append("production verification rejects dry_run=true index")
        if observed_channel != ri.PRODUCTION_CHANNEL:
            res.errors.append(f"production verification rejects channel={doc.get('channel')!r}")
        if doc.get("ephemeral_key") is True:
            res.errors.append("production verification rejects ephemeral_key=true")
        if doc.get("repo_id") != PUBLIC_REPO_ID:
            res.errors.append(f"production verification requires repo_id={PUBLIC_REPO_ID}")
        if allow_partial_modules:
            res.errors.append("production channel verification cannot allow --allow-partial-modules")
        if not require_native_binaries:
            res.errors.append("production channel verification cannot disable native binary magic enforcement")
        if not enforce_version_consistency:
            res.errors.append("production channel verification cannot disable version consistency enforcement")
        if allow_loopback_urls:
            res.errors.append("production channel verification cannot allow loopback URLs")
        key_id_val = str(doc.get("key_id") or "").strip()
        if not key_id_val:
            res.errors.append("production verification requires non-empty key_id")
        elif enforce_pinned_key:
            from maya_app.install.repo_identity import PINNED_RELEASE_PUBLIC_KEYS

            pinned_hex = PINNED_RELEASE_PUBLIC_KEYS.get(key_id_val)
            if not pinned_hex:
                res.errors.append(f"production verification: key_id {key_id_val!r} is not in PINNED_RELEASE_PUBLIC_KEYS")
            elif pinned_hex.lower() != norm_pubkey_hex:
                res.errors.append(
                    f"production verification: supplied pubkey does not match pinned key for {key_id_val!r}"
                )
        else:
            res.errors.append("production channel verification cannot disable pinned key enforcement")
    try:
        version = validate_version(doc.get("version", ""))
        platform_id = ri.normalize_platform_id(doc.get("platform", "")) if effective_production else validate_platform(doc.get("platform", ""))
        abi_major, abi_minor, _ = validate_abi_semver(doc.get("abi_semver", ""))
    except (ReleasePackError, ri.ReleaseIndexError) as exc:
        res.errors.append(str(exc))
        return res

    res.version = version
    res.platform = platform_id
    res.abi_semver = str(doc.get("abi_semver", ""))

    mod_abi = doc.get("module_abi")
    if (
        not isinstance(mod_abi, dict)
        or mod_abi.get("major") != abi_major
        or mod_abi.get("minor") != abi_minor
        or abi_major != MODULE_ABI_MAJOR
        or abi_minor > MODULE_ABI_MINOR
    ):
        res.errors.append(f"incompatible or inconsistent module_abi: {mod_abi!r}")
    if doc.get("backend_abi_major") != BACKEND_ABI_MAJOR:
        res.errors.append(f"incompatible backend_abi_major: {doc.get('backend_abi_major')!r}")
    if doc.get("signature_algorithm") != "ed25519":
        res.errors.append(f"unsupported signature_algorithm: {doc.get('signature_algorithm')!r}")

    doc_pub = doc.get("public_key")
    if not isinstance(doc_pub, str) or doc_pub.lower() != norm_pubkey_hex:
        res.errors.append("index.json public_key does not match supplied --pubkey")

    doc_sig = doc.get("signature")
    try:
        sig_file_text = sig_path.read_bytes().decode("ascii")
    except UnicodeDecodeError:
        res.errors.append("index.json.sig is not valid ASCII")
        sig_file_text = ""
    sig_file_stripped = sig_file_text.strip()
    if not isinstance(doc_sig, str) or not _HEX128_RE.match(doc_sig):
        res.errors.append("index.json signature field is missing or malformed")
    if not _HEX128_RE.match(sig_file_stripped) or sig_file_text not in (sig_file_stripped, sig_file_stripped + "\n"):
        res.errors.append("index.json.sig is malformed")
    if isinstance(doc_sig, str) and doc_sig.lower() != sig_file_stripped.lower():
        res.errors.append("index.json embedded signature does not match index.json.sig")

    if isinstance(doc_sig, str) and _HEX128_RE.match(doc_sig):
        payload_bytes = canonical_unsigned_bytes(doc)
        sig_bytes = bytes.fromhex(doc_sig)
        if not ed25519_verify(pubkey_bytes, payload_bytes, sig_bytes, backend=chosen_backend):
            res.errors.append("Ed25519 signature verification FAILED")
        else:
            try:
                verify_platform_index_files(staging_dir, doc)
            except (ReleasePackError, OSError) as exc:
                res.errors.append(str(exc))

    # L1 P0-04: In effective production mode, ALWAYS run the SAME consumer ri.verify_release_index verifier!
    if effective_production:
        from maya_app.install.repo_identity import PINNED_RELEASE_PUBLIC_KEYS

        pin_failed = any("pinned key" in e for e in res.errors)
        if not pin_failed:
            trust_map = dict(PINNED_RELEASE_PUBLIC_KEYS)
            try:
                ri.verify_release_index(
                    doc,
                    public_key=trust_map,
                    production=True,
                    expected_platform=(expected_platform or platform_id),
                    expected_repo=(expected_repo or CANONICAL_REPO_SLUG),
                    engine_abi=(abi_major, abi_minor),
                    allow_loopback_urls=allow_loopback_urls,
                    force_pure_python=(chosen_backend == "pure"),
                    require_all_in_scope_models=True,
                )
            except Exception as exc:
                res.errors.append(f"consumer verify_release_index failed: {exc}")

    expected_zips: set[str] = set()

    # Schema v2 unified format: inspect ALL versions declared in core, packs, modules, app, and releases (L1 P0-05).
    if schema_ver == ri.RELEASE_INDEX_SCHEMA_VERSION:
        try:
            eff_build_mode = ri.extract_core_build_mode(doc, version)
        except ri.ReleaseIndexError as exc:
            res.errors.append(str(exc))
            eff_build_mode = ri.CORE_BUILD_MODE_MODULAR
        is_builtin_stage = eff_build_mode == ri.CORE_BUILD_MODE_BUILTIN
        core_sec = doc.get("core")
        if not isinstance(core_sec, dict) or version not in core_sec or not isinstance(core_sec[version], dict):
            res.errors.append("schema v2 index missing core[version] entry")
        else:
            for cver, cmeta in sorted(core_sec.items()):
                if cver == "latest":
                    if str(cmeta or "") != version:
                        res.errors.append(f"core.latest {cmeta!r} != top-level version {version!r}")
                    continue
                if not isinstance(cmeta, dict):
                    res.errors.append(f"core[{cver}] must be an object")
                    continue
                if str(cmeta.get("version") or "") != cver:
                    res.errors.append(f"core[{cver}].version {cmeta.get('version')!r} != {cver!r}")
                try:
                    cver_mode = ri.extract_core_build_mode(doc, cver)
                except ri.ReleaseIndexError as exc:
                    res.errors.append(f"core[{cver}]: {exc}")
                    cver_mode = ri.CORE_BUILD_MODE_MODULAR
                cver_is_builtin = cver_mode == ri.CORE_BUILD_MODE_BUILTIN
                cver_builtin_models: Tuple[str, ...] = ()
                try:
                    cver_builtin_models = ri.extract_builtin_models(
                        doc,
                        cver,
                        require_for_builtin=(effective_production and cver_is_builtin),
                    )
                except ri.ReleaseIndexError as exc:
                    res.errors.append(f"core[{cver}]: {exc}")
                want_name = f"maya-core-{cver}-{platform_id}.zip"
                if cmeta.get("filename") != want_name:
                    res.errors.append(f"core[{cver}] filename mismatch: expected {want_name!r}, got {cmeta.get('filename')!r}")
                expected_zips.add(want_name)
                ezip = _verify_zip_file(
                    staging_dir,
                    expected_filename=str(cmeta.get("filename", "")),
                    expected_size=cmeta.get("size"),
                    expected_sha256=cmeta.get("sha256"),
                    expected_entries=cmeta.get("entries"),
                    label=f"core@{cver}",
                    errors=res.errors,
                )
                if ezip is not None:
                    res.checked_archives += 1
                    with zipfile.ZipFile(ezip, "r") as zf:
                        names = set(zf.namelist())
                        if "LICENSE" not in names or "LICENSES.md" not in names:
                            res.errors.append(f"core@{cver} archive missing LICENSE or LICENSES.md")
                        elif not zf.read("LICENSE").strip() or not zf.read("LICENSES.md").strip():
                            res.errors.append(f"core@{cver} archive LICENSE or LICENSES.md is empty")
                        if effective_production:
                            for notice_arc, notice_src in REQUIRED_CORE_NOTICE_MAP:
                                if notice_arc not in names:
                                    res.errors.append(
                                        f"core@{cver} archive missing required notice {notice_arc!r} (from {notice_src})"
                                    )
                                elif not zf.read(notice_arc).strip():
                                    res.errors.append(f"core@{cver} archive notice {notice_arc!r} is empty")
                            for sdk_hdr in REQUIRED_SDK_HEADERS:
                                hdr_arc = f"include/maya/{sdk_hdr}"
                                if hdr_arc not in names:
                                    res.errors.append(f"core@{cver} archive missing required SDK header {hdr_arc!r}")
                                elif not zf.read(hdr_arc).strip():
                                    res.errors.append(f"core@{cver} archive SDK header {hdr_arc!r} is empty")
                            cat_arc = f"modules/{ri.PRODUCTION_CATALOGUE_FILENAME}"
                            if cat_arc not in names:
                                if not cver_is_builtin:
                                    res.errors.append(f"core@{cver} archive missing required {cat_arc!r} (R4-P0-01)")
                            else:
                                try:
                                    cat_raw = _read_zip_member_bounded(
                                        zf,
                                        cat_arc,
                                        max_bytes=ri.CATALOGUE_MAX_BYTES,
                                        label=f"core@{cver}",
                                    )
                                    if not cat_raw:
                                        raise ValueError(f"{cat_arc} is empty")
                                    cat_doc = cr.strict_json_loads(cat_raw.decode("utf-8", errors="strict"))
                                    ri.validate_production_catalogue_doc(cat_doc)
                                except Exception as cexc:
                                    res.errors.append(f"core@{cver} archive invalid {cat_arc!r}: {cexc}")
                        if "core_manifest.json" not in names:
                            res.errors.append(f"core@{cver} archive missing core_manifest.json")
                        else:
                            try:
                                cm_raw = _read_zip_member_bounded(
                                    zf,
                                    "core_manifest.json",
                                    max_bytes=ri.CATALOGUE_MAX_BYTES,
                                    label=f"core@{cver}",
                                )
                                cm_doc = cr.strict_json_loads(cm_raw.decode("utf-8"))
                                if not isinstance(cm_doc, dict) or str(cm_doc.get("version") or "") != cver:
                                    res.errors.append(f"core@{cver} core_manifest.json version mismatch")
                                if "core_build_mode" in cm_doc and cm_doc.get("core_build_mode") is not None:
                                    cm_mode = ri.normalize_core_build_mode(cm_doc.get("core_build_mode"))
                                    if cm_mode != cver_mode:
                                        res.errors.append(
                                            f"core@{cver} core_manifest.json core_build_mode {cm_mode!r} != signed index {cver_mode!r}"
                                        )
                                elif effective_production and cver_is_builtin:
                                    res.errors.append(
                                        f"core@{cver} core_manifest.json must positively declare core_build_mode='builtin'"
                                    )
                                if cver_is_builtin:
                                    cm_bm_raw = cm_doc.get("builtin_models")
                                    if cm_bm_raw is None:
                                        if effective_production:
                                            res.errors.append(
                                                f"core@{cver} core_manifest.json must declare non-empty builtin_models for built-in core"
                                            )
                                    else:
                                        cm_bm = ri.normalize_builtin_models(
                                            cm_bm_raw,
                                            core_build_mode=cver_mode,
                                            require_non_empty_for_builtin=effective_production,
                                        )
                                        if cver_builtin_models and cm_bm != cver_builtin_models:
                                            res.errors.append(
                                                f"core@{cver} core_manifest.json builtin_models {list(cm_bm)!r} != signed index {list(cver_builtin_models)!r}"
                                            )
                                elif "builtin_models" in cm_doc and cm_doc.get("builtin_models"):
                                    res.errors.append(
                                        f"core@{cver} modular core_manifest.json cannot declare builtin_models"
                                    )
                                ep_name = str(cm_doc.get("entrypoint") or "")
                                if not ep_name or ep_name not in names:
                                    res.errors.append(f"core@{cver} archive missing declared entrypoint {ep_name!r}")
                                elif cmeta.get("entrypoint") and str(cmeta.get("entrypoint")) != ep_name:
                                    res.errors.append(f"core@{cver} index entrypoint {cmeta.get('entrypoint')!r} != manifest {ep_name!r}")
                                elif effective_production:
                                    ep_bytes = zf.read(ep_name)
                                    if not ep_bytes or ri.is_placeholder_payload(ep_bytes):
                                        res.errors.append(f"core@{cver} entrypoint {ep_name!r} is empty or placeholder")
                                    elif require_native_binaries and not ri.has_native_binary_magic(ep_bytes, platform_id):
                                        res.errors.append(f"core@{cver} entrypoint {ep_name!r} lacks native magic for {platform_id}")
                            except Exception as exc:
                                res.errors.append(f"core@{cver} core_manifest.json invalid: {exc}")
                        if "include/maya/module_abi.h" not in names:
                            res.errors.append(f"core@{cver} archive missing SDK headers under include/maya/")

        packs_sec = doc.get("packs")
        if not isinstance(packs_sec, dict):
            res.errors.append("index.json missing packs object")
        else:
            if effective_production and not packs_sec:
                res.errors.append("production verification requires at least one verified GPU backend pack")
            for backend_id, pvers in sorted(packs_sec.items()):
                if not ri.is_allowed_backend_id(backend_id):
                    res.errors.append(f"packs.{backend_id}: unsupported backend pack")
                    continue
                if not isinstance(pvers, dict) or version not in pvers or not isinstance(pvers[version], dict):
                    res.errors.append(f"packs.{backend_id}: missing version {version!r}")
                    continue
                for pver, pmeta in sorted(pvers.items()):
                    if pver == "latest":
                        if str(pmeta or "") != version:
                            res.errors.append(f"packs.{backend_id}.latest {pmeta!r} != {version!r}")
                        continue
                    if not isinstance(pmeta, dict):
                        res.errors.append(f"packs.{backend_id}[{pver}] must be an object")
                        continue
                    if str(pmeta.get("version") or "") != pver:
                        res.errors.append(f"packs.{backend_id}[{pver}].version mismatch")
                    want_name = f"maya-pack-{backend_id}-{pver}-{platform_id}.zip"
                    expected_zips.add(want_name)
                    pzip = _verify_zip_file(
                        staging_dir,
                        expected_filename=str(pmeta.get("filename", "")),
                        expected_size=pmeta.get("size"),
                        expected_sha256=pmeta.get("sha256"),
                        expected_entries=pmeta.get("entries"),
                        label=f"pack:{backend_id}@{pver}",
                        errors=res.errors,
                    )
                    if pzip is not None:
                        res.checked_archives += 1
                        if backend_id not in res.checked_packs:
                            res.checked_packs.append(backend_id)
                        with zipfile.ZipFile(pzip, "r") as zf:
                            pnames = zf.namelist()
                            pref = f"packs/{backend_id}/"
                            pm_arc = f"{pref}pack_manifest.json"
                            declared_lib_arc: Optional[str] = None
                            if pm_arc not in pnames:
                                res.errors.append(f"pack:{backend_id}@{pver}: missing {pm_arc}")
                            else:
                                avail_rels = {n[len(pref):] for n in pnames if n.startswith(pref)}
                                try:
                                    pm_raw = _read_zip_member_bounded(
                                        zf,
                                        pm_arc,
                                        max_bytes=ri.CATALOGUE_MAX_BYTES,
                                        label=f"pack:{backend_id}@{pver}",
                                    )
                                    decl_rel = _validate_pack_manifest_bytes(
                                        pm_raw,
                                        backend_id=backend_id,
                                        version=pver,
                                        platform_id=platform_id,
                                        available_rel_files=avail_rels,
                                        origin=f"{want_name}!{pm_arc}",
                                    )
                                    declared_lib_arc = f"{pref}{decl_rel}"
                                    if pmeta.get("library") != declared_lib_arc:
                                        res.errors.append(
                                            f"pack:{backend_id}@{pver}: index library {pmeta.get('library')!r} != manifest declared {declared_lib_arc!r}"
                                        )
                                except ReleasePackError as exc:
                                    res.errors.append(str(exc))
                            lib_members = [n for n in pnames if n.lower().endswith(_LIB_SUFFIXES)]
                            if not lib_members:
                                res.errors.append(f"pack:{backend_id}@{pver}: missing native library")
                            elif effective_production:
                                check_libs = [declared_lib_arc] if (declared_lib_arc and declared_lib_arc in pnames) else lib_members
                                for lm in sorted(set(lib_members) | set(check_libs)):
                                    ldata = zf.read(lm)
                                    if not ldata or ri.is_placeholder_payload(ldata):
                                        res.errors.append(f"pack:{backend_id}@{pver}: placeholder or empty library {lm!r}")
                                    elif require_native_binaries and not ri.has_native_binary_magic(ldata, platform_id):
                                        res.errors.append(f"pack:{backend_id}@{pver}: library {lm!r} lacks native magic for {platform_id}")

        mods_sec = doc.get("modules")
        if not isinstance(mods_sec, dict):
            res.errors.append("index.json missing modules object")
        else:
            # L1 P0-05 / M1: Full modular production release MUST reconcile ALL 6 declared in-scope models!
            if effective_production and not allow_partial_modules:
                declared_scope = doc.get("in_scope_models")
                if not isinstance(declared_scope, list) or sorted(declared_scope) != sorted(IN_SCOPE_MODELS):
                    res.errors.append(
                        f"production index in_scope_models {declared_scope!r} != {list(IN_SCOPE_MODELS)!r}"
                    )
                if not is_builtin_stage or mods_sec:
                    missing_mods = sorted(set(IN_SCOPE_MODELS) - set(mods_sec.keys()))
                    if missing_mods:
                        res.errors.append(
                            f"production release missing staged module archive(s) for declared model(s): {', '.join(missing_mods)}"
                        )
            for mod_id, mvers in sorted(mods_sec.items()):
                try:
                    validate_in_scope_model_id(mod_id)
                except ReleasePackError as exc:
                    res.errors.append(f"modules.{mod_id}: {exc}")
                    continue
                if not isinstance(mvers, dict) or version not in mvers or not isinstance(mvers[version], dict):
                    res.errors.append(f"modules.{mod_id}: missing version {version!r}")
                    continue
                for mver, mmeta in sorted(mvers.items()):
                    if mver == "latest":
                        if str(mmeta or "") != version:
                            res.errors.append(f"modules.{mod_id}.latest {mmeta!r} != {version!r}")
                        continue
                    if not isinstance(mmeta, dict):
                        res.errors.append(f"modules.{mod_id}[{mver}] must be an object")
                        continue
                    if str(mmeta.get("version") or "") != mver:
                        res.errors.append(f"modules.{mod_id}[{mver}].version mismatch")
                    want_name = f"maya-module-{mod_id}-{mver}-{platform_id}.zip"
                    expected_zips.add(want_name)
                    mzip = _verify_zip_file(
                        staging_dir,
                        expected_filename=str(mmeta.get("filename", "")),
                        expected_size=mmeta.get("size"),
                        expected_sha256=mmeta.get("sha256"),
                        expected_entries=mmeta.get("entries"),
                        label=f"module:{mod_id}@{mver}",
                        errors=res.errors,
                    )
                    if mzip is not None:
                        res.checked_archives += 1
                        if mod_id not in res.checked_modules:
                            res.checked_modules.append(mod_id)
                        with zipfile.ZipFile(mzip, "r") as zf:
                            names = zf.namelist()
                            file_names = [n for n in names if not n.endswith("/")]
                            all_manifests = sorted(
                                n for n in file_names if n == "manifest.json" or n.endswith("/manifest.json")
                            )
                            nested_manifest = f"modules/{mod_id}/manifest.json"
                            declared_mod_lib: Optional[str] = None
                            if not all_manifests:
                                res.errors.append(f"module:{mod_id}@{mver}: missing manifest.json")
                            elif len(all_manifests) > 1:
                                res.errors.append(
                                    f"module:{mod_id}@{mver}: ambiguous archive has multiple manifests: {all_manifests!r}"
                                )
                            elif all_manifests[0] not in ("manifest.json", nested_manifest):
                                res.errors.append(
                                    f"module:{mod_id}@{mver}: manifest at unsupported path {all_manifests[0]!r} "
                                    f"(expected 'manifest.json' or '{nested_manifest}')"
                                )
                            else:
                                manifest_arc = all_manifests[0]
                                try:
                                    mraw = _read_zip_member_bounded(
                                        zf,
                                        manifest_arc,
                                        max_bytes=ri.CATALOGUE_MAX_BYTES,
                                        label=f"module:{mod_id}@{mver}",
                                    )
                                except ReleasePackError as exc:
                                    res.errors.append(str(exc))
                                    mraw = None
                                if mraw is not None:
                                    if sha256_bytes(mraw) != mmeta.get("manifest_sha256"):
                                        res.errors.append(f"module:{mod_id}@{mver}: manifest_sha256 mismatch")
                                    mod_prefix = f"modules/{mod_id}/" if manifest_arc == nested_manifest else ""
                                    # L1 P0-05: Keep ONLY members belonging strictly to ONE manifest root; reject any
                                    # files outside modules/<id>/ on nested archives (preventing cross-root combination!).
                                    if mod_prefix:
                                        stray_outside = sorted(n for n in file_names if not n.startswith(mod_prefix))
                                        if stray_outside:
                                            res.errors.append(
                                                f"module:{mod_id}@{mver}: nested archive mixes file(s) outside '{mod_prefix}': {stray_outside[:4]!r}"
                                            )
                                        avail_mod_rels = {
                                            n[len(mod_prefix):]
                                            for n in file_names
                                            if n.startswith(mod_prefix) and len(n) > len(mod_prefix)
                                        }
                                    else:
                                        nested_libs = sorted(
                                            n for n in file_names if "/" in n and n.lower().endswith((".so", ".dll", ".dylib"))
                                        )
                                        if nested_libs:
                                            res.errors.append(
                                                f"module:{mod_id}@{mver}: root archive contains nested library outside manifest root: {nested_libs[:4]!r}"
                                            )
                                        nested_subdirs = sorted(n for n in file_names if "/" in n)
                                        if nested_subdirs:
                                            res.errors.append(
                                                f"module:{mod_id}@{mver}: R4-P0-01 forbids subdirectories inside direct-child module archive: {nested_subdirs[:4]!r}"
                                            )
                                        avail_mod_rels = set(file_names)
                                    if mod_prefix:
                                        nested_in_mod = sorted(r for r in avail_mod_rels if "/" in r)
                                        if nested_in_mod:
                                            res.errors.append(
                                                f"module:{mod_id}@{mver}: R4-P0-01 forbids nested subdirectories under '{mod_prefix}': {nested_in_mod[:4]!r}"
                                            )
                                    try:
                                        _man, decl_lib = _validate_module_manifest_inventory(
                                            mraw,
                                            module_id=mod_id,
                                            available_rel_files=avail_mod_rels,
                                            origin=f"{want_name}!{manifest_arc}",
                                            platform_id=platform_id,
                                            require_build_id=effective_production,
                                        )
                                        declared_mod_lib = f"{mod_prefix}{decl_lib}"
                                        idx_lib = str(mmeta.get("library") or "").strip()
                                        if not idx_lib or idx_lib != decl_lib:
                                            res.errors.append(
                                                f"module:{mod_id}@{mver}: index library {idx_lib!r} != manifest/archive library {decl_lib!r}"
                                            )
                                    except ReleasePackError as exc:
                                        res.errors.append(str(exc))
                            # L1 P0-05: Require the EXACT prefixed library member for the chosen manifest root
                            # with ZERO fallback to other library members in the archive!
                            if declared_mod_lib is None or declared_mod_lib not in names:
                                if not any(f"module:{mod_id}@{mver}:" in e for e in res.errors):
                                    res.errors.append(
                                        f"module:{mod_id}@{mver}: missing exact expected library member {declared_mod_lib!r}"
                                    )
                            elif effective_production:
                                ldata = zf.read(declared_mod_lib)
                                if not ldata or ri.is_placeholder_payload(ldata):
                                    res.errors.append(f"module:{mod_id}@{mver}: placeholder or empty library {declared_mod_lib!r}")
                                elif require_native_binaries and not ri.has_native_binary_magic(ldata, platform_id):
                                    res.errors.append(
                                        f"module:{mod_id}@{mver}: library {declared_mod_lib!r} lacks native magic for {platform_id}"
                                    )

        # L1 P0-05 / M1: Verify EVERY modular production release version compatibility map includes ALL 6 required modules!
        if effective_production:
            rel_sec = doc.get("releases")
            if not isinstance(rel_sec, dict) or version not in rel_sec or not isinstance(rel_sec[version], dict):
                res.errors.append(f"production index missing releases[{version!r}] compatibility map")
            else:
                for rver, rmeta in sorted(rel_sec.items()):
                    if not isinstance(rmeta, dict):
                        res.errors.append(f"releases[{rver!r}] must be an object")
                        continue
                    try:
                        rver_mode = ri.extract_core_build_mode(doc, str(rver))
                    except ri.ReleaseIndexError as exc:
                        res.errors.append(f"releases[{rver!r}]: {exc}")
                        rver_mode = ri.CORE_BUILD_MODE_MODULAR
                    rmods = rmeta.get("modules")
                    if not isinstance(rmods, dict):
                        res.errors.append(f"releases[{rver!r}].modules must be an object")
                        continue
                    if rver_mode != ri.CORE_BUILD_MODE_BUILTIN or rmods:
                        missing_rel_mods = sorted(set(IN_SCOPE_MODELS) - set(rmods.keys()))
                        if missing_rel_mods:
                            res.errors.append(
                                f"production release {rver!r} compatibility map missing in-scope model(s): {', '.join(missing_rel_mods)}"
                            )
                    for mid, mver_ref in sorted(rmods.items()):
                        if (
                            not isinstance(mods_sec, dict)
                            or mid not in mods_sec
                            or not isinstance(mods_sec.get(mid), dict)
                            or str(mver_ref) not in mods_sec[mid]
                        ):
                            res.errors.append(
                                f"production release {rver!r} compatibility map references unverified module {mid!r}@{mver_ref!r}"
                            )

        # A18 / A28 / L1 P0-04 / P0-05: Make signed app archive MANDATORY in production and validate via shared canonical validator!
        app_sec = doc.get("app")
        if effective_production and (not isinstance(app_sec, dict) or version not in app_sec or not isinstance(app_sec[version], dict)):
            res.errors.append("production verification requires signed app[version] archive")
        elif isinstance(app_sec, dict):
            from maya_app.resources import validate_app_zip

            for aver, ameta in sorted(app_sec.items()):
                if aver == "latest":
                    if str(ameta or "") != version:
                        res.errors.append(f"app.latest {ameta!r} != {version!r}")
                    continue
                if not isinstance(ameta, dict):
                    res.errors.append(f"app[{aver}] must be an object")
                    continue
                if str(ameta.get("version") or "") != aver:
                    res.errors.append(f"app[{aver}].version mismatch")
                expected_zips.add(str(ameta.get("filename", "")))
                azip = _verify_zip_file(
                    staging_dir,
                    expected_filename=str(ameta.get("filename", "")),
                    expected_size=ameta.get("size"),
                    expected_sha256=ameta.get("sha256"),
                    expected_entries=ameta.get("entries"),
                    label=f"app@{aver}",
                    errors=res.errors,
                )
                if azip is not None:
                    res.checked_archives += 1
                    with zipfile.ZipFile(azip, "r") as zf:
                        ares = validate_app_zip(
                            zf,
                            label=f"app@{aver}",
                            expected_version=aver,
                            is_wheel_file=azip.name.lower().endswith(".whl"),
                            check_record_hashes=True,
                            extract_hashes=False,
                        )
                        if not ares["ok"]:
                            res.errors.extend(ares["errors"])

        actual_zips = {p.name for p in staging_dir.iterdir() if p.suffix in (".zip", ".whl")}
        extras = sorted(actual_zips - expected_zips)
        if extras:
            res.errors.append(f"unindexed extra zip files in staging dir: {', '.join(extras)}")
        if effective_production and enforce_version_consistency and not res.errors:
            from tools.check_version_consistency import check_version_consistency
            from maya_app.install.repo_identity import PINNED_RELEASE_PUBLIC_KEYS

            trust_map = dict(PINNED_RELEASE_PUBLIC_KEYS)
            eff_repo = repo_root or REPO_ROOT
            target_plat = expected_platform or platform_id
            guard_cm: Any = contextlib.nullcontext()
            eff_bv: Optional[str] = None
            if expected_core_version is not None:
                try:
                    eff_bv = validate_version(expected_core_version)
                    if eff_bv != version:
                        raise ReleasePackError(
                            f"--expected-core-version {eff_bv!r} != staged version {version!r}"
                        )
                    if _is_cross_os_target(target_plat):
                        if core_bin is None:
                            raise ReleasePackError(
                                "cross-OS --verify with --expected-core-version requires --core-bin"
                            )
                        eff_bid = (
                            expected_build_id.strip()
                            if isinstance(expected_build_id, str) and expected_build_id.strip()
                            else compute_q4_pack_build_id(eff_repo)
                        )
                        _validate_cross_os_core_binary(
                            Path(core_bin),
                            platform_id=target_plat,
                            version=version,
                            expected_core_version=eff_bv,
                            expected_build_id=eff_bid,
                        )
                        guard_cm = _cross_os_version_probe_guard(Path(core_bin), eff_bv)
                except ReleasePackError as exc:
                    res.errors.append(str(exc))

            if not res.errors:
                # A16 / L1 P2-01: Require BOTH passed=True AND release_approved=True!
                with guard_cm:
                    vc = check_version_consistency(
                        eff_repo,
                        staged_release_dir=staging_dir,
                        public_key=trust_map,
                        expected_platform=target_plat,
                        allow_loopback_urls=allow_loopback_urls,
                        core_bin=core_bin,
                        linux_installer_path=linux_installer,
                        binary_version=eff_bv,
                        release_gate=True,
                        production_index=True,
                        readonly_snapshot=readonly_snapshot,
                    )
                if not (vc["passed"] and vc.get("release_approved")):
                    for vf in vc.get("findings") or []:
                        res.errors.append(f"version_consistency: {vf.get('error')}")
                    if not vc.get("findings"):
                        res.errors.append(
                            "version_consistency: release_approved=False (production policy, native binary, or full app inventory not met)"
                        )
        res.ok = not res.errors
        return res

    # Verify engine archive.
    engine_meta = doc.get("engine")
    if not isinstance(engine_meta, dict):
        res.errors.append("index.json missing engine object")
    else:
        want_engine_name = f"maya-core-{version}-{platform_id}.zip"
        if engine_meta.get("filename") != want_engine_name:
            res.errors.append(f"engine filename mismatch: expected {want_engine_name!r}, got {engine_meta.get('filename')!r}")
        expected_zips.add(want_engine_name)
        ezip = _verify_zip_file(
            staging_dir,
            expected_filename=str(engine_meta.get("filename", "")),
            expected_size=engine_meta.get("size"),
            expected_sha256=engine_meta.get("sha256"),
            expected_entries=engine_meta.get("entries"),
            label="engine",
            errors=res.errors,
        )
        if ezip is not None:
            res.checked_archives += 1
            with zipfile.ZipFile(ezip, "r") as zf:
                names = set(zf.namelist())
                if "LICENSE" not in names or "LICENSES.md" not in names:
                    res.errors.append("engine archive missing LICENSE or LICENSES.md")
                if not any(n.startswith("bin/") for n in names):
                    res.errors.append("engine archive missing bin/<engine> executable")
                if "include/maya/module_abi.h" not in names or not any(
                    n.startswith("include/maya/") and n.endswith(".h") for n in names
                ):
                    res.errors.append("engine archive missing SDK headers under include/maya/*.h")

    # Verify backend packs.
    packs_meta = doc.get("packs")
    if not isinstance(packs_meta, dict):
        res.errors.append("index.json missing packs object")
    else:
        for backend_id, pmeta in sorted(packs_meta.items()):
            try:
                validate_backend_id(backend_id)
            except ReleasePackError as exc:
                res.errors.append(f"packs.{backend_id}: {exc}")
                continue
            if not isinstance(pmeta, dict):
                res.errors.append(f"packs.{backend_id}: entry must be an object")
                continue
            if pmeta.get("id") != backend_id:
                res.errors.append(f"packs.{backend_id}: id mismatch ({pmeta.get('id')!r})")
            if pmeta.get("backend_abi_major") != BACKEND_ABI_MAJOR:
                res.errors.append(f"packs.{backend_id}: incompatible backend_abi_major")
            want_name = f"maya-pack-{backend_id}-{version}-{platform_id}.zip"
            if pmeta.get("filename") != want_name:
                res.errors.append(f"packs.{backend_id}: filename mismatch (expected {want_name!r})")
            expected_zips.add(want_name)
            pzip = _verify_zip_file(
                staging_dir,
                expected_filename=str(pmeta.get("filename", "")),
                expected_size=pmeta.get("size"),
                expected_sha256=pmeta.get("sha256"),
                expected_entries=pmeta.get("entries"),
                label=f"pack:{backend_id}",
                errors=res.errors,
            )
            if pzip is not None:
                res.checked_archives += 1
                res.checked_packs.append(backend_id)
                prefix = f"packs/{backend_id}/"
                with zipfile.ZipFile(pzip, "r") as zf:
                    for name in zf.namelist():
                        if not name.startswith(prefix):
                            res.errors.append(f"pack:{backend_id}: unexpected member path {name!r}")

    # Verify model modules (strict in-scope check + manifest schema validation).
    modules_meta = doc.get("modules")
    if not isinstance(modules_meta, dict):
        res.errors.append("index.json missing modules object")
    else:
        for mod_id, mmeta in sorted(modules_meta.items()):
            try:
                validate_in_scope_model_id(mod_id)
            except ReleasePackError as exc:
                res.errors.append(f"modules.{mod_id}: {exc}")
                continue
            if not isinstance(mmeta, dict):
                res.errors.append(f"modules.{mod_id}: entry must be an object")
                continue
            if mmeta.get("id") != mod_id:
                res.errors.append(f"modules.{mod_id}: id mismatch ({mmeta.get('id')!r})")
            want_name = f"maya-module-{mod_id}-{version}-{platform_id}.zip"
            if mmeta.get("filename") != want_name:
                res.errors.append(f"modules.{mod_id}: filename mismatch (expected {want_name!r})")
            expected_zips.add(want_name)
            mzip = _verify_zip_file(
                staging_dir,
                expected_filename=str(mmeta.get("filename", "")),
                expected_size=mmeta.get("size"),
                expected_sha256=mmeta.get("sha256"),
                expected_entries=mmeta.get("entries"),
                label=f"module:{mod_id}",
                errors=res.errors,
            )
            if mzip is not None:
                res.checked_archives += 1
                res.checked_modules.append(mod_id)
                prefix = f"modules/{mod_id}/"
                manifest_arc = f"{prefix}manifest.json"
                catalog_arc = f"{prefix}catalog.json"
                with zipfile.ZipFile(mzip, "r") as zf:
                    names = zf.namelist()
                    for name in names:
                        if not name.startswith(prefix):
                            res.errors.append(f"module:{mod_id}: unexpected member path {name!r}")
                    if manifest_arc not in names:
                        res.errors.append(f"module:{mod_id}: missing {manifest_arc}")
                    else:
                        try:
                            mraw = _read_zip_member_bounded(
                                zf,
                                manifest_arc,
                                max_bytes=ri.CATALOGUE_MAX_BYTES,
                                label=f"module:{mod_id}",
                            )
                            msha = sha256_bytes(mraw)
                            if msha != mmeta.get("manifest_sha256"):
                                res.errors.append(
                                    f"module:{mod_id}: manifest_sha256 mismatch "
                                    f"(expected {mmeta.get('manifest_sha256')!r}, got {msha!r})"
                                )
                            manifest = _validate_manifest_bytes(
                                mraw, mod_id, origin=f"{want_name}!{manifest_arc}"
                            )
                            if manifest.display_name != mmeta.get("display_name"):
                                res.errors.append(f"module:{mod_id}: display_name mismatch with manifest")
                            if list(manifest.formats) != mmeta.get("formats"):
                                res.errors.append(f"module:{mod_id}: formats mismatch with manifest")
                            if list(manifest.gguf_architectures) != mmeta.get("gguf_architecture"):
                                res.errors.append(f"module:{mod_id}: gguf_architecture mismatch with manifest")
                            if list(manifest.hf_model_types) != mmeta.get("hf_model_types"):
                                res.errors.append(f"module:{mod_id}: hf_model_types mismatch with manifest")
                            if {"major": manifest.abi.major, "minor": manifest.abi.minor} != mmeta.get("module_abi"):
                                res.errors.append(f"module:{mod_id}: module_abi mismatch with manifest")
                        except ReleasePackError as exc:
                            res.errors.append(str(exc))
                    if catalog_arc in names:
                        try:
                            craw = _read_zip_member_bounded(
                                zf,
                                catalog_arc,
                                max_bytes=ri.CATALOGUE_MAX_BYTES,
                                label=f"module:{mod_id}",
                            )
                            _validate_catalog_bytes(
                                craw, mod_id, origin=f"{want_name}!{catalog_arc}"
                            )
                        except ReleasePackError as exc:
                            res.errors.append(str(exc))
                    if not any(n != manifest_arc and n != catalog_arc for n in names):
                        res.errors.append(f"module:{mod_id}: archive contains no module binary")

    # Reject unexpected unindexed zip files in staging directory.
    actual_zips = {p.name for p in staging_dir.iterdir() if p.suffix == ".zip"}
    extras = sorted(actual_zips - expected_zips)
    if extras:
        res.errors.append(f"unindexed extra zip files in staging dir: {', '.join(extras)}")

    res.ok = not res.errors
    return res


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_kv_specs(specs: Sequence[str], *, kind: str) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for raw in specs:
        if "=" not in raw:
            raise ReleasePackError(f"--{kind} expects ID=PATH, got {raw!r}")
        key, val = raw.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key or not val:
            raise ReleasePackError(f"--{kind} expects non-empty ID=PATH, got {raw!r}")
        if key in out:
            raise ReleasePackError(f"duplicate --{kind} entry for {key!r}")
        out[key] = Path(val)
    return out


def _load_signing_seed(key_hex: Optional[str], key_file: Optional[str]) -> Optional[bytes]:
    if key_hex and key_file:
        raise ReleasePackError("specify at most one of --signing-key-hex or --signing-key-file")
    if key_hex:
        cleaned = key_hex.strip()
        if not _HEX64_RE.match(cleaned):
            raise ReleasePackError("--signing-key-hex must be 64 hex characters (32-byte seed)")
        return bytes.fromhex(cleaned)
    if key_file:
        p = Path(key_file)
        raw = _read_regular_file(p, label="signing key file")
        if len(raw) == 32:
            return raw
        text = raw.decode("ascii", errors="strict").strip()
        if not _HEX64_RE.match(text):
            raise ReleasePackError("--signing-key-file must contain 32 raw bytes or 64 hex characters")
        return bytes.fromhex(text)
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local dry-run release packager and Ed25519 verifier for Maya-Core (zero network/publishing).",
    )
    parser.add_argument("--verify", metavar="STAGING_DIR", help="Verify an existing staging directory and exit")
    parser.add_argument("--pubkey", metavar="HEX", help="Hex-encoded 32-byte Ed25519 public key (required with --verify)")
    parser.add_argument("--out-dir", help="Local staging output directory (assembly mode)")
    parser.add_argument("--engine-bin", help="Path to compiled maya-core binary (assembly mode)")
    parser.add_argument("--version", help="Release version string (default: repo VERSION file)")
    parser.add_argument("--platform", help="Target platform string (default: host platform)")
    parser.add_argument(
        "--platform-index", action="store_true",
        help="Also stage index-<platform>.json and its signature for a multi-platform production release",
    )
    parser.add_argument("--abi-semver", default=DEFAULT_ABI_SEMVER, help=f"Module ABI semver (default: {DEFAULT_ABI_SEMVER})")
    parser.add_argument(
        "--pack",
        action="append",
        default=[],
        metavar="BACKEND=PATH",
        help="Backend pack library or directory (production accepts cuda12, cuda13, hip-rocm<N>, hip-win, hip, sycl, metal)",
    )
    parser.add_argument(
        "--module",
        action="append",
        default=[],
        metavar="ID=PATH",
        help="Model module library or directory (strictly in-scope: qwen4moe, ik2, nemochonk, glm53, ds4, hy4)",
    )
    parser.add_argument("--repo-root", default=str(REPO_ROOT), help="Repository root containing LICENSE, LICENSES.md, maya-core/include/maya")
    parser.add_argument("--models-dir", help="Override models/<id>/manifest.json directory (default: <repo-root>/models)")
    parser.add_argument("--signing-key-hex", help="Optional 64-hex-char (32-byte) Ed25519 test signing seed")
    parser.add_argument("--signing-key-file", help="Optional path to 32-byte raw or 64-hex-char Ed25519 test signing seed")
    parser.add_argument(
        "--channel",
        choices=(ri.DRY_RUN_CHANNEL, ri.PRODUCTION_CHANNEL),
        default=ri.DRY_RUN_CHANNEL,
        help="Release channel: dry-run (default) or production (unified schema v2, explicit signing key + base-url required)",
    )
    parser.add_argument("--base-url", help="Download base URL for production release archives")
    parser.add_argument("--repo", default=CANONICAL_REPO_SLUG, help=f"Official GitHub repo slug (default: {CANONICAL_REPO_SLUG})")
    parser.add_argument("--app-bundle", help="Optional maya_app + web UI directory to package into production release")
    parser.add_argument("--key-id", default="maya-v2-release-2026", help="Signing key identifier embedded in production index")
    parser.add_argument("--core-bin", help="Path to native maya-core binary inspected during --verify version consistency check")
    parser.add_argument("--linux-installer", help="Optional built Linux installer .sh verified against staged index during --verify")
    parser.add_argument(
        "--reuse-native-from",
        metavar="DIR",
        help="Reuse verified native host, module, and backend pack artifacts from DIR when Q4_PACK_BUILD_ID matches, repacking only maya-app and indexes",
    )
    parser.add_argument(
        "--expected-core-version",
        metavar="VER",
        help="Expected maya-core version for cross-OS signing/verification when target binary cannot execute natively (native OS execution remains mandatory)",
    )
    parser.add_argument(
        "--core-build-mode",
        choices=ri.ALLOWED_CORE_BUILD_MODES,
        default=ri.CORE_BUILD_MODE_MODULAR,
        help="Core executable build mode for production releases: modular (default) or builtin",
    )
    parser.add_argument(
        "--builtin-model",
        action="append",
        default=None,
        metavar="ID",
        help="Declared built-in model ID for --core-build-mode builtin (repeatable; defaults to all 6 in-scope models)",
    )
    parser.add_argument("--allow-unpinned-test-key", action="store_true", help="Allow unpinned test signing key (emits test/dry-run fixture index; testing only)")
    parser.add_argument("--allow-partial-modules", action="store_true", help="Allow staging/verifying fewer than all 6 declared modules (fixture/test mode only)")
    parser.add_argument("--allow-replace", action="store_true", help="Allow updating an existing verified packer-owned destination stage (preserves unrelated files)")
    parser.add_argument("--ed25519-backend",
        choices=("auto", "cryptography", "pure"),
        default="auto",
        help="Ed25519 implementation backend (default: auto)",
    )
    parser.add_argument("--check-version-alignment", action="store_true", help="Verify version alignment across VERSION, pyproject.toml, maya_app, and installers")
    parser.add_argument("--json", action="store_true", dest="json_out", help="Emit machine-readable JSON summary")
    return parser


def check_version_alignment(repo_root: Path, expected_version: str) -> List[str]:
    """Verify VERSION, pyproject.toml, maya_app/__init__.py, and installer scripts match expected_version."""
    want = validate_version(expected_version)
    errors: List[str] = []
    checks: Tuple[Tuple[str, str], ...] = (
        ("VERSION", r"^\s*([0-9]+\.[0-9]+\.[0-9]+)\s*$"),
        ("pyproject.toml", r'^\s*version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"'),
        ("maya_app/__init__.py", r'^\s*__version__\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"'),
        ("packaging/windows/MayaEngine.iss", r'#define\s+MyAppVersion\s+"([0-9]+\.[0-9]+\.[0-9]+)"'),
        ("packaging/linux/build-installer.sh", r'VERSION="\$\{VERSION:-([0-9]+\.[0-9]+\.[0-9]+)\}"'),
    )
    for rel, pat in checks:
        p = repo_root / rel
        if not p.is_file():
            errors.append(f"version alignment: missing {rel}")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(pat, text, re.MULTILINE)
        if not m:
            errors.append(f"version alignment: unable to parse version in {rel}")
        elif m.group(1) != want:
            errors.append(f"version alignment: {rel} declares {m.group(1)!r}, expected {want!r}")
    return errors


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if getattr(args, "check_version_alignment", False):
        repo_root = Path(args.repo_root).resolve()
        version = args.version or default_version(repo_root)
        errs = check_version_alignment(repo_root, version)
        if args.json_out:
            print(json.dumps({"ok": not errs, "version": version, "errors": errs}, indent=2, sort_keys=True))
        elif errs:
            for err in errs:
                print(f"ERROR: {err}", file=sys.stderr)
        else:
            print(f"OK: all release version surfaces aligned to {version}")
        return 0 if not errs else 1

    if args.verify:
        if not args.pubkey:
            parser.error("--verify requires --pubkey <hex>")
        result = verify_staging_dir(
            Path(args.verify),
            args.pubkey,
            ed25519_backend=args.ed25519_backend,
            production=(args.channel == ri.PRODUCTION_CHANNEL),
            enforce_pinned_key=not bool(args.allow_unpinned_test_key),
            allow_partial_modules=bool(args.allow_partial_modules),
            repo_root=Path(args.repo_root).resolve(),
            core_bin=Path(args.core_bin) if args.core_bin else None,
            linux_installer=Path(args.linux_installer) if getattr(args, "linux_installer", None) else None,
            expected_core_version=getattr(args, "expected_core_version", None),
        )
        if args.json_out:
            print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        else:
            status = "PASS" if result.ok else "FAIL"
            mode_tag = "PRODUCTION" if (not result.test_mode and result.channel == ri.PRODUCTION_CHANNEL) else "TEST/DRY-RUN"
            print(
                f"verify [{mode_tag}] [{status}] {result.staging_dir} "
                f"(version={result.version or '?'} platform={result.platform or '?'} "
                f"archives={result.checked_archives} backend={result.ed25519_backend})"
            )
            for err in result.errors:
                print(f"  ERROR: {err}", file=sys.stderr)
        return 0 if result.ok else 1

    if not args.out_dir or (not args.engine_bin and not getattr(args, "reuse_native_from", None)):
        parser.error("assembly mode requires --out-dir and --engine-bin (or --reuse-native-from DIR, or --verify STAGING_DIR --pubkey HEX)")
    if args.platform_index and args.channel != ri.PRODUCTION_CHANNEL:
        parser.error("--platform-index requires --channel production")
    if getattr(args, "reuse_native_from", None) and args.channel != ri.PRODUCTION_CHANNEL:
        parser.error("--reuse-native-from requires --channel production")

    try:
        repo_root = Path(args.repo_root).resolve()
        models_dir = Path(args.models_dir).resolve() if args.models_dir else None
        version = args.version or default_version(repo_root)
        platform_id = args.platform or default_platform_id()
        packs = _parse_kv_specs(args.pack, kind="pack")
        modules = _parse_kv_specs(args.module, kind="module")
        seed = _load_signing_seed(args.signing_key_hex, args.signing_key_file)
        if args.channel == ri.PRODUCTION_CHANNEL:
            if seed is None:
                raise ReleasePackError("production channel requires --signing-key-hex or --signing-key-file")
            staged = stage_production_release(
                out_dir=Path(args.out_dir),
                engine_bin=Path(args.engine_bin) if args.engine_bin else None,
                version=version,
                platform_id=platform_id,
                base_url=args.base_url or "",
                signing_seed=seed,
                packs=packs,
                modules=modules,
                app_dir=Path(args.app_bundle) if args.app_bundle else None,
                emit_platform_index=args.platform_index,
                repo_root=repo_root,
                models_dir=models_dir,
                abi_semver=args.abi_semver,
                repo=args.repo,
                key_id=args.key_id,
                ed25519_backend=args.ed25519_backend,
                enforce_pinned_key=not bool(getattr(args, "allow_unpinned_test_key", False)),
                allow_partial_modules=bool(getattr(args, "allow_partial_modules", False)),
                allow_replace=bool(getattr(args, "allow_replace", False)),
                core_build_mode=str(getattr(args, "core_build_mode", ri.CORE_BUILD_MODE_MODULAR)),
                builtin_models=(list(args.builtin_model) if getattr(args, "builtin_model", None) else None),
                reuse_native_from=Path(args.reuse_native_from) if getattr(args, "reuse_native_from", None) else None,
                expected_core_version=getattr(args, "expected_core_version", None),
            )
        else:
            staged = stage_release(
                out_dir=Path(args.out_dir),
                engine_bin=Path(args.engine_bin),
                version=version,
                platform_id=platform_id,
                packs=packs,
                modules=modules,
                repo_root=repo_root,
                models_dir=models_dir,
                abi_semver=args.abi_semver,
                signing_seed=seed,
                ed25519_backend=args.ed25519_backend,
                repo=args.repo,
                allow_replace=bool(getattr(args, "allow_replace", False)),
            )
    except (ReleasePackError, OSError) as exc:
        if args.json_out:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2, sort_keys=True))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    # N06: Handle schema v2 ('core'[ver]) and schema v1 ('engine') cleanly in BOTH JSON and plain-text output!
    is_v2 = staged.index.get("schema") == ri.RELEASE_INDEX_SCHEMA_VERSION
    core_meta = staged.index["core"][staged.version] if is_v2 else staged.index["engine"]
    engine_zip_val = core_meta["filename"]
    engine_sha_val = str(core_meta.get("sha256") or "")
    is_prod_out = (
        staged.index.get("channel") == ri.PRODUCTION_CHANNEL
        and staged.index.get("dry_run") is False
        and staged.index.get("ephemeral_key") is False
    )
    mode_tag = "PRODUCTION" if is_prod_out else "TEST/DRY-RUN"

    summary = {
        "ok": True,
        "dry_run": bool(staged.index.get("dry_run", True)),
        "channel": staged.index.get("channel", ri.DRY_RUN_CHANNEL),
        "out_dir": str(staged.out_dir),
        "version": staged.version,
        "platform": staged.platform,
        "abi_semver": staged.abi_semver,
        "public_key": staged.public_key_hex,
        "signature": staged.signature_hex,
        "ed25519_backend": staged.ed25519_backend,
        "ephemeral_key": staged.ephemeral_key,
        "index_path": str(staged.index_path),
        "sig_path": str(staged.sig_path),
        "engine_zip": engine_zip_val,
        "packs": sorted(staged.index["packs"]),
        "modules": sorted(staged.index["modules"]),
    }
    if args.json_out:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"staged [{mode_tag}] {staged.out_dir} "
            f"(version={staged.version} platform={staged.platform} abi={staged.abi_semver})"
        )
        print(f"  core:    {engine_zip_val} ({engine_sha_val[:16]}...)")
        print(f"  packs:   {', '.join(sorted(staged.index['packs'])) or '(none)'}")
        print(f"  modules: {', '.join(sorted(staged.index['modules'])) or '(none)'}")
        print(f"  pubkey:  {staged.public_key_hex} ({'ephemeral/test' if staged.ephemeral_key else 'pinned/supplied'}, {staged.ed25519_backend})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
