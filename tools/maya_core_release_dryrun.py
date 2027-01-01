#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md, docs/maya-core/spec/modules.md
"""Task H33: Real End-to-End Goal-3 Pack/Module Release Dry-Run & Windows MSVC Gate.

Strictly local dry-run ONLY:
  - ZERO network uploads, ZERO remote publishing, ZERO GitHub Releases calls.
  - Serves staged release archives strictly on loopback (127.0.0.1:0) with
    HTTP Range (206 Partial Content) resume support.
  - Uses ``maya_app.install`` automatically when present in the repository
    (PR #86 unified layout), with a 100%-compatible built-in fallback aligned
    with the Goal-3 ``index.json`` schema, RFC 8032 Ed25519 signing/verification,
    SHA-256 verification, atomic ``<data>/core/<ver>/`` & ``<data>/modules/<id>/<ver>/``
    promotion, ``--module-check``, ``update --rollback``, and offline
    ``bundle`` + ``setup --from <zip>``.

Exercises real built artifacts end-to-end:
  1. Strict 6-model scope gate (allows qwen4moe, ik2, nemochonk, glm53, ds4, hy4;
     rejects mm3, ling, qwen38, glm53-744b, ik2-small and unknown IDs).
  2. Deterministic release assembly (v1.0.0 & v1.1.0) with Ed25519-signed
     index.json + index.json.sig (engine core + real cuda13 pack + cuda12
     descriptor + all 6 in-scope model modules).
  3. Ephemeral 127.0.0.1:0 HTTP server with Range resume -> clean v1.0.0 install
     into isolated <data1>.
  4. Live engine checks: installed ``maya-core --packs`` and
     ``--inspect <gguf> --json``.
  5. Post-install ``--module-check`` verifying all 6 modules + ABI 1.0 headers.
  6. Live CUDA vs CPU bit-exact inference on ``q4tiny-full.gguf``.
  7. Atomic ``update`` to v1.1.0 -> live CUDA inference -> ``update --rollback``
     to v1.0.0 -> live CUDA inference still matches CPU bit-for-bit.
  8. Offline ``bundle`` -> shut down HTTP server (zero network access) ->
     ``setup --from <bundle.zip>`` into isolated <data2> -> live CUDA inference.
  9. Negative security checks: tampered SHA-256, forged Ed25519 key, tampered
     index payload, and tampered offline bundle all fail closed with zero
     partial artifacts left behind.
 10. Full-tree Windows MSVC /W4 /WX & cross-platform static gate (all 7 checks).
"""

from __future__ import annotations

import argparse
import base64
import datetime as _dt
import hashlib
import hmac
import http.server
import json
import os
import platform as _platform
import re
import secrets
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_REG_DIR = REPO_ROOT / "maya-core" / "python"
if str(_PY_REG_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_REG_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import core_registry as cr  # noqa: E402

try:
    import maya_app.install as _maya_install  # type: ignore[import-not-found]

    HAS_MAYA_APP_INSTALL = True
except Exception:
    _maya_install = None
    HAS_MAYA_APP_INSTALL = False

try:
    from cryptography.exceptions import InvalidSignature as _CryptoInvalidSignature
    from cryptography.hazmat.primitives import serialization as _crypto_serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519 as _crypto_ed25519

    HAS_CRYPTOGRAPHY = True
except Exception:
    _CryptoInvalidSignature = Exception  # type: ignore[assignment,misc]
    _crypto_serialization = None  # type: ignore[assignment]
    _crypto_ed25519 = None  # type: ignore[assignment]
    HAS_CRYPTOGRAPHY = False


# ---------------------------------------------------------------------------
# Constants & Strict Scope Policy
# ---------------------------------------------------------------------------

INDEX_SCHEMA_VERSION = 1
POINTER_SCHEMA_VERSION = 1
BUNDLE_SCHEMA_VERSION = 1
MANIFEST_SCHEMA_VERSION = 1
MODULE_ABI_MAJOR = int(cr.ENGINE_ABI_MAJOR)
MODULE_ABI_MINOR = int(cr.ENGINE_ABI_MINOR)
BACKEND_ABI_MAJOR = 1
DEFAULT_ABI_SEMVER = f"{MODULE_ABI_MAJOR}.{MODULE_ABI_MINOR}.0"

# Fixed deterministic DOS timestamp (UTC 2026-01-01 00:00:00) for reproducible zips.
FIXED_ZIP_DATE_TIME: Tuple[int, int, int, int, int, int] = (2026, 1, 1, 0, 0, 0)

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

ALLOWED_PACKS: Tuple[str, ...] = ("cuda13", "cuda12", "hip", "hip-rocm7", "hip-rocm6", "sycl", "metal")
ALLOWED_PACK_SET = frozenset(ALLOWED_PACKS)

DEFAULT_ENGINE_BIN = Path(
    os.environ.get("MAYA_CORE_BIN", str(REPO_ROOT / "build-cuda-pack" / "maya-core"))
)
DEFAULT_CUDA13_PACK = Path(
    os.environ.get(
        "MAYA_CORE_CUDA13_PACK",
        str(REPO_ROOT / "build-cuda-pack" / "packs" / "cuda13" / "maya-backend-cuda13.so"),
    )
)
DEFAULT_GGUF_MODEL = Path(
    os.environ.get("MAYA_TEST_TINY_GGUF", str(REPO_ROOT / "bench" / "qwen4moe" / "q4tiny-full.gguf"))
)

_MODULE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# Post-retirement (full-1a) cross-platform gate commands retargeted away from legacy v1 scripts.
FULL_1A_GATE_COMMANDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("check_windows_portability", (sys.executable, "tools/check_windows_portability.py")),
    ("check_hip_compat", (sys.executable, "tools/check_hip_compat.py")),
    ("version_consistency", (
        sys.executable, "tools/check_version_consistency.py",
        "--binary-version", (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip(),
    )),
    ("parity_inventory_check", (sys.executable, "tools/qwen4/parity_inventory.py", "--check")),
    ("cutover_validate_docs", (sys.executable, "tools/maya_core_cutover.py", "--validate-docs")),
    (
        "retirement_full_1a_gate",
        (
            sys.executable,
            "tools/check_legacy_retirement.py",
            "--check-retired",
            "all",
            "--retirement-mode",
            "full-1a",
            "--check-hygiene",
            "--check-project-maya-urls",
            "--url-scope",
            "core",
            "--json",
        ),
    ),
    ("pr_hygiene_check", (sys.executable, "tools/maya_core_pr_hygiene.py", "--skip-git")),
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class DryRunError(Exception):
    """Base error for H33 release dry-run operations."""


class OutOfScopeModuleError(DryRunError):
    """Raised when an out-of-scope or unknown model module ID is requested."""


class SignatureError(DryRunError):
    """Raised when Ed25519 signature verification fails closed."""


class HashMismatchError(DryRunError):
    """Raised when SHA-256 verification fails closed."""

    def __init__(self, message: str, *, expected: str = "", actual: str = "") -> None:
        super().__init__(message)
        self.expected = expected
        self.actual = actual


class ModuleCheckError(DryRunError):
    """Raised when post-install --module-check validation fails."""


class RollbackError(DryRunError):
    """Raised when atomic rollback cannot locate or verify a previous version."""


class BundleError(DryRunError):
    """Raised when offline bundle creation or installation fails."""


class DownloadError(DryRunError):
    """Raised when HTTP download fails."""


# ---------------------------------------------------------------------------
# Pure-Python RFC 8032 Ed25519 + Cryptography Backend
# ---------------------------------------------------------------------------

_ED_P = (1 << 255) - 19
_ED_L = (1 << 252) + 27742317777372353535851937790883648493
_ED_D = (-121665 * pow(121666, _ED_P - 2, _ED_P)) % _ED_P
_ED_I = pow(2, (_ED_P - 1) // 4, _ED_P)
_Point = Tuple[int, int, int, int]
_IDENTITY: _Point = (0, 1, 1, 0)


def _ed_recover_x(y: int, sign: int) -> int:
    if y >= _ED_P:
        raise SignatureError("non-canonical Ed25519 point coordinate")
    u = (y * y - 1) % _ED_P
    v = (_ED_D * y * y + 1) % _ED_P
    v3 = (v * v * v) % _ED_P
    v7 = (v3 * v3 * v) % _ED_P
    x = (u * v3 * pow((u * v7) % _ED_P, (_ED_P - 5) // 8, _ED_P)) % _ED_P
    vx2 = (v * x * x) % _ED_P
    if (vx2 - u) % _ED_P != 0:
        if (vx2 + u) % _ED_P != 0:
            raise SignatureError("point is not on Ed25519 curve")
        x = (x * _ED_I) % _ED_P
    if x == 0 and sign == 1:
        raise SignatureError("invalid Ed25519 negative zero")
    if (x & 1) != sign:
        x = _ED_P - x
    return x


def _ed_make_base() -> _Point:
    by = (4 * pow(5, _ED_P - 2, _ED_P)) % _ED_P
    bx = _ed_recover_x(by, 0)
    return (bx, by, 1, (bx * by) % _ED_P)


_BASE_POINT: _Point = _ed_make_base()


def _ed_add(p: _Point, q: _Point) -> _Point:
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = ((y1 - x1) * (y2 - x2)) % _ED_P
    b = ((y1 + x1) * (y2 + x2)) % _ED_P
    c = (2 * _ED_D * t1 * t2) % _ED_P
    d = (2 * z1 * z2) % _ED_P
    e = (b - a) % _ED_P
    f = (d - c) % _ED_P
    g = (d + c) % _ED_P
    h = (b + a) % _ED_P
    return ((e * f) % _ED_P, (g * h) % _ED_P, (f * g) % _ED_P, (e * h) % _ED_P)


def _ed_equal(p: _Point, q: _Point) -> bool:
    x1, y1, z1, _ = p
    x2, y2, z2, _ = q
    return ((x1 * z2 - x2 * z1) % _ED_P == 0) and ((y1 * z2 - y2 * z1) % _ED_P == 0)


def _ed_mul(scalar: int, point: _Point) -> _Point:
    acc = _IDENTITY
    addend = point
    k = scalar
    while k > 0:
        if k & 1:
            acc = _ed_add(acc, addend)
        addend = _ed_add(addend, addend)
        k >>= 1
    return acc


def _ed_encode(point: _Point) -> bytes:
    x, y, z, _ = point
    z_inv = pow(z, _ED_P - 2, _ED_P)
    x_aff = (x * z_inv) % _ED_P
    y_aff = (y * z_inv) % _ED_P
    buf = bytearray(y_aff.to_bytes(32, "little"))
    buf[31] |= (x_aff & 1) << 7
    return bytes(buf)


def _ed_decode(raw: bytes) -> _Point:
    if len(raw) != 32:
        raise SignatureError(f"expected 32-byte Ed25519 point, got {len(raw)}")
    sign = (raw[31] >> 7) & 1
    y = int.from_bytes(raw, "little") & ((1 << 255) - 1)
    x = _ed_recover_x(y, sign)
    return (x, y, 1, (x * y) % _ED_P)


def _ed_clamp(low32: bytes) -> int:
    b = bytearray(low32)
    b[0] &= 248
    b[31] &= 127
    b[31] |= 64
    return int.from_bytes(b, "little")


def _ed_pub_pure(seed: bytes) -> bytes:
    if len(seed) != 32:
        raise SignatureError("Ed25519 seed must be 32 bytes")
    h = hashlib.sha512(seed).digest()
    return _ed_encode(_ed_mul(_ed_clamp(h[:32]), _BASE_POINT))


def _ed_sign_pure(seed: bytes, msg: bytes) -> bytes:
    if len(seed) != 32:
        raise SignatureError("Ed25519 seed must be 32 bytes")
    h = hashlib.sha512(seed).digest()
    a = _ed_clamp(h[:32])
    prefix = h[32:]
    pub = _ed_encode(_ed_mul(a, _BASE_POINT))
    r = int.from_bytes(hashlib.sha512(prefix + msg).digest(), "little") % _ED_L
    r_bytes = _ed_encode(_ed_mul(r, _BASE_POINT))
    k = int.from_bytes(hashlib.sha512(r_bytes + pub + msg).digest(), "little") % _ED_L
    s = (r + k * a) % _ED_L
    return r_bytes + s.to_bytes(32, "little")


def _ed_verify_pure(pub: bytes, msg: bytes, sig: bytes) -> None:
    if len(pub) != 32 or len(sig) != 64:
        raise SignatureError("invalid Ed25519 key or signature length")
    a_pt = _ed_decode(pub)
    r_bytes = sig[:32]
    r_pt = _ed_decode(r_bytes)
    s = int.from_bytes(sig[32:], "little")
    if s >= _ED_L:
        raise SignatureError("Ed25519 scalar S out of range")
    k = int.from_bytes(hashlib.sha512(r_bytes + pub + msg).digest(), "little") % _ED_L
    lhs = _ed_mul(s, _BASE_POINT)
    rhs = _ed_add(r_pt, _ed_mul(k, a_pt))
    if not _ed_equal(lhs, rhs):
        raise SignatureError("Ed25519 signature verification failed")


def _decode_raw_hex_or_bytes(value: Union[bytes, bytearray, str], expected_len: int, kind: str) -> bytes:
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
    elif isinstance(value, str):
        text = value.strip()
        if text.startswith("hex:"):
            text = text[4:].strip()
        try:
            if len(text) == expected_len * 2 and all(c in "0123456789abcdefABCDEF" for c in text):
                raw = bytes.fromhex(text)
            else:
                padded = text + ("=" * ((4 - len(text) % 4) % 4))
                raw = base64.b64decode(padded, validate=True)
        except Exception as exc:
            raise SignatureError(f"invalid {kind} encoding: {exc}") from exc
    else:
        raise SignatureError(f"unsupported {kind} type: {type(value).__name__}")
    if len(raw) != expected_len:
        raise SignatureError(f"expected {expected_len}-byte {kind}, got {len(raw)}")
    return raw


def generate_ed25519_keypair(*, force_pure_python: bool = False) -> Tuple[bytes, bytes]:
    """Generate a test Ed25519 (seed_32b, pubkey_32b) pair."""
    if HAS_MAYA_APP_INSTALL and not force_pure_python:
        return _maya_install.generate_ed25519_keypair(force_pure_python=False)
    seed = secrets.token_bytes(32)
    return seed, ed25519_public_from_seed(seed, force_pure_python=force_pure_python)


def ed25519_public_from_seed(seed: Union[bytes, str], *, force_pure_python: bool = False) -> bytes:
    raw_seed = _decode_raw_hex_or_bytes(seed, 32, "Ed25519 seed")
    if HAS_MAYA_APP_INSTALL and not force_pure_python:
        return _maya_install.ed25519_public_key_from_private(raw_seed, force_pure_python=False)
    if HAS_CRYPTOGRAPHY and not force_pure_python:
        priv = _crypto_ed25519.Ed25519PrivateKey.from_private_bytes(raw_seed)
        return priv.public_key().public_bytes(
            encoding=_crypto_serialization.Encoding.Raw,
            format=_crypto_serialization.PublicFormat.Raw,
        )
    return _ed_pub_pure(raw_seed)


def ed25519_sign(seed: Union[bytes, str], message: bytes, *, force_pure_python: bool = False) -> bytes:
    raw_seed = _decode_raw_hex_or_bytes(seed, 32, "Ed25519 seed")
    if HAS_MAYA_APP_INSTALL and not force_pure_python:
        return _maya_install.sign_ed25519(raw_seed, message, force_pure_python=False)
    if HAS_CRYPTOGRAPHY and not force_pure_python:
        priv = _crypto_ed25519.Ed25519PrivateKey.from_private_bytes(raw_seed)
        return priv.sign(message)
    return _ed_sign_pure(raw_seed, message)


def ed25519_verify(
    public_key: Union[bytes, str],
    message: bytes,
    signature: Union[bytes, str],
    *,
    force_pure_python: bool = False,
) -> None:
    raw_pub = _decode_raw_hex_or_bytes(public_key, 32, "Ed25519 public key")
    raw_sig = _decode_raw_hex_or_bytes(signature, 64, "Ed25519 signature")
    if HAS_MAYA_APP_INSTALL and not force_pure_python:
        try:
            _maya_install.verify_ed25519(raw_pub, message, raw_sig, force_pure_python=False)
            return
        except Exception as exc:
            raise SignatureError(str(exc)) from exc
    if HAS_CRYPTOGRAPHY and not force_pure_python:
        try:
            pub = _crypto_ed25519.Ed25519PublicKey.from_public_bytes(raw_pub)
            pub.verify(raw_sig, message)
            return
        except (_CryptoInvalidSignature, ValueError) as exc:
            raise SignatureError("Ed25519 signature verification failed") from exc
    _ed_verify_pure(raw_pub, message, raw_sig)


def canonical_unsigned_bytes(index_doc: Mapping[str, Any]) -> bytes:
    """Canonical UTF-8 JSON bytes for index.json excluding 'signature' (ensure_ascii=False)."""
    unsigned = {k: v for k, v in index_doc.items() if k != "signature"}
    if HAS_MAYA_APP_INSTALL and hasattr(_maya_install, "canonical_json_bytes"):
        try:
            return _maya_install.canonical_json_bytes(unsigned)
        except Exception as exc:
            raise ValueError(str(exc)) from exc
    return json.dumps(
        unsigned,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sign_index_doc(
    index_doc: Mapping[str, Any],
    seed: Union[bytes, str],
    *,
    force_pure_python: bool = False,
) -> Dict[str, Any]:
    body = {k: v for k, v in index_doc.items() if k != "signature"}
    sig = ed25519_sign(seed, canonical_unsigned_bytes(body), force_pure_python=force_pure_python)
    signed = dict(body)
    signed["signature"] = sig.hex()
    return signed


def verify_index_doc(
    index_doc: Mapping[str, Any],
    public_key: Union[bytes, str],
    *,
    detached_signature: Optional[Union[bytes, str]] = None,
    force_pure_python: bool = False,
) -> Dict[str, Any]:
    """Fail-closed Ed25519 verification of index.json (and optional detached sig)."""
    if not isinstance(index_doc, Mapping):
        raise SignatureError("index.json must be a JSON object")
    sig_val = detached_signature if detached_signature is not None else index_doc.get("signature")
    if not isinstance(sig_val, (str, bytes, bytearray)) or not sig_val:
        raise SignatureError("index.json is missing Ed25519 signature")
    payload = canonical_unsigned_bytes(index_doc)
    ed25519_verify(public_key, payload, sig_val, force_pure_python=force_pure_python)
    return dict(index_doc)


def normalize_sha256(digest: str) -> str:
    if not isinstance(digest, str) or not _HEX64_RE.match(digest.strip()):
        raise HashMismatchError(f"invalid SHA-256 hex digest: {digest!r}")
    return digest.strip().lower()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> Tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(256 * 1024)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def verify_sha256_file(path: Path, expected_sha256: str) -> str:
    expected = normalize_sha256(expected_sha256)
    actual, _ = sha256_file(path)
    if not hmac.compare_digest(actual, expected):
        raise HashMismatchError(
            f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}",
            expected=expected,
            actual=actual,
        )
    return actual


# ---------------------------------------------------------------------------
# Strict Scope & Deterministic Packaging
# ---------------------------------------------------------------------------

def validate_in_scope_model_id(module_id: str) -> str:
    if not isinstance(module_id, str) or not module_id:
        raise OutOfScopeModuleError("module id must be a non-empty string")
    if module_id not in IN_SCOPE_MODEL_SET:
        allowed = ", ".join(IN_SCOPE_MODELS)
        if module_id in OUT_OF_SCOPE_MODEL_SET:
            raise OutOfScopeModuleError(
                f"module {module_id!r} is explicitly out-of-scope for Maya-Core releases "
                f"(allowed 6 in-scope models: {allowed})"
            )
        raise OutOfScopeModuleError(
            f"module {module_id!r} is not in the 6 in-scope Maya-Core models ({allowed})"
        )
    return module_id


def validate_pack_id(pack_id: str) -> str:
    if not isinstance(pack_id, str) or pack_id not in ALLOWED_PACK_SET:
        raise DryRunError(f"unsupported pack id {pack_id!r} (allowed: {', '.join(ALLOWED_PACKS)})")
    return pack_id


def validate_version(version: str) -> str:
    if (
        not isinstance(version, str)
        or not _VERSION_RE.match(version)
        or ".." in version
        or "/" in version
        or "\\" in version
    ):
        raise DryRunError(f"invalid version string: {version!r}")
    return version


def default_platform_id() -> str:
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
        return f"win-{'x64' if arch == 'x86_64' else arch}"
    return f"{sys_name}-{arch}"


def _is_windows_platform(plat: str) -> bool:
    return plat.startswith(("windows-", "win-", "win32", "win64"))


def _exe_name_for_platform(plat: str) -> str:
    return "maya-core.exe" if _is_windows_platform(plat) else "maya-core"


def _pack_lib_name(pack_id: str, plat: str) -> str:
    ext = ".dll" if _is_windows_platform(plat) else (".dylib" if plat.startswith(("macos-", "darwin-")) else ".so")
    return f"maya-backend-{pack_id}{ext}"


def infer_pack_id(pack_path: Path, explicit_pack_id: Optional[str] = None) -> str:
    if explicit_pack_id:
        return validate_pack_id(explicit_pack_id.strip().lower())
    name = pack_path.name.lower()
    for pid in sorted(ALLOWED_PACKS, key=len, reverse=True):
        if f"maya-backend-{pid}" in name or pack_path.parent.name.lower() == pid:
            return pid
    return "cuda13"


def _pack_vendor(pack_id: str) -> str:
    if pack_id.startswith("cuda"):
        return "cuda"
    if pack_id == "hip" or pack_id.startswith("hip-"):
        return "hip"
    if pack_id == "sycl":
        return "sycl"
    if pack_id == "metal":
        return "metal"
    return pack_id
def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    atomic_write_bytes(path, rendered.encode("utf-8"))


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
    build_ms: float


def _validate_arcname(arcname: str) -> str:
    if not arcname or "\x00" in arcname or "\\" in arcname:
        raise DryRunError(f"invalid archive member path: {arcname!r}")
    if arcname.startswith("/") or arcname.endswith("/"):
        raise DryRunError(f"archive member must be relative file path: {arcname!r}")
    for part in arcname.split("/"):
        if not part or part in (".", ".."):
            raise DryRunError(f"unsafe archive member path: {arcname!r}")
    return arcname


def build_deterministic_zip(
    out_path: Path,
    entries: Sequence[ZipEntry],
    *,
    compresslevel: int = 6,
) -> ZipArtifact:
    """Create a deterministic zip archive (sorted members, fixed timestamp/perms)."""
    if not entries:
        raise DryRunError(f"cannot create empty archive: {out_path.name}")
    seen: set[str] = set()
    normalized: List[ZipEntry] = []
    for entry in entries:
        arc = _validate_arcname(entry.arcname)
        if arc in seen:
            raise DryRunError(f"duplicate archive member {arc!r}")
        seen.add(arc)
        normalized.append(ZipEntry(arcname=arc, data=entry.data, executable=entry.executable))
    normalized.sort(key=lambda e: e.arcname)

    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=compresslevel) as zf:
        for entry in normalized:
            zi = zipfile.ZipInfo(filename=entry.arcname, date_time=FIXED_ZIP_DATE_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 3
            mode = 0o100755 if entry.executable else 0o100644
            zi.external_attr = mode << 16
            zi.flag_bits = 0
            zi.extra = b""
            zi.comment = b""
            zf.writestr(zi, entry.data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=compresslevel)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    digest, size = sha256_file(out_path)
    return ZipArtifact(
        filename=out_path.name,
        path=out_path,
        size=size,
        sha256=digest,
        entries=tuple(e.arcname for e in normalized),
        build_ms=round(elapsed_ms, 2),
    )


def _read_regular_file(path: Path, *, label: str) -> bytes:
    if path.is_symlink():
        raise DryRunError(f"{label}: symlinks are disallowed ({path})")
    if not path.is_file():
        raise DryRunError(f"{label}: regular file not found ({path})")
    return path.read_bytes()


def _collect_sdk_headers(repo_root: Path) -> List[ZipEntry]:
    include_dir = repo_root / "maya-core" / "include" / "maya"
    if not include_dir.is_dir():
        raise DryRunError(f"SDK header directory not found: {include_dir}")
    entries: List[ZipEntry] = []
    for child in sorted(include_dir.iterdir(), key=lambda p: p.name):
        if child.suffix not in (".h", ".hpp"):
            continue
        entries.append(
            ZipEntry(
                arcname=f"include/maya/{child.name}",
                data=_read_regular_file(child, label=f"SDK header {child.name}"),
                executable=False,
            )
        )
    if not any(e.arcname == "include/maya/module_abi.h" for e in entries):
        raise DryRunError(f"required SDK header module_abi.h missing under {include_dir}")
    return entries


def _safe_extract_member_path(dest_dir: Path, member_name: str) -> Path:
    if not member_name or "\x00" in member_name:
        raise DryRunError(f"unsafe archive member name: {member_name!r}")
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise DryRunError(f"absolute path in archive member: {member_name!r}")
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise DryRunError(f"path traversal in archive member: {member_name!r}")
    dest_resolved = dest_dir.resolve()
    target = (dest_resolved.joinpath(*parts)).resolve()
    if target != dest_resolved and dest_resolved not in target.parents:
        raise DryRunError(f"archive member escapes extraction root: {member_name!r}")
    return target


def safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract a zip archive rejecting symlinks and path traversal."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if not zipfile.is_zipfile(archive_path):
        raise DryRunError(f"not a valid zip archive: {archive_path}")
    with zipfile.ZipFile(archive_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise DryRunError(f"corrupt zip member {bad!r} in {archive_path.name}")
        for info in zf.infolist():
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise DryRunError(f"symlinks are disallowed in release archive: {info.filename!r}")
            target = _safe_extract_member_path(dest_dir, info.filename)
            if info.is_dir() or info.filename.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=256 * 1024)
            perm = (info.external_attr >> 16) & 0o777
            if perm:
                try:
                    os.chmod(target, perm & 0o755)
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# Release Stager (v1.0.0 + v1.1.0 Multi-Version Goal-3 Layout)
# ---------------------------------------------------------------------------

@dataclass
class StagedRelease:
    staging_dir: Path
    platform: str
    versions: Tuple[str, ...]
    public_key_hex: str
    seed_bytes: bytes
    archives: Dict[str, ZipArtifact]
    index_v1_path: Path
    index_v1_sig_path: Path
    index_latest_path: Path
    index_latest_sig_path: Path
    index_v1: Dict[str, Any]
    index_latest: Dict[str, Any]
    reproducibility_verified: bool
    timing_ms: float


def stage_multi_version_release(
    staging_dir: Path,
    *,
    engine_bin: Path = DEFAULT_ENGINE_BIN,
    cuda13_pack: Path = DEFAULT_CUDA13_PACK,
    pack_id: Optional[str] = None,
    repo_root: Path = REPO_ROOT,
    versions: Sequence[str] = ("1.0.0", "1.1.0"),
    platform_id: Optional[str] = None,
    models: Sequence[str] = IN_SCOPE_MODELS,
    signing_seed: Optional[bytes] = None,
    base_url_placeholder: str = "{BASE_URL}",
    compresslevel: int = 1,
) -> StagedRelease:
    """Assemble deterministic release zips for all versions and emit signed index.json."""
    t_start = time.perf_counter()
    plat = platform_id or default_platform_id()
    vers = tuple(validate_version(v) for v in versions)
    if len(vers) < 1:
        raise DryRunError("at least one release version is required")

    # Enforce strict 6-model scope upfront before writing any files.
    checked_models = tuple(validate_in_scope_model_id(m) for m in models)

    seed = bytes(signing_seed) if signing_seed is not None else generate_ed25519_keypair()[0]
    pub_hex = ed25519_public_from_seed(seed).hex()

    primary_pack_id = infer_pack_id(cuda13_pack, pack_id)
    exe_name = _exe_name_for_platform(plat)
    pack_lib_filename = _pack_lib_name(primary_pack_id, plat)
    pack_vendor = _pack_vendor(primary_pack_id)

    # Load real inputs once.
    engine_bytes = _read_regular_file(engine_bin, label="maya-core engine binary")
    cuda13_bytes = _read_regular_file(cuda13_pack, label=f"{pack_lib_filename} pack")
    license_bytes = _read_regular_file(repo_root / "LICENSE", label="LICENSE")
    licenses_md_bytes = _read_regular_file(repo_root / "LICENSES.md", label="LICENSES.md")
    notice_path = repo_root / "NOTICE"
    notice_bytes = _read_regular_file(notice_path, label="NOTICE") if notice_path.is_file() else None
    trademarks_path = repo_root / "TRADEMARKS.md"
    trademarks_bytes = _read_regular_file(trademarks_path, label="TRADEMARKS.md") if trademarks_path.is_file() else None
    engine_lic_path = repo_root / "maya-core" / "LICENSE"
    engine_lic_bytes = (
        _read_regular_file(engine_lic_path, label="maya-core/LICENSE")
        if engine_lic_path.is_file()
        else None
    )
    sdk_headers = _collect_sdk_headers(repo_root)

    models_dir = repo_root / "models"
    model_payloads: Dict[str, Tuple[bytes, Optional[bytes], cr.Manifest]] = {}
    for mid in checked_models:
        mpath = models_dir / mid / "manifest.json"
        mbytes = _read_regular_file(mpath, label=f"module {mid} manifest")
        data = cr.strict_json_loads(mbytes.decode("utf-8"))
        manifest = cr.Manifest.from_dict(data, path=str(mpath), installed=True, source="dryrun")
        if manifest.id != mid or not manifest.abi_compatible(MODULE_ABI_MAJOR, MODULE_ABI_MINOR):
            raise DryRunError(f"module {mid} manifest failed ABI/id check")
        cpath = models_dir / mid / "catalog.json"
        cbytes = _read_regular_file(cpath, label=f"module {mid} catalog") if cpath.is_file() else None
        model_payloads[mid] = (mbytes, cbytes, manifest)

    staging_dir.mkdir(parents=True, exist_ok=True)
    archives: Dict[str, ZipArtifact] = {}

    core_entries_by_ver: Dict[str, Dict[str, Any]] = {}
    extra_descriptor_pack = "cuda12" if primary_pack_id == "cuda13" else None
    staged_pack_ids = (primary_pack_id, extra_descriptor_pack) if extra_descriptor_pack else (primary_pack_id,)
    packs_by_backend: Dict[str, Dict[str, Any]] = {pid: {} for pid in staged_pack_ids}
    modules_by_id: Dict[str, Dict[str, Any]] = {mid: {} for mid in checked_models}

    # Check deterministic zip reproducibility on qwen4moe module archive.
    repro_verified = False

    for ver in vers:
        # 1. Engine core archive: maya-core at root so packs/<id>/maya-backend-<id>.{so,dll,dylib}
        # sits directly next to executable per docs/maya-core/spec/packs.md!
        core_manifest = {
            "abi": {"major": MODULE_ABI_MAJOR, "minor": MODULE_ABI_MINOR},
            "channel": "dry-run-local",
            "entrypoint": exe_name,
            "platform": plat,
            "probe_args": ["--backends"],
            "schema": 1,
            "version": ver,
        }
        core_manifest_bytes = (
            json.dumps(core_manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        ).encode("utf-8")
        core_zip_entries = [
            ZipEntry(arcname=exe_name, data=engine_bytes, executable=True),
            ZipEntry(arcname="core_manifest.json", data=core_manifest_bytes, executable=False),
            ZipEntry(arcname="LICENSE", data=license_bytes, executable=False),
            ZipEntry(arcname="LICENSES.md", data=licenses_md_bytes, executable=False),
            *sdk_headers,
        ]
        if engine_lic_bytes is not None:
            # Stored as LICENSE.maya-core at archive root so POSIX extraction
            # never collides with the root-level "maya-core" executable file.
            core_zip_entries.append(
                ZipEntry(arcname="LICENSE.maya-core", data=engine_lic_bytes, executable=False)
            )
        if notice_bytes is not None:
            core_zip_entries.append(ZipEntry(arcname="NOTICE", data=notice_bytes, executable=False))
        if trademarks_bytes is not None:
            core_zip_entries.append(ZipEntry(arcname="TRADEMARKS.md", data=trademarks_bytes, executable=False))
        staged_mods_dir = engine_bin.parent / "modules"
        if staged_mods_dir.is_dir():
            for top_f in sorted(staged_mods_dir.iterdir()):
                if top_f.is_file() and not top_f.is_symlink():
                    core_zip_entries.append(
                        ZipEntry(
                            arcname=f"modules/{top_f.name}",
                            data=top_f.read_bytes(),
                            executable=False,
                        )
                    )
            for mid in checked_models:
                mdir = staged_mods_dir / mid
                if not mdir.is_dir():
                    continue
                for mf in sorted(mdir.iterdir()):
                    if mf.is_file() and not mf.is_symlink():
                        core_zip_entries.append(
                            ZipEntry(
                                arcname=f"modules/{mid}/{mf.name}",
                                data=mf.read_bytes(),
                                executable=mf.suffix.lower() in (".so", ".dll", ".dylib"),
                            )
                        )
        core_fname = f"maya-core-{ver}-{plat}.zip"
        core_art = build_deterministic_zip(
            staging_dir / core_fname, core_zip_entries, compresslevel=compresslevel
        )
        archives[core_fname] = core_art
        core_entries_by_ver[ver] = {
            "abi": {"major": MODULE_ABI_MAJOR, "minor": MODULE_ABI_MINOR},
            "entrypoint": exe_name,
            "entries": list(core_art.entries),
            "filename": core_art.filename,
            "platform": plat,
            "sha256": core_art.sha256,
            "size": core_art.size,
            "url": f"{base_url_placeholder}/{core_art.filename}",
            "urls": [f"{base_url_placeholder}/{core_art.filename}"],
            "version": ver,
        }

        # 2a. Real primary backend pack archive
        primary_manifest: Dict[str, Any] = {
            "backend_abi_major": BACKEND_ABI_MAJOR,
            "descriptor_only": False,
            "id": primary_pack_id,
            "library": f"packs/{primary_pack_id}/{pack_lib_filename}",
            "platform": plat,
            "schema": 1,
            "vendor": pack_vendor,
            "version": ver,
        }
        if primary_pack_id == "cuda13":
            primary_manifest["min_cuda_cc"] = 75
        primary_fname = f"maya-pack-{primary_pack_id}-{ver}-{plat}.zip"
        pack_zip_entries = [
            ZipEntry(
                arcname=f"packs/{primary_pack_id}/{pack_lib_filename}",
                data=cuda13_bytes,
                executable=True,
            ),
            ZipEntry(
                arcname=f"packs/{primary_pack_id}/pack_manifest.json",
                data=(
                    json.dumps(primary_manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
                ).encode("utf-8"),
                executable=False,
            ),
        ]
        if _is_windows_platform(plat) and cuda13_pack.parent.is_dir():
            for sib in sorted(cuda13_pack.parent.glob("*.dll")):
                if sib.name.lower() == cuda13_pack.name.lower() or sib.name.lower().startswith("maya-backend-"):
                    continue
                if sib.is_file() and not sib.is_symlink():
                    pack_zip_entries.append(
                        ZipEntry(
                            arcname=f"packs/{primary_pack_id}/{sib.name}",
                            data=sib.read_bytes(),
                            executable=True,
                        )
                    )
        primary_art = build_deterministic_zip(
            staging_dir / primary_fname,
            pack_zip_entries,
            compresslevel=compresslevel,
        )
        archives[primary_fname] = primary_art
        primary_index_entry: Dict[str, Any] = {
            "backend_abi_major": BACKEND_ABI_MAJOR,
            "descriptor_only": False,
            "entries": list(primary_art.entries),
            "filename": primary_art.filename,
            "id": primary_pack_id,
            "platform": plat,
            "sha256": primary_art.sha256,
            "size": primary_art.size,
            "url": f"{base_url_placeholder}/{primary_art.filename}",
            "urls": [f"{base_url_placeholder}/{primary_art.filename}"],
            "vendor": pack_vendor,
            "version": ver,
        }
        if primary_pack_id == "cuda13":
            primary_index_entry["min_cuda_cc"] = 75
        packs_by_backend[primary_pack_id][ver] = primary_index_entry

        # 2b. Optional CUDA 12 descriptor archive when staging cuda13
        if extra_descriptor_pack == "cuda12":
            cuda12_manifest = {
                "backend_abi_major": BACKEND_ABI_MAJOR,
                "descriptor_only": True,
                "id": "cuda12",
                "library": f"packs/cuda12/{_pack_lib_name('cuda12', plat)}",
                "max_cuda_cc": 70,
                "min_cuda_cc": 60,
                "note": "Descriptor archive for Pascal/Volta CUDA 12 pack (single-CUDA-pack rule: not co-installed with cuda13)",
                "platform": plat,
                "schema": 1,
                "vendor": "cuda",
                "version": ver,
            }
            cuda12_fname = f"maya-pack-cuda12-{ver}-{plat}.zip"
            cuda12_art = build_deterministic_zip(
                staging_dir / cuda12_fname,
                [
                    ZipEntry(
                        arcname="packs/cuda12/pack_manifest.json",
                        data=(
                            json.dumps(cuda12_manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
                        ).encode("utf-8"),
                        executable=False,
                    ),
                ],
                compresslevel=compresslevel,
            )
            archives[cuda12_fname] = cuda12_art
            packs_by_backend["cuda12"][ver] = {
                "backend_abi_major": BACKEND_ABI_MAJOR,
                "descriptor_only": True,
                "entries": list(cuda12_art.entries),
                "filename": cuda12_art.filename,
                "id": "cuda12",
                "max_cuda_cc": 70,
                "min_cuda_cc": 60,
                "platform": plat,
                "sha256": cuda12_art.sha256,
                "size": cuda12_art.size,
                "url": f"{base_url_placeholder}/{cuda12_art.filename}",
                "urls": [f"{base_url_placeholder}/{cuda12_art.filename}"],
                "vendor": "cuda",
                "version": ver,
            }

        # 3. All 6 in-scope model module zips
        for mid in checked_models:
            mbytes, cbytes, manifest = model_payloads[mid]
            desc = {
                "abi": {"major": manifest.abi.major, "minor": manifest.abi.minor},
                "display_name": manifest.display_name,
                "dry_run": True,
                "id": mid,
                "platform": plat,
                "schema": 1,
                "version": ver,
            }
            desc_bytes = (
                json.dumps(desc, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
            ).encode("utf-8")
            stub_so = f"MAYA_MODULE_DRYRUN_V1:{mid}:{ver}:{manifest.abi.major}.{manifest.abi.minor}\n".encode("ascii")
            mod_entries = [
                ZipEntry(arcname="manifest.json", data=mbytes, executable=False),
                ZipEntry(arcname="module_descriptor.json", data=desc_bytes, executable=False),
                ZipEntry(arcname=f"libmaya_mod_{mid}.so", data=stub_so, executable=True),
            ]
            if cbytes is not None:
                mod_entries.append(ZipEntry(arcname="catalog.json", data=cbytes, executable=False))
            mod_fname = f"maya-module-{mid}-{ver}-{plat}.zip"
            mod_art = build_deterministic_zip(
                staging_dir / mod_fname, mod_entries, compresslevel=compresslevel
            )
            if not repro_verified and mid == "qwen4moe":
                check_path = staging_dir / f".repro-check-{mod_fname}"
                try:
                    mod_art_2 = build_deterministic_zip(
                        check_path, mod_entries, compresslevel=compresslevel
                    )
                    repro_verified = (mod_art.sha256 == mod_art_2.sha256)
                finally:
                    if check_path.exists():
                        check_path.unlink()
            archives[mod_fname] = mod_art
            modules_by_id[mid][ver] = {
                "display_name": manifest.display_name,
                "entries": list(mod_art.entries),
                "filename": mod_art.filename,
                "formats": list(manifest.formats),
                "gguf_architecture": list(manifest.gguf_architectures),
                "hf_model_types": list(manifest.hf_model_types),
                "id": mid,
                "manifest_sha256": sha256_bytes(mbytes),
                "module_abi": {"major": manifest.abi.major, "minor": manifest.abi.minor},
                "platform": plat,
                "sha256": mod_art.sha256,
                "size": mod_art.size,
                "url": f"{base_url_placeholder}/{mod_art.filename}",
                "urls": [f"{base_url_placeholder}/{mod_art.filename}"],
                "version": ver,
            }

    def _build_index_for_versions(included_vers: Sequence[str]) -> Dict[str, Any]:
        latest_ver = included_vers[-1]
        core_map: Dict[str, Any] = {"latest": latest_ver}
        for v in included_vers:
            core_map[v] = dict(core_entries_by_ver[v])

        packs_map: Dict[str, Any] = {}
        for backend_id in staged_pack_ids:
            pm: Dict[str, Any] = {"latest": latest_ver}
            for v in included_vers:
                pm[v] = dict(packs_by_backend[backend_id][v])
            packs_map[backend_id] = pm

        mods_map: Dict[str, Any] = {}
        for mid in checked_models:
            mm: Dict[str, Any] = {"latest": latest_ver}
            for v in included_vers:
                mm[v] = dict(modules_by_id[mid][v])
            mods_map[mid] = mm

        doc: Dict[str, Any] = {
            "abi_semver": DEFAULT_ABI_SEMVER,
            "backend_abi_major": BACKEND_ABI_MAJOR,
            "channel": "dry-run",
            "core": core_map,
            "dry_run": True,
            "in_scope_models": sorted(IN_SCOPE_MODELS),
            "module_abi": {"major": MODULE_ABI_MAJOR, "minor": MODULE_ABI_MINOR},
            "modules": mods_map,
            "packs": packs_map,
            "platform": plat,
            "public_key": pub_hex,
            "repo": "mw00/MayaEngine",
            "repo_id": 1407997858,
            "schema": INDEX_SCHEMA_VERSION,
            "signature_algorithm": "ed25519",
            "version": latest_ver,
        }
        return sign_index_doc(doc, seed)

    index_v1 = _build_index_for_versions([vers[0]])
    index_latest = _build_index_for_versions(vers)

    index_v1_path = staging_dir / f"index-{vers[0]}.json"
    index_v1_sig_path = staging_dir / f"index-{vers[0]}.json.sig"
    index_latest_path = staging_dir / "index.json"
    index_latest_sig_path = staging_dir / "index.json.sig"

    atomic_write_json(index_v1_path, index_v1)
    atomic_write_bytes(index_v1_sig_path, (index_v1["signature"] + "\n").encode("ascii"))
    atomic_write_json(index_latest_path, index_latest)
    atomic_write_bytes(index_latest_sig_path, (index_latest["signature"] + "\n").encode("ascii"))

    return StagedRelease(
        staging_dir=staging_dir,
        platform=plat,
        versions=vers,
        public_key_hex=pub_hex,
        seed_bytes=seed,
        archives=archives,
        index_v1_path=index_v1_path,
        index_v1_sig_path=index_v1_sig_path,
        index_latest_path=index_latest_path,
        index_latest_sig_path=index_latest_sig_path,
        index_v1=index_v1,
        index_latest=index_latest,
        reproducibility_verified=repro_verified,
        timing_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
    )


def rewrite_index_urls_and_resign(
    index_doc: Mapping[str, Any],
    base_url: str,
    seed: bytes,
    *,
    placeholder: str = "{BASE_URL}",
) -> Dict[str, Any]:
    """Replace {BASE_URL} placeholders with loopback server URL and re-sign with Ed25519 (UTF-8)."""
    raw = json.dumps({k: v for k, v in index_doc.items() if k != "signature"}, ensure_ascii=False)
    rendered = raw.replace(placeholder, base_url.rstrip("/"))
    updated = json.loads(rendered)
    return sign_index_doc(updated, seed)


# ---------------------------------------------------------------------------
# Ephemeral Local Loopback HTTP Server (127.0.0.1:0) with Range Resume Support
# ---------------------------------------------------------------------------

class _RangeRequestHandler(http.server.BaseHTTPRequestHandler):
    """Minimal loopback-only HTTP handler supporting GET/HEAD and RFC 9110 Range."""

    root_dir: Path
    stats_lock: threading.Lock
    stats: Dict[str, int]

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # quiet during tests

    def _resolve_file(self) -> Optional[Path]:
        parsed = urllib.parse.urlparse(self.path)
        rel = urllib.parse.unquote(parsed.path).lstrip("/")
        if not rel or ".." in Path(rel).parts or "\\" in rel:
            return None
        candidate = (self.root_dir / rel).resolve()
        root_resolved = self.root_dir.resolve()
        if candidate != root_resolved and root_resolved not in candidate.parents:
            return None
        if not candidate.is_file():
            return None
        return candidate

    def do_HEAD(self) -> None:
        self._handle_request(send_body=False)

    def do_GET(self) -> None:
        self._handle_request(send_body=True)

    def _handle_request(self, *, send_body: bool) -> None:
        fpath = self._resolve_file()
        if fpath is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        total_size = fpath.stat().st_size
        range_hdr = self.headers.get("Range")
        start = 0
        end = total_size - 1
        status = 200

        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[len("bytes="):].strip()
            if "," not in spec and "-" in spec:
                s_part, e_part = spec.split("-", 1)
                try:
                    if s_part:
                        start = int(s_part)
                        end = int(e_part) if e_part else (total_size - 1)
                    else:
                        suffix_len = int(e_part)
                        start = max(0, total_size - suffix_len)
                        end = total_size - 1
                except ValueError:
                    start = -1
                if start < 0 or start >= total_size or end < start:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, total_size - 1)
                status = 206

        length = max(0, end - start + 1) if total_size > 0 else 0
        ctype = "application/json" if fpath.suffix == ".json" else "application/octet-stream"

        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
        self.end_headers()

        with self.stats_lock:
            self.stats["requests"] = self.stats.get("requests", 0) + 1
            if status == 206:
                self.stats["range_206"] = self.stats.get("range_206", 0) + 1

        if not send_body or length == 0:
            return

        with fpath.open("rb") as fh:
            fh.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fh.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


class _LoopbackHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class LocalReleaseServer:
    """Context-managed loopback HTTP server (127.0.0.1:0) with Range resume."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve()
        self.stats_lock = threading.Lock()
        self.stats: Dict[str, int] = {"requests": 0, "range_206": 0}
        self._server: Optional[_LoopbackHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.base_url: str = ""

    def start(self) -> str:
        root_dir = self.root_dir
        stats_lock = self.stats_lock
        stats = self.stats

        class BoundHandler(_RangeRequestHandler):
            pass

        BoundHandler.root_dir = root_dir
        BoundHandler.stats_lock = stats_lock
        BoundHandler.stats = stats

        self._server = _LoopbackHTTPServer(("127.0.0.1", 0), BoundHandler)
        host, port = self._server.server_address[:2]
        self.base_url = f"http://{host}:{port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
            finally:
                self._server.server_close()
                self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> "LocalReleaseServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# Resumable Downloader + Atomic Installer / Rollback / Offline Bundle Manager
# ---------------------------------------------------------------------------

def download_with_resume(
    url: str,
    dest_path: Path,
    expected_sha256: str,
    *,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """Download an archive over HTTP with Range (.part) resume & SHA-256 verify."""
    expected = normalize_sha256(expected_sha256)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")

    # Fast path: destination already exists and matches SHA-256.
    if dest_path.is_file():
        actual, size = sha256_file(dest_path)
        if hmac.compare_digest(actual, expected):
            return {
                "url": url,
                "dest": str(dest_path),
                "sha256": actual,
                "size": size,
                "resumed": False,
                "cached": True,
                "status": 200,
            }

    existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
    headers: Dict[str, str] = {"User-Agent": "maya-core-dryrun-h33/1.0"}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    resumed = False
    status_code = 200
    resolved_url = url

    def _open_safe(target_url: str, req_headers: Dict[str, str]) -> Tuple[Any, str]:
        if HAS_MAYA_APP_INSTALL and hasattr(_maya_install, "open_url_with_redirects"):
            no_redir = urllib.request.build_opener(
                urllib.request.ProxyHandler({}),
                _maya_install.downloader._NoRedirectHandler(),
            )
            cfg = _maya_install.DownloadConfig(timeout=timeout, max_retries=0)
            return _maya_install.open_url_with_redirects(
                target_url,
                headers=req_headers,
                config=cfg,
                timeout=timeout,
                opener=no_redir,
                method="GET",
            )
        req_local = urllib.request.Request(target_url, headers=req_headers, method="GET")
        r = opener.open(req_local, timeout=timeout)
        return r, str(getattr(r, "geturl", lambda: target_url)() or target_url)

    try:
        resp_obj, resolved_url = _open_safe(url, headers)
        with resp_obj as resp:
            status_code = int(getattr(resp, "status", 200))
            if existing_bytes > 0 and status_code == 206:
                resumed = True
                mode = "ab"
            else:
                existing_bytes = 0
                mode = "wb"
            with part_path.open(mode) as fh:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        raise DownloadError(f"HTTP {code} downloading {url}") from exc
    except Exception as exc:
        if HAS_MAYA_APP_INSTALL and isinstance(exc, _maya_install.DownloadError):
            raise DownloadError(str(exc)) from exc
        if isinstance(exc, (urllib.error.URLError, OSError)):
            raise DownloadError(f"network error downloading {url}: {exc}") from exc
        raise

    try:
        verified = verify_sha256_file(part_path, expected)
    except HashMismatchError:
        try:
            part_path.unlink()
        except OSError:
            pass
        raise

    size = part_path.stat().st_size
    os.replace(part_path, dest_path)
    return {
        "url": resolved_url,
        "dest": str(dest_path),
        "sha256": verified,
        "size": size,
        "resumed": resumed,
        "resumed_from": existing_bytes if resumed else 0,
        "cached": False,
        "status": status_code,
    }


def fetch_json_loopback(url: str, *, timeout: float = 15.0) -> Dict[str, Any]:
    headers = {"User-Agent": "maya-core-dryrun-h33/1.0", "Accept": "application/json"}
    try:
        if HAS_MAYA_APP_INSTALL and hasattr(_maya_install, "open_url_with_redirects"):
            no_redir = urllib.request.build_opener(
                urllib.request.ProxyHandler({}),
                _maya_install.downloader._NoRedirectHandler(),
            )
            cfg = _maya_install.DownloadConfig(timeout=timeout, max_retries=0)
            resp_obj, _ = _maya_install.open_url_with_redirects(
                url,
                headers=headers,
                config=cfg,
                timeout=timeout,
                opener=no_redir,
                method="GET",
            )
            with resp_obj as resp:
                raw = resp.read(16 * 1024 * 1024)
        else:
            req = urllib.request.Request(url, headers=headers, method="GET")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=timeout) as resp:
                raw = resp.read(16 * 1024 * 1024)
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        raise DownloadError(f"HTTP {code} fetching {url}") from exc
    except Exception as exc:
        if HAS_MAYA_APP_INSTALL and isinstance(exc, _maya_install.DownloadError):
            raise DownloadError(str(exc)) from exc
        if isinstance(exc, (urllib.error.URLError, OSError)):
            raise DownloadError(f"network error fetching {url}: {exc}") from exc
        raise
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise DownloadError(f"expected JSON object from {url}")
    return parsed


def validate_module_dir(
    module_dir: Path,
    *,
    expected_id: str,
    engine_abi: Tuple[int, int] = (MODULE_ABI_MAJOR, MODULE_ABI_MINOR),
) -> Dict[str, Any]:
    """Validate installed module directory (manifest schema + ABI + core_registry)."""
    if HAS_MAYA_APP_INSTALL:
        try:
            _maya_install.validate_module_manifest(
                module_dir, expected_module_id=expected_id, engine_abi=engine_abi
            )
        except Exception as exc:
            raise ModuleCheckError(str(exc)) from exc

    mpath = module_dir / "manifest.json"
    if not mpath.is_file():
        raise ModuleCheckError(f"missing manifest.json in {module_dir}")
    try:
        data = cr.strict_json_loads(mpath.read_text(encoding="utf-8"))
        manifest = cr.Manifest.from_dict(data, path=str(mpath), installed=True, source="installed")
    except Exception as exc:
        raise ModuleCheckError(f"invalid manifest in {module_dir}: {exc}") from exc

    if manifest.id != expected_id:
        raise ModuleCheckError(f"manifest id {manifest.id!r} != expected {expected_id!r}")
    if manifest.id not in IN_SCOPE_MODEL_SET:
        raise OutOfScopeModuleError(f"out-of-scope module {manifest.id!r} rejected during module-check")
    if not manifest.abi_compatible(engine_abi[0], engine_abi[1]):
        raise ModuleCheckError(
            f"module {manifest.id} ABI {manifest.abi.major}.{manifest.abi.minor} "
            f"incompatible with engine ABI {engine_abi[0]}.{engine_abi[1]}"
        )
    lib_path = module_dir / f"libmaya_mod_{expected_id}.so"
    if not lib_path.is_file():
        raise ModuleCheckError(f"missing module library {lib_path.name} in {module_dir}")
    return {
        "id": manifest.id,
        "display_name": manifest.display_name,
        "abi": {"major": manifest.abi.major, "minor": manifest.abi.minor},
        "formats": list(manifest.formats),
        "gguf_architectures": list(manifest.gguf_architectures),
        "library": lib_path.name,
    }


def parse_engine_abi_header(core_dir: Path) -> Tuple[int, int]:
    """Parse MAYA_MODULE_ABI_MAJOR / MINOR from installed include/maya/module_abi.h."""
    hdr = core_dir / "include" / "maya" / "module_abi.h"
    if not hdr.is_file():
        raise ModuleCheckError(f"installed engine missing SDK header: {hdr}")
    text = hdr.read_text(encoding="utf-8")
    m_maj = re.search(r"#\s*define\s+MAYA_MODULE_ABI_MAJOR\s+(\d+)u?", text)
    m_min = re.search(r"#\s*define\s+MAYA_MODULE_ABI_MINOR\s+(\d+)u?", text)
    if not m_maj or not m_min:
        raise ModuleCheckError(f"unable to parse MAYA_MODULE_ABI constants from {hdr}")
    return int(m_maj.group(1)), int(m_min.group(1))


class DryRunInstallManager:
    """Atomic versioned installer for Goal-3 core, GPU packs, and 6 in-scope modules."""

    def __init__(self, data_dir: Path, *, public_key: Union[bytes, str]) -> None:
        self.data_dir = Path(data_dir)
        self.public_key = public_key

    @property
    def core_root(self) -> Path:
        return self.data_dir / "core"

    @property
    def core_current(self) -> Path:
        return self.core_root / "current.json"

    @property
    def modules_root(self) -> Path:
        return self.data_dir / "modules"

    @property
    def downloads_dir(self) -> Path:
        return self.data_dir / "downloads"

    def core_dir(self, version: str) -> Path:
        return self.core_root / validate_version(version)

    def module_root(self, mid: str) -> Path:
        return self.modules_root / validate_in_scope_model_id(mid)

    def module_dir(self, mid: str, version: str) -> Path:
        return self.module_root(mid) / validate_version(version)

    def module_current(self, mid: str) -> Path:
        return self.module_root(mid) / "current.json"

    def get_active_core(self) -> Optional[Dict[str, Any]]:
        if not self.core_current.is_file():
            return None
        return json.loads(self.core_current.read_text(encoding="utf-8"))

    def get_active_module(self, mid: str) -> Optional[Dict[str, Any]]:
        ptr = self.module_current(mid)
        if not ptr.is_file():
            return None
        return json.loads(ptr.read_text(encoding="utf-8"))

    def active_core_binary(self) -> Path:
        active = self.get_active_core()
        if not active or not isinstance(active.get("version"), str):
            raise DryRunError(f"no active core installation under {self.data_dir}")
        cdir = self.core_dir(active["version"])
        exe_cand = cdir / ("maya-core.exe" if os.name == "nt" else "maya-core")
        if not exe_cand.is_file():
            alt = cdir / ("maya-core" if os.name == "nt" else "maya-core.exe")
            exe_cand = alt if alt.is_file() else exe_cand
        if not exe_cand.is_file():
            raise DryRunError(f"active maya-core binary missing: {exe_cand}")
        return exe_cand

    def fetch_verified_index(self, index_url: str) -> Dict[str, Any]:
        doc = fetch_json_loopback(index_url)
        return verify_index_doc(doc, self.public_key)

    @staticmethod
    def _select_entry(section: Mapping[str, Any], version: Optional[str], label: str) -> Tuple[str, Mapping[str, Any]]:
        if version is None:
            latest = section.get("latest")
            if not isinstance(latest, str) or latest not in section:
                raise DryRunError(f"index missing latest entry for {label}")
            version = latest
        ver = validate_version(version)
        entry = section.get(ver)
        if not isinstance(entry, Mapping):
            raise DryRunError(f"{label} version {ver!r} not found in index")
        return ver, entry

    def _promote_core(
        self,
        *,
        version: str,
        core_archive: Path,
        core_sha256: str,
        pack_archives: Mapping[str, Tuple[Path, str]],
        source: str,
    ) -> Dict[str, Any]:
        self.core_root.mkdir(parents=True, exist_ok=True)
        final_dir = self.core_dir(version)
        stage_dir = self.core_root / f".stage-{version}-{secrets.token_hex(6)}"
        try:
            safe_extract_zip(core_archive, stage_dir)
            for pack_id, (pack_zip, _) in sorted(pack_archives.items()):
                validate_pack_id(pack_id)
                safe_extract_zip(pack_zip, stage_dir)

            # Verify core binary & SDK ABI header before atomic promotion.
            exe = stage_dir / ("maya-core.exe" if os.name == "nt" else "maya-core")
            if not exe.is_file():
                alt_exe = stage_dir / ("maya-core" if os.name == "nt" else "maya-core.exe")
                exe = alt_exe if alt_exe.is_file() else exe
            if not exe.is_file():
                exe = stage_dir / "maya-core.exe"
            if not exe.is_file():
                raise ModuleCheckError(f"staged core missing executable under {stage_dir}")
            if os.name != "nt":
                os.chmod(exe, 0o755)
            abi = parse_engine_abi_header(stage_dir)
            if abi != (MODULE_ABI_MAJOR, MODULE_ABI_MINOR):
                raise ModuleCheckError(f"unexpected core header ABI: {abi}")

            backup_dir: Optional[Path] = None
            if final_dir.exists():
                backup_dir = self.core_root / f".backup-{version}-{secrets.token_hex(6)}"
                os.replace(final_dir, backup_dir)
            try:
                os.replace(stage_dir, final_dir)
            except BaseException:
                if backup_dir is not None and backup_dir.exists() and not final_dir.exists():
                    os.replace(backup_dir, final_dir)
                raise
            if backup_dir is not None and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
        except BaseException:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            raise

        old = self.get_active_core()
        old_ver = old.get("version") if isinstance(old, dict) else None
        history = list(old.get("history", [])) if isinstance(old, dict) and isinstance(old.get("history"), list) else []
        if isinstance(old_ver, str) and old_ver and (not history or history[-1] != old_ver):
            history.append(old_ver)
        if not history or history[-1] != version:
            history.append(version)
        prev_ver = old_ver if (isinstance(old_ver, str) and old_ver and old_ver != version) else (
            old.get("previous_version") if isinstance(old, dict) else None
        )

        pointer: Dict[str, Any] = {
            "schema": POINTER_SCHEMA_VERSION,
            "kind": "core",
            "id": "core",
            "version": version,
            "path": str(final_dir),
            "previous_version": prev_ver,
            "history": history,
            "sha256": core_sha256,
            "packs": {pid: sha for pid, (_, sha) in sorted(pack_archives.items())},
            "source": source,
            "installed_at": _utc_now_iso(),
            "verified": True,
        }
        atomic_write_json(self.core_current, pointer)
        return pointer

    def _promote_module(
        self,
        *,
        module_id: str,
        version: str,
        archive_path: Path,
        sha256_hex: str,
        source: str,
    ) -> Dict[str, Any]:
        mid = validate_in_scope_model_id(module_id)
        mroot = self.module_root(mid)
        mroot.mkdir(parents=True, exist_ok=True)
        final_dir = self.module_dir(mid, version)
        stage_dir = mroot / f".stage-{version}-{secrets.token_hex(6)}"
        try:
            safe_extract_zip(archive_path, stage_dir)
            validate_module_dir(stage_dir, expected_id=mid)

            backup_dir: Optional[Path] = None
            if final_dir.exists():
                backup_dir = mroot / f".backup-{version}-{secrets.token_hex(6)}"
                os.replace(final_dir, backup_dir)
            try:
                os.replace(stage_dir, final_dir)
            except BaseException:
                if backup_dir is not None and backup_dir.exists() and not final_dir.exists():
                    os.replace(backup_dir, final_dir)
                raise
            if backup_dir is not None and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
        except BaseException:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            raise

        old = self.get_active_module(mid)
        old_ver = old.get("version") if isinstance(old, dict) else None
        history = list(old.get("history", [])) if isinstance(old, dict) and isinstance(old.get("history"), list) else []
        if isinstance(old_ver, str) and old_ver and (not history or history[-1] != old_ver):
            history.append(old_ver)
        if not history or history[-1] != version:
            history.append(version)
        prev_ver = old_ver if (isinstance(old_ver, str) and old_ver and old_ver != version) else (
            old.get("previous_version") if isinstance(old, dict) else None
        )

        pointer: Dict[str, Any] = {
            "schema": POINTER_SCHEMA_VERSION,
            "kind": "module",
            "id": mid,
            "version": version,
            "path": str(final_dir),
            "previous_version": prev_ver,
            "history": history,
            "sha256": sha256_hex,
            "source": source,
            "installed_at": _utc_now_iso(),
            "verified": True,
        }
        atomic_write_json(self.module_current(mid), pointer)
        return pointer

    def install_release(
        self,
        index_url: str,
        *,
        version: Optional[str] = None,
        packs: Sequence[str] = ("cuda13",),
        modules: Sequence[str] = IN_SCOPE_MODELS,
    ) -> Dict[str, Any]:
        """Install verified core + GPU pack(s) + in-scope model modules from index_url."""
        # Reject out-of-scope modules before any network I/O.
        checked_mods = [validate_in_scope_model_id(m) for m in modules]
        checked_packs = [validate_pack_id(p) for p in packs]
        if sum(1 for p in checked_packs if p.startswith("cuda")) > 1:
            raise DryRunError("single-CUDA-pack rule: cannot co-install multiple CUDA packs")

        verified_index = self.fetch_verified_index(index_url)
        c_ver, core_entry = self._select_entry(verified_index["core"], version, "core")
        core_url = str(core_entry["url"])
        core_sha = normalize_sha256(str(core_entry["sha256"]))
        core_dest = self.downloads_dir / str(core_entry["filename"])
        dl_core = download_with_resume(core_url, core_dest, core_sha)

        pack_downloads: Dict[str, Dict[str, Any]] = {}
        pack_archives: Dict[str, Tuple[Path, str]] = {}
        for pid in checked_packs:
            p_ver, p_entry = self._select_entry(verified_index["packs"][pid], c_ver, f"pack {pid}")
            p_url = str(p_entry["url"])
            p_sha = normalize_sha256(str(p_entry["sha256"]))
            p_dest = self.downloads_dir / str(p_entry["filename"])
            dl_pack = download_with_resume(p_url, p_dest, p_sha)
            pack_downloads[pid] = dl_pack
            pack_archives[pid] = (p_dest, dl_pack["sha256"])

        core_ptr = self._promote_core(
            version=c_ver,
            core_archive=core_dest,
            core_sha256=dl_core["sha256"],
            pack_archives=pack_archives,
            source=core_url,
        )

        mod_pointers: Dict[str, Dict[str, Any]] = {}
        mod_downloads: Dict[str, Dict[str, Any]] = {}
        for mid in checked_mods:
            m_ver, m_entry = self._select_entry(verified_index["modules"][mid], c_ver, f"module {mid}")
            m_url = str(m_entry["url"])
            m_sha = normalize_sha256(str(m_entry["sha256"]))
            m_dest = self.downloads_dir / str(m_entry["filename"])
            dl_mod = download_with_resume(m_url, m_dest, m_sha)
            mod_downloads[mid] = dl_mod
            mod_pointers[mid] = self._promote_module(
                module_id=mid,
                version=m_ver,
                archive_path=m_dest,
                sha256_hex=dl_mod["sha256"],
                source=m_url,
            )

        return {
            "version": c_ver,
            "core": core_ptr,
            "core_download": dl_core,
            "pack_downloads": pack_downloads,
            "modules": mod_pointers,
            "module_downloads": mod_downloads,
        }

    def module_check_all(self, modules: Sequence[str] = IN_SCOPE_MODELS) -> Dict[str, Any]:
        """Run --module-check across active core ABI header and all installed modules."""
        active_core = self.get_active_core()
        if not active_core:
            raise ModuleCheckError("no active core installed")
        core_path = Path(active_core["path"])
        abi = parse_engine_abi_header(core_path)
        checked: Dict[str, Any] = {}
        for mid in modules:
            validate_in_scope_model_id(mid)
            ptr = self.get_active_module(mid)
            if not ptr:
                raise ModuleCheckError(f"required module {mid!r} is not installed")
            mpath = Path(ptr["path"])
            info = validate_module_dir(mpath, expected_id=mid, engine_abi=abi)
            info["version"] = ptr["version"]
            checked[mid] = info
        return {
            "ok": True,
            "core_version": active_core["version"],
            "engine_abi": {"major": abi[0], "minor": abi[1]},
            "modules_checked": len(checked),
            "modules": checked,
        }

    def rollback_core(self) -> Dict[str, Any]:
        """Atomic rollback of <data>/core/current.json to previous verified version."""
        current = self.get_active_core()
        if not current:
            raise RollbackError("no active core installation to roll back")
        active_ver = str(current["version"])
        prev_ver = current.get("previous_version")
        if not isinstance(prev_ver, str) or not prev_ver or prev_ver == active_ver:
            raise RollbackError(f"no previous core version recorded for {active_ver}")
        target_dir = self.core_dir(prev_ver)
        has_bin = (target_dir / "maya-core").is_file() or (target_dir / "maya-core.exe").is_file()
        if not target_dir.is_dir() or not has_bin:
            raise RollbackError(f"previous core version directory missing or incomplete: {target_dir}")
        parse_engine_abi_header(target_dir)

        history = [v for v in current.get("history", []) if isinstance(v, str)]
        while history and history[-1] == active_ver:
            history.pop()
        if not history or history[-1] != prev_ver:
            history.append(prev_ver)
        earlier = [v for v in history[:-1] if v != prev_ver]

        updated: Dict[str, Any] = {
            "schema": POINTER_SCHEMA_VERSION,
            "kind": "core",
            "id": "core",
            "version": prev_ver,
            "path": str(target_dir),
            "previous_version": earlier[-1] if earlier else None,
            "history": history,
            "rolled_back_from": active_ver,
            "rolled_back_at": _utc_now_iso(),
            "verified": True,
        }
        atomic_write_json(self.core_current, updated)
        return updated

    def rollback_module(self, mid: str) -> Dict[str, Any]:
        """Atomic rollback of <data>/modules/<id>/current.json to previous verified version."""
        mid = validate_in_scope_model_id(mid)
        current = self.get_active_module(mid)
        if not current:
            raise RollbackError(f"no active installation for module {mid!r}")
        active_ver = str(current["version"])
        prev_ver = current.get("previous_version")
        if not isinstance(prev_ver, str) or not prev_ver or prev_ver == active_ver:
            raise RollbackError(f"no previous version recorded for module {mid!r}")
        target_dir = self.module_dir(mid, prev_ver)
        validate_module_dir(target_dir, expected_id=mid)

        history = [v for v in current.get("history", []) if isinstance(v, str)]
        while history and history[-1] == active_ver:
            history.pop()
        if not history or history[-1] != prev_ver:
            history.append(prev_ver)
        earlier = [v for v in history[:-1] if v != prev_ver]

        updated: Dict[str, Any] = {
            "schema": POINTER_SCHEMA_VERSION,
            "kind": "module",
            "id": mid,
            "version": prev_ver,
            "path": str(target_dir),
            "previous_version": earlier[-1] if earlier else None,
            "history": history,
            "rolled_back_from": active_ver,
            "rolled_back_at": _utc_now_iso(),
            "verified": True,
        }
        atomic_write_json(self.module_current(mid), updated)
        return updated

    def create_offline_bundle(
        self,
        out_zip: Path,
        index_doc: Mapping[str, Any],
        artifacts_dir: Path,
        *,
        version: str,
        packs: Sequence[str] = ("cuda13",),
        modules: Sequence[str] = IN_SCOPE_MODELS,
    ) -> Dict[str, Any]:
        """Create offline signed bundle zip (``maya bundle``) with zero network I/O."""
        verified_index = verify_index_doc(index_doc, self.public_key)
        ver = validate_version(version)
        checked_packs = [validate_pack_id(p) for p in packs]
        checked_mods = [validate_in_scope_model_id(m) for m in modules]

        items: List[Tuple[str, str, str, Mapping[str, Any]]] = []
        _, core_entry = self._select_entry(verified_index["core"], ver, "core")
        items.append(("core", "core", ver, core_entry))
        for pid in checked_packs:
            _, p_entry = self._select_entry(verified_index["packs"][pid], ver, f"pack {pid}")
            items.append(("pack", pid, ver, p_entry))
        for mid in checked_mods:
            _, m_entry = self._select_entry(verified_index["modules"][mid], ver, f"module {mid}")
            items.append(("module", mid, ver, m_entry))

        out_zip.parent.mkdir(parents=True, exist_ok=True)
        tmp_zip = out_zip.with_name(f".{out_zip.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}")
        bundle_entries: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        try:
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr(
                    "index.json",
                    (json.dumps(verified_index, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"),
                )
                for kind, item_id, item_ver, entry in items:
                    fname = str(entry["filename"])
                    expected_sha = normalize_sha256(str(entry["sha256"]))
                    src_path = artifacts_dir / fname
                    if not src_path.is_file():
                        raise BundleError(f"artifact missing for bundle: {src_path}")
                    verified_sha = verify_sha256_file(src_path, expected_sha)
                    arcname = f"artifacts/{kind}/{item_id}/{item_ver}/{fname}"
                    zf.write(src_path, arcname=arcname)
                    bundle_entries.append({
                        "kind": kind,
                        "id": item_id,
                        "version": item_ver,
                        "sha256": verified_sha,
                        "arcname": arcname,
                        "size": src_path.stat().st_size,
                    })
                manifest = {
                    "schema": BUNDLE_SCHEMA_VERSION,
                    "created_at": _utc_now_iso(),
                    "version": ver,
                    "artifacts": bundle_entries,
                }
                zf.writestr(
                    "bundle_manifest.json",
                    (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"),
                )
            os.replace(tmp_zip, out_zip)
        except BaseException:
            try:
                tmp_zip.unlink()
            except OSError:
                pass
            raise

        digest, size = sha256_file(out_zip)
        return {
            "bundle_path": str(out_zip),
            "version": ver,
            "size": size,
            "sha256": digest,
            "artifact_count": len(bundle_entries),
            "timing_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def setup_from_bundle(self, bundle_zip: Path) -> Dict[str, Any]:
        """Install offline from signed bundle zip (``setup --from <zip>``) with ZERO network."""
        if not bundle_zip.is_file() or not zipfile.is_zipfile(bundle_zip):
            raise BundleError(f"invalid offline bundle zip: {bundle_zip}")

        with zipfile.ZipFile(bundle_zip, "r") as zf:
            names = set(zf.namelist())
            if "index.json" not in names or "bundle_manifest.json" not in names:
                raise BundleError("offline bundle missing index.json or bundle_manifest.json")
            index_doc = json.loads(zf.read("index.json").decode("utf-8"))
            bundle_manifest = json.loads(zf.read("bundle_manifest.json").decode("utf-8"))

            # Fail closed on Ed25519 signature BEFORE writing anything to data_dir.
            verified_index = verify_index_doc(index_doc, self.public_key)

            artifacts = bundle_manifest.get("artifacts")
            if not isinstance(artifacts, list) or not artifacts:
                raise BundleError("bundle_manifest.json contains no artifacts")

            core_arts = [a for a in artifacts if a.get("kind") == "core"]
            pack_arts = [a for a in artifacts if a.get("kind") == "pack"]
            mod_arts = [a for a in artifacts if a.get("kind") == "module"]
            if len(core_arts) != 1:
                raise BundleError(f"expected exactly 1 core artifact in bundle, found {len(core_arts)}")

            with tempfile.TemporaryDirectory(prefix="maya-offline-stage-") as tmp_str:
                tmp_dir = Path(tmp_str)

                def _extract_verified(art: Mapping[str, Any], idx_entry: Mapping[str, Any]) -> Tuple[Path, str]:
                    arcname = str(art.get("arcname", ""))
                    if arcname not in names:
                        raise BundleError(f"bundle artifact missing: {arcname!r}")
                    _safe_extract_member_path(tmp_dir, arcname)
                    expected_sha = normalize_sha256(str(idx_entry["sha256"]))
                    out_file = tmp_dir / f"{expected_sha[:12]}-{Path(arcname).name}"
                    with zf.open(arcname, "r") as src, out_file.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=256 * 1024)
                    verified_sha = verify_sha256_file(out_file, expected_sha)
                    return out_file, verified_sha

                c_ver = validate_version(str(core_arts[0]["version"]))
                _, core_idx = self._select_entry(verified_index["core"], c_ver, "core")
                core_file, core_sha = _extract_verified(core_arts[0], core_idx)

                pack_files: Dict[str, Tuple[Path, str]] = {}
                for pa in pack_arts:
                    pid = validate_pack_id(str(pa["id"]))
                    p_ver = validate_version(str(pa["version"]))
                    _, p_idx = self._select_entry(verified_index["packs"][pid], p_ver, f"pack {pid}")
                    pack_files[pid] = _extract_verified(pa, p_idx)

                mod_files: List[Tuple[str, str, Path, str]] = []
                for ma in mod_arts:
                    mid = validate_in_scope_model_id(str(ma["id"]))
                    m_ver = validate_version(str(ma["version"]))
                    _, m_idx = self._select_entry(verified_index["modules"][mid], m_ver, f"module {mid}")
                    m_file, m_sha = _extract_verified(ma, m_idx)
                    mod_files.append((mid, m_ver, m_file, m_sha))

                # Only promote after EVERY signature & SHA-256 in the bundle succeeded!
                core_ptr = self._promote_core(
                    version=c_ver,
                    core_archive=core_file,
                    core_sha256=core_sha,
                    pack_archives=pack_files,
                    source=f"bundle:{bundle_zip.name}",
                )
                mod_ptrs: Dict[str, Dict[str, Any]] = {}
                for mid, m_ver, m_file, m_sha in mod_files:
                    mod_ptrs[mid] = self._promote_module(
                        module_id=mid,
                        version=m_ver,
                        archive_path=m_file,
                        sha256_hex=m_sha,
                        source=f"bundle:{bundle_zip.name}",
                    )

        return {
            "bundle": str(bundle_zip),
            "version": core_ptr["version"],
            "core": core_ptr,
            "modules": mod_ptrs,
        }


# ---------------------------------------------------------------------------
# Live Engine Probing & Inference Runners
# ---------------------------------------------------------------------------

def run_engine_packs_devices(maya_core_bin: Path, *, timeout: float = 30.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(maya_core_bin), "--packs"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise DryRunError(
            f"maya-core --packs failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
        )
    lines = [ln.rstrip() for ln in proc.stdout.splitlines() if ln.strip()]
    stripped = [ln.strip() for ln in lines]
    cuda_devices = [ln for ln in stripped if ln.startswith("cuda:")]
    sycl_devices = [ln for ln in stripped if ln.startswith("sycl:")]
    hip_devices = [ln for ln in stripped if ln.startswith("hip:")]
    packs_found = [
        ln
        for ln in stripped
        if ln in ("cpu", "cuda13", "cuda12", "hip", "sycl", "metal") or ln.startswith("hip-")
    ]
    return {
        "returncode": proc.returncode,
        "lines": lines,
        "packs_found": packs_found,
        "has_cpu": "cpu" in packs_found,
        "has_cuda13": "cuda13" in packs_found,
        "has_cuda12": "cuda12" in packs_found,
        "has_sycl": "sycl" in packs_found,
        "has_hip": any(p == "hip" or p.startswith("hip-") for p in packs_found),
        "cuda_device_count": len(cuda_devices),
        "cuda_devices": cuda_devices,
        "sycl_device_count": len(sycl_devices),
        "sycl_devices": sycl_devices,
        "hip_device_count": len(hip_devices),
        "hip_devices": hip_devices,
        "gpu_device_count": len(cuda_devices) + len(sycl_devices) + len(hip_devices),
        "timing_ms": round(elapsed_ms, 2),
    }


def run_engine_inspect(maya_core_bin: Path, gguf_path: Path, *, timeout: float = 30.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(maya_core_bin), "--inspect", str(gguf_path), "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise DryRunError(
            f"maya-core --inspect failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
        )
    parsed = json.loads(proc.stdout)
    parsed["_timing_ms"] = round(elapsed_ms, 2)
    return parsed


def run_engine_inference(
    maya_core_bin: Path,
    gguf_path: Path,
    *,
    backend: str,
    gpus: Optional[str] = None,
    ids: str = "1,2,3,4,5",
    n_tokens: int = 16,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    cmd: List[str] = [
        str(maya_core_bin),
        "--model",
        str(gguf_path),
        "--backend",
        backend,
    ]
    if gpus is not None:
        cmd.extend(["--gpus", gpus])
    cmd.extend(["--ids", ids, "-n", str(n_tokens), "--greedy", "--repeatable"])

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise DryRunError(
            f"maya-core inference ({backend}) failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
        )

    token_ids: List[int] = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if s.startswith("ids "):
            token_ids = [int(tok.strip()) for tok in s[4:].split(",") if tok.strip()]
            break
    if len(token_ids) != n_tokens:
        raise DryRunError(
            f"maya-core inference ({backend}) expected {n_tokens} tokens, got {len(token_ids)} "
            f"(stdout={proc.stdout!r}, stderr={proc.stderr!r})"
        )
    return {
        "backend": backend,
        "gpus": gpus,
        "prompt_ids": ids,
        "token_ids": token_ids,
        "token_ids_csv": ",".join(str(t) for t in token_ids),
        "timing_ms": round(elapsed_ms, 2),
        "returncode": proc.returncode,
    }


# ---------------------------------------------------------------------------
# Negative Security Suite (Fail-Closed & Zero Partial Artifacts)
# ---------------------------------------------------------------------------

def _list_leftover_stage_entries(root: Path) -> List[str]:
    if not root.exists():
        return []
    leftovers: List[str] = []
    for p in root.rglob("*"):
        if p.name.startswith(".stage-") or p.name.startswith(".backup-") or p.name.endswith(".part"):
            leftovers.append(str(p.relative_to(root)))
    return leftovers


def run_negative_security_checks(
    staged: StagedRelease,
    bundle_path: Path,
    base_url: str,
    *,
    server_root: Path,
) -> Dict[str, Any]:
    """Verify tampered SHA-256, forged Ed25519 signature, tampered index, and tampered bundle fail closed."""
    results: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="maya-h33-neg-") as neg_root_str:
        neg_root = Path(neg_root_str)

        # 1. Forged Ed25519 signature (wrong signing key) -> MUST fail closed, zero writes
        attacker_seed, _ = generate_ed25519_keypair()
        forged_index = rewrite_index_urls_and_resign(staged.index_v1, base_url, attacker_seed)
        forged_path = server_root / "forged-index.json"
        atomic_write_json(forged_path, forged_index)
        data_forged = neg_root / "data_forged"
        mgr_forged = DryRunInstallManager(data_forged, public_key=staged.public_key_hex)
        forged_rejected = False
        forged_err = ""
        try:
            mgr_forged.install_release(f"{base_url}/forged-index.json", version="1.0.0", packs=tuple(staged.index_v1["packs"].keys())[:1])
        except SignatureError as exc:
            forged_rejected = True
            forged_err = str(exc)
        finally:
            if forged_path.exists():
                forged_path.unlink()
        if not forged_rejected:
            raise DryRunError("SECURITY FAILURE: forged Ed25519 signature was not rejected")
        if data_forged.exists():
            raise DryRunError(f"SECURITY FAILURE: forged install left artifacts in {data_forged}")
        results["forged_ed25519_signature"] = {
            "passed": True,
            "error": forged_err,
            "leftover_artifacts": [],
        }

        # 2. Tampered index.json payload after valid signature -> MUST fail closed
        tampered_idx = rewrite_index_urls_and_resign(staged.index_v1, base_url, staged.seed_bytes)
        tampered_idx["version"] = "9.9.9"  # mutated after signing!
        tampered_idx_path = server_root / "tampered-index.json"
        atomic_write_json(tampered_idx_path, tampered_idx)
        data_tidx = neg_root / "data_tampered_index"
        mgr_tidx = DryRunInstallManager(data_tidx, public_key=staged.public_key_hex)
        tidx_rejected = False
        tidx_err = ""
        try:
            mgr_tidx.install_release(f"{base_url}/tampered-index.json", version="1.0.0", packs=tuple(staged.index_v1["packs"].keys())[:1])
        except SignatureError as exc:
            tidx_rejected = True
            tidx_err = str(exc)
        finally:
            if tampered_idx_path.exists():
                tampered_idx_path.unlink()
        if not tidx_rejected or data_tidx.exists():
            raise DryRunError("SECURITY FAILURE: tampered index payload was not rejected cleanly")
        results["tampered_index_payload"] = {
            "passed": True,
            "error": tidx_err,
            "leftover_artifacts": [],
        }

        # 3. Tampered archive SHA-256 on served module zip -> MUST fail closed with zero partial artifacts
        orig_mod_fname = staged.index_v1["modules"]["qwen4moe"]["1.0.0"]["filename"]
        tampered_mod_fname = f"tampered-{orig_mod_fname}"
        orig_bytes = (server_root / orig_mod_fname).read_bytes()
        corrupted = bytearray(orig_bytes)
        corrupted[-1] ^= 0xFF
        tampered_mod_path = server_root / tampered_mod_fname
        tampered_mod_path.write_bytes(bytes(corrupted))

        # Build a validly signed index pointing qwen4moe url at the corrupted file while keeping original sha256
        sha_idx = json.loads(json.dumps(rewrite_index_urls_and_resign(staged.index_v1, base_url, staged.seed_bytes)))
        sha_idx["modules"]["qwen4moe"]["1.0.0"]["url"] = f"{base_url}/{tampered_mod_fname}"
        sha_idx["modules"]["qwen4moe"]["1.0.0"]["urls"] = [f"{base_url}/{tampered_mod_fname}"]
        sha_idx = sign_index_doc(sha_idx, staged.seed_bytes)
        sha_idx_path = server_root / "tampered-sha-index.json"
        atomic_write_json(sha_idx_path, sha_idx)

        data_sha = neg_root / "data_tampered_sha"
        mgr_sha = DryRunInstallManager(data_sha, public_key=staged.public_key_hex)
        sha_rejected = False
        sha_err = ""
        try:
            mgr_sha.install_release(
                f"{base_url}/tampered-sha-index.json",
                version="1.0.0",
                packs=(),
                modules=("qwen4moe",),
            )
        except HashMismatchError as exc:
            sha_rejected = True
            sha_err = str(exc)
        finally:
            for p in (tampered_mod_path, sha_idx_path):
                if p.exists():
                    p.unlink()
        leftovers = _list_leftover_stage_entries(data_sha)
        qwen_installed = mgr_sha.get_active_module("qwen4moe") is not None
        if not sha_rejected or leftovers or qwen_installed:
            raise DryRunError(
                f"SECURITY FAILURE: tampered SHA-256 check failed "
                f"(rejected={sha_rejected}, leftovers={leftovers}, installed={qwen_installed})"
            )
        results["tampered_archive_sha256"] = {
            "passed": True,
            "error": sha_err,
            "leftover_artifacts": leftovers,
        }

        # 4. Tampered offline bundle archive -> setup --from MUST fail closed, zero core/modules promoted
        bad_bundle = neg_root / "tampered-bundle.zip"
        with zipfile.ZipFile(bundle_path, "r") as zin, zipfile.ZipFile(bad_bundle, "w", compression=zipfile.ZIP_STORED) as zout:
            for info in zin.infolist():
                payload = zin.read(info.filename)
                if info.filename.startswith("artifacts/module/qwen4moe/"):
                    mut = bytearray(payload)
                    mut[-1] ^= 0x5A
                    payload = bytes(mut)
                zout.writestr(info, payload)

        data_bad_bundle = neg_root / "data_bad_bundle"
        mgr_bb = DryRunInstallManager(data_bad_bundle, public_key=staged.public_key_hex)
        bb_rejected = False
        bb_err = ""
        try:
            mgr_bb.setup_from_bundle(bad_bundle)
        except HashMismatchError as exc:
            bb_rejected = True
            bb_err = str(exc)
        bb_leftovers = _list_leftover_stage_entries(data_bad_bundle)
        if not bb_rejected or bb_leftovers or mgr_bb.get_active_core() is not None:
            raise DryRunError(
                f"SECURITY FAILURE: tampered offline bundle left artifacts "
                f"(rejected={bb_rejected}, leftovers={bb_leftovers})"
            )
        results["tampered_offline_bundle"] = {
            "passed": True,
            "error": bb_err,
            "leftover_artifacts": bb_leftovers,
        }

    return results


# ---------------------------------------------------------------------------
# Windows MSVC /W4 /WX Full-Tree Static Gate Runner (All 7 Checks)
# ---------------------------------------------------------------------------

def run_windows_msvc_full_tree_gate(
    repo_root: Path = REPO_ROOT,
    *,
    retirement_mode: str = "full-1a",
) -> Dict[str, Any]:
    """Execute all 7 cross-platform / Windows MSVC static portability gates."""
    if retirement_mode != "full-1a":
        raise ValueError(f"unsupported retirement_mode: {retirement_mode!r}")
    commands = FULL_1A_GATE_COMMANDS
    t_all = time.perf_counter()
    checks: List[Dict[str, Any]] = []
    all_ok = True
    child_env = dict(os.environ)
    child_env["PYTHONUTF8"] = "1"
    child_env["PYTHONIOENCODING"] = "utf-8"
    for name, cmd in commands:
        t0 = time.perf_counter()
        script_rel = cmd[1] if len(cmd) > 1 else ""
        script_path = repo_root / script_rel if script_rel else None
        if script_path is not None and not script_path.is_file():
            all_ok = False
            checks.append({
                "name": name,
                "command": " ".join(cmd[1:]),
                "passed": False,
                "returncode": 2,
                "timing_ms": 0.0,
                "summary": f"missing_script: {script_rel}",
            })
            continue
        proc = subprocess.run(
            list(cmd),
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=child_env,
            timeout=180,
            check=False,
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ok = proc.returncode == 0
        if not ok:
            all_ok = False
        combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        tail_lines = [ln for ln in combined.splitlines() if ln.strip()][-4:]
        checks.append({
            "name": name,
            "command": " ".join(cmd[1:]),
            "passed": ok,
            "returncode": proc.returncode,
            "timing_ms": dt_ms,
            "summary": " | ".join(tail_lines),
        })
    return {
        "passed": all_ok,
        "retirement_mode": retirement_mode,
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "timing_ms": round((time.perf_counter() - t_all) * 1000.0, 2),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Full End-to-End Dry-Run Orchestrator
# ---------------------------------------------------------------------------

def run_full_dryrun(
    *,
    engine_bin: Path = DEFAULT_ENGINE_BIN,
    cuda13_pack: Path = DEFAULT_CUDA13_PACK,
    pack_id: Optional[str] = None,
    gpu_backend: str = "auto",
    gguf_model: Path = DEFAULT_GGUF_MODEL,
    repo_root: Path = REPO_ROOT,
    include_win_gate: bool = True,
    retirement_mode: str = "full-1a",
    compresslevel: int = 1,
) -> Dict[str, Any]:
    """Execute the complete H33 local end-to-end Goal-3 release dry-run."""
    t_total = time.perf_counter()
    eff_pack_id = infer_pack_id(cuda13_pack, pack_id)
    report: Dict[str, Any] = {
        "task": "H33",
        "dry_run_local_only": True,
        "maya_app_install_detected": HAS_MAYA_APP_INSTALL,
        "ed25519_backend": "cryptography" if HAS_CRYPTOGRAPHY else "pure-python",
        "engine_bin": str(engine_bin),
        "pack_id": eff_pack_id,
        "cuda13_pack": str(cuda13_pack),
        "pack_id": eff_pack_id,
        "gguf_model": str(gguf_model),
        "in_scope_models": list(IN_SCOPE_MODELS),
        "out_of_scope_models_rejected": [],
    }

    # Step 0: Scope enforcement check (all 5 out-of-scope + unknown ID MUST fail)
    rejected_oos: List[str] = []
    for bad_id in (*OUT_OF_SCOPE_MODELS, "unknown-model-xyz"):
        try:
            validate_in_scope_model_id(bad_id)
        except OutOfScopeModuleError:
            rejected_oos.append(bad_id)
        else:
            raise DryRunError(f"SCOPE FAILURE: out-of-scope model {bad_id!r} was not rejected!")
    report["out_of_scope_models_rejected"] = rejected_oos

    with tempfile.TemporaryDirectory(prefix="maya-h33-dryrun-") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        staging_dir = tmp_root / "staging"
        data1_dir = tmp_root / "data1"
        data2_dir = tmp_root / "data2"
        bundle_dir = tmp_root / "bundles"

        # Step 1: Assemble deterministic v1.0.0 & v1.1.0 release zips + Ed25519 sign
        staged = stage_multi_version_release(
            staging_dir,
            engine_bin=engine_bin,
            cuda13_pack=cuda13_pack,
            pack_id=eff_pack_id,
            repo_root=repo_root,
            versions=("1.0.0", "1.1.0"),
            compresslevel=compresslevel,
        )
        # Verify signed index using BOTH default (cryptography) AND pure-Python RFC 8032!
        verify_index_doc(staged.index_v1, staged.public_key_hex, force_pure_python=False)
        verify_index_doc(staged.index_v1, staged.public_key_hex, force_pure_python=True)
        verify_index_doc(staged.index_latest, staged.public_key_hex, force_pure_python=False)
        verify_index_doc(staged.index_latest, staged.public_key_hex, force_pure_python=True)

        report["staging"] = {
            "platform": staged.platform,
            "versions": list(staged.versions),
            "public_key_hex": staged.public_key_hex,
            "reproducibility_verified": staged.reproducibility_verified,
            "dual_ed25519_verified": True,
            "timing_ms": staged.timing_ms,
            "archives": {
                name: {
                    "size": art.size,
                    "sha256": art.sha256,
                    "build_ms": art.build_ms,
                    "entry_count": len(art.entries),
                }
                for name, art in sorted(staged.archives.items())
            },
        }

        # Step 2..6 + Negative Security Checks over ephemeral loopback HTTP server
        with LocalReleaseServer(staging_dir) as srv:
            base_url = srv.base_url
            live_idx_v1 = rewrite_index_urls_and_resign(staged.index_v1, base_url, staged.seed_bytes)
            live_idx_latest = rewrite_index_urls_and_resign(staged.index_latest, base_url, staged.seed_bytes)
            atomic_write_json(staging_dir / "index-1.0.0.json", live_idx_v1)
            atomic_write_json(staging_dir / "index.json", live_idx_latest)

            mgr1 = DryRunInstallManager(data1_dir, public_key=staged.public_key_hex)

            # Pre-seed a partial .part file for qwen4moe v1.0.0 to exercise real HTTP 206 Range resume!
            qwen_fname = live_idx_v1["modules"]["qwen4moe"]["1.0.0"]["filename"]
            qwen_full = (staging_dir / qwen_fname).read_bytes()
            mgr1.downloads_dir.mkdir(parents=True, exist_ok=True)
            partial_len = max(1, len(qwen_full) // 2)
            (mgr1.downloads_dir / f"{qwen_fname}.part").write_bytes(qwen_full[:partial_len])

            # Clean install v1.0.0 core + primary pack + all 6 modules
            t_inst = time.perf_counter()
            inst_v1 = mgr1.install_release(
                f"{base_url}/index-1.0.0.json",
                version="1.0.0",
                packs=(eff_pack_id,),
                modules=IN_SCOPE_MODELS,
            )
            inst_v1_ms = round((time.perf_counter() - t_inst) * 1000.0, 2)
            if not inst_v1["module_downloads"]["qwen4moe"]["resumed"]:
                raise DryRunError("HTTP Range resume check did not exercise 206 Partial Content")
            report["install_v1_0_0"] = {
                "version": inst_v1["version"],
                "core_dir": inst_v1["core"]["path"],
                "packs_installed": sorted(inst_v1["core"]["packs"].keys()),
                "modules_installed": sorted(inst_v1["modules"].keys()),
                "range_resume_verified": True,
                "range_resume_bytes": inst_v1["module_downloads"]["qwen4moe"]["resumed_from"],
                "http_206_count": srv.stats.get("range_206", 0),
                "timing_ms": inst_v1_ms,
            }

            # Step 3: Live installed binary --packs & --inspect --json
            installed_bin_v1 = mgr1.active_core_binary()
            packs_probe = run_engine_packs_devices(installed_bin_v1)
            eff_backend = gpu_backend.strip().lower()
            if eff_backend == "auto":
                if eff_pack_id.startswith("cuda") and packs_probe["cuda_device_count"] >= 1:
                    eff_backend = "cuda"
                elif eff_pack_id == "sycl" and packs_probe["sycl_device_count"] >= 1:
                    eff_backend = "sycl"
                elif (eff_pack_id == "hip" or eff_pack_id.startswith("hip-")) and packs_probe["hip_device_count"] >= 1:
                    eff_backend = "hip"
                else:
                    eff_backend = "cpu"
            has_expected_pack = (eff_pack_id in packs_probe["packs_found"]) or (
                (eff_pack_id == "hip" or eff_pack_id.startswith("hip-")) and packs_probe["has_hip"]
            )
            if not packs_probe["has_cpu"]:
                raise DryRunError(f"installed maya-core --packs missing cpu backend: {packs_probe}")
            if eff_backend != "cpu" and not has_expected_pack:
                raise DryRunError(f"installed maya-core --packs missing pack {eff_pack_id}: {packs_probe}")
            if eff_backend == "cuda" and packs_probe["cuda_device_count"] < 1:
                raise DryRunError(f"installed maya-core --packs found 0 CUDA devices: {packs_probe}")
            if eff_backend == "sycl" and packs_probe["sycl_device_count"] < 1:
                raise DryRunError(f"installed maya-core --packs found 0 SYCL devices: {packs_probe}")
            if eff_backend == "hip" and packs_probe["hip_device_count"] < 1:
                raise DryRunError(f"installed maya-core --packs found 0 HIP devices: {packs_probe}")
            eff_gpus = "0" if eff_backend != "cpu" else None
            report["effective_backend"] = eff_backend
            inspect_probe = run_engine_inspect(installed_bin_v1, gguf_model)
            if inspect_probe.get("architecture") != "qwen4exp" or not inspect_probe.get("tensor_map", {}).get("ok"):
                raise DryRunError(f"installed maya-core --inspect returned unexpected result: {inspect_probe}")
            report["engine_discovery"] = {
                "packs_devices": packs_probe,
                "inspect": {
                    "architecture": inspect_probe.get("architecture"),
                    "name": inspect_probe.get("name"),
                    "module_id": inspect_probe.get("module", {}).get("id"),
                    "tensor_map_ok": inspect_probe.get("tensor_map", {}).get("ok"),
                    "total_tensors": inspect_probe.get("tensor_map", {}).get("total_tensors"),
                    "backends_available": inspect_probe.get("backends", {}).get("available"),
                    "timing_ms": inspect_probe.get("_timing_ms"),
                },
            }

            # Step 4: Post-install --module-check across all 6 installed modules & ABI 1.0
            mod_check_v1 = mgr1.module_check_all(IN_SCOPE_MODELS)
            report["module_check_v1_0_0"] = mod_check_v1

            # Step 5: Live CPU vs GPU inference on installed v1.0.0 binary + primary pack
            cpu_inf = run_engine_inference(installed_bin_v1, gguf_model, backend="cpu")
            cuda_inf_v1 = run_engine_inference(installed_bin_v1, gguf_model, backend=eff_backend, gpus=eff_gpus)
            if cpu_inf["token_ids"] != cuda_inf_v1["token_ids"]:
                raise DryRunError(
                    f"{eff_backend.upper()} vs CPU token mismatch on v1.0.0: "
                    f"cpu={cpu_inf['token_ids_csv']} vs gpu={cuda_inf_v1['token_ids_csv']}"
                )
            report["inference_v1_0_0"] = {
                "cpu": cpu_inf,
                "cuda_gpu0": cuda_inf_v1,
                "bit_exact_match": True,
            }

            # Step 6: Atomic update v1.0.0 -> v1.1.0, verify live inference, then rollback -> v1.0.0
            t_upd = time.perf_counter()
            inst_v11 = mgr1.install_release(
                f"{base_url}/index.json",
                version=None,  # latest = 1.1.0
                packs=(eff_pack_id,),
                modules=IN_SCOPE_MODELS,
            )
            upd_ms = round((time.perf_counter() - t_upd) * 1000.0, 2)
            active_after_update = mgr1.get_active_core()
            if not active_after_update or active_after_update["version"] != "1.1.0":
                raise DryRunError(f"update failed to activate 1.1.0: {active_after_update}")
            if active_after_update.get("previous_version") != "1.0.0":
                raise DryRunError(f"update did not preserve previous_version=1.0.0: {active_after_update}")

            installed_bin_v11 = mgr1.active_core_binary()
            cuda_inf_v11 = run_engine_inference(installed_bin_v11, gguf_model, backend=eff_backend, gpus=eff_gpus)
            if cuda_inf_v11["token_ids"] != cpu_inf["token_ids"]:
                raise DryRunError("v1.1.0 GPU inference diverged from CPU reference")

            t_rb = time.perf_counter()
            rb_core = mgr1.rollback_core()
            rb_mods = {mid: mgr1.rollback_module(mid)["version"] for mid in IN_SCOPE_MODELS}
            rb_ms = round((time.perf_counter() - t_rb) * 1000.0, 2)
            if rb_core["version"] != "1.0.0" or rb_core.get("rolled_back_from") != "1.1.0":
                raise DryRunError(f"core rollback unexpected state: {rb_core}")
            if any(v != "1.0.0" for v in rb_mods.values()):
                raise DryRunError(f"module rollback unexpected state: {rb_mods}")

            installed_bin_rb = mgr1.active_core_binary()
            cuda_inf_rb = run_engine_inference(installed_bin_rb, gguf_model, backend=eff_backend, gpus=eff_gpus)
            if cuda_inf_rb["token_ids"] != cpu_inf["token_ids"]:
                raise DryRunError("post-rollback v1.0.0 GPU inference diverged from CPU reference")

            report["update_and_rollback"] = {
                "updated_to": inst_v11["version"],
                "update_timing_ms": upd_ms,
                "v1_1_0_cuda_bit_exact": True,
                "v1_1_0_cuda_timing_ms": cuda_inf_v11["timing_ms"],
                "rolled_back_from": rb_core["rolled_back_from"],
                "active_after_rollback": rb_core["version"],
                "modules_after_rollback": rb_mods,
                "rollback_timing_ms": rb_ms,
                "post_rollback_cuda_bit_exact": True,
                "post_rollback_cuda_timing_ms": cuda_inf_rb["timing_ms"],
            }

            # Step 7a: Create offline bundle zip (maya bundle) while staging_dir is intact
            bundle_path = bundle_dir / f"maya-offline-bundle-1.0.0-{staged.platform}.zip"
            bundle_info = mgr1.create_offline_bundle(
                bundle_path,
                live_idx_v1,
                staging_dir,
                version="1.0.0",
                packs=(eff_pack_id,),
                modules=IN_SCOPE_MODELS,
            )

            # Step 8: Negative security checks (while server is still up)
            report["negative_security_checks"] = run_negative_security_checks(
                staged,
                bundle_path,
                base_url,
                server_root=staging_dir,
            )
            report["http_server_stats"] = dict(srv.stats)

        # --- HTTP SERVER IS NOW COMPLETELY SHUT DOWN (ZERO NETWORK ACCESS) ---

        # Step 7b: Clean offline setup --from <bundle.zip> into isolated <data2>
        t_off = time.perf_counter()
        mgr2 = DryRunInstallManager(data2_dir, public_key=staged.public_key_hex)
        offline_res = mgr2.setup_from_bundle(bundle_path)
        off_ms = round((time.perf_counter() - t_off) * 1000.0, 2)

        mod_check_off = mgr2.module_check_all(IN_SCOPE_MODELS)
        offline_bin = mgr2.active_core_binary()
        packs_off = run_engine_packs_devices(offline_bin)
        cuda_inf_off = run_engine_inference(offline_bin, gguf_model, backend=eff_backend, gpus=eff_gpus)
        if cuda_inf_off["token_ids"] != cpu_inf["token_ids"]:
            raise DryRunError("offline <data2> GPU inference diverged from CPU reference")

        report["offline_bundle_setup"] = {
            "bundle": bundle_info,
            "zero_network_server_stopped": True,
            "setup_timing_ms": off_ms,
            "installed_version": offline_res["version"],
            "modules_installed": sorted(offline_res["modules"].keys()),
            "module_check_passed": mod_check_off["ok"],
            "cuda_device_count": packs_off["cuda_device_count"],
            "gpu_device_count": packs_off["gpu_device_count"],
            "cuda_inference_bit_exact": True,
            "cuda_inference_token_ids_csv": cuda_inf_off["token_ids_csv"],
            "cuda_inference_timing_ms": cuda_inf_off["timing_ms"],
        }

    # Step 9: Full-tree Windows MSVC /W4 /WX static gate (all 7 cross-platform checks)
    skipped_required_checks: List[str] = []
    if include_win_gate:
        win_gate = run_windows_msvc_full_tree_gate(repo_root, retirement_mode=retirement_mode)
        report["windows_msvc_full_tree_gate"] = win_gate
        if not win_gate["passed"]:
            raise DryRunError(
                f"Windows MSVC full-tree gate failed: "
                f"{win_gate['passed_checks']}/{win_gate['total_checks']} passed"
            )
    else:
        skipped_required_checks.append("windows_msvc_full_tree_gate")

    report["skipped_required_checks"] = skipped_required_checks
    report["release_gate_complete"] = len(skipped_required_checks) == 0
    report["total_timing_ms"] = round((time.perf_counter() - t_total) * 1000.0, 2)
    report["passed"] = True
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="H33 real end-to-end local Goal-3 pack/module release dry-run & Windows MSVC gate"
    )
    ap.add_argument("--engine-bin", default=str(DEFAULT_ENGINE_BIN), help="Path to built maya-core binary")
    ap.add_argument("--cuda13-pack", "--pack", dest="cuda13_pack", default=str(DEFAULT_CUDA13_PACK), help="Path to built backend pack (.so/.dll/.dylib)")
    ap.add_argument("--pack-id", default=None, choices=list(ALLOWED_PACKS), help="Backend pack id (auto-inferred from filename if omitted)")
    ap.add_argument("--gpu-backend", default="auto", choices=["auto", "cuda", "sycl", "hip", "cpu"], help="Execution backend for live inference parity check (default: auto)")
    ap.add_argument("--gguf", default=str(DEFAULT_GGUF_MODEL), help="Path to tiny GGUF model for live inference")
    ap.add_argument("--repo-root", default=str(REPO_ROOT), help="Path to repository root")
    ap.add_argument("--retirement-mode", default="full-1a", choices=["full-1a"], help="Cross-platform gate command set mode")
    ap.add_argument("--skip-win-gate", action="store_true", help="Skip the 7-check Windows MSVC full-tree gate (marks release_gate_complete=false and exits non-zero unless --allow-partial is set)")
    ap.add_argument("--allow-partial", action="store_true", help="Allow exit code 0 when required platform checks were skipped")
    ap.add_argument("--compresslevel", type=int, default=1, choices=range(0, 10), help="Zip deflate level (default: 1)")
    ap.add_argument("--json", action="store_true", dest="json_out", help="Print full structured JSON report")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        result = run_full_dryrun(
            engine_bin=Path(args.engine_bin),
            cuda13_pack=Path(args.cuda13_pack),
            pack_id=args.pack_id,
            gpu_backend=args.gpu_backend,
            gguf_model=Path(args.gguf),
            repo_root=Path(args.repo_root),
            include_win_gate=not args.skip_win_gate,
            retirement_mode=args.retirement_mode,
            compresslevel=args.compresslevel,
        )
    except DryRunError as exc:
        if args.json_out:
            print(json.dumps({"passed": False, "error": str(exc)}, indent=2, sort_keys=True))
        else:
            print(f"H33 DRY-RUN FAILED: {exc}", file=sys.stderr)
        return 1

    incomplete = not bool(result.get("release_gate_complete", True))
    if incomplete and not args.allow_partial:
        result["passed"] = False
        result["error"] = (
            "required platform checks were skipped: "
            + ", ".join(result.get("skipped_required_checks") or [])
        )
        if args.json_out:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            print(f"H33 DRY-RUN INCOMPLETE (FAIL): {result['error']}", file=sys.stderr)
        return 1

    if args.json_out:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        eff_b = result.get("effective_backend", "cuda")
        pd = result["engine_discovery"]["packs_devices"]
        verdict = "PASS" if not incomplete else "PARTIAL-PASS"
        print(
            f"H33 DRY-RUN {verdict} ({result['total_timing_ms']:.1f} ms) | "
            f"pack={result.get('pack_id', 'cuda13')} backend={eff_b} | "
            f"GPUs={pd.get('gpu_device_count', pd.get('cuda_device_count', 0))} | "
            f"EXACT={result['inference_v1_0_0']['bit_exact_match']} | "
            f"tokens={result['inference_v1_0_0']['cuda_gpu0']['token_ids_csv']}"
        )
        if "windows_msvc_full_tree_gate" in result:
            wg = result["windows_msvc_full_tree_gate"]
            print(f"  Windows MSVC full-tree gate: {wg['passed_checks']}/{wg['total_checks']} PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
