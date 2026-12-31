# SPDX-License-Identifier: MIT
"""Cryptographic verification primitives for the Maya Goal-3 Fast Installer.

Provides:
- Canonical JSON serialization for deterministic index.json signing/verification.
- Ed25519 signing and verification using ``cryptography`` when available, with a
  zero-dependency pure-Python RFC 8032 Ed25519 fallback.
- Streaming SHA-256 file hashing and constant-time verification.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

try:
    from cryptography.exceptions import InvalidSignature as _CryptoInvalidSignature
    from cryptography.hazmat.primitives import serialization as _crypto_serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519 as _crypto_ed25519

    HAS_CRYPTOGRAPHY = True
except Exception:  # pragma: no cover - optional dependency fallback
    _CryptoInvalidSignature = Exception  # type: ignore[assignment,misc]
    _crypto_serialization = None  # type: ignore[assignment]
    _crypto_ed25519 = None  # type: ignore[assignment]
    HAS_CRYPTOGRAPHY = False


_HEX_64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX_128_RE = re.compile(r"^[0-9a-fA-F]{128}$")

# ASN.1 DER prefixes for Ed25519 SPKI (public) and PKCS#8 (private) keys (RFC 8410).
_ED25519_SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")
_ED25519_PKCS8_PREFIX = bytes.fromhex("302e020100300506032b657004220420")

# RFC 8032 Section 5.1 Ed25519 curve parameters.
_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)  # sqrt(-1) mod p

_Point = Tuple[int, int, int, int]  # Extended twisted Edwards coordinates (X, Y, Z, T)
_IDENTITY: _Point = (0, 1, 1, 0)


def _recover_x(y: int, sign: int) -> int:
    """Recover x coordinate on Ed25519 from y and sign bit (RFC 8032 Section 5.1.3)."""
    if y >= _P:
        raise SignatureError("non-canonical Ed25519 point coordinate")
    u = (y * y - 1) % _P
    v = (_D * y * y + 1) % _P
    v3 = (v * v * v) % _P
    v7 = (v3 * v3 * v) % _P
    x = (u * v3 * pow((u * v7) % _P, (_P - 5) // 8, _P)) % _P
    vx2 = (v * x * x) % _P
    if (vx2 - u) % _P != 0:
        if (vx2 + u) % _P != 0:
            raise SignatureError("point is not on the Ed25519 curve")
        x = (x * _I) % _P
    if x == 0 and sign == 1:
        raise SignatureError("invalid Ed25519 negative zero encoding")
    if (x & 1) != sign:
        x = _P - x
    return x


def _make_base_point() -> _Point:
    by = (4 * pow(5, _P - 2, _P)) % _P
    bx = _recover_x(by, 0)
    return (bx, by, 1, (bx * by) % _P)


class CryptoError(Exception):
    """Base error for installer cryptographic operations."""


class SignatureError(CryptoError):
    """Raised when an Ed25519 signature or key is missing, malformed, or invalid."""


class HashMismatchError(CryptoError):
    """Raised when a file or payload digest does not match its expected SHA-256."""

    def __init__(self, message: str, *, expected: str = "", actual: str = "") -> None:
        super().__init__(message)
        self.expected = expected
        self.actual = actual


_BASE_POINT: _Point = _make_base_point()


def _point_add(p: _Point, q: _Point) -> _Point:
    """Complete twisted Edwards point addition (RFC 8032 Section 5.1.4)."""
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (2 * _D * t1 * t2) % _P
    d = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _point_equal(p: _Point, q: _Point) -> bool:
    x1, y1, z1, _ = p
    x2, y2, z2, _ = q
    return ((x1 * z2 - x2 * z1) % _P == 0) and ((y1 * z2 - y2 * z1) % _P == 0)


def _scalar_mult(scalar: int, point: _Point) -> _Point:
    acc = _IDENTITY
    addend = point
    k = scalar
    while k > 0:
        if k & 1:
            acc = _point_add(acc, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return acc


def _encode_point(point: _Point) -> bytes:
    x, y, z, _ = point
    z_inv = pow(z, _P - 2, _P)
    x_aff = (x * z_inv) % _P
    y_aff = (y * z_inv) % _P
    encoded = bytearray(y_aff.to_bytes(32, "little"))
    encoded[31] |= (x_aff & 1) << 7
    return bytes(encoded)


def _decode_point(raw: bytes) -> _Point:
    if len(raw) != 32:
        raise SignatureError(f"expected 32-byte Ed25519 point, got {len(raw)} bytes")
    sign = (raw[31] >> 7) & 1
    y = int.from_bytes(raw, "little") & ((1 << 255) - 1)
    x = _recover_x(y, sign)
    return (x, y, 1, (x * y) % _P)


def _clamp_scalar(digest_low: bytes) -> int:
    buf = bytearray(digest_low)
    buf[0] &= 248
    buf[31] &= 127
    buf[31] |= 64
    return int.from_bytes(buf, "little")


def _ed25519_public_from_seed_pure(seed: bytes) -> bytes:
    if len(seed) != 32:
        raise SignatureError(f"expected 32-byte Ed25519 seed, got {len(seed)} bytes")
    h = hashlib.sha512(seed).digest()
    a = _clamp_scalar(h[:32])
    return _encode_point(_scalar_mult(a, _BASE_POINT))


def _ed25519_sign_pure(seed: bytes, message: bytes) -> bytes:
    if len(seed) != 32:
        raise SignatureError(f"expected 32-byte Ed25519 seed, got {len(seed)} bytes")
    h = hashlib.sha512(seed).digest()
    a = _clamp_scalar(h[:32])
    prefix = h[32:]
    pub = _encode_point(_scalar_mult(a, _BASE_POINT))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    r_bytes = _encode_point(_scalar_mult(r, _BASE_POINT))
    k = int.from_bytes(hashlib.sha512(r_bytes + pub + message).digest(), "little") % _L
    s = (r + k * a) % _L
    return r_bytes + s.to_bytes(32, "little")


def _ed25519_verify_pure(public_key: bytes, message: bytes, signature: bytes) -> None:
    if len(public_key) != 32:
        raise SignatureError(f"expected 32-byte Ed25519 public key, got {len(public_key)} bytes")
    if len(signature) != 64:
        raise SignatureError(f"expected 64-byte Ed25519 signature, got {len(signature)} bytes")
    point_a = _decode_point(public_key)
    r_bytes = signature[:32]
    point_r = _decode_point(r_bytes)
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        raise SignatureError("Ed25519 signature scalar S is out of range")
    k = int.from_bytes(hashlib.sha512(r_bytes + public_key + message).digest(), "little") % _L
    lhs = _scalar_mult(s, _BASE_POINT)
    rhs = _point_add(point_r, _scalar_mult(k, point_a))
    if not _point_equal(lhs, rhs):
        raise SignatureError("Ed25519 signature verification failed")


def _decode_pem_der(pem_text: str) -> bytes:
    lines = [
        line.strip()
        for line in pem_text.strip().splitlines()
        if line.strip() and not line.strip().startswith("-----")
    ]
    try:
        return base64.b64decode("".join(lines), validate=True)
    except Exception as exc:
        raise SignatureError(f"invalid PEM key encoding: {exc}") from exc


def _decode_key_or_sig(value: Union[bytes, bytearray, memoryview, str], *, expected_len: int, kind: str) -> bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if raw.startswith(b"-----BEGIN "):
            der = _decode_pem_der(raw.decode("ascii"))
            return _extract_raw_from_der(der, expected_len=expected_len, kind=kind)
        if len(raw) != expected_len:
            raise SignatureError(f"expected {expected_len}-byte {kind}, got {len(raw)} bytes")
        return raw

    if not isinstance(value, str):
        raise SignatureError(f"{kind} must be bytes or str, got {type(value).__name__}")

    text = value.strip()
    if not text:
        raise SignatureError(f"empty {kind}")

    if text.startswith("-----BEGIN "):
        der = _decode_pem_der(text)
        return _extract_raw_from_der(der, expected_len=expected_len, kind=kind)

    if text.startswith("hex:"):
        try:
            raw = bytes.fromhex(text[4:].strip())
        except ValueError as exc:
            raise SignatureError(f"invalid hex {kind}: {exc}") from exc
    elif text.startswith(("base64:", "b64:")):
        payload = text.split(":", 1)[1].strip()
        try:
            raw = base64.b64decode(payload, validate=True)
        except Exception as exc:
            raise SignatureError(f"invalid base64 {kind}: {exc}") from exc
    elif len(text) == expected_len * 2 and all(c in "0123456789abcdefABCDEF" for c in text):
        raw = bytes.fromhex(text)
    else:
        padded = text + ("=" * ((4 - len(text) % 4) % 4))
        try:
            raw = base64.b64decode(padded, validate=True)
        except Exception as exc:
            raise SignatureError(f"invalid {kind} encoding: {exc}") from exc

    if len(raw) != expected_len:
        raise SignatureError(f"expected {expected_len}-byte {kind}, got {len(raw)} bytes")
    return raw


def _extract_raw_from_der(der: bytes, *, expected_len: int, kind: str) -> bytes:
    if expected_len == 32:
        if len(der) == len(_ED25519_SPKI_PREFIX) + 32 and der.startswith(_ED25519_SPKI_PREFIX):
            return der[len(_ED25519_SPKI_PREFIX):]
        if len(der) == len(_ED25519_PKCS8_PREFIX) + 32 and der.startswith(_ED25519_PKCS8_PREFIX):
            return der[len(_ED25519_PKCS8_PREFIX):]
    raise SignatureError(f"unsupported PEM/DER encoding for Ed25519 {kind}")


def normalize_ed25519_public_key(public_key: Union[bytes, bytearray, str]) -> bytes:
    """Normalize an Ed25519 public key (raw 32 bytes, hex, base64, or PEM) to raw 32 bytes."""
    return _decode_key_or_sig(public_key, expected_len=32, kind="Ed25519 public key")


def normalize_ed25519_private_key(private_key: Union[bytes, bytearray, str]) -> bytes:
    """Normalize an Ed25519 private seed (raw 32 bytes, hex, base64, or PEM) to raw 32 bytes."""
    return _decode_key_or_sig(private_key, expected_len=32, kind="Ed25519 private key")


def normalize_ed25519_signature(signature: Union[bytes, bytearray, str]) -> bytes:
    """Normalize an Ed25519 signature (raw 64 bytes, hex, or base64) to raw 64 bytes."""
    return _decode_key_or_sig(signature, expected_len=64, kind="Ed25519 signature")


def generate_ed25519_keypair(*, force_pure_python: bool = False) -> Tuple[bytes, bytes]:
    """Generate a fresh ``(private_seed_32b, public_key_32b)`` Ed25519 keypair."""
    seed = os.urandom(32)
    if HAS_CRYPTOGRAPHY and not force_pure_python:
        priv = _crypto_ed25519.Ed25519PrivateKey.from_private_bytes(seed)
        pub = priv.public_key().public_bytes(
            encoding=_crypto_serialization.Encoding.Raw,
            format=_crypto_serialization.PublicFormat.Raw,
        )
        return seed, pub
    return seed, _ed25519_public_from_seed_pure(seed)


def ed25519_public_key_from_private(
    private_key: Union[bytes, bytearray, str],
    *,
    force_pure_python: bool = False,
) -> bytes:
    """Derive the 32-byte raw Ed25519 public key from a 32-byte private seed."""
    seed = normalize_ed25519_private_key(private_key)
    if HAS_CRYPTOGRAPHY and not force_pure_python:
        priv = _crypto_ed25519.Ed25519PrivateKey.from_private_bytes(seed)
        return priv.public_key().public_bytes(
            encoding=_crypto_serialization.Encoding.Raw,
            format=_crypto_serialization.PublicFormat.Raw,
        )
    return _ed25519_public_from_seed_pure(seed)


def active_ed25519_backend(*, force_pure_python: bool = False) -> str:
    """Return the active Ed25519 backend name ('cryptography' or 'pure') honoring MAYA_ED25519_FORCE_PURE."""
    env_force = os.environ.get("MAYA_ED25519_FORCE_PURE", "").strip().lower() in ("1", "true", "yes")
    if force_pure_python or env_force or not HAS_CRYPTOGRAPHY:
        return "pure"
    return "cryptography"


def sign_ed25519(
    private_key: Union[bytes, bytearray, str],
    message: bytes,
    *,
    force_pure_python: bool = False,
) -> bytes:
    """Sign ``message`` with an Ed25519 private seed, returning a 64-byte signature."""
    seed = normalize_ed25519_private_key(private_key)
    if not isinstance(message, (bytes, bytearray, memoryview)):
        raise TypeError("message must be bytes-like")
    msg = bytes(message)
    if active_ed25519_backend(force_pure_python=force_pure_python) == "cryptography":
        priv = _crypto_ed25519.Ed25519PrivateKey.from_private_bytes(seed)
        return priv.sign(msg)
    return _ed25519_sign_pure(seed, msg)


def verify_ed25519(
    public_key: Union[bytes, bytearray, str],
    message: bytes,
    signature: Union[bytes, bytearray, str],
    *,
    force_pure_python: bool = False,
) -> None:
    """Verify an Ed25519 signature over ``message``, raising SignatureError on failure."""
    verify_ed25519_with_backend(
        public_key,
        message,
        signature,
        force_pure_python=force_pure_python,
    )


def verify_ed25519_with_backend(
    public_key: Union[bytes, bytearray, str],
    message: bytes,
    signature: Union[bytes, bytearray, str],
    *,
    force_pure_python: bool = False,
) -> str:
    """Verify an Ed25519 signature over ``message`` and return the backend name used ('cryptography' or 'pure')."""
    pub_raw = normalize_ed25519_public_key(public_key)
    sig_raw = normalize_ed25519_signature(signature)
    if not isinstance(message, (bytes, bytearray, memoryview)):
        raise TypeError("message must be bytes-like")
    msg = bytes(message)
    backend = active_ed25519_backend(force_pure_python=force_pure_python)
    if backend == "cryptography":
        try:
            pub = _crypto_ed25519.Ed25519PublicKey.from_public_bytes(pub_raw)
            pub.verify(sig_raw, msg)
            return "cryptography"
        except _CryptoInvalidSignature as exc:
            raise SignatureError("Ed25519 signature verification failed") from exc
        except ValueError as exc:
            raise SignatureError(f"invalid Ed25519 key or signature: {exc}") from exc
    _ed25519_verify_pure(pub_raw, msg, sig_raw)
    return "pure"


def _reject_duplicate_json_keys(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _reject_non_finite_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant disallowed: {name!r}")


def _parse_finite_float(text: str) -> float:
    val = float(text)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float disallowed: {text!r}")
    return val


def strict_json_loads(raw: Union[str, bytes, bytearray]) -> Any:
    """Strictly decode UTF-8 JSON rejecting duplicate keys at any depth and non-finite numbers."""
    if isinstance(raw, (bytes, bytearray)):
        text = bytes(raw).decode("utf-8", errors="strict")
    elif isinstance(raw, str):
        text = raw
    else:
        raise TypeError(f"expected str or bytes for strict JSON decode, got {type(raw).__name__}")
    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_json_keys,
        parse_constant=_reject_non_finite_constant,
        parse_float=_parse_finite_float,
    )


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize a JSON-compatible object to canonical UTF-8 bytes.

    Keys are sorted lexicographically, whitespace is eliminated, and NaN/Infinity
    are rejected so signatures cover an unambiguous byte sequence.
    """
    try:
        rendered = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise CryptoError(f"payload is not canonically JSON-serializable: {exc}") from exc
    return rendered.encode("utf-8")


def strip_index_signature(index_obj: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a shallow dict copy of ``index_obj`` excluding the ``signature`` field."""
    if not isinstance(index_obj, Mapping):
        raise SignatureError("index payload must be a JSON object")
    return {k: v for k, v in index_obj.items() if k != "signature"}


def sign_index(
    index_obj: Mapping[str, Any],
    private_key: Union[bytes, bytearray, str],
    *,
    key_id: Optional[str] = None,
    encoding: str = "hex",
    force_pure_python: bool = False,
) -> Dict[str, Any]:
    """Sign an ``index.json`` mapping and return a new dict with ``signature`` embedded."""
    body = strip_index_signature(index_obj)
    if key_id is not None:
        body["key_id"] = key_id
    canonical = canonical_json_bytes(body)
    sig = sign_ed25519(private_key, canonical, force_pure_python=force_pure_python)
    if encoding == "hex":
        encoded = sig.hex()
    elif encoding == "base64":
        encoded = base64.b64encode(sig).decode("ascii")
    else:
        raise ValueError(f"unsupported signature encoding: {encoding!r}")
    signed = dict(body)
    signed["signature"] = encoded
    return signed


PublicKeyInput = Union[
    bytes,
    bytearray,
    str,
    Mapping[str, Union[bytes, bytearray, str]],
    Sequence[Union[bytes, bytearray, str]],
]


def _resolve_candidate_keys(
    public_key: PublicKeyInput,
    key_id: Optional[str],
    *,
    require_key_id: bool = False,
) -> Tuple[bytes, ...]:
    if require_key_id and (not isinstance(key_id, str) or not key_id.strip()):
        raise SignatureError("index.json is missing required non-empty 'key_id'")
    if isinstance(public_key, Mapping):
        if key_id is not None:
            if key_id not in public_key:
                raise SignatureError(f"unknown signing key_id: {key_id!r}")
            return (normalize_ed25519_public_key(public_key[key_id]),)
        if not public_key:
            raise SignatureError("trusted public key map is empty")
        return tuple(normalize_ed25519_public_key(v) for v in public_key.values())
    if isinstance(public_key, (list, tuple)):
        if not public_key:
            raise SignatureError("trusted public key list is empty")
        return tuple(normalize_ed25519_public_key(k) for k in public_key)
    return (normalize_ed25519_public_key(public_key),)


def verify_index_signature_with_backend(
    index_obj: Mapping[str, Any],
    public_key: PublicKeyInput,
    *,
    signature: Optional[Union[bytes, bytearray, str]] = None,
    require_key_id: bool = False,
    force_pure_python: bool = False,
) -> Tuple[bytes, str]:
    """Verify the Ed25519 signature of an ``index.json`` object and return ``(canonical_bytes, backend_name)``."""
    if not isinstance(index_obj, Mapping):
        raise SignatureError("index payload must be a JSON object")

    sig_value = signature if signature is not None else index_obj.get("signature")
    if sig_value is None:
        raise SignatureError("index.json is missing required 'signature' field")

    key_id = index_obj.get("key_id")
    if key_id is not None and not isinstance(key_id, str):
        raise SignatureError("index.json 'key_id' must be a string")

    body = strip_index_signature(index_obj)
    canonical = canonical_json_bytes(body)
    candidates = _resolve_candidate_keys(public_key, key_id, require_key_id=require_key_id)

    last_err: Optional[SignatureError] = None
    for pub_raw in candidates:
        try:
            used_backend = verify_ed25519_with_backend(
                pub_raw, canonical, sig_value, force_pure_python=force_pure_python
            )
            return canonical, used_backend
        except SignatureError as exc:
            last_err = exc
    raise last_err if last_err is not None else SignatureError("Ed25519 signature verification failed")


def verify_index_signature(
    index_obj: Mapping[str, Any],
    public_key: PublicKeyInput,
    *,
    signature: Optional[Union[bytes, bytearray, str]] = None,
    require_key_id: bool = False,
    force_pure_python: bool = False,
) -> bytes:
    """Verify the Ed25519 signature of an ``index.json`` object.

    Fails closed (raises ``SignatureError``) if the signature is missing,
    malformed, signed by an unknown key, or does not match the canonical JSON
    payload. Returns the verified canonical JSON bytes on success.
    """
    canonical, _backend = verify_index_signature_with_backend(
        index_obj,
        public_key,
        signature=signature,
        require_key_id=require_key_id,
        force_pure_python=force_pure_python,
    )
    return canonical


def normalize_sha256(expected_sha256: str) -> str:
    """Validate and normalize a 64-character hex SHA-256 digest."""
    if not isinstance(expected_sha256, str):
        raise ValueError("expected_sha256 must be a 64-character hex string")
    digest = expected_sha256.strip()
    if digest.lower().startswith("sha256:"):
        digest = digest[7:].strip()
    if not _HEX_64_RE.match(digest):
        raise ValueError(f"invalid SHA-256 digest format: {expected_sha256!r}")
    return digest.lower()


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Union[str, os.PathLike[str]], *, chunk_size: int = 1024 * 1024) -> str:
    """Compute the lowercase hex SHA-256 digest of a file using streaming reads."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_sha256_file(
    path: Union[str, os.PathLike[str]],
    expected_sha256: str,
    *,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Stream-verify a file's SHA-256 digest in constant time.

    Raises ``HashMismatchError`` on mismatch and returns the normalized digest
    on success.
    """
    expected = normalize_sha256(expected_sha256)
    actual = sha256_file(path, chunk_size=chunk_size)
    if not hmac.compare_digest(actual, expected):
        raise HashMismatchError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}",
            expected=expected,
            actual=actual,
        )
    return actual


__all__ = [
    "CryptoError",
    "HAS_CRYPTOGRAPHY",
    "HashMismatchError",
    "SignatureError",
    "active_ed25519_backend",
    "canonical_json_bytes",
    "ed25519_public_key_from_private",
    "generate_ed25519_keypair",
    "normalize_ed25519_private_key",
    "normalize_ed25519_public_key",
    "normalize_ed25519_signature",
    "normalize_sha256",
    "sha256_bytes",
    "sha256_file",
    "sign_ed25519",
    "sign_index",
    "strict_json_loads",
    "strip_index_signature",
    "verify_ed25519",
    "verify_ed25519_with_backend",
    "verify_index_signature",
    "verify_index_signature_with_backend",
    "verify_sha256_file",
]
