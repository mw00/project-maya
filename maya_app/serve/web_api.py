# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""Clean-room Web UI API helpers for ``maya_app.serve``.

Provides:
- Multimodal image decoding (PNG/PPM/BMP/PIL) and exact vision token accounting (#2322)
- NVMe temperature probe and prefill-peak telemetry (#1701)
- Token usage and cost savings tracker (/api/savings*, /api/usage*) (#1701)
- Strict 6-model catalog (/api/catalog) and download pull state machine (/api/pull*)
- Leftover model-file scanner/cleaner (/api/models/leftovers)
- Sanitised troubleshooting report builder (/api/report) with zero credential leakage (P1-06)

Standard-library only (optional PIL when installed), Python 3.10+.
"""

from __future__ import annotations

import base64
import csv
from datetime import date, timedelta
import hashlib
import io
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .. import registry
from .engine_process import MMI1_MAX_PIXELS, MMI1_MAX_SIDE


# ---------------------------------------------------------------------------
# Vision image decoding and exact vision token counting (#2322, P1-03)
# ---------------------------------------------------------------------------


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _decode_png_stdlib(raw: bytes) -> tuple[int, int, bytes]:
    """Minimal RFC 2083 non-interlaced 8-bit PNG decoder (RGB/RGBA/Gray/GrayA)."""
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG image")
    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_parts: list[bytes] = []
    while pos + 8 <= len(raw):
        length, ctype = struct.unpack(">I4s", raw[pos:pos + 8])
        pos += 8
        chunk = raw[pos:pos + length]
        pos += length + 4  # skip CRC
        if ctype == b"IHDR":
            if len(chunk) < 13:
                raise ValueError("truncated PNG IHDR")
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", chunk[:13])
        elif ctype == b"IDAT":
            idat_parts.append(chunk)
        elif ctype == b"IEND":
            break
    if width <= 0 or height <= 0:
        raise ValueError("invalid PNG dimensions")
    if width > MMI1_MAX_SIDE or height > MMI1_MAX_SIDE or width * height > MMI1_MAX_PIXELS:
        raise ValueError(f"PNG dimensions {width}x{height} exceed MMI1 bounds")
    if bit_depth != 8 or interlace != 0:
        raise ValueError(f"unsupported PNG bit_depth={bit_depth} interlace={interlace}")
    bpp_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if color_type not in bpp_map:
        raise ValueError(f"unsupported PNG color_type={color_type}")
    bpp = bpp_map[color_type]
    stride = width * bpp
    expected_inflated = height * (stride + 1)
    if expected_inflated > MMI1_MAX_PIXELS * 4 + MMI1_MAX_SIDE:
        raise ValueError("PNG expected pixel buffer exceeds MMI1 bounds")
    decomp = zlib.decompressobj()
    decompressed = decomp.decompress(b"".join(idat_parts), expected_inflated + 1)
    if len(decompressed) > expected_inflated or decomp.unconsumed_tail:
        raise ValueError("PNG IDAT decompressed size exceeds expected scanline bounds")
    if not decomp.eof:
        raise ValueError("incomplete PNG compressed IDAT stream")
    if decomp.unused_data:
        raise ValueError("trailing data after PNG IDAT zlib stream")
    if len(decompressed) < expected_inflated:
        raise ValueError("truncated PNG pixel stream")

    prev = bytearray(stride)
    rgb = bytearray(width * height * 3)
    src_off = 0
    dst_off = 0
    for _ in range(height):
        flt = decompressed[src_off]
        src_off += 1
        row = bytearray(decompressed[src_off:src_off + stride])
        src_off += stride
        if flt == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif flt == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif flt == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(a, b, c)) & 0xFF
        elif flt != 0:
            raise ValueError(f"unknown PNG filter type {flt}")
        prev = row
        if color_type == 2:
            rgb[dst_off:dst_off + stride] = row
            dst_off += stride
        elif color_type == 6:
            for x in range(width):
                o = x * 4
                rgb[dst_off] = row[o]
                rgb[dst_off + 1] = row[o + 1]
                rgb[dst_off + 2] = row[o + 2]
                dst_off += 3
        elif color_type == 0:
            for x in range(width):
                v = row[x]
                rgb[dst_off] = v
                rgb[dst_off + 1] = v
                rgb[dst_off + 2] = v
                dst_off += 3
        elif color_type == 4:
            for x in range(width):
                v = row[x * 2]
                rgb[dst_off] = v
                rgb[dst_off + 1] = v
                rgb[dst_off + 2] = v
                dst_off += 3
    return width, height, bytes(rgb)


def _decode_ppm_stdlib(raw: bytes, *, max_decoded_bytes: int | None = None) -> tuple[int, int, bytes]:
    if not raw.startswith(b"P6"):
        raise ValueError("not a P6 PPM image")
    idx = 2
    tokens: list[bytes] = []
    n = len(raw)
    while len(tokens) < 3 and idx < n:
        while idx < n and raw[idx] in b" \t\r\n":
            idx += 1
        if idx < n and raw[idx] == ord("#"):
            while idx < n and raw[idx] != ord("\n"):
                idx += 1
            continue
        start = idx
        while idx < n and raw[idx] not in b" \t\r\n":
            idx += 1
        if idx > start:
            tokens.append(raw[start:idx])
    if len(tokens) != 3:
        raise ValueError("malformed PPM header")
    width, height, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
    if maxval != 255 or width <= 0 or height <= 0:
        raise ValueError("unsupported PPM header values")
    if width > MMI1_MAX_SIDE or height > MMI1_MAX_SIDE or width * height > MMI1_MAX_PIXELS:
        raise ValueError("PPM exceeds MMI1 bounds")
    need = width * height * 3
    if max_decoded_bytes is not None and need > max_decoded_bytes:
        raise ValueError("decoded PPM exceeds remaining request image budget")
    idx += 1  # single whitespace byte after maxval
    if len(raw) - idx < need:
        raise ValueError("truncated PPM pixels")
    return width, height, raw[idx:idx + need]


MAX_IMAGE_ENCODED_BYTES = 32 * 1024 * 1024
MAX_REQUEST_ENCODED_IMAGE_BYTES = MAX_IMAGE_ENCODED_BYTES
MAX_REQUEST_DECODED_IMAGE_BYTES = 128 * 1024 * 1024


def decode_image_bytes(
    raw: bytes,
    *,
    max_decoded_bytes: int | None = None,
) -> tuple[int, int, bytes]:
    """Decode encoded image bytes into ``(width, height, rgb_bytes)`` with strict size/dimension/budget bounds."""
    if not raw:
        raise ValueError("empty image payload")
    if len(raw) > MAX_IMAGE_ENCODED_BYTES:
        raise ValueError(f"encoded image size {len(raw)} exceeds limit {MAX_IMAGE_ENCODED_BYTES}")
    # Fast path for PNG/PPM without requiring Pillow.
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        if max_decoded_bytes is not None and len(raw) >= 24:
            pw, ph = struct.unpack(">II", raw[16:24])
            if pw * ph * 3 > max_decoded_bytes:
                raise ValueError(f"decoded PNG size {pw}x{ph} exceeds remaining request image budget")
        try:
            return _decode_png_stdlib(raw)
        except ValueError as exc:
            msg = str(exc).lower()
            if any(tok in msg for tok in ("exceed", "bounds", "invalid png dimensions", "incomplete png", "trailing data", "truncated png")):
                raise
    if raw[:2] == b"P6":
        return _decode_ppm_stdlib(raw, max_decoded_bytes=max_decoded_bytes)
    try:
        from PIL import Image  # type: ignore[import-not-found]
        with Image.open(io.BytesIO(raw)) as img:
            w, h = img.size
            if w <= 0 or h <= 0 or w > MMI1_MAX_SIDE or h > MMI1_MAX_SIDE or w * h > MMI1_MAX_PIXELS:
                raise ValueError(f"image dimensions {w}x{h} exceed MMI1 bounds")
            if max_decoded_bytes is not None and (w * h * 3) > max_decoded_bytes:
                raise ValueError(f"decoded image {w}x{h} exceeds remaining request image budget")
            rgb_img = img.convert("RGB")
            return int(w), int(h), rgb_img.tobytes()
    except ImportError as exc:
        raise ValueError("image format requires Pillow (PNG/PPM supported built-in)") from exc


def extract_image_bytes(spec: Mapping[str, Any], *, remaining_encoded_bytes: int = MAX_IMAGE_ENCODED_BYTES) -> bytes:
    """Resolve raw bytes for a normalized image block enforcing encoded byte budget BEFORE base64 decoding (P1-S4)."""
    kind = str(spec.get("kind") or "")
    if kind == "base64":
        b64_raw = str(spec.get("data") or "").strip()
    else:
        url = str(spec.get("url") or "").strip()
        if url.startswith("data:") and "," in url:
            _, b64_raw = url.split(",", 1)
            b64_raw = b64_raw.strip()
        else:
            raise ValueError("only inline base64 / data: URI images are accepted for local vision decoding")
    compact = "".join(b64_raw.split())
    if not compact:
        raise ValueError("empty base64 image payload")
    est_bytes = (len(compact) * 3) // 4
    if est_bytes > remaining_encoded_bytes:
        raise ValueError(
            f"encoded image size (~{est_bytes} bytes) exceeds remaining request budget ({remaining_encoded_bytes} bytes)"
        )
    try:
        decoded = base64.b64decode(compact, validate=True)
    except Exception as exc:
        raise ValueError(f"invalid base64 image encoding: {exc}") from exc
    if len(decoded) > remaining_encoded_bytes:
        raise ValueError(
            f"encoded image size ({len(decoded)} bytes) exceeds remaining request budget ({remaining_encoded_bytes} bytes)"
        )
    return decoded


def estimate_vision_tokens_cold(
    width: int,
    height: int,
    *,
    patch_size: int = 14,
    merge_size: int = 2,
    min_tokens: int = 16,
    max_tokens: int = 1280,
) -> int:
    """Deterministic cold vision token count from image geometry (no vision engine spawn)."""
    unit = max(1, int(patch_size) * int(merge_size))
    gw = max(1, int(math.ceil(max(1, int(width)) / unit)))
    gh = max(1, int(math.ceil(max(1, int(height)) / unit)))
    tokens = gw * gh
    return max(int(min_tokens), min(int(max_tokens), tokens))


class VisionTokenCounter:
    """Exact vision token counter with digest cache and cold fallback (#2322).

    Never spawns a vision engine merely to count tokens; when an exact
    ``exact_probe`` callback is attached (for an already-loaded engine), its
    result is cached by image SHA-256 and returned with ``exact=True``.
    Otherwise falls back cleanly to deterministic geometry counting.
    """

    def __init__(
        self,
        *,
        exact_probe: Callable[[int, int, bytes], int | None] | None = None,
        patch_size: int = 14,
        merge_size: int = 2,
    ) -> None:
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[int, bool]] = {}
        self._generation: int = 0
        self._exact_probe = exact_probe
        self._patch_size = patch_size
        self._merge_size = merge_size

    def invalidate_cache(self, *, exact_probe: Callable[[int, int, bytes], int | None] | None = None) -> None:
        """Invalidate cached cold/warm vision token estimates AND bump generation so in-flight probes cannot repopulate stale entries (A25 / P1-03)."""
        with self._lock:
            self._generation += 1
            self._cache.clear()
            self._exact_probe = exact_probe

    def count_image(
        self,
        raw_bytes: bytes,
        *,
        max_decoded_bytes: int | None = None,
    ) -> tuple[int, bool, tuple[int, int, bytes]]:
        """Return ``(token_count, is_exact, (width, height, rgb_bytes))``."""
        w, h, rgb = decode_image_bytes(raw_bytes, max_decoded_bytes=max_decoded_bytes)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        with self._lock:
            cached = self._cache.get(digest)
            gen = self._generation
            probe_fn = self._exact_probe
        if cached is not None:
            return cached[0], cached[1], (w, h, rgb)

        if probe_fn is not None:
            try:
                exact_n = probe_fn(w, h, rgb)
                if exact_n is not None and int(exact_n) > 0:
                    val = (int(exact_n), True)
                    with self._lock:
                        # A25: Only populate cache if runtime generation has NOT advanced since probe started!
                        if self._generation == gen and len(self._cache) < 512:
                            self._cache[digest] = val
                    return val[0], val[1], (w, h, rgb)
            except Exception:
                pass

        est = estimate_vision_tokens_cold(
            w,
            h,
            patch_size=self._patch_size,
            merge_size=self._merge_size,
        )
        with self._lock:
            if self._generation == gen and len(self._cache) < 512:
                self._cache[digest] = (est, False)
        return est, False, (w, h, rgb)


# ---------------------------------------------------------------------------
# Telemetry: NVMe temperatures and prefill peak (#1701)
# ---------------------------------------------------------------------------


def probe_nvme_temps() -> list[dict[str, Any]]:
    """Read NVMe drive temperatures from Linux sysfs hwmon without spawning subprocesses."""
    out: list[dict[str, Any]] = []
    if os.name != "posix":
        return out
    nvme_root = Path("/sys/class/nvme")
    if not nvme_root.is_dir():
        return out
    try:
        for dev in sorted(nvme_root.iterdir()):
            if not dev.is_dir():
                continue
            model_txt = ""
            mfile = dev / "model"
            if mfile.is_file():
                try:
                    model_txt = mfile.read_text(encoding="utf-8", errors="ignore").strip()
                except OSError:
                    pass
            for hwmon in sorted(dev.glob("hwmon*")):
                tfile = hwmon / "temp1_input"
                if not tfile.is_file():
                    continue
                try:
                    milli_c = int(tfile.read_text(encoding="utf-8", errors="ignore").strip())
                    out.append(
                        {
                            "device": dev.name,
                            "model": model_txt,
                            "temp_c": round(milli_c / 1000.0, 1),
                        }
                    )
                    break
                except (OSError, ValueError):
                    continue
    except OSError:
        return out
    return out


# ---------------------------------------------------------------------------
# Savings & usage tracker (/api/savings*, /api/usage*) (#1701)
# ---------------------------------------------------------------------------


from ..pricing import (
    CANONICAL_MODEL_SPECS,
    DEFAULT_API_PRICES,
    PRICES_AS_OF,
    PRICING_SOURCE,
    SUPPORTED_QUANT_IDS,
    VALID_PRICE_KEYS,
    canonical_price_key,
    default_api_price_for,
    is_deepseek_peak_utc,
    resolve_price_key_strict,
    validate_price_entry,
)


class SavingsTracker:
    """Thread-safe token accounting and estimated API cost savings tracker with durable overrides-only persistence (P1-C1)."""

    def __init__(self, *, prices_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._prices_path: Path | None = Path(prices_path) if prices_path is not None else None
        self._overrides: dict[str, dict[str, Any]] = {}
        self._model_overrides: dict[str, dict[str, Any]] = {}
        self._prices: dict[str, dict[str, Any]] = self._compute_effective_prices_locked()
        self._since = time.time()
        self._events: list[dict[str, Any]] = []
        self._by_model: dict[str, dict[str, Any]] = {}
        self._prefill_peak_tps: float = 0.0
        self._decode_peak_tps: float = 0.0
        self._load_persisted_prices()

    def _compute_effective_prices_locked(
        self,
        overrides: Mapping[str, Mapping[str, Any]] | None = None,
        model_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Merge prices at FIELD level: defaults -> non-default model config fields -> explicit user override fields (P1-C1)."""
        eff: dict[str, dict[str, Any]] = {k: dict(v) for k, v in DEFAULT_API_PRICES.items()}
        mov_src = self._model_overrides if model_overrides is None else model_overrides
        for k, fields in mov_src.items():
            base = dict(eff.get(k, DEFAULT_API_PRICES["default"]))
            base.update(fields)
            eff[k] = base
        ov_src = self._overrides if overrides is None else overrides
        for k, fields in ov_src.items():
            base = dict(eff.get(k, DEFAULT_API_PRICES["default"]))
            base.update(fields)
            eff[k] = base
        return eff

    @staticmethod
    def _extract_field_overrides(
        raw_fields: Mapping[str, Any],
        *,
        default_entry: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Validate supplied fields and return ONLY explicit field-level deltas differing from defaults (P1-C1)."""
        validated_full = validate_price_entry(raw_fields, base=default_entry)
        field_deltas: dict[str, Any] = {}
        for fk in raw_fields.keys():
            fks = str(fk)
            if fks in validated_full and validated_full[fks] != default_entry.get(fks):
                field_deltas[fks] = validated_full[fks]
        return field_deltas

    def set_model_override(self, model_id: str, price_override: Mapping[str, Any] | None) -> None:
        """Apply or clear non-default per-model api_price field overrides from model config on startup or switch (P1-C1)."""
        with self._lock:
            try:
                ckey = resolve_price_key_strict(model_id)
            except ValueError:
                return
            if price_override is None:
                self._model_overrides.pop(ckey, None)
            else:
                default_entry = DEFAULT_API_PRICES.get(ckey, DEFAULT_API_PRICES["default"])
                deltas = self._extract_field_overrides(price_override, default_entry=default_entry)
                if not deltas:
                    self._model_overrides.pop(ckey, None)
                else:
                    self._model_overrides[ckey] = deltas
            self._prices = self._compute_effective_prices_locked()

    def _load_persisted_prices(self, *, strict: bool = False) -> None:
        if self._prices_path is None:
            return
        if self._prices_path.is_symlink():
            if strict:
                raise OSError(f"persisted prices file is a symlink: {self._prices_path}")
            return
        if not self._prices_path.is_file():
            if strict:
                self._overrides = {}
                self._prices = self._compute_effective_prices_locked()
            return
        try:
            doc = json.loads(self._prices_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            if strict:
                raise OSError(f"failed to read/parse persisted prices from {self._prices_path}: {exc}") from exc
            return
        if not isinstance(doc, Mapping):
            if strict:
                raise ValueError(f"persisted prices file {self._prices_path} is not a JSON object")
            return
        raw_map = doc.get("overrides") if isinstance(doc.get("overrides"), Mapping) else (
            doc.get("prices") if isinstance(doc.get("prices"), Mapping) else None
        )
        if not isinstance(raw_map, Mapping):
            if strict:
                raise ValueError(f"persisted prices file {self._prices_path} missing overrides/prices object")
            return
        loaded_overrides: dict[str, dict[str, Any]] = {}
        seen_canonical: dict[str, str] = {}
        for key, val in raw_map.items():
            if not isinstance(val, Mapping):
                continue
            try:
                ckey = resolve_price_key_strict(str(key))
            except ValueError:
                continue
            if ckey in seen_canonical:
                # Reject conflicting stored aliases mapping to one canonical key (P1-C1).
                raise ValueError(
                    f"conflicting stored price aliases for {ckey!r}: {seen_canonical[ckey]!r} and {key!r}"
                )
            seen_canonical[ckey] = str(key)
            default_entry = DEFAULT_API_PRICES.get(ckey, DEFAULT_API_PRICES["default"])
            try:
                deltas = self._extract_field_overrides(val, default_entry=default_entry)
            except ValueError:
                continue
            if deltas:
                loaded_overrides[ckey] = deltas
        self._overrides = loaded_overrides
        self._prices = self._compute_effective_prices_locked()

    def _sync_after_replace_locked(self, *, expect_file: bool = True) -> None:
        """Durable sync after os.replace or unlink on prices_path (A27: never suppress EACCES/EBADF/EPERM)."""
        if self._prices_path is None:
            return
        if os.name != "nt":
            import errno as _errno

            try:
                dfd = os.open(str(self._prices_path.parent), os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            except OSError as exc:
                ignorable = {
                    _errno.EINVAL,
                    getattr(_errno, "ENOTSUP", _errno.EINVAL),
                    getattr(_errno, "EOPNOTSUPP", _errno.EINVAL),
                }
                if exc.errno not in ignorable:
                    raise
        elif expect_file and self._prices_path.is_file():
            wfd = os.open(str(self._prices_path), os.O_RDWR | getattr(os, "O_BINARY", 0))
            try:
                os.fsync(wfd)
            finally:
                os.close(wfd)

    def _restore_prices_bytes_locked(self, prev_bytes: bytes | None) -> bool:
        """Durable rollback of prices_path to prev_bytes (with parent-dir fsync on both replace and unlink, A27)."""
        if self._prices_path is None:
            return True
        import secrets as _secrets

        try:
            if prev_bytes is None:
                self._prices_path.unlink(missing_ok=True)
                self._sync_after_replace_locked(expect_file=False)
                return not self._prices_path.exists()
            rb_tmp = self._prices_path.with_name(
                f".{self._prices_path.name}.rb.{os.getpid()}.{_secrets.token_hex(6)}"
            )
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_BINARY"):
                flags |= os.O_BINARY
            try:
                fd = os.open(str(rb_tmp), flags, 0o600)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(prev_bytes)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(rb_tmp, self._prices_path)
                self._sync_after_replace_locked(expect_file=True)
            finally:
                if rb_tmp.exists():
                    try:
                        rb_tmp.unlink()
                    except OSError:
                        pass
            return self._prices_path.is_file() and self._prices_path.read_bytes() == prev_bytes
        except OSError:
            return False

    def _persist_overrides_atomic_locked(self, candidate_overrides: Mapping[str, Mapping[str, Any]]) -> None:
        """Write field-level overrides atomically, distinguishing pre-replace vs post-replace sync failures (A27).

        If a post-replace durability sync fails, attempts durable atomic rollback to
        previous on-disk bytes; if rollback cannot complete durably, performs a checked
        disk reload and reports explicit uncertain state (NEVER falsely claiming
        reconciled!) if either undo or checked reload fails.
        """
        if self._prices_path is None:
            return
        import secrets as _secrets

        self._prices_path.parent.mkdir(parents=True, exist_ok=True)
        prev_bytes: bytes | None = None
        if self._prices_path.is_file() and not self._prices_path.is_symlink():
            prev_bytes = self._prices_path.read_bytes()
        payload = {
            "schema": 2,
            "prices_as_of": PRICES_AS_OF,
            "overrides": {k: dict(v) for k, v in sorted(candidate_overrides.items()) if v},
        }
        rendered = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        tmp = self._prices_path.with_name(f".{self._prices_path.name}.tmp.{os.getpid()}.{_secrets.token_hex(6)}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        replaced = False
        try:
            fd = os.open(str(tmp), flags, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(rendered)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self._prices_path)
            replaced = True
            self._sync_after_replace_locked(expect_file=True)
        except BaseException as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            if replaced:
                restored = self._restore_prices_bytes_locked(prev_bytes)
                if not restored:
                    try:
                        self._load_persisted_prices(strict=True)
                    except Exception as reload_exc:
                        raise OSError(
                            f"price save durability sync failed after file replacement; durable rollback failed AND "
                            f"checked disk reload failed: state is uncertain ({exc}; reload: {reload_exc})"
                        ) from exc
                    raise OSError(
                        f"price save durability sync failed after file replacement and durable rollback failed "
                        f"(state is uncertain until next durable save; reloaded observed disk state: {exc})"
                    ) from exc
            raise

    def record(
        self,
        *,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
        prompt_ms: float = 0.0,
        decode_ms: float = 0.0,
        now_ts: float | None = None,
        source: str = "api",
    ) -> None:
        pt = max(0, int(prompt_tokens))
        ct = max(0, int(completion_tokens))
        cached = max(0, min(pt, int(cached_tokens)))
        fresh = pt - cached
        rt = max(0, int(reasoning_tokens))

        ts = time.time() if now_ts is None else float(now_ts)
        ckey = canonical_price_key(model)
        with self._lock:
            p = self._prices.get(model) or self._prices.get(ckey) or self._prices["default"]
            mult = 1.0
            peak_factor = float(p.get("peak_factor", 1.0) or 1.0)
            if ckey == "ds4" and peak_factor > 1.0 and is_deepseek_peak_utc(ts):
                mult = peak_factor
            saved_usd = (
                (fresh / 1_000_000.0) * float(p["input_per_m"])
                + (cached / 1_000_000.0) * float(p["cached_per_m"])
                + (ct / 1_000_000.0) * float(p["output_per_m"])
            ) * mult
            entry = self._by_model.setdefault(
                model,
                {
                    "model": model,
                    "requests": 0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "cache_write_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                    "saved_usd": 0.0,
                },
            )
            entry["requests"] += 1
            entry["prompt_tokens"] += pt
            entry["cached_tokens"] += cached
            entry["cache_write_tokens"] += fresh
            entry["completion_tokens"] += ct
            entry["reasoning_tokens"] += rt
            entry["saved_usd"] = round(entry["saved_usd"] + saved_usd, 6)

            if prompt_ms > 0.0 and fresh > 0:
                tps = (fresh * 1000.0) / float(prompt_ms)
                if tps > self._prefill_peak_tps:
                    self._prefill_peak_tps = round(tps, 2)
            if decode_ms > 0.0 and ct > 0:
                dtps = (ct * 1000.0) / float(decode_ms)
                if dtps > self._decode_peak_tps:
                    self._decode_peak_tps = round(dtps, 2)

            self._events.append(
                {
                    "ts": ts,
                    "source": source,
                    "model": model,
                    "prompt_tokens": pt,
                    "cached_tokens": cached,
                    "cache_write_tokens": fresh,
                    "completion_tokens": ct,
                    "reasoning_tokens": rt,
                    "saved_usd": round(saved_usd, 6),
                }
            )
            if len(self._events) > 5000:
                self._events = self._events[-5000:]

    @property
    def prefill_peak_tps(self) -> float:
        with self._lock:
            return self._prefill_peak_tps

    @property
    def decode_peak_tps(self) -> float:
        with self._lock:
            return self._decode_peak_tps

    def savings_snapshot(self) -> dict[str, Any]:
        with self._lock:
            total_usd = round(sum(v["saved_usd"] for v in self._by_model.values()), 6)
            total_prompt = sum(v["prompt_tokens"] for v in self._by_model.values())
            total_comp = sum(v["completion_tokens"] for v in self._by_model.values())
            return {
                "total_usd": total_usd,
                "since": self._since,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_comp,
                "models": [dict(v) for v in self._by_model.values()],
                "prices": {k: dict(v) for k, v in self._prices.items()},
                "effective_prices": {k: dict(v) for k, v in self._prices.items()},
                "default_prices": {k: dict(v) for k, v in DEFAULT_API_PRICES.items()},
                "prices_as_of": PRICES_AS_OF,
            }

    @staticmethod
    def _usage_start(period: str, now: float) -> float:
        if period == "all":
            return 0.0
        days = {"today": 1, "7": 7, "30": 30}.get(period)
        if days:
            start = date.fromtimestamp(now) - timedelta(days=days - 1)
            return time.mktime(start.timetuple())
        window = {"day": 1, "24h": 1, "week": 7, "7d": 7, "month": 30, "30d": 30}.get(period)
        if window:
            return now - window * 86400
        raise ValueError("unsupported usage period")

    def usage_snapshot(self, period: str = "all") -> dict[str, Any]:
        now = time.time()
        try:
            start = self._usage_start(period, now)
        except ValueError:
            start = 0.0
        today = date.fromtimestamp(now)
        with self._lock:
            first = date.fromtimestamp(min(e["ts"] for e in self._events)) if self._events else None
            begin = date.fromtimestamp(start) if start else first or today
            rows = [e for e in self._events if e["ts"] >= start]
            monthly = (today - begin).days > 30
            grouped: dict[tuple[str, str], dict[str, Any]] = {}
            bars: dict[str, dict[str, Any]] = {}
            if not monthly:
                for offset in range((today - begin).days + 1):
                    key = (begin + timedelta(days=offset)).isoformat()
                    bars[key] = {"key": key, "web": 0, "api": 0}
            for event in rows:
                source = "web" if event.get("source") == "web" else "api"
                name = event["model"]
                row = grouped.setdefault((source, name), {
                    "source": source, "name": name, "read": 0, "written": 0, "requests": 0,
                })
                row["read"] += event["prompt_tokens"]
                row["written"] += event["completion_tokens"]
                row["requests"] += 1
                key = date.fromtimestamp(event["ts"]).isoformat()[:7 if monthly else 10]
                bar = bars.setdefault(key, {"key": key, "web": 0, "api": 0})
                bar[source] += event["prompt_tokens"] + event["completion_tokens"]
            by_model: dict[str, dict[str, Any]] = {}
            for r in rows:
                m = by_model.setdefault(
                    r["model"],
                    {
                        "model": r["model"],
                        "requests": 0,
                        "prompt_tokens": 0,
                        "cached_tokens": 0,
                        "cache_write_tokens": 0,
                        "completion_tokens": 0,
                        "reasoning_tokens": 0,
                        "saved_usd": 0.0,
                    },
                )
                m["requests"] += 1
                m["prompt_tokens"] += r["prompt_tokens"]
                m["cached_tokens"] += r["cached_tokens"]
                m["cache_write_tokens"] += r["cache_write_tokens"]
                m["completion_tokens"] += r["completion_tokens"]
                m["reasoning_tokens"] += r["reasoning_tokens"]
                m["saved_usd"] = round(m["saved_usd"] + r["saved_usd"], 6)
            return {
                "period": period or "all",
                "today": today.isoformat(),
                "first_day": first.isoformat() if first else None,
                "since": self._events[0]["ts"] if self._events else now,
                "totals": {"read": sum(r["prompt_tokens"] for r in rows),
                           "written": sum(r["completion_tokens"] for r in rows),
                           "cached": sum(r["cached_tokens"] for r in rows)},
                "chart": {"unit": "month" if monthly else "day", "bars": [bars[key] for key in sorted(bars)]},
                "rows": list(grouped.values()),
                "requests": len(rows),
                "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
                "cached_tokens": sum(r["cached_tokens"] for r in rows),
                "cache_write_tokens": sum(r["cache_write_tokens"] for r in rows),
                "completion_tokens": sum(r["completion_tokens"] for r in rows),
                "reasoning_tokens": sum(r["reasoning_tokens"] for r in rows),
                "saved_usd": round(sum(r["saved_usd"] for r in rows), 6),
                "models": list(by_model.values()),
            }

    def update_prices(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate batch strictly, persist overrides atomically to disk FIRST, then publish in memory (P1-C1)."""
        if not isinstance(payload, Mapping):
            raise ValueError("price update payload must be a JSON object")
        with self._lock:
            candidate_overrides: dict[str, dict[str, Any]] = {k: dict(v) for k, v in self._overrides.items()}
            seen_canonical: dict[str, str] = {}
            for key, val in payload.items():
                raw_key = str(key).strip()
                if not raw_key:
                    raise ValueError("empty model key in price update")
                if not isinstance(val, Mapping):
                    raise ValueError("price entry must be a JSON object")
                ckey = resolve_price_key_strict(raw_key)
                if ckey in seen_canonical:
                    raise ValueError(f"conflicting duplicate price keys mapping to {ckey!r}")
                seen_canonical[ckey] = raw_key
                default_entry = DEFAULT_API_PRICES.get(ckey, DEFAULT_API_PRICES["default"])
                existing_ov = dict(candidate_overrides.get(ckey, {}))
                # Validate incoming fields against current merged baseline, then keep ONLY explicit field-level overrides (P1-C1).
                merged_input = dict(existing_ov)
                merged_input.update({str(fk): fv for fk, fv in val.items()})
                field_deltas = self._extract_field_overrides(merged_input, default_entry=default_entry)
                if not field_deltas:
                    candidate_overrides.pop(ckey, None)
                else:
                    candidate_overrides[ckey] = field_deltas

            # Durable write & atomic replace MUST succeed BEFORE memory is updated!
            self._persist_overrides_atomic_locked(candidate_overrides)
            self._overrides = candidate_overrides
            self._prices = self._compute_effective_prices_locked()
            return {
                "ok": True,
                "prices": {k: dict(v) for k, v in self._prices.items()},
                "effective_prices": {k: dict(v) for k, v in self._prices.items()},
                "default_prices": {k: dict(v) for k, v in DEFAULT_API_PRICES.items()},
                "overrides": {k: dict(v) for k, v in self._overrides.items()},
                "prices_as_of": PRICES_AS_OF,
            }

    def reset_usage(self, period: str = "all") -> dict[str, Any]:
        with self._lock:
            start = self._usage_start(period, time.time())
            self._events = [e for e in self._events if e["ts"] < start]
            return {"ok": True, "reset": True}

    def reset_savings(self) -> dict[str, Any]:
        with self._lock:
            self._by_model.clear()
            self._since = time.time()
            return {"ok": True, "reset": True}

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._events.clear()
            self._by_model.clear()
            return {"ok": True, "reset": True}


# ---------------------------------------------------------------------------
# Strict 6-model catalog, pull manager, leftovers, and sanitised report
# ---------------------------------------------------------------------------


def build_in_scope_catalog() -> dict[str, Any]:
    """Return the strict v2.0.0 6-model catalog generated from the single ``pricing.py`` source of truth (P1-C1)."""
    models = []
    for spec in CANONICAL_MODEL_SPECS:
        mid = str(spec["model_id"])
        models.append(
            {
                "id": mid,
                "name": str(spec["display_name"]),
                "family": str(spec["family"]),
                "variants": [str(q["quant_id"]) for q in spec["quants"]],
                "quants": [{"id": q["quant_id"], "recommended": q["recommended"],
                            "size_gb": q["weights_gb"]} for q in spec["quants"]],
                "default_context": int(spec["default_context"]),
                "max_context": int(spec["max_context"]),
                "images": bool(spec["supports_vision"]),
                "supported": True,
                "api_price": dict(DEFAULT_API_PRICES[mid]),
            }
        )
    return {
        "schema": 2,
        "models": models,
        "prices_as_of": PRICES_AS_OF,
        "retired_release": "v1.2.48",
        "retired_url": "https://github.com/mw00/MayaEngine/releases/tag/v1.2.48",
    }


class PullManager:
    """One cancellable download at a time per server, with aggregate byte progress."""

    def __init__(self, *, starter: Callable[[str, str | None, threading.Event], dict[str, Any]] | None = None,
                 models_dir: str | Path | None = None, data_dir: str | Path | None = None,
                 configs_dir: str | Path | None = None) -> None:
        from ..paths import resolve_paths

        paths = resolve_paths(data_dir=data_dir)
        self._models_dir = Path(models_dir) if models_dir else paths.models_dir
        self._configs_dir = Path(configs_dir) if configs_dir else paths.managed_configs_dir
        self._data_dir = paths.data_dir
        self._lock = threading.Lock()
        self._starter = starter
        self._controller = None
        self._worker: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "supported": True, "active": False, "status": "idle", "model": None,
            "variant": None, "progress": 0.0, "bytes_done": 0, "bytes_total": 0, "error": None,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(self, model: str, variant: str | None = None, *, vision: bool = True,
              drafter: bool | None = None) -> dict[str, Any]:
        from ..install import hf_models
        from ..install.downloader import DownloadCancelController, DownloadError

        if not model:
            raise ValueError("'model' is required")
        if not isinstance(vision, bool) or (drafter is not None and not isinstance(drafter, bool)):
            raise ValueError("vision and drafter must be booleans")
        canonical = registry.normalize_model_key(model)
        if canonical in registry.OUT_OF_SCOPE_MODEL_IDS:
            raise registry.OutOfScopeModelError(canonical)
        plan = hf_models.plan_download(canonical, variant, vision=vision, drafter=drafter)
        ctrl = DownloadCancelController()

        def report(done: int, total: int, filename: str) -> None:
            with self._lock:
                self._state.update(progress=done / total, bytes_done=done, bytes_total=total, filename=filename)

        def run() -> None:
            try:
                if self._starter:
                    result = self._starter(plan.model, plan.quant, ctrl.event)
                else:
                    receipt = hf_models.download_model(plan, self._models_dir, controller=ctrl, progress=report)
                    name = hf_models.register_download(receipt, self._data_dir, self._configs_dir, ctrl)
                    result = {"file": name}
                completion = {"status": "done", "progress": 1.0, **(result or {})}
            except Exception as exc:
                # Network exceptions can contain signed URLs. Never expose those or local paths over HTTP.
                message = str(exc) if isinstance(exc, DownloadError) and str(exc).startswith(
                    "Insufficient disk space") else "Model download or verification failed. Retry to resume."
                completion = {"status": "error", "error": message}
            with self._lock:
                if ctrl.is_cancelled:
                    completion = {"status": "cancelled", "error": None}
                self._state.update(completion, active=False)

        with self._lock:
            if self._state["active"]:
                raise ValueError("a download is already in progress")
            self._controller = ctrl
            self._state = {
                "supported": True, "active": True, "status": "pulling", "model": plan.model,
                "variant": plan.quant, "progress": 0.0, "bytes_done": 0, "bytes_total": plan.size, "error": None,
            }
            self._worker = threading.Thread(target=run, name="maya-pull", daemon=True)
            self._worker.start()
            return dict(self._state)

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            ctrl = self._controller if self._state["active"] else None
            if ctrl:
                self._state["status"] = "cancelling"
                ctrl.event.set()
        if ctrl:
            ctrl.cancel(wait=False)
        return {"ok": True, "cancelled": ctrl is not None, "state": self.status()}


LEFTOVER_ALLOWED_EXTENSIONS = frozenset({".gguf", ".gguf_file", ".fitq", ".bin", ".part", ".tmp"})


def _is_reparse_or_symlink(path: Path) -> bool:
    """Reject POSIX symlinks AND Windows junctions / reparse points (P0-S2)."""
    if path.is_symlink():
        return True
    try:
        st = path.lstat()
        attrs = getattr(st, "st_file_attributes", 0)
        if attrs & 0x0400:  # FILE_ATTRIBUTE_REPARSE_POINT on Windows
            return True
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def _has_symlink_component(root: Path, target: Path) -> bool:
    """Return True if ``root``, ``target``, or any intermediate directory is a symlink or reparse point."""
    if _is_reparse_or_symlink(root) or _is_reparse_or_symlink(target):
        return True
    try:
        rel = target.relative_to(root)
    except ValueError:
        return True
    cur = root
    for part in rel.parts:
        cur = cur / part
        if _is_reparse_or_symlink(cur):
            return True
    return False


def _open_verified_parent_dir_fd(root: Path, rel_parts: Sequence[str]) -> int:
    """Walk directory chain from ``root`` using ``O_DIRECTORY | O_NOFOLLOW`` at every step (P0-S2)."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(str(root), flags)
    try:
        for seg in rel_parts:
            if not seg or seg in (".", "..") or "/" in seg or "\\" in seg or "\x00" in seg:
                raise ValueError(f"invalid path segment: {seg!r}")
            nxt = os.open(seg, flags, dir_fd=fd)
            os.close(fd)
            fd = nxt
        return fd
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def scan_leftover_files(models_dir: Path | None, referenced_paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """List non-symlink unreferenced leftover weight files inside ``models_dir`` with server-owned IDs (no absolute paths, P0-S2/P1-06)."""
    if models_dir is None or not models_dir.is_dir() or _is_reparse_or_symlink(models_dir):
        return []
    root = models_dir.resolve()
    ref_set: set[Path] = set()
    for p in referenced_paths:
        if p:
            try:
                ref_set.add(Path(p).resolve())
            except OSError:
                pass
    leftovers: list[dict[str, Any]] = []
    for item in sorted(root.rglob("*")):
        if _has_symlink_component(root, item):
            continue
        if not item.is_file():
            continue
        if item.suffix.lower() not in LEFTOVER_ALLOWED_EXTENSIONS:
            continue
        try:
            res = item.resolve()
            if root not in res.parents or res in ref_set:
                continue
            rel = item.relative_to(root).as_posix()
            st = item.lstat()
            identity = (rel, int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
            tok_seed = f"{rel}|{st.st_dev}|{st.st_ino}|{st.st_size}|{st.st_mtime_ns}"
            tok = hashlib.sha256(tok_seed.encode("utf-8")).hexdigest()[:24]
            leftovers.append(
                {
                    "id": tok,
                    "name": item.name,
                    "rel_path": rel,
                    "identity": identity,
                    "bytes": int(st.st_size),
                    "mtime": float(st.st_mtime),
                }
            )
        except OSError:
            continue
    return leftovers


def delete_leftover_file(
    models_dir: Path | None,
    rel_target: str,
    *,
    referenced_paths: Sequence[str | Path] = (),
    expected_identity: tuple[str, int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Safely quarantine and delete one verified unreferenced file strictly inside ``models_dir`` bound to file identity (P0-S2)."""
    import secrets as _secrets

    if models_dir is None or not models_dir.is_dir() or _is_reparse_or_symlink(models_dir):
        raise ValueError("models directory is not configured or is a symlink/reparse point")
    if not isinstance(rel_target, str) or not rel_target.strip() or "\x00" in rel_target:
        raise ValueError("invalid leftover identifier")
    root = models_dir.resolve()
    raw_target = Path(rel_target)
    if not raw_target.is_absolute():
        raw_target = root / raw_target
    if _has_symlink_component(root, raw_target):
        raise ValueError("refusing to follow symlink or junction during leftover deletion")
    target = raw_target.resolve()
    if root not in target.parents:
        raise ValueError("refusing to delete file outside models directory")
    if target.suffix.lower() not in LEFTOVER_ALLOWED_EXTENSIONS:
        raise ValueError(f"refusing to delete non-model file type: {target.name}")
    ref_set: set[Path] = set()
    for p in referenced_paths:
        if p:
            try:
                ref_set.add(Path(p).resolve())
            except OSError:
                pass
    if target in ref_set:
        raise ValueError(f"refusing to delete actively referenced model/shard file: {target.name}")
    if not target.exists():
        raise FileNotFoundError(f"leftover file not found: {target.name}")
    st = target.lstat()
    if not os.path.isfile(target) or _is_reparse_or_symlink(target):
        raise ValueError(f"refusing to delete non-regular file or symlink: {target.name}")
    actual_rel = target.relative_to(root).as_posix()
    actual_id = (actual_rel, int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
    if expected_identity is not None and actual_id != expected_identity:
        raise ValueError("leftover target changed identity since scan; refresh leftovers and retry")
    size = int(st.st_size)

    rel_parts = target.relative_to(root).parts
    parent_parts, leaf_name = rel_parts[:-1], rel_parts[-1]

    # Private quarantine before final unlink: recheck identity and preserve quarantine on restore failure (P0-S2).
    q_dir = root / f".maya-quarantine-{os.getpid()}-{_secrets.token_hex(6)}"
    q_dir.mkdir(mode=0o700, exist_ok=True)
    preserve_quarantine = False
    try:
        q_name = f"q-{_secrets.token_hex(6)}-{leaf_name}"
        if hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW"):
            src_dir_fd = _open_verified_parent_dir_fd(root, parent_parts)
            q_dir_fd = os.open(str(q_dir), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                st_now = os.lstat(leaf_name, dir_fd=src_dir_fd)
                if (int(st_now.st_dev), int(st_now.st_ino), int(st_now.st_size), int(st_now.st_mtime_ns)) != actual_id[1:]:
                    raise ValueError("leftover target changed identity before quarantine")
                os.rename(leaf_name, q_name, src_dir_fd=src_dir_fd, dst_dir_fd=q_dir_fd)
                try:
                    st_q = os.lstat(q_name, dir_fd=q_dir_fd)
                    if (int(st_q.st_dev), int(st_q.st_ino), int(st_q.st_size), int(st_q.st_mtime_ns)) != actual_id[1:]:
                        raise ValueError("quarantined file identity mismatch")
                    os.unlink(q_name, dir_fd=q_dir_fd)
                except BaseException:
                    # Non-overwriting restore: use os.link (fails with EEXIST if a new occupant arrived) + os.unlink (P0-S2)!
                    try:
                        os.link(q_name, leaf_name, src_dir_fd=q_dir_fd, dst_dir_fd=src_dir_fd)
                        os.unlink(q_name, dir_fd=q_dir_fd)
                    except OSError:
                        preserve_quarantine = True
                    raise
            finally:
                os.close(src_dir_fd)
                os.close(q_dir_fd)
        else:
            # Windows non-reparse identity verification through quarantine move.
            if _has_symlink_component(root, target):
                raise ValueError("reparse point detected before quarantine")
            q_file = q_dir / q_name
            os.replace(target, q_file)
            try:
                st_q = q_file.lstat()
                if (int(st_q.st_dev), int(st_q.st_ino), int(st_q.st_size), int(st_q.st_mtime_ns)) != actual_id[1:]:
                    raise ValueError("quarantined file identity mismatch")
                q_file.unlink()
            except BaseException:
                # Non-overwriting restore on Windows: refuse to overwrite a newly arrived occupant (P0-S2).
                try:
                    if target.exists() or _is_reparse_or_symlink(target):
                        preserve_quarantine = True
                    else:
                        os.rename(q_file, target)
                except OSError:
                    preserve_quarantine = True
                raise
    finally:
        if not preserve_quarantine:
            try:
                q_dir.rmdir()
            except OSError:
                pass
    return {"ok": True, "deleted": leaf_name, "freed_bytes": size}


def ablation_status(snapshot: Mapping[str, Any]) -> dict[str, bool]:
    """Only expose INFO capability bits, never the direction file or other INFO fields."""
    info = snapshot.get("info") or {}
    available = bool(snapshot.get("running")) and info.get("ablate") in (True, "1", "on")
    return {"available": available, "default": available and info.get("ablate_default", 1) in (True, "1", "on")}


def format_report(report: Mapping[str, Any], version: str) -> str:
    """Use the same allowlisted data as the JSON report. Never include raw logs or arguments."""
    hw = monitor_readings({}, str(report["model_id"]))
    static, readings = hw["hardware_static"], hw["hardware"]
    def gb(key: str) -> str:
        value = readings.get(key)
        return f"{value / 2**30:.1f} GB" if value else "?"
    return "\n".join((
        f"MayaEngine {version} - report of {time.strftime('%Y-%m-%d %H:%M')}",
        f"System: {report['platform']} {report['machine']}, Python {report['python']}",
        f"GPU: {static.get('gpu_name') or '?'} ({gb('gpu_mem_total')} VRAM)",
        f"CPU: {static.get('cpu_name') or '?'}, {static.get('threads') or '?'} threads, RAM {gb('ram_total')}",
        f"Model: {report['model_id']}, context {report['max_context']}",
        f"Engine: {report['engine']} parallel={report['parallel']} phase={report['load_phase']}",
        f"Peak: prefill {report['prefill_peak_tps']:.2f} tok/s, decode {report['decode_peak_tps']:.2f} tok/s",
        "",
    ))


def build_sanitized_report(
    *,
    model_id: str,
    supervisor_status: Mapping[str, Any],
    max_context: int,
    parallel: int,
    prefill_peak_tps: float,
    decode_peak_tps: float,
    nvme_temps: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build a shareable troubleshooting report strictly from allowlisted safe fields (P1-06)."""
    return {
        "schema": 2,
        "sanitized": True,
        "platform": platform.system().lower(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "engine": "maya-core",
        "model_id": str(model_id),
        "max_context": int(max_context),
        "parallel": int(parallel),
        "load_phase": str(supervisor_status.get("phase") or "unknown"),
        "loaded": bool(supervisor_status.get("loaded")),
        "load_s": supervisor_status.get("load_s"),
        "prefill_peak_tps": float(prefill_peak_tps),
        "decode_peak_tps": float(decode_peak_tps),
        "nvme_temps": [dict(x) for x in nvme_temps],
    }


__all__ = [
    "DEFAULT_API_PRICES",
    "PullManager",
    "SavingsTracker",
    "VisionTokenCounter",
    "build_in_scope_catalog",
    "build_sanitized_report",
    "decode_image_bytes",
    "delete_leftover_file",
    "estimate_vision_tokens_cold",
    "extract_image_bytes",
    "probe_nvme_temps",
    "scan_leftover_files",
]


_hardware_lock = threading.Lock()
_last_cards: tuple[float, list[dict[str, Any]]] = (0, [])
_last_host: tuple[float, int, int, int] | None = None


def _rocm_cards() -> dict[str, dict[str, Any]]:
    smi = shutil.which("rocm-smi")
    if not smi:
        return {}
    try:
        result = subprocess.run([smi, "--showbus", "--showproductname", "--showmeminfo", "vram", "--showuse",
                                 "--showtemp", "--showpower", "--json"], timeout=0.8, check=True,
                                capture_output=True, text=True, errors="replace")
        rows = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}
    cards = {}
    for dev, row in rows.items() if isinstance(rows, dict) else ():
        if not dev.startswith("card") or not dev[4:].isdigit() or not isinstance(row, dict):
            continue
        card = {"name": str(row.get("Card Series") or "AMD Radeon")[:100]}
        for field, key in (("VRAM Total Memory (B)", "mem_total"), ("VRAM Total Used Memory (B)", "mem_used"),
                           ("GPU use (%)", "util"), ("Temperature (Sensor edge) (C)", "temp"),
                           ("Average Graphics Package Power (W)", "power"),
                           ("Current Socket Graphics Package Power (W)", "power")):
            try:
                number = float(row.get(field))
                if math.isfinite(number):
                    card[key] = number
            except (ValueError, TypeError, OverflowError):
                pass
        # ROCm ordinal and DRM card number can be reversed on hosts with an APU.
        pci = str(row.get("PCI Bus") or "").lower()
        cards[pci or dev] = card
    return cards


def _drm_cards(root: Path) -> list[dict[str, Any]]:
    """Merge ROCm device names and counters with amdgpu, i915 and xe sysfs."""
    amd = _rocm_cards()
    # Keep ROCm's order for the GPU picker. Add other devices after those.
    cards = list(amd.values())
    for dev in sorted(root.glob("card[0-9]*/device")):
        if not dev.parent.name[4:].isdigit():
            continue
        try:
            vendor = (dev / "vendor").read_text().strip().lower()
        except OSError:
            continue
        if vendor not in ("0x1002", "0x8086"):
            continue
        intel = vendor == "0x8086"
        card = None if intel else amd.get(dev.resolve().name.lower(), amd.get(dev.parent.name))
        if card is None:
            card = {}
            cards.append(card)
        if not card.get("name"):
            try:
                name = (dev / "product_name").read_text().strip()
            except OSError:
                name = ""
            card["name"] = name or ("Intel Graphics" if intel else "AMD Radeon")
        sensor = next((dev / "hwmon").glob("hwmon*"), dev)
        for key, filename, scale in (
            ("mem_total", dev / "mem_info_vram_total", 1), ("mem_used", dev / "mem_info_vram_used", 1),
            ("mem_total", dev / "lmem_total_bytes", 1), ("mem_used", dev / "lmem_used_bytes", 1),
            ("util", dev / "gpu_busy_percent", 1), ("pcie_width", dev / "current_link_width", 1),
            ("power", sensor / "power1_input", 1e6), ("power", sensor / "power1_average", 1e6),
            ("power_limit", sensor / "power1_cap", 1e6), ("temp", sensor / "temp1_input", 1000),
            ("clock_mhz", dev.parent / "gt_cur_freq_mhz", 1),
            ("clock_mhz", dev.parent / "gt/gt0/rps_cur_freq_mhz", 1),
            ("clock_mhz", dev / "tile0/gt0/freq0/cur_freq", 1),
        ):
            try:
                card[key] = int(filename.read_text()) / scale
            except (OSError, ValueError, OverflowError):
                pass
        try:
            speed = float((dev / "current_link_speed").read_text().split()[0])
            card["pcie_gen"] = (2.5, 5, 8, 16, 32, 64).index(speed) + 1
        except (OSError, IndexError, ValueError):
            pass
        if intel and card.get("mem_total") and card["name"] == "Intel Graphics":
            card["name"] = "Intel Arc"
    return cards


def _gpu_readings() -> list[dict[str, Any]]:
    """Optional host counters, sampled at most once a second across all viewers."""
    global _last_cards
    with _hardware_lock:
        now = time.monotonic()
        if now - _last_cards[0] < 1:
            return _last_cards[1]
        cards = []
        smi = shutil.which("nvidia-smi")
        if smi:
            fields = "index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,pcie.link.gen.current,pcie.link.width.current"
            try:
                result = subprocess.run([smi, "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                                        capture_output=True, timeout=0.8, check=True, text=True, errors="replace")
                for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
                    if len(row) != 10 or not row[0].isdigit():
                        continue
                    card = {"index": int(row[0]), "name": row[1]}
                    for key, val in zip(("mem_used", "mem_total", "util", "temp", "power", "power_limit",
                                         "pcie_gen", "pcie_width"), row[2:]):
                        try:
                            card[key] = float(val) * (1048576 if key.startswith("mem_") else 1)
                        except ValueError:
                            pass
                    cards.append(card)
            except (OSError, subprocess.SubprocessError):
                pass
        for card in _drm_cards(Path("/sys/class/drm")):
            cards.append({**card, "index": len(cards)})
        _last_cards = (time.monotonic(), cards)
        return cards


def _host_readings(hw: dict[str, Any]) -> None:
    """Compute host CPU load and physical disk read rates between Linux samples."""
    global _last_host
    try:
        with Path("/proc/stat").open() as source:
            ticks = [int(n) for n in source.readline().split()[1:9]]
        sectors = sum(int(row[5]) for line in Path("/proc/diskstats").read_text().splitlines()
                      if len(row := line.split()) > 5 and (Path("/sys/block") / row[2] / "device").exists())
        now, total, idle = time.monotonic(), sum(ticks), sum(ticks[3:5])
    except (OSError, ValueError):
        return
    with _hardware_lock:
        if _last_host is not None:
            when, prior, rest, reads = _last_host
            if total > prior:
                hw.setdefault("cpu", max(0, min(100, 100 * (1 - (idle - rest) / (total - prior)))))
            if now > when and sectors >= reads:
                hw.setdefault("disk_read_mb", (sectors - reads) / 2048 / (now - when))
            if now - when < 0.5:
                return
        _last_host = (now, total, idle, sectors)


def monitor_readings(snapshot: Mapping[str, Any], model: str) -> dict[str, Any]:
    """Expose only dashboard measurements. Never forward arbitrary INFO or STAT fields."""
    info = snapshot.get("info") or {}
    stats = snapshot.get("stats") or {}

    def numbers(src: Mapping[str, Any], keys: str) -> dict[str, float]:
        return {k: src[k] for k in keys.split()
                if isinstance(src.get(k), (int, float)) and math.isfinite(src[k])}

    eng = numbers(info, "experts expert_slots vram_slots cpu_experts ram_slots vram_gb ram_gb disk_gb "
                        "kv_resident kv_gb kv_ctx kv_ram_gb trained_context dspark mtp layers gpus lookup")
    eng.update(numbers(snapshot, "parallel max_context"))
    eng.update(model=model, engine_kind="glm-fast" if model == "glm53" else model)
    for key in ("kv", "kv_type", "backend", "spec"):
        val = str(info.get(key) or "").lower()
        if val in ("cpu", "cuda", "hip", "rocm", "metal", "sycl", "vulkan", "auto", "f16", "fp16",
                   "f32", "q8", "q4", "int8", "fp4", "nvfp4", "off", "none", "mtp", "lookup",
                   "mtp+lookup", "dflash2", "dspark", "dfly2"):
            eng[key] = val
    mode = eng.get("spec")
    if mode:
        eng["speculation"] = [] if mode in ("none", "off", "cpu") else mode.split("+")
    now = numbers(stats, "vram_used ram_used vram_gb ram_gb disk_gb vram_hit ram_fetch cpu cpu_n "
                         "promo disk disk_mb engram_ms draft_acc draft_off drafts ms_tok")
    if now:
        now["time"] = time.time()
    hw = numbers(stats, "gpu_util gpu_temp gpu_power gpu_power_limit gpu_mem_used gpu_mem_total "
                        "gpu_pcie_gen gpu_pcie_width gpu_pcie_rx_mb cpu_temp ram_used_bytes ram_total disk_read_mb")
    _host_readings(hw)
    if "ram_used_bytes" in hw:
        hw["ram_used"] = hw.pop("ram_used_bytes")
    static = {"threads": os.cpu_count(), "os": platform.system(), "cpu_name": platform.processor()}
    if Path("/proc/meminfo").is_file():
        try:
            mem = {line.split(":")[0]: int(line.split()[1]) * 1024
                   for line in Path("/proc/meminfo").read_text().splitlines()}
            hw.setdefault("ram_total", mem["MemTotal"])
            hw.setdefault("ram_used", mem["MemTotal"] - mem["MemAvailable"])
        except (OSError, KeyError, ValueError):
            pass
    gpus = []
    cards = snapshot.get("gpus") or ()
    if not cards:
        cards = _gpu_readings()
    for i, card in enumerate(cards):
        if not isinstance(card, Mapping):
            continue
        gpu = numbers(card, "index util mem_used mem_total power power_limit temp pcie_gen pcie_width integrated clock_mhz")
        gpu.setdefault("index", i)
        gpu["name"] = str(card.get("name") or f"GPU {i}")[:100]
        gpus.append(gpu)
    if not gpus and hw.get("gpu_mem_total"):
        gpus.append({"index": 0, "name": "GPU 0", **{k[4:]: v for k, v in hw.items() if k.startswith("gpu_")}})
    if gpus:
        static["gpu_name"] = " + ".join(g["name"] for g in gpus)
        hw["gpus"] = gpus
        for key in ("pcie_gen", "pcie_width"):
            if key in gpus[0]:
                hw["gpu_" + key] = gpus[0][key]
        for key in ("mem_used", "mem_total", "power", "power_limit", "temp", "util"):
            values = [card[key] for card in gpus if key in card]
            if values:
                hw["gpu_" + key] = (max(values) if key == "temp" else
                                    sum(values) / len(values) if key == "util" else sum(values))
    return {"engine_info": eng, "hardware": hw, "hardware_static": static, "tiers": {"now": now or None}}
