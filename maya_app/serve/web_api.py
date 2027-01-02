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
import ctypes
from dataclasses import dataclass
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


@dataclass(frozen=True)
class VisionProtocolSpec:
    """Validated multimodal placeholder IDs and projector geometry from ready engine INFO."""

    image_token: int = 0
    image_start: int | None = None
    image_break: int | None = None
    image_end: int | None = None
    vision_patch: int | None = None
    vision_merge: int | None = None
    vision_min_pixels: int | None = None
    vision_max_pixels: int | None = None
    is_hy4_flash: bool = False

    @property
    def has_authoritative_geometry(self) -> bool:
        return bool(
            self.vision_patch is not None
            and self.vision_patch > 0
            and self.vision_merge is not None
            and self.vision_merge > 0
        )

    @property
    def geometry_key(self) -> tuple[int | None, int | None, int | None, int | None, bool]:
        return (
            self.vision_patch,
            self.vision_merge,
            self.vision_min_pixels,
            self.vision_max_pixels,
            self.is_hy4_flash,
        )


def _f32(val: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(val)))[0])


def _parse_int_strict(raw: Any, key: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"invalid boolean value for {key}")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        raise ValueError(f"invalid non-integer float for {key}: {raw!r}")
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            raise ValueError(f"empty integer value for {key}")
        try:
            return int(s, 10)
        except ValueError as exc:
            raise ValueError(f"invalid integer for {key}: {raw!r}") from exc
    raise ValueError(f"invalid integer type for {key}: {type(raw).__name__}")


def _parse_vision_token_id(
    info: Mapping[str, Any],
    key: str,
    *,
    vocab_size: int | None = None,
    default_if_absent: int | None = None,
) -> int | None:
    if key not in info or info[key] is None:
        return default_if_absent
    raw = info[key]
    if isinstance(raw, str) and not raw.strip():
        return default_if_absent
    val = _parse_int_strict(raw, key)
    if val == -1:
        # C++ serve emits -1 as the explicit unset sentinel for optional vision token IDs.
        return default_if_absent
    if val < 0:
        raise ValueError(f"invalid negative {key}: {val}")
    if vocab_size is not None and vocab_size > 0 and val >= vocab_size:
        raise ValueError(f"{key} {val} is outside vocabulary size {vocab_size}")
    return val


def _parse_positive_vision_int(info: Mapping[str, Any], key: str) -> int | None:
    if key not in info or info[key] is None:
        return None
    raw = info[key]
    if isinstance(raw, str) and not raw.strip():
        return None
    try:
        val = _parse_int_strict(raw, key)
    except ValueError:
        return None
    return val if val > 0 else None


def parse_vision_protocol_info(
    info: Mapping[str, Any] | None,
    *,
    vocab_size: int | None = None,
    model_id: str | None = None,
) -> VisionProtocolSpec:
    """Bind validated multimodal token IDs and projector geometry from ready engine INFO."""
    info_map: Mapping[str, Any] = info if isinstance(info, Mapping) else {}
    eff_vocab = vocab_size if (isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > 0) else None
    if eff_vocab is None:
        for vk in ("n_vocab", "vocab_size"):
            cand = _parse_positive_vision_int(info_map, vk)
            if cand is not None:
                eff_vocab = cand
                break

    image_token = _parse_vision_token_id(
        info_map,
        "image_token",
        vocab_size=eff_vocab,
        default_if_absent=0,
    )
    assert image_token is not None
    image_start = _parse_vision_token_id(info_map, "image_start", vocab_size=eff_vocab, default_if_absent=None)
    image_break = _parse_vision_token_id(info_map, "image_break", vocab_size=eff_vocab, default_if_absent=None)
    image_end = _parse_vision_token_id(info_map, "image_end", vocab_size=eff_vocab, default_if_absent=None)

    vision_patch = _parse_positive_vision_int(info_map, "vision_patch")
    vision_merge = _parse_positive_vision_int(info_map, "vision_merge")
    vision_min_pixels = _parse_positive_vision_int(info_map, "vision_min_pixels")
    vision_max_pixels = _parse_positive_vision_int(info_map, "vision_max_pixels")

    arch_hint = " ".join(
        str(x or "").strip().lower()
        for x in (info_map.get("vision_projector"), info_map.get("arch"), info_map.get("model"), model_id)
    )
    is_hy4_flash = bool(info_map.get("vision_hy4_flash")) or ("hy_v4_flash" in arch_hint)

    return VisionProtocolSpec(
        image_token=image_token,
        image_start=image_start,
        image_break=image_break,
        image_end=image_end,
        vision_patch=vision_patch,
        vision_merge=vision_merge,
        vision_min_pixels=vision_min_pixels,
        vision_max_pixels=vision_max_pixels,
        is_hy4_flash=is_hy4_flash,
    )


def vision_smart_resize(
    width: int,
    height: int,
    factor: int,
    min_pixels: int,
    max_pixels: int,
) -> tuple[int, int]:
    """Authoritative float32 smart-resize matching maya-core/q4_vision.cpp."""
    f = int(factor)
    if f <= 0:
        raise ValueError(f"smart_resize: factor {f} is not positive")
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        return (0, 0)

    ff = _f32(f)
    wf = _f32(w)
    hf = _f32(h)

    def _round_by_factor(x: float) -> int:
        return int(round(_f32(x / ff))) * f

    def _ceil_by_factor(x: float) -> int:
        return int(math.ceil(_f32(x / ff))) * f

    def _floor_by_factor(x: float) -> int:
        return int(math.floor(_f32(x / ff))) * f

    w_bar = max(f, _round_by_factor(wf))
    h_bar = max(f, _round_by_factor(hf))
    max_px = int(max_pixels)
    min_px = int(min_pixels)
    if max_px > 0 and h_bar * w_bar > max_px:
        beta = _f32(math.sqrt(_f32(_f32(hf * wf) / _f32(max_px))))
        h_bar = max(f, _floor_by_factor(_f32(hf / beta)))
        w_bar = max(f, _floor_by_factor(_f32(wf / beta)))
    elif min_px > 0 and h_bar * w_bar < min_px:
        beta = _f32(math.sqrt(_f32(_f32(min_px) / _f32(hf * wf))))
        h_bar = _ceil_by_factor(_f32(hf * beta))
        w_bar = _ceil_by_factor(_f32(wf * beta))

    if w_bar > 0x7FFFFFFF or h_bar > 0x7FFFFFFF:
        raise ValueError(f"smart_resize: {w}x{h} gives a size out of range")
    return (int(w_bar), int(h_bar))


def compute_vision_image_grid(
    width: int,
    height: int,
    *,
    vision_patch: int,
    vision_merge: int,
    vision_min_pixels: int | None = None,
    vision_max_pixels: int | None = None,
    is_hy4_flash: bool = False,
) -> tuple[int, int, int, int, int]:
    """Return ``(target_w, target_h, nx, ny, rows)`` matching ``q4_vision.cpp``."""
    patch = int(vision_patch)
    merge = int(vision_merge)
    factor = patch * merge
    if patch <= 0 or merge <= 0 or factor <= 0:
        raise ValueError(f"invalid vision patch/merge: {patch}x{merge}")
    patch_area = factor * factor
    min_px = int(vision_min_pixels) if (vision_min_pixels is not None and int(vision_min_pixels) > 0) else (8 * patch_area)
    max_px = int(vision_max_pixels) if (vision_max_pixels is not None and int(vision_max_pixels) > 0) else (4096 * patch_area)
    tw, th = vision_smart_resize(width, height, factor, min_px, max_px)
    if tw <= 0 or th <= 0 or tw % factor != 0 or th % factor != 0:
        raise ValueError(f"picture of {width}x{height} pixels cannot be sized with factor {factor}")
    nx = tw // factor
    ny = th // factor
    rows = (ny * (nx + 1)) if is_hy4_flash else (nx * ny)
    if rows <= 0:
        raise ValueError(f"picture of {width}x{height} pixels yields non-positive row count")
    return (tw, th, nx, ny, rows)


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
    ``exact_probe`` callback is attached or authoritative projector geometry
    from a ready engine's ``INFO`` handshake is available, its result is cached
    by ``(image_sha256, geometry_key)`` and returned with ``exact=True``.
    Otherwise falls back cleanly to deterministic cold geometry counting.
    """

    def __init__(
        self,
        *,
        exact_probe: Callable[[int, int, bytes], int | None] | None = None,
        patch_size: int = 14,
        merge_size: int = 2,
        vision_info: Mapping[str, Any] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, tuple[Any, ...]], tuple[int, bool, tuple[int, int] | None]] = {}
        self._generation: int = 0
        self._exact_probe = exact_probe
        self._patch_size = patch_size
        self._merge_size = merge_size
        self._vision_spec = self._safe_spec_from_info(vision_info)

    @staticmethod
    def _safe_spec_from_info(vision_info: Mapping[str, Any] | None) -> VisionProtocolSpec | None:
        if not isinstance(vision_info, Mapping) or not vision_info:
            return None
        try:
            spec = parse_vision_protocol_info(vision_info)
            return spec if spec.has_authoritative_geometry else None
        except ValueError:
            return None

    def invalidate_cache(
        self,
        *,
        exact_probe: Callable[[int, int, bytes], int | None] | None = None,
        vision_info: Mapping[str, Any] | None = None,
    ) -> None:
        """Invalidate cached cold/warm vision token estimates AND bump generation so in-flight probes cannot repopulate stale entries (A25 / P1-03)."""
        with self._lock:
            self._generation += 1
            self._cache.clear()
            self._exact_probe = exact_probe
            self._vision_spec = self._safe_spec_from_info(vision_info)

    def count_image_geometry(
        self,
        raw_bytes: bytes,
        *,
        max_decoded_bytes: int | None = None,
        vision_spec: VisionProtocolSpec | None = None,
    ) -> tuple[int, bool, tuple[int, int, bytes], tuple[int, int] | None]:
        """Return ``(row_count, is_exact, (width, height, rgb_bytes), (nx, ny) | None)``."""
        w, h, rgb = decode_image_bytes(raw_bytes, max_decoded_bytes=max_decoded_bytes)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        with self._lock:
            gen = self._generation
            probe_fn = self._exact_probe
            eff_spec = vision_spec if vision_spec is not None else self._vision_spec
            geom_key = (
                eff_spec.geometry_key
                if (eff_spec is not None and eff_spec.has_authoritative_geometry)
                else (None, None, None, None, False)
            )
            cache_key = (digest, geom_key)
            cached = self._cache.get(cache_key)
        if cached is not None:
            return cached[0], cached[1], (w, h, rgb), cached[2]

        grid: tuple[int, int] | None = None
        if eff_spec is not None and eff_spec.has_authoritative_geometry:
            assert eff_spec.vision_patch is not None and eff_spec.vision_merge is not None
            try:
                _tw, _th, nx, ny, rows = compute_vision_image_grid(
                    w,
                    h,
                    vision_patch=eff_spec.vision_patch,
                    vision_merge=eff_spec.vision_merge,
                    vision_min_pixels=eff_spec.vision_min_pixels,
                    vision_max_pixels=eff_spec.vision_max_pixels,
                    is_hy4_flash=eff_spec.is_hy4_flash,
                )
                grid = (nx, ny)
            except ValueError:
                rows = 0
        else:
            rows = 0

        if probe_fn is not None:
            try:
                exact_n = probe_fn(w, h, rgb)
                if exact_n is not None and int(exact_n) > 0:
                    val = (int(exact_n), True, grid)
                    with self._lock:
                        # A25: Only populate cache if runtime generation has NOT advanced since probe started!
                        if self._generation == gen and len(self._cache) < 512:
                            self._cache[cache_key] = val
                    return val[0], val[1], (w, h, rgb), val[2]
            except Exception:
                pass

        if rows > 0 and grid is not None:
            val = (int(rows), True, grid)
            with self._lock:
                if self._generation == gen and len(self._cache) < 512:
                    self._cache[cache_key] = val
            return val[0], val[1], (w, h, rgb), val[2]

        est = estimate_vision_tokens_cold(
            w,
            h,
            patch_size=self._patch_size,
            merge_size=self._merge_size,
        )
        with self._lock:
            if self._generation == gen and len(self._cache) < 512:
                self._cache[cache_key] = (est, False, None)
        return est, False, (w, h, rgb), None

    def count_image(
        self,
        raw_bytes: bytes,
        *,
        max_decoded_bytes: int | None = None,
        vision_spec: VisionProtocolSpec | None = None,
    ) -> tuple[int, bool, tuple[int, int, bytes]]:
        """Return ``(token_count, is_exact, (width, height, rgb_bytes))``."""
        cnt, is_exact, img, _grid = self.count_image_geometry(
            raw_bytes,
            max_decoded_bytes=max_decoded_bytes,
            vision_spec=vision_spec,
        )
        return cnt, is_exact, img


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
_nvml_lock = threading.Lock()
_last_cards: tuple[float, list[dict[str, Any]]] = (0, [])
_last_host: tuple[float, int, int, int] | None = None
_last_host_rates: dict[str, float] = {}
_nvml_state: tuple[Any, list[tuple[int, Any]]] | bool | None = None
_win_pdh_state: tuple[Any, Any, Any] | bool | None = None
_win_k32_state: Any | bool | None = None

_NVML_PCIE_UTIL_RX_BYTES = 1
_PDH_FMT_DOUBLE = 0x00000200
_IOCTL_DISK_PERFORMANCE = 0x00070020
_OPEN_EXISTING = 3
_FILE_SHARE_RW = 0x3


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _FILETIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    ]


class _PDH_FMT_COUNTERVALUE(ctypes.Structure):
    _fields_ = [
        ("CStatus", ctypes.c_uint32),
        ("doubleValue", ctypes.c_double),
    ]


class _DISK_PERFORMANCE(ctypes.Structure):
    _fields_ = [
        ("BytesRead", ctypes.c_int64),
        ("BytesWritten", ctypes.c_int64),
        ("ReadTime", ctypes.c_int64),
        ("WriteTime", ctypes.c_int64),
        ("IdleTime", ctypes.c_int64),
        ("ReadCount", ctypes.c_uint32),
        ("WriteCount", ctypes.c_uint32),
        ("QueueDepth", ctypes.c_uint32),
        ("SplitCount", ctypes.c_uint32),
        ("QueryTime", ctypes.c_int64),
        ("StorageDeviceNumber", ctypes.c_uint32),
        ("StorageManagerName", ctypes.c_wchar * 8),
        ("Pad", ctypes.c_byte * 64),
    ]


def _load_nvml_locked() -> tuple[Any, list[tuple[int, Any]]] | None:
    """Lazy-load NVML once via ctypes for zero-subprocess PCIe RX throughput."""
    global _nvml_state
    if _nvml_state is False:
        return None
    if isinstance(_nvml_state, tuple):
        return _nvml_state

    if os.name == "nt":
        candidates = [
            "nvml.dll",
            os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvml.dll"),
            os.path.join(
                os.environ.get("ProgramFiles", r"C:\Program Files"),
                "NVIDIA Corporation",
                "NVSMI",
                "nvml.dll",
            ),
        ]
    else:
        candidates = ["libnvidia-ml.so.1", "libnvidia-ml.so"]

    lib = None
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            break
        except OSError:
            continue
    if lib is None:
        _nvml_state = False
        return None

    try:
        init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
        count_fn = getattr(lib, "nvmlDeviceGetCount_v2", None) or getattr(lib, "nvmlDeviceGetCount", None)
        handle_fn = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(lib, "nvmlDeviceGetHandleByIndex", None)
        pcie_fn = getattr(lib, "nvmlDeviceGetPcieThroughput", None)
        if not (init_fn and count_fn and handle_fn and pcie_fn):
            _nvml_state = False
            return None

        init_fn.argtypes = []
        init_fn.restype = ctypes.c_int
        count_fn.argtypes = [ctypes.POINTER(ctypes.c_uint)]
        count_fn.restype = ctypes.c_int
        handle_fn.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        handle_fn.restype = ctypes.c_int
        pcie_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
        pcie_fn.restype = ctypes.c_int

        if init_fn() != 0:
            _nvml_state = False
            return None

        count = ctypes.c_uint(0)
        if count_fn(ctypes.byref(count)) != 0 or count.value == 0:
            _nvml_state = False
            return None

        handles: list[tuple[int, Any]] = []
        for idx in range(int(count.value)):
            handle = ctypes.c_void_p()
            if handle_fn(ctypes.c_uint(idx), ctypes.byref(handle)) == 0 and handle.value:
                handles.append((idx, handle))
        if not handles:
            _nvml_state = False
            return None

        _nvml_state = (pcie_fn, handles)
        return _nvml_state
    except (OSError, AttributeError, TypeError, ValueError):
        _nvml_state = False
        return None


def _nvml_pcie_rx_mb_by_index() -> dict[int, float]:
    """Return {gpu_index: pcie_rx_mb} via in-process ctypes NVML, failing open silently."""
    with _nvml_lock:
        state = _load_nvml_locked()
    if state is None:
        return {}
    pcie_fn, handles = state
    out: dict[int, float] = {}
    for idx, handle in handles:
        kb_per_sec = ctypes.c_uint(0)
        try:
            rc = pcie_fn(handle, ctypes.c_uint(_NVML_PCIE_UTIL_RX_BYTES), ctypes.byref(kb_per_sec))
        except (OSError, TypeError, ValueError):
            continue
        if rc == 0:
            mb_per_sec = float(kb_per_sec.value) / 1024.0
            if math.isfinite(mb_per_sec) and mb_per_sec >= 0.0:
                out[idx] = mb_per_sec
    return out


def _win_kernel32() -> Any | None:
    """Lazy-load kernel32 with explicit signatures for zero-subprocess host telemetry."""
    global _win_k32_state
    if _win_k32_state is False:
        return None
    if _win_k32_state is not None:
        return _win_k32_state
    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        _win_k32_state = False
        return None
    try:
        k32 = win_dll("kernel32", use_last_error=True)
        k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
        k32.GlobalMemoryStatusEx.restype = ctypes.c_int
        k32.GetSystemTimes.argtypes = [
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
        ]
        k32.GetSystemTimes.restype = ctypes.c_int
        k32.CreateFileW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        k32.CreateFileW.restype = ctypes.c_void_p
        k32.DeviceIoControl.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        k32.DeviceIoControl.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int
        _win_k32_state = k32
        return k32
    except (OSError, AttributeError):
        _win_k32_state = False
        return None


def _win_ram_bytes() -> tuple[int, int] | None:
    """Return (ram_used, ram_total) bytes via kernel32.GlobalMemoryStatusEx."""
    k32 = _win_kernel32()
    if k32 is None:
        return None
    ms = _MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(ms)
    try:
        if not k32.GlobalMemoryStatusEx(ctypes.byref(ms)) or ms.ullTotalPhys <= 0:
            return None
    except (OSError, TypeError, ValueError):
        return None
    total = int(ms.ullTotalPhys)
    used = max(0, min(total, total - int(ms.ullAvailPhys)))
    return used, total


def _win_cpu_times() -> tuple[int, int] | None:
    """Return (total_ticks, idle_ticks) via kernel32.GetSystemTimes (kernel includes idle)."""
    k32 = _win_kernel32()
    if k32 is None:
        return None
    idle_ft, kern_ft, user_ft = _FILETIME(), _FILETIME(), _FILETIME()
    try:
        if not k32.GetSystemTimes(ctypes.byref(idle_ft), ctypes.byref(kern_ft), ctypes.byref(user_ft)):
            return None
    except (OSError, TypeError, ValueError):
        return None
    idle = (int(idle_ft.dwHighDateTime) << 32) | int(idle_ft.dwLowDateTime)
    kern = (int(kern_ft.dwHighDateTime) << 32) | int(kern_ft.dwLowDateTime)
    user = (int(user_ft.dwHighDateTime) << 32) | int(user_ft.dwLowDateTime)
    return kern + user, idle


def _win_disk_read_ioctl_bytes() -> int | None:
    """Fallback: sum cumulative BytesRead across PhysicalDrive0..15 via IOCTL_DISK_PERFORMANCE."""
    k32 = _win_kernel32()
    if k32 is None:
        return None
    invalid = ctypes.c_void_p(-1).value
    total = 0
    found = 0
    for idx in range(16):
        try:
            handle = k32.CreateFileW(
                f"\\\\.\\PhysicalDrive{idx}",
                0,
                _FILE_SHARE_RW,
                None,
                _OPEN_EXISTING,
                0,
                None,
            )
        except (OSError, TypeError, ValueError):
            break
        if not handle or handle == invalid:
            continue
        try:
            dp = _DISK_PERFORMANCE()
            returned = ctypes.c_uint32(0)
            if k32.DeviceIoControl(
                handle,
                _IOCTL_DISK_PERFORMANCE,
                None,
                0,
                ctypes.byref(dp),
                ctypes.sizeof(dp),
                ctypes.byref(returned),
                None,
            ):
                if dp.BytesRead >= 0:
                    total += int(dp.BytesRead)
                    found += 1
        except (OSError, TypeError, ValueError):
            pass
        finally:
            try:
                k32.CloseHandle(handle)
            except (OSError, TypeError, ValueError):
                pass
    return total if found > 0 else None


def _win_pdh_init_locked() -> tuple[Any, Any, Any] | None:
    """Open a persistent non-elevated PDH query for \\PhysicalDisk(_Total)\\Disk Read Bytes/sec."""
    global _win_pdh_state
    if _win_pdh_state is False:
        return None
    if isinstance(_win_pdh_state, tuple):
        return _win_pdh_state
    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        _win_pdh_state = False
        return None
    query = ctypes.c_void_p()
    pdh = None
    try:
        pdh = win_dll("pdh", use_last_error=True)
        pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
        pdh.PdhOpenQueryW.restype = ctypes.c_int32
        pdh.PdhAddEnglishCounterW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        pdh.PdhAddEnglishCounterW.restype = ctypes.c_int32
        pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
        pdh.PdhCollectQueryData.restype = ctypes.c_int32
        pdh.PdhGetFormattedCounterValue.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(_PDH_FMT_COUNTERVALUE),
        ]
        pdh.PdhGetFormattedCounterValue.restype = ctypes.c_int32
        pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
        pdh.PdhCloseQuery.restype = ctypes.c_int32

        if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0 or not query.value:
            _win_pdh_state = False
            return None
        counter = ctypes.c_void_p()
        if (
            pdh.PdhAddEnglishCounterW(
                query,
                r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
                0,
                ctypes.byref(counter),
            )
            != 0
            or not counter.value
        ):
            pdh.PdhCloseQuery(query)
            _win_pdh_state = False
            return None
        if pdh.PdhCollectQueryData(query) != 0:
            pdh.PdhCloseQuery(query)
            _win_pdh_state = False
            return None
        _win_pdh_state = (pdh, query, counter)
        return _win_pdh_state
    except (OSError, AttributeError, TypeError, ValueError):
        if pdh is not None and query.value:
            try:
                pdh.PdhCloseQuery(query)
            except (OSError, AttributeError, TypeError, ValueError):
                pass
        _win_pdh_state = False
        return None


def _win_pdh_disk_read_mb_locked(*, collect_rate: bool) -> float | None:
    """Prime or sample Windows PDH physical disk read rate in MB/s (non-elevated, Session-0 safe)."""
    was_uninit = _win_pdh_state is None
    state = _win_pdh_init_locked()
    if state is None:
        return None
    pdh, query, counter = state
    if not collect_rate:
        if not was_uninit:
            try:
                pdh.PdhCollectQueryData(query)
            except (OSError, AttributeError, TypeError, ValueError):
                return None
        return None
    if was_uninit:
        return None
    try:
        if pdh.PdhCollectQueryData(query) != 0:
            return None
        val = _PDH_FMT_COUNTERVALUE()
        ctype = ctypes.c_uint32(0)
        rc = pdh.PdhGetFormattedCounterValue(counter, _PDH_FMT_DOUBLE, ctypes.byref(ctype), ctypes.byref(val))
        if rc == 0 and val.CStatus in (0, 1) and math.isfinite(val.doubleValue):
            return max(0.0, float(val.doubleValue) / 1048576.0)
    except (OSError, AttributeError, TypeError, ValueError):
        return None
    return None


def _extract_node_id(card: Mapping[str, Any]) -> int | None:
    """Return a non-negative integer KFD Node ID from a card dict when present."""
    for key in ("_node_id", "node_id", "Node ID"):
        raw = card.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            value = int(str(raw).strip())
            if value >= 0:
                return value
        except (ValueError, TypeError):
            continue
    return None


def _rocm_cards() -> dict[str, dict[str, Any]]:
    smi = shutil.which("rocm-smi")
    if not smi:
        return {}
    rows = None
    for mem_args in (("--showmeminfo", "vram", "gtt"), ("--showmeminfo", "vram")):
        try:
            result = subprocess.run(
                [smi, "--showbus", "--showproductname", *mem_args, "--showuse",
                 "--showtemp", "--showpower", "--json"],
                timeout=0.8, check=True, capture_output=True, text=True, errors="replace",
            )
            parsed = json.loads(result.stdout)
            if isinstance(parsed, dict) and parsed:
                rows = parsed
                break
        except OSError:
            return {}
        except (subprocess.SubprocessError, ValueError):
            continue
    if not isinstance(rows, dict):
        return {}
    entries: list[tuple[int, int | None, str, dict[str, Any]]] = []
    for idx, (dev, row) in enumerate(rows.items()):
        if not dev.startswith("card") or not dev[4:].isdigit() or not isinstance(row, dict):
            continue
        card: dict[str, Any] = {"name": str(row.get("Card Series") or "AMD Radeon")[:100]}
        for field, key in (("VRAM Total Memory (B)", "mem_total"), ("VRAM Total Used Memory (B)", "mem_used"),
                           ("GTT Total Memory (B)", "_gtt_total"), ("GTT Total Used Memory (B)", "_gtt_used"),
                           ("GPU use (%)", "util"), ("Temperature (Sensor edge) (C)", "temp"),
                           ("Average Graphics Package Power (W)", "power"),
                           ("Current Socket Graphics Package Power (W)", "power")):
            try:
                number = float(row.get(field))
                if math.isfinite(number):
                    card[key] = number
            except (ValueError, TypeError, OverflowError):
                pass
        if (row.get("Current Socket Graphics Package Power (W)") is not None
                and row.get("Average Graphics Package Power (W)") is None):
            card["_socket_power"] = True
        gfx = str(row.get("GFX Version") or "").strip().lower()
        if gfx:
            card["_gfx_version"] = gfx
        node_id = _extract_node_id(row)
        if node_id is not None:
            card["_node_id"] = node_id
        # ROCm ordinal and DRM card number can be reversed on hosts with an APU.
        pci = str(row.get("PCI Bus") or "").lower()
        entries.append((idx, node_id, pci or dev, card))
    entries.sort(key=lambda item: (0, item[1], item[0]) if item[1] is not None else (1, 0, item[0]))
    return {key: card for _, _, key, card in entries}


def _kfd_gpu_nodes(root: Path) -> list[dict[str, Any]]:
    """Read AMD KFD topology GPU nodes in ascending node order (matching HIP hip:0, hip:1, ...)."""
    kfd_root = root.parent / "kfd/kfd/topology/nodes"
    if not kfd_root.is_dir():
        return []
    nodes: list[dict[str, Any]] = []
    try:
        candidates = sorted(
            (p for p in kfd_root.iterdir() if p.is_dir() and p.name.isdigit()),
            key=lambda p: int(p.name),
        )
    except OSError:
        return []
    for node_dir in candidates:
        props_file = node_dir / "properties"
        try:
            text = props_file.read_text()
        except OSError:
            continue
        props: dict[str, int] = {}
        for line in text.splitlines():
            parts = line.split(None, 1)
            if len(parts) == 2:
                try:
                    props[parts[0]] = int(parts[1].strip())
                except ValueError:
                    pass
        simd_count = props.get("simd_count", 0)
        render_minor = props.get("drm_render_minor", 0)
        if simd_count <= 0 or render_minor <= 0:
            continue
        banks: list[tuple[int | None, int]] = []
        mem_banks = node_dir / "mem_banks"
        if mem_banks.is_dir():
            try:
                bank_dirs = sorted(
                    (p for p in mem_banks.iterdir() if p.is_dir() and p.name.isdigit()),
                    key=lambda p: int(p.name),
                )
            except OSError:
                bank_dirs = []
            for bank_dir in bank_dirs:
                try:
                    btext = (bank_dir / "properties").read_text()
                except OSError:
                    continue
                heap_type: int | None = None
                size_bytes = 0
                for line in btext.splitlines():
                    parts = line.split(None, 1)
                    if len(parts) != 2:
                        continue
                    try:
                        if parts[0] == "heap_type":
                            heap_type = int(parts[1].strip())
                        elif parts[0] == "size_in_bytes":
                            size_bytes = int(parts[1].strip())
                    except ValueError:
                        pass
                if size_bytes > 0:
                    banks.append((heap_type, size_bytes))
        kfd_bytes: int | None = None
        fb_bytes = sum(sz for ht, sz in banks if ht in (1, 2))
        if fb_bytes > 0:
            kfd_bytes = fb_bytes
        else:
            untyped_bytes = sum(sz for ht, sz in banks if ht is None)
            if untyped_bytes > 0:
                kfd_bytes = untyped_bytes
            else:
                sys_bytes = sum(sz for ht, sz in banks if ht == 0)
                if sys_bytes > 0:
                    kfd_bytes = sys_bytes
                elif banks:
                    kfd_bytes = banks[0][1]
        render_dev = root / f"renderD{render_minor}" / "device"
        resolved_path: Path | None = None
        pci_bus = ""
        try:
            if render_dev.exists():
                resolved_path = render_dev.resolve()
                pci_bus = resolved_path.name.lower()
        except OSError:
            pass
        if not pci_bus and props.get("location_id", 0) > 0:
            loc = props["location_id"]
            dom = props.get("domain", 0)
            pci_bus = f"{dom:04x}:{(loc >> 8) & 0xff:02x}:{(loc >> 3) & 0x1f:02x}.{loc & 0x7}"
        nodes.append({
            "node_id": int(node_dir.name),
            "drm_render_minor": render_minor,
            "resolved_path": resolved_path,
            "pci_bus": pci_bus,
            "kfd_bytes": kfd_bytes,
        })
    return nodes


def _has_amd_apu_indicators(card: Mapping[str, Any]) -> bool:
    """Return True when telemetry indicates an integrated AMD APU (when KFD is absent)."""
    name = str(card.get("name") or "").lower()
    if any(tok in name for tok in ("apu", "integrated", "radeon graphics")):
        return True
    if any(tok in name for tok in (" rx ", "instinct", "radeon pro", "firepro")):
        return False
    gfx = str(card.get("_gfx_version") or card.get("gfx_version") or "").lower()
    if gfx.startswith("gfx115") or gfx in ("gfx1103", "gfx1035", "gfx1036", "gfx90c"):
        return True
    if card.get("_socket_power"):
        return True
    return False


_PCIE_LINK_SPEEDS = (2.5, 5.0, 8.0, 16.0, 32.0, 64.0)


def _parse_sysfs_pcie_gen(path: Path) -> int | None:
    try:
        speed = float(path.read_text().split()[0])
        return _PCIE_LINK_SPEEDS.index(speed) + 1
    except (OSError, IndexError, ValueError):
        return None


def _parse_sysfs_pcie_width(path: Path) -> int | None:
    try:
        width = int(path.read_text().strip())
    except (OSError, ValueError):
        return None
    # Linux sysfs uses 0 or 255 for unknown/unset link widths.
    return width if 0 < width <= 32 else None


def _is_pci_bridge_or_unknown(node: Path) -> bool:
    """Return True if node is a PCI-to-PCI bridge (0x0604xx) or class file is absent."""
    try:
        cls = (node / "class").read_text().strip().lower()
    except OSError:
        return True
    return cls.startswith("0x0604")


def _negotiated_drm_pcie_max(dev: Path, current_gen: int | None) -> tuple[int | None, int | None]:
    """Walk the GPU and upstream PCI parent ports to find negotiated max PCIe gen and width.

    Skips integrated internal fabric bridges (non-0x0604 upstream nodes) and 2.5 GT/s
    USB4/Thunderbolt tunnel port pairs.
    """
    try:
        resolved = dev.resolve()
    except OSError:
        resolved = dev

    endpoint_gen = _parse_sysfs_pcie_gen(resolved / "max_link_speed")
    endpoint_width = _parse_sysfs_pcie_width(resolved / "max_link_width")

    upstream_hops: list[tuple[int | None, int | None]] = []
    cur = resolved.parent
    for _ in range(16):
        if cur == cur.parent or cur.name.startswith("pci") or cur.name in ("devices", "sys", ""):
            break
        has_link = (cur / "max_link_speed").is_file() or (cur / "max_link_width").is_file()
        if not has_link and not (cur / "vendor").is_file():
            break
        if has_link and _is_pci_bridge_or_unknown(cur):
            hop_gen = _parse_sysfs_pcie_gen(cur / "max_link_speed")
            hop_width = _parse_sysfs_pcie_width(cur / "max_link_width")
            if hop_gen is not None or hop_width is not None:
                upstream_hops.append((hop_gen, hop_width))
        cur = cur.parent

    # Filter out 2.5 GT/s (Gen 1) USB4/Thunderbolt tunnel port pairs and impossible hops (< current_gen).
    filtered_upstream: list[tuple[int | None, int | None]] = []
    idx = 0
    while idx < len(upstream_hops):
        hg, hw = upstream_hops[idx]
        if (
            hg == 1
            and idx + 1 < len(upstream_hops)
            and upstream_hops[idx + 1][0] == 1
        ):
            idx += 2
            continue
        if hg is not None and current_gen is not None and hg < current_gen:
            idx += 1
            continue
        filtered_upstream.append((hg, hw))
        idx += 1

    gens: list[int] = []
    widths: list[int] = []
    if endpoint_gen is not None:
        gens.append(endpoint_gen)
    if endpoint_width is not None:
        widths.append(endpoint_width)
    for hg, hw in filtered_upstream:
        if hg is not None:
            gens.append(hg)
        if hw is not None:
            widths.append(hw)

    return (min(gens) if gens else None), (min(widths) if widths else None)


def _read_drm_sysfs(card: dict[str, Any], dev: Path, intel: bool) -> None:
    """Populate counters on a card dict from a Linux DRM device sysfs directory."""
    if not card.get("name"):
        try:
            name = (dev / "product_name").read_text().strip()
        except OSError:
            name = ""
        card["name"] = name or ("Intel Graphics" if intel else "AMD Radeon")
    sensor = next((dev / "hwmon").glob("hwmon*"), dev)
    for key, filename, scale in (
        ("mem_total", dev / "mem_info_vram_total", 1), ("mem_used", dev / "mem_info_vram_used", 1),
        ("_gtt_total", dev / "mem_info_gtt_total", 1), ("_gtt_used", dev / "mem_info_gtt_used", 1),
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
    cur_gen = _parse_sysfs_pcie_gen(dev / "current_link_speed")
    if cur_gen is not None:
        card["pcie_gen"] = cur_gen
    max_gen, max_width = _negotiated_drm_pcie_max(dev, cur_gen)
    if max_gen is not None:
        card["pcie_gen_max"] = max_gen
    if max_width is not None:
        card["pcie_width"] = max_width
    if intel and card.get("mem_total") and card["name"] == "Intel Graphics":
        card["name"] = "Intel Arc"


def _apply_amd_memory_policy(card: dict[str, Any], kfd_bytes: int | None) -> None:
    """Apply KFD/GTT unified-memory sizing for AMD APUs without inflating discrete GPUs."""
    vram_total = card.get("mem_total")
    vram_used = card.get("mem_used")
    gtt_total = card.get("_gtt_total", card.get("gtt_total"))
    gtt_used = card.get("_gtt_used", card.get("gtt_used"))
    if kfd_bytes is not None and kfd_bytes > 0:
        if vram_total is not None and vram_total > 0 and kfd_bytes > vram_total * 1.1:
            card["integrated"] = 1
            card["vram_dedicated"] = vram_total
            card["mem_total"] = float(kfd_bytes)
            if vram_used is not None or gtt_used is not None:
                card["mem_used"] = min(card["mem_total"], (vram_used or 0.0) + (gtt_used or 0.0))
        elif vram_total is None or vram_total <= 0:
            card["mem_total"] = float(kfd_bytes)
    elif (
        vram_total is not None
        and 0 < vram_total <= 2 * 1024**3
        and gtt_total is not None
        and gtt_total >= 4 * vram_total
        and _has_amd_apu_indicators(card)
    ):
        card["integrated"] = 1
        card["vram_dedicated"] = vram_total
        card["mem_total"] = float(gtt_total)
        if vram_used is not None or gtt_used is not None:
            card["mem_used"] = min(card["mem_total"], (vram_used or 0.0) + (gtt_used or 0.0))


def _clean_card(card: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in card.items() if not k.startswith("_")}


def _drm_cards(root: Path) -> list[dict[str, Any]]:
    """Merge KFD topology, ROCm device names and counters with amdgpu, i915 and xe sysfs."""
    raw_amd = _rocm_cards()
    amd: dict[str, dict[str, Any]] = {}
    amd_by_node_id: dict[int, str] = {}
    for key, val in raw_amd.items():
        norm_key = key.lower() if ":" in key else key
        copy = dict(val)
        amd[norm_key] = copy
        nid = _extract_node_id(copy)
        if nid is not None and nid not in amd_by_node_id:
            amd_by_node_id[nid] = norm_key

    drm_entries: list[dict[str, Any]] = []
    for dev in sorted(
        (p for p in root.glob("card[0-9]*/device") if p.parent.name[4:].isdigit()),
        key=lambda p: int(p.parent.name[4:]),
    ):
        try:
            vendor = (dev / "vendor").read_text().strip().lower()
        except OSError:
            continue
        if vendor not in ("0x1002", "0x8086"):
            continue
        resolved = dev.resolve()
        drm_entries.append({
            "dev": dev,
            "card_name": dev.parent.name,
            "intel": vendor == "0x8086",
            "resolved": resolved,
            "pci_bus": resolved.name.lower(),
        })

    kfd_nodes = _kfd_gpu_nodes(root)
    if kfd_nodes:
        cards: list[dict[str, Any]] = []
        used_amd: set[str] = set()
        used_drm: set[str] = set()

        def match_amd(pci_bus: str, node_id: int | None, card_name: str | None) -> tuple[str | None, dict[str, Any] | None]:
            if pci_bus and pci_bus in amd and pci_bus not in used_amd:
                return pci_bus, amd[pci_bus]
            if node_id is not None and node_id in amd_by_node_id:
                ak = amd_by_node_id[node_id]
                if ak not in used_amd:
                    return ak, amd[ak]
            if card_name and card_name in amd and card_name not in used_amd:
                return card_name, amd[card_name]
            return None, None

        for knode in kfd_nodes:
            drm_entry = None
            if knode["resolved_path"] is not None:
                for e in drm_entries:
                    if not e["intel"] and e["card_name"] not in used_drm and e["resolved"] == knode["resolved_path"]:
                        drm_entry = e
                        break
            if drm_entry is None and knode["pci_bus"]:
                for e in drm_entries:
                    if not e["intel"] and e["card_name"] not in used_drm and e["pci_bus"] == knode["pci_bus"]:
                        drm_entry = e
                        break
            pci_bus = (drm_entry["pci_bus"] if drm_entry else "") or knode["pci_bus"]
            ak, amd_card = match_amd(pci_bus, knode["node_id"], drm_entry["card_name"] if drm_entry else None)
            if drm_entry is None and amd_card is None and knode["kfd_bytes"] is None:
                continue
            card = amd_card if amd_card is not None else {}
            if ak is not None:
                used_amd.add(ak)
            if drm_entry is not None:
                used_drm.add(drm_entry["card_name"])
                _read_drm_sysfs(card, drm_entry["dev"], intel=False)
            elif not card.get("name"):
                card["name"] = "AMD Radeon"
            _apply_amd_memory_policy(card, knode["kfd_bytes"])
            cards.append(_clean_card(card))

        rem_amd = [
            (idx, key, val)
            for idx, (key, val) in enumerate(amd.items())
            if key not in used_amd
        ]
        rem_amd.sort(
            key=lambda item: (0, nid, item[0]) if (nid := _extract_node_id(item[2])) is not None else (1, 0, item[0])
        )
        for _, key, card in rem_amd:
            used_amd.add(key)
            for e in drm_entries:
                if not e["intel"] and e["card_name"] not in used_drm and (e["pci_bus"] == key or e["card_name"] == key):
                    used_drm.add(e["card_name"])
                    _read_drm_sysfs(card, e["dev"], intel=False)
                    break
            _apply_amd_memory_policy(card, None)
            cards.append(_clean_card(card))

        for e in drm_entries:
            if e["card_name"] in used_drm:
                continue
            card = {}
            _read_drm_sysfs(card, e["dev"], intel=e["intel"])
            if not e["intel"]:
                _apply_amd_memory_policy(card, None)
            cards.append(_clean_card(card))
        return cards

    # No KFD topology present: sort ROCm cards by integer Node ID when available, else keep rocm-smi order.
    amd_items = sorted(
        enumerate(amd.items()),
        key=lambda pair: (
            (0, nid, pair[0]) if (nid := _extract_node_id(pair[1][1])) is not None else (1, 0, pair[0])
        ),
    )
    ordered_cards: list[tuple[dict[str, Any], bool]] = [(card, False) for _, (_, card) in amd_items]
    for e in drm_entries:
        intel = e["intel"]
        card = None if intel else amd.get(e["pci_bus"], amd.get(e["card_name"]))
        if card is None:
            card = {}
            ordered_cards.append((card, intel))
        _read_drm_sysfs(card, e["dev"], intel=intel)
    result_cards: list[dict[str, Any]] = []
    for card, intel in ordered_cards:
        if not intel:
            _apply_amd_memory_policy(card, None)
        result_cards.append(_clean_card(card))
    return result_cards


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
            fields_12 = (
                "index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,"
                "power.draw,power.limit,pcie.link.gen.current,pcie.link.gen.max,"
                "pcie.link.width.current,pcie.link.width.max"
            )
            fields_10 = (
                "index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,"
                "power.draw,power.limit,pcie.link.gen.current,pcie.link.width.current"
            )
            result = None
            try:
                result = subprocess.run(
                    [smi, "--query-gpu=" + fields_12, "--format=csv,noheader,nounits"],
                    capture_output=True, timeout=0.8, check=True, text=True, errors="replace",
                )
            except subprocess.SubprocessError:
                try:
                    result = subprocess.run(
                        [smi, "--query-gpu=" + fields_10, "--format=csv,noheader,nounits"],
                        capture_output=True, timeout=0.8, check=True, text=True, errors="replace",
                    )
                except (OSError, subprocess.SubprocessError):
                    result = None
            except OSError:
                result = None
            if result is not None:
                for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
                    if len(row) == 12 and row[0].isdigit():
                        card = {"index": int(row[0]), "name": row[1]}
                        for key, val in zip(
                            ("mem_used", "mem_total", "util", "temp", "power", "power_limit",
                             "pcie_gen", "pcie_gen_max"),
                            row[2:10],
                        ):
                            try:
                                num = float(val) * (1048576 if key.startswith("mem_") else 1)
                                if key in ("pcie_gen", "pcie_gen_max") and num <= 0:
                                    continue
                                card[key] = num
                            except ValueError:
                                pass
                        w_cur = None
                        w_max = None
                        try:
                            v_cur = float(row[10])
                            if v_cur > 0:
                                w_cur = v_cur
                        except ValueError:
                            pass
                        try:
                            v_max = float(row[11])
                            if v_max > 0:
                                w_max = v_max
                        except ValueError:
                            pass
                        if w_cur is not None:
                            card["pcie_width"] = w_cur
                        elif w_max is not None:
                            card["pcie_width"] = w_max
                        if w_max is not None:
                            card["pcie_width_max"] = w_max
                        cards.append(card)
                    elif len(row) == 10 and row[0].isdigit():
                        card = {"index": int(row[0]), "name": row[1]}
                        for key, val in zip(
                            ("mem_used", "mem_total", "util", "temp", "power", "power_limit",
                             "pcie_gen", "pcie_width"),
                            row[2:],
                        ):
                            try:
                                card[key] = float(val) * (1048576 if key.startswith("mem_") else 1)
                            except ValueError:
                                pass
                        cards.append(card)
        if cards:
            nvml_rx = _nvml_pcie_rx_mb_by_index()
            for card in cards:
                idx = card.get("index")
                if isinstance(idx, int) and idx in nvml_rx:
                    card["pcie_rx_mb"] = nvml_rx[idx]
        for card in _drm_cards(Path("/sys/class/drm")):
            cards.append({**card, "index": len(cards)})
        _last_cards = (time.monotonic(), cards)
        return cards


def _host_readings_linux(hw: dict[str, Any]) -> None:
    """Compute host CPU load and physical disk read rates between Linux samples."""
    global _last_host
    now = time.monotonic()
    with _hardware_lock:
        if _last_host is not None and (now - _last_host[0]) < 0.5 and _last_host_rates:
            if "cpu" in _last_host_rates:
                hw.setdefault("cpu", _last_host_rates["cpu"])
            if "disk_read_mb" in _last_host_rates:
                hw.setdefault("disk_read_mb", _last_host_rates["disk_read_mb"])
            return
    try:
        with Path("/proc/stat").open() as source:
            ticks = [int(n) for n in source.readline().split()[1:9]]
        sectors = sum(int(row[5]) for line in Path("/proc/diskstats").read_text().splitlines()
                      if len(row := line.split()) > 5 and (Path("/sys/block") / row[2] / "device").exists())
        now, total, idle = time.monotonic(), sum(ticks), sum(ticks[3:5])
    except (OSError, ValueError):
        return
    with _hardware_lock:
        if _last_host is None:
            _last_host_rates.clear()
            _last_host = (now, total, idle, sectors)
            return
        when, prior, rest, reads = _last_host
        if total > prior:
            _last_host_rates["cpu"] = max(0.0, min(100.0, 100.0 * (1.0 - (idle - rest) / (total - prior))))
        if now > when and sectors >= reads:
            _last_host_rates["disk_read_mb"] = max(0.0, (sectors - reads) / 2048.0 / (now - when))
        if "cpu" in _last_host_rates:
            hw.setdefault("cpu", _last_host_rates["cpu"])
        if "disk_read_mb" in _last_host_rates:
            hw.setdefault("disk_read_mb", _last_host_rates["disk_read_mb"])
        if now - when < 0.5:
            return
        _last_host = (now, total, idle, sectors)


def _host_readings_windows(hw: dict[str, Any]) -> None:
    """Compute host RAM, CPU load, and physical disk read rate on Windows via ctypes."""
    global _last_host
    ram = _win_ram_bytes()
    if ram is not None:
        ram_used, ram_total = ram
        hw.setdefault("ram_total", ram_total)
        hw.setdefault("ram_used", ram_used)

    now = time.monotonic()
    with _hardware_lock:
        if _last_host is not None and (now - _last_host[0]) < 0.5 and _last_host_rates:
            if "cpu" in _last_host_rates:
                hw.setdefault("cpu", _last_host_rates["cpu"])
            if "disk_read_mb" in _last_host_rates:
                hw.setdefault("disk_read_mb", _last_host_rates["disk_read_mb"])
            return

        cpu_sample = _win_cpu_times()
        now = time.monotonic()
        total, idle = cpu_sample if cpu_sample is not None else (-1, -1)

        if _last_host is None:
            _last_host_rates.clear()
            _win_pdh_disk_read_mb_locked(collect_rate=False)
            ioctl_bytes = _win_disk_read_ioctl_bytes() if _win_pdh_state is False else None
            _last_host = (now, total, idle, ioctl_bytes if ioctl_bytes is not None else -1)
            return

        when, prior, rest, prior_disk = _last_host
        dt = now - when
        if total >= 0 and prior >= 0 and total > prior:
            d_total = total - prior
            d_idle = idle - rest
            _last_host_rates["cpu"] = max(0.0, min(100.0, 100.0 * (d_total - d_idle) / d_total))

        disk_mb: float | None = None
        next_disk = prior_disk
        if dt >= 0.5 or "disk_read_mb" not in _last_host_rates:
            if dt > 0.0:
                disk_mb = _win_pdh_disk_read_mb_locked(collect_rate=(dt >= 0.5 or dt > 0.05))
                if disk_mb is None and _win_pdh_state is False:
                    cur_disk = _win_disk_read_ioctl_bytes()
                    if cur_disk is not None:
                        next_disk = cur_disk
                        if prior_disk >= 0 and cur_disk >= prior_disk:
                            disk_mb = (cur_disk - prior_disk) / 1048576.0 / dt
        if disk_mb is not None and math.isfinite(disk_mb):
            _last_host_rates["disk_read_mb"] = max(0.0, disk_mb)

        if "cpu" in _last_host_rates:
            hw.setdefault("cpu", _last_host_rates["cpu"])
        if "disk_read_mb" in _last_host_rates:
            hw.setdefault("disk_read_mb", _last_host_rates["disk_read_mb"])
        if dt < 0.5:
            return
        _last_host = (
            now,
            total if total >= 0 else prior,
            idle if total >= 0 else rest,
            next_disk,
        )


def _host_readings(hw: dict[str, Any]) -> None:
    """Compute host RAM, CPU load, and physical disk read rates (zero subprocesses)."""
    if os.name == "nt":
        _host_readings_windows(hw)
    else:
        _host_readings_linux(hw)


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
                        "gpu_pcie_gen gpu_pcie_gen_max gpu_pcie_width gpu_pcie_width_max gpu_pcie_rx_mb cpu_temp ram_used_bytes ram_total disk_read_mb")
    if "ram_used_bytes" in hw:
        hw["ram_used"] = hw.pop("ram_used_bytes")
    _host_readings(hw)
    static = {"threads": os.cpu_count(), "os": platform.system(), "cpu_name": platform.processor()}
    if os.name != "nt" and Path("/proc/meminfo").is_file():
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
        gpu = numbers(card, "index util mem_used mem_total vram_dedicated power power_limit temp pcie_gen pcie_gen_max pcie_width pcie_width_max pcie_rx_mb integrated clock_mhz")
        gpu.setdefault("index", i)
        gpu["name"] = str(card.get("name") or f"GPU {i}")[:100]
        gpus.append(gpu)
    if not gpus and hw.get("gpu_mem_total"):
        gpus.append({"index": 0, "name": "GPU 0", **{k[4:]: v for k, v in hw.items() if k.startswith("gpu_")}})
    if gpus:
        static["gpu_name"] = " + ".join(g["name"] for g in gpus)
        hw["gpus"] = gpus
        for key in ("pcie_gen", "pcie_gen_max", "pcie_width", "pcie_width_max"):
            if key in gpus[0]:
                hw["gpu_" + key] = gpus[0][key]
        for key in ("mem_used", "mem_total", "power", "power_limit", "temp", "util"):
            values = [card[key] for card in gpus if key in card]
            if values:
                hw["gpu_" + key] = (max(values) if key == "temp" else
                                    sum(values) / len(values) if key == "util" else sum(values))
        if "gpu_pcie_rx_mb" not in hw:
            rx_values = [card["pcie_rx_mb"] for card in gpus if "pcie_rx_mb" in card]
            if rx_values:
                hw["gpu_pcie_rx_mb"] = sum(rx_values)
    if "gpu_pcie_rx_mb" not in hw and not snapshot.get("gpus") and not cards:
        nvml_rx = _nvml_pcie_rx_mb_by_index()
        if nvml_rx:
            hw["gpu_pcie_rx_mb"] = sum(nvml_rx.values())
            for g in gpus:
                idx = g.get("index")
                if isinstance(idx, int) and idx in nvml_rx and "pcie_rx_mb" not in g:
                    g["pcie_rx_mb"] = nvml_rx[idx]
    gpu_map = []
    if gpus:
        n_gpus = len(gpus)
        gib = float(1 << 30)
        pool_total_b = float(eng.get("vram_gb") or 0) * gib
        kv_total_b = float(eng.get("kv_gb") or 0) * gib
        slots_total = int(eng.get("vram_slots") or eng.get("expert_slots") or 0)
        ctx_val = int(eng.get("max_context") or eng.get("kv_ctx") or 0)
        for g in gpus:
            tot_b = float(g.get("mem_total") or 0)
            if tot_b <= 0:
                continue
            used_b = min(tot_b, max(0.0, float(g.get("mem_used") or 0)))
            free_b = max(0.0, tot_b - used_b)
            parts: dict[str, float] = {}
            rem_used = used_b
            if pool_total_b > 0 and rem_used > 0:
                p_b = min(rem_used, pool_total_b / n_gpus)
                parts["pool"] = round(p_b)
                rem_used = max(0.0, rem_used - p_b)
            if kv_total_b > 0 and rem_used > 0:
                k_b = min(rem_used, kv_total_b / n_gpus)
                parts["kv"] = round(k_b)
                rem_used = max(0.0, rem_used - k_b)
            if rem_used > 0:
                parts["rest"] = round(rem_used)
            entry: dict[str, Any] = {
                "index": int(g["index"]),
                "name": str(g.get("name") or f"GPU {g['index']}"),
                "total": round(tot_b),
                "free": round(free_b),
                "parts": parts,
            }
            if slots_total > 0:
                entry["slots"] = max(1, slots_total // n_gpus)
            if ctx_val > 0:
                entry["ctx"] = ctx_val
            gpu_map.append(entry)
    return {"engine_info": eng, "hardware": hw, "hardware_static": static, "tiers": {"now": now or None}, "gpu_map": gpu_map}
