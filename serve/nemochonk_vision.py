# Project Maya - nemochonk
"""serve/nemochonk_vision.py - pictures for NemoChonk (Mistral 5 Nano 95B-A7B Preview).

The server's half of Mistral's ImageEncoder (mistral_common >= 2.0.0rc1):
  - Cap longest side at max_image_size (1540), rounding with Python's round() (half to even).
  - Ceil width and height to multiples of factor = patch_size * spatial_merge_size (14 * 2 = 28).
  - Resize RGB float32 with cv2.INTER_AREA (falling back to an exact NumPy separable INTER_AREA
    implementation when OpenCV is absent).
  - Replace each [IMG] placeholder emitted by the Mistral v15 chat template with:
      ([IMG] * ncols + [IMG_BREAK]) * (nrows - 1) + [IMG] * ncols + [IMG_END]
    and write the resized RGB pixels to a GENI MMI1 file for maya-nemochonk.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import math
import struct
import threading
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Geometry:
    """What maya-nemochonk's vision tower reads a picture at (from engine INFO)."""

    patch: int = 14
    merge: int = 2
    max_size: int = 1540
    image_token: int = 10
    image_break: int = 12
    image_end: int = 13

    @classmethod
    def from_info(cls, info: dict) -> "Geometry":
        d = cls()
        keys = {
            "patch": ("vision_patch", d.patch),
            "merge": ("vision_merge", d.merge),
            "max_size": ("vision_max_size", d.max_size),
            "image_token": ("image_token", d.image_token),
            "image_break": ("image_break", d.image_break),
            "image_end": ("image_end", d.image_end),
        }
        got = {}
        for field, (key, fallback) in keys.items():
            said = info.get(key)
            got[field] = said if isinstance(said, int) else fallback
        return cls(**got)

    @property
    def factor(self) -> int:
        return self.patch * self.merge

    @property
    def max_pixels(self) -> int:
        return self.max_size * self.max_size

    @property
    def max_tokens(self) -> int:
        n = self.max_size // self.factor
        return n * (n + 1)


def target_size(height: int, width: int, g: Geometry) -> tuple[int, int]:
    """Mistral ImageEncoder._image_to_num_tokens -> (new_height, new_width), multiples of factor."""
    if min(height, width) <= 0:
        raise ValueError("a picture needs real pixels")
    w, h = width, height
    ratio = max(h / g.max_size, w / g.max_size)
    if ratio > 1.0:
        w = max(round(w / ratio), 1)
        h = max(round(h / ratio), 1)
    f = g.factor
    ncols = (w - 1) // f + 1
    nrows = (h - 1) // f + 1
    return nrows * f, ncols * f


def _area_axis_matrix(src_n: int, dst_n: int, np):
    """Exact 1D weight matrix [dst_n, src_n] matching OpenCV cv2.INTER_AREA (downsample & upsample)."""
    W = np.zeros((dst_n, src_n), dtype=np.float32)
    scale = src_n / dst_n
    inv_scale = dst_n / src_n
    if src_n >= dst_n:
        for d in range(dst_n):
            s0 = d * scale
            s1 = min(float(src_n), (d + 1) * scale)
            i0 = max(0, int(math.floor(s0)))
            i1 = min(src_n, int(math.ceil(s1)))
            inv_span = 1.0 / max(1e-12, s1 - s0)
            for s in range(i0, i1):
                w = min(s1, float(s + 1)) - max(s0, float(s))
                if w > 1e-12:
                    W[d, s] = w * inv_span
    else:
        for d in range(dst_n):
            sx = int(math.floor(d * scale))
            fx = (d + 1) - (sx + 1) * inv_scale
            fx = 0.0 if fx <= 0.0 else fx - math.floor(fx)
            if sx < 0:
                sx, fx = 0, 0.0
            if sx >= src_n - 1:
                sx, fx = src_n - 1, 0.0
            if fx <= 0.0:
                W[d, sx] = 1.0
            else:
                W[d, sx] = 1.0 - fx
                W[d, sx + 1] = fx
    return W


def resize_area_rgb(arr, new_w: int, new_h: int, np):
    """Resize RGB array [H, W, 3] to [new_h, new_w, 3] uint8 matching cv2.INTER_AREA."""
    h, w = arr.shape[:2]
    if w == new_w and h == new_h:
        return np.ascontiguousarray(arr, dtype=np.uint8)
    try:
        import cv2
        out = cv2.resize(arr.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))
    except ImportError:
        pass
    src = arr.astype(np.float32)
    wx = _area_axis_matrix(w, new_w, np)
    wy = _area_axis_matrix(h, new_h, np)
    tmp = np.einsum("dw,hwc->hdc", wx, src, optimize=True)
    out = np.einsum("dh,hwc->dwc", wy, tmp, optimize=True)
    return np.ascontiguousarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))


@dataclass
class Picture:
    width: int
    height: int
    rgb: bytes
    nx: int
    ny: int

    @property
    def n(self) -> int:
        return self.nx * self.ny

    @property
    def tokens(self) -> int:
        """Total prompt tokens for this picture: ny rows of (nx [IMG] + 1 [IMG_BREAK]/[IMG_END])."""
        return self.ny * (self.nx + 1)


def _opaque(im):
    from PIL import Image
    if im.mode == "RGB":
        return im
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    bg = Image.new("RGBA", im.size, "WHITE")
    bg.paste(im, (0, 0), im)
    return bg.convert("RGB")


MAX_IMAGE_SIDE = 16384
MAX_IMAGE_PIXELS = 64_000_000  # 64 MP cap before decoding full RGB buffer
MAX_CACHE_BYTES = 256 * 1024 * 1024  # 256 MiB cap on cached raw RGB images


def rgb_image(data: bytes):
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
    try:
        with Image.open(io.BytesIO(data)) as src:
            w, h = src.size
            if w <= 0 or h <= 0:
                raise ValueError(f"invalid image dimensions {w}x{h}")
            if w > MAX_IMAGE_SIDE or h > MAX_IMAGE_SIDE or w * h > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"image is too large ({w}x{h}, {w * h:,} pixels; limit {MAX_IMAGE_PIXELS:,} pixels / "
                    f"{MAX_IMAGE_SIDE}px per side)"
                )
            src.load()
            return _opaque(ImageOps.exif_transpose(src))
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"the image could not be read ({e})") from None


def prepare(data: bytes, g: Geometry) -> Picture:
    """Decode picture to RGB and compute the Mistral target token grid (nx, ny).

    Original RGB pixels are preserved in MMI1 so maya-nemochonk runs exact float32 INTER_AREA
    resizing directly into normalized CHW without lossy intermediate uint8 rounding (matching
    mistral_common 2.0.0rc1 to <1e-6).
    """
    try:
        import numpy as np
    except ImportError:
        raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
    im = rgb_image(data)
    new_h, new_w = target_size(im.height, im.width, g)
    px = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
    assert px.shape == (im.height, im.width, 3), px.shape
    return Picture(im.width, im.height, px.tobytes(), new_w // g.factor, new_h // g.factor)


class Vision:
    """Server-side image processor for maya-nemochonk (INFO vision=nemochonk)."""

    def __init__(self, geometry: Geometry, directory: Path, load):
        self._load = load
        self.g = geometry
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cache, self.lock = {}, threading.RLock()
        self._cache_bytes = 0
        self.owed = False

    def settle(self) -> bool:
        return not self.owed

    def active(self):
        return contextlib.nullcontext(self)

    def picture(self, source: str) -> Picture:
        data = self._load(source)
        digest = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if digest in self.cache:
                return self.cache[digest]
            pic = prepare(data, self.g)
            pic_bytes = len(pic.rgb)
            if pic_bytes <= MAX_CACHE_BYTES:
                while self.cache and (len(self.cache) >= 32 or self._cache_bytes + pic_bytes > MAX_CACHE_BYTES):
                    old = self.cache.pop(next(iter(self.cache)))
                    self._cache_bytes = max(0, self._cache_bytes - len(old.rgb))
                self.cache[digest] = pic
                self._cache_bytes += pic_bytes
            return pic

    def expand(self, ids: list[int], pictures: list[Picture]) -> tuple[list[int], list[int]]:
        """Replace each [IMG] placeholder with ([IMG]*nx + [IMG_BREAK])*(ny-1) + [IMG]*nx + [IMG_END]."""
        g = self.g
        if g.image_token < 0 or g.image_break < 0 or g.image_end < 0:
            raise ValueError("this engine did not report its image token ids (INFO image_token/image_break/image_end)")
        at = [i for i, t in enumerate(ids) if t == g.image_token]
        if len(at) != len(pictures):
            raise ValueError(f"the prompt holds {len(at)} image placeholders and the request {len(pictures)} pictures")
        out: list[int] = []
        starts: list[int] = []
        keep = 0
        for i, pic in zip(at, pictures):
            out.extend(ids[keep:i])
            starts.append(len(out))
            span = ([g.image_token] * pic.nx + [g.image_break]) * pic.ny
            span[-1] = g.image_end
            out.extend(span)
            keep = i + 1
        out.extend(ids[keep:])
        return out, starts

    def write(self, path: Path, pictures: list[Picture], starts: list[int]) -> Path:
        with open(path, "wb") as f:
            f.write(struct.pack("<4si", b"MMI1", len(pictures)))
            for pic, start in zip(pictures, starts):
                f.write(struct.pack("<qii", start, pic.width, pic.height))
                f.write(pic.rgb)
        return Path(path)

    def close(self):
        pass
