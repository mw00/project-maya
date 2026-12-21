# Project Maya - glimmer
"""serve/glimmer_vision.py - pictures for Muse Glimmer 1.5 (maya-glimmer's ViT-G/14 mmproj, run by llama.cpp's mtmd
inside the engine).

The server's half of the model's image processor (the engine says `INFO vision=glimmer`): Muse Glimmer's tower takes a
picture on its merged-patch grid - one cell is 28 pixels (patch 14, merge 2), aspect kept, at most 4096 cells - resized
with LANCZOS to whole cells (the same grid rule as mtmd's muse_glimmer preprocessor and the reference's
get_aspect_ratio_preserving_size).  The model's template writes one `<|patch|>` for the picture; its span becomes
`<|image_start|> <|patch|> x n <|image_end|>`.  The pixels go to the engine in a GENI file (MMI1: magic, count, then per
picture its first image token's index in the prompt, its width and height, then RGB rows), which the mtmd tower reads
in place of those tokens.

The tower runs on the CPU in the engine (nothing of it stays on a GPU); EXIF orientation is applied and transparent
areas are laid on white, as for Maya's other towers.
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
from typing import NamedTuple

MAX_RATIO = 200          # an aspect ratio beyond this is refused


@dataclass(frozen=True)
class Geometry:
    """The tower's grid and the prompt's image tokens: what `INFO vision=glimmer` names."""

    patch: int = 14
    merge: int = 2
    max_pixels: int = 4096 * 14 * 14 * 2 * 2
    image_token: int = 200092                     # <|patch|>
    image_start: int = 200080                     # <|image_start|>
    image_end: int = 200081                       # <|image_end|>

    @classmethod
    def from_info(cls, info: dict) -> "Geometry":
        base = cls()
        known = (("vision_patch", "patch"), ("vision_merge", "merge"), ("vision_max_pixels", "max_pixels"),
                 ("image_token", "image_token"), ("image_start", "image_start"), ("image_end", "image_end"))
        picked = {}
        for key, attr in known:
            value = info.get(key)
            picked[attr] = value if type(value) is int else getattr(base, attr)
        return cls(**picked)

    @property
    def factor(self) -> int:
        """A cell's side in pixels (patch x merge)."""
        return self.merge * self.patch

    @property
    def max_tokens(self) -> int:
        """The most image tokens one picture's grid can have."""
        area = self.factor * self.factor
        return self.max_pixels // area


def grid_size(width: int, height: int, g: Geometry) -> tuple[int, int]:
    """The grid of cells (columns, rows) the tower's preprocessor picks for a width x height picture: mtmd's
    muse_glimmer_grid_size - at most g.max_tokens cells, the closest aspect among the floor/ceil candidates."""
    if width <= 0 or height <= 0:
        raise ValueError("a picture needs real pixels")
    if max(width, height) / min(width, height) > MAX_RATIO:
        raise ValueError(f"the image's aspect ratio is more than {MAX_RATIO}:1")
    cell = g.factor
    limit = g.max_tokens
    hf, wf = height / cell, width / cell            # the picture in cells, before the cap
    asp = wf / hf if hf > 0 else 1.0
    if hf * wf > limit:
        hf = math.sqrt(limit / asp)
        wf = hf * asp
    h_choices = sorted({math.floor(hf), math.ceil(hf)})
    w_choices = sorted({math.floor(wf), math.ceil(wf)})
    target = height / width
    pick, pick_gap = None, None
    for hc in h_choices:
        for wc in w_choices:
            if hc < 1 or wc < 1 or hc * wc > limit:
                continue
            gap = abs(hc / wc - target)
            if pick is None or gap < pick_gap or (gap == pick_gap and hc * wc > pick[0] * pick[1]):
                pick, pick_gap = (wc, hc), gap
    if pick is None:                               # nothing under the cap: round to the nearest cell, at least one
        pick = (max(1, int(math.floor(wf + 0.5))), max(1, int(math.floor(hf + 0.5))))
    return pick


class Picture(NamedTuple):
    """A picture as the tower gets it: RGB pixels (rows top to bottom), its pixel size, and the image tokens it takes."""

    width: int
    height: int
    rgb: bytes
    n: int

    @property
    def tokens(self) -> int:
        return self.n


def _rgb_pixels(data: bytes):
    """A picture's bytes (whatever Pillow reads) as a PIL RGB image the way it is seen: EXIF turned, alpha on white."""
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
    try:
        with Image.open(io.BytesIO(data)) as opened:
            opened.load()
            view = ImageOps.exif_transpose(opened)
            if view.mode in ("RGBA", "LA") or (view.mode == "P" and "transparency" in view.info):
                rgba = view.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, (255, 255, 255))
                canvas.paste(rgba, mask=rgba.getchannel("A"))
                return canvas
            return view.convert("RGB")
    except Exception as e:  # noqa: BLE001 - whatever Pillow raises for a file it cannot read
        raise ValueError(f"the image could not be read ({e})") from None


def prepare(data: bytes, g: Geometry) -> Picture:
    """A picture's bytes -> the rows the tower reads: LANCZOS-resized to whole cells (the preprocessor stretches)."""
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
    img = _rgb_pixels(data)
    cols, rows = grid_size(img.width, img.height, g)
    w, h = cols * g.factor, rows * g.factor
    if (img.width, img.height) != (w, h):
        img = img.resize((w, h), Image.LANCZOS)
    arr = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
    if arr.shape != (h, w, 3):
        raise ValueError(f"the picture came out {arr.shape[1]}x{arr.shape[0]}, wanted {w}x{h}")
    return Picture(w, h, arr.tobytes(), cols * rows)


class Vision:
    """The server's side of maya-glimmer's pictures: the resize (remembered by the picture's bytes: a conversation
    sends its pictures with every turn) and the GENI file; shaped as the other towers' Vision classes the Service uses."""

    def __init__(self, geometry: Geometry, directory: Path, load):
        self.g = geometry
        self._load = load
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)     # (a request's GENI file is written here)
        self._seen: list[tuple[bytes, Picture]] = []    # the last pictures' pixels, by the digest of their bytes
        self._mu = threading.RLock()
        self.owed = False                               # (nothing is borrowed from the GPUs; nothing comes back)

    def settle(self) -> bool:
        """Nothing was borrowed, so always settled."""
        return not self.owed

    def active(self):
        return contextlib.nullcontext(self)

    def picture(self, source: str) -> Picture:
        raw = self._load(source)
        key = hashlib.sha256(raw).digest()
        with self._mu:
            for digest, done in self._seen:
                if digest == key:
                    return done
            pic = prepare(raw, self.g)
            self._seen.insert(0, (key, pic))
            del self._seen[8:]
            return pic

    def expand(self, ids: list[int], pictures: list[Picture]) -> tuple[list[int], list[int]]:
        """The template's `<|patch|>` placeholders (one a picture) -> `<|image_start|>`, the picture's n image tokens,
        `<|image_end|>`; returns the ids and the index of each span's first image token."""
        g = self.g
        spots = [n for n, t in enumerate(ids) if t == g.image_token]
        if len(spots) != len(pictures):
            raise ValueError(f"the prompt holds {len(spots)} image placeholders and the request {len(pictures)} pictures")
        built: list[int] = []
        heads: list[int] = []
        tail = 0
        for spot, pic in zip(spots, pictures):
            built += ids[tail:spot]
            built.append(g.image_start)
            heads.append(len(built))
            built += [g.image_token] * pic.n
            built.append(g.image_end)
            tail = spot + 1
        built += ids[tail:]
        return built, heads

    def write(self, path: Path, pictures: list[Picture], starts: list[int]) -> Path:
        """The MMI1 file: per picture its first image token's index, size and rows (the engine's GENI input)."""
        blob = bytearray(struct.pack("<4si", b"MMI1", len(pictures)))
        for pic, start in zip(pictures, starts):
            blob += struct.pack("<qii", start, pic.width, pic.height)
            blob += pic.rgb
        with open(path, "wb") as fh:
            fh.write(blob)
        return Path(path)

    def close(self):
        pass
