# Project Maya - glimmer
"""serve/glimmer_vision.py - pictures for Muse Glimmer 1.5 (maya-glimmer reads them with its mmproj tower through
llama.cpp's mtmd library, in the engine).

The server's half of the model's image processor, as the engine's tower does it (the engine says `INFO vision=glimmer`):
a picture is resized to the tower's merged-patch grid - patch_size 14 x merge_size 2 = 28 pixels a cell, aspect kept,
at most 4096 merged patches (the same grid rule as mtmd's muse_glimmer preprocessor and transformers'
get_aspect_ratio_preserving_size, stretched LANCZOS to (npw * 28, nph * 28)) - and the span the model's template writes
for it, one `<|patch|>` token, becomes

    <|image_start|> <|patch|> * (npw * nph) <|image_end|>

The engine gets the resized pixels in a GENI file (MMI1: int32 magic, int32 count, then per picture int64 start - the
index of its first image token in the prompt -, int32 width, int32 height, height x width x 3 RGB bytes) and the mtmd
tower's rows are decoded at those positions in the prompt's place.

The tower (ViT-G/14, the mmproj file) runs in the engine on the CPU when a picture arrives; nothing of it is kept on a
GPU.  As for the server's other models, EXIF orientation is applied (the picture as viewers see it) and transparent
areas become white.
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

MAX_RATIO = 200          # (an aspect ratio beyond this is refused)


@dataclass(frozen=True)
class Geometry:
    """What the tower reads a picture at: its patch, its merge, its pixel budget and the prompt's image tokens."""

    patch: int = 14
    merge: int = 2
    max_pixels: int = 4096 * 14 * 14 * 2 * 2      # 4096 merged patches of 28 x 28 pixels
    image_token: int = 200092                     # <|patch|>
    image_start: int = 200080                     # <|image_start|>
    image_end: int = 200081                       # <|image_end|>

    @classmethod
    def from_info(cls, info: dict) -> "Geometry":
        """The engine's INFO facts (vision_patch, vision_merge, vision_max_pixels, image_token, image_start,
        image_end); a fact the engine did not say keeps this class's default."""
        d = cls()
        keys = {"patch": ("vision_patch", d.patch), "merge": ("vision_merge", d.merge),
                "max_pixels": ("vision_max_pixels", d.max_pixels), "image_token": ("image_token", d.image_token),
                "image_start": ("image_start", d.image_start), "image_end": ("image_end", d.image_end)}
        got = {}
        for field, (key, fallback) in keys.items():
            said = info.get(key)
            got[field] = said if isinstance(said, int) and not isinstance(said, bool) else fallback
        return cls(**got)

    @property
    def factor(self) -> int:
        """The side of an image token's square of pixels: patch x merge."""
        return self.patch * self.merge

    @property
    def max_tokens(self) -> int:
        """The most image tokens a picture may take."""
        return self.max_pixels // (self.factor * self.factor)


def grid_size(width: int, height: int, g: Geometry) -> tuple[int, int]:
    """The merged-patch grid (npw, nph) the tower reads a width x height picture at: mtmd's muse_glimmer_grid_size
    (tools/mtmd/mtmd-image.cpp) and the reference's get_aspect_ratio_preserving_size: sides in cells of patch x merge
    pixels, aspect kept, at most g.max_tokens cells."""
    if min(width, height) <= 0:
        raise ValueError("a picture needs real pixels")
    if max(width, height) / min(width, height) > MAX_RATIO:
        raise ValueError(f"the image's aspect ratio is more than {MAX_RATIO}:1")
    patch_hw = g.factor
    max_tokens = g.max_tokens
    i_nph = height / patch_hw
    i_npw = width / patch_hw
    ratio = i_npw / i_nph if i_nph > 0 else 1.0
    if i_nph * i_npw > max_tokens:
        i_nph = math.sqrt(max_tokens / ratio)
        i_npw = i_nph * ratio
    hs = (math.floor(i_nph), math.ceil(i_nph))
    ws = (math.floor(i_npw), math.ceil(i_npw))
    target_ar = height / width
    best: tuple[int, int, float] | None = None
    for nph in hs:
        for npw in ws:
            if nph < 1 or npw < 1 or nph * npw > max_tokens:
                continue
            d = abs(nph / npw - target_ar)
            if best is None or d < best[2] or (d == best[2] and nph * npw > best[0] * best[1]):
                best = (npw, nph, d)
    if best is None:                                # no candidate fit under the cap: round and clamp (C++ lround)
        return max(1, int(math.floor(i_npw + 0.5))), max(1, int(math.floor(i_nph + 0.5)))
    return best[0], best[1]


@dataclass
class Picture:
    """One picture as the tower reads it: its pixels (height x width x 3, the top row first), its size and how many
    image tokens its span takes."""

    width: int
    height: int
    rgb: bytes
    n: int

    @property
    def tokens(self) -> int:
        return self.n


def _opaque(im):
    """A PIL image as RGB: transparent areas laid on white (viewers show a picture, not a hole)."""
    from PIL import Image
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        flat = Image.new("RGB", rgba.size, (255, 255, 255))
        flat.paste(rgba, mask=rgba.split()[-1])
        return flat
    return im.convert("RGB")


def rgb_image(data: bytes):
    """A picture's bytes (any format Pillow reads) -> a PIL RGB image as viewers see it (EXIF orientation applied)."""
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
    try:
        with Image.open(io.BytesIO(data)) as src:
            src.load()
            return _opaque(ImageOps.exif_transpose(src))
    except Exception as e:  # noqa: BLE001 - whatever Pillow raises for a file it cannot read
        raise ValueError(f"the image could not be read ({e})") from None


def prepare(data: bytes, g: Geometry) -> Picture:
    """A picture's bytes -> its pixels at the size the tower resizes to (stretched, LANCZOS, as the preprocessor)."""
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
    im = rgb_image(data)
    npw, nph = grid_size(im.width, im.height, g)
    w, h = npw * g.factor, nph * g.factor
    if im.size != (w, h):
        im = im.resize((w, h), Image.LANCZOS)
    px = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
    assert px.shape == (h, w, 3), px.shape
    return Picture(w, h, px.tobytes(), npw * nph)


class Vision:
    """The server's side of maya-glimmer's pictures: the resize (kept by the picture's bytes: a conversation sends
    its pictures with every turn) and the GENI file.  Shaped like the other in-engine towers' Vision
    (serve/qwen4moe_vision.py, serve/nemochonk_vision.py) where the Service uses it."""

    def __init__(self, geometry: Geometry, directory: Path, load):
        self._load = load
        self.g = geometry
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)     # (the GENI files of a request are written here)
        self.cache, self.lock = {}, threading.RLock()   # a picture's bytes -> its resized pixels
        self.owed = False                               # (nothing is lent to this tower; nothing comes back)

    def settle(self) -> bool:
        """Nothing was lent, so nothing is owed when the Service asks after an encode."""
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
            while len(self.cache) >= 32:                 # (the oldest pictures' pixels go first)
                del self.cache[next(iter(self.cache))]
            self.cache[digest] = pic
            return pic

    def expand(self, ids: list[int], pictures: list[Picture]) -> tuple[list[int], list[int]]:
        """Each image placeholder the template wrote (one <|patch|> token a picture) -> its span: <|image_start|>,
        its image tokens, <|image_end|>; -> (ids, the indices of the spans' first image tokens)."""
        g = self.g
        if g.image_token < 0:
            raise ValueError("this engine did not say which token is an image token (INFO image_token)")
        at = [i for i, t in enumerate(ids) if t == g.image_token]
        if len(at) != len(pictures):
            raise ValueError(f"the prompt holds {len(at)} image placeholders and the request {len(pictures)} pictures")
        out: list[int] = []
        starts: list[int] = []
        keep = 0
        for i, pic in zip(at, pictures):
            out.extend(ids[keep:i])
            out.append(g.image_start)
            starts.append(len(out))
            out.extend([g.image_token] * pic.n)
            out.append(g.image_end)
            keep = i + 1                              # (the placeholder is replaced whole)
        out.extend(ids[keep:])
        return out, starts

    def write(self, path: Path, pictures: list[Picture], starts: list[int]) -> Path:
        # MMI1 per picture: its start/size immediately before its bytes (as qwen4moe_vision.write does)
        with open(path, "wb") as f:
            f.write(struct.pack("<4si", b"MMI1", len(pictures)))
            for pic, start in zip(pictures, starts):
                f.write(struct.pack("<qii", start, pic.width, pic.height))
                f.write(pic.rgb)
        return Path(path)

    def close(self):
        pass
