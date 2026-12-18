# Project Maya - qwen4moe
"""serve/qwen4moe_vision.py - pictures for Qwen4 (maya-qwen4moe reads them with its own Qwen3-VL tower).

The server's half of the model's image processor, as the engine's tower does it (docs/qwen4moe/PROTOCOL.md 3.3, the
engine says `INFO vision=qwen4moe`): a picture is resized (aspect kept, bicubic) to sides that are multiples of
patch x merge (32: patch 16, merged 2 x 2) with the tower's pixel budget (8 to 4096 image tokens unless the engine's
INFO says otherwise), and the span the model's template writes for it,

    <|vision_start|> <|image_pad|> <|vision_end|>

keeps its start and end token and gets (height / 32) x (width / 32) image tokens where its one pad token was.  The
engine gets the resized pixels in a GENI file (MMI1: int32 magic, int32 count, then per picture int64 start - the
index of its first image token in the prompt -, int32 width, int32 height, height x width x 3 RGB bytes) and reads
them in place of those tokens, at the positions the specification gives a chat with a picture (mtmd's M-RoPE).

The tower itself runs in the engine, on its CPU, when the picture arrives; nothing of it is kept on a GPU.  As for the
server's other models, EXIF orientation is applied (the picture as viewers see it) and transparent areas become
white.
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

MAX_RATIO = 200          # (the image processor refuses an aspect ratio beyond this)


@dataclass(frozen=True)
class Geometry:
    """What the tower reads a picture at: its patch grid, its pixel budget and the prompt's image tokens."""

    patch: int = 16
    merge: int = 2
    min_pixels: int = 8192
    max_pixels: int = 4194304
    image_token: int = -1
    image_start: int = -1
    image_end: int = -1

    @classmethod
    def from_info(cls, info: dict) -> "Geometry":
        """The engine's INFO facts (vision_patch, vision_merge, vision_min_pixels, vision_max_pixels, image_token,
        image_start, image_end); a fact the engine did not say keeps this class's default."""
        d = cls()
        keys = {"patch": ("vision_patch", d.patch), "merge": ("vision_merge", d.merge),
                "min_pixels": ("vision_min_pixels", d.min_pixels), "max_pixels": ("vision_max_pixels", d.max_pixels),
                "image_token": ("image_token", d.image_token), "image_start": ("image_start", d.image_start),
                "image_end": ("image_end", d.image_end)}
        got = {}
        for field, (key, fallback) in keys.items():
            said = info.get(key)
            got[field] = said if isinstance(said, int) else fallback
        return cls(**got)

    @property
    def factor(self) -> int:
        """The side of an image token's square of pixels: patch x merge."""
        return self.patch * self.merge

    def rows(self, height: int, width: int) -> int:
        """A picture's image tokens: one per merged patch."""
        return (height // self.factor) * (width // self.factor)

    @property
    def max_tokens(self) -> int:
        """The most image tokens a picture may take, and the start and end tokens around them."""
        side = math.isqrt(self.max_pixels) // self.factor * self.factor
        return self.rows(side, side) + 2


def smart_resize(height: int, width: int, g: Geometry) -> tuple[int, int]:
    """The image processor's smart_resize: (height, width), multiples of the factor, within the pixel budget."""
    f = g.factor
    if min(height, width) <= 0:
        raise ValueError("a picture needs real pixels")
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(f"the image's aspect ratio is more than {MAX_RATIO}:1")

    def snapped(v: float) -> int:
        """v to the nearest multiple of the factor, half to even (Python's round), and one square at least."""
        return max(f, round(v / f) * f)

    th, tw = snapped(height), snapped(width)
    if g.max_pixels > 0 and th * tw > g.max_pixels:      # too many pixels: the square root of the ratio, floored
        beta = math.sqrt((height * width) / g.max_pixels)
        th, tw = max(f, math.floor(height / beta / f) * f), max(f, math.floor(width / beta / f) * f)
    elif g.min_pixels > 0 and th * tw < g.min_pixels:    # too few: grown, ceiled
        beta = math.sqrt(g.min_pixels / (height * width))
        th, tw = math.ceil(height * beta / f) * f, math.ceil(width * beta / f) * f
    return th, tw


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
        """The prompt's tokens for it: the template's one pad becomes n pads (its start and end tokens stay)."""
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
    """A picture's bytes -> its pixels at the size the tower resizes to (bicubic, as the tower's own resampler)."""
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
    im = rgb_image(data)
    h, w = smart_resize(im.height, im.width, g)
    if im.size != (w, h):
        im = im.resize((w, h), Image.BICUBIC)
    px = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
    assert px.shape == (h, w, 3), px.shape
    return Picture(w, h, px.tobytes(), g.rows(h, w))


class Vision:
    """The server's side of maya-qwen4moe's pictures: the resize (kept by the picture's bytes: a conversation sends
    its pictures with every turn) and the GENI file.  Shaped like the other in-engine towers' Vision
    (serve/mm3_vision.py, serve/hy4_vision.py) where the Service uses it."""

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
        """Each image pad token the template wrote (between its start and end token, in order) -> its picture's image
        tokens; -> (ids, the indices of the spans' first image tokens)."""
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
            if i == 0 or i + 1 >= len(ids) or ids[i - 1] != g.image_start or ids[i + 1] != g.image_end:
                raise ValueError("the prompt and its images do not match: a placeholder is not between the "
                                 "template's start and end tokens")
            out.extend(ids[keep:i])                      # (the start token comes with the text before the span)
            starts.append(len(out))
            out.extend([g.image_token] * pic.n)
            keep = i + 1                                 # (the end token goes with the text after it)
        out.extend(ids[keep:])
        return out, starts

    def write(self, path: Path, pictures: list[Picture], starts: list[int]) -> Path:
        # MMI1 per picture: its start/size immediately before its bytes (PROTOCOL.md 3.3, as mm3_vision.write does)
        with open(path, "wb") as f:
            f.write(struct.pack("<4si", b"MMI1", len(pictures)))
            for pic, start in zip(pictures, starts):
                f.write(struct.pack("<qii", start, pic.width, pic.height))
                f.write(pic.rgb)
        return Path(path)

    def close(self):
        pass
