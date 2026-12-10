"""serve/ling_vision.py - pictures for Ling-3.2-air (maya-ling runs the qwen3_moe_vit vision tower itself).

The server's half of BailingMM2ImageProcessor: a picture is resized (aspect kept, bicubic) to sides that are
multiples of 32 (a 16 x 16 patch grid, merged 2 x 2) within 4096 .. 4194304 pixels, and the span the template
writes for it, <|vision_start|><|image_pad|><|vision_end|>, gets its image tokens:

    start + pad * ((height / 32) * (width / 32)) + end

The engine gets the resized pixels in a GENI MMI1 file (int32 'MMI1', int32 count, then per picture int64 start,
int32 width, int32 height, height x width x 3 RGB bytes) and runs qwen3_moe_vit + linear_proj on GPU using
temporarily borrowed VRAM (zero permanent VRAM footprint).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from dataclasses import dataclass

from serve import mm3_vision


def _env_number(name: str, default, cast):
    """The env setting's value, or the default when it is unset or not a number."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Geometry(mm3_vision.Geometry):
    patch: int = 16
    merge: int = 2
    min_pixels: int = 4096
    max_pixels: int = 4194304
    image_token: int = 157157
    image_start: int = 157158
    image_end: int = 157159

    @classmethod
    def from_info(cls, info: dict) -> "Geometry":
        def num(k: str, d: int) -> int:
            v = info.get(k)
            return int(v) if isinstance(v, int) else d

        d = cls()
        return cls(
            patch=num("vision_patch", d.patch),
            merge=num("vision_merge", d.merge),
            min_pixels=num("vision_min_pixels", d.min_pixels),
            max_pixels=num("vision_max_pixels", d.max_pixels),
            image_token=num("image_token", d.image_token),
            image_start=num("image_start", d.image_start),
            image_end=num("image_end", d.image_end),
        )

    def rows(self, height: int, width: int) -> int:
        return (height // self.factor) * (width // self.factor)

    @property
    def max_tokens(self) -> int:
        side = int(self.max_pixels ** 0.5) // self.factor * self.factor
        return self.rows(side, side) + 2


@dataclass
class Picture(mm3_vision.Picture):
    @property
    def tokens(self) -> int:
        return self.n


def prepare(data: bytes, g: Geometry) -> Picture:
    """Decode bytes -> RGB uint8 resized (bicubic, matching BailingMM2ImageProcessor) to factor-32 dims."""
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
    im = mm3_vision.rgb_image(data)
    h, w = mm3_vision.smart_resize(im.height, im.width, g)
    if (w, h) != im.size:
        im = im.resize((w, h), Image.BICUBIC)
    a = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
    assert a.shape == (h, w, 3), a.shape
    return Picture(a.tobytes(), w, h, g.rows(h, w))


class Vision(mm3_vision.Vision):
    """Server-side image preprocessor and MMI1 GENI writer for maya-ling."""

    def picture(self, source: str) -> Picture:
        data = self._load(source)
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            pic = self.cache.get(key)
            if pic is None:
                pic = prepare(data, self.g)
                self.cache[key] = pic
                while len(self.cache) > 32:
                    self.cache.pop(next(iter(self.cache)))
            return pic

    def expand(self, ids: list[int], pictures: list[Picture]) -> tuple[list[int], list[int]]:
        """Expand each <|image_pad|> between <|vision_start|> and <|vision_end|> into picture.n pad tokens."""
        g = self.g
        out: list[int] = []
        starts: list[int] = []
        k = 0
        for i, t in enumerate(ids):
            if t == g.image_token:
                if (
                    k >= len(pictures)
                    or i == 0
                    or ids[i - 1] != g.image_start
                    or i + 1 >= len(ids)
                    or ids[i + 1] != g.image_end
                ):
                    raise ValueError("the prompt's image tokens do not match its pictures")
                starts.append(len(out))
                out.extend([g.image_token] * pictures[k].n)
                k += 1
            else:
                out.append(t)
        if k != len(pictures):
            raise ValueError(f"{len(pictures)} pictures given, {k} image slots in the prompt")
        return out, starts


    # --- video: sampled frames, each an image between the image's own markers (maya-ling has no video encoder).
    # A frame is an image, so at 1280x720 it costs about 880 tokens: 16 frames are ~14k, a fifth of a 64k prompt.
    # The limits are env-tunable (docs/SETTINGS.md): MAYA_LING_VIDEO_FPS, MAYA_LING_VIDEO_MAX_FRAMES,
    # MAYA_LING_VIDEO_MAX_MB.
    VIDEO_FPS = 2.0
    VIDEO_MAX_FRAMES = 16
    VIDEO_MAX_BYTES = 512 * 1024 * 1024

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.videos: dict[str, list[str]] = {}

    def video_frames(self, source: str) -> list[str]:
        """A video's frames as JPEG data URLs, sampled across the whole clip (frames read as images)."""
        import base64
        import shutil
        import subprocess
        import tempfile

        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            raise ValueError("videos need ffmpeg and ffprobe on this PC (Linux: sudo apt install ffmpeg), "
                             "then restart Maya")
        fps = _env_number("MAYA_LING_VIDEO_FPS", self.VIDEO_FPS, float)
        max_frames = max(1, _env_number("MAYA_LING_VIDEO_MAX_FRAMES", self.VIDEO_MAX_FRAMES, int))
        max_bytes = max(1, _env_number("MAYA_LING_VIDEO_MAX_MB", self.VIDEO_MAX_BYTES >> 20, int)) << 20
        data = self._load(source)
        if len(data) > max_bytes:
            raise ValueError(f"the video is larger than {max_bytes >> 20} MB")
        if data[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
            ext = "mp4"
        elif data[:4] == b"\x1a\x45\xdf\xa3":
            ext = "webm"
        elif data[:4] == b"RIFF" and data[8:12] == b"AVI ":
            ext = "avi"
        else:
            raise ValueError("this video's format is not one Maya reads: send MP4, MOV, WebM, MKV or AVI")
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            hit = self.videos.get(key)
            if hit is not None:
                return hit
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / ("in." + ext)
            src.write_bytes(data)
            try:
                out = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file",
                                      "-show_entries", "format=duration", "-of",
                                      "default=noprint_wrappers=1:nokey=1", str(src)],
                                     capture_output=True, text=True, timeout=30).stdout.strip()
                dur = float(out) if out else 0.0
            except (OSError, ValueError, subprocess.TimeoutExpired):
                dur = 0.0
            rate = fps if dur <= 0 else max(max_frames / dur, 0.02)
            rate = min(max(rate, 0.02), fps)
            r = subprocess.run(["ffmpeg", "-v", "error", "-protocol_whitelist", "file", "-i", str(src),
                                "-vf", f"fps={rate:.4f},scale='min(1280,iw)':-2",
                                "-frames:v", str(max_frames), str(Path(td) / "f%04d.jpg")],
                               capture_output=True, text=True, timeout=180)
            if r.returncode != 0:
                last = (r.stderr.strip().splitlines() or ["ffmpeg failed"])[-1]
                raise ValueError("the video could not be read: " + last)
            frames = [f"data:image/jpeg;base64,{base64.b64encode(p.read_bytes()).decode()}"
                      for p in sorted(Path(td).glob("f*.jpg"))]
        if not frames:
            raise ValueError("the video had no frames")
        with self.lock:
            self.videos[key] = frames
            while len(self.videos) > 8:
                self.videos.pop(next(iter(self.videos)))
        return frames

    def videos_as_frames(self, messages: list[dict]) -> list[dict]:
        """Each video item of the conversation -> the frames it sampled, as image items in its place."""
        out = []
        for m in messages:
            content = m.get("content")
            if not isinstance(content, list):
                out.append(m)
                continue
            items = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "video":
                    items += [{"type": "image", "source": u}
                              for u in self.video_frames(item.get("source") or "")]
                else:
                    items.append(item)
            out.append({**m, "content": items})
        return out
