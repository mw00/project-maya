# Project Maya - nemochonk
"""serve/test_nemochonk_vision.py - unit tests for serve/nemochonk_vision.py."""
from __future__ import annotations

import io
import struct
import tempfile
import unittest
from pathlib import Path

from serve import nemochonk_vision as V


class NemoChonkVisionTest(unittest.TestCase):
    def setUp(self):
        self.g = V.Geometry(patch=14, merge=2, max_size=1540, image_token=10, image_break=12, image_end=13)

    def test_from_info(self):
        g = V.Geometry.from_info({
            "vision": "nemochonk",
            "vision_patch": 14,
            "vision_merge": 2,
            "vision_max_size": 1540,
            "image_token": 10,
            "image_break": 12,
            "image_end": 13,
        })
        self.assertEqual(g, self.g)
        self.assertEqual(g.factor, 28)
        self.assertEqual(g.max_tokens, 55 * 56)

    def test_target_size_matches_mistral_common(self):
        # Exact multiple of 28 (chart_bars: 448x308)
        self.assertEqual(V.target_size(308, 448, self.g), (308, 448))
        # Non-multiple of 28 (photo_earth: 500x500 -> 504x504)
        self.assertEqual(V.target_size(500, 500, self.g), (504, 504))
        # Non-square non-multiple (code_snippet: 410x215 -> 420x224)
        self.assertEqual(V.target_size(215, 410, self.g), (224, 420))
        # Oversized (> 1540)
        self.assertEqual(V.target_size(3080, 1540, self.g), (1540, 784))

    def test_expand_interleaves_break_and_end(self):
        with tempfile.TemporaryDirectory() as td:
            vis = V.Vision(self.g, Path(td), lambda s: b"")
            pic1 = V.Picture(56, 84, b"\x00" * (56 * 84 * 3), nx=2, ny=3)
            pic2 = V.Picture(28, 28, b"\x00" * (28 * 28 * 3), nx=1, ny=1)
            ids, starts = vis.expand([1, 3, 10, 99, 10, 4], [pic1, pic2])
            want_p1 = [10, 10, 12, 10, 10, 12, 10, 10, 13]
            want_p2 = [10, 13]
            self.assertEqual(ids, [1, 3] + want_p1 + [99] + want_p2 + [4])
            self.assertEqual(starts, [2, 2 + len(want_p1) + 1])

    def test_prepare_and_mmi1_write(self):
        try:
            from PIL import Image
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("Pillow/numpy not installed")
        im = Image.new("RGB", (41, 29), (100, 150, 200))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        pic = V.prepare(buf.getvalue(), self.g)
        self.assertEqual((pic.width, pic.height, pic.nx, pic.ny, pic.tokens), (41, 29, 2, 2, 6))
        with tempfile.TemporaryDirectory() as td:
            vis = V.Vision(self.g, Path(td), lambda s: buf.getvalue())
            p = vis.write(Path(td) / "t.mmi1", [pic], [14])
            raw = p.read_bytes()
            self.assertEqual(raw[:8], struct.pack("<4si", b"MMI1", 1))
            self.assertEqual(raw[8:24], struct.pack("<qii", 14, 41, 29))
            self.assertEqual(len(raw), 24 + 41 * 29 * 3)

    def test_rejects_huge_image_before_decode(self):
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        import zlib
        def fake_png(w: int, h: int) -> bytes:
            ihdr_data = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
            ihdr = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF)
            iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND") & 0xFFFFFFFF)
            return b"\x89PNG\r\n\x1a\n" + ihdr + iend
        # 100 MP (below Pillow's 178 MP limit, above our 64 MP cap) -> rejected before decode
        with self.assertRaises(ValueError) as ctx:
            V.rgb_image(fake_png(10000, 10000))
        self.assertIn("too large", str(ctx.exception))
        # 400 MP (above Pillow's decompression-bomb limit) -> cleanly converted to ValueError
        with self.assertRaises(ValueError):
            V.rgb_image(fake_png(20000, 20000))

    def test_rejects_corrupt_image_bytes(self):
        with self.assertRaises(ValueError):
            V.rgb_image(b"not-an-image")


if __name__ == "__main__":
    unittest.main()
