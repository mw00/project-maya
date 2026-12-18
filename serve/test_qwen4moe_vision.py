# Project Maya - qwen4moe
"""serve/test_qwen4moe_vision.py - the server's half of maya-qwen4moe's pictures (serve/qwen4moe_vision.py): the
resize, the span the template's one pad token becomes, and the MMI1 file the engine reads.

The expected sizes are tests/qwen4moe/test_vision.cpp's table for the real tower (factor 32, 8 to 4096 tokens), so the
server and the engine size a picture the same way."""
import struct
import tempfile
import unittest
from pathlib import Path

from serve import qwen4moe_vision as V


def real_geometry(**kw) -> V.Geometry:
    """The real tower's: patch 16, merge 2 (factor 32), 8 to 4096 image tokens."""
    return V.Geometry(**{"min_pixels": 8 * 32 * 32, "max_pixels": 4096 * 32 * 32, **kw})


class SmartResize(unittest.TestCase):
    def test_the_engines_own_sizes(self):
        g = real_geometry()
        for (w, h), want in {(1, 1): (96, 96), (16, 15): (96, 96), (48, 80): (96, 128), (112, 144): (128, 128),
                             (90, 90): (96, 96), (1024, 768): (1024, 768), (1920, 1080): (1920, 1088),
                             (2048, 2048): (2048, 2048), (4000, 3000): (2336, 1760), (8000, 6000): (2336, 1760),
                             (4000, 100): (4000, 96), (12345, 6789): (2752, 1504)}.items():
            self.assertEqual(V.smart_resize(h, w, g), (want[1], want[0]), (w, h))

    def test_the_budget_holds(self):
        g = real_geometry()
        for w, h in ((1, 1), (33, 33), (640, 480), (2047, 2049), (4000, 3000), (3200, 32), (300, 100), (1000, 1000)):
            rh, rw = V.smart_resize(h, w, g)
            self.assertEqual((rh % 32, rw % 32), (0, 0), (w, h))
            self.assertLessEqual(rh * rw, g.max_pixels)
            self.assertGreaterEqual(rh * rw, min(g.min_pixels, 32 * 32))

    def test_half_to_even(self):
        # a side at 1.5 and 2.5 factors rounds to the even multiple (2 and 2), as the tower's round_half_even does;
        # 0 and 0 switch the budget's ends off, as vision_smart_resize's arguments do
        free = V.Geometry(min_pixels=0, max_pixels=0)
        self.assertEqual(V.smart_resize(48, 48, free), (64, 64))     # (48 / 32 = 1.5 -> 2)
        self.assertEqual(V.smart_resize(80, 48, free), (64, 64))     # (80 / 32 = 2.5 -> 2)
        self.assertEqual(V.smart_resize(16, 15, free), (32, 32))     # (0.5 -> 0: one square at least)

    def test_refusals(self):
        with self.assertRaises(ValueError):
            V.smart_resize(1, 500, real_geometry())
        with self.assertRaises(ValueError):
            V.smart_resize(0, 64, real_geometry())


class Spans(unittest.TestCase):
    def setUp(self):
        self.g = real_geometry(image_token=568, image_start=565, image_end=566)
        self.v = V.Vision(self.g, Path(tempfile.mkdtemp()), lambda s: b"")
        self.pics = [V.Picture(96, 96, b"\0" * (3 * 96 * 96), 9), V.Picture(32, 64, b"\1" * (3 * 32 * 64), 2)]

    def test_expand_keeps_the_start_and_end(self):
        ids = [1, 2, 565, 568, 566, 3, 565, 568, 566, 4]
        out, starts = self.v.expand(ids, self.pics)
        self.assertEqual(out, [1, 2, 565] + [568] * 9 + [566, 3, 565] + [568] * 2 + [566, 4])
        self.assertEqual(starts, [3, 3 + 9 + 3])   # (the end token, 3, and the next start)

    def test_expand_refuses_a_mismatch(self):
        with self.assertRaises(ValueError):                      # (one placeholder, two pictures)
            self.v.expand([565, 568, 566], self.pics)
        with self.assertRaises(ValueError):                      # (not between the template's tokens)
            self.v.expand([1, 568, 2, 565, 568, 566], self.pics)
        with self.assertRaises(ValueError):                      # (no image_token in INFO)
            V.Vision(V.Geometry(), Path(tempfile.mkdtemp()), lambda s: b"").expand([565, 568, 566], self.pics[:1])

    def test_write_is_mmi1(self):
        # the layout the engine reads (q4_vision.cpp: the header, then per picture its start/size followed by its own
        # pixels): two pictures of different sizes, so a file with every header before every picture fails here
        path = Path(tempfile.mkdtemp()) / "p.mmi1"
        ids = [1, 565, 568, 566, 2, 565, 568, 566, 3]
        out, starts = self.v.expand(ids, self.pics)
        self.v.write(path, self.pics, starts)
        self.assertEqual(out[starts[0]:starts[0] + self.pics[0].n], [568] * 9)
        data = path.read_bytes()
        self.assertEqual(data[:4], b"MMI1")
        count, = struct.unpack_from("<i", data, 4)
        self.assertEqual(count, 2)
        at = 8
        for pic, start in zip(self.pics, starts):
            self.assertEqual(struct.unpack_from("<qii", data, at), (start, pic.width, pic.height))
            at += 16
            self.assertEqual(data[at:at + 3 * pic.width * pic.height], pic.rgb)
            at += 3 * pic.width * pic.height
        self.assertEqual(at, len(data))       # (no bytes after the last picture, as the engine asks)

    def test_count_tokens_gain(self):
        # the template writes start + one pad + end: the span is two tokens longer than the one pad, so the prompt
        # gains n - 1 (serve/server.py: sum(picture.tokens - 1))
        self.assertEqual(self.pics[0].tokens, self.pics[0].n)

    def test_geometry_from_info(self):
        g = V.Geometry.from_info({"vision_patch": 16, "vision_merge": 2, "vision_min_pixels": 8192,
                                  "vision_max_pixels": 4194304, "image_token": 100, "image_start": 99,
                                  "image_end": 101})
        self.assertEqual((g.factor, g.rows(64, 96), g.max_tokens), (32, 6, 4096 + 2))
        d = V.Geometry.from_info({})                             # (an engine that said nothing: the defaults)
        self.assertEqual((d.image_token, d.factor), (-1, 32))


class CountTokensInTheServer(unittest.TestCase):
    """POST /api/tokens (Service.count_tokens, the web app's context meter) on a Qwen4 chat with a picture: the
    picture's span is its (height / 32) x (width / 32) image tokens, as prepare() expands it, not its one marker."""

    def test_a_picture_counts_its_image_tokens(self):
        from serve.test_qwen4moe_frontend import service       # (the server's stand-in tokenizer and engine)
        svc, tok = service()
        s = tok.special_tokens
        g = real_geometry(image_token=s["<|image_pad|>"], image_start=s["<|vision_start|>"],
                          image_end=s["<|vision_end|>"])
        pic = V.Picture(96, 96, b"\0" * (3 * 96 * 96), 9)

        class OnePicture(V.Vision):
            """The tower's geometry with one picture and no Pillow: the meter only needs the span's size."""
            def __init__(self):
                super().__init__(g, Path(tempfile.mkdtemp()), lambda source: b"")

            def picture(self, source):
                return pic

        svc.vision = OnePicture()
        req = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is in it?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}]}]}
        messages, tools, kw = svc.chat_prompt(req)
        ids = svc.render_ids(messages, tools, kw)
        self.assertEqual(ids.count(g.image_token), 1)              # (the template wrote one placeholder)
        got = svc.count_tokens(req)
        self.assertEqual(got["tokens"], len(ids) + pic.n - 1)      # (its start and end tokens are already in ids)
        self.assertEqual((got["images"], got["approximate"]), (1, False))


if __name__ == "__main__":
    unittest.main()
