"""serve/glimmer_vision.py + serve/models.py: Muse Glimmer's pictures (grid, spans, MMI1) and its Images setting."""
import io
import struct
import tempfile
import unittest
from pathlib import Path

from serve import glimmer_vision as gv
from serve import models


class GlimmerVision(unittest.TestCase):
    def test_grid_is_mtmd_muse_glimmer_grid(self):
        g = gv.Geometry()
        self.assertEqual((g.patch, g.merge, g.max_tokens), (14, 2, 4096))
        # 64 x 48: 2.29 x 1.71 cells -> the nearest aspect (0.75) is 3 x 2 cells (6 image tokens; 84 x 56 px)
        self.assertEqual(gv.grid_size(64, 48, g), (3, 2))
        self.assertEqual(gv.grid_size(28, 28, g), (1, 1))
        self.assertEqual(gv.grid_size(8, 8, g), (1, 1))
        # a 448 x 336 (4:3): 192 cells
        npw, nph = gv.grid_size(448, 336, g)
        self.assertEqual(npw * nph, 192)
        self.assertAlmostEqual(nph / npw, 0.75, places=2)
        # the cap: a 4000 x 3000 picture -> at most 4096 cells, aspect kept
        npw, nph = gv.grid_size(4000, 3000, g)
        self.assertLessEqual(npw * nph, 4096)
        self.assertGreater(npw * nph, 4000)
        self.assertAlmostEqual(nph / npw, 0.75, places=2)

    def test_span_is_image_start_patches_image_end(self):
        g = gv.Geometry()
        pic = gv.Picture(84, 56, bytes(84 * 56 * 3), 6)
        v = gv.Vision(g, Path(tempfile.mkdtemp(prefix="glimmer-vision-test-")), lambda src: b"")
        ids = [1, 2, g.image_token, 3, g.image_token, 4]
        out, starts = v.expand(ids, [pic, pic])
        self.assertEqual(out, [1, 2, g.image_start] + [g.image_token] * 6 + [g.image_end, 3, g.image_start,
                         ] + [g.image_token] * 6 + [g.image_end, 4])
        self.assertEqual(starts, [3, 12])                 # the first image token of each span
        with self.assertRaises(ValueError):               # a placeholder count that does not match the pictures
            v.expand(ids, [pic])

    def test_mmi1_file(self):
        g = gv.Geometry()
        pic = gv.Picture(84, 56, bytes(range(256)) * 3 + bytes(84 * 56 * 3 - 768), 6)
        v = gv.Vision(g, Path(tempfile.mkdtemp(prefix="glimmer-vision-test-")), lambda src: b"")
        path = v.write(v.dir / "req-test.dsi", [pic], [3])
        data = Path(path).read_bytes()
        magic, count = struct.unpack_from("<4si", data, 0)
        self.assertEqual((magic, count), (b"MMI1", 1))
        start, w, h = struct.unpack_from("<qii", data, 8)
        self.assertEqual((start, w, h), (3, 84, 56))
        self.assertEqual(data[24:], pic.rgb)

    def test_prepare_resizes_to_the_grid(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is not installed")
        g = gv.Geometry()
        buf = io.BytesIO()
        Image.new("RGB", (64, 48), (200, 100, 50)).save(buf, format="PNG")
        pic = gv.prepare(buf.getvalue(), g)
        self.assertEqual((pic.width, pic.height, pic.n), (84, 56, 6))
        self.assertEqual(len(pic.rgb), 84 * 56 * 3)

    def test_geometry_from_info(self):
        g = gv.Geometry.from_info({"vision_patch": 14, "vision_merge": 2, "vision_max_pixels": 3211264,
                                   "image_token": 200092, "image_start": 200080, "image_end": 200081})
        self.assertEqual((g.patch, g.merge, g.max_tokens), (14, 2, 4096))
        self.assertEqual((g.image_start, g.image_end, g.image_token), (200080, 200081, 200092))
        self.assertEqual(gv.Geometry.from_info({}), gv.Geometry())

    def test_models_images_setting_for_glimmer(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d)
            model = pack / "model.gguf"
            mmproj = pack / "mmproj-Muse-Glimmer-F16.gguf"
            model.write_bytes(b"")
            mmproj.write_bytes(b"")
            cfg = {"family": "glimmer", "exe": "maya-glimmer.exe", "model_name": "muse-glimmer-1.5-30b",
                   "args": ["--serve", "--model", str(model), "--draft", str(pack / "draft.gguf")],
                   "tokenizer": str(pack), "gpu": [0, 1]}
            self.assertEqual(models.family(cfg), "glimmer")
            self.assertFalse(models.glimmer_pictures(cfg))
            self.assertTrue(models.glimmer_has_mmproj(cfg))          # found beside the model
            self.assertEqual(models.glimmer_mmproj_file(cfg), str(mmproj))
            self.assertTrue(models.choices(cfg)["images"])
            cfg_on = {"family": "glimmer", "exe": "maya-glimmer.exe", "model_name": "muse-glimmer-1.5-30b",
                      "args": ["--serve", "--model", str(model), "--mmproj", str(mmproj)],
                      "tokenizer": str(pack), "gpu": [0, 1]}
            self.assertTrue(models.glimmer_pictures(cfg_on))
            self.assertTrue(models.settings_of(cfg_on)["images"])


if __name__ == "__main__":
    unittest.main()
