"""serve/hy4_link.py: a Hy4-Flash config without "mixed_gpus" starts unchanged; with it, its own card leads and the
HIP build of maya-hy4 helps on the AMD GPU beside it (HY4_LINK_EXE)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import hy4_link as HL

HALO = {"index": 0, "name": "AMD Radeon 8060S", "vram_gb": 1.0, "arch": "gfx1151", "vendor": "amd"}
XTX = {"index": 1, "name": "RX 7900 XTX", "vram_gb": 24.0, "arch": "gfx1100", "vendor": "amd"}
R9700 = {"index": 2, "name": "AI PRO R9700", "vram_gb": 32.0, "arch": "gfx1201", "vendor": "amd"}


def builds(root: Path, hip: bool = True) -> Path:
    """build/maya-hy4 (the card's own build) and, with hip, build-hip/maya-hy4 with its record; the card's program."""
    (root / "build").mkdir(parents=True, exist_ok=True)
    (root / "build" / "maya-hy4").write_text("")
    if hip:
        (root / "build-hip").mkdir(exist_ok=True)
        (root / "build-hip" / "maya-hy4").write_text("")
        (root / "build-hip" / "MAYA-BUILD.json").write_text(json.dumps({"backend": "hip", "lib_dirs": ["/rocm/lib"]}))
    return root / "build" / "maya-hy4"


def config(exe: Path, **kw) -> dict:
    return {"exe": str(exe), "gpu": [0], "args": ["--pack", "/m/maya-hy4", "--max-context", "32768", "--mtp"],
            "lib_dirs": ["/cuda/lib"], **kw}


class Hy4LinkTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.exe = builds(self.root)
        for ctx in (mock.patch.object(HL, "linux", return_value=True),
                    mock.patch.object(HL, "amd_gpus", return_value=[HALO])):
            ctx.start()
            self.addCleanup(ctx.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_key_and_off_start_unchanged(self):
        for kw in ({}, {"mixed_gpus": False}, {"mixed_gpus": None}):
            c = config(self.exe, **kw)
            before = json.dumps(c, sort_keys=True)
            with mock.patch.object(HL, "amd_gpus", side_effect=AssertionError("no key: no GPU is looked for")):
                out, line = HL.at_start(c)
            self.assertIs(out, c)
            self.assertEqual(json.dumps(out, sort_keys=True), before)
            self.assertEqual(line, "")

    def test_on_names_the_helper_its_gpu_and_its_libraries(self):
        c = config(self.exe, mixed_gpus=True)
        before = json.dumps(c, sort_keys=True)
        out, line = HL.at_start(c)
        self.assertEqual(json.dumps(c, sort_keys=True), before)          # (the config itself is not touched)
        self.assertEqual(out["env"]["HY4_LINK_EXE"], str(self.root.resolve() / "build-hip" / "maya-hy4"))
        self.assertEqual(out["env"]["HY4_LINK_DEVICE"], "0")
        self.assertEqual(out["env"]["HY4_LINK_LIBS"], "/rocm/lib")
        self.assertEqual(out["exe"], c["exe"])                           # (the card's own build leads)
        self.assertEqual(out["gpu"], [0])
        self.assertEqual(out["lib_dirs"], ["/cuda/lib"])                 # (the lead's own search path as it was)
        self.assertEqual(out["args"], c["args"])
        self.assertTrue(out["mixed_gpus_active"])
        self.assertIn("both GPUs ON", line)
        self.assertIn("AMD Radeon 8060S", line)

    def test_the_configs_own_settings_win(self):
        c = config(self.exe, mixed_gpus=True, mixed_exe=str(self.root / "other" / "maya-hy4"),
                   env={"HY4_LINK_LIBS": "/my/rocm/lib", "HY4_HOT": "0"})
        (self.root / "other").mkdir()
        (self.root / "other" / "maya-hy4").write_text("")
        out, _ = HL.at_start(c)
        self.assertEqual(out["env"]["HY4_LINK_EXE"], str(self.root / "other" / "maya-hy4"))
        self.assertEqual(out["env"]["HY4_LINK_LIBS"], "/my/rocm/lib")
        self.assertEqual(out["env"]["HY4_HOT"], "0")

    def test_which_gpu_helps(self):
        c = config(self.exe)
        self.assertEqual(HL.helper_gpu(c, [XTX, HALO]), HALO)             # a unified-memory GPU before a card
        self.assertEqual(HL.helper_gpu(c, [XTX, R9700]), R9700)           # of two cards, the one with more VRAM
        self.assertEqual(HL.helper_gpu(dict(c, mixed_gpu=1), [HALO, XTX]), XTX)   # the config's own choice
        self.assertIsNone(HL.helper_gpu(dict(c, mixed_gpu=5), [HALO, XTX]))
        self.assertIsNone(HL.helper_gpu(c, []))
        # an AMD card leads (a HIP config): it is not its own helper
        hip = dict(c, backend="hip", gpu=[1])
        self.assertEqual(HL.helper_gpu(hip, [HALO, XTX]), HALO)
        self.assertIsNone(HL.helper_gpu(hip, [XTX]))
        # ... and its own program is the helper's where no other is named
        exe = self.root / "build-hip" / "maya-hy4"
        self.assertEqual(HL.helper_exe(dict(hip, exe=str(exe))), exe.resolve())

    def test_falls_back_to_the_card_alone_and_says_why(self):
        c = config(self.exe, mixed_gpus=True)
        with mock.patch.object(HL, "amd_gpus", return_value=[]):
            out, line = HL.at_start(c)
        self.assertIs(out, c)
        self.assertIn("no AMD GPU beside the card", line)
        self.assertIn("on its card alone", line)
        (self.root / "build-hip" / "maya-hy4").unlink()
        out, line = HL.at_start(c)
        self.assertIs(out, c)
        self.assertIn("no AMD build of maya-hy4", line)
        self.exe = builds(self.root)
        out, line = HL.at_start(dict(c, gpu=[0, 1]))
        self.assertNotIn("env", out)
        self.assertIn("one card leads", line)
        with mock.patch.object(HL, "linux", return_value=False):
            out, line = HL.at_start(c)
        self.assertIs(out, c)
        self.assertIn("Linux only", line)

    def test_other_models_are_not_touched(self):
        glm = {"exe": str(self.root / "build" / "maya"), "backend": "hip", "gpu": [0], "mixed_gpus": True,
               "args": ["--glm-pack", "/m/pack"]}
        ds4 = {"exe": str(self.root / "build" / "maya-ds4"), "gpu": [0], "mixed_gpus": True, "args": ["--pack", "/m/p"]}
        for c in (glm, ds4):
            self.assertFalse(HL.is_hy4(c))
            out, line = HL.at_start(c)
            self.assertIs(out, c)
            self.assertEqual(line, "")
            self.assertEqual(HL.why_not(c), "a Hy4-Flash config only")
        self.assertTrue(HL.is_hy4(config(self.exe)))
        self.assertTrue(HL.is_hy4(dict(config(self.exe), exe="C:/maya/build/maya-hy4.exe")))

    def test_a_helper_build_without_a_record_names_no_libraries(self):
        (self.root / "build-hip" / "MAYA-BUILD.json").unlink()
        out, _ = HL.at_start(config(self.exe, mixed_gpus=True))
        self.assertNotIn("HY4_LINK_LIBS", out["env"])
        self.assertIn("HY4_LINK_EXE", out["env"])


if __name__ == "__main__":
    unittest.main()
