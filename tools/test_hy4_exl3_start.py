"""maya.sh --experts FOLDER: Hy4-Flash started with an EXL3 model's routed experts, on made-up models in a throwaway
folder; no GPU, no engine, no network.

    python -m unittest tools.test_hy4_exl3_start
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import unittest
from unittest.mock import patch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE), str(HERE / "hy4")]
import maya  # noqa: E402
import maya_quants as Q  # noqa: E402
import test_hy4_exl3_read as T  # noqa: E402
import test_hy4_pack_exl3 as TP  # noqa: E402


class Refused(Exception):
    pass


def fail(what, hint=None):
    raise Refused(f"{what} | {hint or ''}")


class Exl3Start(unittest.TestCase):
    tensors, put = TP.PackExl3.tensors, T.Exl3Read.put

    def setUp(self):
        TP.PackExl3.setUp(self)
        self.pack.rename(self.dir / "maya-hy4")
        self.pack, self.root = self.dir / "maya-hy4", self.dir / "root"
        (self.root / "tools").mkdir(parents=True)
        (self.root / "tools" / "hy4").symlink_to(HERE / "hy4")
        maya.stamp_pack(self.pack, [self.dir / "a.gguf", self.dir / "b.gguf"])
        self.base = self.root / "maya-hy4-flash-maya-s.json"
        self.base.write_text(json.dumps({
            "exe": sys.executable, "tokenizer": str(self.pack / "tokenizer"), "model_name": "hy4-flash", "port": 8123,
            "args": ["--pack", str(self.pack), "--tp", "2", "--max-context", "65536", "--pin-experts", "--vram-experts", "0.5", "--dfly2"],
            "env": {"HY4_FETCH": "auto", "HY4_LANE_RESERVE": "0"}, "log": "old.log",
            "installer": {"family": "hy4", "hy4_quant": "maya-s", "models_dir": str(self.dir)}}))
        for p in (patch.object(maya, "ROOT", self.root), patch.object(maya, "fail", fail), patch.object(maya, "say"), patch.object(maya, "ok")):
            p.start()
            self.addCleanup(p.stop)

    def start(self, *argv) -> list:
        """main() up to the start: the config it would start."""
        with patch.object(maya, "start", side_effect=lambda p, a: started.append(p) or 0), \
                patch.dict(os.environ, {"MAYA_SH": "1"}), patch.object(sys, "argv", ["maya.py", *map(str, argv)]):
            started: list = []
            maya.main()
            return started

    def test_one_command_then_the_usual_start(self):
        d, was = self.put(T.model()), self.base.read_bytes()
        cfg_path, = self.start("--experts", d)
        cfg, out = json.loads(cfg_path.read_text()), self.dir / f"maya-hy4-exl3-{maya.hy4_exl3_name(self.dir, d)}"
        self.assertEqual(cfg_path.parent, self.root)
        self.assertEqual(cfg["args"], ["--pack", str(out), "--max-context", "65536", "--dfly2"])
        self.assertEqual((cfg["tokenizer"], cfg["port"], cfg["installer"]["exl3"]), (str(out / "tokenizer"), 8123, str(d)))
        self.assertEqual(list(cfg["env"].values()), ["0"])                      # (the GPU fetch is not taken over)
        self.assertTrue((out / "tokenizer" / "vocab.json").exists())
        self.assertFalse(out.with_name(out.name + ".new").exists())
        self.assertIsNone(maya.hy4_exl3_why_not(out))
        self.assertIn("experts EXL3 " + d.name, Q.config_label(cfg))
        self.assertEqual(self.base.read_bytes(), was)                           # (Maya-S starts as before)

        # later: the user's changes and what the engine learned stay, and a new file of the model is taken in
        cfg["args"] += ["--parallel", "2"]
        cfg_path.write_text(json.dumps(cfg))
        (out / "expert-hot.bin").write_bytes(b"learned")
        f = d / "a.safetensors"
        os.utime(f, ns=(1, 1))
        self.assertIn("a.safetensors changed after", maya.hy4_exl3_why_not(out)[0])
        self.assertIn(f'--experts "{d}"', maya.hy4_exl3_why_not(out)[1])
        self.assertEqual(self.start("--experts", d), [cfg_path])
        self.assertIsNone(maya.hy4_exl3_why_not(out))
        self.assertEqual(json.loads(cfg_path.read_text())["args"][-2:], ["--parallel", "2"])
        self.assertEqual((out / "expert-hot.bin").read_bytes(), b"learned")

    def test_two_models_whose_folders_have_one_name(self):
        a, b = self.dir / "k25" / "out", self.dir / "k3" / "out"
        for to, bits in ((a, 2.5), (b, 3)):
            to.parent.mkdir()
            self.put(T.model(lambda il, role: bits)).rename(to)
        one, two, again = (self.start("--experts", x)[0].name for x in (a, b, a))
        self.assertEqual(self.start("--experts", a, "--no-start"), [])
        self.assertEqual((one, two, again), ("maya-hy4-flash-exl3-out.json", "maya-hy4-flash-exl3-k3-out.json", one))

    def test_refused_and_nothing_written(self):
        good = self.put(T.model())
        empty = self.dir / "empty"
        empty.mkdir()
        def here():
            return sorted(p.name for p in [*self.root.iterdir(), *self.dir.glob("maya-hy4*")])
        before = here()
        with self.assertRaisesRegex(Refused, "no EXL3 model there"):
            self.start("--experts", empty)
        k4 = good.rename(self.dir / "good") and self.put(T.model(lambda il, role: 4))
        with self.assertRaisesRegex(Refused, "cannot be used"):
            self.start("--experts", k4)
        cfg = json.loads(self.base.read_text())
        self.base.write_text(json.dumps({**cfg, "backend": "hip"}))
        with self.assertRaisesRegex(Refused, "NVIDIA GPUs only"):
            self.start("--experts", self.dir / "good")
        self.assertEqual(here(), before)
        self.base.unlink()
        with self.assertRaisesRegex(Refused, "set up first.*--setup --model"):
            self.start("--experts", self.dir / "good")
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            self.start("--experts", self.dir / "good", "--setup")


if __name__ == "__main__":
    unittest.main()
