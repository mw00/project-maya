"""maya.sh --experts FOLDER: Hy4-Flash started with an EXL3 model's routed experts, on made-up models in a throwaway
folder; no GPU, no engine, no network.

    python -m unittest tools.test_hy4_exl3_start
"""
from __future__ import annotations

import io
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
from serve import models as M  # noqa: E402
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
        cfg, out = json.loads(cfg_path.read_text()), self.root / "data" / "exl3" / f"maya-hy4-exl3-{d.name}"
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

        packs = [json.loads((self.root / x).read_text())["args"][1] for x in (one, two)]
        self.assertEqual([maya.pack_exl3_folder(pathlib.Path(x)) for x in packs], [str(a), str(b)])   # (side by side)

    def test_the_model_folders_are_only_read(self):
        d = self.put(T.model())
        def there():
            return sorted((str(p), p.stat().st_mtime_ns) for x in (self.dir, self.pack, d) for p in [x, *x.iterdir()] if p != self.root)
        for x in (self.pack, d, self.dir):
            x.chmod(0o555)
            self.addCleanup(x.chmod, 0o755)
        was = there()
        cfg_path, = self.start("--experts", d)
        self.assertEqual(there(), was)
        pack = pathlib.Path(json.loads(cfg_path.read_text())["args"][1])
        self.assertIsNone(maya.hy4_exl3_why_not(pack))
        self.assertEqual(M.folder_size(pack), sum((self.dir / f).stat().st_size for f in ("a.gguf", "b.gguf")) +
                         sum(f.stat().st_size for f in d.glob("*.safetensors")))          # (not the index's own few MB)

    def test_an_index_from_before_beside_the_gguf_pack(self):
        """It is left alone and its config goes on starting; --experts again: the index in data/exl3, the user's changes
        kept, the old place told."""
        d = self.put(T.model())
        cfg_path, = self.start("--experts", d)
        new = self.root / "data" / "exl3" / f"maya-hy4-exl3-{d.name}"
        old = self.dir / new.name
        new.rename(old)
        cfg = json.loads(cfg_path.read_text())
        maya.set_arg(cfg["args"], "--pack", old)
        cfg["args"] += ["--parallel", "2"]
        cfg_path.write_text(json.dumps(cfg))
        self.assertIsNone(maya.hy4_exl3_why_not(old))
        was = sorted((f.name, f.read_bytes()) for f in old.iterdir() if f.is_file())
        with patch.object(maya, "ok") as told:
            self.assertEqual(self.start("--experts", d), [cfg_path])
        self.assertIn(str(old), " ".join(str(c) for c in told.call_args_list))
        args = json.loads(cfg_path.read_text())["args"]
        self.assertEqual((args[1], args[-2:]), (str(new), ["--parallel", "2"]))
        self.assertEqual(sorted((f.name, f.read_bytes()) for f in old.iterdir() if f.is_file()), was)

    def test_a_config_from_before_keeps_its_name(self):
        d = self.put(T.model())
        before = self.root / f"maya-hy4-flash-exl3-{d.name}.json"
        before.write_text(json.dumps({"args": [], "installer": {"family": "hy4", "exl3": "/elsewhere/" + d.name}}))
        was = before.read_bytes()
        cfg_path, = self.start("--experts", d)
        self.assertNotEqual(cfg_path, before)
        self.assertEqual(before.read_bytes(), was)

    def test_the_speed_test(self):
        """--bench with --experts is refused (it would measure another config), and the result line names the experts."""
        d = self.put(T.model(lambda il, role: 2 if il == 1 else 2.5))
        before = sorted(p.name for p in self.root.iterdir())
        with self.assertRaises(SystemExit), patch("sys.stderr", new_callable=io.StringIO) as err, patch.object(maya, "bench") as bench:
            self.start("--bench", "--experts", d)
        bench.assert_not_called()
        self.assertIn("first --experts FOLDER --no-start, then --bench --config", " ".join(err.getvalue().split()))
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), before)
        cfg = json.loads(self.start("--experts", d)[0].read_text())
        self.assertEqual(maya.bench_model_name(cfg), f"hy4-flash Maya-S with EXL3 experts {d.name}, K 2 and 2.5")
        maya.set_arg(cfg["args"], "--pack", self.dir / "gone")
        self.assertEqual(maya.bench_model_name(cfg), f"hy4-flash Maya-S with EXL3 experts {d.name}")
        self.assertNotIn("EXL3", maya.bench_model_name(json.loads(self.base.read_text())))
        with patch.object(maya, "bench", return_value=0) as bench:                  # (the two commands it names)
            self.start("--bench", "--config", self.start("--experts", d)[0])
        bench.assert_called_once()

    def test_refused_and_nothing_written(self):
        good = self.put(T.model())
        empty = self.dir / "empty"
        empty.mkdir()
        def here():
            return sorted(p.name for p in [*self.root.glob("maya-*"), *self.root.glob("data/exl3/*"), *self.dir.glob("maya-hy4*")])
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
