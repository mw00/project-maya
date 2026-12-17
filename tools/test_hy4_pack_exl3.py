"""tools/hy4/pack_exl3.py on made-up models: each expert's bytes found through the written lines, and nothing written where
something is wrong.

    python -m unittest tools.test_hy4_pack_exl3
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "hy4")]
import exl3_read as R  # noqa: E402
import pack_exl3 as P  # noqa: E402
import test_hy4_exl3_read as T  # noqa: E402

EXPS = ["t blk.%d.ffn_%s_exps.weight IQ2_XXS 0 %d 64 256 128 12" % (il, r, 64 * il) for il in (1, 2) for r in R.ROLES]
KEPT = ["t token_embd.weight Q4_K 0 0 64 256 384", "t blk.3.ffn_gate_exps.weight BF16 1 0 64 256 128 12",
        "t dfly.blk.0.ffn_gate.weight Q4_K 1 64 64 256 384"]


class PackExl3(unittest.TestCase):
    def setUp(self):
        T.Exl3Read.setUp(self)
        self.pack, self.out = self.dir / "gguf", self.dir / "new" / "pack"
        (self.pack / "tokenizer").mkdir(parents=True)
        (self.pack / "tokenizer" / "vocab.json").write_text("{}")
        (self.pack / "engram.bin").write_bytes(b"HYE1")
        (self.pack / "vram-late.txt").write_text("this PC's\n")
        (self.pack / "hy4.txt").write_text(self.geo.read_text() + "model_dir %s\n" % self.dir)
        for f in ("a.gguf", "b.gguf"):
            (self.dir / f).write_bytes(b"GGUF")
        self.tensors()

    put = T.Exl3Read.put

    def tensors(self, *lines, files=("a.gguf", "b.gguf")):
        head = ["file %d %s" % x for x in enumerate(files)]
        (self.pack / "tensors.txt").write_text("\n".join(head + (list(lines) or KEPT[:1] + EXPS + KEPT[1:])) + "\n")

    def refused(self, d, said):
        with self.assertRaises(R.PackError) as e:
            P.write_pack(self.pack, d, self.out)
        self.assertIn(said, str(e.exception))
        self.assertFalse(self.out.exists())

    def test_every_expert_is_found_through_the_lines(self):
        for bits, size in ((1.5, 3), (2, 4), (2.5, 5), (3, 6)):
            t = T.model(lambda il, role: bits)
            d = self.put(t)
            before = {f.name: (f.read_bytes(), f.stat().st_mtime_ns) for f in d.iterdir()}
            out = self.out.with_name("k%d" % size)
            P.write_pack(self.pack, d, out)
            lines = [x.split() for x in (out / "tensors.txt").read_text().splitlines()]
            files = [x[2] for x in lines if x[0] == "file"]
            self.assertEqual(files, ["a.gguf", "b.gguf", str(d / "a.safetensors"), str(d / "b.safetensors")])
            self.assertEqual([" ".join(x) for x in lines if x[0] == "t"], KEPT)     # (the MTP block's and the drafter's stay)
            xs = {int(x[1]): list(map(int, x[2:])) for x in lines if x[0] == "x"}
            es = [list(map(int, x[1:])) for x in lines if x[0] == "e"]
            self.assertEqual(sorted(x[:2] for x in es), [[il, e] for il in (1, 2) for e in range(12)])
            for il, e, f, off in es:
                k2, cb, n_in, n_out, n, *at = xs[il]
                self.assertEqual((k2, cb, n_in, n_out, len(at)), (size, 2, 256, 128, 9))
                got, covered = pathlib.Path(files[f]).read_bytes()[off:off + n], 0
                for i, a in enumerate(at):
                    name = "model.layers.%d.mlp.experts.%d.%s_proj.%s" % (il, e, ("gate", "up", "down")[i // 3],
                                                                          ("suh", "svh", "trellis")[i % 3])
                    self.assertEqual(got[a:a + len(t[name][2])], t[name][2], name)
                    covered += len(t[name][2])
                self.assertEqual(n, covered + 12)                                  # (three mul1 of 4 bytes)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["engram.bin", "hy4.txt", "sources.json", "tensors.txt", "tokenizer"])
            self.assertEqual({f.name: (f.read_bytes(), f.stat().st_mtime_ns) for f in d.iterdir()}, before)

    def test_an_expert_s_mul1_may_lie_anywhere(self):
        """The .mul1 parts have no place in the lines, but they belong to an expert's bytes: first, last or between the others."""
        t = T.model()
        for name, order in (("last", lambda n: n.endswith(".mul1")), ("first", lambda n: not n.endswith(".mul1")),
                            ("one last", lambda n: n.endswith("down_proj.mul1"))):
            with self.subTest(name):
                part = {}
                for n in t:
                    part.setdefault(n.split("_proj.")[0].rsplit(".", 1)[0] if ".experts." in n else n, []).append(n)
                d = self.put({n: t[n] for ns in part.values() for n in (sorted(ns, key=order) if len(ns) > 1 else ns)})
                out = self.out.with_name(name)
                self.assertEqual(P.write_pack(self.pack, d, out)["experts"], 24)
                lines = [x.split() for x in (out / "tensors.txt").read_text().splitlines()]
                files = [x[2] for x in lines if x[0] == "file"]
                xs = {int(x[1]): list(map(int, x[6:])) for x in lines if x[0] == "x"}
                for il, e, f, off in (map(int, x[1:]) for x in lines if x[0] == "e"):
                    n, *at = xs[il]
                    self.assertEqual(n, sum(len(t[x][2]) for x in t if x.startswith("model.layers.%d.mlp.experts.%d." % (il, e))))
                    got = pathlib.Path(files[f]).read_bytes()[off:off + n]
                    for i, a in enumerate(at):
                        x = "model.layers.%d.mlp.experts.%d.%s_proj.%s" % (il, e, R.ROLES[i // 3], ("suh", "svh", "trellis")[i % 3])
                        self.assertEqual(got[a:a + len(t[x][2])], t[x][2], x)

    def test_each_layer_may_have_its_own_bitrate(self):
        r = P.write_pack(self.pack, self.put(T.model(lambda il, role: {1: 1.5, 2: 2.5}[il])), self.out)
        self.assertEqual((r["k2"], r["experts"]), ([3, 5], 24))
        xs = [x.split() for x in (self.out / "tensors.txt").read_text().splitlines() if x.startswith("x ")]
        self.assertEqual({int(x[1]): int(x[2]) for x in xs}, {1: 3, 2: 5})
        self.assertLess(int(xs[0][6]), int(xs[1][6]))      # (an expert's bytes, each layer its own)

    def test_matrices_it_does_not_use_may_have_any_bitrate(self):
        r = P.write_pack(self.pack, self.put(T.model(dense=8)), self.out)
        self.assertEqual((r["k2"], r["experts"]), ([5], 24))
        self.assertIn("matrices at K 8", r["skipped"])
        self.out = self.out.with_name("other")
        self.refused(self.put(T.model(lambda il, role: 4, dense=8)), "its routed experts are made at K 4. Maya runs K 1.5, 2, 2.5 and 3\n")

    def test_lines_that_say_something_else_are_found(self):
        d = self.put(T.model())
        P.write_pack(self.pack, d, self.out)
        text, g = (self.out / "tensors.txt").read_text(), R.read_geometry(self.geo)
        P.check_lines(text, d, g)
        e = [x for x in text.splitlines() if x.startswith("e 1 ")]
        a, b = e[3].split(), e[7].split()
        swap = text.replace(e[3], " ".join(a[:3] + b[3:])).replace(e[7], " ".join(b[:3] + a[3:]), 1)
        for wrong, said in ((swap, "experts.3.gate_proj.suh: not where"), (text.replace(e[5] + "\n", ""), "layer 1, expert 5: no line"),
                            (text.replace("x 1 5 2 256 128 ", "x 1 5 2 256 128 1"), "bytes, the lines say 1")):
            with self.subTest(said), self.assertRaises(R.PackError) as x:
                P.check_lines(wrong, d, g)
            self.assertIn(said, str(x.exception))

    def test_refused(self):
        self.refused(self.put(T.model(lambda il, role: 2 if role == "down" else 2.5)), "the engine takes one for all three")
        t = T.model()
        n = "model.layers.1.mlp.experts.5."
        moved = {k: v for k, v in t.items() if not k.startswith(n)}
        moved.update({k: t[k] for r in ("gate", "up", "down") for k in t if k.startswith(n + r)})
        self.refused(self.put(moved), "layer 1, expert 5: its parts lie otherwise")
        del t[n + "up_proj.svh"]
        self.refused(self.put(t), n + "up_proj.svh: missing")
        d = self.put(T.model())
        self.tensors(*KEPT, *EXPS[1:])
        self.refused(d, "5 tensors of routed experts")
        self.tensors(*KEPT, *EXPS, "e 1 0 0 0")
        self.refused(d, "has EXL3 experts itself")
        self.tensors()
        self.refused(d.rename(self.dir / "a\nb"), "a line break in the path")

    def test_a_path_with_spaces(self):
        d = self.put(T.model()).rename(self.dir / "my  EXL3 files")
        P.write_pack(self.pack, d, self.out)
        got = [x.split(None, 2)[2] for x in (self.out / "tensors.txt").read_text().splitlines() if x.startswith("file ")]
        self.assertEqual([x for x in got if "EXL3" in x], [str(f) for f in sorted(d.resolve().glob("*.safetensors"))])

    def test_the_model_s_own_n_gram_tables_are_not_needed(self):
        d = self.put(T.model())
        T.write(d / "ngram_embedding.safetensors", {"model.layers.1.engram_layer.multi_head_embedding.embedding.weight": ["I8", [4], bytes(4)]})
        r = P.write_pack(self.pack, d, self.out)
        self.assertEqual([f.name for f in r["tables"]], ["ngram_embedding.safetensors"])
        self.assertNotIn("ngram_embedding", (self.out / "tensors.txt").read_text())
        said = subprocess.run([sys.executable, P.__file__, "--pack", self.pack, "--experts", d, "--out", self.dir / "o2"], capture_output=True, text=True)
        self.assertIn("ngram_embedding.safetensors (0.0 GB) is not needed", said.stdout)
        (d / "ngram_embedding.safetensors").unlink()                 # (and without the file: nothing is said, the same lines)
        self.assertEqual(P.write_pack(self.pack, d, self.dir / "o3")["tables"], [])
        self.assertEqual((self.dir / "o3" / "tensors.txt").read_bytes(), (self.out / "tensors.txt").read_bytes())

    def test_refusals_in_plain_words(self):
        t = T.model()
        self.refused(self.put({k: v for k, v in t.items() if ".experts." not in k}), "not a whole EXL3 model of Hy4-Flash, 288 of")
        self.refused(self.dir / "nowhere", "nowhere: no such folder")
        (self.pack / "hy4.txt").unlink()
        self.refused(self.put(t), "Set the model up with Maya first")

    def test_the_files_are_remembered(self):
        d = self.put(T.model())
        P.write_pack(self.pack, d, self.out)
        rec = json.loads((self.out / "sources.json").read_text())
        files = [self.dir / "a.gguf", self.dir / "b.gguf", d / "a.safetensors", d / "b.safetensors"]   # (tensors.txt's order)
        self.assertEqual(rec, {"exl3": str(d.resolve()), "files": [
            {"name": f.name, "size": f.stat().st_size, "mtime_ns": f.stat().st_mtime_ns} for f in files]})

    def test_a_gguf_file_exchanged_after_its_own_pack(self):
        d, f = self.put(T.model()), self.dir / "b.gguf"
        (self.pack / "sources.json").write_text(json.dumps({"files": [P.stamp(self.dir / x) for x in ("a.gguf", "b.gguf")]}))
        t = f.stat().st_mtime_ns
        os.utime(f, ns=(t, t + 10**9))                  # (same size, other date)
        self.refused(d, "b.gguf: changed after the pack")
        f.write_bytes(b"GGUFx")                         # (other size, same date)
        os.utime(f, ns=(t, t))
        self.refused(d, "b.gguf: changed after the pack")
        f.write_bytes(b"GGUF")
        os.utime(f, ns=(t, t))
        P.write_pack(self.pack, d, self.out)
        f.unlink()
        self.out = self.out.with_name("other")
        self.refused(d, "b.gguf: missing")

    def test_a_gguf_pack_without_a_record(self):
        d, f = self.put(T.model()), self.dir / "b.gguf"
        t = (self.pack / "tensors.txt").stat().st_mtime_ns + 120 * 10**9
        os.utime(f, ns=(t, t))                          # (written after the pack)
        self.refused(d, "b.gguf: changed after the pack")
        (self.pack / "sources.json").write_text(json.dumps({"files": [P.stamp(self.dir / "a.gguf")]}))
        self.refused(d, "b.gguf: changed after the pack")   # (a record that does not name it)
        (self.pack / "sources.json").write_text(json.dumps({"files": [P.stamp(self.dir / x) for x in ("a.gguf", "b.gguf")]}))
        P.write_pack(self.pack, d, self.out)

    def test_where_it_writes(self):
        d = self.put(T.model())
        here = sorted(d.iterdir())
        (self.dir / "link").symlink_to(d)
        for out in (d, d / "pack", self.dir / "link" / "pack"):
            with self.assertRaisesRegex(R.PackError, "where nothing is written"):
                P.write_pack(self.pack, d, out)
        self.assertEqual(sorted(d.iterdir()), here)
        self.out.mkdir(parents=True)
        with self.assertRaisesRegex(R.PackError, "there already"):
            P.write_pack(self.pack, d, self.out)

    def test_the_command(self):
        def run():
            return subprocess.run([sys.executable, str(HERE / "hy4" / "pack_exl3.py"), "--pack", str(self.pack), "--experts",
                                   str(d), "--out", str(self.out)], capture_output=True, text=True)
        d = self.put(T.model())
        p = run()
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        self.assertIn("24 experts at K 2.5", p.stdout)
        p = run()
        self.assertEqual((p.returncode, p.stdout), (1, ""))
        self.assertIn("there already", p.stderr)


if __name__ == "__main__":
    unittest.main()
