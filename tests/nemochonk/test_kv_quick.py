"""Synthetic serving protocol checks. No engine, model or GPU required."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "nemochonk"))
import kv_quick as quick
from kv_quick import kv


class TestQuick(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.rows = [[i] * 8192 for i in range(4)]
        self.p = kv.Profile(4, 3)
        self.a = SimpleNamespace(engine=root / "engine", control=root, prompts=root / "prompts.ids",
                                 out=root / "run", repeats=2, include_8k=True, streaming="off",
                                 drafting="auto", select=[self.p.name], timeout=60)
        self.a.prompts.write_text("\n".join(" ".join(map(str, row)) for row in self.rows))
        self.a.engine.touch()
        (root / "manifest.json").touch()
        control = patch.object(kv, "control_args", return_value=({}, []))
        control.start()
        self.addCleanup(control.stop)
        execute = patch.object(kv, "execute", side_effect=self.fake)
        self.execute = execute.start()
        self.addCleanup(execute.stop)
        self.change = lambda line: line
        self.split = 4

    def fake(self, cmd, work, requests, timeout):
        p = kv.Q8 if work.name == "q8" else self.p
        self.assertEqual(cmd[-len(p.flags()):], p.flags())
        draft = int(cmd[cmd.index("--drafting") + 1] == "auto")
        (work / "stdout").write_text(f"INFO kv={p.identity} backend=cuda mtp={draft} lookup={draft} ablate_default=0")
        split = 4 if p == kv.Q8 else self.split
        (work / "stderr").write_text("\n".join(
            f"nemochonk: KV_ALLOC dev={i} tp_n=1 trunk={n} mtp={i*draft} ctx=32768 resident=32768 "
            f"idx_host=0 k=3 v=2 index=1 fp16=2 mtp_kv={i*draft} gpu={6+i*draft} host=2"
            for i, n in enumerate((split, 8-split))))
        answers = []
        for ids, output in requests:
            line = f"DONE {output} {len(ids)} 500 250 length {draft} {2*draft} 0"
            answers.append(kv.answer(self.change(line), len(ids), output))
        return dict(answers=answers)

    def test_matched(self):
        quick.run(self.a)
        first, second = self.execute.call_args_list
        requests = first.args[2]
        self.assertEqual(requests, second.args[2])
        self.assertEqual([(len(ids), n) for ids, n in requests], [(512, 32)] + [(4096, 64), (8192, 128)] * 2)
        results = kv.read(self.a.out / "quick.json")
        self.assertEqual(list(results), ["q8", self.p.name])
        for row in results.values():
            self.assertEqual(row["cache"], 17)
            self.assertEqual(row["timings"]["4096"], dict(repeats=2, pp=8192, tg=256, accepted=2, offered=4))
            self.assertEqual(row["timings"]["8192"]["tg"], 512)
        with self.assertRaises(FileExistsError):
            quick.run(self.a)

    def test_no_draft(self):
        self.a.drafting = "off"
        self.a.include_8k = False
        quick.run(self.a)
        row = kv.read(self.a.out / "quick.json")["q8"]
        self.assertEqual(row["cache"], 16)
        self.assertEqual(row["timings"], {"4096": dict(repeats=2, pp=8192, tg=256, accepted=0, offered=0)})

    def test_selection(self):
        self.assertEqual(quick.profiles(["k4v4-p0-i16", "k6v6-p1024-i16"]),
                         [kv.Q8, kv.Profile(4, 4), kv.Profile(6, 6, 1024)])
        self.assertEqual(quick.profiles(["q8-p1024", "k4v4-p1024-i8", "k6v6-p0-i8"]),
                         [kv.Q8, kv.Profile(tail=1024), kv.Profile(4, 4, 1024, 8), kv.Profile(6, 6, 0, 8)])

    def test_invalid_inputs(self):
        for names in ([], ["q8"], ["unknown"], [self.p.name] * 2):
            with self.assertRaises(ValueError):
                quick.profiles(names)
        for rows, repeats in ((self.rows, 1), (self.rows, 3), (self.rows[:1] * 4, 2)):
            with self.assertRaises(ValueError):
                quick.workload(rows, repeats, True)

    def test_invalid_done(self):
        for suffix in ("length 1 2 1", "stop 1 2 0", "length 1", "length 3 2 0"):
            self.a.out = self.a.control / suffix
            self.change = lambda line: line.replace("length 1 2 0", suffix)
            with self.assertRaises(ValueError):
                quick.run(self.a)
            self.assertFalse((self.a.out / "quick.json").exists())

    def test_mismatched_placement(self):
        self.split = 3
        with self.assertRaisesRegex(ValueError, "unmatched placement"):
            quick.run(self.a)
        self.assertFalse((self.a.out / "quick.json").exists())


if __name__ == "__main__":
    unittest.main()
