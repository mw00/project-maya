#!/usr/bin/env python3
"""maya-hy4 --parallel N: how many requests a start plans and what it says where they are fewer.  With HY4_KV_GROW=1 it falls
back to one and does not end, without room for the drafter too, and where only so many change the layout, to as many as keep
it (no GPU, no model).  tests/hy4_chats_plan_test.cpp runs the engine's own lines, cut out of src/hy4 here."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cut(name, start, end):
    """the lines of src/hy4/<name> from the one that is start, there once, through the next one that is end"""
    text = (ROOT / "src/hy4" / name).read_text(encoding="utf-8")
    if text.count("\n" + start) != 1:
        raise AssertionError(f"{name}: {text.count(chr(10) + start)} times {start!r}, not once")
    a = text.index("\n" + start) + 1
    return text[a:text.index("\n" + end, a) + 1 + len(end)]


@unittest.skipUnless(sys.platform == "linux" and shutil.which("c++"), "Linux C++ compiler required")
class ChatsPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        d = Path(cls.dir.name)
        (d / "chats_plan_rules.inc").write_text(
            cut("hy4_model.cu", "    bool grow_wanted() const {\n", "    }\n") +
            cut("hy4_chats_state.inc", "    std::string chats_plan_why_not(bool ok) const {\n", "    }\n"), encoding="utf-8")
        (d / "chats_plan_block.inc").write_text(
            cut("hy4_model.cu", "                const int asked = o.chats;\n",
                "                chats_note = chats_fit_note(asked, fit);\n"), encoding="utf-8")
        cls.exe = str(d / "plan")
        subprocess.run(["c++", "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                        *os.environ.get("MAYA_TEST_CXXFLAGS", "").split(), f"-I{d}", f"-I{ROOT / 'src/hy4'}",
                        str(ROOT / "tests/hy4_chats_plan_test.cpp"), "-o", cls.exe], check=True, timeout=300)

    def plan(self, gpus, asked, holds=8, head=8, dense=8, **env):
        """(conversations, whether the load goes on, the line before READY)"""
        clean = {k: v for k, v in os.environ.items() if not k.startswith("HY4_")}
        r = subprocess.run([self.exe, str(gpus), str(asked), str(holds), str(head), str(dense)], capture_output=True, text=True, timeout=60,
                           env={**clean, **env})
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        first, note = r.stdout.split("\n")[:2]
        n, loads = first.split()
        return int(n), loads, note

    def test_without_it_as_many_as_fit(self):
        self.assertEqual(self.plan(1, 4), (4, "loads", ""))
        self.assertEqual(self.plan(1, 4, HY4_KV_GROW="0"), (4, "loads", ""))
        self.assertEqual(self.plan(1, 8, 3)[:2], (3, "loads"))

    def test_with_it_one_gpu_answers_one_at_a_time_and_says_why(self):
        for asked, holds in ((2, 8), (8, 8), (8, 3), (4, 1)):
            with self.subTest(asked=asked, holds=holds):
                n, loads, note = self.plan(1, asked, holds, HY4_KV_GROW="1")
                self.assertEqual((n, loads), (1, "loads"))
                self.assertIn(f"NOTE --parallel {asked} falls back to 1 ", note)
                self.assertIn("HY4_KV_GROW lends the cache's room to experts", note)

    def test_where_it_does_nothing_it_changes_nothing(self):
        self.assertEqual(self.plan(2, 4, HY4_KV_GROW="1"), (4, "loads", ""))     # (two GPUs: it is off there)
        self.assertEqual(self.plan(1, 1, HY4_KV_GROW="1"), (1, "loads", ""))
        self.assertIn("it needs the layers split over two GPUs", self.plan(1, 4, HY4_KV_GROW="1", HY4_ROWS="0")[2])

    def test_without_room_for_the_drafter_one_at_a_time(self):
        """No caches for conversations that are never served: the plan knows that the drafter is not loaded."""
        for gpus in (1, 2):
            with self.subTest(gpus=gpus):
                n, loads, note = self.plan(gpus, 4, 0)
                self.assertEqual((n, loads), (1, "loads"))
                self.assertIn("NOTE --parallel 4 falls back to 1 ", note)
                self.assertIn("it needs the DFly2 drafter", note)

    def test_fewer_where_so_many_move_the_head(self):
        """Two unequal GPUs: the head leaves the second one above two conversations, so two run."""
        for asked, head, n in ((4, 8, 4), (4, 2, 2), (8, 3, 3), (4, 1, 1), (4, 0, 1)):
            with self.subTest(asked=asked, head=head):
                got, loads, note = self.plan(2, asked, head=head)
                self.assertEqual((got, loads), (n, "loads"))
                if n < asked:
                    self.assertIn(f"NOTE --parallel {asked} falls back to {n} ", note)
                    self.assertIn("it needs the output head on the second GPU", note)

    def test_fewer_where_so_many_shorten_the_dense_span(self):
        """A long prompt would be summed in another order than without --parallel: as many run as keep the span."""
        for gpus, asked, dense, n in ((1, 4, 8, 4), (1, 4, 2, 2), (2, 8, 3, 3), (2, 4, 1, 1)):
            with self.subTest(gpus=gpus, asked=asked, dense=dense):
                got, loads, note = self.plan(gpus, asked, dense=dense)
                self.assertEqual((got, loads), (n, "loads"))
                if n < asked:
                    self.assertIn(f"NOTE --parallel {asked} falls back to {n} ", note)
                    self.assertIn(f"with the caches of {asked} conversations long prompts would be read on a shorter dense span", note)


if __name__ == "__main__":
    unittest.main()
