#!/usr/bin/env python3
"""maya-hy4 --parallel N: a prompt read between answers that is stopped ends, and the answers go on (no GPU, no model).

tests/hy4_read_stop_test.cpp plays the two stages with the engine's own lines, cut out of src/hy4/hy4_model.cu here: the
thread of the Engram lookups, the handshakes it waits on, and what rd_turn does after each half of a chunk - that it
tells how far the read is after every chunk but the last, too.  Built twice:
as the lines are (no read may hang), and without the line that tells that thread of the STOP (the reads with three chunks
or more left have to hang, else the test proves nothing)."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "src/hy4/hy4_model.cu"
REPAIR = "if (n0 < 0) pp_post(pp.stop_at, rd.it.stop_at);\n"


def cut(text, start, end):
    """the lines from the one that begins with start up to end (a line of its own), both there once from start on"""
    if text.count("\n" + start) != 1:
        raise AssertionError(f"{MODEL.name}: {text.count(chr(10) + start)} times {start!r}, not once")
    a = text.index("\n" + start) + 1
    return text[a:text.index("\n" + end, a) + 1]


def function(text, start):
    return cut(text, "    " + start, "    }\n") + "    }\n"


@unittest.skipUnless(sys.platform == "linux" and shutil.which("c++"), "Linux C++ compiler required")
class ReadStop(unittest.TestCase):
    def build_and_run(self, repaired):
        text = MODEL.read_text(encoding="utf-8")
        waits = "".join(function(text, f) for f in (
            "bool pp_wait(const int& c, int k) {", "void pp_post(int& c, int k) {",
            "void eg_pipe_begin(std::vector<EgJob> jobs, bool pipelined) {",
            "bool eg_pipe_wait(int set, int64_t q, int e) {", "void eg_pipe_end() {"))
        turn = cut(text, "        if (ok && stage == 0) {\n            int to1, n0;\n", "        if (last) {")
        self.assertEqual(turn.count(REPAIR), 1, "rd_turn tells the lookups' thread of a STOP")
        if not repaired:
            turn = turn.replace(REPAIR, "")
        told = cut(text, "        if (ok && stage == 1 && !alone1 && runner.join->told)", "        bool last = false;\n")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "read_stop_told.inc").write_text(told, encoding="utf-8")
            (Path(d) / "read_stop_waits.inc").write_text(waits, encoding="utf-8")
            (Path(d) / "read_stop_turn.inc").write_text(turn, encoding="utf-8")
            exe = Path(d) / "read_stop"
            subprocess.run(["c++", "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-pthread",
                            *os.environ.get("MAYA_TEST_CXXFLAGS", "").split(), *([] if repaired else ["-DREAD_STOP_HANGS"]),
                            f"-I{d}", f"-I{ROOT / 'src/hy4'}", str(ROOT / "tests/hy4_read_stop_test.cpp"), "-o", str(exe)],
                           check=True, timeout=300)
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=200)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout

    def test_a_stopped_read_ends(self):
        self.assertIn(" 360 reads, 0 hang, 0 not as they should: OK", self.build_and_run(True))

    def test_it_hangs_without_the_repair(self):
        self.assertIn(" 360 reads, 180 hang, 0 not as they should: OK", self.build_and_run(False))


if __name__ == "__main__":
    unittest.main()
