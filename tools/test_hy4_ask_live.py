#!/usr/bin/env python3
"""maya-hy4 --parallel N: a request that comes as the last answer ends is read, and the run ends (no GPU, no model).

tests/hy4_ask_live_test.cpp plays the two stages with the engine's own lines, cut out of src/hy4 here: rows_stage, rd_turn
and rd_run_end.  Built twice: as the lines are (no run may hang), and with the read counted only after the serving side was
asked for it (the reads given after the last answer's end have to hang, else the test proves nothing)."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUDA = "#pragma once\ntypedef struct CUevent_st* cudaEvent_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
COUNT = "            ++runner.live;   // (ask's own:"
GIVEN_BACK = "            if (!taken) --runner.live;\n"


def cut(name, start, end="    }\n"):
    """the lines from the one that begins with start, there once, up to end (a line of its own), end too"""
    text = (ROOT / "src/hy4" / name).read_text(encoding="utf-8")
    if text.count("\n    " + start) != 1:
        raise AssertionError(f"{name}: {text.count(chr(10) + '    ' + start)} times {start!r}, not once")
    a = text.index("\n    " + start) + 1
    return text[a:text.index("\n" + end, a) + 1 + len(end)] if end else text[a:text.index("\n", a) + 1]


@unittest.skipUnless(sys.platform == "linux" and shutil.which("c++"), "Linux C++ compiler required")
class AskLive(unittest.TestCase):
    def build_and_run(self, repaired):
        turn = cut("hy4_model.cu", "bool rd_turn(int stage, std::unique_lock<std::mutex>& lk) {")
        self.assertEqual((turn.count(COUNT), turn.count(GIVEN_BACK)), (1, 1), "rd_turn counts itself before it asks")
        if not repaired:
            a = turn.index(COUNT)
            turn = turn[:a] + turn[turn.index("\n", a) + 1:]
            turn = turn.replace(GIVEN_BACK, "            if (taken) ++runner.live;\n")
        lines = "".join((
            cut("hy4_model.cu", "bool rd_wake(int stage) const {"), cut("hy4_model.cu", "bool rd_line() const {"),
            cut("hy4_model.cu", "bool rd_parked() const", None), cut("hy4_model.cu", "bool rd_place_free(int place) const {"),
            turn, cut("hy4_model.cu", "void rd_run_end() {"), cut("hy4_rows_run.inc", "bool rows_held0(int stage) const", None),
            cut("hy4_rows_run.inc", "void rows_stage(int stage, std::vector<ChatJob>& jobs) {")))
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "ask_live.inc").write_text(lines, encoding="utf-8")
            (Path(d) / "cuda_runtime.h").write_text(CUDA, encoding="utf-8")
            exe = Path(d) / "ask_live"
            subprocess.run(["c++", "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-pthread",
                            *os.environ.get("MAYA_TEST_CXXFLAGS", "").split(), *([] if repaired else ["-DASK_LIVE_HANGS"]),
                            f"-I{d}", f"-I{ROOT / 'src/hy4'}", str(ROOT / "tests/hy4_ask_live_test.cpp"), "-o", str(exe)],
                           check=True, timeout=300)
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=200)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr[-3000:])
        return r.stdout

    def test_a_request_asked_for_as_the_last_answer_ends(self):
        self.assertIn(" 144 runs, 0 hang, 0 not as they should: OK", self.build_and_run(True))

    def test_it_hangs_with_the_read_counted_after_the_question(self):
        self.assertIn(" 144 runs, 4 hang, 0 not as they should: OK", self.build_and_run(False))


if __name__ == "__main__":
    unittest.main()
