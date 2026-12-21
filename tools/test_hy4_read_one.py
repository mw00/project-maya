#!/usr/bin/env python3
"""maya-hy4 --parallel N: a prompt read between answers on one GPU tells how far it is, and on one and two GPUs its restore
points are found later (no GPU, no model).  tests/hy4_read_one_test.cpp and tests/hy4_read_pics_test.cpp run the engine's own
lines, cut out of src/hy4/hy4_model.cu here."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.test_hy4_read_stop import MODEL, cut, function  # noqa: E402

CUDA = "#pragma once\ntypedef struct CUevent_st* cudaEvent_t;\ntypedef struct CUstream_st* cudaStream_t;\n"


@unittest.skipUnless(sys.platform == "linux" and shutil.which("c++"), "Linux C++ compiler required")
class ReadOne(unittest.TestCase):
    def run_with(self, name, parts):
        with tempfile.TemporaryDirectory() as d:
            for part, text in parts.items():
                (Path(d) / part).write_text(text, encoding="utf-8")
            exe = Path(d) / name
            subprocess.run(["c++", "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-pthread",
                            *os.environ.get("MAYA_TEST_CXXFLAGS", "").split(), f"-I{d}", f"-I{ROOT / 'src/hy4'}",
                            str(ROOT / f"tests/{name}.cpp"), "-o", str(exe)], check=True, timeout=300)
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(": OK", r.stdout)

    def test_it_tells_after_each_chunk_but_the_last(self):
        text = MODEL.read_text(encoding="utf-8")
        turn = (cut(text, "    struct Rd1 {\n", "    } rd1;\n") + "    } rd1;\n" +
                function(text, "bool rd1_join(bool ok, std::string& err) {") + function(text, "bool rd1_turn(std::string& err) {"))
        self.run_with("hy4_read_one_test", {"read_one_turn.inc": turn, "cuda_runtime.h": CUDA})

    def test_its_restore_points_are_found_behind_a_picture(self):
        text = MODEL.read_text(encoding="utf-8")

        def start(name, pos):   # (what it does to the sequence, from its rings' start to its end)
            body = function(text, name)
            return cut(body, f"        ring_lo = ring_lo_at({pos}", f"        end = {pos};\n") + f"        end = {pos};\n"

        self.run_with("hy4_read_pics_test", {
            "read_pics_id.inc": cut(text, "    std::vector<SnapPic> snap_pic;", "    uint64_t snap_id(") +
            next(line for line in text.split("\n") if line.startswith("    uint64_t snap_id(")) + "\n",
            "read_pics_two.inc": start("int rd_begin(", "pos0"), "read_pics_one.inc": start("bool rd1_chunk(", "p0")})


if __name__ == "__main__":
    unittest.main()
