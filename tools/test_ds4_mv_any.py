"""Run the CPU-only mv_any regression test (no GPU, no model) from the tools test suite."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("c++"), "C++ compiler required")
class MvAnyDispatch(unittest.TestCase):
    def test_mixed_exl3_and_dense_batch(self):
        with tempfile.TemporaryDirectory() as d:
            exe = str(Path(d) / "ds4_mv_any_test")
            subprocess.run(["c++", "-std=c++20", "-O2", "-DNDEBUG", "-Wall", "-Wextra", "-Werror",
                            str(ROOT / "tests/ds4_mv_any_test.cpp"), "-o", exe], check=True, timeout=120)
            subprocess.run([exe], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
