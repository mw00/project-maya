"""Host-only checks for Qwen stage-local session allocation."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("c++"), "C++ compiler required")
class QsaStageAllocation(unittest.TestCase):
    def run_host_test(self, source, *args):
        with tempfile.TemporaryDirectory() as directory:
            exe = Path(directory) / "qsa-test"
            subprocess.run(["c++", "-std=c++17", "-O1", "-Iinclude", f"tests/core/{source}",
                            *args, "-o", exe], cwd=ROOT, check=True, timeout=120)
            subprocess.run([exe], check=True, timeout=30)

    def test_gate_and_layer_ranges(self):
        self.run_host_test("qsa_stage_allocation_test.cpp")

    @unittest.skipUnless(sys.platform == "linux", "requires ELF section garbage collection")
    def test_session_carving_and_replacement(self):
        nvcc = shutil.which("nvcc")
        toolkit = Path(os.environ.get("CUDA_HOME") or (Path(nvcc).resolve().parents[1] if nvcc else "/usr/local/cuda"))
        include = toolkit / "include"
        if not (include / "cuda_runtime.h").is_file():
            self.skipTest("CUDA toolkit headers required (set CUDA_HOME); no CUDA runtime is linked")
        self.run_host_test("qsa_stage_session_test.cpp", f"-I{include}", "-ffunction-sections", "-fdata-sections",
                           "src/core/session.cpp", "src/core/layer.cpp", "-Wl,--gc-sections")


if __name__ == "__main__":
    unittest.main()
