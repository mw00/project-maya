"""Exercise CMake's actual architecture parser without enabling a compiler."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CMAKE = shutil.which("cmake")


@unittest.skipIf(CMAKE is None, "CMake is not on PATH: these tests run CMake's own parser (cmake -P)")
class HipArchitectureTests(unittest.TestCase):
    def probe(self, value):
        # Run the same validation/normalization code used before enable_language.
        source = (ROOT / "cmake/hip_backend.cmake").read_text().split("enable_language(HIP)")[0]
        source += '\nmessage(STATUS "compiler=${CMAKE_HIP_ARCHITECTURES};runtime=${MAYA_HIP_ARCHS};wmma=${MAYA_HAS_WMMA_DEF}")\n'
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "probe.cmake"
            script.write_text("cmake_minimum_required(VERSION 3.24)\n" + source)
            return subprocess.run([CMAKE, f"-DCMAKE_HIP_ARCHITECTURES={value}", "-P", str(script)],
                                  capture_output=True, text=True)

    def test_single(self):
        r = self.probe("gfx1201")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("compiler=gfx1201;runtime=gfx1201", r.stdout)

    def test_multi_arch(self):
        r = self.probe("gfx1100;gfx1201;gfx1151")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("compiler=gfx1100;gfx1201;gfx1151;runtime=gfx1100,gfx1201,gfx1151", r.stdout)
        self.assertNotIn("not validated", r.stderr)                 # (Strix Halo is validated)
        r = self.probe("gfx1100;gfx1150")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("not validated", r.stderr)

    def test_spaces_suffixes_and_duplicates(self):
        r = self.probe("gfx1100:xnack-  gfx1201;gfx1201;gfx1151")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("compiler=gfx1100:xnack-;gfx1201;gfx1151;runtime=gfx1100,gfx1201,gfx1151", r.stdout)

    def test_gfx90a_wave64_accepted(self):
        r = self.probe("gfx90a")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("compiler=gfx90a;runtime=gfx90a", r.stdout)

    def test_rx6700xt_and_rx9060xt(self):
        r = self.probe("gfx1031")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("compiler=gfx1031;runtime=gfx1031;wmma=MAYA_HAS_WMMA=0", r.stdout)
        self.assertIn("not validated", r.stderr)
        r = self.probe("gfx1200")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("compiler=gfx1200;runtime=gfx1200;wmma=MAYA_HAS_WMMA=1", r.stdout)
        self.assertNotIn("not validated", r.stderr)
        r = self.probe("gfx1031;gfx1200")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("compiler=gfx1031;gfx1200;runtime=gfx1031,gfx1200;wmma=MAYA_HAS_WMMA=1", r.stdout)
        self.assertIn("not validated", r.stderr)

    def test_rejects_unsupported_and_prefix_matches(self):
        for value in ("gfx12010", "gfx900", "gfx1100;gfx1036"):
            with self.subTest(value=value):
                self.assertNotEqual(self.probe(value).returncode, 0)

    def test_rejects_whitespace_only(self):
        r = self.probe("   ")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("empty", r.stderr)


if __name__ == "__main__":
    unittest.main()
