# SPDX-License-Identifier: MIT
"""Regression tests for the portable GPU source checks."""
import sys
from pathlib import Path
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import check_hip_compat as C


class HipCompat(unittest.TestCase):
    def test_engine_uses_portable_api(self):
        self.assertEqual(C.unmapped(REPO), [])
        self.assertEqual(C.bad_attr_order(REPO), [])

    def test_backend_branches(self):
        source = """#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
cudaOnly();
#elif defined(Q4_GPU_HIP)
cudaWrong();
#else
cudaOther();
#endif
cudaShared();"""
        self.assertEqual(list(C.hip_lines(source)), [(4, "cudaWrong();"), (8, "cudaShared();")])

    def test_unknown_branches_are_checked(self):
        source = """#if defined(Q4_GPU_CUDA) || defined(OTHER)
cudaMaybe();
#elif defined(Q4_GPU_HIP) && defined(OTHER)
cudaHip();
#else
cudaFallback();
#endif"""
        self.assertEqual([n for n, _ in C.hip_lines(source)], [2, 4, 6])

    def test_cuda_only_targets_are_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel in C.CUDA_ONLY_FILES:
                self.assertTrue((REPO / rel).is_file(), rel)
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text("cudaOnly();")
            self.assertEqual(C.unmapped(root), [])

    def test_shared_files_are_checked(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for top in ("maya-core", "tests/maya-core", "models"):
                file = root / top / "k.cu"
                file.parent.mkdir(parents=True)
                file.write_text("""// cudaComment();
const char *s = "cudaQuoted";
#ifndef Q4_GPU_HIP
cudaOnly();
#else
cudaDeviceGetPCIBusId();
__shared__ alignas(16) int x;
alignas(16) __shared__ int y;
#endif""")
            self.assertEqual([(n, name) for _, n, name in C.unmapped(root)], [(6, "cudaDeviceGetPCIBusId")] * 3)
            self.assertEqual([n for _, n, _ in C.bad_attr_order(root)], [7] * 3)


if __name__ == "__main__":
    unittest.main()
