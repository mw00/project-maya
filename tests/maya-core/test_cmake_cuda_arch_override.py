#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Exercise the engine's CUDA architecture selection without a CUDA compiler."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
CMAKE = shutil.which("cmake")


def configure_project():
    # Keep the engine's input capture and resolution intact, skipping toolkit and target setup.
    source = (ROOT / "cmake/maya-core.cmake").read_text(encoding="utf-8")
    cuda = source.split("if(_q4_gpu_sources AND MAYA_ENABLE_CUDA)", 1)[1]
    capture = cuda[:cuda.index("find_package(CUDAToolkit")]
    resolve = cuda[cuda.index("set(_q4_cuda_all "):cuda.index("list(LENGTH _q4_cuda_resolved ")]
    return """
cmake_minimum_required(VERSION 3.21)
project(arch_selection NONE)
set(CMAKE_CUDA_COMPILER_VERSION 12.6)
set(CUDAToolkit_VERSION_MAJOR 12)
macro(enable_language lang)
  # Compiler detection rejects empty inputs and caches a default when none was given.
  if(DEFINED CMAKE_CUDA_ARCHITECTURES AND "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    message(FATAL_ERROR "Empty architecture passed to compiler detection")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures")
  set(CMAKE_CUDA_COMPILER_LOADED TRUE)
endmacro()
if(Q4_SEED_COMPILER_CACHE)
  enable_language(CUDA)
  file(WRITE "${CMAKE_BINARY_DIR}/selected.txt" "${CMAKE_CUDA_ARCHITECTURES}")
  return()
endif()
""" + capture + resolve + """
file(WRITE "${CMAKE_BINARY_DIR}/selected.txt" "${Q4_CUDA_ARCHITECTURES}")
"""


@unittest.skipUnless(CMAKE, "cmake is not installed")
class CudaArchitectures(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.gettempdir()) / f"q4-arch-{uuid4().hex}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / "CMakeLists.txt").write_text(configure_project(), encoding="utf-8")

    def configure(self, *args, build="build", native="80-real", env_archs=""):
        result = subprocess.run(
            [CMAKE, "-S", ".", "-B", build, f"-DCMAKE_CUDA_ARCHITECTURES_NATIVE={native}", *args],
            cwd=self.root, env=dict(os.environ, CUDAARCHS=env_archs),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        return (self.root / build / "selected.txt").read_text(encoding="utf-8")

    def test_default_and_headless_fallback(self):
        self.assertEqual(self.configure(), "80")
        self.assertEqual(self.configure(build="headless", native=""), "60;61;70;75;80;86;89;90")

    def test_explicit_architectures(self):
        cases = {
            "=89": "89",
            ":STRING=89": "89",
            ":STRING=86;89": "86;89",
            ":STRING=native": "80",
            ":STRING=OFF": "OFF",
        }
        for i, (arg, expected) in enumerate(cases.items()):
            with self.subTest(arg=arg):
                selected = self.configure("-DCMAKE_CUDA_ARCHITECTURES" + arg, build=str(i), env_archs="75")
                self.assertEqual(selected, expected)
                self.assertEqual(self.configure(build=str(i), env_archs="75"), expected)

    def test_empty_means_auto(self):
        for i, arg in enumerate(("=", ":STRING=")):
            with self.subTest(arg=arg):
                self.assertEqual(self.configure("-DCMAKE_CUDA_ARCHITECTURES" + arg, build=str(i)), "80")

    def test_reconfigure(self):
        self.assertEqual(self.configure(), "80")
        self.assertEqual(self.configure(native="86-real"), "86")
        self.assertEqual(self.configure("-DQ4_CUDA_ARCHITECTURES=90"), "90")
        self.assertEqual(self.configure("-UQ4_CUDA_ARCHITECTURES", env_archs="75"), "75")
        self.assertEqual(self.configure("-DCMAKE_CUDA_ARCHITECTURES:STRING=86;89"), "86;89")
        self.assertEqual(self.configure(env_archs="75"), "86;89")
        self.assertEqual(self.configure("-DCMAKE_CUDA_ARCHITECTURES:STRING="), "80")

    def test_override_matching_compiler_default(self):
        self.assertEqual(self.configure(), "80")
        self.assertEqual(self.configure("-DCMAKE_CUDA_ARCHITECTURES:STRING=89"), "89")
        self.assertEqual(self.configure(env_archs="75"), "89")

    def test_cache_from_before_tracking(self):
        # Same cached value, but only one build requested it explicitly.
        self.assertEqual(self.configure("-DQ4_SEED_COMPILER_CACHE=ON"), "89")
        self.assertEqual(self.configure("-UQ4_SEED_COMPILER_CACHE", native="86-real"), "86")
        seeded = self.configure("-DQ4_SEED_COMPILER_CACHE=ON", "-DCMAKE_CUDA_ARCHITECTURES:STRING=89",
                                build="explicit")
        self.assertEqual(seeded, "89")
        self.assertEqual(self.configure("-UQ4_SEED_COMPILER_CACHE", build="explicit", native="86-real"), "89")

    def test_parent_architectures_are_inherited(self):
        self.assertEqual(self.configure(), "80")
        self.assertEqual(self.configure("-DCMAKE_CUDA_COMPILER_LOADED=ON", env_archs="75"), "89")

    def test_engine_override_wins(self):
        selected = self.configure("-DCMAKE_CUDA_ARCHITECTURES:STRING=89",
                                  "-DQ4_CUDA_ARCHITECTURES=86", env_archs="75")
        self.assertEqual(selected, "86")
        self.assertEqual(self.configure("-UQ4_CUDA_ARCHITECTURES"), "89")


if __name__ == "__main__":
    unittest.main()
