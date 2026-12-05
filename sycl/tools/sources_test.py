#!/usr/bin/env python3
"""sycl/tools/sources.py on CMake files written for it, and on maya's own: no GPU, oneAPI or network required."""
import importlib.util
import io
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

TOOLS = pathlib.Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("sycl_sources", TOOLS / "sources.py")
assert SPEC is not None and SPEC.loader is not None
sources = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sources)

MAYA = TOOLS.parents[1]
TARGETS = frozenset({"maya_engine", "maya_prefill"})
SKIP = [("cmake/hip_backend.cmake", "the HIP build's own file"), ("cmake/metal_backend.cmake", "the Metal build's own"),
        ("cmake/maya_old_names.cmake", "renames the programs older releases compiled"),
        ("cmake/win_cpu_guard.cmake", "Windows' guard of ggml-cpu's CPU features (cache variables, on Windows only): no sources"),
        ("cmake/qwen4moe.cmake", "the Qwen4 MoE engine's own file (src/qwen4moe, maya-qwen4moe: an engine this port does not build): no source of the port's units")]
READ = ["cmake/glm_dsa.cmake", "cmake/glm_dsa.d"]


OTHERS = [("maya_mmq", "llama.cpp's MMQ prompt kernels: the port has a kernel of its own behind the interface, native/mmq.cpp"),
          ("glmd_fast_cpu_test", "a CPU test program of the family: this project registers its own tests"),
          ("maya_kernels_cpu", "its sources are this project's own list: maya's CPU files, compiled as they are")]


def maya_sources() -> list[tuple[str, str]]:
    return sources.added_sources(MAYA, TARGETS, READ, dict(SKIP), [f"{t}={w}" for t, w in OTHERS])


class Build:
    """A root as maya's: CMakeLists.txt including cmake/x.cmake, and a folder of fragments, cmake/x.d/, both to fill."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        (self.root / "cmake/x.d").mkdir(parents=True)
        self.write("CMakeLists.txt", "cmake_minimum_required(VERSION 3.24)\nproject(x)\ninclude(cmake/x.cmake)\n")
        self.write("cmake/x.cmake", "")

    def write(self, rel: str, text: str) -> "Build":
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8-sig" if rel == "CMakeLists.txt" else "utf-8")
        return self

    def added(self, read=("cmake/x.cmake", "cmake/x.d"), skip=(), others=()) -> list[tuple[str, str]]:
        return sources.added_sources(self.root, TARGETS, list(read), dict(skip), list(others))

    def stopped(self, **what) -> str:
        """Why the reader stopped on this build."""
        with unittest.TestCase().assertRaises(SystemExit) as stopped:
            self.added(**what)
        return str(stopped.exception.code)


class AWrittenBuild(unittest.TestCase):
    def build(self) -> Build:
        b = Build()
        self.addCleanup(b.tmp.cleanup)
        return b

    def test_a_registration_family_in_the_order_its_build_reads_it(self):
        b = self.build()
        b.write("cmake/x.cmake", """
set(X_ENGINE_SOURCES          # the family's GPU units
  src/kernels/cuda/x_stub.cu
  src/core/x_ref.cu)
if((MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND TARGET maya_engine)
  target_sources(maya_engine PRIVATE ${X_ENGINE_SOURCES})
endif()
if(TARGET maya_engine)
  target_sources(maya_engine PRIVATE src/core/x_geometry.cpp
                                   # a comment inside the call
                                   src/core/x_check.cpp)
endif()
""")
        b.write("cmake/x.d/20-late.cmake",
                "if(TARGET maya_engine)\n  target_sources(maya_engine PRIVATE src/core/late.cpp)\nendif()\n")
        b.write("cmake/x.d/10-early.cmake",
                "if(TARGET maya_engine)\n  target_sources(maya_engine PRIVATE src/core/early.cpp)\nendif()\n")
        b.write("CMakeLists.txt", "project(x)\ntarget_sources(maya_prefill PRIVATE src/prefill/own.cu)\n"
                                  "include(cmake/x.cmake)\n")
        self.assertEqual(b.added(), [
            ("maya_prefill", "src/prefill/own.cu"),
            ("maya_engine", "src/kernels/cuda/x_stub.cu"), ("maya_engine", "src/core/x_ref.cu"),
            ("maya_engine", "src/core/x_geometry.cpp"), ("maya_engine", "src/core/x_check.cpp"),
            ("maya_engine", "src/core/early.cpp"), ("maya_engine", "src/core/late.cpp")])

    def test_the_gpu_branch_is_taken_and_the_stubs_are_not(self):
        b = self.build().write("cmake/x.cmake", """if(TARGET maya_engine)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_sources(maya_engine PRIVATE src/core/x_ref.cu)
  else()
    target_sources(maya_engine PRIVATE src/core/x_ref_stub.cpp)
  endif()
endif()
if(MAYA_ENABLE_HIP)
  target_sources(maya_engine PRIVATE src/core/x_for_hip_only.cu)
endif()
if(MAYA_ENABLE_METAL)
  target_sources(maya_engine PRIVATE src/core/x_for_metal.cpp)
endif()
""")
        self.assertEqual(b.added(), [("maya_engine", "src/core/x_ref.cu")])

    def test_a_return_ends_the_file_as_the_build_does(self):
        b = self.build().write("cmake/x.cmake", "target_sources(maya_engine PRIVATE src/core/before.cpp)\n"
                                                "if(NOT MAYA_BUILD_TESTS)\n  return()\nendif()\n"
                                                "target_sources(maya_engine PRIVATE src/core/after.cpp)\n")
        self.assertEqual(b.added(), [("maya_engine", "src/core/before.cpp")])

    def test_a_condition_on_the_way_that_this_reader_cannot_evaluate_stops_it_with_its_place(self):
        b = self.build().write("cmake/x.d/10-a.cmake",
                               "if(MAYA_X_FAST)\n  target_sources(maya_engine PRIVATE src/core/x.cu)\nendif()\n")
        why = b.stopped()
        self.assertIn("cmake/x.d/10-a.cmake:1:", why)
        self.assertIn("if(MAYA_X_FAST)", why)
        self.assertIn("maya_engine, maya_prefill", why)
        b.write("cmake/x.d/10-a.cmake", "if(MAYA_BUILD_TESTS)\n  if(EXISTS \"${CMAKE_CURRENT_SOURCE_DIR}/a b\")\n"
                                        "    target_sources(maya_engine PRIVATE src/core/test_only.cu)\n  endif()\n"
                                        "endif()\n")
        self.assertEqual(b.added(), [], "a condition under MAYA_BUILD_TESTS is never asked: tests are off")

    def test_a_library_this_project_does_not_have_stops_the_reader_unless_its_reason_is_named(self):
        b = self.build().write("cmake/x.cmake", "if(TARGET maya_mmq AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))\n"
                                                "  target_sources(maya_mmq PRIVATE src/prefill/moe.cu)\nendif()\n"
                                                "if(TARGET maya_engine AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))\n"
                                                "  target_sources(maya_engine PRIVATE src/core/on_a_gpu.cpp)\nendif()\n")
        why = b.stopped()
        self.assertIn("cmake/x.cmake:2:", why)
        self.assertIn("target_sources(maya_mmq), a library of maya's build this project does not have", why)
        self.assertEqual(b.added(others=["maya_mmq=llama.cpp's MMQ prompt kernels: not ported"]),
                         [("maya_engine", "src/core/on_a_gpu.cpp")])

    def test_the_root_build_file_adds_to_what_it_please(self):
        b = self.build().write("CMakeLists.txt", "project(x)\n"
                                                 "target_sources(maya_mmq PRIVATE src/prefill/moe.cu)\n"
                                                 "target_sources(some_tool PRIVATE src/tools/x.cpp)\n"
                                                 "include(cmake/x.cmake)\n")
        self.assertEqual(b.added(), [])

    def test_an_elseif_after_a_taken_branch_is_not_looked_at(self):
        b = self.build().write("cmake/x.cmake", "if(MAYA_ENABLE_CUDA)\n  target_sources(maya_engine PRIVATE src/core/cuda.cpp)\n"
                                                "elseif(MAYA_SOMETHING_ELSE)\n"
                                                "  target_sources(maya_engine PRIVATE src/core/other.cpp)\n"
                                                "else()\n  target_sources(maya_engine PRIVATE src/core/none.cpp)\nendif()\n")
        self.assertEqual(b.added(), [("maya_engine", "src/core/cuda.cpp")])

    def test_a_list_a_call_names_and_a_call_argument_this_reader_does_not_take(self):
        b = self.build().write("cmake/x.cmake", "target_sources(maya_engine PRIVATE ${X_NOT_SET})\n")
        self.assertIn("names ${X_NOT_SET}", b.stopped())
        b.write("cmake/x.cmake", "target_sources(maya_engine PRIVATE $<BUILD_INTERFACE:src/core/x.cpp>)\n")
        self.assertIn("does not take '$<BUILD_INTERFACE:src/core/x.cpp>'", b.stopped())

    def test_a_function_that_adds_sources_is_refused(self):
        b = self.build().write("cmake/x.cmake", "function(x_adds tgt)\n"
                                                "  target_sources(maya_engine PRIVATE src/core/from_a_function.cu)\n"
                                                "endfunction()\n")
        self.assertIn("inside a function(): this reader does not follow calls of one", b.stopped())

    def test_an_included_file_under_cmake_that_nobody_reads_nor_skips_stops_the_reader(self):
        b = self.build().write("cmake/hip_backend.cmake", "target_sources(maya_engine PRIVATE src/core/for_hip.cu)\n")
        b.write("CMakeLists.txt", "project(x)\nif(MAYA_ENABLE_HIP)\n  include(cmake/hip_backend.cmake)\nendif()\n"
                                  "include(cmake/x.cmake)\n")
        self.assertIn("CMakeLists.txt includes cmake/hip_backend.cmake, which this project neither reads nor says why it "
                      "skips it", b.stopped())
        self.assertEqual(b.added(skip=[("cmake/hip_backend.cmake", "the HIP build's own file")]), [])
        b.write("CMakeLists.txt", "project(x)\nif(MAYA_ENABLE_CUDA)\n  include(cmake/x.cmake)\nendif()\n")
        self.assertIn("does not include cmake/x.cmake at its top level", b.stopped())

    def test_a_file_to_read_that_is_not_there(self):
        b = self.build()
        self.assertEqual(b.added(read=("cmake/x.cmake",)), [])
        self.assertIn(str(b.root / "cmake/none.cmake") + " is not a file",
                      b.stopped(read=("cmake/x.cmake", "cmake/none.cmake")))

    def test_the_command_line_prints_a_target_and_a_file_a_line(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(sources.main([str(self.build().root), "--read", "cmake/x.cmake", "--read", "cmake/x.d",
                                           "--target", "maya_engine", "--target", "maya_prefill"]), 0)
        self.assertEqual(out.getvalue(), "")


class MayasOwnBuild(unittest.TestCase):
    def test_the_engine_gets_what_the_registration_files_add_to_it(self):
        added = maya_sources()
        files = [f for t, f in added if t == "maya_engine"]
        self.assertIn(("maya_engine", "src/core/glm_heat_evict.cpp"), added)
        self.assertIn(("maya_engine", "src/kernels/cuda/glmd_batch.cu"), added)
        self.assertIn(("maya_engine", "src/core/glm_tier_numa.cu"), added)
        self.assertEqual(sorted(set(t for t, _ in added)), ["maya_engine"],
                         "the libraries the port mirrors beside the engine get nothing added")
        self.assertEqual(len(files), len(set(files)), "a file added twice")
        self.assertFalse([f for f in files if f.endswith("_stub.cpp")], "a host-only stub, for builds without kernels")
        self.assertFalse([f for f in files if not (MAYA / f).is_file()], "a file maya's build does not have")

    def test_mayas_own_build_passes_with_the_files_this_project_names(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(sources.main([str(MAYA), *(a for f in READ for a in ("--read", f)),
                                           *(a for f, _ in SKIP for a in ("--skip", f + "=why")),
                                           *(a for t, w in OTHERS for a in ("--other-target", f"{t}={w}")),
                                           "--target", "maya_engine", "--target", "maya_prefill"]), 0)
        self.assertEqual(out.getvalue().count("\n"), len(maya_sources()))


if __name__ == "__main__":
    unittest.main()
