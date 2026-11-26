#!/usr/bin/env python3
"""sycl/tools/migrate.sh in its repair mode (MAYA_SYCL_OUT_DIR), which needs no dev image: the kept output has to be
the output of one run over every unit handed to the script, and what it takes over follows that output alone.
No GPU, oneAPI, Docker or network required; the tree the script writes is a temporary one shaped like a checkout."""
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

TOOLS = pathlib.Path(__file__).resolve().parent
UNIT, OTHER = "src/core/graph.cpp", "src/core/layer.cpp"
PLAIN, BESIDE, CHANGED = "src/core/plain.cpp", "src/core/beside.cpp", "src/core/calls_cuda.cpp"
LOCAL, HEADER = "src/core/local.hpp", "include/maya/core/thing.hpp"
USER = '#include "maya/core/thing.hpp"\nint user() { return thing(); }\n'
BESIDE_USER = '#include "local.hpp"\n' + USER
MIGRATED_LOCAL = "#pragma once\n#include <sycl/sycl.hpp>\nstruct Local { int a; };\n"


def lines(run: subprocess.CompletedProcess[str]) -> list[str]:
    return run.stdout.splitlines()


class KeptOutput:
    """What MAYA_SYCL_KEEP_OUT leaves: the tool's output tree, with the units of its run listed when the script saved
    it (`units`: None for a tree without that list)."""

    def __init__(self, units: str | None):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        if units is not None:
            (self.root / ".units").write_text(units)


class Checkout:
    """A tree as the script finds its repository: maya's header, a header beside the host units and three of them
    (one plain, one including the header beside it, one the tool changed), the script and the rules it runs, the kept
    output of a run over the three, and a twin an earlier run left of the plain one."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        (self.root / "sycl" / "tools").mkdir(parents=True)
        for name in ("migrate.sh", "fixups.py"):
            shutil.copy(TOOLS / name, self.root / "sycl" / "tools" / name)
        self.out = self.root / "kept"
        self.out.mkdir()
        (self.out / ".units").write_text("".join(unit + "\n" for unit in (PLAIN, BESIDE, CHANGED)))
        self.put(HEADER, "int thing();\n")
        self.put(LOCAL, "#pragma once\nstruct Local { int a; };\n")
        self.put(PLAIN, USER)
        self.put(BESIDE, BESIDE_USER)
        self.put(CHANGED, USER)
        self.put("kept/" + CHANGED + ".dp.cpp", USER.replace("user", "calls_cuda"))
        self.put("kept/" + LOCAL, MIGRATED_LOCAL)
        self.put("sycl/" + PLAIN, "a twin of an earlier run\n")

    def put(self, rel: str, text: str) -> pathlib.Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def repair(self, *units: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ, MAYA_SYCL_OUT_DIR=str(self.out))
        return subprocess.run(["bash", str(self.root / "sycl" / "tools" / "migrate.sh"), *units], capture_output=True,
                              text=True, env=env, check=False)


def refused(out: pathlib.Path, *units: str) -> subprocess.CompletedProcess[str]:
    """The real script's repair run over `units` on the kept output `out`: a refusal, which stops before the tree."""
    env = dict(os.environ, MAYA_SYCL_OUT_DIR=str(out))
    return subprocess.run(["bash", str(TOOLS / "migrate.sh"), *units], capture_output=True, text=True, env=env, check=False)


class RepairMode(unittest.TestCase):
    def test_an_output_tree_that_is_none(self):
        kept = self.enterContext(tempfile.TemporaryDirectory())
        out = pathlib.Path(kept) / "nowhere"
        run = refused(out, UNIT)
        self.assertEqual((run.returncode, run.stdout, run.stderr.strip()), (2, "", f"migrate.sh: MAYA_SYCL_OUT_DIR={out} is no directory"))

    def test_a_tree_that_is_no_runs_output(self):
        kept = self.enterContext(KeptOutput(None).tmp)
        out = pathlib.Path(kept)
        run = refused(out, UNIT)
        self.assertEqual((run.returncode, run.stderr.strip()), (
            2, f"migrate.sh: {out} holds no .units, so it is not the output tree of a run (MAYA_SYCL_KEEP_OUT) and "
               "which units it covers is unknown"))

    def test_a_unit_the_run_did_not_cover(self):
        kept = self.enterContext(KeptOutput(OTHER + "\n").tmp)
        out = pathlib.Path(kept)
        run = refused(out, OTHER, UNIT)
        self.assertEqual((run.returncode, run.stderr.strip()), (
            2, f"migrate.sh: MAYA_SYCL_OUT_DIR={out} is the output of a run over other units; not covered: {UNIT} "
               "(one run makes every twin: sycl/README.md)"))

    def test_a_unit_that_is_not_there_stops_before(self):
        kept = self.enterContext(KeptOutput(UNIT + "\n").tmp)
        run = refused(pathlib.Path(kept), "src/core/no-such-file.cpp")
        self.assertEqual((run.returncode, run.stderr.strip()), (2, "migrate.sh: no such file: src/core/no-such-file.cpp"))

    def test_what_is_taken_over_follows_the_output_alone(self):
        tree = Checkout()
        self.addCleanup(tree.tmp.cleanup)
        run = tree.repair(PLAIN, BESIDE, CHANGED)
        self.assertEqual((run.returncode, run.stderr.strip()), (0, ""), run.stdout)
        self.assertEqual(lines(run)[:7], [
            f"MIGRATE: the tool did not run; the output tree {tree.out} is taken over",
            f"no longer changed, twin removed: {PLAIN}",
            f"unchanged, compiled as it is: {PLAIN}",
            f"unchanged, beside its migrated header: {BESIDE} ({LOCAL})",
            f"sycl/{CHANGED}",
            f"migrated headers: sycl/{LOCAL}",
            f"unchanged, a link to maya's file: sycl/{HEADER}"])
        taken = tree.root / "sycl"
        self.assertFalse((taken / PLAIN).exists())
        self.assertEqual((taken / BESIDE).read_text(), BESIDE_USER)
        self.assertEqual((taken / CHANGED).read_text(), (tree.out / (CHANGED + ".dp.cpp")).read_text())
        self.assertEqual((taken / LOCAL).read_text(), MIGRATED_LOCAL)
        self.assertTrue((taken / HEADER).is_symlink())


class MigrateTakeOver(unittest.TestCase):
    """sycl/tools/migrate.sh's take-over (MAYA_SYCL_OUT_DIR: an output tree the tool made): the twins into sycl/src,
    every header a twin reaches with its entry under sycl/, then the fixups over the twins."""
    TWIN = ('#include <dpct/dpct.hpp>\n#include "maya/core/plan.hpp"\n#include "tier_lane.hpp"\n'
            "void k(float* p) { p[0] = 1.f; }\n")

    def test_a_changed_header_is_a_shadow_and_an_unchanged_one_a_link_to_mayas_file(self):
        with tempfile.TemporaryDirectory() as d:
            repo = pathlib.Path(d)
            root, out = repo / "sycl", repo / "out"
            (root / "tools").mkdir(parents=True)
            shutil.copy(TOOLS / "fixups.py", root / "tools" / "fixups.py")
            shutil.copy(TOOLS / "migrate.sh", root / "tools" / "migrate.sh")
            (root / "include" / "dpct").mkdir(parents=True)
            (root / "include" / "dpct" / "dpct.hpp").write_text("#define DPCT_COMPATIBILITY_TEMP (900)\n")
            (repo / "src" / "core").mkdir(parents=True)
            (repo / "include" / "maya" / "core").mkdir(parents=True)
            (repo / "src" / "core" / "a.cu").write_text(
                '#include "maya/core/plan.hpp"\n#include "tier_lane.hpp"\n__global__ void k(float* p) { p[0] = 1.f; }\n')
            (repo / "include" / "maya" / "core" / "plan.hpp").write_text("#pragma once\nstruct Plan { int a; };\n")
            # tier_lane.hpp includes plan.hpp by its path from include/ (so the walk finds it there), as maya's do
            (repo / "src" / "core" / "tier_lane.hpp").write_text('#pragma once\n#include "maya/core/plan.hpp"\n')
            (out / "src" / "core").mkdir(parents=True)
            (out / "include" / "maya" / "core").mkdir(parents=True)
            (out / ".units").write_text("src/core/a.cu\n")            # the run this output came from
            (out / "src" / "core" / "a.dp.cpp").write_text(self.TWIN)
            changed = "#pragma once\n#include <sycl/sycl.hpp>\nstruct Plan { int a; };\n"
            (out / "include" / "maya" / "core" / "plan.hpp").write_text(changed)
            script = str(root / "tools" / "migrate.sh")
            env = {**os.environ, "MAYA_SYCL_OUT_DIR": str(out)}
            first = subprocess.run(["bash", script, "src/core/a.cu"], capture_output=True, text=True, env=env)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertEqual((root / "src" / "core" / "a.dp.cpp").read_text(), self.TWIN)
            shadow, link = root / "include" / "maya" / "core" / "plan.hpp", root / "src" / "core" / "tier_lane.hpp"
            self.assertEqual(shadow.read_text(), changed)
            self.assertTrue(link.is_symlink(), first.stdout)
            self.assertEqual(link.resolve(), repo / "src" / "core" / "tier_lane.hpp")
            self.assertIn("migrated headers: sycl/include/maya/core/plan.hpp\n"
                          "unchanged, a link to maya's file: sycl/src/core/tier_lane.hpp\n", first.stdout)
            again = subprocess.run(["bash", script, "src/core/a.cu"], capture_output=True, text=True, env=env)
            self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
            self.assertIn("migrated headers: sycl/include/maya/core/plan.hpp\n", again.stdout)   # the shadow, as before
            self.assertNotIn("a link to maya's file", again.stdout)                          # the link is already right
            self.assertIn("fixups: 0 file(s) changed", again.stdout)
            self.assertTrue(shadow.is_file() and link.is_symlink())


if __name__ == "__main__":
    unittest.main()
