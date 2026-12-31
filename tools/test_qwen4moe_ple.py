# SPDX-License-Identifier: Apache-2.0
# Project Maya - qwen4moe
"""tools/test_qwen4moe_ple.py - the engine's --ple flag (maya-core/q4_main.cpp): an n-gram table given as a file of
its own, as llama.cpp's --ple takes it, in place of a split quant's last part.

The setup hands the table over with --ple (tools/qwen4moe_setup.py: plan() gives em>engram/<type>.gguf_file</em>, the
config's arguments carry it), so the engine must take the file and load it exactly as it loads the model's own table
part.  Checked here on the tiny models (bench/qwen4moe/layouts/, tools/qwen4/make_tiny_gguf.py), which have the real
release's shape: q4tiny-tbl-00001/2-of-2 is a split whose part 2 is the table alone, and ple-q4tiny-full.gguf is that
same table as a file of one tensor.  Offline, on the CPU, a few seconds when the engine is built; skipped otherwise:

  a. the built engine's --help lists --ple;
  b. the split with its part 2: the next tokens (--ids) with no --ple - the reference;
  c. part 2 absent and --ple <table>: the same next tokens (the part may be missing, as llama.cpp allows);
  d. part 2 absent and no --ple: refused ("cannot open"), so (c) is not a vacuous pass;
  e. part 2 present and --ple <table>: the same next tokens (the loader skips the part);
  f. a table that is not the model's (bad/ple-q4tiny-offsets.gguf): refused - --ple is read, not ignored;
  g. --serve: the arguments a config carries (Q4S.engine_args: --serve, the model, the context, the cache, drafting,
     the calibration store, --ple <table>) start the engine and INFO and READY come (serve, the dashboard);
  h. a table file that is not a table (another model's part): refused.

The engine tested is build-q4/maya-core (maya-core.exe on Windows), or MAYA_TEST_Q4_ENGINE as
serve/test_qwen4moe_contract.py takes it.

    python -m pytest tools/test_qwen4moe_ple.py -q
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import qwen4moe_setup as Q4S  # noqa: E402  (the setup's arguments: the config's own command line)


def engine_path() -> Path:
    """The built engine: MAYA_TEST_Q4_ENGINE (as serve/test_qwen4moe_contract.py takes it), else build-q4's, named as
    CMake names it on this platform."""
    if os.environ.get("MAYA_TEST_Q4_ENGINE"):
        return Path(os.environ["MAYA_TEST_Q4_ENGINE"])
    return ROOT / "build-q4" / ("maya-core" + (".exe" if os.name == "nt" else ""))


ENGINE = engine_path()
LAYOUTS = ROOT / "bench" / "qwen4moe" / "layouts"
PART1 = LAYOUTS / "q4tiny-tbl-00001-of-00002.gguf"
PART2 = LAYOUTS / "q4tiny-tbl-00002-of-00002.gguf"
TABLE = LAYOUTS / "ple-q4tiny-full.gguf"                 # the table of the same model, one tensor
BAD_TABLE = LAYOUTS / "bad" / "ple-q4tiny-offsets.gguf"  # the same shape, another model's PLE metadata
NOT_A_TABLE = LAYOUTS / "mtp-q4tiny-trunk.gguf"          # an MTP-only file, not one tensor
PROMPT, N = "1,2,3", 4
IDS = re.compile(r"^ids ([\d,]+)$", re.M)


def ids(stdout: str) -> str:
    """The next tokens of a --ids run's stdout ("ids 87,213,625,298")."""
    m = IDS.search(stdout or "")
    return m.group(1) if m else ""


class Ple(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ENGINE.is_file():
            raise unittest.SkipTest(f"{ENGINE.relative_to(ROOT)} is not built (cmake -S tests/maya-core -B build-q4)")
        missing = [p for p in (PART1, PART2, TABLE, BAD_TABLE, NOT_A_TABLE) if not p.is_file()]
        if missing:
            raise unittest.SkipTest("the tiny GGUFs are not there: python tools/qwen4/make_tiny_gguf.py --out "
                                    "bench/qwen4moe --variant all --check tests/maya-core/tiny_manifest.json")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)

    def run_engine(self, *args, stdin: str = "") -> subprocess.CompletedProcess:
        """The engine, one run: its stdout, stderr and exit code (no network, the CPU)."""
        return subprocess.run([str(ENGINE), *[str(a) for a in args]], input=stdin, capture_output=True, text=True,
                              timeout=300, cwd=str(ROOT), env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})

    def ids(self, model, *extra) -> str:
        r = self.run_engine("--model", model, "--ids", PROMPT, "-n", N, *extra)
        self.assertEqual(r.returncode, 0, r.stderr)
        got = ids(r.stdout)
        self.assertRegex(got, r"^\d+(,\d+)*$", r.stdout + r.stderr)
        return got

    # a.
    def test_the_help_lists_it(self):
        r = self.run_engine("--help")
        self.assertEqual(r.returncode, 0)
        self.assertIn("--ple FILE", r.stdout + r.stderr)

    def test_the_table_given_loads_as_the_models_own_part(self):
        # b. the reference: the split with its part 2, as installed before
        ref = self.ids(PART1)
        self.assertEqual(len(ref.split(",")), N)
        # c. part 2 not there at all: the table file stands in for it
        d = Path(self.tmp.name) / "no_part2"
        d.mkdir()
        part1 = d / PART1.name
        shutil.copy(PART1, part1)
        table = d / "engram" / "Qwen4-35B-A3B-engram-F32.gguf_file"    # (the repo's layout and name)
        table.parent.mkdir()
        shutil.copy(TABLE, table)
        self.assertFalse((d / PART2.name).exists())
        self.assertEqual(self.ids(part1, "--ple", table), ref)
        # d. and without --ple that set is refused: (c) is no vacuous pass
        r = self.run_engine("--model", part1, "--ids", PROMPT, "-n", N)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("cannot open", r.stderr)
        self.assertIn(PART2.name, r.stderr)
        # e. part 2 present as well: the loader skips it for the table file
        shutil.copy(PART2, d / PART2.name)
        self.assertEqual(self.ids(part1, "--ple", table), ref)
        # f. a table that is not this model's is refused, so --ple is read and not ignored
        r = self.run_engine("--model", part1, "--ple", BAD_TABLE, "--ids", PROMPT, "-n", N)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("ple.head_offsets", r.stderr)
        # h. a file that is not a table at all: refused (it joins the model as an extra file, whose tensors clash -
        # as llama.cpp takes --ple, a list of shards)
        r = self.run_engine("--model", part1, "--ple", NOT_A_TABLE, "--ids", PROMPT, "-n", N)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("is in both", r.stderr)
        # with the model's own table part present, its table is used as it is: no --ple, unchanged
        self.assertEqual(self.ids(part1), ref)

    def test_the_serve_mode_starts_with_it(self):
        # g. the launch path: the arguments a config carries (Q4S.engine_args), verbatim - over the split with its
        # part 2 beside it, and over the install the setup makes today (part 2 never downloaded)
        d = Path(self.tmp.name) / "serve_no_part2"
        d.mkdir()
        shutil.copy(PART1, d / PART1.name)
        for first in (PART1, d / PART1.name):
            cfg = Q4S.engine_args(first, 4096, "f16", 1, "auto", Path(self.tmp.name) / "cal.json", table=TABLE)
            self.assertEqual(cfg.count("--ple"), 1)
            self.assertNotIn("--mmproj", cfg)      # (it goes with --encode-image: a config carrying it exits 2)
            r = self.run_engine(*cfg, stdin="INFO\nQUIT\n")
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            self.assertIn("READY", r.stdout)
            self.assertIn("arch=qwen4exp", r.stdout)
            self.assertIn("context=4096", r.stdout)
        self.assertFalse((d / PART2.name).exists())


if __name__ == "__main__":
    unittest.main()
