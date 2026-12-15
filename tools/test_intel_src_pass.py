"""tools/test_intel_src_pass.py - the Intel (SYCL) configure runs tools/intel_src_pass.py on the tree's own sources
(CMakeLists.txt, MAYA_ENABLE_SYCL), and a failure there stops every Intel install, whichever model is chosen.  Its
LINE_PATCH and KEEP_AMD tables name source lines; a commit that moves one of those lines stopped every new Intel
install from v1.2.5 to v1.2.8.  This test runs every invocation the Intel configure makes - the folder and file lists
read from CMakeLists.txt itself - on the real sources into a temporary folder, so such a commit fails here, on its own
pull request.  No Intel toolchain or GPU needed.

    python -m unittest tools.test_intel_src_pass
"""
from pathlib import Path
import glob
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intel_src_pass as P  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PASS = REPO / "tools" / "intel_src_pass.py"


def _cmake_text() -> str:
    """CMakeLists.txt without its comments (none of the lines read here quotes a #)."""
    return re.sub(r"#[^\n]*", "", (REPO / "CMakeLists.txt").read_text(encoding="utf-8"))


def _calls(t: str, command: str):
    """(offset, argument words) of every `command(...)` call (the calls read here hold no parentheses inside)."""
    for m in re.finditer(r"\b" + command + r"\s*\(([^()]*)\)", t):
        yield m.start(), m.group(1).split()


def _expand(words, defs, at):
    """The words with every ${VAR} replaced by VAR's list as last set before offset `at`."""
    out = []
    for w in words:
        m = re.fullmatch(r"\$\{(\w+)\}", w)
        if not m:
            if "${" in w:
                raise ValueError(f"CMakeLists.txt: cannot read '{w}' in an intel_src_pass.py call")
            out.append(w)
            continue
        hits = [(o, v) for o, name, v in defs if name == m.group(1) and o < at]
        if not hits:
            raise ValueError(f"CMakeLists.txt: no set() or file(GLOB) of {m.group(1)} before its intel_src_pass.py call")
        out.extend(_expand(max(hits)[1], defs, max(hits)[0]))
    return out


def configure_invocations():
    """The source lists of every intel_src_pass.py call the Intel configure makes, as CMakeLists.txt spells them."""
    t = _cmake_text()
    defs = []
    for o, w in _calls(t, "set"):
        if w:
            defs.append((o, w[0], [x for x in w[1:] if x not in ("CACHE", "PARENT_SCOPE")]))
    for o, w in _calls(t, "file"):
        if len(w) >= 4 and w[0] == "GLOB" and w[2] == "RELATIVE" and w[3] == "${CMAKE_CURRENT_SOURCE_DIR}":
            found = sorted({os.path.relpath(p, REPO).replace(os.sep, "/")
                            for pat in w[4:] for p in glob.glob(str(REPO / pat))})
            defs.append((o, w[1], found))
    runs = []
    for o, w in _calls(t, "execute_process"):
        if not any(x.endswith("tools/intel_src_pass.py") for x in w):
            continue
        rest = w[w.index("--out") + 2:]
        if "RESULT_VARIABLE" in rest:
            rest = rest[:rest.index("RESULT_VARIABLE")]
        runs.append(_expand(rest, defs, o))
    return runs


class IntelSrcPass(unittest.TestCase):
    def test_selftest(self):
        r = subprocess.run([sys.executable, str(PASS), "--selftest"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_cmake_invocations_are_read(self):
        runs = configure_invocations()
        # (the GLM engine's folders and maya-hy4's sources today; a new call is read the same way)
        self.assertGreaterEqual(len(runs), 2, runs)
        flat = [x for r in runs for x in r]
        for need in ("src/core", "src/kernels/cuda", "src/hy4", "src/ds4/ds4_iq.cu"):
            self.assertIn(need, flat)
        for x in flat:
            self.assertTrue((REPO / x).exists(), f"{x}: named in an intel_src_pass.py call, not in the tree")

    def test_every_patched_source_is_in_an_invocation(self):
        # (a LINE_PATCH or KEEP_AMD file no call reaches is never checked by the test below)
        flat = [x for r in configure_invocations() for x in r]
        for name in list(P.LINE_PATCH) + list(P.KEEP_AMD):
            self.assertTrue(name in flat or os.path.dirname(name) in flat,
                            f"{name}: in intel_src_pass.py's tables, in no call the Intel configure makes")

    def test_every_configure_invocation_runs_clean_on_the_tree(self):
        with tempfile.TemporaryDirectory() as out:
            for srcs in configure_invocations():   # (in CMake's order, into one folder, as the configure does)
                r = subprocess.run([sys.executable, str(PASS), "--root", str(REPO), "--out", out, *srcs],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0,
                                 "tools/intel_src_pass.py stops the Intel configure on today's sources (a line its "
                                 "LINE_PATCH / KEEP_AMD tables name moved? fix the table):\n" + r.stderr[-3000:])

    def test_a_patched_line_is_found_by_its_text(self):
        src = "a\nfoo(x);\nb\nbar(y);\nbar(y);\nbaz(z);\nbaz(z);\n"
        moved = "new\nnew\n" + src
        table = {"f.cu": ((2, "foo(x)", "FOO"),                    # (the text on one line: found wherever it is)
                          (4, "bar(y)", "B1"), (5, "bar(y)", "B2"),  # (every line holding it named: in order)
                          (6, "baz(z)", "Z"))}                     # (on another line too: the number decides)
        with mock.patch.dict(P.LINE_PATCH, table, clear=True):
            self.assertEqual(P.line_patch(src, "f.cu"), "a\nFOO;\nb\nB1;\nB2;\nZ;\nbaz(z);\n")
            with self.assertRaisesRegex(ValueError, r"f.cu:6: LINE_PATCH expects 'baz\(z\)' there"):
                P.line_patch(moved, "f.cu")             # (baz moved: its number is stale)
        table["f.cu"] = table["f.cu"][:3]
        with mock.patch.dict(P.LINE_PATCH, table, clear=True):
            self.assertEqual(P.line_patch(moved, "f.cu"), "new\nnew\na\nFOO;\nb\nB1;\nB2;\nbaz(z);\nbaz(z);\n")
            with self.assertRaisesRegex(ValueError, "f.cu:2: LINE_PATCH expects 'foo"):
                P.line_patch("a\nb\n", "f.cu")          # (the text gone)

    def test_an_amd_condition_is_found_by_the_line_after_it(self):
        src = ("#if defined(MAYA_USE_HIP)\nint a;\n#endif\n"
               "#if defined(MAYA_USE_HIP)\nint b = 1;\n#endif\n")
        kept = ("#if defined(MAYA_GPU_PORTABLE)\nint a;\n#endif\n"
                "#if defined(MAYA_USE_HIP)\nint b = 1;\n#endif\n")
        with mock.patch.dict(P.KEEP_AMD, {"f.cu": ((4, "int b"),)}, clear=True):
            self.assertEqual(P.guards(src, True, "f.cu"), kept)
            self.assertEqual(P.guards("new\n" + src, True, "f.cu"), "new\n" + kept)   # (moved: the number is a hint)
            # (moved by a block: the number now names another condition, which must not be the one kept)
            self.assertEqual(P.guards("x\ny\nz\n" + src, True, "f.cu"), "x\ny\nz\n" + kept)
            for bad in (src.replace("int b", "int c"),      # (the text gone)
                        src + src,                          # (after two conditions)
                        "int b = 1;\n"):                    # (after no condition)
                with self.assertRaisesRegex(ValueError, "f.cu:4: KEEP_AMD expects one condition before 'int b'"):
                    P.guards(bad, True, "f.cu")
        with mock.patch.dict(P.KEEP_AMD, {"f.cu": ((1, "int"), (4, "int"))}, clear=True):   # (a text two entries name: both)
            self.assertEqual(P.guards("new\n" + src, True, "f.cu"), "new\n" + src)
            with self.assertRaisesRegex(ValueError, "f.cu:1, 4: KEEP_AMD expects 2 conditions before 'int'"):
                P.guards(src + src, True, "f.cu")
        with mock.patch.dict(P.KEEP_AMD, {"f.cu": (4,)}, clear=True):   # (a number alone: that line, as before)
            self.assertEqual(P.guards(src, True, "f.cu"), kept)
            with self.assertRaisesRegex(ValueError, "KEEP_AMD lines"):
                P.guards("new\n" + src, True, "f.cu")


if __name__ == "__main__":
    unittest.main()
