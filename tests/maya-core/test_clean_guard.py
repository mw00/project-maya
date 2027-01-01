#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/clean-checks.md
# Project Maya - qwen4moe
"""Tests for the Maya-Core source guard, tools/ci/check_clean.py.

1. The guard's self-test: temporary trees with violations of every rule (R1 to R6) must fail exactly where
   expected, and a clean tree must pass.
2. The guard on this repository must pass, in well under a minute.
3. Usage errors exit with status 2.
4. Regressions: every way past the guard that the Step 1 clean-room review found (its problems P0 and P2 to P10) and
   its controls. Each case adds the evasion to a small temporary repository that passes without it; the guard must
   then fail with the expected rule at the expected line.
5. --base: a file the PR adds outside the plan's patterns is scanned, and the PR's changes to legacy files are listed.

Standard library only, no pytest:   python3 tests/maya-core/test_clean_guard.py
or:                                 python3 -m unittest discover -s tests/maya-core -p "test_clean_guard.py"
The exit status is non-zero when a test fails.
"""

import codecs
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GUARD = os.path.join(ROOT, "tools", "ci", "check_clean.py")
TIME_LIMIT_S = 60.0

# the two words the project's wording rules ban, never spelled in the repository
WORD1, WORD2 = (codecs.decode(w, "rot_13") for w in ("fgengn", "pynhqr"))


def run_guard(*args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-B", GUARD, *args], capture_output=True, text=True, timeout=600, env=env)


# ------------------------------------------------------------------------------------------------------------------
# A small repository: legacy code in every corner plan 4(c) names, and an engine that passes
# ------------------------------------------------------------------------------------------------------------------

LEGACY_MIX = """\
// legacy mixer (test fixture)
#include <cmath>

float legacy_mix(const float * a, const float * b, int n, float w) {
    float acc = 0.0f;
    float peak = -1e30f;
    for (int i = 0; i < n; ++i) {
        float v = a[i] * w + b[i] * (1.0f - w);
        acc += v * v;
        peak = v > peak ? v : peak;
    }
    float rms = std::sqrt(acc / (float) n);
    if (rms < 1e-6f) {
        return 0.0f;
    }
    float ratio = peak / rms;
    ratio = ratio > 8.0f ? 8.0f : ratio;
    return rms * 0.75f + ratio * 0.25f;
}
"""

# the same function with every identifier renamed (P7)
RENAMED_MIX = """\
// Project Maya - qwen4moe
float q4_blend(const float * x, const float * y, int len, float t) {
    float sum = 0.0f;
    float top = -1e30f;
    for (int j = 0; j < len; ++j) {
        float u = x[j] * t + y[j] * (1.0f - t);
        sum += u * u;
        top = u > top ? u : top;
    }
    float norm = std::sqrt(sum / (float) len);
    if (norm < 1e-6f) {
        return 0.0f;
    }
    float q = top / norm;
    q = q > 8.0f ? 8.0f : q;
    return norm * 0.75f + q * 0.25f;
}
"""

LEGACY_SERVER = """\
def serve():
    return 0


def legacy_route(path, query):
    parts = [p for p in path.split("/") if p]
    if not parts:
        return ("index", {})
    head = parts[0].lower()
    args = dict(query)
    args["depth"] = len(parts)
    if head == "v1":
        head = parts[1] if len(parts) > 1 else "models"
    args["route"] = head
    args["tail"] = "/".join(parts[1:])
    return (head, args)
"""

LEGACY_ROWS_TEST = """\
// legacy row kernel test (test fixture)
__global__ void legacy_rows(const float * x, float * y, int n, int stride) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    float acc = 0.0f;
    for (int i = lane; i < n; i += 32) {
        acc += x[row * stride + i] * 0.5f;
    }
    acc += __shfl_xor_sync(0xffffffff, acc, 16);
    acc += __shfl_xor_sync(0xffffffff, acc, 8);
    acc += __shfl_xor_sync(0xffffffff, acc, 4);
    if (lane == 0) {
        y[row] = acc * 2.0f - 1.0f;
    }
}
"""

LEGACY_BENCH = """\
// legacy micro benchmark (test fixture)
static double legacy_bench(int reps, int n) {
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        double t0 = now_seconds();
        run_rows(n);
        double t1 = now_seconds();
        double dt = t1 - t0;
        if (dt < best) {
            best = dt;
        }
    }
    double gbps = (double) n * 4.0 / best / 1e9;
    report("rows", gbps);
    return gbps;
}
"""

LEGACY_ROOT_SCRIPT = """\
def legacy_score(samples, limit):
    kept = [s for s in samples if s is not None]
    if not kept:
        return 0.0
    kept.sort()
    mid = kept[len(kept) // 2]
    spread = kept[-1] - kept[0]
    score = mid / (spread + 1.0)
    score = min(score, limit)
    print("score", score)
    return round(score, 4)
"""

LEGACY_HELPER = """\
def legacy_fixture(name, rows):
    table = {}
    for i, row in enumerate(rows):
        key = f"{name}-{i}"
        cells = [c.strip() for c in row.split(",")]
        table[key] = cells
    widths = [max(len(c) for c in col) for col in zip(*table.values())]
    total = sum(widths)
    table["_widths"] = widths
    table["_total"] = total
    return table
"""

# code an engine tool (tools/qwen4moe_*.py) and an engine test share: inside the clean set, not a copy
SHARED_READER = """\
def shared_rows(path, limit):
    rows = []
    with open(path, "rb") as fh:
        head = fh.read(16)
        if head[:4] != b"GGUF":
            raise ValueError("not a GGUF file: %r" % head[:4])
        count = int.from_bytes(head[8:16], "little")
        for k in range(min(count, limit)):
            rows.append((k, count - k, head[4 + k % 4]))
    total = sum(r[1] for r in rows)
    return rows, total
"""

TEMPLATE = "".join(f"{{%- if messages[{i}] is defined %}}{{{{ messages[{i}].content }}}}{{%- endif %}}\n"
                   for i in range(8))

ENGINE_CMAKE = """\
# Project Maya - qwen4moe (test fixture)
get_filename_component(_q4_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(_q4_src "${_q4_root}/maya-core")
add_library(q4_core STATIC "${_q4_src}/q4_ok.cpp")
target_include_directories(q4_core PUBLIC "${_q4_src}")
target_link_libraries(q4_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
if(MAYA_ENABLE_CUDA)
  target_compile_definitions(q4_core PUBLIC Q4_WITH_CUDA=1)
endif()
add_executable(maya-core "${_q4_src}/q4_main.cpp")
target_link_libraries(maya-core PRIVATE q4_core)
target_sources(maya-core PRIVATE $<TARGET_OBJECTS:q4_core>)
"""

ORACLE_CMAKE = """\
# Project Maya - qwen4moe (test fixture: the llama.cpp oracle's standalone build)
cmake_minimum_required(VERSION 3.16)
project(q4_oracle LANGUAGES C CXX)
set(LLAMA_SRC   "" CACHE PATH "llama.cpp checkout at commit c1ba741d")
set(LLAMA_BUILD "" CACHE PATH "CPU build directory of that checkout")
set(Q4O_LIB_DIRS "${LLAMA_BUILD}/bin" "${LLAMA_BUILD}/src" "${LLAMA_BUILD}/ggml/src")
find_library(Q4O_LLAMA     NAMES llama     PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)
find_library(Q4O_GGML      NAMES ggml      PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)
find_library(Q4O_GGML_BASE NAMES ggml-base PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)
find_library(Q4O_GGML_CPU  NAMES ggml-cpu  PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)
set(Q4O_LIBS ${Q4O_LLAMA} ${Q4O_GGML})
if(Q4O_GGML_CPU)
    list(APPEND Q4O_LIBS ${Q4O_GGML_CPU})
endif()
list(APPEND Q4O_LIBS ${Q4O_GGML_BASE})
add_executable(q4_oracle q4_oracle.cpp)
target_include_directories(q4_oracle PRIVATE "${LLAMA_SRC}/include" "${LLAMA_SRC}/ggml/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/maya-core")
target_link_libraries(q4_oracle PRIVATE ${Q4O_LIBS})
"""

INTEGRATION_TEST = """\
# Project Maya - qwen4moe (test fixture: an integration test of Maya's shared server)
import unittest

from serve import server


class ServeTest(unittest.TestCase):
    def test_serve(self):
        self.assertEqual(server.serve(), 0)
"""


def section(text, first, last):
    """The lines of text from the one holding first to the one holding last."""
    lines = text.split("\n")
    a = next(k for k, ln in enumerate(lines) if first in ln)
    b = next(k for k, ln in enumerate(lines) if last in ln and k >= a)
    return "\n".join(lines[a:b + 1]) + "\n"


def base_tree():
    return {
        # legacy: the top-level build, Maya's headers and code under src/, serve/, tests/, bench/ and the root
        "CMakeLists.txt": "cmake_minimum_required(VERSION 3.21)\nproject(fx CXX)\n"
                          "add_library(maya_glm_core STATIC src/core/legacy_mix.cpp)\n"
                          "add_library(maya_glm_engine STATIC src/core/legacy_mix.cpp)\n"
                          "add_library(legacy_rows STATIC src/core/legacy_mix.cpp)\n",
        "include/maya/core/graph.hpp": "#pragma once\nnamespace maya { struct graph; }\n",
        "src/core/legacy_mix.cpp": LEGACY_MIX,
        "serve/__init__.py": "",
        "serve/server.py": LEGACY_SERVER,
        "serve/fixtures/tables/helper.py": LEGACY_HELPER,
        "tests/legacy_rows_test.cu": LEGACY_ROWS_TEST,
        "bench/micro/rows.cu": LEGACY_BENCH,
        "legacy_main.py": LEGACY_ROOT_SCRIPT,
        "tools/legacy_tool.py": "def legacy():\n    return 1\n",
        "ref/llama.cpp-qwen4/models/templates/Qwen4-35B-A3B.jinja": TEMPLATE,
        "docs/QWEN4MOE_PLAN.md": "# plan\n",
        # the engine
        "cmake/maya-core.cmake": ENGINE_CMAKE,
        "maya-core/q4_ok.h": "// Project Maya - qwen4moe\n#pragma once\nint q4_ok();\n",
        "maya-core/q4_ok.cpp": "// Project Maya - qwen4moe\n#include \"q4_ok.h\"\nint q4_ok() { return 0; }\n",
        "maya-core/q4_main.cpp": "// Project Maya - qwen4moe\n#include \"q4_ok.h\"\nint main() { return q4_ok(); }\n",
        "tests/maya-core/q4o.h": "// Project Maya - qwen4moe\n#pragma once\n",
        "tools/qwen4/q4gguf.py": "# Project Maya - qwen4moe\nimport struct\n",
        "tools/qwen4/oracle/CMakeLists.txt": ORACLE_CMAKE,
        "tools/qwen4/oracle/q4_oracle.cpp": "// Project Maya - qwen4moe\n#include \"llama.h\"\n#include \"q4o.h\"\n"
                                            "int main() { return 0; }\n",
        "serve/qwen4_tokenizer.py": "# Project Maya - qwen4moe\nimport json\nimport regex\nfrom jinja2 import Template\n",
        "serve/test_qwen4moe_e.py": INTEGRATION_TEST,
    }


def line_of(text, marker):
    for no, line in enumerate(text.split("\n"), 1):
        if marker in line:
            return no
    raise KeyError(marker)


class Tree:
    """A temporary repository, removed by close()."""

    def __init__(self, files):
        self.root = tempfile.mkdtemp(prefix="q4guard-test-")
        for rel, content in files.items():
            p = os.path.join(self.root, *rel.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(content)

    def guard(self, *args):
        sys.path.insert(0, os.path.dirname(GUARD))
        try:
            import check_clean
            rep = check_clean.run_guard(self.root, use_git="--no-git" not in args, fixture=True,
                                        base=args[args.index("--base")+1] if "--base" in args else None,
                                        licence_enforce="--licence-enforce" in args)
            report = json.loads(check_clean.mask(json.dumps(check_clean.report_dict(rep))))
            return subprocess.CompletedProcess(args, int(not rep.ok), "", ""), report
        finally:
            sys.path.pop(0)

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)


class GuardCase(unittest.TestCase):
    def check_tree(self, files, expected, *args):
        """Run the guard on files: exit 1 with a finding at every (rule, path, line) of expected, or exit 0 when
        expected is empty. Returns the report."""
        tree = Tree(files)
        try:
            r, report = tree.guard("--no-git", *args)
        finally:
            tree.close()
        self.assertIsNotNone(report, f"no JSON report (exit {r.returncode}):\n{r.stdout}{r.stderr}")
        found = {(v["rule"], v["path"], v["line"]) for v in report["violations"]}
        listing = "\n".join(f"  {v['path']}:{v['line']}: {v['rule']}: {v['message']}" for v in report["violations"])
        if not expected:
            self.assertEqual(r.returncode, 0, "expected a clean tree, the guard found:\n" + listing)
            return report
        self.assertEqual(r.returncode, 1, f"expected violations, the guard exited {r.returncode}:\n{r.stderr}")
        for key in expected:
            self.assertIn(key, found, f"missing {key}; the guard found:\n{listing}")
        return report


class CleanGuardTest(GuardCase):
    def test_1_self_test(self):
        r = run_guard("--self-test")
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)"
        sys.stderr.write(f"\n  guard self-test: exit {r.returncode}, {last}\n")
        self.assertEqual(r.returncode, 0, f"the guard's self-test failed:\n{r.stdout}{r.stderr}")
        self.assertRegex(last, r"^self-test: (\d+)/\1 checks passed")

    def test_2_repository_is_clean(self):
        corpus = os.environ.get("MAYA_CLEAN_CORPUS") or os.path.expanduser("~/.cache/maya/maya-clean.bin")
        mode = [] if os.path.exists(corpus) or os.environ.get("MAYA_CLEAN_CORPUS") else ["--structural-only"]
        t0 = time.monotonic()
        r = run_guard("--root", ROOT, "--json", *mode)
        elapsed = time.monotonic() - t0
        self.assertIn(r.returncode, (0, 1), f"the guard did not run (exit {r.returncode}):\n{r.stderr}")
        report = json.loads(r.stdout)
        found = "\n".join(f"{v['path']}:{v['line']}: {v['rule']}: {v['message']}" for v in report["violations"])
        sys.stderr.write(f"\n  guard on the repository: exit {r.returncode}, {len(report['violations'])} "
                         f"violations, {len(report['waived'])} waived, {elapsed:.2f} s\n")
        self.assertEqual(r.returncode, 0, "the clean-room guard found violations:\n" + found)
        self.assertTrue(report["ok"])
        self.assertEqual("corpus_sha256" in report["stats"], not mode)
        self.assertEqual(sum(report["counts"].values()), 0)
        self.assertLess(elapsed, TIME_LIMIT_S, "the guard is too slow for CI")

    def test_3_usage_errors(self):
        self.assertEqual(run_guard("--root", os.path.join(ROOT, "no-such-directory-q4")).returncode, 2)
        self.assertEqual(run_guard("--no-such-option").returncode, 2)


class LicenceTest(GuardCase):
    """L1, the licence: Apache-2.0 on engine/models + NOTICE + TRADEMARKS.md (no COMMERCIAL.md), MIT on root/app/SDK/packaging."""

    LICENCE_TEXT = ("                                 Apache License\n"
                    "                           Version 2.0, January 2004\n"
                    "                        http://www.apache.org/licenses/\n")
    SPDX = "SPDX-License-Identifier: Apache-2.0"
    LEGACY_SPDX = "SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0"
    NOTICE_TEXT = "MayaEngine (maya-core)\nCopyright 2026 Peasant Smith / Project Maya\n"
    TRADEMARKS_TEXT = "# MayaEngine and Project Maya Trademark Policy\n"

    def _base_licence_files(self):
        return {
            "LICENSE": "MIT License\n\nPermission is hereby granted, free of charge.\n",
            "NOTICE": self.NOTICE_TEXT,
            "TRADEMARKS.md": self.TRADEMARKS_TEXT,
            "maya-core/LICENSE": self.LICENCE_TEXT,
            "tests/maya-core/LICENSE": self.LICENCE_TEXT,
            "tools/qwen4/LICENSE": self.LICENCE_TEXT,
            "docs/maya-core/LICENSE": self.LICENCE_TEXT,
        }

    def test_1_report_mode_lists_and_does_not_fail(self):
        files = self._base_licence_files()
        files.update({
            "maya-core/a.cpp": "// Project Maya - qwen4moe\nint a();\n",
            "maya-core/b.cpp": "// " + self.SPDX + "\nint b();\n",
            "docs/maya-core/NOTES.md": "# notes\n",
        })
        tree = Tree(files)
        try:
            r, report = tree.guard("--no-git")
        finally:
            tree.close()
        self.assertIsNotNone(report, f"no JSON report (exit {r.returncode}):\n{r.stdout}{r.stderr}")
        self.assertEqual(r.returncode, 0, "a missing header must not fail in report mode:\n" +
                         "\n".join(v["message"] for v in report["violations"]))
        self.assertEqual(report["licence"]["missing_headers"], ["maya-core/a.cpp"])
        self.assertTrue(any("maya-core/a.cpp" in n for n in report["notes"]), "the report does not list the file")

    def test_2_enforce_fails_on_the_listed_files(self):
        files = self._base_licence_files()
        files.update({
            "maya-core/a.cpp": "// Project Maya - qwen4moe\nint a();\n",
            "maya-core/b.cpp": "// " + self.SPDX + "\nint b();\n",
        })
        report = self.check_tree(files, [("L1", "maya-core/a.cpp", 0)], "--no-git", "--licence-enforce")
        self.assertEqual(report["licence"]["missing_headers"], ["maya-core/a.cpp"])
        self.assertEqual(report["counts"]["L1"], 1)

    def test_3_split_licence_violations_fail(self):
        files = self._base_licence_files()
        files.update({
            "LICENSE": "Apache License\n\nVersion 2.0.\n",
            "tests/maya-core/LICENSE": "another licence\n",
            "src/core/note.cpp": "// " + self.SPDX + "\nint note;\n",
            "maya-core/old_attr.cpp": "// " + self.LEGACY_SPDX + "\nint old_attr;\n",
            "maya_app/bad.py": "x = 1\n",
            "packaging/linux/bad.sh": "#!/bin/sh\necho hi\n",
            "COMMERCIAL.md": "# Commercial\n",
        })
        del files["NOTICE"]
        del files["TRADEMARKS.md"]
        self.check_tree(files, [
            ("L1", "LICENSE", 0),
            ("L1", "NOTICE", 0),
            ("L1", "TRADEMARKS.md", 0),
            ("L1", "COMMERCIAL.md", 0),
            ("L1", "tests/maya-core/LICENSE", 0),
            ("L1", "src/core/note.cpp", 0),
            ("L1", "maya-core/old_attr.cpp", 0),
            ("L1", "maya_app/bad.py", 0),
            ("L1", "packaging/linux/bad.sh", 0),
        ], "--no-git")

    def test_4_this_repository(self):
        """The four copies of maya-core/LICENSE are official unmodified Apache-2.0, root LICENSE is MIT,
        NOTICE and TRADEMARKS.md exist, COMMERCIAL.md is absent, and --licence-enforce fails on exactly
        the engine-path files the report lists."""
        import hashlib
        want_path = os.path.join(ROOT, "maya-core", "LICENSE")
        with open(want_path, "rb") as fh:
            want = fh.read()
        self.assertTrue(want, "maya-core/LICENSE is empty")
        self.assertEqual(
            hashlib.sha256(want).hexdigest(),
            "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
            "maya-core/LICENSE is not official unmodified Apache-2.0",
        )
        for rel in ("tests/maya-core/LICENSE", "tools/qwen4/LICENSE", "docs/maya-core/LICENSE"):
            with open(os.path.join(ROOT, *rel.split("/")), "rb") as fh:
                self.assertEqual(fh.read(), want, f"{rel} is not maya-core/LICENSE byte for byte")
        with open(os.path.join(ROOT, "LICENSE"), encoding="utf-8", errors="replace") as fh:
            self.assertTrue(fh.read().lstrip().lower().startswith("mit license"), "the root LICENSE is not MIT")
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "NOTICE")), "root NOTICE missing")
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "TRADEMARKS.md")), "root TRADEMARKS.md missing")
        self.assertFalse(os.path.exists(os.path.join(ROOT, "COMMERCIAL.md")), "COMMERCIAL.md must not exist in root")
        # Exercise the real licence sweep without repeating the full offline source comparison.
        sys.path.insert(0, os.path.dirname(GUARD))
        try:
            import check_clean
            rep = check_clean.Report(ROOT)
            check_clean.check_licences(check_clean.Repo(ROOT), {}, rep, enforce=True)
            report = check_clean.report_dict(rep)
        finally:
            sys.path.pop(0)
        self.assertTrue(report["licence"]["enforce"])
        listed = set(report["licence"]["missing_headers"])
        found = {v["path"] for v in report["violations"] if v["rule"] == "L1"}
        self.assertEqual(found, listed, "--licence-enforce does not fail on exactly the files the report lists")
        self.assertEqual(rep.ok, not listed)

    def test_5_nemochonk_uses_core_licence(self):
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "models", "nemochonk", "manifest.json")))
        for parent in ("src", "tools", "tests"):
            self.assertFalse(os.path.exists(os.path.join(ROOT, parent, "nemochonk")))
        with open(os.path.join(ROOT, "LICENSES.md"), encoding="utf-8") as src:
            text = src.read()
        self.assertNotIn("Attribution License 1.0", text)
        self.assertIn("models/", text)
        self.assertIn("Apache-2.0", text)


class RegressionTest(GuardCase):
    """The Step 1 clean-room review's problems, one test each (P0, P2 to P10), and its controls."""

    def test_base_tree_is_clean(self):
        report = self.check_tree(base_tree(), [])
        self.assertEqual(list(report["integration_imports"]), ["serve/test_qwen4moe_e.py"])

    def test_p0_oracle_links_llama_cpp_libraries_only(self):
        """The oracle may link llama.cpp's libraries found with find_library(); the clean tree has that link and
        imports regex (allowed with a reason). Anything else found that way fails."""
        oc = "tools/qwen4/oracle/CMakeLists.txt"
        cases = (
            # a library that is not llama.cpp's
            "find_library(Q4O_X NAMES legacy_rows PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)\n",
            # llama.cpp's name, but the default search path (any libggml on the machine)
            "find_library(Q4O_X NAMES ggml PATHS ${Q4O_LIB_DIRS})\n",
            # llama.cpp's name, but a directory of this repository
            "find_library(Q4O_X NAMES llama PATHS \"${CMAKE_CURRENT_SOURCE_DIR}/../../../build\" NO_DEFAULT_PATH)\n",
            # a search path the guard cannot resolve
            "find_library(Q4O_X NAMES llama PATHS ${SOMEWHERE} NO_DEFAULT_PATH)\n",
        )
        for case in cases:
            with self.subTest(case=case.strip()):
                files = base_tree()
                files[oc] += case + "target_link_libraries(q4_oracle PRIVATE ${Q4O_X})\n"
                self.check_tree(files, [("R2", oc, line_of(files[oc], "${Q4O_X})"))])
        # the same find_library() outside the oracle's directory is a link outside the allowlist
        files = base_tree()
        files["cmake/maya-core.cmake"] += ("find_library(Q4_LLAMA NAMES llama PATHS /opt/llama/lib NO_DEFAULT_PATH)\n"
                                          "target_link_libraries(q4_core PRIVATE ${Q4_LLAMA})\n")
        self.check_tree(files, [("R2", "cmake/maya-core.cmake",
                                 line_of(files["cmake/maya-core.cmake"], "${Q4_LLAMA})"))])

    def test_p0_dump_tool_exemption_is_path_scoped(self):
        """The dump-tool exemption holds for the CMakeLists.txt directly in tools/qwen4/oracle and
        tools/qwen4/vision that calls project(), each with its own libraries, linked only into the targets it
        creates: the vision dump tool may also link llama.cpp's libmtmd, the oracle may not, the same CMake anywhere
        else (a sibling, a subdirectory) is a link outside the allowlist, and the engine's CMake may not load a dump
        tool's directory or files."""
        mtmd = "find_library(Q4V_MTMD NAMES mtmd PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)\n"
        vision = (ORACLE_CMAKE.replace("q4_oracle", "q4_vision_dump").replace("llama.cpp oracle", "vision dump tool")
                  + mtmd + "target_link_libraries(q4_vision_dump PRIVATE ${Q4V_MTMD})\n")
        files = base_tree()
        files["tools/qwen4/vision/CMakeLists.txt"] = vision
        files["tools/qwen4/vision/q4_vision_dump.cpp"] = "// Project Maya - qwen4moe\nint main() { return 0; }\n"
        self.check_tree(files, [])
        # libmtmd is the vision dump tool's only
        oc = "tools/qwen4/oracle/CMakeLists.txt"
        files = base_tree()
        files[oc] += mtmd + "target_link_libraries(q4_oracle PRIVATE ${Q4V_MTMD})\n"
        self.check_tree(files, [("R2", oc, line_of(files[oc], "${Q4V_MTMD})"))])
        # the same file outside the two directories
        for where in ("tools/qwen4/visionx/CMakeLists.txt", "tools/qwen4/vision/sub/CMakeLists.txt",
                      "tools/qwen4/oracle/sub/CMakeLists.txt"):
            with self.subTest(where=where):
                files = base_tree()
                files[where] = vision
                self.check_tree(files, [("R2", where, line_of(vision, "${Q4V_MTMD})")),
                                        ("R2", where, line_of(vision, "PRIVATE ${Q4O_LIBS})"))])
        cm, oc = "cmake/maya-core.cmake", "tools/qwen4/oracle/CMakeLists.txt"
        # (B) another CMake file in the oracle's directory is not exempt, and the engine's CMake may not include it
        files = base_tree()
        files["tools/qwen4/oracle/llama.cmake"] = (
            "# Project Maya - qwen4moe\n"
            "find_library(Q4X_LLAMA NAMES llama PATHS /opt/llama/lib NO_DEFAULT_PATH)\n"
            "target_link_libraries(q4_core PRIVATE ${Q4X_LLAMA})\n")
        files[cm] += "include(\"${CMAKE_CURRENT_LIST_DIR}/../tools/qwen4/oracle/llama.cmake\")\n"
        self.check_tree(files, [("R2", "tools/qwen4/oracle/llama.cmake", 3),
                                ("R2", cm, line_of(files[cm], "oracle/llama.cmake"))])
        # (A+C) the engine's CMake may not add the oracle's directory, and the oracle links only its own targets
        files = base_tree()
        files[cm] += "add_subdirectory(\"${CMAKE_CURRENT_LIST_DIR}/../tools/qwen4/oracle\" q4o)\n"
        files[oc] += "target_link_libraries(maya-core PRIVATE ${Q4O_LIBS})\n"
        self.check_tree(files, [("R2", cm, line_of(files[cm], "add_subdirectory(")),
                                ("R2", oc, line_of(files[oc], "maya-core PRIVATE"))])
        # without project() the oracle's CMakeLists.txt is not a build of its own; link_libraries() is never exempt
        files = base_tree()
        files[oc] = files[oc].replace("project(q4_oracle LANGUAGES C CXX)\n", "")
        self.check_tree(files, [("R2", oc, line_of(files[oc], "PRIVATE ${Q4O_LIBS})"))])
        files = base_tree()
        files[oc] += "link_libraries(${Q4O_LLAMA})\n"
        self.check_tree(files, [("R2", oc, line_of(files[oc], "link_libraries(${Q4O_LLAMA})"))])

    def test_p2_whole_clean_set_is_scanned(self):
        files = base_tree()
        files["tools/qwen4moe_detect.py"] = "# Project Maya - qwen4moe\nfrom serve import server\n"
        files["serve/qwen4moe_chat.py"] = "# Project Maya - qwen4moe\nimport serve.server\n"
        files["serve/test_qwen4moe_e.py"] += "\n\n" + section(LEGACY_SERVER, "def legacy_route", "return (head, args)")
        files["tools/test_qwen4moe_fit.py"] = ("# Project Maya - qwen4moe\nimport unittest\n\nfrom serve import server\n\n"
                                               + section(LEGACY_SERVER, "def legacy_route", "return (head, args)"))
        report = self.check_tree(files, [
            ("R3", "tools/qwen4moe_detect.py", 2),
            ("R3", "serve/qwen4moe_chat.py", 2),
            ("R4", "serve/test_qwen4moe_e.py", line_of(files["serve/test_qwen4moe_e.py"], "def legacy_route")),
            ("R4", "tools/test_qwen4moe_fit.py", line_of(files["tools/test_qwen4moe_fit.py"], "def legacy_route")),
        ])
        self.assertEqual(report["scanned"]["serve/test_qwen4*.py"], 1)
        self.assertEqual(report["scanned"]["tools/qwen4moe_*.py"], 1)
        self.assertEqual(report["scanned"]["tools/test_*qwen4*.py"], 1)
        # the integration tests may import Maya's server (they are listed), the engine's other files may not
        self.assertNotIn(("R3", "tools/test_qwen4moe_fit.py", 4),
                         {(v["rule"], v["path"], v["line"]) for v in report["violations"]})

    def test_p2_engine_tools_are_not_legacy(self):
        """tools/qwen4moe_*.py is in the clean set, so an engine test that shares code with it is not a copy (the
        R4 false positive of tests/maya-core/real_oracle/make_real_oracle.py against tools/qwen4moe_detect.py); the
        same code in a legacy tool still is."""
        tool, test = "tools/qwen4moe_detect.py", "tests/maya-core/real_oracle/make_real_oracle.py"
        files = base_tree()
        files[tool] = "# Project Maya - qwen4moe\n" + SHARED_READER
        files[test] = "# Project Maya - qwen4moe\nimport struct\n\n" + SHARED_READER
        report = self.check_tree(files, [])
        self.assertEqual(report["scanned"]["tools/qwen4moe_*.py"], 1)
        files["tools/legacy_reader.py"] = SHARED_READER
        self.check_tree(files, [("R4", tool, line_of(files[tool], "def shared_rows")),
                                ("R4", test, line_of(files[test], "def shared_rows"))])

    def test_p3_whole_legacy_tree_is_compared(self):
        files = base_tree()
        files["maya-core/gpu/q4_rows.cu"] = ("// Project Maya - qwen4moe\n"
                                                + section(LEGACY_ROWS_TEST, "int row", "y[row]") + "}\n")
        files["maya-core/gpu/q4_rows2.cu"] = ("// Project Maya - qwen4moe\n"
                                                 + section(LEGACY_BENCH, "double best", "return gbps") + "}\n")
        files["tools/qwen4/q4_score.py"] = ("# Project Maya - qwen4moe\n"
                                            + section(LEGACY_ROOT_SCRIPT, "def legacy_score", "return round"))
        files["tools/qwen4/q4_table.py"] = ("# Project Maya - qwen4moe\n"
                                            + section(LEGACY_HELPER, "def legacy_fixture", "return table"))
        self.check_tree(files, [
            ("R4", "maya-core/gpu/q4_rows.cu", 2),
            ("R4", "maya-core/gpu/q4_rows2.cu", 2),
            ("R4", "tools/qwen4/q4_score.py", 2),
            ("R4", "tools/qwen4/q4_table.py", 2),
        ])

    def test_p4_generator_expressions_naming_legacy_targets(self):
        cm = "cmake/maya-core.cmake"
        lines = (
            "target_sources(q4_core PRIVATE $<TARGET_OBJECTS:maya_glm_core>)",
            "target_link_libraries(q4_core PRIVATE maya_glm_engine)",
            "add_executable(q4_objs $<TARGET_OBJECTS:legacy_rows>)",
            "add_library(q4_objs2 STATIC $<$<CONFIG:Release>:$<TARGET_OBJECTS:legacy_rows>>)",
            "target_include_directories(q4_core PRIVATE $<TARGET_PROPERTY:legacy_rows,INTERFACE_INCLUDE_DIRECTORIES>)",
            "target_link_libraries(q4_core PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,legacy_rows>)",
            "add_custom_command(TARGET q4_core POST_BUILD COMMAND $<TARGET_FILE:legacy_rows>)",
        )
        files = base_tree()
        files[cm] += "".join(ln + "\n" for ln in lines)
        self.check_tree(files, [("R2", cm, line_of(files[cm], ln)) for ln in lines])

    def test_p5_loading_legacy_code_by_file_path(self):
        files = base_tree()
        path = "tools/qwen4/q4_load.py"
        files[path] = """\
# Project Maya - qwen4moe
import importlib.util
import runpy
from importlib.machinery import SourceFileLoader
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("server", ROOT / "serve" / "server.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
runpy.run_path(str(ROOT / "serve" / "server.py"))
SourceFileLoader("server2", "serve/server.py").load_module()
exec(compile(open("serve/server.py").read(), "server", "exec"))
runpy.run_module("serve.server")
spec3 = importlib.util.spec_from_file_location("x", Path.home() / "anything.py")
ok = importlib.util.spec_from_file_location("q4gguf", Path(__file__).resolve().parent / "q4gguf.py")
"""
        report = self.check_tree(files, [("R3", path, line_of(files[path], m)) for m in (
            "\"server\", ROOT", "run_path", "SourceFileLoader(\"server2\"", "exec(compile", "run_module",
            "\"x\", Path.home()")])
        # loading a clean-set module by its path is fine
        self.assertNotIn(("R3", path, line_of(files[path], "\"q4gguf\"")),
                         {(v["rule"], v["path"], v["line"]) for v in report["violations"]})

    def test_p6_include_spellings_and_file_names(self):
        files = base_tree()
        files["maya-core/q4_a.cpp"] = "%:include \"maya/core/graph.hpp\"\n"
        files["maya-core/q4_b.cpp"] = "// Project Maya - qwen4moe\n#inc\\\nlude \"maya/core/graph.hpp\"\n"
        files["maya-core/q4_c.cpp"] = "??=include <core/graph.hpp>\n"
        files["maya-core/q4_f_body"] = ("// Project Maya - qwen4moe\n#include \"maya/core/graph.hpp\"\n"
                                           + section(LEGACY_MIX, "float legacy_mix", "return rms"))
        files["maya-core/q4_g.cpp.in"] = "// Project Maya - qwen4moe\n#include \"../src/core/legacy_mix.cpp\"\n"
        files["maya-core/q4_h.cpp"] = "// Project Maya - qwen4moe\n#include \"q4_rows.txt\"\n"
        files["maya-core/q4_rows.txt"] = "#include <core/graph.hpp>\n"
        self.check_tree(files, [
            ("R1", "maya-core/q4_a.cpp", 1),
            ("R1", "maya-core/q4_b.cpp", 2),
            ("R1", "maya-core/q4_c.cpp", 1),
            ("R1", "maya-core/q4_f_body", 2),
            ("R4", "maya-core/q4_f_body", 3),
            ("R1", "maya-core/q4_g.cpp.in", 2),
            ("R1", "maya-core/q4_rows.txt", 1),
        ])

    def test_p7_renamed_copy(self):
        files = base_tree()
        files["maya-core/q4_d.cpp"] = RENAMED_MIX
        report = self.check_tree(files, [("R4", "maya-core/q4_d.cpp", 2)])
        msg = [v["message"] for v in report["violations"] if v["path"] == "maya-core/q4_d.cpp"]
        self.assertTrue(msg and "consistently renamed" in msg[0], msg)

    def test_runner_targets(self):
        files = base_tree()
        cm = "cmake/maya-core.cmake"
        for backend in ("cpu", "cuda", "hip", "sycl"):
            files[cm] += f"add_executable(maya_test_{backend} maya-core/q4_ok.cpp)\n"
        self.check_tree(files, [])
        line = "add_executable(maya_test_other maya-core/q4_ok.cpp)"
        files[cm] += line + "\n"
        self.check_tree(files, [("R2", cm, line_of(files[cm], line))])

    def test_p8_maya_names_in_the_engine_cmake(self):
        cm = "cmake/maya-core.cmake"
        lines = (
            "set(_maya_kernel_dir \"${_q4_src}\")",
            "option(MAYA_Q4_FAST \"faster kernels\" OFF)",
            "set(Q4_MAYA_ROOT \"${_q4_root}\")",
        )
        files = base_tree()
        files[cm] += "".join(ln + "\n" for ln in lines)
        self.check_tree(files, [("R2", cm, line_of(files[cm], ln)) for ln in lines])

    def test_p9_both_banned_words(self):
        files = base_tree()
        files["tests/maya-core/notes.txt"] = f"one\n{WORD1.capitalize()} two\n"
        files["tests/maya-core/notes2.txt"] = f"{WORD2.upper()} wrote this\n"
        files["docs/QWEN4MOE_NOTES.md"] = f"# notes\n\nby {WORD2}\n"
        files[f"tools/qwen4/{WORD2}_notes.txt"] = "nothing\n"
        report = self.check_tree(files, [
            ("R6", "tests/maya-core/notes.txt", 2),
            ("R6", "tests/maya-core/notes2.txt", 1),
            ("R6", "docs/QWEN4MOE_NOTES.md", 3),
            ("R6", "tools/qwen4/<masked>_notes.txt", 0),  # the guard masks the words wherever it prints them
        ])
        printed = json.dumps(report).lower()
        self.assertNotIn(WORD1, printed)
        self.assertNotIn(WORD2, printed)

    def test_p10_vendored_template(self):
        files = base_tree()
        files["tools/qwen4/other_template.jinja"] = TEMPLATE
        self.check_tree(files, [("R5", "tools/qwen4/other_template.jinja", 0)])
        files = base_tree()
        files["tools/qwen4/chat_template.jinja"] = TEMPLATE
        self.check_tree(files, [("R5", "tools/qwen4/chat_template.jinja", 0)])

    def test_controls(self):
        """The cases the guard caught before Step 1's fixes: they must still fail."""
        cm = "cmake/maya-core.cmake"
        files = base_tree()
        files["maya-core/q4_c1.cpp"] = "#include \"maya/core/graph.hpp\"\n"
        files["maya-core/q4_c2.cpp"] = "// Project Maya - qwen4moe\n" + section(LEGACY_MIX, "float acc", "return rms")
        files["tools/qwen4/q4_c3.py"] = "from serve import server\n"
        lines = (
            "link_libraries(maya_glm_core)",
            "target_link_libraries(q4_core PRIVATE $<TARGET_FILE:maya_glm_core>)",
            "set(CMAKE_CXX_FLAGS \"${CMAKE_CXX_FLAGS} -include maya/core/graph.hpp\")",
            "string(CONCAT q4_dep \"maya\" \"_kernels\")\ntarget_link_libraries(q4_core PRIVATE ${q4_dep})",
        )
        files[cm] += "".join(ln + "\n" for ln in lines)
        self.check_tree(files, [
            ("R1", "maya-core/q4_c1.cpp", 1),
            ("R4", "maya-core/q4_c2.cpp", 2),
            ("R3", "tools/qwen4/q4_c3.py", 1),
            ("R2", cm, line_of(files[cm], lines[0])),
            ("R2", cm, line_of(files[cm], lines[1])),
            ("R2", cm, line_of(files[cm], lines[2])),
            ("R2", cm, line_of(files[cm], "${q4_dep})")),
        ])

    def test_sibling_provenance_and_negative_controls(self):
        """Sibling engine files stay in the R4 corpus: only pinned 8-line window digests per exact (clean, sibling)
        pair pass R4, while novel non-shared Mistral code (exact or renamed, in pinned or new files), wrong-file
        copies, renamed copies of exact-only code, transitive legacy copies, compat headers, manifest tampering,
        R1, R2, R3, and L1 all fail."""
        ci_dir = os.path.dirname(GUARD)
        if ci_dir not in sys.path:
            sys.path.insert(0, ci_dir)
        import check_clean as guard_mod

        shared_cpp = (
            "// Project Maya - qwen4moe\n"
            "static int q4_slot_hash(int layer, int expert, int buckets, int salt) {\n"
            "    unsigned v = (unsigned) (layer * 131 + expert * 17 + salt);\n"
            "    v ^= v >> 11;\n"
            "    v *= 2654435761u;\n"
            "    v ^= v >> 7;\n"
            "    if (buckets <= 1) {\n"
            "        return 0;\n"
            "    }\n"
            "    int slot = (int) (v % (unsigned) buckets);\n"
            "    return slot < 0 ? slot + buckets : slot;\n"
            "}\n"
        )
        # Renamed copy of the exact-only verified function (must fail when only exact digests are pinned)
        shared_cpp_renamed = (
            "// Project Maya - qwen4moe\n"
            "static int alt_bucket_id(int lyr, int exp_id, int nb, int seed) {\n"
            "    unsigned h = (unsigned) (lyr * 131 + exp_id * 17 + seed);\n"
            "    h ^= h >> 11;\n"
            "    h *= 2654435761u;\n"
            "    h ^= h >> 7;\n"
            "    if (nb <= 1) {\n"
            "        return 0;\n"
            "    }\n"
            "    int idx = (int) (h % (unsigned) nb);\n"
            "    return idx < 0 ? idx + nb : idx;\n"
            "}\n"
        )
        # A second shared function whose identifiers were renamed in the sibling (exercises verified renamed digests)
        shared_ren_q4 = (
            "static int q4_wrap_idx(int pos, int cap, int step, int tag) {\n"
            "    int cur = pos + step;\n"
            "    if (cur >= cap) {\n"
            "        cur -= cap;\n"
            "    }\n"
            "    int mix = (cur * 7) ^ tag;\n"
            "    if (mix < 0) {\n"
            "        mix = -mix;\n"
            "    }\n"
            "    return mix % (cap > 0 ? cap : 1);\n"
            "}\n"
        )
        shared_ren_nc = (
            "static int nc_wrap_idx(int off, int lim, int inc, int salt) {\n"
            "    int nxt = off + inc;\n"
            "    if (nxt >= lim) {\n"
            "        nxt -= lim;\n"
            "    }\n"
            "    int key = (nxt * 7) ^ salt;\n"
            "    if (key < 0) {\n"
            "        key = -key;\n"
            "    }\n"
            "    return key % (lim > 0 ? lim : 1);\n"
            "}\n"
        )
        novel_nc_cpp = (
            "static float nc_novel_score(const float * src, int n, float bias, int stride) {\n"
            "    float acc = bias;\n"
            "    for (int i = 0; i < n; ++i) {\n"
            "        float v = src[i * stride] * 0.5f + bias;\n"
            "        if (v < -2.0f) {\n"
            "            v = -2.0f;\n"
            "        }\n"
            "        acc += v * v * 0.25f;\n"
            "    }\n"
            "    return acc / (float) (n > 0 ? n : 1);\n"
            "}\n"
        )
        novel_nc_renamed = (
            "static float q4_copied_score(const float * buf, int cnt, float off, int step) {\n"
            "    float sum = off;\n"
            "    for (int j = 0; j < cnt; ++j) {\n"
            "        float u = buf[j * step] * 0.5f + off;\n"
            "        if (u < -2.0f) {\n"
            "            u = -2.0f;\n"
            "        }\n"
            "        sum += u * u * 0.25f;\n"
            "    }\n"
            "    return sum / (float) (cnt > 0 ? cnt : 1);\n"
            "}\n"
        )
        future_nc_cpp = (
            "static int nc_future_stage(int batch, int banks, int active, int cap) {\n"
            "    int span = batch * banks + active;\n"
            "    if (span > cap) {\n"
            "        span = cap - (span & 7);\n"
            "    }\n"
            "    int rem = span % (banks > 0 ? banks : 1);\n"
            "    if (rem < 0) {\n"
            "        rem += banks;\n"
            "    }\n"
            "    return span + rem;\n"
            "}\n"
        )
        shared_py = (
            "def tile_grid(w, h, patch, merge):\n"
            "    step = patch * merge\n"
            "    if step <= 0:\n"
            "        raise ValueError('bad step')\n"
            "    nx = (w + step - 1) // step\n"
            "    ny = (h + step - 1) // step\n"
            "    total = nx * ny\n"
            "    return (nx, ny, total, nx * step, ny * step)\n"
        )
        compat_h = (
            "#pragma once\n"
            "static inline float nc_compat_scale(float x, float lo, float hi, int steps) {\n"
            "    float span = hi - lo;\n"
            "    if (span <= 0.0f || steps <= 0) {\n"
            "        return lo;\n"
            "    }\n"
            "    float norm = (x - lo) / span;\n"
            "    norm = norm < 0.0f ? 0.0f : (norm > 1.0f ? 1.0f : norm);\n"
            "    int q = (int) (norm * (float) steps + 0.5f);\n"
            "    return lo + ((float) q / (float) steps) * span;\n"
            "}\n"
        )
        slot_exact, _ = guard_mod._build_window_digests(shared_cpp, "c")
        _, ren_digests = guard_mod._build_window_digests(shared_ren_q4, "c")
        py_exact, _ = guard_mod._build_window_digests("# Project Maya - qwen4moe\n" + shared_py, "py")
        manifest = {
            "format": 1,
            "anchor_commit": "223fb900e78bd4bca0eb41e987428686c353c1ce",
            "window": guard_mod.WINDOW,
            "pairs": [
                {
                    "clean": "maya-core/q4_slot.cpp",
                    "sibling": "src/nemochonk/nc_slot.cpp",
                    "exact": sorted(slot_exact),
                    "renamed": sorted(ren_digests),
                },
                {
                    "clean": "maya-core/q4_slot.cpp",
                    "sibling": "tests/nemochonk/test_slot.cpp",
                    "exact": sorted(slot_exact),
                    "renamed": [],
                },
                {
                    "clean": "serve/qwen4moe_vision.py",
                    "sibling": "serve/nemochonk_vision.py",
                    "exact": sorted(py_exact),
                    "renamed": [],
                },
            ],
        }
        files = base_tree()
        files[guard_mod.SIBLING_PROVENANCE_FILE] = json.dumps(manifest, indent=2) + "\n"
        files["CMakeLists.txt"] += "add_library(nc_core STATIC src/nemochonk/nc_slot.cpp)\n"
        files["maya-core/q4_slot.cpp"] = shared_cpp + "\n" + shared_ren_q4
        files["serve/qwen4moe_vision.py"] = "# Project Maya - qwen4moe\n" + shared_py
        files["tools/qwen4/make_tiny_gguf.py"] = "# Project Maya - qwen4moe\nTAG = 'q4'\n"
        files["tools/qwen4/vision/make_tiny_hf.py"] = (
            "# Project Maya - qwen4moe\nfrom tools.qwen4 import make_tiny_gguf as T\n"
        )
        files["src/nemochonk/nc_slot.h"] = "#pragma once\nint nc_slot_hash(int a, int b, int c, int d);\n"
        files["src/nemochonk/nc_slot.cpp"] = shared_cpp + "\n" + shared_ren_nc + "\n" + novel_nc_cpp
        files["src/nemochonk/nc_future.cpp"] = future_nc_cpp
        files["tests/nemochonk/test_slot.cpp"] = shared_cpp
        files["serve/nemochonk_vision.py"] = "# Project Maya - nemochonk\n" + shared_py
        files["tools/nemochonk/make_tiny_gguf.py"] = "# Project Maya - nemochonk\nTAG = 'nc'\n"
        files["include/maya/sycl_compat/nemochonk/maya_nc_sycl.h"] = compat_h
        report = self.check_tree(files, [])
        self.assertGreaterEqual(report["stats"].get("R4_verified_shared_exact_windows", 0), 2)
        self.assertGreaterEqual(report["stats"].get("R4_verified_shared_renamed_windows", 0), 1)

        # Negative controls: every prohibited copy or boundary breach must fail
        dirty = dict(files)
        dirty["maya-core/q4_inc_nc.cpp"] = '#include "../src/nemochonk/nc_slot.h"\n'
        cm = "cmake/maya-core.cmake"
        dirty[cm] += (
            "target_link_libraries(q4_core PRIVATE nc_core)\n"
            'target_sources(q4_core PRIVATE "${_q4_root}/src/nemochonk/nc_slot.cpp")\n'
        )
        dirty["tools/qwen4/vision/bad_bare.py"] = "import make_tiny_gguf\n"
        dirty["tools/qwen4/bad_nc_import.py"] = (
            "from serve import nemochonk_vision\n"
            "from tools.nemochonk import make_tiny_gguf\n"
        )
        # 1. Novel non-shared Mistral code copied directly after the verified block in the pinned file pair
        dirty["maya-core/q4_slot.cpp"] = shared_cpp + "\n" + shared_ren_q4 + "\n" + novel_nc_cpp
        # 2. Novel non-shared Mistral code copied with identifiers consistently renamed
        dirty["maya-core/q4_novel_renamed.cpp"] = "// Project Maya - qwen4moe\n" + novel_nc_renamed
        # 3. Novel non-shared Mistral code from a future/unlisted file under src/nemochonk/
        dirty["maya-core/q4_from_future_nc.cpp"] = "// Project Maya - qwen4moe\n" + future_nc_cpp
        # 4. Verified shared code copied into a different clean-set file (not in manifest)
        dirty["maya-core/q4_wrong_dest.cpp"] = shared_cpp
        # 5. Renamed copy of verified exact-only code from tests/nemochonk/test_slot.cpp
        dirty["maya-core/q4_exact_only_renamed.cpp"] = shared_cpp_renamed
        # 6. Transitive legacy copy via src/nemochonk/
        dirty["src/nemochonk/nc_legacy_dup.cpp"] = LEGACY_MIX
        dirty["maya-core/q4_via_nc.cpp"] = "// Project Maya - qwen4moe\n" + section(LEGACY_MIX, "float acc", "return rms")
        # 7. Compat header copy
        dirty["maya-core/q4_nc_compat_copy.cpp"] = "// Project Maya - qwen4moe\n" + compat_h
        self.check_tree(dirty, [
            ("R1", "maya-core/q4_inc_nc.cpp", 1),
            ("R2", cm, line_of(dirty[cm], "PRIVATE nc_core)")),
            ("R2", cm, line_of(dirty[cm], "nc_slot.cpp")),
            ("R3", "tools/qwen4/vision/bad_bare.py", 1),
            ("R3", "tools/qwen4/bad_nc_import.py", 1),
            ("R3", "tools/qwen4/bad_nc_import.py", 2),
            ("R4", "maya-core/q4_slot.cpp", line_of(dirty["maya-core/q4_slot.cpp"], "static float nc_novel_score")),
            ("R4", "maya-core/q4_novel_renamed.cpp", 2),
            ("R4", "maya-core/q4_from_future_nc.cpp", 2),
            ("R4", "maya-core/q4_wrong_dest.cpp", 2),
            ("R4", "maya-core/q4_exact_only_renamed.cpp", 2),
            ("R4", "maya-core/q4_via_nc.cpp", 2),
            ("R4", "maya-core/q4_nc_compat_copy.cpp", 3),
        ])

        # 8. Manifest tampering controls: wildcards, non-sibling paths, compat headers, non-clean paths, empty entries
        tampered = dict(files)
        tampered[guard_mod.SIBLING_PROVENANCE_FILE] = json.dumps({
            "format": 1,
            "anchor_commit": "223fb900e78bd4bca0eb41e987428686c353c1ce",
            "window": guard_mod.WINDOW,
            "pairs": [
                {"clean": "maya-core/q4_slot.cpp", "sibling": "src/nemochonk/*", "exact": sorted(slot_exact), "renamed": []},
                {"clean": "maya-core/q4_slot.cpp", "sibling": "src/core/legacy_mix.cpp", "exact": sorted(slot_exact), "renamed": []},
                {"clean": "maya-core/q4_slot.cpp", "sibling": "include/maya/sycl_compat/nemochonk/maya_nc_sycl.h", "exact": sorted(slot_exact), "renamed": []},
                {"clean": "src/core/legacy_mix.cpp", "sibling": "src/nemochonk/nc_slot.cpp", "exact": sorted(slot_exact), "renamed": []},
                {"clean": "maya-core/q4_slot.cpp", "sibling": "src/nemochonk/nc_slot.cpp", "exact": [], "renamed": []},
            ],
        }) + "\n"
        rep = self.check_tree(tampered, [("R4", guard_mod.SIBLING_PROVENANCE_FILE, 0)])
        manifest_errs = [v for v in rep["violations"] if v["path"] == guard_mod.SIBLING_PROVENANCE_FILE]
        self.assertGreaterEqual(len(manifest_errs), 5, manifest_errs)

        # 9. Exact-only pinned pair must reject a renamed copy pasted into the same clean file
        exact_only_bad = dict(files)
        exact_only_bad["maya-core/q4_slot.cpp"] = shared_cpp + "\n" + shared_cpp_renamed
        self.check_tree(exact_only_bad, [
            ("R4", "maya-core/q4_slot.cpp", line_of(exact_only_bad["maya-core/q4_slot.cpp"], "static int alt_bucket_id")),
        ])


@unittest.skipIf(shutil.which("git") is None, "git is not installed")
class BaseOptionTest(unittest.TestCase):
    def git(self, root, *args):
        env = dict(os.environ, GIT_AUTHOR_NAME="q4 guard test", GIT_AUTHOR_EMAIL="q4guard@example.invalid",
                   GIT_COMMITTER_NAME="q4 guard test", GIT_COMMITTER_EMAIL="q4guard@example.invalid",
                   GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        r = subprocess.run(["git", "-C", root, "-c", "commit.gpgsign=false", *args], capture_output=True, text=True,
                           env=env, timeout=120)
        self.assertEqual(r.returncode, 0, f"git {' '.join(args)}: {r.stderr}")

    def test_base_scans_added_files_and_lists_legacy_changes(self):
        tree = Tree(base_tree())
        try:
            root = tree.root
            self.git(root, "init", "-q")
            self.git(root, "add", "-A")
            self.git(root, "commit", "-qm", "base")
            self.git(root, "tag", "q4base")
            # the PR: a helper outside the plan's patterns that imports Maya's server, and one line in a legacy file
            os.makedirs(os.path.join(root, "scripts"))
            with open(os.path.join(root, "scripts", "probe_helper.py"), "w", encoding="utf-8") as fh:
                fh.write("# Project Maya - qwen4moe\nfrom serve import server\n")
            with open(os.path.join(root, "serve", "server.py"), "a", encoding="utf-8") as fh:
                fh.write("ENGINES = (\"qwen4moe\",)\n")
            self.git(root, "add", "-A")
            self.git(root, "commit", "-qm", "pr")
            r, report = tree.guard()
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(report["listing"], "git")
            r, report = tree.guard("--base", "q4base")
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            found = {(v["rule"], v["path"], v["line"]) for v in report["violations"]}
            self.assertIn(("R3", "scripts/probe_helper.py", 2), found)
            self.assertEqual(report["base"]["added_outside_patterns"], ["scripts/probe_helper.py"])
            self.assertEqual(report["legacy_changes"].get("serve/server.py"), {"added": "1", "removed": "0"})
            r = run_guard("--root", root, "--base", "no-such-ref-q4")
            self.assertEqual(r.returncode, 2)
        finally:
            tree.close()



class OfflineIndex(unittest.TestCase):
    """A source that exists only in the frozen file. No live-tree check can find it."""
    def setUp(self):
        self.tree = Tree(base_tree())
        self.addCleanup(self.tree.close)
        self.addCleanup(sys.path.pop, 0)
        sys.path.insert(0, os.path.dirname(GUARD))
        import check_clean
        import fingerprints
        self.guard = check_clean
        self.fp = fingerprints
        self.target = "models/roundtrip/src/plant.cpp"
        self.source = "deleted/kernel.cpp"
        self.table = [str(i ** 3 + 503) for i in range(64)]

    def source_tree(self, plant, target):
        spec = "docs/maya-core/spec/controls.md"
        with open(os.path.join(ROOT, "maya-core", "LICENSE"), encoding="utf-8") as afh:
            apache_text = afh.read()
        files = {name: apache_text for name in self.guard.ENGINE_LICENSE_COPIES}
        files.update({
            "LICENSE": "MIT License\n",
            "NOTICE": "MayaEngine (maya-core)\nCopyright 2026 Peasant Smith / Project Maya\n",
            "TRADEMARKS.md": "# MayaEngine and Project Maya Trademark Policy\n",
            spec: "# Controls\n",
        })
        if not target.startswith(self.guard.SPEC_DIR):
            plant = "// " + self.guard.ENGINE_SPDX + "\n// Spec: " + spec + "\n" + plant
        files[target] = plant
        return files

    def matches(self, plant, source=LEGACY_MIX, target=None):
        import hashlib
        from unittest.mock import patch
        tree = Tree(self.source_tree(plant, target or self.target))
        self.addCleanup(tree.close)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "index")
            with open(path, "wb") as index:
                index.write(b"{}\n")
                self.fp.write_document(index, self.guard, self.source, source, "c")
            with open(path, "rb") as index:
                pin = hashlib.sha256(index.read()).hexdigest()
            with patch.object(self.guard, "CORPUS_SHA256", pin):
                report = self.guard.run_guard(tree.root, use_git=False, corpus=path)
        return report.violations

    def assert_copy(self, plant, kind, source=LEGACY_MIX):
        self.assertTrue(any(f.rule == "R5" and f.path == self.target and self.source in f.message and kind in f.message
                            for f in self.matches(plant, source)), kind)

    def test_budget_is_per_path_and_per_occurrence(self):
        repo = self.guard.Repo(self.tree.root, use_git=False)
        key = self.fp.digest(b"word", "old wire field")
        repo.baseline = {"serve/web/lib.js": {key.hex(): 1}}
        self.assertFalse(repo.existing("serve/web/new.js", key))
        self.assertTrue(repo.existing("serve/web/lib.js", key))
        self.assertFalse(repo.existing("serve/web/lib.js", key))

    def test_words_after_twenty_existing_matches_still_fail(self):
        rel = "serve/web/compat.js"
        tree = Tree({rel: (WORD1 + "\n") * 21})
        self.addCleanup(tree.close)
        repo = self.guard.Repo(tree.root, use_git=False)
        repo.baseline = {rel: {self.fp.digest(b"word", WORD1).hex(): 20}}
        report = self.guard.Report(tree.root)
        self.guard.check_words(repo, [rel], report)
        self.assertEqual(len(report.waived), 20)
        self.assertEqual([v.line for v in report.violations], [21])

    def test_removing_a_sibling_does_not_change_an_existing_import(self):
        import ast
        rel = "serve/test_qwen4moe_e.py"
        repo = self.guard.Repo(self.tree.root, use_git=False)
        group = ast.parse("from serve import qwen4_tokenizer, server").body[0]
        key = self.fp.import_key(group, group.names[1])
        repo.baseline = {rel: {key.hex(): 1}}
        report = self.guard.Report(self.tree.root)
        self.guard.check_imports(repo, [rel], {rel: "from serve import server\nfrom serve import frontend"}, report)
        self.assertEqual([v.line for v in report.waived], [1])
        self.assertEqual([v.line for v in report.violations], [2])

    def test_clean(self):
        self.assertEqual(self.matches("int independent();\n"), [])

    def test_verbatim(self):
        self.assert_copy("// q4-guard: allow-ref ignored for frozen matches\n" + LEGACY_MIX, "verbatim")

    def test_renamed(self):
        self.assert_copy(LEGACY_MIX.replace("peak", "largest").replace("acc", "total"), "renamed")

    def test_reformatted(self):
        self.assert_copy(" ".join(LEGACY_MIX.splitlines()[2:]), "reformatted")

    def test_constant_table(self):
        self.assert_copy("long grid[] = {" + ", ".join(self.table) + "};", "constant table",
                         "int values[] = {\n" + ",\n".join(self.table) + "\n};")

    def test_spec(self):
        target = "docs/maya-core/spec/ops.md"
        excerpt = LEGACY_MIX.splitlines()[5:9]
        for n in (3, 4):
            hits = self.matches("~~~cpp\n" + "\n".join(excerpt[:n]) + "\n~~~", target=target)
            self.assertEqual(any(f.rule == "R9" and self.source in f.message for f in hits), n == 4)

    def test_missing_or_changed_corpus(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "index")
            missing = run_guard("--root", self.tree.root, "--corpus", path)
            self.assertEqual(missing.returncode, 2)
            self.assertIn("cannot read frozen corpus", missing.stderr)
            with open(path, "wb") as f:
                f.write(b"untrusted")
            changed = run_guard("--root", self.tree.root, "--corpus", path)
            self.assertEqual(changed.returncode, 2)
            self.assertIn("wrong frozen corpus", changed.stderr)

    def test_structural_only_keeps_module_and_new_file_checks(self):
        spec = "docs/maya-core/spec/controls.md"
        header = "// " + self.guard.ENGINE_SPDX + "\n// Spec: " + spec + "\n"
        with open(os.path.join(ROOT, "maya-core", "LICENSE"), encoding="utf-8") as fh:
            apache = fh.read()
        files = dict.fromkeys(self.guard.ENGINE_LICENSE_COPIES, apache)
        files.update({
            "LICENSE": "MIT License\n", "NOTICE": "MayaEngine by Peasant Smith\n",
            "TRADEMARKS.md": "MayaEngine\n", spec: "# Controls\n",
            "maya-core/main.cpp": header + '#include "ds4_policy.h"\n',
            "maya-core/ds4_policy.h": header + "int ds4_policy();\n",
            "models/ds4/impl.h": header + "int impl();\n",
            self.target: header + "int extension();\n",
        })
        tree = Tree(files)
        self.addCleanup(tree.close)
        args = ("--structural-only", "--no-git", "--root", tree.root, "--json")
        clean = run_guard(*args)
        self.assertEqual(clean.returncode, 0, clean.stderr + clean.stdout)
        report = json.loads(clean.stdout)
        self.assertNotIn("corpus_sha256", report["stats"])
        self.assertIn("external fingerprint corpus not provided", " ".join(report["notes"]))

        # A built-in name cannot hide a later module name, nor permit either cross-include.
        with open(os.path.join(tree.root, "maya-core/main.cpp"), "a", encoding="utf-8") as fh:
            fh.write('const char *id = "roundtrip";\n#include "../models/ds4/impl.h"\n')
        with open(os.path.join(tree.root, "models/ds4/impl.h"), "a", encoding="utf-8") as fh:
            fh.write('#include "../../maya-core/ds4_policy.h"\n')
        with open(os.path.join(tree.root, "tests/maya-core/new.py"), "w", encoding="utf-8") as fh:
            fh.write("import gguf\n")
        bad = run_guard(*args)
        self.assertEqual(bad.returncode, 1, bad.stderr + bad.stdout)
        violations = json.loads(bad.stdout)["violations"]
        self.assertEqual({v["message"] for v in violations if v["rule"] == "R7"}, {
            "names model module roundtrip", "core cannot include models/ds4/impl.h",
            "module cannot include maya-core/ds4_policy.h",
        })
        self.assertEqual({v["rule"] for v in violations if v["path"] == "tests/maya-core/new.py"},
                         {"R3", "R8", "L1"})

    def shared_pair(self, *, structural_only, edit=None, duplicate=False, frozen=False):
        import hashlib
        from unittest.mock import patch

        core, tool = self.target, "tools/old.cpp"
        files = self.source_tree(LEGACY_MIX, core)
        files[tool] = LEGACY_MIX
        raw = json.dumps({
            "legacy_headers": {core: hashlib.sha256(files[core].encode()).hexdigest()},
            "support_files": {tool: hashlib.sha256(files[tool].encode()).hexdigest()},
            "test_imports": {},
            "shared_sources": [[core, tool]],
        }).encode()
        if edit:
            files[edit] += "// changed outside the shared block\n"
        if duplicate:
            files["tools/other.cpp"] = LEGACY_MIX
        tree = Tree(files)
        self.addCleanup(tree.close)

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "structural_baseline.json"), "wb") as fh:
                fh.write(raw)
            path = os.path.join(td, "index")
            with open(path, "w+b") as index:
                index.write(b"{}\n")
                if frozen:
                    self.fp.write_document(index, self.guard, "c3aeeefd/" + tool, LEGACY_MIX, "c")
                index.seek(0)
                pin = hashlib.sha256(index.read()).hexdigest()
            with patch.object(self.guard, "__file__", os.path.join(td, "check_clean.py")), \
                    patch.object(self.guard, "STRUCTURAL_BASELINE_SHA256", hashlib.sha256(raw).hexdigest()), \
                    patch.object(self.guard, "CORPUS_SHA256", pin):
                return self.guard.run_guard(tree.root, use_git=False, corpus=path, structural_only=structural_only)

    def test_pinned_shared_pair_passes_in_both_modes(self):
        for structural_only in (True, False):
            with self.subTest(structural_only=structural_only):
                report = self.shared_pair(structural_only=structural_only)
                self.assertEqual(report.violations, [])
                self.assertTrue(any(v.rule == "R4" and "tools/old.cpp" in v.message for v in report.waived))
                self.assertEqual("corpus_sha256" in report.stats, not structural_only)

    def test_changed_shared_pair_fails_in_both_modes(self):
        for structural_only in (True, False):
            for path in (self.target, "tools/old.cpp"):
                with self.subTest(structural_only=structural_only, changed=path):
                    report = self.shared_pair(structural_only=structural_only, edit=path)
                    self.assertTrue(any(v.rule == "R4" and v.path == self.target and "tools/old.cpp" in v.message
                                        for v in report.violations))

    def test_other_copy_fails_in_both_modes(self):
        for structural_only in (True, False):
            with self.subTest(structural_only=structural_only):
                report = self.shared_pair(structural_only=structural_only, duplicate=True)
                self.assertTrue(any(v.rule == "R4" and "tools/old.cpp" in v.message for v in report.waived))
                self.assertTrue(any(v.rule == "R4" and "tools/other.cpp" in v.message for v in report.violations))

    def test_live_pair_never_waives_frozen_fingerprint(self):
        report = self.shared_pair(structural_only=False, frozen=True)
        self.assertTrue(any(v.rule == "R4" and "tools/old.cpp" in v.message for v in report.waived))
        self.assertTrue(any(v.rule == "R4" and "c3aeeefd/tools/old.cpp" in v.message for v in report.violations))

    def test_structural_baseline_is_bound_to_both_paths_and_contents(self):
        import hashlib
        from unittest.mock import patch

        guard = self.guard
        test = "tests/maya-core/test_example.py"
        core = "maya-core/old.cpp"
        tool = "tools/old.cpp"
        files = {test: "import old_tool\n", core: LEGACY_MIX, tool: LEGACY_MIX}
        baseline = {
            "legacy_headers": {name: hashlib.sha256(files[name].encode()).hexdigest() for name in (test, core)},
            "support_files": {tool: hashlib.sha256(LEGACY_MIX.encode()).hexdigest()},
            "test_imports": {test: [1]},
            "shared_sources": [[core, tool]],
        }
        raw = json.dumps(baseline).encode()
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "structural_baseline.json"), "wb") as fh:
                fh.write(raw)
            with patch.object(guard, "__file__", os.path.join(td, "check_clean.py")), \
                    patch.object(guard, "STRUCTURAL_BASELINE_SHA256", hashlib.sha256(raw).hexdigest()):
                def scan(**changes):
                    tree = Tree({**files, **changes})
                    self.addCleanup(tree.close)
                    return guard.run_guard(tree.root, structural_only=True, use_git=False)

                original = scan()
                self.assertEqual({v.rule for v in original.waived}, {"R3", "R4"})
                self.assertFalse(any(v.path in files for v in original.violations))
                edited = scan(**{test: "import another_tool\n", tool: LEGACY_MIX + "// changed\n"})
                self.assertEqual({v.rule for v in edited.violations if v.path == test}, {"R3", "R8", "L1"})
                self.assertTrue(any(v.rule == "R4" and v.path == core for v in edited.violations))
                extra = scan(**{"tools/other.cpp": LEGACY_MIX, "maya-core/new.cpp": LEGACY_MIX})
                self.assertTrue(any(v.rule == "R4" and v.path == core and "tools/other.cpp" in v.message
                                    for v in extra.violations))
                self.assertEqual({v.rule for v in extra.violations if v.path == "maya-core/new.cpp"},
                                 {"R4", "R8", "L1"})

    def test_boundaries(self):
        guard = self.guard
        files = {"maya-core/private.h": "int hidden;\n", "maya-core/main.cpp": 'const char *id = "roundtrip";',
                 self.target: '#include "../../../maya-core/private.h"\n',
                 "models/roundtrip/CMakeLists.txt": "target_link_libraries(maya-model-roundtrip PRIVATE q4_core)\n",
                 "tools/ci/bad.py": "import gguf\n", "maya_app/new.py": "import serve.server\n",
                 "serve/web/bad.js": "// Co-" + "Authored-By: someone\n"}
        tree = Tree(files)
        self.addCleanup(tree.close)
        rep = guard.run_guard(tree.root, use_git=False, fixture=True)
        guard.check_boundary(guard.Repo(tree.root, use_git=False), list(files), files, rep, set())
        hits = {(f.rule, f.path) for f in rep.violations}
        for item in (("R7", self.target), ("R7", "maya-core/main.cpp"), ("R8", self.target), ("L1", self.target),
                     ("R2", "models/roundtrip/CMakeLists.txt"), ("R3", "tools/ci/bad.py"),
                     ("R3", "maya_app/new.py"), ("R6", "serve/web/bad.js")):
            self.assertIn(item, hits)


if __name__ == "__main__":
    unittest.main(verbosity=2)
