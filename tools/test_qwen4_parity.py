#!/usr/bin/env python3
# Project Maya - qwen4moe
"""Tests of tools/qwen4/parity_inventory.py, the parity inventory of maya-qwen4moe (docs/QWEN4MOE_PLAN.md, 3C).

- The repository's own map and docs/qwen4moe/PARITY.md pass --check.
- On a small synthetic tree (a temporary directory): a flag, INFO key, GEN key, setting or branch that one engine
  gains and no row claims fails --check; so does a done row whose test file or flag is missing, a stale or missing
  PARITY.md, two rows claiming an item equally, an exact claim that matches nothing and a missing engine source.
  Rows that are n/a, planned or open pass without a flag, a test or build fields.
- The extraction patterns on small sources.

Run: python3 -m unittest discover -s tools -p "test_qwen4_parity.py"
     python3 -m pytest -q tools/test_qwen4_parity.py
"""

import codecs
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOL_PATH = os.path.join(HERE, "qwen4", "parity_inventory.py")


def _load_tool():
    spec = importlib.util.spec_from_file_location("qwen4_parity_inventory", TOOL_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod        # its dataclasses look their module up while the file runs
    spec.loader.exec_module(mod)
    return mod


P = _load_tool()


def call(*argv):
    """main(argv) in this process: (exit status, what it printed)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = P.main(list(argv))
    return code, out.getvalue()


# ------------------------------------------------------------------------------------------------------------------
# A synthetic tree: six engines, docs/SETTINGS.md, the three branch files, maya-qwen4moe, its test, a plan, a map
# ------------------------------------------------------------------------------------------------------------------

def engine_main(name, flags, gens, lines, extra=()):
    """A tiny C++ main with an argument parser, a GEN parser and protocol lines (no real engine code)."""
    out = ["// synthetic %s main for tools/test_qwen4_parity.py" % name,
           "#include <cstdio>",
           "#include <string>",
           "",
           "static void parse_args(int argc, char **argv) {",
           "    for (int i = 1; i < argc; ++i) {",
           "        const std::string arg = argv[i];"]
    out += ['        if (arg == "%s") continue;' % f for f in flags]
    out += list(extra)
    out += ["    }", "}", "", "static void parse_gen(const std::string &key) {"]
    out += ['    if (key == "%s") return;' % g for g in gens]
    out += ["}", "", "static void hello() {"]
    out += ['    printf("%s\\n");' % ln for ln in lines]
    out += ["}", ""]
    return "\n".join(out)


MAIN = {
    "maya": ("src/program/generate.cpp", ["--serve", "--kv"], ["temperature"], ["INFO engine=maya kv=%s"]),
    "ds4": ("src/ds4/ds4_main.cpp", ["--serve", "--kv", "--eos"], ["temperature", "think_budget"],
            ["INFO engine=ds4 eos=%s", "STAT tok_s=%.2f"]),
    "mm3": ("src/mm3/mm3_main.cpp", ["--serve"], ["temperature"], ["INFO engine=mm3"]),
    "hy4": ("src/hy4/hy4_main.cpp", ["--serve"], ["temperature"], ["INFO engine=hy4"]),
    "ik2": ("src/ik2/ik2_main.cu", ["--serve"], ["temperature", "think_open"], ["INFO engine=ik2"]),
    "ling": ("src/ling/ling_main.cu", ["--serve"], [], ["INFO engine=ling"]),
}

SETTINGS = """# Settings

## Tuning and settings

| Setting | Default | What it does |
| --- | --- | --- |
| `MAYA_GLM_SLOTS` | 4 | conversations kept aside |
| `MAYA_DS4_SLOT_GB` | 8 | the room they take |

## Screens

| Screen | What it shows |
| --- | --- |
| `Models` | the models |
"""

MAYA_PY = '''"""synthetic launcher"""


def server_command(cfg):
    family = cfg.get("family")
    if family == "deepseek":
        return ["maya-ds4"]
    return ["maya"]
'''

SERVER_PY = '''"""synthetic server"""


def engine_args(cfg, args):
    if cfg.get("engine_kind") == "qwen4moe":
        args.append("--serve")
    return args
'''

MODELS_PY = '''"""synthetic models"""


def describe(cfg):
    return "ling" if cfg["family"] == "ling" else "other"
'''

Q4_MAIN = """// synthetic maya-qwen4moe for tools/test_qwen4_parity.py
#include <cstdio>
#include <string>

static void parse_args(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--serve") continue;
        if (arg == "--eos") continue;
    }
}

static void parse_gen(const std::string &key) {
    if (key == "temperature") return;
}

static void hello() {
    printf("INFO engine=maya-qwen4moe eos=%s\\n", "2");
}
"""

PLAN = """# The plan

### A. Engine features (the union)

- [ ] KV formats (`--kv`); the thinking budget (`think_budget`)

### B. Maya integration

- [ ] 5.1d a test that runs `--help`

### C. Parity inventory

The six engines take 3 distinct flags between them (ds4 3, ling 1, ik2 1, hy4 1, mm3 1, maya 2), and
`docs/SETTINGS.md` has about 2 engine-setting rows.
"""

T_SERVE = "tests/qwen4moe/test_serve.cpp"
BUILT = {"cuda": "CPU only", "hip": "CPU only", "sycl": "CPU only", "os": "Linux: CI", "tested_on": "CI"}


def base_rows():
    return [
        dict(id="serve", feature="The server's protocol", covers=["flag:--serve", "key:engine"], status="done",
             qwen4moe=["--serve", "key:engine"], test=[T_SERVE], **BUILT),
        dict(id="end-ids", feature="The end ids", covers=["flag:--eos", "key:eos"], status="done",
             qwen4moe=["--eos", "key:eos"], test=[T_SERVE], **BUILT),
        dict(id="sampling", feature="Sampling per request", covers=["gen:temperature"],
             status="partial: temperature only; the rest is 3A (Sampling)", qwen4moe=["gen:temperature"],
             test=[T_SERVE], **BUILT),
        dict(id="kv-format", feature="KV formats", covers=["flag:--kv", "key:kv"], status="planned: 3A (KV formats)"),
        dict(id="thinking-budget", feature="The thinking budget", covers=["gen:think_budget"],
             status="planned: 3A (Thinking budget)"),
        dict(id="ik2-thinking", feature="ik2's thinking tokens", covers=["gen:ik2/think_*"],
             status="n/a: another model's thinking tokens"),
        dict(id="speed-stat", feature="Decode speed on STAT", covers=["key:tok_s"], status="open: the owner decides"),
        dict(id="slots", feature="Kept conversations", covers=["setting:MAYA_GLM_SLOTS", "setting:MAYA_DS4_*"],
             status="planned: 3A (kept conversations)"),
        dict(id="launcher", feature="maya.py and serve/models.py per family",
             covers=["branch:maya.py:*", "branch:serve/models.py:*"], status="planned: 3B (maya.py)"),
        dict(id="server-args", feature="The server's engine arguments", covers=["branch:serve/server.py:*"],
             status="planned: 3B (serve/server.py)"),
    ]


class Tree:
    def __init__(self, root):
        self.root = root

    def path(self, rel):
        return os.path.join(self.root, rel)

    def write(self, rel, text):
        os.makedirs(os.path.dirname(self.path(rel)), exist_ok=True)
        with open(self.path(rel), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    def read(self, rel):
        with open(self.path(rel), encoding="utf-8") as f:
            return f.read()

    def edit(self, rel, old, new):
        text = self.read(rel)
        if old not in text:
            raise AssertionError("%r is not in %s" % (old, rel))
        self.write(rel, text.replace(old, new, 1))

    def remove(self, rel):
        os.remove(self.path(rel))

    def rows(self):
        return json.loads(self.read(P.MAP_FILE))["rows"]

    def set_rows(self, rows):
        self.write(P.MAP_FILE, json.dumps({"rows": rows}, indent=1) + "\n")

    def add_row(self, **row):
        self.set_rows(self.rows() + [row])

    def check(self):
        return call("--root", self.root, "--check")

    def write_parity(self):
        return call("--root", self.root, "--write")


def make_tree(root):
    t = Tree(root)
    for name, (rel, flags, gens, lines) in MAIN.items():
        t.write(rel, engine_main(name, flags, gens, lines))
    t.write("docs/SETTINGS.md", SETTINGS)
    t.write("maya.py", MAYA_PY)
    t.write("serve/server.py", SERVER_PY)
    t.write("serve/models.py", MODELS_PY)
    t.write("src/qwen4moe/q4_main.cpp", Q4_MAIN)
    t.write(T_SERVE, "// synthetic test\nint main() { return 0; }\n")
    t.write(P.PLAN_DOC, PLAN)
    t.set_rows(base_rows())
    return t


class SyntheticTreeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="q4parity-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.t = make_tree(self.tmp)
        code, out = self.t.write_parity()
        self.assertEqual(code, 0, out)

    def assertClean(self):
        code, out = self.t.check()
        self.assertEqual(code, 0, out)
        self.assertIn("parity: clean", out)
        return out

    def assertFinding(self, pattern):
        code, out = self.t.check()
        self.assertEqual(code, 1, out)
        self.assertRegex(out, pattern)
        self.assertRegex(out, r"parity: \d+ findings?")
        return out

    # --- the tree as made ------------------------------------------------------------------------------------------

    def test_tree_is_clean(self):
        out = self.assertClean()
        self.assertIn("flags: maya 2, ds4 3, mm3 1, hy4 1, ik2 1, ling 1, 3 distinct", out)

    def test_inventory_of_the_tree(self):
        inv = P.build_inventory(self.tmp)
        got = sorted((i.kind, i.name, i.engine) for i in inv.items if i.kind in ("flag", "key", "gen"))
        want = sorted(
            [("flag", "--serve", e) for e in P.ENGINE_NAMES] + [("flag", "--kv", "maya"), ("flag", "--kv", "ds4"),
                                                                ("flag", "--eos", "ds4")] +
            [("key", "engine", e) for e in P.ENGINE_NAMES] + [("key", "kv", "maya"), ("key", "eos", "ds4"),
                                                              ("key", "tok_s", "ds4")] +
            [("gen", "temperature", e) for e in ("maya", "ds4", "mm3", "hy4", "ik2")] +
            [("gen", "think_budget", "ds4"), ("gen", "think_open", "ik2")])
        self.assertEqual(got, want)
        settings = [(i.names, i.engines) for i in inv.items if i.kind == "setting"]
        self.assertEqual(sorted(settings), [(("MAYA_DS4_SLOT_GB",), ("ds4",)), (("MAYA_GLM_SLOTS",), ("maya",))])
        self.assertEqual(inv.settings_unnamed, [])
        branches = sorted((i.name, i.engines) for i in inv.items if i.kind == "branch")
        self.assertEqual(branches, [("maya.py:server_command", ("ds4",)), ("serve/models.py:describe", ("ling",)),
                                    ("serve/server.py:engine_args", ("qwen4moe",))])
        self.assertEqual(sorted(inv.qwen4moe["flag"]), ["--eos", "--serve"])
        self.assertEqual(sorted(inv.qwen4moe["key"]), ["engine", "eos"])
        self.assertEqual(sorted(inv.qwen4moe["gen"]), ["temperature"])
        self.assertEqual(P.plan_figures(self.tmp),
                         {"distinct": 3, "per_engine": {"ds4": 3, "ling": 1, "ik2": 1, "hy4": 1, "mm3": 1, "maya": 2},
                          "settings": 2})

    def test_rows_that_are_na_planned_or_open_pass(self):
        statuses = {r["id"]: r["status"].split(":")[0] for r in self.t.rows()}
        for rid in ("kv-format", "ik2-thinking", "speed-stat"):
            self.assertNotIn("test", next(r for r in self.t.rows() if r["id"] == rid))
        self.assertEqual(set(statuses.values()), {"done", "partial", "planned", "n/a", "open"})
        self.assertClean()
        text = self.t.read(P.OUT_FILE)
        self.assertIn("| `ik2-thinking` |", text)
        self.assertIn("n/a: another model's thinking tokens", text)
        self.assertIn("planned: 3A (KV formats)", text)

    def test_parity_md_is_deterministic_and_says_how_to_regenerate(self):
        first = self.t.read(P.OUT_FILE)
        rows = self.t.rows()
        self.t.set_rows(list(reversed(rows)))
        self.assertEqual(self.t.write_parity()[0], 0)
        self.assertEqual(self.t.read(P.OUT_FILE), first)
        self.assertTrue(first.startswith("# Project Maya - qwen4moe\n"))
        self.assertIn("python3 tools/qwen4/parity_inventory.py --write", first)
        self.assertIsNone(re.search(r"\.(?:py|md|cpp|cu):\d", first), "line numbers in PARITY.md")

    # --- an item no row claims ---------------------------------------------------------------------------------------

    def test_a_new_flag_in_one_engine_fails_until_a_row_claims_it(self):
        self.t.edit("src/hy4/hy4_main.cpp", '        if (arg == "--serve") continue;',
                    '        if (arg == "--serve") continue;\n        if (arg == "--fresh-flag") continue;')
        out = self.assertFinding(r"no row: flag --fresh-flag \(hy4, src/hy4/hy4_main\.cpp:\d+\)")
        self.assertIn("is not what the tool writes", out)
        self.t.add_row(id="fresh", feature="A new hy4 switch", covers=["flag:hy4/--fresh-flag"],
                       status="planned: 3A (KV formats)")
        self.assertEqual(self.t.write_parity()[0], 0)
        self.assertClean()
        self.assertIn("| `--fresh-flag` | hy4 | fresh |", self.t.read(P.OUT_FILE))

    def test_a_new_item_of_each_kind_fails(self):
        cases = (
            ("key", "src/ling/ling_main.cu", 'printf("INFO engine=ling\\n");',
             'printf("INFO engine=ling\\n");\n    printf("INFO fresh_key=%d\\n", 1);', r"no row: key fresh_key \(ling"),
            ("gen", "src/mm3/mm3_main.cpp", '    if (key == "temperature") return;',
             '    if (key == "temperature") return;\n    if (key == "fresh_gen") return;',
             r"no row: gen fresh_gen \(mm3"),
            ("setting", "docs/SETTINGS.md", "| `MAYA_GLM_SLOTS` | 4 | conversations kept aside |",
             "| `MAYA_GLM_SLOTS` | 4 | conversations kept aside |\n| `MAYA_FRESH_SETTING` | off | new |",
             r"no row: setting MAYA_FRESH_SETTING \(shared, docs/SETTINGS\.md:\d+\)"),
            ("branch", "serve/server.py", "    return args\n",
             "    return args\n\n\ndef fresh(cfg):\n    return cfg.engine_kind == \"ling\"\n",
             r'no row: branch serve/server\.py:fresh \(server, serve/server\.py:\d+\) - cfg\.engine_kind == "ling" '
             r'\[engine_kind\]'),
        )
        for kind, rel, old, new, pattern in cases:
            with self.subTest(kind=kind):
                before = self.t.read(rel)
                rows = self.t.rows()
                if kind == "branch":        # the server's row claims serve/server.py:engine_args only here
                    self.t.set_rows([dict(r, covers=["branch:serve/server.py:engine_args"])
                                     if r["id"] == "server-args" else r for r in rows])
                self.t.edit(rel, old, new)
                self.assertFinding(pattern)
                self.t.write(rel, before)
                self.t.set_rows(rows)
                self.assertClean()

    # --- done and partial rows ---------------------------------------------------------------------------------------

    def test_a_done_row_whose_test_is_missing_fails(self):
        self.t.remove(T_SERVE)
        out = self.assertFinding(r'row "serve" says done but: its test tests/qwen4moe/test_serve\.cpp does not exist')
        self.assertIn('row "end-ids" says done but', out)
        self.assertIn('row "sampling" says partial but', out)

    def test_a_done_row_whose_flag_is_gone_fails(self):
        self.t.edit("src/qwen4moe/q4_main.cpp", '        if (arg == "--eos") continue;',
                    '        // if (arg == "--eos") continue;')
        self.assertFinding(r'row "end-ids" says done but: --eos is not a flag in src/qwen4moe')

    def test_a_done_row_whose_key_or_gen_key_is_gone_fails(self):
        self.t.edit("src/qwen4moe/q4_main.cpp", "eos=%s", "eos_ids=%s")
        self.assertFinding(r'row "end-ids" says done but: INFO / STAT key eos= is not in src/qwen4moe')
        self.t.edit("src/qwen4moe/q4_main.cpp", "eos_ids=%s", "eos=%s")
        self.t.edit("src/qwen4moe/q4_main.cpp", '"temperature"', '"temp"')
        self.assertFinding(r'row "sampling" says partial but: GEN key "temperature" is not in src/qwen4moe')

    def test_a_name_left_only_in_another_literal_fails(self):
        # the INFO key and the GEN key are gone but "eos=" and "temperature" survive in other string literals: a done
        # row is checked against the extracted names, not a text search
        self.t.edit("src/qwen4moe/q4_main.cpp", "INFO engine=maya-qwen4moe eos=%s", "INFO engine=maya-qwen4moe")
        self.t.edit("src/qwen4moe/q4_main.cpp", "static void hello() {",
                    'static const char *usage = "the end ids: eos=%s";\nstatic void hello() {')
        self.assertFinding(r'row "end-ids" says done but: INFO / STAT key eos= is not in src/qwen4moe')
        self.t.edit("src/qwen4moe/q4_main.cpp", '    if (key == "temperature") return;',
                    '    if (key == "temp") return;\n    printf("%s\\n", "temperature");')
        self.assertFinding(r'row "sampling" says partial but: GEN key "temperature" is not in src/qwen4moe')

    def test_planned_and_open_rows_are_not_checked_like_done(self):
        rows = self.t.rows()
        for r in rows:
            if r["id"] in ("kv-format", "speed-stat"):
                r.update(qwen4moe=["--absent-flag", "key:absent_key", "gen:absent_gen"],
                         test=["tests/qwen4moe/absent_test.cpp"])
        self.t.set_rows(rows)
        self.t.write_parity()
        code, out = self.t.check()
        self.assertEqual(code, 0, out)
        self.assertIn("parity: clean", out)

    def test_code_and_file_providers(self):
        rows = self.t.rows()
        for r in rows:
            if r["id"] == "server-args":
                r.update(status="done", qwen4moe=["code:serve/server.py:qwen4moe", "file:serve/models.py"],
                         test=[T_SERVE], **BUILT)
        self.t.set_rows(rows)
        self.t.write_parity()
        self.assertClean()
        for r in rows:
            if r["id"] == "server-args":
                r["qwen4moe"] = ["code:serve/server.py:qwen5", "file:serve/qwen4_missing.py"]
        self.t.set_rows(rows)
        out = self.assertFinding(r"'qwen5' is not in serve/server\.py")
        self.assertIn("serve/qwen4_missing.py does not exist", out)

    def test_done_needs_its_names_test_and_build_fields(self):
        rows = self.t.rows()
        for r in rows:
            if r["id"] == "serve":
                del r["test"], r["cuda"]
        self.t.set_rows(rows)
        out = self.assertFinding(r'"serve"\): done without "test"')
        self.assertIn("done without 'cuda'", out)

    # --- the map's own rules ---------------------------------------------------------------------------------------

    def test_status_texts(self):
        cases = (("planned: later", "planned without a plan item"),
                 ("n/a:", '"n/a" needs its text after the colon'),
                 ("maybe", "is not done, partial: ..., planned: ..., open: ... or n/a"),
                 ("planned: 9.9 (no such step)", "plan item 9.9 is not a step of docs/QWEN4MOE_PLAN.md"))
        rows = self.t.rows()
        for status, message in cases:
            with self.subTest(status=status):
                self.t.set_rows([dict(r, status=status) if r["id"] == "kv-format" else r for r in rows])
                self.assertFinding(re.escape(message))
        self.t.set_rows([dict(r, status="planned: 5.1d (the test of --help)") if r["id"] == "kv-format" else r
                         for r in rows])
        self.t.write_parity()
        self.assertClean()

    def test_two_rows_claiming_an_item_equally_fail_and_the_more_specific_claim_wins(self):
        self.t.add_row(id="kv-again", feature="KV again", covers=["flag:--kv"], status="planned: 3A (KV formats)")
        self.assertFinding(r'two rows claim flag --kv \(src/(?:program/generate|ds4/ds4_main)\.cpp:\d+\) equally: '
                           r'"kv-format" \(flag:--kv\), "kv-again" \(flag:--kv\)')
        rows = self.t.rows()
        rows[-1]["covers"] = ["flag:ds4/--kv"]
        self.t.set_rows(rows)
        self.t.write_parity()
        self.assertClean()
        inv, _, owner, _, _, _ = P.run(self.tmp)
        got = sorted((i.engine, owner[i].row) for i in inv.items if i.kind == "flag" and i.name == "--kv")
        self.assertEqual(got, [("ds4", "kv-again"), ("maya", "kv-format")])

    def test_an_exact_claim_that_matches_nothing_fails_and_a_pattern_warns(self):
        rows = self.t.rows()
        self.t.set_rows([dict(r, covers=r["covers"] + ["flag:--gone"]) if r["id"] == "kv-format" else r
                         for r in rows])
        self.assertFinding(r'row "kv-format": flag:--gone matches no item')
        self.t.set_rows([dict(r, covers=r["covers"] + ["flag:--gone-*"]) if r["id"] == "kv-format" else r
                         for r in rows])
        out = self.assertClean()
        self.assertIn('parity: warning: row "kv-format": flag:--gone-* matches no item (a pattern)', out)

    def test_a_malformed_map_fails(self):
        cases = ((lambda r: dict(r, covers=[]), "no covers list"),
                 (lambda r: dict(r, covers=["--kv"]), "is not kind:pattern"),
                 (lambda r: dict(r, colour="red"), "unknown field 'colour'"),
                 (lambda r: dict(r, id="KV Format"), "is not a lower-case word with dashes"))
        rows = self.t.rows()
        for change, message in cases:
            with self.subTest(message=message):
                self.t.set_rows([change(r) if r["id"] == "kv-format" else r for r in rows])
                self.assertFinding(re.escape(message))
        self.t.write(P.MAP_FILE, "{ not json")
        self.assertFinding("is not valid JSON")

    # --- PARITY.md and the sources -----------------------------------------------------------------------------------

    def test_a_stale_or_missing_parity_md_fails(self):
        self.t.write(P.OUT_FILE, self.t.read(P.OUT_FILE) + "a line by hand\n")
        self.assertFinding(r"docs/qwen4moe/PARITY\.md is not what the tool writes: run python3 "
                           r"tools/qwen4/parity_inventory\.py --write \(1 lines differ")
        self.t.remove(P.OUT_FILE)
        self.assertFinding(r"docs/qwen4moe/PARITY\.md is not what the tool writes")

    def test_a_status_change_makes_parity_md_stale(self):
        rows = self.t.rows()
        self.t.set_rows([dict(r, status="planned: 3A (Sampling)") if r["id"] == "speed-stat" else r for r in rows])
        self.assertFinding(r"PARITY\.md is not what the tool writes")

    def test_an_edit_that_only_moves_lines_keeps_parity_md(self):
        self.t.edit("maya.py", '"""synthetic launcher"""\n', '"""synthetic launcher"""\n\nVERSION = 1\n\n')
        self.t.edit("docs/SETTINGS.md", "# Settings\n", "# Settings\n\nMore words before the tables.\n")
        self.assertClean()

    def test_qwen4_doc_only_allows_claimed_other_engine_setting_and_catches_qwen4_drift(self):
        # Adding a ds4 setting already covered by setting:MAYA_DS4_* drifts sections 1/3/4 of PARITY.md;
        # strict --check catches it, --qwen4-doc-only allows it so unrelated engine PRs stay green.
        self.t.edit("docs/SETTINGS.md", "| `MAYA_DS4_SLOT_GB` | 8 | the room they take |\n",
                    "| `MAYA_DS4_SLOT_GB` | 8 | the room they take |\n"
                    "| `MAYA_DS4_EXTRA_OPT` | 0 | another ds4 knob |\n")
        self.assertFinding(r"PARITY\.md is not what the tool writes")
        code, out = call("--root", self.tmp, "--check", "--qwen4-doc-only")
        self.assertEqual(code, 0, out)
        # An unclaimed setting still fails --qwen4-doc-only.
        self.t.edit("docs/SETTINGS.md", "| `MAYA_DS4_EXTRA_OPT` | 0 | another ds4 knob |\n",
                    "| `MAYA_DS4_EXTRA_OPT` | 0 | another ds4 knob |\n"
                    "| `UNCLAIMED_KNOB` | 0 | no row claims this |\n")
        code, out = call("--root", self.tmp, "--check", "--qwen4-doc-only")
        self.assertEqual(code, 1, out)
        self.assertIn("no row: setting UNCLAIMED_KNOB", out)
        self.t.edit("docs/SETTINGS.md", "| `UNCLAIMED_KNOB` | 0 | no row claims this |\n", "")
        # A change to parity_map.json (section 2) still fails --qwen4-doc-only until --write is run.
        rows = self.t.rows()
        self.t.set_rows([dict(r, status="planned: 3A (Sampling)") if r["id"] == "speed-stat" else r for r in rows])
        code, out = call("--root", self.tmp, "--check", "--qwen4-doc-only")
        self.assertEqual(code, 1, out)
        self.assertIn("PARITY.md is not what the tool writes", out)

    def test_a_missing_engine_source_fails(self):
        self.t.remove("src/ling/ling_main.cu")
        self.assertFinding(r"source missing: src/ling/ling_main\.cu \(engine ling\)")

    def test_the_command_line(self):
        cmd = [sys.executable, TOOL_PATH, "--root", self.tmp]
        r = subprocess.run(cmd + ["--check"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.t.remove(T_SERVE)
        r = subprocess.run(cmd + ["--check"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, "without --check the findings are printed, the status is 0")
        self.assertIn("does not exist", r.stdout)
        r = subprocess.run([sys.executable, TOOL_PATH, "--root", os.path.join(self.tmp, "nowhere"), "--check"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2)

    def test_json(self):
        code, out = call("--root", self.tmp, "--json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        flag = [i for i in data["items"] if i["kind"] == "flag" and i["name"] == "--eos"]
        self.assertEqual(len(flag), 1)
        self.assertEqual(flag[0]["row"], "end-ids")
        self.assertRegex(flag[0]["where"], r"^src/ds4/ds4_main\.cpp:\d+$")


# ------------------------------------------------------------------------------------------------------------------
# The extraction patterns
# ------------------------------------------------------------------------------------------------------------------

class PatternTest(unittest.TestCase):
    def test_flags(self):
        src = P.CSource("\n".join([
            'void parse(const std::string &a, const std::string &b) {',
            '    if (a == "-h" || a == "--help") help();',
            '    if (a == "-v") verbose();',
            '    // if (a == "--old-flag") old();',
            '    /* if (a == "--older-flag") old(); */',
            '    if (b.find("--not-a-test") == 0) other();',
            '    else if (a == "--ctx" || a == "--max-context") ctx();',
            '    const char *usage = "use --usage-only";',
            '}']))
        flags = P.flags_of(src)
        self.assertEqual(sorted(flags), ["--ctx", "--help", "--max-context"])
        self.assertEqual(flags["--help"], (2, ("-h",)))
        self.assertEqual(flags["--max-context"], (7, ("--ctx",)))

    def test_gen_keys(self):
        src = P.CSource('void g(const std::string &k, const std::string &key) {\n'
                        '    if (k == "temperature") t();\n    if (key == "top_p") p();\n'
                        '    if (name == "not_gen") n();\n}\n')
        self.assertEqual(P.gen_keys_of(src), {"temperature": 2, "top_p": 3})

    def test_info_and_stat_keys(self):
        text = "\n".join([
            'static void info() {',
            '    std::string s = "INFO engine=x ctx=" + std::to_string(n);',
            '    s += " extra=1";',
            '    printf("%s\\n", s.c_str());',
            '    fprintf(stderr, "INFO debug_only=%d\\n", 1);',
            '}',
            'static void stat() {',
            '    printf("STAT tok_s=%.2f ms_tok=%.1f\\n", a, b);',
            '    printf("%s=%d\\n", name, v);',
            '}',
            'static void other() {',
            '    log(" lonely=1");',
            '}'])
        found, dynamic = P.info_stat_keys(P.CSource(text))
        got = sorted((kind, key) for kind, key, _ in found)
        self.assertEqual(got, [("INFO", "ctx"), ("INFO", "engine"), ("STAT", "ms_tok"), ("STAT", "tok_s"),
                               ("fragment", "extra")])
        self.assertEqual(dynamic, [])

    def test_settings_rows(self):
        text = "\n".join([
            "## DeepSeek: the CPU lane",
            "",
            "| Variable | Default | What |",
            "| --- | --- | --- |",
            "| `MAYA_A`, `MAYA_B` | 1 | two names in one row |",
            "| `--cpu-threads` | auto | a flag |",
            '| `"thinking_budget"` | - | a config key |',
            "| the screen | - | no name |",
            "",
            "| Screen | What |",
            "| --- | --- |",
            "| `MAYA_NOT_A_SETTING` | a screen's table |"])
        items, unnamed = P.settings_rows(text)
        self.assertEqual([i.names for i in items], [("MAYA_A", "MAYA_B"), ("--cpu-threads",), ('"thinking_budget"',)])
        self.assertEqual([i.engines for i in items], [("ds4",)] * 3)
        self.assertEqual([i.where for i in items], ["docs/SETTINGS.md:5", "docs/SETTINGS.md:6", "docs/SETTINGS.md:7"])
        self.assertEqual(unnamed, ["the screen"])

    def test_branches(self):
        text = "\n".join([
            'KINDS = ("maya-ds4", "maya-ling")',
            '',
            'class Engine:',
            '    def start(self, cfg):',
            '        fam = self.family',
            '        if fam in ("deepseek", "minimax") and cfg.ok:',
            '            pass',
            '        exe = "maya-ik2" if cfg.engine_kind == "ik2" else "maya"',
            '        assert cfg["family"] != "hy4"',
            '        return [x for x in cfg.items if x.family == "ling"]',
            '',
            'def pick(name):',
            '    if name.startswith("maya-qwen4moe"):',
            '        return 1',
            '    return TABLE.get(cfg.family)',
            '',
            'def unrelated(x):',
            '    if x == "deepseek":',
            '        return 2'])
        items = P.branches_of(text, "maya.py")
        got = [(i.where, i.name, i.engines) for i in items]
        self.assertEqual(got, [("maya.py:6", "maya.py:Engine.start", ("ds4", "mm3")),
                               ("maya.py:8", "maya.py:Engine.start", ("ik2",)),
                               ("maya.py:9", "maya.py:Engine.start", ("hy4",)),
                               ("maya.py:10", "maya.py:Engine.start", ("ling",)),
                               ("maya.py:13", "maya.py:pick", ("qwen4moe",)),
                               ("maya.py:15", "maya.py:pick", ())])
        self.assertTrue(items[0].detail.startswith('fam in ("deepseek", "minimax") and cfg.ok [family]'))
        self.assertTrue(items[4].detail.endswith("[program]"))
        self.assertTrue(items[5].detail.endswith("[lookup]"))

    def test_masked_words(self):
        for rot in ("fgengn", "pynhqr"):
            word = codecs.decode(rot, "rot_13")
            for w in (word, word.upper(), word.capitalize()):
                self.assertEqual(P.mask("a %sClient b" % w), "a <masked>Client b")


# ------------------------------------------------------------------------------------------------------------------
# The repository itself
# ------------------------------------------------------------------------------------------------------------------

@unittest.skipUnless(os.path.isfile(os.path.join(ROOT, P.MAP_FILE)) and
                     os.path.isfile(os.path.join(ROOT, P.ENGINES[0][1])), "not a full Project Maya tree")
class RepositoryTest(unittest.TestCase):
    def test_check_passes_on_the_tree(self):
        code, out = call("--root", ROOT, "--check", "--qwen4-doc-only")
        self.assertEqual(code, 0, "run python3 tools/qwen4/parity_inventory.py, fix the map or run it with "
                                  "--write:\n" + out)
        self.assertIn("parity: clean", out)
        # 3A against the rows the other way: a 3A item that no row cites is listed in section 6
        rows = P.load_map(ROOT, P.MAP_FILE)[0]
        uncited = P.uncited_3a_items(ROOT, rows)
        self.assertIn("fit planner `tools/qwen4moe_fit.py`", uncited)
        self.assertNotIn("CUDA graphs for decode", uncited)
        self.assertLess(len(uncited), len(P.plan_3a_items(ROOT)))
        with open(os.path.join(ROOT, P.OUT_FILE), encoding="utf-8") as f:
            self.assertIn("- fit planner `tools/qwen4moe_fit.py`", f.read())
        words = re.compile("|".join(codecs.decode(w, "rot_13") for w in ("fgengn", "pynhqr")), re.I)
        for rel in (P.OUT_FILE, P.MAP_FILE):
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                self.assertIsNone(words.search(f.read()), rel)


if __name__ == "__main__":
    unittest.main()
