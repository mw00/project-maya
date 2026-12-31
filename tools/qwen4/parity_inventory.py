#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the maya-core command-line and serving interface against its parity map.

Every exported flag, INFO/STAT key and GEN parameter must have one owner.
The map links each group to its implementation and regression tests. Use
--write to refresh the documentation after reviewing an interface change.
Archived pre-v2 maps can also be audited against their original source trees.
"""

from __future__ import annotations

import argparse
import ast
import bisect
import codecs
import difflib
import fnmatch
import json
import os
import re
import sys
from dataclasses import dataclass, field

# ------------------------------------------------------------------------------------------------------------------
# Where things are
# ------------------------------------------------------------------------------------------------------------------

# engine name, its main file (the argument parser and the GEN keys), the tree whose literals hold its INFO / STAT lines
ENGINES = (
    ("maya", "src/program/generate.cpp", "src/program"),
    ("ds4", "src/ds4/ds4_main.cpp", "src/ds4"),
    ("mm3", "src/mm3/mm3_main.cpp", "src/mm3"),
    ("hy4", "src/hy4/hy4_main.cpp", "src/hy4"),
    ("ik2", "src/ik2/ik2_main.cu", "src/ik2"),
    ("ling", "src/ling/ling_main.cu", "src/ling"),
)
ENGINE_NAMES = tuple(e[0] for e in ENGINES)
QWEN4MOE_SRC = "maya-core"
BRANCH_FILES = ("maya.py", "serve/server.py", "serve/models.py")
SETTINGS_DOC = "docs/SETTINGS.md"
PLAN_DOC = "docs/QWEN4MOE_PLAN.md"
MAP_FILE = "tools/qwen4/parity_map.json"
OUT_FILE = "docs/maya-core/PARITY.md"
TOOL = "tools/qwen4/parity_inventory.py"

C_EXTS = (".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hh", ".hpp", ".hxx", ".inc", ".inl", ".hip")
KINDS = ("flag", "key", "gen", "setting", "branch")
STATUSES = ("done", "partial", "planned", "open", "n/a")

# the model families and engine kinds the launcher and server name, as engines
FAMILY_ENGINE = {
    "deepseek": "ds4", "ds4": "ds4", "minimax": "mm3", "mm3": "mm3",
    "hy4": "hy4", "hy4-q4": "hy4", "ik2": "ik2", "ling": "ling",
    "glm": "maya", "glm-fast": "maya", "qwen": "maya", "maya": "maya",
    "qwen4moe": "qwen4moe", "maya-core": "qwen4moe",
}
# Recognize executable aliases when inspecting an archived pre-v2 map.
for _family in (*ENGINE_NAMES[1:], "qwen4moe"):
    FAMILY_ENGINE["maya-" + _family] = _family
ENGINE_EXES = tuple(name for name in FAMILY_ENGINE if name.startswith("maya-"))

# docs/SETTINGS.md: whose setting a row is - by the variable's prefix first, else by the section it is in
SETTING_PREFIX_ENGINE = (
    ("MAYA_GLM_", "maya"), ("MAYA_QWEN", "maya"), ("MAYA_DS4_", "ds4"), ("DS4_", "ds4"), ("MAYA_MM3_", "mm3"),
    ("MM3_", "mm3"), ("MAYA_HY4_", "hy4"), ("HY4_", "hy4"), ("MAYA_IK2_", "ik2"), ("IK2_", "ik2"),
    ("MAYA_LING_", "ling"), ("LING_", "ling"),
)
SETTING_SECTION_ENGINE = (
    ("DeepSeek", "ds4"), ("MiniMax", "mm3"), ("Hy4", "hy4"), ("Inkling", "ik2"), ("Ling", "ling"),
    ("Qwen-3.8", "maya"), ("GLM", "maya"),
)
SETTING_TABLE_HEADS = ("setting", "settings", "variable", "variables", "option", "options", "argument",
                       "arguments", "environment variable", "key", "flag")

# words that never go into a file this tool writes (rot13, so that this file does not spell them either)
_MASKED_ROT13 = ("fgengn", "pynhqr")
_MASK_RE = re.compile("|".join(re.escape(codecs.decode(w, "rot_13")) for w in _MASKED_ROT13), re.I)


def mask(text):
    return _MASK_RE.sub("<masked>", text)


# ------------------------------------------------------------------------------------------------------------------
# The items
# ------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Item:
    kind: str           # flag | key | gen | setting | branch
    name: str           # "--kv", "tok_s", "temperature", "MAYA_GLM_SPLIT", "maya.py:server_command"
    engine: str         # an engine of ENGINE_NAMES, "shared" (a setting), "server" (a branch)
    where: str          # file:line
    detail: str = ""    # key: INFO / STAT / fragment; setting: the section; branch: the condition
    names: tuple = ()   # what a claim is matched against (a setting row: every name in its first cell)
    engines: tuple = () # a branch: the engines its condition names; a setting: its engine(s)

    def ident(self):
        return "%s %s" % (self.kind, self.name)


@dataclass
class Inventory:
    items: list = field(default_factory=list)
    dynamic: list = field(default_factory=list)     # (engine, where, text): keys this tool cannot name
    qwen4moe: dict = field(default_factory=dict)    # flags / keys / gen of maya-core itself
    settings_unnamed: list = field(default_factory=list)   # the first cells of setting rows that name none
    problems: list = field(default_factory=list)    # sources missing or unreadable


def read_text(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
        return f.read()


def walk_files(root, rel_dir, exts):
    out = []
    base = os.path.join(root, rel_dir)
    for d, dirs, files in os.walk(base):
        dirs.sort()
        for fn in sorted(files):
            if fn.endswith(exts):
                out.append(os.path.relpath(os.path.join(d, fn), root).replace(os.sep, "/"))
    return out


# --- C and C++ sources: string literals, comments and braces --------------------------------------------------------

_C_TOKEN = re.compile(
    r'(?=[/RuUL"\'{}])'                 # the first characters, so that the search skips the rest quickly
    r'(?:(?P<lc>//[^\n]*)'
    r'|(?P<bc>/\*.*?\*/)'
    r'|(?P<raw>\bR"(?P<delim>[^()\\\s"]{0,16})\((?P<rawbody>.*?)\)(?P=delim)")'
    r'|(?P<str>(?:\bu8|\bu|\bU|\bL)?"(?P<body>(?:\\.|[^"\\\n])*)")'
    r"|(?P<chr>'(?:\\.|[^'\\\n])+')"
    r'|(?P<brace>[{}]))',
    re.S)
_GAP_COMMENTS = re.compile(r'//[^\n]*|/\*.*?\*/', re.S)
_GAP_JOINS = re.compile(r'\s*(?:[A-Z_][A-Z0-9_]*\s*)*')
_CONTROL_WORDS = frozenset(("if", "for", "while", "switch", "catch", "return", "sizeof", "decltype", "alignof",
                            "defined", "static_assert"))
_TRAILING_QUALIFIERS = re.compile(r'(?:\s*(?:\b(?:const|noexcept|override|final|mutable|volatile)\b|&&|&'
                                  r'|->\s*[\w:<>,*& ]+))+\s*$')
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "0": "", "\\": "\\", '"': '"', "'": "'"}


def _opens_function(text, pos):
    """Whether the '{' at pos, outside every function, opens a function's body: `name(...) [qualifiers] {`
    (a namespace, a class, an enum or an initializer does not)."""
    before = _GAP_COMMENTS.sub(" ", text[max(0, pos - 800):pos]).rstrip()
    before = _TRAILING_QUALIFIERS.sub("", before).rstrip()
    if not before.endswith(")"):
        return False
    depth = 0
    for i in range(len(before) - 1, -1, -1):
        c = before[i]
        if c == ")":
            depth += 1
        elif c == "(":
            depth -= 1
            if depth == 0:
                m = re.search(r'([A-Za-z_]\w*)\s*$', before[:i])
                return not (m and m.group(1) in _CONTROL_WORDS)
    return False


def _unescape(body):
    return re.sub(r'\\(.)', lambda m: _ESCAPES.get(m.group(1), m.group(1)), body)


@dataclass
class Literal:
    line: int
    text: str           # the concatenated literal, escapes resolved; a macro between two pieces is "%M"
    region: int         # the outermost function it is in (lambdas are part of it); 0: outside every function
    before: str         # the code just before it (what it is passed to)


class CSource:
    """One C / C++ / CUDA file: its code without comments (newlines kept) and its string literals."""

    def __init__(self, text):
        self.text = text
        self._nl = [m.start() for m in re.finditer("\n", text)]
        self.literals = []
        code = []
        last = 0
        group = None
        stack = []
        fn_depth = 0       # braces open inside the current outermost function, its own included
        region = 0
        n_regions = 0
        for m in _C_TOKEN.finditer(text):
            kind = m.lastgroup
            if kind in ("lc", "bc"):
                code.append(text[last:m.start()])
                c = m.group(0)
                code.append(re.sub(r'[^\n]', " ", c) if "\n" in c else " " * len(c))
                last = m.end()
                continue
            if kind == "brace":
                group = None
                if m.group(0) == "{":
                    fn = fn_depth == 0 and _opens_function(text, m.start())
                    stack.append(fn)
                    if fn:
                        fn_depth = 1
                        n_regions += 1
                        region = n_regions
                    elif fn_depth:
                        fn_depth += 1
                elif stack:
                    stack.pop()
                    if fn_depth:
                        fn_depth -= 1
                        if fn_depth == 0:
                            region = 0
                continue
            if kind == "chr":
                group = None
                continue
            body = m.group("rawbody") if kind == "raw" else _unescape(m.group("body"))
            if group is not None:
                gap = _GAP_COMMENTS.sub(" ", text[group[1]:m.start()])
                if _GAP_JOINS.fullmatch(gap):
                    macros = re.findall(r'[A-Z_][A-Z0-9_]*', gap)
                    group[0].text += "%M" * len(macros) + body
                    group[1] = m.end()
                    continue
            lit = Literal(self.line_of(m.start()), body, region, text[max(0, m.start() - 80):m.start()])
            self.literals.append(lit)
            group = [lit, m.end()]
        code.append(text[last:])
        self.code = "".join(code)

    def line_of(self, pos):
        return bisect.bisect_left(self._nl, pos) + 1


_FLAG_TEST = re.compile(r'\b[A-Za-z_]\w*\s*==\s*"(-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*)"')
_GEN_TEST = re.compile(r'\b(?:k|key)\s*==\s*"([a-z][a-z0-9_]*)"')
_KEY_WORD = re.compile(r'^([a-z][a-z0-9_]*)=')
_DYNAMIC_KEY = re.compile(r'^%[-+ #0-9.]*[a-zA-Z]+=')
_FRAGMENT = re.compile(r'\s*[a-z][a-z0-9_]*=\S*(?:\s+[a-z][a-z0-9_]*=\S*)*\s*')
_STDERR = re.compile(r'(?:fprintf\s*\(\s*stderr\s*,|cerr\s*<<)\s*$')
# a file without this has no INFO / STAT line: an INFO or STAT word that starts a literal or a line in one
_MAY_HAVE_LINES = re.compile(r'(?:"|\\n|\(|\n)(?:INFO |STAT[ "\\)\n])')


def flags_of(src):
    """{--flag: (line, aliases)} from the parser's tests; aliases: the other flags of the same test line (a
    one-dash flag such as -h is only ever an alias)."""
    by_line = {}
    for m in _FLAG_TEST.finditer(src.code):
        by_line.setdefault(src.line_of(m.start()), []).append(m.group(1))
    out = {}
    for line in sorted(by_line):
        names = by_line[line]
        for f in names:
            if f.startswith("--") and f not in out:
                out[f] = (line, tuple(sorted(set(n for n in names if n != f))))
    return out


def gen_keys_of(src):
    out = {}
    for m in _GEN_TEST.finditer(src.code):
        out.setdefault(m.group(1), src.line_of(m.start()))
    return out


def line_keys(line):
    """The key=value words of one protocol line: (keys, dynamic words)."""
    keys, dyn = [], []
    for w in line.split():
        m = _KEY_WORD.match(w)
        if m:
            keys.append(m.group(1))
        elif _DYNAMIC_KEY.match(w):
            dyn.append(w.split("=")[0] + "=")
    return keys, dyn


def info_stat_keys(src):
    """[(kind, key, line)] and [(line, word)] for the INFO / STAT lines of one file."""
    anchors = []       # (literal, kind, lines of the literal)
    fragments = []
    for lit in src.literals:
        if "=" not in lit.text and not lit.text.startswith(("INFO", "STAT")):
            continue
        lines = lit.text.split("\n")
        kinds = []
        for i, ln in enumerate(lines):
            if ln.startswith("INFO "):
                kinds.append(("INFO", ln))
            elif ln == "STAT" or ln.startswith("STAT "):
                kinds.append(("STAT", ln))
            elif i == 0 and _FRAGMENT.fullmatch(ln):
                kinds.append(("fragment", ln))
        if not kinds:
            continue
        if any(k != "fragment" for k, _ in kinds):
            if _STDERR.search(lit.before):
                continue
            anchors.append((lit, kinds))
        else:
            fragments.append((lit, kinds))
    regions = set(lit.region for lit, _ in anchors if lit.region)
    found, dynamic = [], []
    for lit, kinds in anchors + [f for f in fragments if f[0].region in regions]:
        for kind, ln in kinds:
            keys, dyn = line_keys(ln)
            for k in keys:
                found.append((kind, k, lit.line))
            for w in dyn:
                dynamic.append((lit.line, kind + " " + w))
    return found, dynamic


# --- docs/SETTINGS.md ---------------------------------------------------------------------------------------------

_CELL_SPLIT = re.compile(r'(?<!\\)\|')
_SEPARATOR_CELL = re.compile(r'\s*:?-{3,}:?\s*')


def _cells(line):
    parts = _CELL_SPLIT.split(line.strip())
    if parts and parts[0].strip() == "":
        parts = parts[1:]
    if parts and parts[-1].strip() == "":
        parts = parts[:-1]
    return [p.strip() for p in parts]


def setting_names(cell):
    """The settings a row's first cell names: variables, flags, config / request keys."""
    out = []
    for span in re.findall(r'`([^`]+)`', cell):
        s = span.strip().replace("\\|", "|")
        m = re.match(r'--[A-Za-z0-9][A-Za-z0-9_-]*', s)
        if m:
            out.append(m.group(0))
            continue
        m = re.match(r'[A-Z][A-Z0-9]*_[A-Z0-9_]*(?:<[a-z]+>)?', s)
        if m:
            out.append(m.group(0))
            continue
        m = re.fullmatch(r'"([a-z][a-z0-9_]*)"', s)
        if m:
            out.append('"%s"' % m.group(1))
            continue
        if re.fullmatch(r'[a-z][a-z0-9_]*', s):
            out.append(s)
    seen = []
    for n in out:
        if n not in seen:
            seen.append(n)
    return seen


def setting_engines(names, section):
    engines = set()
    for n in names:
        for prefix, eng in SETTING_PREFIX_ENGINE:
            if n.startswith(prefix):
                engines.add(eng)
                break
    if not engines:
        for word, eng in SETTING_SECTION_ENGINE:
            if word in section:
                engines.add(eng)
                break
    return tuple(sorted(engines)) or ("shared",)


def settings_rows(text, rel=SETTINGS_DOC):
    """[Item] for every row of a setting table, and the first cells of the rows that name no setting."""
    items, unnamed = [], []
    section = ""
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        if re.match(r'#{1,6} ', ln):
            section = ln.lstrip("#").strip()
        if not ln.startswith("|"):
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].startswith("|"):
            j += 1
        block = lines[i:j]
        has_head = len(block) > 1 and all(_SEPARATOR_CELL.fullmatch(c) for c in _cells(block[1]) if c != "")
        if has_head:
            head = _cells(block[0])
            first = head[0].lower() if head else ""
            body = [(i + 3 + k, b) for k, b in enumerate(block[2:])]
            is_settings = first in SETTING_TABLE_HEADS
        else:
            body = [(i + 1 + k, b) for k, b in enumerate(block)]
            is_settings = True
        if is_settings:
            for line_no, row in body:
                cells = _cells(row)
                names = setting_names(cells[0]) if cells else []
                if not names:
                    unnamed.append(cells[0] if cells else "")
                    continue
                items.append(Item("setting", names[0], ",".join(setting_engines(names, section)),
                                  "%s:%d" % (rel, line_no), section, tuple(names), setting_engines(names, section)))
        i = j
    return items, unnamed


# --- maya.py, serve/server.py, serve/models.py: the branches -------------------------------------------------------

def _str_consts(node, consts):
    """The strings a comparison operand names: a literal, a tuple / list / set of them, or a module constant."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        out = []
        for e in node.elts:
            out += _str_consts(e, consts)
        return out
    if isinstance(node, ast.Name) and node.id in consts:
        return list(consts[node.id])
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args and \
            node.func.id in ("frozenset", "set", "tuple"):
        return _str_consts(node.args[0], consts)
    return []


# words without which a function holds no branch: a family / engine_kind test or an engine's program name
_BRANCH_WORDS = re.compile("|".join(["family", "engine_kind"] + [re.escape(e) for e in ENGINE_EXES]))


class _BranchFinder(ast.NodeVisitor):
    def __init__(self, src, rel):
        self.src = src
        self.rel = rel
        # the number of lines before line i (from 1) that hold one of _BRANCH_WORDS: a function without one is skipped
        self.worded = [0]
        for ln in src.split("\n"):
            self.worded.append(self.worded[-1] + (1 if _BRANCH_WORDS.search(ln) else 0))
        self.stack = []          # qualname parts
        self.local = [set()]     # names bound to a family / engine_kind, per function
        self.consts = {}         # module-level tuples of strings
        self.hits = []           # (node, subject)
        self.owner = {}          # id(node) -> qualname
        self.stmt_line = {}      # id(node) -> line of its statement
        self.tests = []          # (condition, line, [(node, subject) in it]): if, while, assert, x if c else y,
        #                          [... if c]
        self.active = []         # the conditions being visited

    # what a family / engine_kind / program name is
    def subject(self, node):
        if isinstance(node, ast.Name):
            if "family" in node.id:
                return "family"
            if node.id == "engine_kind":
                return "engine_kind"
            if node.id in self.local[-1]:
                return "family"
            return None
        if isinstance(node, ast.Attribute):
            if "family" in node.attr:
                return "family"
            if node.attr == "engine_kind":
                return "engine_kind"
            return None
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if "family" in name:
                return "family"
            if name == "get" and node.args and isinstance(node.args[0], ast.Constant):
                v = node.args[0].value
                if v == "family" or v == "engine_kind":
                    return v
            if name in ("str", "lower", "strip") and isinstance(f, ast.Name) and node.args:
                return self.subject(node.args[0])
            if isinstance(f, ast.Attribute) and name in ("lower", "strip", "casefold"):
                return self.subject(f.value)
            return None
        if isinstance(node, ast.Subscript):
            sl = node.slice
            if isinstance(sl, ast.Constant) and sl.value in ("family", "engine_kind"):
                return sl.value
            return None
        if isinstance(node, ast.BoolOp):
            for v in node.values:
                s = self.subject(v)
                if s:
                    return s
        return None

    def visit_Module(self, node):
        for st in node.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                vals = _str_consts(st.value, {})
                if vals and isinstance(st.value, (ast.Tuple, ast.List, ast.Set, ast.Call)):
                    self.consts[st.targets[0].id] = tuple(vals)
        self.generic_visit(node)

    def _scope(self, node, name):
        first = min([node.lineno] + [d.lineno for d in node.decorator_list])
        if self.worded[min(node.end_lineno, len(self.worded) - 1)] == self.worded[first - 1]:
            return
        self.stack.append(name)
        bound = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                if self.subject(sub.value):
                    bound.add(sub.targets[0].id)
        self.local.append(bound)
        self.generic_visit(node)
        self.local.pop()
        self.stack.pop()

    def visit_FunctionDef(self, node):
        self._scope(node, node.name)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def generic_visit(self, node):
        if isinstance(node, ast.stmt):
            self._stmt = node.lineno
        super().generic_visit(node)

    def _hit(self, node, subject):
        self.hits.append((node, subject))
        self.owner[id(node)] = ".".join(self.stack) or "<module>"
        self.stmt_line[id(node)] = getattr(self, "_stmt", node.lineno)
        for rec in self.active:
            rec[2].append((node, subject))

    def _test(self, test, line):
        rec = (test, line, [])
        self.tests.append(rec)
        self.active.append(rec)
        self.visit(test)
        self.active.pop()

    def visit_If(self, node):
        self._stmt = node.lineno
        self._test(node.test, node.lineno)
        for st in node.body + node.orelse:
            self.visit(st)

    visit_While = visit_If

    def visit_Assert(self, node):
        self._stmt = node.lineno
        self._test(node.test, node.lineno)
        if node.msg is not None:
            self.visit(node.msg)

    def visit_IfExp(self, node):
        self._test(node.test, node.lineno)
        self.visit(node.body)
        self.visit(node.orelse)

    def visit_comprehension(self, node):
        self.visit(node.target)
        self.visit(node.iter)
        for t in node.ifs:
            self._test(t, t.lineno)

    def visit_Compare(self, node):
        operands = [node.left] + list(node.comparators)
        subj = None
        for o in operands:
            subj = subj or self.subject(o)
        if subj:
            self._hit(node, subj)
        else:
            for o in operands:
                if any(s in ENGINE_EXES for s in _str_consts(o, {})):
                    self._hit(node, "program")
                    break
        self.generic_visit(node)

    def visit_Call(self, node):
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr in ("startswith", "endswith") and node.args:
            if any(s.startswith(ENGINE_EXES) or s in ENGINE_EXES for s in _str_consts(node.args[0], {})):
                self._hit(node, "program")
        if isinstance(f, ast.Attribute) and f.attr == "get" and node.args and self.subject(node.args[0]):
            self._hit(node, "lookup")
        self.generic_visit(node)

    def visit_Subscript(self, node):
        if self.subject(node.slice) and not isinstance(node.ctx, ast.Store):
            self._hit(node, "lookup")
        self.generic_visit(node)


def _norm(text, limit=200):
    t = " ".join(text.split())
    return t if len(t) <= limit else t[:limit - 3] + "..."


def _segment(lines, node):
    """The source text of a node (ast's offsets: lines from 1, columns in UTF-8 bytes); lines: text.split("\\n")."""
    l0, l1 = node.lineno - 1, node.end_lineno - 1
    first = lines[l0].encode("utf-8")
    if l0 == l1:
        return first[node.col_offset:node.end_col_offset].decode("utf-8", "replace")
    last = lines[l1].encode("utf-8")[:node.end_col_offset]
    return "\n".join([first[node.col_offset:].decode("utf-8", "replace")] + lines[l0 + 1:l1] +
                     [last.decode("utf-8", "replace")])


def branches_of(text, rel):
    tree = ast.parse(text, filename=rel)
    lines = text.split("\n")
    bf = _BranchFinder(text, rel)
    bf.visit(tree)
    out = []
    covered = set()
    # a test of an if / elif / while / conditional expression / assert / comprehension: its whole condition
    for test, line, inner in bf.tests:
        if not inner:
            continue
        for n, _ in inner:
            covered.add(id(n))
        owner = bf.owner[id(inner[0][0])]
        subjects = sorted(set(s for _, s in inner))
        names = set()
        for n, _ in inner:
            names.update(_names_in(n, bf.consts))
        out.append((line, owner, _norm(_segment(lines, test)), subjects, names))
    for n, s in bf.hits:
        if id(n) in covered:
            continue
        out.append((bf.stmt_line[id(n)], bf.owner[id(n)], _norm(_segment(lines, n)), [s], _names_in(n, bf.consts)))
    items = []
    seen = set()
    for line, owner, cond, subjects, names in sorted(out, key=lambda t: (t[0], t[2])):
        if (line, cond) in seen:
            continue
        seen.add((line, cond))
        engines = tuple(sorted(set(FAMILY_ENGINE[x] for x in names if x in FAMILY_ENGINE)))
        items.append(Item("branch", "%s:%s" % (rel, owner), "server", "%s:%d" % (rel, line),
                          "%s [%s]" % (cond, ", ".join(subjects)), ("%s:%s" % (rel, owner),), engines))
    return items


def _names_in(node, consts):
    out = set()
    for sub in ast.walk(node):
        for s in _str_consts(sub, consts):
            out.add(s)
    return out


# --- the inventory ----------------------------------------------------------------------------------------------

def build_inventory(root):
    inv = Inventory()
    for eng, main, tree in ENGINES:
        if not os.path.isfile(os.path.join(root, main)):
            inv.problems.append("source missing: %s (engine %s): its flags and GEN keys are not read" % (main, eng))
            continue
        src = CSource(read_text(root, main))
        for flag, (line, aliases) in flags_of(src).items():
            detail = ("alias of " + ", ".join(aliases)) if aliases else ""
            inv.items.append(Item("flag", flag, eng, "%s:%d" % (main, line), detail, (flag,), (eng,)))
        for key, line in gen_keys_of(src).items():
            inv.items.append(Item("gen", key, eng, "%s:%d" % (main, line), "", (key,), (eng,)))
        seen = {}
        for rel in walk_files(root, tree, C_EXTS):
            text = read_text(root, rel)
            if not _MAY_HAVE_LINES.search(text):
                continue
            found, dynamic = info_stat_keys(src if rel == main else CSource(text))
            for kind, key, line in found:
                seen.setdefault(key, {}).setdefault(kind, "%s:%d" % (rel, line))
            for line, word in dynamic:
                inv.dynamic.append((eng, "%s:%d" % (rel, line), word))
        for key in sorted(seen):
            kinds = seen[key]
            first = sorted(kinds.values())[0]
            inv.items.append(Item("key", key, eng, first, "/".join(k for k in ("INFO", "STAT", "fragment")
                                                                      if k in kinds), (key,), (eng,)))
    # docs/SETTINGS.md
    if os.path.isfile(os.path.join(root, SETTINGS_DOC)):
        rows, unnamed = settings_rows(read_text(root, SETTINGS_DOC))
        inv.items += rows
        inv.settings_unnamed = unnamed
    else:
        inv.problems.append("source missing: %s" % SETTINGS_DOC)
    # the branches
    for rel in BRANCH_FILES:
        if not os.path.isfile(os.path.join(root, rel)):
            inv.problems.append("source missing: %s: its branches are not read" % rel)
            continue
        try:
            inv.items += branches_of(read_text(root, rel), rel)
        except SyntaxError as e:
            inv.problems.append("%s does not parse: %s" % (rel, e))
    # maya-core itself
    inv.qwen4moe = q4_names_of(root)
    inv.items.sort(key=lambda it: (KINDS.index(it.kind), it.name, it.engine, it.where))
    return inv


def q4_names_of(root):
    """maya-core's own flags, INFO / STAT keys and GEN keys: {kind: {name: "file:line"}}."""
    q = {"flag": {}, "key": {}, "gen": {}}
    for rel in walk_files(root, QWEN4MOE_SRC, C_EXTS):
        text = read_text(root, rel)
        src = CSource(text)
        for flag, (line, _) in flags_of(src).items():
            q["flag"].setdefault(flag, "%s:%d" % (rel, line))
        for key, line in gen_keys_of(src).items():
            q["gen"].setdefault(key, "%s:%d" % (rel, line))
        if _MAY_HAVE_LINES.search(text):
            found, _ = info_stat_keys(src)
            for kind, key, line in found:
                q["key"].setdefault(key, "%s:%d" % (rel, line))
    return q


# ------------------------------------------------------------------------------------------------------------------
# The map
# ------------------------------------------------------------------------------------------------------------------

_ROW_ID = re.compile(r'[a-z0-9][a-z0-9-]*')
_PLAN_REF = re.compile(r'\b3[ABC]\b|\b[1-9]\.\d+[a-d]?\b|\bStep [1-9]\b')
_STEP_ID = re.compile(r'\b([1-9]\.\d+[a-d]?)\b')
ROW_FIELDS = ("id", "feature", "covers", "status", "qwen4moe", "test", "cuda", "hip", "sycl", "os", "tested_on",
              "note")
BUILT_FIELDS = ("cuda", "hip", "sycl", "os", "tested_on")


@dataclass
class Claim:
    row: str
    kind: str
    engine: str         # "" for every engine
    pattern: str
    text: str           # as written

    def exact(self):
        return not any(c in self.pattern for c in "*?[")

    def score(self):
        literal = len(self.pattern) - sum(self.pattern.count(c) for c in "*?[]")
        return (1 if self.exact() else 0, 1 if self.engine else 0, literal)

    def matches(self, item, via_flag=False):
        if self.engine and self.engine not in item.engines and self.engine != item.engine:
            return False
        names = item.names or (item.name,)
        if via_flag:
            names = [n for n in names if n.startswith("--")]
        return any(fnmatch.fnmatchcase(n, self.pattern) for n in names)


def parse_claim(row_id, text):
    m = re.fullmatch(r'(flag|key|gen|setting|branch):(?:(maya|ds4|mm3|hy4|ik2|ling)/)?(.+)', text)
    if not m:
        return None
    return Claim(row_id, m.group(1), m.group(2) or "", m.group(3), text)


def load_map(root, rel=MAP_FILE):
    """(rows, claims, errors)"""
    path = os.path.join(root, rel)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except OSError as e:
        return [], [], ["cannot read %s: %s" % (rel, e.strerror or e)]
    except ValueError as e:
        return [], [], ["%s is not valid JSON: %s" % (rel, e)]
    rows = data.get("rows") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return [], [], ['%s: no "rows" list' % rel]
    errors, claims, ids = [], [], set()
    for k, row in enumerate(rows):
        where = "%s row %d" % (rel, k + 1)
        if not isinstance(row, dict):
            errors.append("%s: not an object" % where)
            continue
        rid = row.get("id")
        if not isinstance(rid, str) or not _ROW_ID.fullmatch(rid):
            errors.append("%s: id %r is not a lower-case word with dashes" % (where, rid))
            continue
        where = '%s ("%s")' % (where, rid)
        if rid in ids:
            errors.append("%s: the id is used twice" % where)
        ids.add(rid)
        for key in row:
            if key not in ROW_FIELDS:
                errors.append("%s: unknown field %r" % (where, key))
        if not isinstance(row.get("feature"), str) or not row["feature"].strip():
            errors.append("%s: no feature text" % where)
        covers = row.get("covers")
        if not isinstance(covers, list) or not covers:
            errors.append("%s: no covers list" % where)
            covers = []
        for c in covers:
            claim = parse_claim(rid, c) if isinstance(c, str) else None
            if claim is None:
                errors.append("%s: %r is not kind:pattern (flag, key, gen, setting, branch)" % (where, c))
            else:
                claims.append(claim)
        status = row.get("status")
        kind, text = status_of(status)
        if kind is None:
            errors.append("%s: status %r is not done, partial: ..., planned: ..., open: ... or n/a: ..." %
                          (where, status))
        elif kind != "done" and not text:
            errors.append('%s: "%s" needs its text after the colon' % (where, kind))
        elif kind == "planned" and not _PLAN_REF.search(text):
            errors.append("%s: planned without a plan item (section 3A / 3B / 3C, a step such as 4.3)" % where)
        for key in ("qwen4moe", "test"):
            v = row.get(key, [])
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                errors.append("%s: %s must be a list of strings" % (where, key))
        if kind in ("done", "partial"):
            if not row.get("qwen4moe"):
                errors.append('%s: %s without "qwen4moe" (the flag, key or setting that provides it)' % (where, kind))
            if not row.get("test"):
                errors.append('%s: %s without "test" (its test file)' % (where, kind))
            for key in BUILT_FIELDS:
                if not isinstance(row.get(key), str) or not row[key].strip():
                    errors.append("%s: %s without %r" % (where, kind, key))
    return rows, claims, errors


def status_of(status):
    if not isinstance(status, str):
        return None, ""
    if status.strip() == "done":
        return "done", ""
    m = re.fullmatch(r'(done|partial|planned|open|n/a):\s*(.*)', status.strip(), re.S)
    if not m:
        return None, ""
    return m.group(1), m.group(2).strip()


def resolve(inv, claims):
    """{item: claim}, [unclaimed items], [ties], {claim text: number of items}"""
    exact, patterns = {}, {}        # (kind, name) -> [(index, claim)]; kind -> [(index, claim)]
    for k, c in enumerate(claims):
        if c.exact():
            exact.setdefault((c.kind, c.pattern), []).append((k, c))
        else:
            patterns.setdefault(c.kind, []).append((k, c))

    def matching(kind, it, via_flag=False):
        """The claims of this kind that match the item, in the map's order."""
        found = {}
        for n in it.names or (it.name,):
            for k, c in exact.get((kind, n), ()):
                if c.matches(it, via_flag):
                    found[k] = c
        for k, c in patterns.get(kind, ()):
            if c.matches(it, via_flag):
                found[k] = c
        return [found[k] for k in sorted(found)]

    owner, unclaimed, ties = {}, [], []
    used = {}
    for it in inv.items:
        cands = [(c.score(), c) for c in matching(it.kind, it)]
        if it.kind == "setting" and not cands:
            cands = [((-1,) + c.score(), c) for c in matching("flag", it, via_flag=True)]
        if not cands:
            unclaimed.append(it)
            continue
        cands.sort(key=lambda t: t[0], reverse=True)
        best = cands[0]
        rivals = [c for s, c in cands[1:] if s == best[0] and c.row != best[1].row]
        if rivals:
            ties.append((it, [best[1]] + rivals))
        owner[it] = best[1]
        used[(best[1].row, best[1].text)] = used.get((best[1].row, best[1].text), 0) + 1
    return owner, unclaimed, ties, used


# ------------------------------------------------------------------------------------------------------------------
# The checks of "done" and "partial" rows
# ------------------------------------------------------------------------------------------------------------------

class Finder:
    """Text search in the tree, each file read once."""

    def __init__(self, root):
        self.root = root
        self._cache = {}
        self._q4 = None
        self._names = None

    def text(self, rel):
        if rel not in self._cache:
            try:
                self._cache[rel] = read_text(self.root, rel)
            except OSError:
                self._cache[rel] = None
        return self._cache[rel]

    def q4_code(self):
        if self._q4 is None:
            self._q4 = [(rel, CSource(self.text(rel)).code) for rel in walk_files(self.root, QWEN4MOE_SRC, C_EXTS)]
        return self._q4

    def in_q4(self, needle):
        return any(needle in code for _, code in self.q4_code())

    def q4_names(self):
        if self._names is None:
            self._names = q4_names_of(self.root)
        return self._names


def check_provider(finder, p, q4=None):
    """"" when the provider is found, else what is wrong. A flag, key or GEN key is looked up in maya-core's
    own extracted names (`q4`, Inventory.qwen4moe: the same patterns as the other engines), not as bare text."""
    q4 = q4 if q4 is not None else finder.q4_names()
    if p.startswith("--"):
        return "" if p in q4["flag"] else "%s is not a flag in %s" % (p, QWEN4MOE_SRC)
    kind, _, rest = p.partition(":")
    if kind == "key":
        return "" if rest in q4["key"] else "INFO / STAT key %s= is not in %s" % (rest, QWEN4MOE_SRC)
    if kind == "gen":
        return "" if rest in q4["gen"] else 'GEN key "%s" is not in %s' % (rest, QWEN4MOE_SRC)
    if kind == "env":
        return "" if finder.in_q4(rest) else "%s is not read in %s" % (rest, QWEN4MOE_SRC)
    if kind == "file":
        return "" if os.path.isfile(os.path.join(finder.root, rest)) else "%s does not exist" % rest
    if kind == "code":
        rel, sep, needle = rest.partition(":")
        if not sep or not needle:
            return "%r: code:<file>:<text>" % p
        t = finder.text(rel)
        if t is None:
            return "%s does not exist" % rel
        return "" if needle in t else "%r is not in %s" % (needle, rel)
    return "%r: a provider is --flag, key:K, gen:K, env:NAME, file:PATH or code:FILE:TEXT" % p


def check_rows(root, rows, finder=None, q4=None):
    finder = finder or Finder(root)
    out = []
    for row in rows:
        kind, _ = status_of(row.get("status"))
        if kind not in ("done", "partial"):
            continue
        why = []
        for p in row.get("qwen4moe") or []:
            w = check_provider(finder, p, q4)
            if w:
                why.append(w)
        for t in row.get("test") or []:
            if not os.path.isfile(os.path.join(root, t)):
                why.append("its test %s does not exist" % t)
        if why:
            out.append('row "%s" says %s but: %s' % (row.get("id"), kind, "; ".join(why)))
    return out


def check_plan_refs(root, rows):
    """A planned / partial row's step numbers must be items of the plan."""
    try:
        plan = read_text(root, PLAN_DOC)
    except OSError:
        return []
    steps = set(re.findall(r'^\s*- \[[ x]\] ([1-9]\.\d+[a-d]?)\b', plan, re.M))
    out = []
    for row in rows:
        kind, text = status_of(row.get("status"))
        if kind not in ("planned", "partial"):
            continue
        for s in _STEP_ID.findall(text):
            if s not in steps:
                out.append('row "%s": plan item %s is not a step of %s' % (row.get("id"), s, PLAN_DOC))
    return out


# ------------------------------------------------------------------------------------------------------------------
# The plan's figures and its section 3A
# ------------------------------------------------------------------------------------------------------------------

def plan_figures(root):
    try:
        plan = read_text(root, PLAN_DOC)
    except OSError:
        return None
    m = re.search(r'take (\d+) distinct flags between them \(([^)]*)\)', plan)
    s = re.search(r'has about (\d+) engine-setting rows', plan)
    if not m:
        return None
    per = dict((k, int(v)) for k, v in re.findall(r'(\w+) (\d+)', m.group(2)))
    return {"distinct": int(m.group(1)), "per_engine": per, "settings": int(s.group(1)) if s else None}


def plan_3a_names(root):
    """The flags and words section 3A names in backticks."""
    try:
        plan = read_text(root, PLAN_DOC)
    except OSError:
        return set()
    a = plan.find("### A. Engine features")
    b = plan.find("### B. ", a)
    if a < 0:
        return set()
    text = plan[a:b if b > 0 else len(plan)]
    names = set()
    for span in re.findall(r'`([^`]+)`', text):
        for f in re.findall(r'--[a-z0-9][a-z0-9-]*(?:\[-[a-z]+\])?', span):
            m = re.fullmatch(r'(--[a-z0-9-]+)\[(-[a-z]+)\]', f)
            if m:
                names.update((m.group(1), m.group(1) + m.group(2)))
            else:
                names.add(f)
        for w in re.findall(r'(?<![\w-])[a-z][a-z0-9_]*', span):
            names.add(w)
    return names


# ------------------------------------------------------------------------------------------------------------------
# docs/maya-core/PARITY.md
# ------------------------------------------------------------------------------------------------------------------

def _cell(text):
    return mask(str(text)).replace("|", "\\|").replace("\n", " ")


def _row_engines(row_id, owner):
    engines = set()
    for it, c in owner.items():
        if c.row == row_id:
            engines.update(e for e in it.engines if e in ENGINE_NAMES)
    return sorted(engines, key=ENGINE_NAMES.index)


def counts(inv):
    flags = {}
    for it in inv.items:
        if it.kind == "flag":
            flags.setdefault(it.engine, set()).add(it.name)
    distinct = set()
    for v in flags.values():
        distinct |= v
    return flags, distinct


def figures_lines(inv, root):
    """The inventory's counts beside the plan's, with the reason for each difference."""
    flags, distinct = counts(inv)
    fig = plan_figures(root)
    settings = [it for it in inv.items if it.kind == "setting"]
    env_rows = [it for it in settings if any(re.match(r'[A-Z][A-Z0-9]*_', n) for n in it.names)]
    flag_rows = [it for it in settings if any(n.startswith("--") for n in it.names)]
    env_ids, flag_ids = set(map(id, env_rows)), set(map(id, flag_rows))
    other_rows = [it for it in settings if id(it) not in env_ids and id(it) not in flag_ids]
    out = []
    head = "| | " + " | ".join(ENGINE_NAMES) + " | distinct |"
    out.append(head)
    out.append("|" + " --- |" * (len(ENGINE_NAMES) + 2))
    out.append("| flags (this tool) | " + " | ".join(str(len(flags.get(e, ()))) for e in ENGINE_NAMES) +
               " | %d |" % len(distinct))
    if fig:
        out.append("| flags (plan 3C) | " + " | ".join(str(fig["per_engine"].get(e, "-")) for e in ENGINE_NAMES) +
                   " | %d |" % fig["distinct"])
    for kind, label in (("key", "INFO / STAT keys"), ("gen", "GEN keys")):
        per = {}
        for it in inv.items:
            if it.kind == kind:
                per.setdefault(it.engine, set()).add(it.name)
        union = set()
        for v in per.values():
            union |= v
        out.append("| %s | " % label + " | ".join(str(len(per.get(e, ()))) for e in ENGINE_NAMES) +
                   " | %d |" % len(union))
    out.append("")
    notes = []
    if fig:
        for e in ENGINE_NAMES:
            have, want = len(flags.get(e, ())), fig["per_engine"].get(e)
            if want is not None and have != want:
                notes.append("- %s: %d flags here, %d in the plan." % (e, have, want))
        if len(distinct) != fig["distinct"]:
            notes.append("- distinct flags: %d here, %d in the plan." % (len(distinct), fig["distinct"]))
        if not notes:
            notes.append("- The flag counts are the plan's: every engine's and the %d distinct ones." % len(distinct))
    else:
        notes.append("- The plan's flag counts were not found in %s." % PLAN_DOC)
    out += notes
    by_engine = {}
    for it in settings:
        for e in it.engines:
            by_engine[e] = by_engine.get(e, 0) + 1
    want = fig["settings"] if fig else None
    unnamed = inv.settings_unnamed
    out.append("- docs/SETTINGS.md: %d rows of its setting tables name a setting (%s); %d more %s and %s%s. %d of "
               "the rows name an environment variable, %d a flag (both: %d), %d only a config, request or GEN key.%s" %
               (len(settings), ", ".join("%s %d" % (e, by_engine[e]) for e in sorted(by_engine)), len(unnamed),
                "names none" if len(unnamed) == 1 else "name none",
                "is not an item" if len(unnamed) == 1 else "are not items",
                (" (%s%s)" % (", ".join("`%s`" % _cell(c.replace("`", "")) for c in unnamed[:5]),
                              ", ..." if len(unnamed) > 5 else "")) if unnamed else "",
                len(env_rows), len(flag_rows), len(env_ids & flag_ids), len(other_rows),
                (" The plan says about %d engine-setting rows: that is the rows naming a variable (%d)." %
                 (want, len(env_rows))) if want else ""))
    br = {}
    for it in inv.items:
        if it.kind == "branch":
            f = it.where.split(":")[0]
            br[f] = br.get(f, 0) + 1
    out.append("- Branches on a family, an engine_kind or an engine's program name: %s." %
               ", ".join("%s %d" % (f, br.get(f, 0)) for f in BRANCH_FILES))
    return out


def render(inv, rows, owner, root):
    claims_by_row = {}
    for it, c in owner.items():
        claims_by_row.setdefault(c.row, []).append(it)
    out = []
    w = out.append
    w("# Project Maya - qwen4moe")
    w("")
    w("**PARITY.md - the parity inventory of maya-core (docs/QWEN4MOE_PLAN.md, section 3C).** Generated: do not "
      "edit it by hand. `%s` reads the six engines' sources (maya, ds4, mm3, hy4, ik2, ling), `%s` and the "
      "branches of `%s`, and the rows come from `%s`. After a change to any of them run" %
      (TOOL, SETTINGS_DOC, "`, `".join(BRANCH_FILES), MAP_FILE))
    w("")
    w("    python3 %s --write" % TOOL)
    w("")
    w("`--check` (CI runs it through `tools/test_qwen4_parity.py`) fails when an item has no row, a `done` or "
      "`partial` row fails its check, or this file is not what `--write` writes.")
    w("")
    w("Statuses: `done` (maya-core has it: its flag, key or setting is in `maya-core` - or the named server "
      "file - and its test file exists; the tool checks both), `partial` (part of it, checked the same way), "
      "`planned` (in the plan, not built: the plan item), `open` (another engine has it, the plan does not say: "
      "the owner decides), `n/a` (not for maya-core, with the reason). CUDA, HIP, SYCL and OS say where it is "
      "built; \"tested on\" names the test hardware (plan section 8) or CI.")
    w("")
    w("## 1. Counts")
    w("")
    out += figures_lines(inv, root)
    w("")
    st = {}
    for row in rows:
        k, _ = status_of(row.get("status"))
        st[k] = st.get(k, 0) + 1
    w("Rows: %d (%s)." % (len(rows), ", ".join("%s %d" % (k, st[k]) for k in STATUSES if k in st)))
    w("")
    w("## 2. The rows")
    w("")
    w("| Row | Feature | Engines | Status | maya-core | Test | CUDA | HIP | SYCL | OS | Tested on |")
    w("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in sorted(rows, key=lambda r: r.get("id", "")):
        rid = row.get("id", "")
        k, _ = status_of(row.get("status"))
        built = k in ("done", "partial")
        cols = [
            "`%s`" % rid, _cell(row.get("feature", "")), ", ".join(_row_engines(rid, owner)) or "-",
            _cell(row.get("status", "")),
            ", ".join("`%s`" % _cell(p) for p in row.get("qwen4moe") or []) or "-",
            ", ".join("`%s`" % _cell(t) for t in row.get("test") or []) or "-",
        ]
        for key in BUILT_FIELDS:
            v = row.get(key)
            cols.append(_cell(v) if v else ("-" if built or k in ("n/a", "open") else "planned"))
        w("| " + " | ".join(cols) + " |")
    w("")
    w("## 3. What each row covers")
    w("")
    for row in sorted(rows, key=lambda r: r.get("id", "")):
        rid = row.get("id", "")
        its = claims_by_row.get(rid, [])
        w("### %s" % rid)
        w("")
        w(_cell(row.get("feature", "")) + (" - " + _cell(row["note"]) if row.get("note") else ""))
        w("")
        for kind, label in (("flag", "Flags"), ("key", "INFO / STAT keys"), ("gen", "GEN keys")):
            names = {}
            for it in its:
                if it.kind == kind:
                    names.setdefault(it.name, set()).add(it.engine)
            if names:
                w("- %s: %s" % (label, ", ".join("`%s` (%s)" % (_cell(n), ", ".join(
                    sorted(names[n], key=lambda e: ENGINE_NAMES.index(e) if e in ENGINE_NAMES else 99)))
                    for n in sorted(names))))
        sets = [it for it in its if it.kind == "setting"]
        if sets:
            w("- docs/SETTINGS.md: %d row%s: %s" % (len(sets), "" if len(sets) == 1 else "s", ", ".join(
                "`%s`" % _cell(", ".join(it.names)) for it in sorted(sets, key=lambda i: (i.names, i.where)))))
        brs = [it for it in its if it.kind == "branch"]
        if brs:
            w("- Branches: %d in %s" % (len(brs), ", ".join(sorted(set("`%s`" % _cell(it.name) for it in brs)))))
        if not its:
            w("- (no item: the row stands for a feature of the plan with nothing to claim yet)")
        w("")
    w("## 4. The items")
    w("")
    w("### 4.1 Flags")
    w("")
    w("| Flag | Engines | Row |")
    w("| --- | --- | --- |")
    by_name = {}
    for it in inv.items:
        if it.kind == "flag":
            by_name.setdefault(it.name, []).append(it)
    for name in sorted(by_name):
        its = sorted(by_name[name], key=lambda i: ENGINE_NAMES.index(i.engine))
        engines = ", ".join(i.engine + (" (%s)" % i.detail if i.detail else "") for i in its)
        rows_of = sorted(set(owner[i].row for i in its if i in owner)) or ["**none**"]
        w("| `%s` | %s | %s |" % (_cell(name), _cell(engines), ", ".join(rows_of)))
    w("")
    w("### 4.2 INFO and STAT keys")
    w("")
    w("A key's kind: INFO or STAT (a line that starts with the word), fragment (a piece the same function adds to "
      "one).")
    w("")
    w("| Key | Engines (kind) | Row |")
    w("| --- | --- | --- |")
    by_name = {}
    for it in inv.items:
        if it.kind == "key":
            by_name.setdefault(it.name, []).append(it)
    for name in sorted(by_name):
        its = sorted(by_name[name], key=lambda i: ENGINE_NAMES.index(i.engine))
        rows_of = sorted(set(owner[i].row for i in its if i in owner)) or ["**none**"]
        w("| `%s` | %s | %s |" % (_cell(name), ", ".join("%s (%s)" % (i.engine, i.detail) for i in its),
                                  ", ".join(rows_of)))
    w("")
    if inv.dynamic:
        w("Keys whose name the engine fills in at run time (checked by hand; the rows of the keys they write cover "
          "them):")
        w("")
        for eng, rel, word in sorted(set((e, wh.rsplit(":", 1)[0], wd) for e, wh, wd in inv.dynamic)):
            w("- %s, `%s`: `%s`" % (eng, rel, _cell(word)))
        w("")
    w("### 4.3 GEN keys")
    w("")
    w("| GEN key | Engines | Row |")
    w("| --- | --- | --- |")
    by_name = {}
    for it in inv.items:
        if it.kind == "gen":
            by_name.setdefault(it.name, []).append(it)
    for name in sorted(by_name):
        its = sorted(by_name[name], key=lambda i: ENGINE_NAMES.index(i.engine))
        rows_of = sorted(set(owner[i].row for i in its if i in owner)) or ["**none**"]
        w("| `%s` | %s | %s |" % (_cell(name), ", ".join(i.engine for i in its), ", ".join(rows_of)))
    w("")
    w("### 4.4 docs/SETTINGS.md rows")
    w("")
    w("Each row of a setting table, by section: the names in its first cell, whose setting it is, and its row here.")
    w("")
    section = None
    for it in sorted((i for i in inv.items if i.kind == "setting"), key=lambda i: int(i.where.rsplit(":", 1)[1])):
        if it.detail != section:
            section = it.detail
            w("")
            w("#### %s" % _cell(section or "(top)"))
            w("")
            w("| Setting | Engine | Row |")
            w("| --- | --- | --- |")
        w("| `%s` | %s | %s |" % (_cell(", ".join(it.names)), ", ".join(it.engines),
                                  owner[it].row if it in owner else "**none**"))
    w("")
    w("### 4.5 Branches on a family, an engine_kind or a program name")
    w("")
    w("Each test in `%s`, in the order of the file: the function, the condition (what it tests in brackets) and "
      "its row. Line numbers stay out of this file, so that an edit elsewhere in the file does not make it stale; "
      "`--json` gives them." % "`, `".join(BRANCH_FILES))
    w("")
    w("| File | Function | Condition | Engines named | Row |")
    w("| --- | --- | --- | --- | --- |")

    def where_key(i):
        f, line = i.where.rsplit(":", 1)
        return (BRANCH_FILES.index(f) if f in BRANCH_FILES else 99, f, int(line), i.detail)

    for it in sorted((i for i in inv.items if i.kind == "branch"), key=where_key):
        w("| `%s` | `%s` | `%s` | %s | %s |" % (it.where.rsplit(":", 1)[0], _cell(it.name.split(":", 1)[1]),
                                                _cell(it.detail),
                                                ", ".join(it.engines) or "-",
                                                owner[it].row if it in owner else "**none**"))
    w("")
    w("## 5. maya-core today")
    w("")
    w("What `%s` has now, found with the same patterns (a `done` row's names are looked up the same way)." %
      QWEN4MOE_SRC)
    w("")
    labels = (("flag", "Flags"), ("key", "INFO / STAT keys"), ("gen", "GEN keys"))
    for kind, label in labels:
        names = sorted(inv.qwen4moe.get(kind, {}))
        w("- %s (%d): %s" % (label, len(names), ", ".join("`%s`" % _cell(n) for n in names) or "-"))
    w("")
    w("## 6. Plan section 3A against the rows")
    w("")
    out += crosscheck_lines(inv, rows, owner, root)
    w("")
    return mask("\n".join(out)).rstrip("\n") + "\n"


_CITES_3A = re.compile(r'\b3A\b')


def _some(names, limit=8):
    names = sorted(names)
    shown = ", ".join("`%s`" % _cell(n) for n in names[:limit])
    return shown + (", ... (%d in all)" % len(names) if len(names) > limit else "")


def crosscheck_lines(inv, rows, owner, root):
    """Section 3A against the rows: which rows 3A names, describes in words only, or lacks; 3A's own flags."""
    names3a = plan_3a_names(root)
    if not names3a:
        return ["The plan's section 3A was not found."]
    items_of = {}
    for it, c in owner.items():
        items_of.setdefault(c.row, []).append(it)
    named, words_only, lacking = [], [], []
    for row in sorted(rows, key=lambda r: r.get("id", "")):
        k, text = status_of(row.get("status"))
        if k not in ("done", "partial", "planned", "open"):
            continue
        its = [i for i in items_of.get(row.get("id"), []) if i.kind in ("flag", "key", "gen")]
        if not its:
            continue
        words = set(i.name for i in its)
        for p in row.get("qwen4moe") or []:
            words.add(p.split(":", 1)[1] if ":" in p and not p.startswith("--") else p)
        if words & names3a:
            named.append(row)
        elif _CITES_3A.search(text):
            words_only.append((row, set(i.name for i in its)))
        else:
            lacking.append(row)
    out = ["%d rows that are not n/a hold another engine's flag, INFO / STAT key or GEN key; section 3A writes one "
           "of a row's names (or maya-core's) in backticks for %d of them." %
           (len(named) + len(words_only) + len(lacking), len(named)), ""]
    out.append("Rows section 3A has in words only - the status names the 3A item, and 3A writes none of the "
               "row's names (the other engines' names in brackets):")
    out.append("")
    for row, names in words_only:
        out.append("- `%s` (%s): %s" % (row.get("id"), _some(names), _cell(row.get("status"))))
    if not words_only:
        out.append("- none")
    out.append("")
    out.append("Rows section 3A lacks - the status names no 3A item (built in Step 5, planned elsewhere, or open):")
    out.append("")
    for row in lacking:
        out.append("- `%s`: %s (%s)" % (row.get("id"), _cell(row.get("feature", "")), _cell(row.get("status"))))
    if not lacking:
        out.append("- none")
    out.append("")
    inv_flags = set(it.name for it in inv.items if it.kind == "flag")
    provided = set()
    for row in rows:
        for p in row.get("qwen4moe") or []:
            provided.add(p)
        for c in row.get("covers") or []:
            if isinstance(c, str) and c.startswith("flag:"):
                provided.add(c.split("/", 1)[-1].split(":", 1)[-1])
    plan_only = sorted(n for n in names3a if n.startswith("--") and n not in inv_flags and n not in provided)
    out.append("Flags section 3A writes that no engine's parser has and no row provides or covers:%s" %
               ("" if plan_only else " none"))
    if plan_only:
        out.append("")
    launcher = {}
    for rel in BRANCH_FILES:
        try:
            launcher[rel] = read_text(root, rel)
        except OSError:
            launcher[rel] = ""
    for n in plan_only:
        word = re.compile(r'(?<![\w-])%s(?![\w-])' % re.escape(n))
        texts = [rel for rel in BRANCH_FILES if '"%s"' % n in launcher[rel]]
        rows_naming = [r.get("id") for r in sorted(rows, key=lambda r: r.get("id", ""))
                       if any(word.search(str(r.get(f) or "")) for f in ("feature", "status", "note"))]
        out.append("- `%s`: %s; %s" % (
            n, ("a flag of " + ", ".join("`%s`" % t for t in texts)) if texts else "in no engine or launcher file",
            ("named in the text of " + ", ".join("`%s`" % r for r in rows_naming)) if rows_naming
            else "no row's text names it"))
    out.append("")
    uncited = uncited_3a_items(root, rows)
    out.append("Items of section 3A that no row cites - neither a backticked name nor the item's label appears in a "
               "row (the other direction from the lists above; such an item is planned in 3A, not in this map):%s" %
               ("" if uncited else " none"))
    if uncited:
        out.append("")
    for item in uncited:
        out.append("- %s" % _cell(item if len(item) <= 100 else item[:97].rstrip() + "..."))
    return out


def plan_3a_items(root):
    """The checklist items of section 3A, one per `[ ]` (a line may hold several, joined by a middle dot)."""
    try:
        plan = read_text(root, PLAN_DOC)
    except OSError:
        return []
    a = plan.find("### A. Engine features")
    if a < 0:
        return []
    b = plan.find("### B. ", a)
    items = []
    for line in re.findall(r'^\s*- \[[ x]\] (.*)$', plan[a:b if b > 0 else len(plan)], re.M):
        items += [p.strip() for p in re.split(r'\s*\u00b7\s*\[[ x]\]\s*', line) if p.strip()]
    return items


def uncited_3a_items(root, rows):
    """The 3A items no row cites: none of the item's backticked names and not its label (the words before the first
    colon, bracket, comma, semicolon, full stop or backtick, 4 characters or more) appears in any row's text."""
    texts = [json.dumps(r, ensure_ascii=False).lower() for r in rows]
    out = []
    for item in plan_3a_items(root):
        ticks = [t.lower() for t in re.findall(r'`([^`]+)`', item)]
        label = re.split(r'[:(,;.`]', item, 1)[0].strip().lower()
        if not any((len(label) >= 4 and label in t) or any(k in t for k in ticks) for t in texts):
            out.append(item)
    return out


# ------------------------------------------------------------------------------------------------------------------
# The command line
# ------------------------------------------------------------------------------------------------------------------

def core_inventory(root):
    names = q4_names_of(root)
    inv = Inventory(qwen4moe=names)
    for kind, entries in names.items():
        if not entries:
            inv.problems.append("no maya-core %s entries found" % kind)
        for name, location in sorted(entries.items()):
            inv.items.append(Item(kind, name, "maya-core", location))
    return inv


def render_core(inv, rows, owner):
    lines = ["<!-- SPDX-License-Identifier: Apache-2.0 -->",
             "<!-- Spec: docs/maya-core/spec/contract-gates.md -->", "",
             "# MayaEngine interface inventory", "",
             "Run `python3 tools/qwen4/parity_inventory.py --check` to check this file,",
             "the exported names in maya-core and the implementation and test paths in the map.",
             "After reviewing changes to the map, run the same command with `--write`.", "",
             "This is a source inventory. Hardware validation is recorded separately.", ""]
    for row in rows:
        lines.extend(["## " + row["feature"], ""])
        for kind, label in (("flag", "Command line"), ("key", "INFO and STAT"), ("gen", "GEN")):
            found = ["`%s`" % item.name for item, claim in owner.items()
                     if item.kind == kind and claim.row == row["id"]]
            if found:
                lines.extend(["**%s**" % label, ", ".join(found), ""])
        for label, paths in (("Implementation", row["qwen4moe"]), ("Tests", row["test"])):
            lines.extend(["**%s**" % label, ""])
            lines.extend("- [%s](../../%s)" % (p.removeprefix("file:"), p.removeprefix("file:")) for p in paths)
            lines.append("")
    return "\n".join(lines)


def run(root, map_rel=MAP_FILE, out_rel=OUT_FILE):
    """(inventory, rows, owner, findings, warnings, text)"""
    core = os.path.isdir(os.path.join(root, "maya_app")) or not os.path.isdir(os.path.join(root, "src"))
    inv = core_inventory(root) if core else build_inventory(root)
    rows, claims, errors = load_map(root, map_rel)
    if core and any(not c.exact() for c in claims):
        errors.append("maya-core requires exact names in its interface map")
    owner, unclaimed, ties, used = resolve(inv, claims)
    findings = list(inv.problems) + errors
    for it in unclaimed:
        findings.append("no row: %s (%s, %s)%s" % (it.ident(), it.engine, it.where,
                                                  (" - " + mask(it.detail)) if it.kind == "branch" else ""))
    for it, cs in ties:
        findings.append("two rows claim %s (%s) equally: %s" % (it.ident(), it.where, ", ".join(
            '"%s" (%s)' % (c.row, c.text) for c in cs)))
    findings += check_rows(root, rows, q4=inv.qwen4moe)
    if not core:
        findings += check_plan_refs(root, rows)
    warnings = []
    for c in claims:
        if (c.row, c.text) not in used:
            msg = 'row "%s": %s matches no item' % (c.row, c.text)
            (findings if c.exact() else warnings).append(msg + ("" if c.exact() else " (a pattern)"))
    text = render_core(inv, rows, owner) if core and not errors else ("" if core else render(inv, rows, owner, root))
    return inv, rows, owner, findings, warnings, text


QWEN4_DOC_SECTIONS = ("## 2. The rows", "## 5. maya-core today", "## 6. Plan section 3A against the rows")


def _doc_sections(text):
    """Split PARITY.md by `## ` headings into {heading: section_text}."""
    sections, head, buf = {}, None, []
    for line in text.split("\n"):
        if line.startswith("## "):
            if head is not None:
                sections[head] = "\n".join(buf)
            head, buf = line, [line]
        elif head is not None:
            buf.append(line)
    if head is not None:
        sections[head] = "\n".join(buf)
    return sections


def _qwen4_doc_text(text):
    secs = _doc_sections(text)
    return "\n".join(secs.get(h, "") for h in QWEN4_DOC_SECTIONS)


def main(argv=None):
    ap = argparse.ArgumentParser(description="The parity inventory of maya-core (plan 3C).")
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ap.add_argument("--map", default=MAP_FILE, help="the map, relative to the root")
    ap.add_argument("--out", default=OUT_FILE, help="PARITY.md, relative to the root")
    ap.add_argument("--qwen4-doc-only", action="store_true",
                    help="check only the Qwen4-owned sections of PARITY.md (2, 5, 6) so other engines' claimed "
                         "settings/branches do not fail unrelated PRs")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="exit 1 on any finding")
    g.add_argument("--write", action="store_true", help="write PARITY.md")
    g.add_argument("--json", action="store_true", help="the inventory as JSON")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    if not os.path.isdir(root):
        print("parity: no such tree: %s" % root, file=sys.stderr)
        return 2
    inv, rows, owner, findings, warnings, text = run(root, a.map, a.out)
    if any(i.engine == "maya-core" for i in inv.items):
        a.qwen4_doc_only = False
    if a.json:
        json.dump({"items": [dict(kind=i.kind, name=i.name, engine=i.engine, where=i.where, detail=mask(i.detail),
                                  names=list(i.names), engines=list(i.engines),
                                  row=owner[i].row if i in owner else None) for i in inv.items],
                   "dynamic": [list(d) for d in inv.dynamic], "qwen4moe": inv.qwen4moe}, sys.stdout, indent=1)
        print()
        return 0
    out_path = os.path.join(root, a.out)
    if a.write and findings and any(i.engine == "maya-core" for i in inv.items):
        print("\n".join(findings), file=sys.stderr)
        return 1
    if a.write:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print("parity: wrote %s (%d rows, %d items)" % (a.out, len(rows), len(inv.items)))
    else:
        try:
            with open(out_path, encoding="utf-8") as f:
                old = f.read()
        except OSError:
            old = None
        old_cmp = _qwen4_doc_text(old) if (a.qwen4_doc_only and old is not None) else old
        text_cmp = _qwen4_doc_text(text) if a.qwen4_doc_only else text
        if old is None or old_cmp != text_cmp:
            msg = "%s is not what the tool writes: run python3 %s --write" % (a.out, TOOL)
            if old is not None:
                diff = list(difflib.unified_diff(old_cmp.split("\n"), text_cmp.split("\n"), a.out + " (now)",
                                                 a.out + " (written)", n=0, lineterm=""))
                msg += " (%d lines differ; the first: %s)" % (
                    sum(1 for d in diff if d[:1] in "+-" and not d.startswith(("+++", "---"))),
                    " / ".join(d if len(d) <= 160 else d[:157] + "..." for d in diff[2:6]))
            findings.append(mask(msg))
    flags, distinct = counts(inv)
    print("parity: %d items (%s), %d rows; flags: %s, %d distinct" % (
        len(inv.items), ", ".join("%s %d" % (k, sum(1 for i in inv.items if i.kind == k)) for k in KINDS),
        len(rows), ", ".join("%s %d" % (e, len(flags.get(e, ()))) for e in (("maya-core",) if "maya-core" in flags else ENGINE_NAMES)), len(distinct)))
    for wmsg in warnings:
        print("parity: warning: " + mask(wmsg))
    for fmsg in findings:
        print("parity: " + mask(fmsg))
    if findings:
        print("parity: %d finding%s" % (len(findings), "" if len(findings) == 1 else "s"))
    else:
        print("parity: clean")
    return 1 if (findings and a.check) else 0


if __name__ == "__main__":
    sys.exit(main())
