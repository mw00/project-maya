#!/usr/bin/env python3
# Project Maya - qwen4moe
"""Clean-room guard for maya-qwen4moe, the Qwen4 MoE engine.

qwen4moe is written from scratch (docs/QWEN4MOE_PLAN.md, sections 0 and 4): it includes, links, imports and copies
nothing from Maya's legacy code. CI runs this guard on every qwen4moe change. It scans the engine-side files

    src/qwen4moe/**   cmake/qwen4moe.cmake   serve/qwen4*.py   serve/web/qwen4*   tools/qwen4/**   tests/qwen4moe/**

(serve/qwen4*.py covers serve/qwen4_*.py and the plan's serve/qwen4moe_vision.py) and fails on any of:

  R1 includes   an #include (or __has_include) of maya/..., of a file that resolves into include/maya or anywhere
                else in the repository outside the engine tree, or of another engine's compat header (*compat*,
                *_runtime*). The repository's other headers are looked up under src/, include/, tests/ and
                third_party/; compat headers everywhere. Allowed: ALLOWED_THIRD_PARTY_HEADERS (ggml's quant-block
                layouts) and the CUDA toolkit names in TOOLKIT_INCLUDES, which compat shims in the repository
                imitate but which resolve to the toolkit as long as R2 keeps the shims off the include path.
                A symlink in the engine tree that points outside it counts as an include.
  R2 linking    the engine's CMake links only its own targets (ENGINE_TARGET_PREFIXES) and LINK_ALLOWLIST; it does
                not compile, include or add a file or directory from outside the engine tree, put one on an
                include or library path, or force-include a header (-include, /FI, --pre-include, -imacros,
                target_precompile_headers). Once the top-level CMakeLists.txt includes cmake/qwen4moe.cmake, the
                directory-wide settings that the engine's targets inherit from it (and from the CMake files it
                includes) are checked as well.
  R3 imports    the engine's Python imports only the standard library, numpy, jinja2 and the engine's own modules.
  R4 copies     a run of WINDOW (8) or more consecutive non-trivial lines, compared without whitespace and comments,
                is identical to a run in the legacy code (LEGACY_CORPUS).
  R5 reference  the same check against the vendored llama.cpp reference (REF_CORPUS, the PR's diff included): the
                engine implements the specification, it does not paste it. A file can waive R5 (only R5) with a
                comment "q4-guard: allow-ref <reason>".
  R6 words      the legacy project's name, in any letter case, in an engine file's content or path. The guard holds
                the word only in an encoded form and masks it in everything it prints.

R4 and R5 compare source code only (C, C++, CUDA, HIP, SYCL, Metal, Python, CMake, shell, batch, PowerShell,
JavaScript, CSS, HTML); data and documents (JSON, Jinja, Markdown, text, binaries) are left out. A line is trivial
when, without whitespace and comments, it is empty, only braces, brackets, parentheses, commas, colons and
semicolons, an #include/#pragma/#endif/#else, a Python import, or a lone else/return/break/continue/pass/try/
finally/do/then/fi/done/esac/endif()/endforeach()/endfunction()/endmacro()/endwhile()/default:/public:/private:/
protected:. Findings name file:line on both sides but never print the matched code.

Usage:
  python3 tools/check_qwen4moe_clean.py [--root PATH] [--json] [--verbose] [--assume-wired]
  python3 tools/check_qwen4moe_clean.py --self-test

Exit status: 0 when clean, 1 on a violation (or a failed self-test), 2 on a usage or internal error.
"""

from __future__ import annotations

import argparse
import ast
import bisect
import codecs
import fnmatch
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass

# ------------------------------------------------------------------------------------------------------------------
# What is scanned, what it is compared with, and what is allowed
# ------------------------------------------------------------------------------------------------------------------

DEFAULT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUARD_REL = "tools/check_qwen4moe_clean.py"  # this file: engine tooling, not legacy code

SCAN_PATTERNS = (
    "src/qwen4moe/**",
    "cmake/qwen4moe.cmake",
    "serve/qwen4*.py",
    "serve/web/qwen4*",
    "tools/qwen4/**",
    "tests/qwen4moe/**",
)
ENGINE_DIRS = ("src/qwen4moe", "tests/qwen4moe", "tools/qwen4")

LEGACY_CORPUS = ("src/**", "include/**", "serve/*.py", "tools/*.py", "tools/*/**", "cmake/**")
REF_CORPUS = ("ref/llama.cpp-qwen4/**",)
WINDOW = 8
REF_WAIVER = "q4-guard: allow-ref"

HEADER_DIRS = ("src", "include", "tests", "third_party")
ALLOWED_THIRD_PARTY_HEADERS = ("third_party/ggml/ggml-common.h",)
ALLOWED_THIRD_PARTY_DIRS = ("third_party/ggml",)  # may be an include directory: it holds only the header above
TOOLKIT_INCLUDES = (
    "cuda.h", "cuda_runtime.h", "cuda_runtime_api.h", "cuda_fp16.h", "cuda_bf16.h", "cuda_fp8.h",
    "cuda_profiler_api.h", "cublas_v2.h", "mma.h", "nvtx3/nvToolsExt.h",
)

LINK_ALLOWLIST = (
    "CUDA::cudart", "CUDA::cuda_driver",                         # NVIDIA
    "hip::host", "hip::device",                                  # AMD
    "Threads::Threads",                                          # threads
    "IntelSYCL::SYCL_CXX", "sycl", "sycl7", "sycl8", "sycl9", "-fsycl",  # the SYCL runtime (Linux and Windows names)
    "OpenMP::OpenMP_CXX", "OpenMP::OpenMP_C", "-fopenmp", "-qopenmp", "/openmp",  # OpenMP
    "m", "dl", "pthread", "-pthread",                            # system libraries
)
ALLOWED_LINK_VARIABLES = ("CMAKE_DL_LIBS", "CMAKE_THREAD_LIBS_INIT", "OpenMP_CXX_LIBRARIES", "OpenMP_C_LIBRARIES")
ENGINE_TARGET_PREFIXES = ("q4_", "maya-qwen4moe")
PYTHON_THIRD_PARTY = ("numpy", "jinja2")

# R6: the legacy project's name, rot13-encoded so that it is never spelled in the repository
_FORBIDDEN_ROT13 = ("fgengn",)

RULES = ("R1", "R2", "R3", "R4", "R5", "R6")

_SKIP_DIRS = frozenset(("__pycache__", ".pytest_cache", ".mypy_cache", "node_modules"))
_SKIP_ROOT_DIRS = frozenset(("models", "packs", "pack", "mtp", "logs"))  # created on users' machines (.gitignore)
_SKIP_SUFFIXES = (".pyc", ".pyo")

_HEADER_EXTS = frozenset((".h", ".hh", ".hpp", ".hxx", ".h++", ".cuh", ".inc", ".inl", ".ipp", ".tpp"))
_C_EXTS = _HEADER_EXTS | frozenset((".c", ".cc", ".cpp", ".cxx", ".c++", ".cu", ".hip", ".metal", ".cl", ".m",
                                    ".mm", ".glsl", ".comp"))
_STYLE_BY_EXT = {}
for _e in _C_EXTS | {".js", ".mjs", ".cjs", ".ts", ".css"}:
    _STYLE_BY_EXT[_e] = "c"
for _e, _s in ((".py", "py"), (".pyi", "py"), (".sh", "hash"), (".bash", "hash"), (".zsh", "hash"),
               (".cmake", "hash"), (".ps1", "ps1"), (".psm1", "ps1"), (".bat", "bat"), (".cmd", "bat"),
               (".html", "html"), (".htm", "html")):
    _STYLE_BY_EXT[_e] = _s
_DIFF_EXTS = (".diff", ".patch")


def forbidden_words():
    return tuple(codecs.decode(w, "rot_13") for w in _FORBIDDEN_ROT13)


_MASK_RE = re.compile("|".join(re.escape(w) for w in forbidden_words()), re.I)


def mask(text):
    """Everything the guard prints goes through here: the forbidden word never reaches a log."""
    return _MASK_RE.sub("<masked>", text)


def _base(rel):
    return rel.rsplit("/", 1)[-1]


def _ext(rel):
    b = _base(rel)
    dot = b.rfind(".")
    return b[dot:].lower() if dot > 0 else ""


def _match(pattern, rel):
    """Glob match by path components: '*' stays inside one component, a trailing '**' matches anything below,
    and a pattern that names a directory matches the files under it."""
    p, r = pattern.split("/"), rel.split("/")
    for i, seg in enumerate(p):
        if seg == "**":
            return len(r) > i
        if i >= len(r) or not fnmatch.fnmatchcase(r[i], seg):
            return False
    return True


def is_engine_path(rel):
    for d in ENGINE_DIRS:
        if rel == d or rel.startswith(d + "/"):
            return True
    return any(_match(p, rel) for p in SCAN_PATTERNS)


def code_style(rel):
    if _base(rel) == "CMakeLists.txt":
        return "hash"
    return _STYLE_BY_EXT.get(_ext(rel))


# ------------------------------------------------------------------------------------------------------------------
# Repository index and report
# ------------------------------------------------------------------------------------------------------------------

class Repo:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.files, self.links = [], []
        for dirpath, dirnames, filenames in os.walk(self.root):
            rel_dir = os.path.relpath(dirpath, self.root)
            rel_dir = "" if rel_dir == "." else rel_dir.replace(os.sep, "/")
            keep = []
            for d in dirnames:
                rel = f"{rel_dir}/{d}" if rel_dir else d
                if d in _SKIP_DIRS or rel == "third_party/llama.cpp":
                    continue
                if not rel_dir and (d.startswith((".", "build")) or d in _SKIP_ROOT_DIRS):
                    continue
                if os.path.islink(os.path.join(dirpath, d)):
                    self.links.append(rel)
                    continue
                keep.append(d)
            dirnames[:] = sorted(keep)
            for f in sorted(filenames):
                if f.endswith(_SKIP_SUFFIXES):
                    continue
                rel = f"{rel_dir}/{f}" if rel_dir else f
                full = os.path.join(dirpath, f)
                if os.path.islink(full):
                    self.links.append(rel)
                    if not os.path.isfile(full):
                        continue
                self.files.append(rel)
        self.file_set = frozenset(self.files)
        self.top = frozenset(r.split("/", 1)[0] for r in self.files)
        self._text = {}

    def path(self, rel):
        return os.path.join(self.root, *rel.split("/"))

    def data(self, rel):
        with open(self.path(rel), "rb") as f:
            return f.read()

    def text(self, rel):
        """The file as text, or None for a binary file."""
        if rel not in self._text:
            try:
                data = self.data(rel)
            except OSError:
                data = b"\0"
            self._text[rel] = None if b"\0" in data[:8192] else data.decode("utf-8", errors="replace")
        return self._text[rel]

    def rel_of(self, abs_path):
        """Repository-relative path of an absolute path, or None if it is outside the repository."""
        rp = os.path.relpath(abs_path, os.path.realpath(self.root))
        if rp == os.curdir:
            return ""
        if rp == os.pardir or rp.startswith(os.pardir + os.sep) or os.path.isabs(rp):
            return None
        return rp.replace(os.sep, "/")


@dataclass
class Finding:
    rule: str
    path: str
    line: int
    message: str

    def location(self):
        return f"{self.path}:{self.line}" if self.line else self.path

    def as_dict(self):
        return {"rule": self.rule, "path": self.path, "line": self.line, "message": self.message}


class Report:
    def __init__(self, root):
        self.root = root
        self.violations, self.waived, self.notes = [], [], []
        self.scanned = {}
        self.stats = {}
        self.info = {}
        self.elapsed = 0.0
        self._seen = set()

    def add(self, rule, path, line, message, waived=False):
        key = (rule, path, line, message)
        if key not in self._seen:
            self._seen.add(key)
            (self.waived if waived else self.violations).append(Finding(rule, path, line, message))

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    @property
    def ok(self):
        return not self.violations

    def counts(self):
        return {r: sum(1 for f in self.violations if f.rule == r) for r in RULES}


# ------------------------------------------------------------------------------------------------------------------
# R6: forbidden words
# ------------------------------------------------------------------------------------------------------------------

_CHUNK = 16 << 20


def check_words(repo, scan, rep):
    words = [w.encode("ascii") for w in forbidden_words()]
    for rel in scan:
        if any(w.decode() in rel.lower() for w in words):
            rep.add("R6", rel, 0, "the path contains a forbidden word (the legacy project's name, in any letter case)")
        try:
            size = os.path.getsize(repo.path(rel))
        except OSError:
            continue
        hits = []
        if size <= 2 * _CHUNK:
            data = repo.data(rel)
            low = data.lower()
            for w in words:
                pos = low.find(w)
                while pos >= 0 and len(hits) < 20:
                    hits.append((data.count(b"\n", 0, pos) + 1, pos - data.rfind(b"\n", 0, pos)))
                    pos = low.find(w, pos + 1)
        else:  # a big binary: search it in chunks, report byte offsets
            keep = max(len(w) for w in words) - 1
            with open(repo.path(rel), "rb") as f:
                offset, tail = 0, b""
                while len(hits) < 20:
                    chunk = f.read(_CHUNK)
                    if not chunk:
                        break
                    low = (tail + chunk).lower()
                    for w in words:
                        pos = low.find(w)
                        while pos >= 0 and len(hits) < 20:
                            hits.append((0, offset - len(tail) + pos))
                            pos = low.find(w, pos + 1)
                    offset += len(chunk)
                    tail = chunk[-keep:] if keep else b""
        for line, col in sorted(set(hits)):
            where = f"column {col}" if line else f"byte offset {col}"
            rep.add("R6", rel, line, f"contains a forbidden word at {where} (the legacy project's name, in any letter case)")


# ------------------------------------------------------------------------------------------------------------------
# Comment stripping and line normalisation (R1, R4, R5)
# ------------------------------------------------------------------------------------------------------------------

_C_TOKENS = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)
_PY_TOKENS = re.compile(r'#[^\n]*|"""(?:\\.|[^\\])*?"""|\'\'\'(?:\\.|[^\\])*?\'\'\'|"(?:\\.|[^"\\\n])*"|'
                        r'\'(?:\\.|[^\'\\\n])*\'', re.S)
_HASH_TOKENS = re.compile(r'#\[(=*)\[.*?\]\1\]|#[^\n]*|"(?:\\.|[^"\\])*"', re.S)
_PS1_TOKENS = re.compile(r'<#.*?#>|#[^\n]*|"(?:`.|[^"`])*"|\'[^\'\n]*\'', re.S)
_BAT_COMMENT = re.compile(r'^[ \t]*@?(?:rem(?:[ \t].*)?|::.*)$', re.I | re.M)
_HTML_COMMENT = re.compile(r'<!--.*?-->', re.S)


def _keep_strings(m):
    t = m.group(0)
    return t if t[0] in "\"'" else "\n" * t.count("\n")


def strip_comments(text, style):
    """Remove comments, keep strings and line numbers."""
    if style == "c":
        return _C_TOKENS.sub(_keep_strings, text)
    if style == "py":
        return _PY_TOKENS.sub(_keep_strings, text)
    if style == "hash":
        return _HASH_TOKENS.sub(_keep_strings, text)
    if style == "ps1":
        return _PS1_TOKENS.sub(_keep_strings, text)
    if style == "bat":
        return _BAT_COMMENT.sub("", text)
    if style == "html":
        return _HTML_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    return text


_TRIVIAL_CHARS = str.maketrans("", "", "{}[]();,:")
_TRIVIAL_WORDS = frozenset(("", "else", "return", "break", "continue", "pass", "try", "finally", "do", "then", "fi",
                            "done", "esac", "endif", "endforeach", "endfunction", "endmacro", "endwhile", "default",
                            "public", "private", "protected"))
_TRIVIAL_DIRECTIVES = ("#include", "#pragma", "#endif", "#else", "#import")
_PY_IMPORT_LINE = re.compile(r'(?:import|from\s+\S+\s+import)\s')


def normalised_lines(text, style):
    """[(line number, line without whitespace)] for the non-trivial lines of a source file."""
    out = []
    for no, line in enumerate(strip_comments(text, style).split("\n"), 1):
        s = line.strip()
        if not s:
            continue
        norm = "".join(s.split())
        if norm.startswith(_TRIVIAL_DIRECTIVES) or norm.translate(_TRIVIAL_CHARS) in _TRIVIAL_WORDS:
            continue
        if style == "py" and _PY_IMPORT_LINE.match(s):
            continue
        out.append((no, norm))
    return out


def diff_documents(text):
    """A unified diff as documents of normalised lines: for every file and hunk, its new side and its old side.
    Line numbers are those of the diff file; windows never cross a hunk."""
    docs = []
    state = {"path": None, "new": [], "old": []}

    def flush():
        style = code_style(state["path"]) if state["path"] else None
        if style:
            for side in (state["new"], state["old"]):
                if side:
                    nl = normalised_lines("\n".join(body for _, body in side), style)
                    docs.append([(side[k - 1][0], norm) for k, norm in nl])
        state["new"], state["old"] = [], []

    in_hunk = False
    for no, line in enumerate(text.split("\n"), 1):
        if line.startswith("diff --git "):
            flush()
            state["path"], in_hunk = None, False
            continue
        if not in_hunk:
            if line.startswith("+++ "):
                p = line[4:].strip()
                state["path"] = None if p == "/dev/null" else (p[2:] if p.startswith(("a/", "b/")) else p)
            elif line.startswith("@@"):
                in_hunk = True
            continue
        if line.startswith("@@"):
            flush()
            continue
        tag, body = line[:1], line[1:]
        if tag == "+":
            state["new"].append((no, body))
        elif tag == "-":
            state["old"].append((no, body))
        elif tag in (" ", ""):
            state["new"].append((no, body))
            state["old"].append((no, body))
    flush()
    return docs


# ------------------------------------------------------------------------------------------------------------------
# R1: includes
# ------------------------------------------------------------------------------------------------------------------

_INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*(?:include|include_next|import)[ \t]*(?:([<"])([^>"\n]*)[>"]|([A-Za-z_]\w*))',
                         re.M)
_HAS_INCLUDE_RE = re.compile(r'__has_include(?:_next)?[ \t]*\([ \t]*([<"])([^>"\n]*)[>"]')


class IncludeIndex:
    def __init__(self, repo, scan):
        self.repo = repo
        self.compat = sorted(r for r in repo.files if not is_engine_path(r) and _ext(r) in _HEADER_EXTS and
                             (fnmatch.fnmatchcase(r.lower(), "*compat*") or
                              fnmatch.fnmatchcase(_base(r).lower(), "*_runtime*")))
        self.compat_set = frozenset(self.compat)
        named = {r for r in repo.files if r.split("/", 1)[0] in HEADER_DIRS and _ext(r) in _C_EXTS and
                 not is_engine_path(r)} | self.compat_set
        self.by_suffix = {}
        for r in sorted(named):
            parts = r.split("/")
            for k in range(len(parts)):
                self.by_suffix.setdefault("/".join(parts[k:]), []).append(r)
        self.engine_dirs = sorted({posixpath.dirname(r) for r in scan if r.startswith(tuple(d + "/" for d in ENGINE_DIRS))}
                                  | set(ENGINE_DIRS))

    def kind(self, rel):
        """None for the engine's own files and the allowed third-party headers, else what the file is."""
        if is_engine_path(rel) or rel in ALLOWED_THIRD_PARTY_HEADERS:
            return None
        if rel.startswith("include/maya/"):
            return "a Maya header (include/maya)"
        if rel in self.compat_set:
            return "a compat header of another engine"
        return "a file outside the engine tree"

    def problem(self, rel, spec, quoted):
        """None if '#include spec' in engine file rel is fine, else the reason."""
        name = spec.strip().replace("\\", "/")
        if not name:
            return "an empty #include"
        if name == "maya" or name.startswith("maya/"):
            return "a Maya header (maya/... resolves into include/maya); the engine includes only its own headers"
        if name.startswith("/") or re.match(r"^[A-Za-z]:/", name):
            return "an absolute include path"
        bases = ([posixpath.dirname(rel)] if quoted else []) + self.engine_dirs
        for i, b in enumerate(bases):
            cand = posixpath.normpath(posixpath.join(b, name) if b else name)
            if cand == ".." or cand.startswith("../"):
                if quoted and i == 0:
                    return "a path that leaves the repository"
                continue
            if cand in self.repo.file_set:
                k = self.kind(cand)
                return None if k is None else f"it resolves to {cand}: {k}"
        bare = name
        while bare.startswith(("./", "../")):
            bare = bare[2:] if bare.startswith("./") else bare[3:]
        if bare in TOOLKIT_INCLUDES:
            return None
        hits = [h for h in self.by_suffix.get(bare, []) if self.kind(h) is not None]
        if hits:
            more = f" (and {len(hits) - 1} more)" if len(hits) > 1 else ""
            return f"it names {hits[0]}{more}: {self.kind(hits[0])}"
        return None


def _line_index(text):
    return [m.start() for m in re.finditer("\n", text)]


def check_includes(repo, scan, texts, rep):
    idx = IncludeIndex(repo, scan)
    rep.info["compat_headers"] = idx.compat
    for rel in scan:
        text = texts.get(rel)
        if text is None or _ext(rel) not in _C_EXTS:
            continue
        code = strip_comments(text, "c")
        nl = _line_index(code)
        for m in _INCLUDE_RE.finditer(code):
            line = bisect.bisect_left(nl, m.start()) + 1
            if m.group(3):
                rep.add("R1", rel, line, f"#include {m.group(3)}: a computed include the guard cannot check; "
                                         "include a literal path")
                continue
            spec, quoted = m.group(2), m.group(1) == '"'
            why = idx.problem(rel, spec, quoted)
            shown = f'"{spec}"' if quoted else f"<{spec}>"
            if why:
                rep.add("R1", rel, line, f"includes {shown}: {why}")
            else:
                _note_third_party(repo, idx, rel, line, spec, quoted, rep)
        for m in _HAS_INCLUDE_RE.finditer(code):
            line = bisect.bisect_left(nl, m.start()) + 1
            quoted = m.group(1) == '"'
            why = idx.problem(rel, m.group(2), quoted)
            if why:
                shown = f'"{m.group(2)}"' if quoted else f"<{m.group(2)}>"
                rep.add("R1", rel, line, f"__has_include({shown}): {why}")
    for rel in repo.links:
        if not is_engine_path(rel):
            continue
        target = repo.rel_of(os.path.realpath(repo.path(rel)))
        if target is None:
            rep.add("R1", rel, 0, "a symlink that points outside the repository")
        elif not is_engine_path(target):
            rep.add("R1", rel, 0, f"a symlink to {target}, outside the engine tree")


def _note_third_party(repo, idx, rel, line, spec, quoted, rep):
    name = spec.strip().replace("\\", "/")
    for b in ([posixpath.dirname(rel)] if quoted else []) + idx.engine_dirs + [None]:
        cand = posixpath.normpath(posixpath.join(b, name)) if b is not None else None
        if cand is None:
            bare = name.split("../")[-1]
            cands = [h for h in idx.by_suffix.get(bare, []) if h in ALLOWED_THIRD_PARTY_HEADERS]
            cand = cands[0] if cands else None
        if cand in ALLOWED_THIRD_PARTY_HEADERS:
            rep.note(f"{rel}:{line} includes the allowed third-party header {cand}")
            return
        if cand in repo.file_set:
            return


# ------------------------------------------------------------------------------------------------------------------
# CMake parsing and a small evaluator (R2)
# ------------------------------------------------------------------------------------------------------------------

_CM_WS = re.compile(r"[ \t\r\n]+")
_CM_BRACKET = re.compile(r"\[(=*)\[")
_CM_COMMAND = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)[ \t]*\(")
_CM_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"', re.S)
_CM_UNQUOTED = re.compile(r'(?:[^\s()#"\\]|\\.|"(?:[^"\\]|\\.)*")+', re.S)


@dataclass
class CMakeCommand:
    name: str
    args: list  # [(text, kind)], kind: "q" quoted, "b" bracket, "u" unquoted
    line: int


def _cm_skip_comment(text, i):
    m = _CM_BRACKET.match(text, i + 1)
    if m:
        close = "]" + m.group(1) + "]"
        j = text.find(close, m.end())
        return len(text) if j < 0 else j + len(close)
    j = text.find("\n", i)
    return len(text) if j < 0 else j


def _cm_args(text, i):
    args, depth, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i = _CM_WS.match(text, i).end()
        elif ch == "#":
            i = _cm_skip_comment(text, i)
        elif ch == "(":
            depth, i = depth + 1, i + 1
        elif ch == ")":
            if depth == 0:
                return args, i + 1
            depth, i = depth - 1, i + 1
        elif ch == '"':
            m = _CM_QUOTED.match(text, i)
            if not m:
                args.append((text[i + 1:], "q"))
                return args, n
            args.append((m.group(1), "q"))
            i = m.end()
        else:
            m = _CM_BRACKET.match(text, i) if ch == "[" else None
            if m:
                close = "]" + m.group(1) + "]"
                j = text.find(close, m.end())
                j = n if j < 0 else j
                body = text[m.end():j]
                args.append((body[1:] if body.startswith("\n") else body, "b"))
                i = j + len(close)
                continue
            m = _CM_UNQUOTED.match(text, i)
            if m:
                args.append((m.group(0), "u"))
                i = m.end()
            else:
                i += 1
    return args, n


def parse_cmake(text):
    cmds, n, i = [], len(text), 0
    nl = _line_index(text)
    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i = _CM_WS.match(text, i).end()
            continue
        if ch == "#":
            i = _cm_skip_comment(text, i)
            continue
        m = _CM_COMMAND.match(text, i)
        if m and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            args, i = _cm_args(text, m.end())
            cmds.append(CMakeCommand(m.group(1).lower(), args, bisect.bisect_left(nl, m.start()) + 1))
            continue
        i += 1
    return cmds


REPO_MARK = "/@repo"    # the repository root in evaluated paths
BUILD_MARK = "/@build"  # the build tree (generated files)
_VAR_REF = re.compile(r"\$\{([^${}]*)\}")
_UNRES = re.compile("\x01([^\x02]*)\x02")
_MAX_ALT = 32
_STANDARD_VAR = re.compile(r"^(?:CMAKE_|CUDAToolkit_|CUDA_|HIP_|hip_|ROCM|ROCm|SYCL|IntelSYCL|OpenMP_|Threads_|"
                           r"Python3?_)")


def _abs_dir(rel):
    d = posixpath.dirname(rel)
    return REPO_MARK + ("/" + d if d else "")


def repo_rel(p):
    if p == REPO_MARK:
        return ""
    if p.startswith(REPO_MARK + "/"):
        return p[len(REPO_MARK) + 1:]
    return None


class CMakeEval:
    """Variables as bags of possible list items: every set()/list(APPEND) adds alternatives (if/else branches are
    all taken), so a check over the alternatives covers every configuration."""

    def __init__(self, list_dir, source_dirs):
        self.vars = {}
        self.list_dir = list_dir
        self.source_dirs = list(source_dirs)

    def lookup(self, name):
        if name in self.vars:
            return self.vars[name]
        if name == "CMAKE_CURRENT_LIST_DIR":
            return [self.list_dir]
        if name in ("CMAKE_SOURCE_DIR", "CMAKE_CURRENT_SOURCE_DIR", "PROJECT_SOURCE_DIR", "CMAKE_HOME_DIRECTORY") \
                or name.endswith("_SOURCE_DIR"):
            return self.source_dirs
        if name.endswith("_BINARY_DIR"):
            return [BUILD_MARK]
        return None

    def expand(self, s, depth=0):
        m = _VAR_REF.search(s)
        if not m:
            return [s]
        vals = self.lookup(m.group(1))
        if vals is None:
            vals = ["\x01" + m.group(1) + "\x02"]
        out = []
        for v in vals or [""]:
            t = s[:m.start()] + v + s[m.end():]
            out.extend(self.expand(t, depth + 1) if depth < 12 else [t])
            if len(out) >= _MAX_ALT:
                break
        return out[:_MAX_ALT]

    def values(self, arg):
        text, kind = arg
        if kind == "b":
            return [text]
        alts = self.expand(text)
        if kind == "q":
            return alts
        out = []
        for a in alts:
            out.extend(p for p in re.split(r"(?<!\\);", a) if p)
        return out

    def flat(self, args):
        return [v for a in args for v in self.values(a)]

    def absolute(self, v):
        v = v.replace("\\", "/")
        if v.startswith("/"):
            return [posixpath.normpath(v)]
        if re.match(r"^[A-Za-z]:/", v):
            return [v]
        return [posixpath.normpath(posixpath.join(d, v)) for d in self.source_dirs]

    def _add(self, names, items):
        for nm in names:
            bag = self.vars.setdefault(nm, [])
            for it in items:
                if it not in bag and len(bag) < 64:
                    bag.append(it)

    def update(self, cmd):
        """Track set(), list(), get_filename_component(), file(GLOB) and foreach() variables."""
        a, name = cmd.args, cmd.name
        if name == "set" and a:
            items = []
            for arg in a[1:]:
                if arg[1] == "u" and arg[0] in ("CACHE", "PARENT_SCOPE"):
                    break
                items.extend(self.values(arg))
            self._add(self.values(a[0]), items)
        elif name == "list" and len(a) >= 2:
            op = a[0][0].upper()
            if op in ("APPEND", "PREPEND"):
                self._add(self.values(a[1]), self.flat(a[2:]))
            elif op == "INSERT":
                self._add(self.values(a[1]), self.flat(a[3:]))
        elif name == "get_filename_component" and len(a) >= 3:
            mode, res = a[2][0].upper(), []
            for v in self.values(a[1]):
                if mode in ("ABSOLUTE", "REALPATH"):
                    res.extend(self.absolute(v))
                elif mode in ("DIRECTORY", "PATH"):
                    res.append(posixpath.dirname(v))
                elif mode == "NAME":
                    res.append(posixpath.basename(v))
                elif mode == "NAME_WE":
                    res.append(posixpath.basename(v).split(".")[0])
                elif mode == "NAME_WLE":
                    res.append(posixpath.basename(v).rsplit(".", 1)[0])
            self._add(self.values(a[0]), res)
        elif name == "file" and len(a) >= 3 and a[0][0].upper() in ("GLOB", "GLOB_RECURSE"):
            self._add(self.values(a[1]), self.glob_patterns(a))
        elif name == "foreach" and a:
            items, lists = [], False
            for arg in a[1:]:
                if arg[1] == "u" and arg[0] in ("IN", "RANGE", "ZIP_LISTS"):
                    continue
                if arg[1] == "u" and arg[0] in ("LISTS", "ITEMS"):
                    lists = arg[0] == "LISTS"
                    continue
                items.extend(self.vars.get(arg[0], []) if lists else self.values(arg))
            self.vars[a[0][0]] = []  # a loop variable holds its own list only, as in CMake
            self._add([a[0][0]], items)

    def glob_patterns(self, a):
        out, skip = [], False
        for arg in a[2:]:
            if skip:
                skip = False
                continue
            if arg[1] == "u" and arg[0] in ("LIST_DIRECTORIES", "RELATIVE"):
                skip = True
                continue
            if arg[1] == "u" and arg[0] in ("CONFIGURE_DEPENDS", "FOLLOW_SYMLINKS"):
                continue
            for v in self.values(arg):
                out.extend(self.absolute(v))
        return out


# ------------------------------------------------------------------------------------------------------------------
# R2: linking
# ------------------------------------------------------------------------------------------------------------------

_LINK_KEYWORDS = frozenset(("PUBLIC", "PRIVATE", "INTERFACE", "LINK_PUBLIC", "LINK_PRIVATE",
                            "LINK_INTERFACE_LIBRARIES", "debug", "optimized", "general"))
_SCOPE_KEYWORDS = frozenset(("PUBLIC", "PRIVATE", "INTERFACE", "SYSTEM", "AFTER", "BEFORE"))
_TARGET_KEYWORDS = frozenset(("STATIC", "SHARED", "MODULE", "OBJECT", "INTERFACE", "UNKNOWN", "GLOBAL",
                              "EXCLUDE_FROM_ALL", "WIN32", "MACOSX_BUNDLE"))
_SOURCE_KEYWORDS = frozenset(("PUBLIC", "PRIVATE", "INTERFACE", "FILE_SET", "TYPE", "BASE_DIRS", "FILES", "HEADERS",
                              "CXX_MODULES"))
_LIB_FILE = re.compile(r"\.(?:a|lib|dll|dylib|so(?:\.\d+)*)$", re.I)
_FORCE_SPLIT = re.compile(r"[\s,=;\"']+")
_PLAIN_LIBS = frozenset(x for x in LINK_ALLOWLIST if not x.startswith(("-", "/")) and "::" not in x)
_LANG_FLAGS = re.compile(r"^CMAKE_(?:C|CXX|CUDA|HIP|OBJC|OBJCXX)_FLAGS(?:_[A-Z]+)?(?:_INIT)?$")


def force_include_token(text):
    """The force-include flag in text, if any: -include/-includeFILE/-include-pch, --include(=), --pre-include,
    -imacros, and MSVC's /FI and -FI (but not the linker's /FIXED and /FILEALIGN)."""
    for t in _FORCE_SPLIT.split(text):
        if not t:
            continue
        if t.startswith(("-include", "-imacros")) or t in ("--include", "--pre-include", "--imacros"):
            return t
        if t.startswith(("/FI", "-FI")) and not t.upper().startswith(("/FIXED", "-FIXED", "/FILEALIGN", "-FILEALIGN")):
            return t
    return None


def _genex_values(item):
    while item.startswith("$<") and item.endswith(">"):
        inner, depth, cut = item[2:-1], 0, None
        for k, c in enumerate(inner):
            if c == "<":
                depth += 1
            elif c == ">":
                depth -= 1
            elif c == ":" and depth == 0:
                cut = k
                break
        if cut is None:
            return []
        item = inner[cut + 1:]
    return [v for v in re.split(r"[;,]", item) if v] if not item.startswith("$<") else [item]


class LinkChecker:
    def __init__(self, repo, legacy_targets):
        self.repo = repo
        self.legacy = legacy_targets

    def item(self, item, ev):
        """None if linking item is allowed, else the reason."""
        if not item or item in _LINK_KEYWORDS:
            return None
        if item.startswith("$<"):
            for v in _genex_values(item) or []:
                why = self.item(v, ev)
                if why:
                    return why
            return None
        m = _UNRES.search(item)
        if m:
            if item == "\x01" + m.group(1) + "\x02" and m.group(1) in ALLOWED_LINK_VARIABLES:
                return None
            return f"links ${{{m.group(1)}}}, which the guard cannot resolve; link allowed libraries by name"
        if item in LINK_ALLOWLIST:
            return None
        if item.startswith("-l") and len(item) > 2:
            return None if item[2:] in _PLAIN_LIBS else f"links {item}, which is not in the allowlist"
        if item.startswith("-L"):
            return self.path(item[2:], ev, "a library directory")
        if item.startswith("-Wl,"):
            for sub in item[4:].split(","):
                if sub.startswith(("-l", "-L")) or "/" in sub or _LIB_FILE.search(sub):
                    why = self.item(sub, ev)
                    if why:
                        return why
            return None
        if item.startswith("-") or (item.startswith("/") and "/" not in item[1:] and "." not in item):
            return None  # a flag, not a library
        if "/" in item or "\\" in item or _LIB_FILE.search(item):
            why = self.path(item, ev, "a library file")
            if why:
                return why
            name = _LIB_FILE.sub("", item.replace("\\", "/").rsplit("/", 1)[-1])
            name = name[3:] if name.startswith("lib") and len(name) > 3 else name
            return None if name in _PLAIN_LIBS else f"links the library file {item}, which is not in the allowlist"
        where = self.legacy.get(item)
        if item.startswith(ENGINE_TARGET_PREFIXES):
            return f"links {item}, a target defined outside the engine at {where}" if where else None
        if item == "maya_hip_runtime":
            return "links maya_hip_runtime, a Maya library that force-includes include/maya/hip_compat"
        if item.lower().startswith(("maya_", "maya-")):
            return f"links {item}, a Maya library" + (f" (defined at {where})" if where else "")
        if where:
            return f"links {item}, a target defined outside the engine at {where}"
        return f"links {item}, which is not in the allowlist"

    def flag(self, token, ev):
        """A link option: only -l, -L, -Wl, and library files are checked."""
        if token.startswith(("-l", "-L", "-Wl,")) or (not token.startswith("-") and
                                                       ("/" in token[1:] or _LIB_FILE.search(token))):
            return self.item(token, ev)
        return None

    def path(self, value, ev, what):
        return cmake_path_problem(self.repo, value, "link_dir" if what == "a library directory" else "library", ev)


_PATH_WORDS = {
    "source": "compiles {} from outside the engine tree",
    "include_dir": "puts {} on the include path",
    "link_dir": "puts {} on the library path",
    "library": "links the library file {} from the repository",
    "cmake": "includes the CMake file {} from outside the engine tree",
    "subdir": "adds the directory {} from outside the engine tree",
}


def cmake_path_problem(repo, value, kind, ev):
    """None, or the reason a path reaches into the repository outside the engine tree."""
    if value.startswith("$<"):
        for v in _genex_values(value):
            why = cmake_path_problem(repo, v, kind, ev)
            if why:
                return why
        return None
    odd = [u for u in _UNRES.findall(value) if not _STANDARD_VAR.match(u)]
    if odd:
        return f"uses ${{{odd[0]}}} in a path, which the guard cannot resolve; define it in the engine's CMake"
    if _UNRES.search(value):
        return None  # a toolkit or CMake location: outside the repository
    for p in ev.absolute(value):
        if p == BUILD_MARK or p.startswith(BUILD_MARK + "/"):
            continue
        rel = repo_rel(p)
        if rel is None:
            continue
        if rel == "":
            if kind in ("include_dir", "link_dir", "subdir"):
                return _PATH_WORDS[kind].format("the repository root")
            continue
        if is_engine_path(rel) or rel in ALLOWED_THIRD_PARTY_HEADERS:
            continue
        if kind == "include_dir" and rel in ALLOWED_THIRD_PARTY_DIRS:
            continue
        first = rel.split("/", 1)[0]
        if first in repo.top or any(c in first for c in "*?["):
            return _PATH_WORDS[kind].format(rel)
    return None


def legacy_cmake_targets(repo):
    """{target name: "file:line"} for every add_library/add_executable/add_custom_target outside the engine."""
    targets, files = {}, [r for r in repo.files if _is_cmake_file(r) and not is_engine_path(r)]
    for rel in files:
        text = repo.text(rel)
        if text is None:
            continue
        ev = CMakeEval(_abs_dir(rel), [REPO_MARK])
        for cmd in parse_cmake(text):
            ev.update(cmd)
            if cmd.name in ("add_library", "add_executable", "add_custom_target") and cmd.args:
                for v in ev.values(cmd.args[0]):
                    if v and "\x01" not in v and "$" not in v:
                        targets.setdefault(v, f"{rel}:{cmd.line}")
    return targets, len(files)


def _repo_cmake_named(repo, names):
    return [r for r in repo.files if _base(r) in names and not is_engine_path(r)]


def check_engine_cmake(repo, scan, texts, rep, links):
    cm = [r for r in scan if _is_cmake_file(r)]
    lists_dirs = [_abs_dir(r) for r in cm if _base(r) == "CMakeLists.txt"]
    for rel in cm:
        text = texts.get(rel)
        if text is None:
            continue
        sdirs = [_abs_dir(rel)] if _base(rel) == "CMakeLists.txt" else [REPO_MARK] + lists_dirs
        ev = CMakeEval(_abs_dir(rel), sdirs)
        for cmd in parse_cmake(text):
            ev.update(cmd)
            for why in _engine_command_problems(repo, ev, cmd, links):
                rep.add("R2", rel, cmd.line, why)


def _engine_command_problems(repo, ev, cmd, links):
    n, a = cmd.name, cmd.args
    out = []
    if n != "message":
        for text, _kind in a:
            tok = force_include_token(text)
            if tok:
                out.append(f"force-includes a header ({tok}); the engine includes its headers explicitly")
    if n == "target_precompile_headers":
        out.append("target_precompile_headers() force-includes headers; the engine includes them explicitly")
    if n in ("target_link_libraries", "link_libraries"):
        for v in ev.flat(a[1:] if n == "target_link_libraries" else a):
            out.append(links.item(v, ev))
    elif n in ("target_link_options", "add_link_options"):
        for v in ev.flat(a[1:] if n == "target_link_options" else a):
            out.extend(links.flag(t, ev) for t in v.split())
    elif n in ("target_link_directories", "link_directories"):
        for v in ev.flat(a[1:] if n.startswith("target_") else a):
            if v not in _SCOPE_KEYWORDS:
                out.append(cmake_path_problem(repo, v, "link_dir", ev))
    elif n in ("target_include_directories", "include_directories"):
        for v in ev.flat(a[1:] if n.startswith("target_") else a):
            if v not in _SCOPE_KEYWORDS:
                out.append(cmake_path_problem(repo, v, "include_dir", ev))
    elif n in ("add_library", "add_executable") and a:
        rest = a[1:]
        words = [x[0] if x[1] == "u" else None for x in rest]
        if "ALIAS" in words:
            k = words.index("ALIAS")
            for v in ev.flat(rest[k + 1:k + 2]):
                why = links.item(v, ev)
                out.append(f"an ALIAS of a target the engine may not link: {why}" if why else None)
        elif "IMPORTED" not in words:
            for v in ev.flat(rest):
                if v not in _TARGET_KEYWORDS:
                    out.append(cmake_path_problem(repo, v, "source", ev))
    elif n == "target_sources" and a:
        for v in ev.flat(a[1:]):
            if v not in _SOURCE_KEYWORDS:
                out.append(cmake_path_problem(repo, v, "source", ev))
    elif n == "file" and len(a) >= 3 and a[0][0].upper() in ("GLOB", "GLOB_RECURSE"):
        for p in ev.glob_patterns(a):
            out.append(cmake_path_problem(repo, p, "source", ev))
    elif n == "include" and a:
        for v in ev.values(a[0]):
            if "/" in v or v.lower().endswith(".cmake"):
                out.append(cmake_path_problem(repo, v, "cmake", ev))
            else:
                hits = _repo_cmake_named(repo, {v + ".cmake"})
                if hits:
                    out.append(f"include({v}) loads {hits[0]}, a CMake module from outside the engine tree")
    elif n == "add_subdirectory" and a:
        for v in ev.values(a[0]):
            out.append(cmake_path_problem(repo, v, "subdir", ev))
    elif n == "find_package" and a:
        pkg = a[0][0]
        hits = _repo_cmake_named(repo, {f"Find{pkg}.cmake", f"{pkg}Config.cmake", f"{pkg.lower()}-config.cmake"})
        if hits:
            out.append(f"find_package({pkg}) loads {hits[0]}, a CMake file from outside the engine tree")
    elif n in ("set_target_properties", "set_property"):
        out.extend(_property_problems(repo, ev, cmd, links))
    return [w for w in out if w]


def _property_problems(repo, ev, cmd, links):
    a, pairs = cmd.args, []
    words = [x[0] if x[1] == "u" else None for x in a]
    if cmd.name == "set_target_properties" and "PROPERTIES" in words:
        rest = a[words.index("PROPERTIES") + 1:]
        pairs = [(rest[k][0], [rest[k + 1]]) for k in range(0, len(rest) - 1, 2)]
    elif cmd.name == "set_property" and a and a[0][0] == "TARGET" and "PROPERTY" in words:
        k = words.index("PROPERTY")
        if k + 1 < len(a):
            pairs = [(a[k + 1][0], a[k + 2:])]
    out = []
    for prop, vals in pairs:
        values = ev.flat(vals)
        if prop in ("LINK_LIBRARIES", "INTERFACE_LINK_LIBRARIES", "IMPORTED_LINK_INTERFACE_LIBRARIES") or \
                prop.startswith(("IMPORTED_LOCATION", "IMPORTED_IMPLIB", "IMPORTED_OBJECTS")):
            out.extend(links.item(v, ev) for v in values)
        elif prop in ("INCLUDE_DIRECTORIES", "INTERFACE_INCLUDE_DIRECTORIES", "INTERFACE_SYSTEM_INCLUDE_DIRECTORIES"):
            out.extend(cmake_path_problem(repo, v, "include_dir", ev) for v in values)
        elif prop in ("LINK_DIRECTORIES", "INTERFACE_LINK_DIRECTORIES"):
            out.extend(cmake_path_problem(repo, v, "link_dir", ev) for v in values)
        elif prop in ("SOURCES", "INTERFACE_SOURCES"):
            out.extend(cmake_path_problem(repo, v, "source", ev) for v in values)
        elif prop in ("LINK_OPTIONS", "INTERFACE_LINK_OPTIONS", "LINK_FLAGS", "STATIC_LIBRARY_OPTIONS",
                      "STATIC_LIBRARY_FLAGS"):
            out.extend(links.flag(t, ev) for v in values for t in v.split())
    return out


class _InheritState:
    def __init__(self):
        self.hook = None     # "file:line" where the top level pulls the engine in
        self.items = []      # (rel, line, message, applies_to_earlier_targets_only, before_hook)


def check_inherited(repo, rep, links, assume_wired):
    """Directory-wide settings of the top-level CMakeLists.txt (and the CMake files it includes) that the engine's
    targets inherit: include_directories() and add_definitions() and CMAKE_<LANG>_FLAGS apply to every target of
    the directory; add_compile_options(), link_libraries() and add_link_options() to the targets created after."""
    if "CMakeLists.txt" not in repo.file_set:
        rep.note("no top-level CMakeLists.txt: the inherited-settings check (R2) has nothing to read")
        return
    st = _InheritState()
    _walk_cmake(repo, "CMakeLists.txt", CMakeEval(REPO_MARK, [REPO_MARK]), set(), st, links, 0)
    if st.hook is None and not assume_wired:
        rep.note("the top-level CMakeLists.txt does not include cmake/qwen4moe.cmake yet: the settings the engine "
                 "would inherit from it are not checked (--assume-wired checks them now)")
        return
    rep.info["engine_hook"] = st.hook or "assumed (--assume-wired)"
    for rel, line, msg, later_only, before in st.items:
        if not later_only or before:
            rep.add("R2", rel, line, msg + "; the engine's targets inherit it")


def _is_cmake_file(rel):
    return _base(rel) == "CMakeLists.txt" or _ext(rel) == ".cmake"


def _include_targets(repo, ev, v):
    """The repository's CMake files an include() argument loads."""
    if "/" not in v and not v.lower().endswith(".cmake"):
        return [r for r in repo.files if _base(r) == v + ".cmake"]
    out = []
    for p in ev.absolute(v):
        rel = repo_rel(p)
        if rel is None:
            continue
        if any(c in rel for c in "*?["):
            out.extend(r for r in repo.files if _match(rel, r) and _is_cmake_file(r))
        elif rel in repo.file_set and _is_cmake_file(rel):
            out.append(rel)
    return out


def _walk_cmake(repo, rel, ev, seen, st, links, depth):
    if rel in seen or depth > 16:
        return
    seen.add(rel)
    text = repo.text(rel)
    if text is None:
        return
    saved, ev.list_dir = ev.list_dir, _abs_dir(rel)
    body = 0
    for cmd in parse_cmake(text):
        n, a = cmd.name, cmd.args
        if n in ("function", "macro"):
            body += 1
            continue
        if n in ("endfunction", "endmacro"):
            body = max(0, body - 1)
            continue
        if body:
            continue
        ev.update(cmd)
        before = st.hook is None
        if n == "include" and a:
            for v in ev.values(a[0]):
                for t in _include_targets(repo, ev, v):
                    if is_engine_path(t):
                        st.hook = st.hook or f"{rel}:{cmd.line}"
                    else:
                        _walk_cmake(repo, t, ev, seen, st, links, depth + 1)
        elif n == "add_subdirectory" and a:
            for v in ev.values(a[0]):
                for p in ev.absolute(v):
                    r = repo_rel(p)
                    if r and is_engine_path(r):
                        st.hook = st.hook or f"{rel}:{cmd.line}"
        elif n == "include_directories":
            for v in ev.flat(a):
                if v not in _SCOPE_KEYWORDS:
                    why = cmake_path_problem(repo, v, "include_dir", ev)
                    if why:
                        st.items.append((rel, cmd.line, f"include_directories() {why}", False, before))
        elif n in ("add_definitions", "add_compile_options") or \
                (n in ("set", "string") and any(_LANG_FLAGS.match(x[0]) for x in a[:2])):
            for text_, _k in a:
                tok = force_include_token(text_)
                if tok:
                    st.items.append((rel, cmd.line, f"{n}() force-includes a header ({tok})",
                                     n == "add_compile_options", before))
                    break
        elif n == "link_libraries":
            for v in ev.flat(a):
                why = links.item(v, ev)
                if why:
                    st.items.append((rel, cmd.line, f"link_libraries() {why}", True, before))
        elif n == "add_link_options":
            for v in ev.flat(a):
                for t in v.split():
                    why = links.flag(t, ev)
                    if why:
                        st.items.append((rel, cmd.line, f"add_link_options() {why}", True, before))
    ev.list_dir = saved


# ------------------------------------------------------------------------------------------------------------------
# R3: Python imports
# ------------------------------------------------------------------------------------------------------------------

def stdlib_module_names():
    names = set(getattr(sys, "stdlib_module_names", ()))
    if not names:  # Python < 3.10
        import pkgutil
        import sysconfig
        std = sysconfig.get_paths()["stdlib"]
        names = set(sys.builtin_module_names)
        names.update(m.name for m in pkgutil.iter_modules([std, os.path.join(std, "lib-dynload")]))
    names.add("__future__")
    return names


def engine_python_modules(scan):
    """Dotted names under which the engine's Python files can be imported, and the engine's packages."""
    mods, pkgs = set(), set()
    for rel in scan:
        if not rel.endswith(".py"):
            continue
        parts = rel[:-3].split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        for k in range(len(parts)):
            mods.add(".".join(parts[k:]))
        for j in range(2, len(parts)):
            for k in range(j):
                pkgs.add(".".join(parts[k:j]))
    for d in ENGINE_DIRS:
        parts = d.split("/")
        pkgs.update((".".join(parts), parts[-1]))
    return mods, pkgs


def check_imports(repo, scan, texts, rep):
    std = stdlib_module_names()
    mods, pkgs = engine_python_modules(scan)
    legacy_bare = {_base(r)[:-3] for r in repo.files if r.endswith(".py") and not is_engine_path(r)}

    def allowed(name):
        if not name:
            return False
        if name.split(".", 1)[0] in std or name.split(".", 1)[0] in PYTHON_THIRD_PARTY:
            return True
        if name in mods or name in pkgs:
            return "." in name or name not in legacy_bare
        return False

    def reason(name):
        hint = " (gguf-py is for cross-checks outside the repository)" if name.split(".")[0] == "gguf" else ""
        if name in mods and "." not in name and name in legacy_bare:
            return f"imports {name}, a name that is also a legacy module; import it by its package path"
        return f"imports {name}: not the standard library, numpy, jinja2 or one of the engine's modules{hint}"

    for rel in scan:
        if not rel.endswith(".py") or texts.get(rel) is None:
            continue
        try:
            tree = ast.parse(texts[rel], filename=rel)
        except SyntaxError as e:
            rep.add("R3", rel, e.lineno or 0, f"cannot be parsed ({e.msg}), so its imports cannot be checked")
            continue
        package = rel[:-3].split("/")[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if not allowed(al.name):
                        rep.add("R3", rel, node.lineno, reason(al.name))
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base_parts = package[:len(package) - node.level + 1] if node.level <= len(package) else None
                    if base_parts is None:
                        rep.add("R3", rel, node.lineno, "a relative import that leaves the repository")
                        continue
                    base = ".".join(base_parts + ([node.module] if node.module else []))
                else:
                    base = node.module or ""
                if allowed(base):
                    continue
                names = [al.name for al in node.names]
                bad = [nm for nm in names if nm == "*" or not allowed(f"{base}.{nm}")]
                if bad:
                    shown = base + "." + bad[0] if bad[0] != "*" else base + ".*"
                    rep.add("R3", rel, node.lineno, reason(shown) if bad[0] != "*" else
                            f"imports * from {base}: not one of the engine's modules")
            elif isinstance(node, ast.Call):
                f = node.func
                dyn = (isinstance(f, ast.Name) and f.id in ("__import__", "import_module")) or \
                      (isinstance(f, ast.Attribute) and f.attr == "import_module" and
                       isinstance(f.value, ast.Name) and f.value.id == "importlib")
                if not dyn:
                    continue
                arg = node.args[0] if node.args else None
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if not arg.value.startswith(".") and not allowed(arg.value):
                        rep.add("R3", rel, node.lineno, reason(arg.value))
                else:
                    rep.add("R3", rel, node.lineno, "a dynamic import the guard cannot check; import by name")


# ------------------------------------------------------------------------------------------------------------------
# R4 and R5: copy check
# ------------------------------------------------------------------------------------------------------------------

_WAIVER_RE = re.compile(re.escape(REF_WAIVER) + r"\b[ \t]*([^\n]*)")


def ref_waiver(text):
    """The reason given by the file's R5 waiver, "" for a waiver without a reason, None without a waiver."""
    m = _WAIVER_RE.search(text or "")
    if not m:
        return None
    reason = m.group(1).strip()
    for closer in ("*/", "-->", "#}", "%}"):
        if reason.endswith(closer):
            reason = reason[:-len(closer)].strip()
    return reason


def corpus_documents(repo, rel):
    if _ext(rel) in _DIFF_EXTS:
        text = repo.text(rel)
        return None if text is None else diff_documents(text)
    style = code_style(rel)
    if not style:
        return None
    text = repo.text(rel)
    return None if text is None else [normalised_lines(text, style)]


def check_copies(repo, scan, texts, rep):
    engine = {}
    for rel in scan:
        style = code_style(rel)
        if style and texts.get(rel) is not None:
            engine[rel] = normalised_lines(texts[rel], style)
    windows, line_set = {}, set()
    for rel, lines in engine.items():
        norms = [nrm for _, nrm in lines]
        line_set.update(norms)
        for i in range(len(norms) - WINDOW + 1):
            windows.setdefault(tuple(norms[i:i + WINDOW]), []).append((rel, i))
    rep.stats["engine_code_files"] = len(engine)
    rep.stats["engine_windows"] = len(windows)
    for rule, patterns, what in (("R4", LEGACY_CORPUS, "legacy code"), ("R5", REF_CORPUS, "the llama.cpp reference")):
        corpus = [r for r in repo.files if any(_match(p, r) for p in patterns) and not is_engine_path(r)
                  and r != GUARD_REL]
        hits, nfiles, nlines = {}, 0, 0
        for crel in corpus:
            docs = corpus_documents(repo, crel)
            if docs is None:
                continue
            nfiles += 1
            for doc in docs:
                nlines += len(doc)
                if not windows:
                    continue
                norms, run = [nrm for _, nrm in doc], 0
                for k, nrm in enumerate(norms):
                    if nrm not in line_set:
                        run = 0
                        continue
                    run += 1
                    if run >= WINDOW:
                        for h in windows.get(tuple(norms[k - WINDOW + 1:k + 1]), ()):
                            hits.setdefault(h, (crel, doc[k - WINDOW + 1][0]))
        rep.stats[f"{rule}_corpus_files"] = nfiles
        rep.stats[f"{rule}_corpus_lines"] = nlines
        _report_runs(rule, what, hits, engine, texts, rep)


def _report_runs(rule, what, hits, engine, texts, rep):
    by_file = {}
    for (rel, i), src in hits.items():
        by_file.setdefault(rel, []).append((i, src))
    for rel, items in sorted(by_file.items()):
        items.sort()
        lines = engine[rel]
        reason = ref_waiver(texts.get(rel)) if rule == "R5" else None
        runs, start, prev, first = [], None, None, None
        for i, src in items:
            if start is not None and i == prev + 1:
                prev = i
                continue
            if start is not None:
                runs.append((start, prev, first))
            start, prev, first = i, i, src
        runs.append((start, prev, first))
        for a, b, (crel, cline) in runs:
            l0, l1 = lines[a][0], lines[b + WINDOW - 1][0]
            msg = (f"lines {l0}-{l1}: {b - a + WINDOW} consecutive non-trivial lines (compared without whitespace "
                   f"and comments) are identical to {what} at {crel}:{cline}")
            if reason:
                rep.add(rule, rel, l0, msg + f" [waived: {reason}]", waived=True)
            else:
                rep.add(rule, rel, l0, msg + (" (the file's allow-ref waiver gives no reason)"
                                              if reason == "" else ""))


# ------------------------------------------------------------------------------------------------------------------
# Driver and output
# ------------------------------------------------------------------------------------------------------------------

def run_guard(root, assume_wired=False):
    t0 = time.monotonic()
    repo = Repo(root)
    rep = Report(repo.root)
    scan = [r for r in repo.files if is_engine_path(r)]
    for pat in SCAN_PATTERNS:
        rep.scanned[pat] = sum(1 for r in scan if _match(pat, r))
        if not rep.scanned[pat]:
            rep.note(f"{pat}: nothing to scan")
    texts = {r: repo.text(r) for r in scan}
    check_words(repo, scan, rep)
    check_includes(repo, scan, texts, rep)
    legacy, ncm = legacy_cmake_targets(repo)
    rep.stats["legacy_cmake_files"], rep.stats["legacy_targets"] = ncm, len(legacy)
    links = LinkChecker(repo, legacy)
    check_engine_cmake(repo, scan, texts, rep, links)
    check_inherited(repo, rep, links, assume_wired)
    check_imports(repo, scan, texts, rep)
    check_copies(repo, scan, texts, rep)
    rep.violations.sort(key=lambda f: (f.rule, f.path, f.line, f.message))
    rep.waived.sort(key=lambda f: (f.rule, f.path, f.line, f.message))
    rep.stats["scanned_files"] = len(scan)
    rep.elapsed = time.monotonic() - t0
    return rep


def allowlists():
    return {
        "link": list(LINK_ALLOWLIST),
        "link_variables": list(ALLOWED_LINK_VARIABLES),
        "engine_target_prefixes": list(ENGINE_TARGET_PREFIXES),
        "third_party_headers": list(ALLOWED_THIRD_PARTY_HEADERS),
        "third_party_include_dirs": list(ALLOWED_THIRD_PARTY_DIRS),
        "toolkit_includes": list(TOOLKIT_INCLUDES),
        "python": ["the standard library (sys.stdlib_module_names)"] + list(PYTHON_THIRD_PARTY) +
                  ["the engine's own modules (serve/qwen4*.py, tools/qwen4/**, tests/qwen4moe/**)"],
    }


def report_dict(rep):
    return {
        "ok": rep.ok,
        "root": rep.root,
        "elapsed_s": round(rep.elapsed, 3),
        "scanned": rep.scanned,
        "counts": rep.counts(),
        "violations": [f.as_dict() for f in rep.violations],
        "waived": [f.as_dict() for f in rep.waived],
        "notes": rep.notes,
        "stats": rep.stats,
        "compat_headers": rep.info.get("compat_headers", []),
        "engine_hook": rep.info.get("engine_hook"),
        "allowlists": allowlists(),
    }


def report_text(rep, verbose=False):
    out = [f"qwen4moe clean-room guard: {rep.root}"]
    out.append("scanned: " + ", ".join(f"{p} {n if n else 'nothing to scan'}" for p, n in rep.scanned.items()))
    s = rep.stats
    out.append(f"compared with: legacy code {s.get('R4_corpus_files', 0)} files / {s.get('R4_corpus_lines', 0)} "
               f"lines, llama.cpp reference {s.get('R5_corpus_files', 0)} files / {s.get('R5_corpus_lines', 0)} "
               f"lines; {s.get('legacy_targets', 0)} CMake targets outside the engine")
    for f in rep.violations:
        out.append(f"{f.location()}: {f.rule}: {f.message}")
    for f in rep.waived:
        out.append(f"{f.location()}: {f.rule} (waived): {f.message}")
    for n in rep.notes:
        out.append(f"note: {n}")
    if verbose:
        for k, v in allowlists().items():
            out.append(f"allowlist {k}: {', '.join(v)}")
        out.append(f"compat headers ({len(rep.info.get('compat_headers', []))}): "
                   + ", ".join(rep.info.get("compat_headers", [])))
        out.append("stats: " + ", ".join(f"{k}={v}" for k, v in sorted(s.items())))
    counts = ", ".join(f"{r}: {c}" for r, c in rep.counts().items() if c)
    waived = f"; waived: {len(rep.waived)}" if rep.waived else ""
    verdict = "OK, no violations" if rep.ok else f"FAILED, {len(rep.violations)} violations ({counts})"
    out.append(f"result: {verdict}{waived} in {rep.elapsed:.2f} s")
    return mask("\n".join(out))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="check_qwen4moe_clean.py",
                                 description="Clean-room guard for the qwen4moe engine (docs/QWEN4MOE_PLAN.md, "
                                             "section 4). Exit status 0 clean, 1 violations, 2 error.")
    ap.add_argument("--root", default=DEFAULT_ROOT, help="repository root (default: the one this script is in)")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    ap.add_argument("--verbose", "-v", action="store_true", help="also print the allowlists, compat headers, stats")
    ap.add_argument("--assume-wired", action="store_true",
                    help="check what the engine would inherit from the top-level CMakeLists.txt even before it "
                         "includes cmake/qwen4moe.cmake")
    ap.add_argument("--self-test", action="store_true",
                    help="build temporary trees with one violation per rule and a clean one, and check the verdicts")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print(mask(f"error: --root {root} is not a directory"), file=sys.stderr)
        return 2
    try:
        rep = run_guard(root, assume_wired=args.assume_wired)
    except Exception:  # an internal error must not pass as a clean run
        print(mask("error: the guard failed\n" + traceback.format_exc()), file=sys.stderr)
        return 2
    print(mask(json.dumps(report_dict(rep), indent=2)) if args.json else report_text(rep, args.verbose))
    return 0 if rep.ok else 1


# ------------------------------------------------------------------------------------------------------------------
# Self-test: temporary trees, one violation per rule, and a clean tree
# ------------------------------------------------------------------------------------------------------------------

_FX_LEGACY_CPP = """\
// legacy attention score (self-test fixture)
#include <cmath>

static float legacy_score(const float * q, const float * k, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
        acc += q[i] * k[i];
    }
    float scale = 1.0f / std::sqrt((float) n);
    acc *= scale;
    if (acc > 30.0f) {
        acc = 30.0f;
    } else {
        acc = acc * 0.5f + 0.25f;
    }
    int bucket = (int) (acc * 4.0f);
    bucket = bucket < 0 ? 0 : bucket;
    return acc + (float) bucket * 0.001f;
}
"""

_FX_LEGACY_PY = """\
def legacy_pack(rows, scale):
    out = []
    for r in rows:
        q = int(round(r / scale))
        q = max(-128, min(127, q))
        out.append(q & 0xFF)
    total = sum(out)
    check = total % 251
    header = bytes([check, len(out) & 0xFF])
    return header + bytes(out)
"""

_FX_REF_CPP = """\
ggml_tensor * build_gate(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w) {
    ggml_tensor * g = ggml_mul_mat(ctx, w, x);
    g = ggml_sigmoid(ctx, g);
    g = ggml_scale(ctx, g, 2.0f);
    ggml_tensor * y = ggml_mul(ctx, x, g);
    y = ggml_cont(ctx, y);
    y = ggml_reshape_2d(ctx, y, y->ne[0], y->ne[1]);
    ggml_tensor * z = ggml_add(ctx, y, x);
    z = ggml_rms_norm(ctx, z, 1e-6f);
    return z;
}
"""

_FX_REF_DIFF = """\
commit 0000000000000000000000000000000000000000
    self-test fixture

diff --git a/conversion/qwen4exp.py b/conversion/qwen4exp.py
--- a/conversion/qwen4exp.py
+++ b/conversion/qwen4exp.py
@@ -1,3 +1,12 @@
 import os
+def ple_layers(hparams):
+    ids = hparams.get("ple_layer_ids") or []
+    ids = [int(i) for i in ids]
+    ids.sort()
+    seen = set()
+    out = [i for i in ids if not (i in seen or seen.add(i))]
+    n = hparams["num_hidden_layers"]
+    bad = [i for i in out if i < 0 or i >= n]
+    assert not bad, bad
+    return out
"""

_FX_ENGINE_CMAKE = """\
# Project Maya - qwen4moe (self-test fixture)
get_filename_component(_q4_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(_q4_src "${_q4_root}/src/qwen4moe")
find_package(Threads REQUIRED)
file(GLOB _q4_sources CONFIGURE_DEPENDS "${_q4_src}/*.cpp")
list(REMOVE_ITEM _q4_sources "${_q4_src}/q4_main.cpp")
add_library(q4_core STATIC ${_q4_sources})
target_include_directories(q4_core PUBLIC "${_q4_src}" "${_q4_root}/third_party/ggml")
target_link_libraries(q4_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS} m)
set(_q4_backend_libs "")
if(MAYA_ENABLE_CUDA)
  add_library(q4_gpu STATIC "${_q4_src}/gpu/q4_k.cu")
  target_link_libraries(q4_gpu PUBLIC CUDA::cudart)
  list(APPEND _q4_backend_libs q4_gpu)
elseif(MAYA_ENABLE_HIP)
  add_library(q4_gpu STATIC "${_q4_src}/gpu/q4_k.cu")
  target_link_libraries(q4_gpu PUBLIC hip::host)
  list(APPEND _q4_backend_libs q4_gpu)
endif()
if(MAYA_ENABLE_SYCL)
  add_library(q4_sycl STATIC "${_q4_src}/sycl/q4_k.cpp")
  target_compile_options(q4_sycl PRIVATE -fsycl -ffp-contract=off)
  target_link_options(q4_sycl PUBLIC -fsycl)
  list(APPEND _q4_backend_libs q4_sycl)
endif()
add_executable(maya-qwen4moe "${_q4_src}/q4_main.cpp")
target_link_libraries(maya-qwen4moe PRIVATE ${_q4_backend_libs} q4_core)
if(MSVC)
  target_compile_options(maya-qwen4moe PRIVATE /utf-8 /W4 /permissive-)
  target_link_options(maya-qwen4moe PRIVATE /FIXED:NO)
endif()
file(GLOB _q4_tests CONFIGURE_DEPENDS "${_q4_root}/tests/qwen4moe/test_*.cpp")
foreach(_t ${_q4_tests})
  get_filename_component(_n "${_t}" NAME_WE)
  add_executable(q4_${_n} "${_t}")
  target_include_directories(q4_${_n} PRIVATE "${_q4_root}/tests/qwen4moe")
  target_link_libraries(q4_${_n} PRIVATE ${_q4_backend_libs} q4_core)
  add_test(NAME q4_${_n} COMMAND q4_${_n} WORKING_DIRECTORY "${_q4_root}")
endforeach()
message(STATUS "qwen4moe: built without -include flags")
"""

_FX_ENGINE_CMAKE_BAD = """\
target_link_libraries(q4_core PRIVATE maya_kernels)
target_link_libraries(q4_core PRIVATE maya_hip_runtime)
target_link_libraries(q4_core PRIVATE legacy_util)
target_link_libraries(q4_core PRIVATE hipblaslt)
target_compile_options(q4_core PRIVATE -include compat.h)
target_compile_options(q4_core PRIVATE /FIcompat.h)
target_include_directories(q4_core PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_sources(q4_core PRIVATE ${_q4_root}/src/core/legacy_attn.cpp)
include(hip_backend)
add_library(q4_alias ALIAS maya_kernels)
"""

_FX_ROOT_CMAKE = """\
cmake_minimum_required(VERSION 3.21)
project(fixture LANGUAGES CXX)
add_compile_definitions(MAYA_VERSION="1.0")
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
add_library(maya_kernels STATIC src/core/legacy_attn.cpp)
add_library(legacy_util STATIC src/core/legacy_attn.cpp)
add_executable(maya src/core/legacy_attn.cpp)
target_link_libraries(maya PRIVATE maya_kernels legacy_util)
include(cmake/hip_backend.cmake)
@BAD@
include(cmake/qwen4moe.cmake)
"""

_FX_ROOT_CMAKE_BAD = """\
add_compile_options(-include ${CMAKE_SOURCE_DIR}/include/maya/hip_compat/cuda_runtime.h)
include_directories(include)"""

_FX_CLEAN_CPP = """\
// Project Maya - qwen4moe (self-test fixture: allowed includes; seven lines shared with legacy code)
#include "q4_ok.h"
#include "gpu/q4_gpu.h"
#include "../../third_party/ggml/ggml-common.h"
#include "ggml-common.h"
#include "ggml.h"
#include <cuda_runtime.h>
#include <hip/hip_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <vector>
#if __has_include(<sycl/sycl.hpp>)
#endif
// #include "maya/core/graph.hpp" is a comment, not an include
float q4_score(const float * q, const float * k, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
        acc += q[i] * k[i];
    }
    float scale = 1.0f / std::sqrt((float) n);
    acc *= scale;
    if (acc > 30.0f) {
        acc = 30.0f;
    } else {
        return acc;
    }
    return 0.0f;
}
"""

_FX_BAD_INCLUDES = """\
#include "maya/core/graph.hpp"
#include "../../include/maya/hip_compat/cuda_runtime.h"
#include "ds4_peer_cuda_compat.cuh"
#include <core/graph.hpp>
#include "../../src/core/legacy_attn.cpp"
#include Q4_HEADER
#include "../../../outside.h"
#if __has_include(<maya/core/graph.hpp>)
#endif
// #include "maya/core/commented_out.hpp"
"""

_FX_COPIED_CPP = """\
// Project Maya - qwen4moe (self-test fixture: a pasted block, reformatted)
#include "q4_ok.h"

static float legacy_score(const float *q,   const float *k, int n) {  // pasted
\tfloat acc = 0.0f;

\tfor (int i = 0; i < n; ++i) {
\t\tacc += q[i]*k[i];
\t}
\t/* the scale */ float scale = 1.0f / std::sqrt((float)n);
\tacc *= scale;
\tif (acc > 30.0f) {
\t\tacc = 30.0f;
\t} else {
\t\tacc = acc*0.5f + 0.25f;
\t}
\tint bucket = (int)(acc * 4.0f);
}
"""


def _fixture(word, dirty):
    """{path: content} of a small repository; dirty adds one or more violations of every rule."""
    w, cap = word.lower(), word.capitalize()
    f = {
        "CMakeLists.txt": _FX_ROOT_CMAKE.replace("@BAD@\n", (_FX_ROOT_CMAKE_BAD + "\n") if dirty else ""),
        "cmake/hip_backend.cmake": "add_library(maya_hip_runtime INTERFACE)\n"
                                   "target_compile_options(maya_hip_runtime INTERFACE -include "
                                   "${CMAKE_SOURCE_DIR}/include/maya/hip_compat/cuda_runtime.h)\n",
        "cmake/qwen4moe.cmake": _FX_ENGINE_CMAKE + (_FX_ENGINE_CMAKE_BAD if dirty else ""),
        "include/maya/core/graph.hpp": "#pragma once\nnamespace maya { struct graph; }\n",
        "include/maya/hip_compat/cuda_runtime.h": "#pragma once\n",
        "include/maya/sycl_compat/glm/nvtx3/nvToolsExt.h": "#pragma once\n",
        "src/core/legacy_attn.cpp": _FX_LEGACY_CPP,
        "src/ds4/ds4_peer_cuda_compat.cuh": "#pragma once\n",
        "third_party/ggml/ggml-common.h": "#pragma once\ntypedef struct { unsigned short d; } block_fx;\n",
        "ref/upstream-llama.cpp/ggml.h": "#pragma once\n",
        "ref/llama.cpp-qwen4/src/models/qwen4exp.cpp": _FX_REF_CPP,
        "ref/llama.cpp-qwen4/pr-fixture.diff": _FX_REF_DIFF,
        "serve/__init__.py": "",
        "serve/server.py": "def serve():\n    return 0\n",
        "tools/legacy_tool.py": "def legacy():\n    return 1\n",
        "tools/gguf_reader.py": "def read():\n    return None\n",
        f"tools/{w}/pack.py": _FX_LEGACY_PY,
        # the engine
        "src/qwen4moe/q4_ok.h": "#pragma once\nint q4_ok();\n",
        "src/qwen4moe/gpu/q4_gpu.h": "#pragma once\n",
        "src/qwen4moe/q4_ok.cpp": _FX_CLEAN_CPP,
        "src/qwen4moe/q4_main.cpp": "int main() { return 0; }\n",
        "src/qwen4moe/ref_waived.cpp": "// q4-guard: allow-ref the gate formula, kept line for line on purpose\n"
                                       + _FX_REF_CPP,
        "tests/qwen4moe/CMakeLists.txt": "cmake_minimum_required(VERSION 3.21)\nproject(q4_fixture CXX)\n"
                                         "include(\"${CMAKE_CURRENT_LIST_DIR}/../../cmake/qwen4moe.cmake\")\n",
        "tests/qwen4moe/test_ok.cpp": "#include \"q4_ok.h\"\nint main() { return q4_ok(); }\n",
        "tests/qwen4moe/test_tool.py": "import subprocess\nimport unittest\nimport q4gguf\n",
        "tools/qwen4/q4gguf.py": "import struct\nimport numpy as np\n",
        "tools/qwen4/make_tiny.py": "from __future__ import annotations\nimport argparse\nimport importlib\n"
                                    "import q4gguf\nfrom . import q4gguf as g2\nfrom tools.qwen4 import q4gguf as g3\n"
                                    "from serve import qwen4_other\nmod = importlib.import_module(\"json\")\n",
        "serve/qwen4_tokenizer.py": "import json\nimport re\nimport numpy as np\nfrom jinja2 import Environment\n"
                                    "from . import qwen4_other\nimport qwen4_other as other2\n",
        "serve/qwen4_other.py": "import os\n",
    }
    if dirty:
        f.update({
            "src/qwen4moe/bad_includes.cpp": _FX_BAD_INCLUDES,
            "src/qwen4moe/copied.cpp": _FX_COPIED_CPP,
            "src/qwen4moe/ref_copy.cpp": "// Project Maya - qwen4moe (self-test fixture)\n" + _FX_REF_CPP,
            "tools/qwen4/bad_imports.py": "import gguf\nfrom serve import server\nimport gguf_reader\n"
                                          "from .. import legacy_tool\nimport importlib\n"
                                          "importlib.import_module(\"torch\")\n",
            "tools/qwen4/pack_copy.py": "# Project Maya - qwen4moe (self-test fixture)\n"
                                        + _FX_LEGACY_PY.replace("rows, scale):", "rows, scale):  # pasted")
                                        .replace("    header = bytes([check, len(out) & 0xFF])\n", "")
                                        .replace("header + bytes(out)", "bytes(out)"),
            "tools/qwen4/diff_copy.py": "".join(ln[1:] + "\n" for ln in _FX_REF_DIFF.splitlines()
                                                if ln.startswith("+") and not ln.startswith("+++")),
            "tests/qwen4moe/notes.txt": f"first line\nsee the {cap} notes\n",
            f"tests/qwen4moe/{w}_names.txt": "nothing\n",
        })
    return f


def _write_tree(root, files):
    for rel, content in files.items():
        p = os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)


def _line_of(files, rel, marker):
    for no, line in enumerate(files[rel].split("\n"), 1):
        if marker in line:
            return no
    raise KeyError(f"{rel}: {marker}")


def self_test():
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    words = forbidden_words()
    word = words[0]
    with open(os.path.abspath(__file__), "rb") as fh:
        own = fh.read().lower()
    check("the guard's own source spells no forbidden word", words and all(w.encode() not in own for w in words))

    tmp = tempfile.mkdtemp(prefix="q4guard-")
    try:
        # 1. a clean tree passes, with its R5 waiver honoured
        clean_files = _fixture(word, dirty=False)
        clean = os.path.join(tmp, "clean")
        _write_tree(clean, clean_files)
        rep = run_guard(clean)
        check("clean tree: no violations", rep.ok, "; ".join(f"{f.location()} {f.rule} {f.message}"
                                                             for f in rep.violations)[:2000])
        check("clean tree: the allow-ref waiver turns R5 into a waived finding",
              [f.path for f in rep.waived] == ["src/qwen4moe/ref_waived.cpp"], str([f.path for f in rep.waived]))
        check("clean tree: the inherited-settings check ran (fixture CMakeLists.txt includes the engine)",
              rep.info.get("engine_hook") == "CMakeLists.txt:" + str(_line_of(clean_files, "CMakeLists.txt",
                                                                              "qwen4moe.cmake")))
        check("clean tree: the allowed ggml header is noted",
              any("third_party/ggml/ggml-common.h" in n for n in rep.notes))

        # 2. a dirty tree: every rule fires where expected
        dirty_files = _fixture(word, dirty=True)
        dirty = os.path.join(tmp, "dirty")
        _write_tree(dirty, dirty_files)
        symlink = True
        try:
            os.symlink(os.path.join("..", "..", "include", "maya", "core", "graph.hpp"),
                       os.path.join(dirty, "src", "qwen4moe", "linked.hpp"))
        except (OSError, NotImplementedError):
            symlink = False
        rep = run_guard(dirty)
        found = {(f.rule, f.path, f.line) for f in rep.violations}
        w = word.lower()
        expect = []
        bi = "src/qwen4moe/bad_includes.cpp"
        for marker in ('"maya/core/graph.hpp"', "hip_compat/cuda_runtime.h", "ds4_peer_cuda_compat.cuh",
                       "<core/graph.hpp>", "legacy_attn.cpp", "Q4_HEADER", "outside.h", "__has_include"):
            expect.append(("R1", bi, _line_of(dirty_files, bi, marker), marker))
        if symlink:
            expect.append(("R1", "src/qwen4moe/linked.hpp", 0, "symlink"))
        cm = "cmake/qwen4moe.cmake"
        for marker in ("maya_kernels)", "maya_hip_runtime", "legacy_util", "hipblaslt", "-include compat.h",
                       "/FIcompat.h", "${CMAKE_SOURCE_DIR}/include", "target_sources", "include(hip_backend)",
                       "ALIAS maya_kernels"):
            expect.append(("R2", cm, _line_of(dirty_files, cm, marker), marker))
        for marker in ("add_compile_options(-include", "include_directories(include)"):
            expect.append(("R2", "CMakeLists.txt", _line_of(dirty_files, "CMakeLists.txt", marker),
                           "inherited " + marker))
        bp = "tools/qwen4/bad_imports.py"
        for marker in ("import gguf\n", "serve import server", "gguf_reader", "legacy_tool", "\"torch\""):
            expect.append(("R3", bp, _line_of(dirty_files, bp, marker.strip()), marker.strip()))
        expect.append(("R4", "src/qwen4moe/copied.cpp",
                       _line_of(dirty_files, "src/qwen4moe/copied.cpp", "legacy_score"), "pasted C++"))
        expect.append(("R4", "tools/qwen4/pack_copy.py",
                       _line_of(dirty_files, "tools/qwen4/pack_copy.py", "def legacy_pack"), "pasted Python"))
        expect.append(("R5", "src/qwen4moe/ref_copy.cpp",
                       _line_of(dirty_files, "src/qwen4moe/ref_copy.cpp", "build_gate"), "pasted reference"))
        expect.append(("R5", "tools/qwen4/diff_copy.py", 1, "pasted from the PR diff"))
        expect.append(("R6", "tests/qwen4moe/notes.txt", 2, "word in content"))
        expect.append(("R6", f"tests/qwen4moe/{w}_names.txt", 0, "word in a path"))
        for rule, path, line, what in expect:
            check(f"dirty tree: {rule} fires at {mask(path)}:{line} ({mask(what)})", (rule, path, line) in found)
        check("dirty tree: every rule fires", {f.rule for f in rep.violations} == set(RULES),
              str(sorted({f.rule for f in rep.violations})))
        expected_keys = {(r, p, ln) for r, p, ln, _ in expect}
        extra = [f for f in rep.violations if (f.rule, f.path, f.line) not in expected_keys]
        check("dirty tree: no unexpected findings", not extra,
              mask("; ".join(f"{f.location()} {f.rule} {f.message}" for f in extra))[:2000])
        check("dirty tree: the commented-out include is ignored",
              ("R1", bi, _line_of(dirty_files, bi, "commented_out")) not in found)
        r4_masked = [f for f in rep.violations if f.path == "tools/qwen4/pack_copy.py"]
        check("dirty tree: R4 names the legacy file, masked",
              r4_masked and "<masked>/pack.py" in mask(r4_masked[0].message))
        text = report_text(rep, verbose=True)
        blob = mask(json.dumps(report_dict(rep)))
        check("output never spells the forbidden word", all(x not in text.lower() and x not in blob.lower()
                                                             for x in words))

        # 3. the command line: exit status and JSON
        cli = [sys.executable, os.path.abspath(__file__)]
        r = subprocess.run(cli + ["--root", clean], capture_output=True, text=True)
        check("command line: clean tree exits 0", r.returncode == 0, r.stdout[-500:] + r.stderr[-500:])
        r = subprocess.run(cli + ["--root", dirty, "--json"], capture_output=True, text=True)
        try:
            doc = json.loads(r.stdout)
        except ValueError:
            doc = {}
        check("command line: dirty tree exits 1 with a JSON report", r.returncode == 1 and doc.get("ok") is False
              and sum(doc.get("counts", {}).values()) == len(rep.violations), f"exit {r.returncode}")
        r = subprocess.run(cli + ["--root", os.path.join(tmp, "missing")], capture_output=True, text=True)
        check("command line: a missing --root exits 2", r.returncode == 2)

        # 4. a tree without any engine file: nothing to scan, and it passes
        empty = os.path.join(tmp, "empty")
        _write_tree(empty, {"CMakeLists.txt": "project(x)\n", "src/core/a.cpp": "int a;\n"})
        rep = run_guard(empty)
        check("tree without engine files: passes with 'nothing to scan' for every path",
              rep.ok and sum(1 for n in rep.notes if n.endswith("nothing to scan")) == len(SCAN_PATTERNS))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    width = max(len(n) for n, _, _ in results)
    for name, ok, detail in results:
        print(mask(f"self-test {'ok  ' if ok else 'FAIL'} {name.ljust(width)}" + ("" if ok or not detail
                                                                                else f"  [{detail}]")))
    failed = sum(1 for _, ok, _ in results if not ok)
    print(f"self-test: {len(results) - failed}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
