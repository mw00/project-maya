#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/clean-checks.md
"""Check Maya-Core and its modules, application, tests, build files and documents.

See docs/maya-core/spec/clean-checks.md for scope, corpus setup and exceptions.
Exit 0 clean, 1 violations, 2 usage or configuration error.
"""

from __future__ import annotations

import fingerprints
import argparse
import ast
import bisect
import codecs
import fnmatch
import hashlib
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
from pathlib import Path

# ------------------------------------------------------------------------------------------------------------------
# What is scanned, what it is compared with, and what is allowed
# ------------------------------------------------------------------------------------------------------------------

DEFAULT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# the clean set: the engine tree, the rest of the plan's list (section 4), and any other path naming the engine
ENGINE_DIRS = ("maya-core", "tests/maya-core", "tools/qwen4", "models", "tools/ci", "maya_app", "serve/web")
CLEAN_PATTERNS = (
    "models/**", "maya_app/**", "tools/ci/**", "serve/web/**", "docs/maya-core/**",
    "maya-core/**",
    "tests/maya-core/**",
    "tools/qwen4/**",
    "cmake/maya-core.cmake",
    "serve/qwen4*.py",
    "serve/web/qwen4*",
    "serve/test_qwen4*.py",
    "tools/qwen4moe_*.py",
    "tools/*_qwen4moe.py",
    "tools/test_*qwen4*.py",
    ".github/workflows/*qwen4*",
)
CLEAN_NAMES = ("qwen4moe", "maya-core")
CLEAN_EXCLUDED = ("docs", "data", "ref", "third_party")  # never in the clean set
CORPUS_EXCLUDED = ("third_party", "ref")                 # never legacy code
# Sibling Maya engines that derived scaffolding from qwen4moe. These files STAY in the R4 corpus (never blanket-
# excluded): only specific 8-line window digests pinned per exact (clean, sibling) file pair in
# SIBLING_PROVENANCE_FILE and verified against the pre-sibling qwen4moe anchor commit (--verify-provenance) are
# recognized as qwen4moe-originated shared material. SIBLING_ENGINE_PATTERNS bounds the sibling paths permitted in
# that manifest; R1, R2, R3, R5, R6, L1, and R4 for all non-shared/novel sibling code remain strictly enforced.
SIBLING_ENGINE_PATTERNS = (
    "src/nemochonk/**",
    "tests/nemochonk/**",
    "serve/nemochonk_vision.py",
)
SIBLING_PROVENANCE_FILE = "tools/qwen4/sibling_shared_provenance.json"
_PROVENANCE_DIGEST_RE = re.compile(r"^[0-9a-f]{24}$")
_PROVENANCE_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_PROVENANCE_BAD_CHARS = ("*", "?", "[", "]")
DOC_PATTERNS = ("docs/maya-core/**", "docs/QWEN4MOE_*")   # the engine's documents: R6 only
GENERATED_DIRS = ("bench/qwen4moe",)  # git-ignored output of make_tiny_gguf.py and q4oracle.py (directory walk only)

# L1, the licence: MayaEngine (maya-core) and built-in model modules use unmodified Apache License, Version 2.0
# (Apache-2.0) with root NOTICE and TRADEMARKS.md (no COMMERCIAL.md in root), while the app (maya_app/), the 16
# public C ABI SDK headers (excluding maya_gpu.h), shared server/web UI, packaging, and general tooling remain MIT.
# All six built-in model families share the engine licence.
ENGINE_LICENSE = "maya-core/LICENSE"
ENGINE_LICENSE_COPIES = (ENGINE_LICENSE, "tests/maya-core/LICENSE", "tools/qwen4/LICENSE", "docs/maya-core/LICENSE")
ENGINE_LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
ENGINE_LICENSE_PATTERNS = (
    "maya-core/**", "models/**", "tests/maya-core/**", "tools/qwen4/**",
    "tools/qwen4moe_*.py", "tools/test_qwen4moe_*.py", "docs/maya-core/**",
    "cmake/maya-core.cmake",
)
ENGINE_SPDX = "SPDX-License-Identifier: Apache-2.0"
LEGACY_ATTR_SPDX = "SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0"
MIT_SPDX = "SPDX-License-Identifier: MIT"
# (a real header line: the marker in a comment, as a source file carries it; a test fixture that spells the marker in a
#  string is not a header)
_SPDX_PREFIX = r"(?m)^[ \t]*(?://+|#+|/\*+|\*+|<!--|;+|--+|rem[ \t]|')[ \t]*"
_SPDX_SUFFIX = r"[ \t]*(?:\*/|-->)?[ \t]*$"
_ENGINE_SPDX_LINE = re.compile(_SPDX_PREFIX + re.escape(ENGINE_SPDX) + _SPDX_SUFFIX)
_LEGACY_ATTR_SPDX_LINE = re.compile(_SPDX_PREFIX + re.escape(LEGACY_ATTR_SPDX) + _SPDX_SUFFIX)
_MIT_SPDX_LINE = re.compile(_SPDX_PREFIX + re.escape(MIT_SPDX) + _SPDX_SUFFIX)
LICENSE_RULE = "L1"
LICENSE_TOOL = "tools/ci/check_clean.py"  # holds SPDX constants itself, outside the engine paths, on purpose
ROOT_LICENSE = "LICENSE"
ROOT_NOTICE = "NOTICE"
ROOT_TRADEMARKS = "TRADEMARKS.md"
FORBIDDEN_ROOT_COMMERCIAL = "COMMERCIAL.md"
MIT_ENFORCED_PACKAGING_EXTS = frozenset((".sh", ".py", ".pyw", ".ps1", ".iss"))

REF_CORPUS = ("ref/llama.cpp-qwen4/**",)
WINDOW = 8
REF_WAIVER = "q4-guard: allow-ref"

# byte-identical copies of reference files that the clean set keeps on purpose: copy -> (source, why)
VENDORED_COPIES = {}
VENDORED_MIN_BYTES = 256  # smaller files are not compared with the reference

HEADER_DIRS = ("src", "maya-core", "include", "tests", "third_party")
ALLOWED_THIRD_PARTY_HEADERS = ()
ALLOWED_THIRD_PARTY_DIRS = ()
TOOLKIT_INCLUDES = (
    "cuda.h", "cuda_runtime.h", "cuda_runtime_api.h", "cuda_fp16.h", "cuda_bf16.h", "cuda_fp8.h",
    "cuda_profiler_api.h", "cublas_v2.h", "mma.h", "nvtx3/nvToolsExt.h",
)

LINK_ALLOWLIST = (
    "CUDA::cudart", "CUDA::cudart_static", "CUDA::cuda_driver",   # NVIDIA (cudart_static: plan section 4, Windows)
    "hip::host", "hip::device",                                  # AMD
    "Threads::Threads",                                          # threads
    "IntelSYCL::SYCL_CXX", "sycl", "sycl7", "sycl8", "sycl9", "-fsycl",  # the SYCL runtime (Linux and Windows names)
    "OpenMP::OpenMP_CXX", "OpenMP::OpenMP_C", "-fopenmp", "-qopenmp", "/openmp",  # OpenMP
    "m", "dl", "rt", "pthread", "-pthread",                      # system libraries
)
ALLOWED_LINK_VARIABLES = ("CMAKE_DL_LIBS", "CMAKE_THREAD_LIBS_INIT", "OpenMP_CXX_LIBRARIES", "OpenMP_C_LIBRARIES")
RUNNER_TARGETS = ("maya_test_cpu", "maya_test_cuda", "maya_test_hip", "maya_test_sycl")
ENGINE_TARGET_PREFIXES = ("q4_", "maya-core", "maya-model-", "test-maya-model-", "maya-backend-", "maya-module-sdk", *RUNNER_TARGETS)
# plan 4(a) bans maya_ and _maya_ names in the engine's CMake; these are the top-level build switches the engine
# follows (MAYA_ENABLE_*, MAYA_BUILD_TESTS) and its own options
ENGINE_MAYA_SWITCHES = ("MAYA_MONOLITH", *RUNNER_TARGETS, "MAYA_STATIC_ENTRY", "MAYA_MODULE_BUILD",
                        "maya_module_v1", "maya_module_entry", "MAYA_ENABLE_CUDA", "MAYA_ENABLE_HIP",
                        "MAYA_ENABLE_SYCL", "MAYA_ENABLE_METAL", "MAYA_BUILD_TESTS",
                        "MAYA_QWEN4MOE")
# the llama.cpp dump tools: standalone programs linked against llama.cpp c1ba741d, each exempt only for the
# CMakeLists.txt directly in its own directory that calls project() (a build of its own), with the libraries it may
# link, and only into the targets that file creates: the oracle (tests/maya-core/oracle/README.md) and the vision
# dump tool (llama.cpp's libmtmd, its image encoder, as well). No other clean-set CMake may include() or
# add_subdirectory() a dump tool's directory or a file in it.
ORACLE_LIBRARIES = ("llama", "ggml", "ggml-base", "ggml-cpu")
DUMP_TOOLS = {
    "tools/qwen4/oracle": ORACLE_LIBRARIES,
    "tools/qwen4/vision": ORACLE_LIBRARIES + ("mtmd",),
}


def dump_tool_libraries(rel, cmds=()):
    """The libraries the dump tool whose standalone CMakeLists.txt is rel (cmds: its parsed commands) may link, or
    None: not a CMakeLists.txt directly in a DUMP_TOOLS directory, or one without project()."""
    if _base(rel) != "CMakeLists.txt" or not any(c.name == "project" for c in cmds):
        return None
    return DUMP_TOOLS.get(rel.rsplit("/", 1)[0] if "/" in rel else "")


def dump_tool_reached(rel):
    """The DUMP_TOOLS directory that holds the repository path rel (or is it), else None."""
    for d in DUMP_TOOLS:
        if rel == d or rel.startswith(d + "/"):
            return d
    return None

PYTHON_THIRD_PARTY = {
    "numpy": "arrays for the tools and tests",
    "jinja2": "the chat template, rendered as the server renders it",
    "regex": "the pre-tokenizer patterns use Unicode property classes (\\p{L}, \\p{N}) that re lacks; a PyPI "
             "package that Maya already installs (setup.py), not Maya code",
    "PIL": "the server's picture module (serve/qwen4moe_vision.py) decodes and resizes a chat's pictures as the "
           "server's other picture modules do; Pillow is a dependency Maya's setup installs, not Maya code",
}

# R6: two names, rot13-encoded so that they are never spelled in the repository
_FORBIDDEN_ROT13 = ("fgengn", "pynhqr", "byynzn")

RULES = ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9")

_SKIP_DIRS = frozenset(("__pycache__", ".pytest_cache", ".mypy_cache", "node_modules"))
_SKIP_ROOT_DIRS = frozenset(("packs", "pack", "mtp", "logs"))  # created on users' machines (.gitignore)
_SKIP_PATHS = frozenset(("third_party/llama.cpp",) + GENERATED_DIRS)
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
# extensions of data and documents: such a clean-set file is not code unless C code reaches it (R1)
DATA_EXTS = frozenset((".md", ".txt", ".rst", ".json", ".jsonl", ".jinja", ".j2", ".yml", ".yaml", ".toml", ".ini",
                       ".cfg", ".csv", ".tsv", ".ids", ".log", ".svg", ".xml", ".sha256", ".q4o", ".bin", ".gguf")
                      + _DIFF_EXTS)
_TEMPLATE_SUFFIXES = (".in", ".tmpl", ".template")


def forbidden_words():
    return tuple(codecs.decode(w, "rot_13") for w in _FORBIDDEN_ROT13)


_MASK_RE = re.compile("|".join(re.escape(w) for w in forbidden_words()), re.I)


def mask(text):
    """Everything the guard prints goes through here: the forbidden words never reach a log."""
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


def in_engine_tree(rel):
    return any(rel == d or rel.startswith(d + "/") for d in ENGINE_DIRS)


def is_clean_path(rel):
    """True for a path of the clean set (by name; --base additions are Repo.is_clean's)."""
    if rel.startswith("docs/maya-core/"):
        return True
    if rel.split("/", 1)[0] in CLEAN_EXCLUDED:
        return False
    if in_engine_tree(rel) or any(_match(p, rel) for p in CLEAN_PATTERNS):
        return True
    return any(name in rel.lower() for name in CLEAN_NAMES)


def is_sibling_engine_path(rel):
    """True for a path eligible as a sibling entry in SIBLING_PROVENANCE_FILE (still scanned by R4)."""
    return any(_match(p, rel) for p in SIBLING_ENGINE_PATTERNS)


def code_style(rel):
    if _base(rel) == "CMakeLists.txt":
        return "hash"
    return _STYLE_BY_EXT.get(_ext(rel))


def clean_style(rel, text):
    """How a clean-set file is compared: its language, or None for data, documents and binaries (R1, R4)."""
    if text is None:
        return None
    style = code_style(rel)
    if style:
        return style
    low = _base(rel).lower()
    for suf in _TEMPLATE_SUFFIXES:
        if low.endswith(suf) and len(low) > len(suf):
            inner = rel[:-len(suf)]
            return code_style(inner) or (None if _ext(inner) in DATA_EXTS else "c")
    return None if _ext(rel) in DATA_EXTS else "c"


# ------------------------------------------------------------------------------------------------------------------
# Repository index and report
# ------------------------------------------------------------------------------------------------------------------

def _git(root, *args, text=True, timeout=120):
    try:
        r = subprocess.run(["git", "-C", root, *args], capture_output=True, text=text, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return r if r.returncode == 0 else None


def _git_listing(root):
    """The repository's files from git (tracked, and untracked ones that are not ignored), or None when root is
    not the top of a git checkout or git cannot be run."""
    r = _git(root, "rev-parse", "--show-toplevel", timeout=60)
    if r is None or not r.stdout.strip():
        return None
    top = os.path.normcase(os.path.realpath(r.stdout.strip()))
    if top != os.path.normcase(os.path.realpath(root)):
        return None
    r = _git(root, "-c", "core.quotepath=off", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
             text=False)
    if r is None:
        return None
    paths = set(r.stdout.split(b"\0"))
    # Some installations ignore the entire local models directory. Still check new module sources.
    models = _git(root, "ls-files", "-z", "--others", "--", "models/", text=False)
    if models is None:
        return None
    paths.update(p for p in models.stdout.split(b"\0") if not p.lower().endswith(
        (b".gguf", b".safetensors", b".bin", b".pt", b".pth", b".onnx")))
    return sorted(p.decode("utf-8", "surrogateescape").replace("\\", "/") for p in paths if p)


def _walk_listing(root, links):
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        rel_dir = "" if rel_dir == "." else rel_dir.replace(os.sep, "/")
        keep = []
        for d in dirnames:
            rel = f"{rel_dir}/{d}" if rel_dir else d
            if d in _SKIP_DIRS or rel in _SKIP_PATHS:
                continue
            if not rel_dir and ((d.startswith(".") and d != ".github") or d.startswith("build") or
                                d in _SKIP_ROOT_DIRS):
                continue
            if os.path.islink(os.path.join(dirpath, d)):
                links.append(rel)
                continue
            keep.append(d)
        dirnames[:] = sorted(keep)
        files.extend(f"{rel_dir}/{f}" if rel_dir else f for f in sorted(filenames))
    return files


class Repo:
    def __init__(self, root, use_git=True):
        self.root = os.path.abspath(root)
        self.files, self.links = [], []
        listed = _git_listing(self.root) if use_git else None
        self.listing = "git" if listed is not None else "directory walk"
        if listed is None:
            listed = _walk_listing(self.root, self.links)
        for rel in listed:
            if rel.startswith("models/") and rel.lower().endswith((".gguf", ".safetensors", ".bin", ".pt", ".pth", ".onnx")):
                continue
            if rel.endswith(_SKIP_SUFFIXES) or any(p in _SKIP_DIRS for p in rel.split("/")[:-1]):
                continue
            full = self.path(rel)
            if os.path.islink(full):
                if rel not in self.links:
                    self.links.append(rel)
                if not os.path.isfile(full):
                    continue
            elif not os.path.isfile(full):
                continue  # deleted in the working tree, or a submodule
            self.files.append(rel)
        self.file_set = frozenset(self.files)
        self.top = frozenset(r.split("/", 1)[0] for r in self.files)
        self.extra_clean = frozenset()
        self._text = {}
        self.baseline = {}
        self.test_imports = {}
        self.shared_sources = set()
        self.fixture = False

    def existing(self, rel, key):
        """An old occurrence at another path, or an extra occurrence here, never qualifies."""
        counts = self.baseline.get(rel, {})
        token = key.hex()
        if not counts.get(token):
            return False
        counts[token] -= 1
        return True

    def is_clean(self, rel):
        return is_clean_path(rel) or rel in self.extra_clean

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
        # (a licence finding, L1, is a rule of its own: count it with the others, whether or not it is in RULES)
        rules = list(RULES) + sorted({f.rule for f in self.violations if f.rule not in RULES})
        return {r: sum(1 for f in self.violations if f.rule == r) for r in rules}


# ------------------------------------------------------------------------------------------------------------------
# R6: forbidden words
# ------------------------------------------------------------------------------------------------------------------

_CHUNK = 16 << 20
_WORD_WHY = "a name the project's wording rules ban, in any letter case"


def check_words(repo, files, rep):
    words = [w.encode("ascii") for w in forbidden_words()]
    for rel in files:
        if any(w.decode() in rel.lower() for w in words):
            rep.add("R6", rel, 0, f"the path contains a forbidden word ({_WORD_WHY})")
        text = repo.text(rel)
        if text is not None:
            # Inherited word matches must never exhaust a limit before an added occurrence.
            for line, row in enumerate(text.splitlines(), 1):
                for match in _MASK_RE.finditer(row):
                    old = repo.existing(rel, fingerprints.digest(b"word", row))
                    rep.add("R6", rel, line, f"contains a forbidden word at column {match.start()+1} ({_WORD_WHY})",
                            waived=old)
                if re.search(r"(?i)\b(?:co-authored-by\s*:|(?:generated|written|authored|assisted)\s+(?:with|by)\s+"
                             r"(?:AI|GPT|ChatGPT|Codex|Gemini|Copilot|Anthropic)\b)", row):
                    rep.add("R6", rel, line, "attribution or co-author line")
            continue
        # Binary data has no exemptions. Limit only its diagnostics.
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
            rep.add("R6", rel, line, f"contains a forbidden word at {where} ({_WORD_WHY})")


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
_TRIGRAPH_RE = re.compile(r"\?\?([=/'()!<>\-])")
_TRIGRAPHS = {"=": "#", "/": "\\", "'": "^", "(": "[", ")": "]", "!": "|", "<": "{", ">": "}", "-": "~"}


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


def c_logical(text):
    """Translation phases 1 and 2 of C: trigraphs replaced and lines spliced at a backslash-newline. Returns the
    logical lines joined by newlines and, for each of them, the number of its first physical line."""
    if "??" in text:
        text = _TRIGRAPH_RE.sub(lambda m: _TRIGRAPHS[m.group(1)], text)
    out, nos, cur, start = [], [], [], 0
    for no, line in enumerate(text.split("\n"), 1):
        if line.endswith("\r"):
            line = line[:-1]
        if not cur:
            start = no
        if line.endswith("\\"):
            cur.append(line[:-1])
            continue
        cur.append(line)
        out.append("".join(cur))
        nos.append(start)
        cur = []
    if cur:
        out.append("".join(cur))
        nos.append(start)
    return "\n".join(out), nos


_TRIVIAL_CHARS = str.maketrans("", "", "{}[]();,:")
_TRIVIAL_WORDS = frozenset(("", "else", "return", "break", "continue", "pass", "try", "finally", "do", "then", "fi",
                            "done", "esac", "endif", "endforeach", "endfunction", "endmacro", "endwhile", "default",
                            "public", "private", "protected"))
_TRIVIAL_DIRECTIVES = ("#include", "#pragma", "#endif", "#else", "#import")
_PY_IMPORT_LINE = re.compile(r'(?:import|from\s+\S+\s+import)\s')


def normalised_lines(text, style):
    """[(line number, line without whitespace, stripped line)] for the non-trivial lines of a source file. C-family
    code is read after its line splices, numbered by the first physical line."""
    nos = None
    if style == "c":
        text, nos = c_logical(text)
    out = []
    for k, line in enumerate(strip_comments(text, style).split("\n")):
        s = line.strip()
        if not s:
            continue
        norm = "".join(s.split())
        if norm.startswith(_TRIVIAL_DIRECTIVES) or norm.translate(_TRIVIAL_CHARS) in _TRIVIAL_WORDS:
            continue
        if style == "py" and _PY_IMPORT_LINE.match(s):
            continue
        out.append((nos[k] if nos else k + 1, norm, s))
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
                    if style == "c":  # keep the diff's line numbers: no splicing across diff lines
                        body = [(no, b[:-1] if b.endswith("\\") else b) for no, b in side]
                    else:
                        body = side
                    nl = _plain_normalised("\n".join(b for _, b in body), style)
                    docs.append([(body[k - 1][0], norm, s) for k, norm, s in nl])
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


def _plain_normalised(text, style):
    """normalised_lines without line splicing, numbered from 1 by physical line."""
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
        out.append((no, norm, s))
    return out


# ------------------------------------------------------------------------------------------------------------------
# R1: includes
# ------------------------------------------------------------------------------------------------------------------

_INCLUDE_RE = re.compile(r'^[ \t]*(?:#|%:)[ \t]*(include_next|include|import|embed)\b[ \t]*'
                         r'(?:([<"])([^>"\n]*)[>"]|([A-Za-z_]\w*))', re.M)
_HAS_INCLUDE_RE = re.compile(r'__has_(include_next|include|embed)[ \t]*\([ \t]*([<"])([^>"\n]*)[>"]')


class IncludeIndex:
    def __init__(self, repo, scan):
        self.repo = repo
        self.compat = sorted(r for r in repo.files if not repo.is_clean(r) and _ext(r) in _HEADER_EXTS and
                             (fnmatch.fnmatchcase(r.lower(), "*compat*") or
                              fnmatch.fnmatchcase(_base(r).lower(), "*_runtime*")))
        self.compat_set = frozenset(self.compat)
        named = {r for r in repo.files if r.split("/", 1)[0] in HEADER_DIRS and _ext(r) in _C_EXTS and
                 not repo.is_clean(r)} | self.compat_set
        self.by_suffix = {}
        for r in sorted(named):
            parts = r.split("/")
            for k in range(len(parts)):
                self.by_suffix.setdefault("/".join(parts[k:]), []).append(r)
        self.engine_dirs = sorted({posixpath.dirname(r) for r in scan if in_engine_tree(r)} | set(ENGINE_DIRS))

    def kind(self, rel):
        """None for the clean set's own files and the allowed third-party headers, else what the file is."""
        if self.repo.is_clean(rel) or rel in ALLOWED_THIRD_PARTY_HEADERS:
            return None
        if rel.startswith("include/maya/"):
            return "a Maya header (include/maya)"
        if rel in self.compat_set:
            return "a compat header of another engine"
        return "a file outside the clean set"

    def _candidates(self, rel, name, quoted):
        bases = ([posixpath.dirname(rel)] if quoted else []) + ["", "maya-core/include"] + self.engine_dirs
        for i, b in enumerate(bases):
            cand = posixpath.normpath(posixpath.join(b, name) if b else name)
            yield i, cand

    def resolve(self, rel, spec, quoted):
        """The repository file '#include spec' in rel names, if it is one."""
        name = spec.strip().replace("\\", "/")
        for _i, cand in self._candidates(rel, name, quoted):
            if cand in self.repo.file_set:
                return cand
        return None

    def problem(self, rel, spec, quoted):
        """None if '#include spec' in clean-set file rel is fine, else the reason."""
        name = spec.strip().replace("\\", "/")
        if not name:
            return "an empty #include"
        if name.startswith("maya/") and posixpath.normpath("maya-core/include/" + name) in self.repo.file_set:
            return None
        if name == "maya" or name.startswith("maya/"):
            return "a Maya header (maya/... resolves into include/maya); the engine includes only its own headers"
        if name.startswith("/") or re.match(r"^[A-Za-z]:/", name):
            return "an absolute include path"
        for i, cand in self._candidates(rel, name, quoted):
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


def check_includes(repo, scan, texts, styles, rep):
    """R1 over the clean set's C files. A clean-set file that one of them includes is C from then on (styles is
    updated, for R4 too)."""
    idx = IncludeIndex(repo, scan)
    rep.info["compat_headers"] = idx.compat
    todo = [rel for rel in scan if styles.get(rel) == "c"]
    done = set()
    while todo:
        rel = todo.pop()
        if rel in done or texts.get(rel) is None:
            continue
        done.add(rel)
        logical, nos = c_logical(texts[rel])
        code = strip_comments(logical, "c")
        nl = _line_index(code)

        def at(pos):
            return nos[bisect.bisect_left(nl, pos)]

        for m in _INCLUDE_RE.finditer(code):
            line, directive = at(m.start()), m.group(1)
            if m.group(4):
                rep.add("R1", rel, line, f"#{directive} {m.group(4)}: a computed include the guard cannot check; "
                                         "include a literal path")
                continue
            spec, quoted = m.group(3), m.group(2) == '"'
            target = idx.resolve(rel, spec, quoted)
            folder = module_dir(rel)
            if target and rel.startswith("maya-core/") and module_dir(target):
                rep.add("R7", rel, line, f"core cannot include {target}")
            if folder and target and not target.startswith((folder, SDK)):
                rep.add("R7", rel, line, f"module cannot include {target}")
            why = idx.problem(rel, spec, quoted)
            if not repo.fixture:
                if not target and not (spec in SYSTEM_HEADERS or spec in TOOLKIT_INCLUDES or
                                       (quoted and spec == "cases.inc" and rel == "tests/maya-core/runner/runner.cpp") or
                                       (quoted and spec == "@source@" and rel == "tests/maya-core/runner/entry.cpp.in") or
                                       (spec == "q4_check_data.h" and rel in ("maya-core/q4_main.cpp", "maya-core/q4_check.cpp")) or
                                       (spec.startswith(SYSTEM_PREFIXES) and ".." not in spec.split("/")) or
                                       spec in ORACLE_HEADERS.get(rel, ())):
                    why = "not a clean, system or toolkit header"
            shown = f'"{spec}"' if quoted else f"<{spec}>"
            if why:
                rep.add("R1", rel, line, f"#{directive} {shown}: {why}")
                continue
            _note_third_party(repo, idx, rel, line, spec, quoted, rep)
            if target and repo.is_clean(target) and styles.get(target) != "c" and texts.get(target) is not None:
                styles[target] = "c"
                todo.append(target)
        for m in _HAS_INCLUDE_RE.finditer(code):
            quoted = m.group(2) == '"'
            why = idx.problem(rel, m.group(3), quoted)
            if why:
                shown = f'"{m.group(3)}"' if quoted else f"<{m.group(3)}>"
                rep.add("R1", rel, at(m.start()), f"__has_{m.group(1)}({shown}): {why}")
    for rel in repo.links:
        if not repo.is_clean(rel):
            continue
        target = repo.rel_of(os.path.realpath(repo.path(rel)))
        if target is None:
            rep.add("R1", rel, 0, "a symlink that points outside the repository")
        elif not repo.is_clean(target):
            rep.add("R1", rel, 0, f"a symlink to {target}, outside the clean set")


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
_VAR_REF = re.compile(r"\$(?:CACHE)?\{([^${}]*)\}")
_UNRES = re.compile("\x01([^\x02]*)\x02")
_MAX_ALT = 32
_STANDARD_VAR = re.compile(r"^(?:CMAKE_|CUDAToolkit_|CUDA_|HIP_|hip_|ROCM|ROCm|SYCL|IntelSYCL|OpenMP_|Threads_|"
                           r"Python3?_)")
# a library, file, path or program that find_*() looks up: kind, names, search paths, NO_DEFAULT_PATH
_FIND_RE = re.compile("\x03([a-z]+)\x1f([^\x1f]*)\x1f([^\x1f]*)\x1f([01])\x04")
_FIND_KEYWORDS = frozenset((
    "NAMES", "NAMES_PER_DIR", "HINTS", "PATHS", "PATH_SUFFIXES", "DOC", "NO_CACHE", "REQUIRED", "OPTIONAL",
    "NO_DEFAULT_PATH", "NO_PACKAGE_ROOT_PATH", "NO_CMAKE_PATH", "NO_CMAKE_ENVIRONMENT_PATH",
    "NO_SYSTEM_ENVIRONMENT_PATH", "NO_CMAKE_SYSTEM_PATH", "NO_CMAKE_INSTALL_PREFIX", "CMAKE_FIND_ROOT_PATH_BOTH",
    "ONLY_CMAKE_FIND_ROOT_PATH", "NO_CMAKE_FIND_ROOT_PATH", "VALIDATOR", "REGISTRY_VIEW", "ENV"))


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

    def __init__(self, list_dir, source_dirs, oracle=False):
        self.vars = {}
        self.list_dir = list_dir
        self.source_dirs = list(source_dirs)
        self.oracle = oracle  # a dump tool's standalone CMake (DUMP_TOOLS): the libraries it may link, else False
        self.own_targets = set()  # the targets that dump tool's file creates (add_executable, add_library)
        self.link_ok = False  # inside target_link_libraries() on one of them: its libraries may be linked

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
        """Track set(), list(), get_filename_component(), file(GLOB), foreach() and find_*() variables."""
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
                if _FIND_RE.search(v):
                    continue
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
        elif name in ("find_library", "find_file", "find_path", "find_program") and len(a) >= 2:
            self._add(self.values(a[0]), [self.find_marker(name[5:], a[1:])])

    def find_marker(self, kind, rest):
        """What find_<kind>(VAR ...) stores: a marker with the names, the search paths and NO_DEFAULT_PATH."""
        names, paths, nodefault = [], [], False
        mode = "NAMES" if rest and not (rest[0][1] == "u" and rest[0][0] == "NAMES") else None
        short = mode == "NAMES"  # find_<kind>(VAR name [path ...])
        for arg in rest:
            if arg[1] == "u" and arg[0] in _FIND_KEYWORDS:
                nodefault = nodefault or arg[0] == "NO_DEFAULT_PATH"
                mode, short = arg[0], False
                continue
            vals = [v for v in self.values(arg) if "\x03" not in v]
            if mode == "NAMES":
                names.extend(vals)
                if short:
                    mode, short = "PATHS", False
            elif mode in ("HINTS", "PATHS"):
                paths.extend(vals)
        clean = [x.replace("\x1e", "").replace("\x1f", "") for x in names], \
            [x.replace("\x1e", "").replace("\x1f", "") for x in paths]
        return "\x03" + "\x1f".join((kind, "\x1e".join(clean[0]), "\x1e".join(clean[1]),
                                     "1" if nodefault else "0")) + "\x04"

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


def _found(m):
    """(kind, names, paths, no_default_path) of a find_*() marker match."""
    return (m.group(1), [n for n in m.group(2).split("\x1e") if n], [p for p in m.group(3).split("\x1e") if p],
            m.group(4) == "1")


# ------------------------------------------------------------------------------------------------------------------
# Generator expressions
# ------------------------------------------------------------------------------------------------------------------

_GENEX_START = re.compile(r"\$<([A-Za-z_][A-Za-z0-9_]*)(:?)")
_TARGET_GENEX_SKIP = frozenset(("TARGET_EXISTS", "TARGET_POLICY"))


def _genex_split(text, sep):
    """Split at sep outside nested generator expressions."""
    out, depth, cur, i = [], 0, [], 0
    while i < len(text):
        if text.startswith("$<", i):
            depth += 1
            cur.append("$<")
            i += 2
            continue
        c = text[i]
        if c == ">" and depth:
            depth -= 1
        if c == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    out.append("".join(cur))
    return out


def genex_calls(text):
    """[(name, argument)] of every generator expression in text, nested ones included."""
    out = []
    for m in _GENEX_START.finditer(text):
        if not m.group(2):
            continue
        depth, i = 1, m.end()
        while i < len(text) and depth:
            if text.startswith("$<", i):
                depth += 1
                i += 2
                continue
            if text[i] == ">":
                depth -= 1
            i += 1
        out.append((m.group(1), text[m.end():i - 1] if depth == 0 else text[m.end():]))
    return out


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


def genex_targets(text):
    """[(genex name, target name)] for the generator expressions in text that name a target, and
    [(genex name, link item)] for $<LINK_LIBRARY:..> and $<LINK_GROUP:..>."""
    targets, items = [], []
    for name, arg in genex_calls(text):
        if name in _TARGET_GENEX_SKIP:
            continue
        if name in ("LINK_LIBRARY", "LINK_GROUP"):
            for it in _genex_split(arg, ",")[1:]:
                items.extend((name, v) for v in (_genex_values(it) if it.startswith("$<") else [it]) if v)
            continue
        if not name.startswith("TARGET_"):
            continue
        if name in ("TARGET_PROPERTY", "TARGET_GENEX_EVAL"):
            parts = _genex_split(arg, ",")
            if len(parts) < 2:
                continue  # $<TARGET_PROPERTY:prop>: the target being built
            arg = parts[0]
        for t in (_genex_values(arg) if arg.startswith("$<") else [arg]):
            if t and "$<" not in t:
                targets.append((name, t))
    return targets, items


# ------------------------------------------------------------------------------------------------------------------
# R2: CMake
# ------------------------------------------------------------------------------------------------------------------

_LINK_KEYWORDS = frozenset(("PUBLIC", "PRIVATE", "INTERFACE", "LINK_PUBLIC", "LINK_PRIVATE",
                            "LINK_INTERFACE_LIBRARIES", "debug", "optimized", "general"))
_SCOPE_KEYWORDS = frozenset(("PUBLIC", "PRIVATE", "INTERFACE", "SYSTEM", "AFTER", "BEFORE"))
_TARGET_KEYWORDS = frozenset(("STATIC", "SHARED", "MODULE", "OBJECT", "INTERFACE", "UNKNOWN", "GLOBAL",
                              "EXCLUDE_FROM_ALL", "WIN32", "MACOSX_BUNDLE"))
_SOURCE_KEYWORDS = frozenset(("PUBLIC", "PRIVATE", "INTERFACE", "FILE_SET", "TYPE", "BASE_DIRS", "FILES", "HEADERS",
                              "CXX_MODULES"))
_CUSTOM_KEYWORDS = frozenset((
    "OUTPUT", "COMMAND", "ARGS", "MAIN_DEPENDENCY", "DEPENDS", "BYPRODUCTS", "IMPLICIT_DEPENDS", "WORKING_DIRECTORY",
    "COMMENT", "DEPFILE", "JOB_POOL", "JOB_SERVER_AWARE", "VERBATIM", "APPEND", "USES_TERMINAL",
    "COMMAND_EXPAND_LISTS", "DEPENDS_EXPLICIT_ONLY", "CODEGEN", "TARGET", "PRE_BUILD", "PRE_LINK", "POST_BUILD",
    "ALL", "SOURCES", "TIMEOUT", "RESULT_VARIABLE", "RESULTS_VARIABLE", "OUTPUT_VARIABLE", "ERROR_VARIABLE",
    "INPUT_FILE", "OUTPUT_FILE", "ERROR_FILE", "OUTPUT_QUIET", "ERROR_QUIET", "COMMAND_ECHO", "ENCODING",
    "ECHO_OUTPUT_VARIABLE", "ECHO_ERROR_VARIABLE", "COMMAND_ERROR_IS_FATAL", "OUTPUT_STRIP_TRAILING_WHITESPACE",
    "ERROR_STRIP_TRAILING_WHITESPACE", "STDOUT", "STDERR", "NONE", "ANY", "LAST", "UTF8", "UTF-8", "AUTO"))
_FILE_COPY_KEYWORDS = frozenset((
    "DESTINATION", "FILES_MATCHING", "PATTERN", "REGEX", "EXCLUDE", "PERMISSIONS", "FILE_PERMISSIONS",
    "DIRECTORY_PERMISSIONS", "NO_SOURCE_PERMISSIONS", "USE_SOURCE_PERMISSIONS", "FOLLOW_SYMLINK_CHAIN", "TYPE",
    "RENAME", "OPTIONAL", "MESSAGE_NEVER", "MESSAGE_LAZY", "MESSAGE_ALWAYS", "FILE", "DIRECTORY", "PROGRAM"))
_LIB_FILE = re.compile(r"\.(?:a|lib|dll|dylib|so(?:\.\d+)*)$", re.I)
_FORCE_SPLIT = re.compile(r"[\s,=;\"']+")
_PLAIN_LIBS = frozenset(x for x in LINK_ALLOWLIST if not x.startswith(("-", "/")) and "::" not in x)
_LANG_FLAGS = re.compile(r"^CMAKE_(?:C|CXX|CUDA|HIP|OBJC|OBJCXX)_FLAGS(?:_[A-Z]+)?(?:_INIT)?$")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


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


def maya_names(text):
    """The maya_ / _maya_ names (any letter case) in text, except the allowed top-level switches."""
    out = []
    for w in _IDENT.findall(text):
        low = w.lower()
        if (low.startswith("maya_") or "_maya_" in low) and w not in ENGINE_MAYA_SWITCHES and w not in out:
            out.append(w)
    return out


class LinkChecker:
    def __init__(self, repo, legacy_targets):
        self.repo = repo
        self.legacy = legacy_targets

    def target(self, name):
        """None for the engine's own targets and the allowlist, else what the target is."""
        where = self.legacy.get(name)
        if name.startswith(ENGINE_TARGET_PREFIXES):
            return f"a target defined outside the engine at {where}" if where else None
        if name in LINK_ALLOWLIST:
            return None
        if name == "maya_hip_runtime":
            return "a Maya library that force-includes include/maya/hip_compat"
        if name.lower().startswith(("maya_", "maya-")):
            return "a Maya library" + (f" (defined at {where})" if where else "")
        if where:
            return f"a target defined outside the engine at {where}"
        return "not one of the engine's targets or the allowlist"

    def found(self, m, ev):
        """None if linking what a find_*() call found is allowed, else the reason."""
        kind, names, paths, nodefault = _found(m)
        shown = ", ".join(names) or "(no name)"
        outside = paths and all(self.outside(p, ev) for p in paths)
        if ev.oracle and ev.link_ok and kind == "library" and nodefault and names and outside and \
                all(n in ev.oracle or n in _PLAIN_LIBS for n in names):
            return None
        if not ev.oracle and names and all(n in _PLAIN_LIBS for n in names) and (outside or not paths):
            return None
        if ev.oracle:
            return (f"links {shown}, found by find_{kind}(): this dump tool links only llama.cpp's libraries "
                    f"({', '.join(ev.oracle)}), looked up with NO_DEFAULT_PATH under paths outside the "
                    "repository, with target_link_libraries() into a target its own CMakeLists.txt creates")
        return f"links {shown}, found by find_{kind}(): the engine links only its own targets and the allowlist"

    def outside(self, p, ev):
        """True when the search path p cannot reach into the repository."""
        if _UNRES.search(p) or _FIND_RE.search(p):
            return False
        for q in ev.absolute(p):
            if q == BUILD_MARK or q.startswith(BUILD_MARK + "/"):
                continue
            if repo_rel(q) is not None:
                return False
        return True

    def item(self, item, ev):
        """None if linking item is allowed, else the reason."""
        if not item or item in _LINK_KEYWORDS:
            return None
        m = _FIND_RE.search(item)
        if m:
            return self.found(m, ev)
        if item.startswith("$<"):
            for name, it in genex_targets(item)[1]:
                why = self.item(it, ev)
                if why:
                    return why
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
        if item == "LINKER:--version-script=" + REPO_MARK + "/maya-core/src/loader/module.map":
            return None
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
        what = self.target(item)
        if what is None:
            return None
        if what.startswith("not one of"):
            return f"links {item}, which is not in the allowlist"
        return f"links {item}, {what}"

    def flag(self, token, ev):
        """A link option: only -l, -L, -Wl, and library files are checked."""
        # Exact ROCm runtime search directories. Never allow a bare variable as a library.
        if token in ("-Wl,-rpath,\x01hip_LIB_INSTALL_DIR\x02", "-Wl,-rpath,\x01CMAKE_HIP_COMPILER_ROCM_ROOT\x02/lib",
                     "-Wl,-rpath,\x01ROCM_PATH\x02/lib", "-Wl,-rpath,$ENV{ROCM_PATH}/lib"):
            return None
        if _FIND_RE.search(token):
            return self.item(token, ev)
        if token.startswith(("-l", "-L", "-Wl,")) or (not token.startswith("-") and
                                                       ("/" in token[1:] or _LIB_FILE.search(token))):
            return self.item(token, ev)
        return None

    def path(self, value, ev, what):
        return cmake_path_problem(self.repo, value, "link_dir" if what == "a library directory" else "library", ev)


_PATH_WORDS = {
    "source": "compiles {} from outside the clean set",
    "include_dir": "puts {} on the include path",
    "link_dir": "puts {} on the library path",
    "library": "links the library file {} from the repository",
    "cmake": "includes the CMake file {} from outside the clean set",
    "subdir": "adds the directory {} from outside the clean set",
    "copy": "copies {} from outside the clean set into the build",
    "read": "reads {} from outside the clean set",
    "run": "runs or uses {} from outside the clean set",
}


def cmake_path_problem(repo, value, kind, ev, strict=True):
    """None, or the reason a path reaches into the repository outside the clean set. With strict off, a path the
    guard cannot resolve passes (the arguments of a custom command are not all paths)."""
    if value.startswith("$<"):
        for v in _genex_values(value):
            why = cmake_path_problem(repo, v, kind, ev, strict)
            if why:
                return why
        return None
    m = _FIND_RE.search(value)
    if m:
        fkind, names, paths, _nodefault = _found(m)
        for n in names:
            if n == "maya" or n.startswith("maya/"):
                return _PATH_WORDS[kind].format(f"what find_{fkind}({n}) finds (include/maya)")
        for p in paths:
            why = cmake_path_problem(repo, p, kind, ev, strict=False)
            if why:
                return f"{why} (a find_{fkind}() search path)"
        return None
    odd = [u for u in _UNRES.findall(value) if not _STANDARD_VAR.match(u)]
    if odd:
        if not strict:
            return None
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
            if kind in ("include_dir", "link_dir", "subdir", "copy"):
                return _PATH_WORDS[kind].format("the repository root")
            continue
        if kind == "read" and rel in ("VERSION", ROOT_NOTICE):
            continue  # --version and --licence embed these two root metadata files.
        if repo.is_clean(rel) or (repo.fixture and rel in ALLOWED_THIRD_PARTY_HEADERS):
            continue
        if repo.fixture and kind == "include_dir" and rel in ALLOWED_THIRD_PARTY_DIRS:
            continue
        first = rel.split("/", 1)[0]
        if first in repo.top or any(c in first for c in "*?["):
            return _PATH_WORDS[kind].format(rel)
    return None


def legacy_cmake_definitions(repo):
    """({target: "file:line"} for every add_library/add_executable/add_custom_target outside the clean set,
    {function or macro name (lower case): "file:line"}, number of CMake files read)."""
    targets, functions = {}, {}
    files = [r for r in repo.files if _is_cmake_file(r) and not repo.is_clean(r)]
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
            elif cmd.name in ("function", "macro") and cmd.args:
                functions.setdefault(cmd.args[0][0].lower(), f"{rel}:{cmd.line}")
    return targets, functions, len(files)


def _repo_cmake_named(repo, names):
    return [r for r in repo.files if _base(r) in names and not repo.is_clean(r)]


class _EngineCMake:
    """What check_engine_cmake needs while it reads the clean set's CMake files."""

    def __init__(self, repo, links, legacy_functions, own_functions):
        self.repo = repo
        self.links = links
        self.legacy_functions = legacy_functions
        self.own_functions = own_functions
        self.inputs = set()  # clean-set files that CMake compiles or configure_file() reads

    def note_input(self, ev, v):
        if _FIND_RE.search(v) or "\x01" in v:
            return
        vals = _genex_values(v) if v.startswith("$<") else [v]
        for x in vals:
            for p in ev.absolute(x):
                rel = repo_rel(p)
                if rel and rel in self.repo.file_set and self.repo.is_clean(rel):
                    self.inputs.add(rel)


def check_engine_cmake(repo, scan, texts, rep, links, legacy_functions):
    """R2 over the clean set's CMake files. Returns the clean-set files that CMake compiles or configure_file()
    reads (they are C for R1 and R4)."""
    cm = [r for r in scan if _is_cmake_file(r)]
    lists_dirs = [_abs_dir(r) for r in cm if _base(r) == "CMakeLists.txt"]
    own = set()
    parsed = {}
    for rel in cm:
        text = texts.get(rel)
        if text is None:
            continue
        parsed[rel] = parse_cmake(text)
        own.update(c.args[0][0].lower() for c in parsed[rel] if c.name in ("function", "macro") and c.args)
    ctx = _EngineCMake(repo, links, legacy_functions, own)
    for rel, cmds in parsed.items():
        oracle = dump_tool_libraries(rel, cmds) or False
        sdirs = [_abs_dir(rel)] if _base(rel) == "CMakeLists.txt" else [REPO_MARK] + lists_dirs
        ev = CMakeEval(_abs_dir(rel), sdirs, oracle=oracle)
        if module_dir(rel):
            ev.source_dirs = [_abs_dir(rel)]
        if rel == "tests/maya-core/runner/suites.cmake":
            # begin_suite has four callers. Its wrappers are generated in the build directory.
            ev.vars.update(target=list(RUNNER_TARGETS), entry=["case"])
        if rel == "maya-core/CMakeLists.txt":
            # Model discovery passes a manifest from one of these two rooted globs.
            roots = [REPO_MARK + "/models", REPO_MARK + "/tests/maya-core/modules/models"]
            ev.vars.update(_q4_root=[REPO_MARK], root=roots, host=["q4_core", "maya_test_cpu"],
                           prefix=["", "test-"], manifest=[p + "/*/manifest.json" for p in roots])
        if oracle:
            ev.own_targets = {c.args[0][0] for c in cmds if c.name in ("add_executable", "add_library") and c.args}
        for cmd in cmds:
            ev.update(cmd)
            if module_dir(rel) and cmd.name in ("target_include_directories", "include_directories"):
                start = 1 if cmd.name.startswith("target_") else 0
                for value in ev.flat(cmd.args[start:]):
                    if value not in _SCOPE_KEYWORDS:
                        for absolute in ev.absolute(value):
                            path = (repo_rel(absolute) or "") + "/"
                            if not path.startswith((module_dir(rel), SDK)):
                                rep.add("R2", rel, cmd.line, "module include path outside the SDK: " + value)
            if cmd.name.startswith(("fetchcontent", "externalproject")):
                rep.add("R2", rel, cmd.line, "clean targets do not fetch dependencies")
            if cmd.name in ("target_link_libraries", "link_libraries"):
                target = cmd.args[0][0] if cmd.args else ""
                if module_dir(rel) or target.startswith("maya-model-"):
                    for lib in ev.flat(cmd.args[1:] if cmd.name.startswith("target_") else cmd.args):
                        if lib not in _LINK_KEYWORDS and lib != "maya-module-sdk":
                            rep.add("R2", rel, cmd.line, "module links outside the SDK: " + lib)
            for why in _engine_command_problems(ctx, ev, cmd):
                rep.add("R2", rel, cmd.line, why)
    return ctx.inputs


def _engine_command_problems(ctx, ev, cmd, depth=0):
    repo, links = ctx.repo, ctx.links
    n, a = cmd.name, cmd.args
    out = []
    if n == "message":
        return out
    for w in maya_names(n + " " + " ".join(t for t, _k in a)):
        out.append(f"names {w}: the engine's CMake names no maya_ or _maya_ variable, option, target or function "
                   f"(plan 4(a)); the top-level switches it may read are {', '.join(ENGINE_MAYA_SWITCHES)}")
    if n in ctx.legacy_functions and n not in ctx.own_functions:
        out.append(f"calls {n}(), a CMake function or macro defined outside the clean set at "
                   f"{ctx.legacy_functions[n]}")
    for text, _kind in a:
        tok = force_include_token(text)
        if tok:
            out.append(f"force-includes a header ({tok}); the engine includes its headers explicitly")
    if n not in ("target_link_libraries", "link_libraries"):
        for v in ev.flat(a):
            targets, items = genex_targets(v)
            for g, t in targets:
                what = links.target(t)
                if what:
                    out.append(f"uses $<{g}:{t}...>: {t} is {what}")
            for g, it in items:
                why = links.item(it, ev)
                if why:
                    out.append(f"$<{g}:...> {why}")
    if n == "target_precompile_headers":
        out.append("target_precompile_headers() force-includes headers; the engine includes them explicitly")
    if n in ("target_link_libraries", "link_libraries"):
        # a dump tool's libraries go only into a target its own file creates (never link_libraries())
        ev.link_ok = bool(ev.oracle) and n == "target_link_libraries" and bool(a) and a[0][0] in ev.own_targets
        try:
            for v in ev.flat(a[1:] if n == "target_link_libraries" else a):
                out.append(links.item(v, ev))
        finally:
            ev.link_ok = False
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
                    ctx.note_input(ev, v)
    elif n == "target_sources" and a:
        for v in ev.flat(a[1:]):
            if v not in _SOURCE_KEYWORDS:
                out.append(cmake_path_problem(repo, v, "source", ev))
                ctx.note_input(ev, v)
    elif n == "configure_file" and a:
        for v in ev.values(a[0]):
            out.append(cmake_path_problem(repo, v, "copy", ev))
            ctx.note_input(ev, v)
    elif n == "file" and a:
        out.extend(_file_command_problems(ctx, ev, a))
    elif n in ("add_custom_command", "add_custom_target", "execute_process"):
        out.extend(_custom_command_problems(ctx, ev, cmd))
    elif n == "include" and a:
        for v in ev.values(a[0]):
            if "/" in v or v.lower().endswith(".cmake"):
                out.append(cmake_path_problem(repo, v, "cmake", ev))
                out.append(_dump_tool_load(ev, v, n))
            else:
                hits = _repo_cmake_named(repo, {v + ".cmake"})
                if hits:
                    out.append(f"include({v}) loads {hits[0]}, a CMake module from outside the clean set")
                tools = [r for r in repo.files if _base(r) == v + ".cmake" and dump_tool_reached(r)]
                if tools:
                    out.append(f"include({v}) may load {tools[0]}, a file of a llama.cpp dump tool: the engine's "
                               "CMake never loads a dump tool's build")
    elif n == "add_subdirectory" and a:
        for v in ev.values(a[0]):
            out.append(cmake_path_problem(repo, v, "subdir", ev))
            out.append(_dump_tool_load(ev, v, n))
    elif n == "find_package" and a:
        pkg = a[0][0]
        hits = _repo_cmake_named(repo, {f"Find{pkg}.cmake", f"{pkg}Config.cmake", f"{pkg.lower()}-config.cmake"})
        if hits:
            out.append(f"find_package({pkg}) loads {hits[0]}, a CMake file from outside the clean set")
        words = [x[0] for x in a if x[1] == "u"]
        for key in ("PATHS", "HINTS"):
            if key in words:
                k = words.index(key)
                for v in ev.flat([x for x in a[k + 1:] if not (x[1] == "u" and x[0] in _FIND_KEYWORDS)]):
                    why = cmake_path_problem(repo, v, "cmake", ev, strict=False)
                    if why:
                        out.append(f"find_package({pkg}) searches {why.split(' ', 3)[-1]}")
    elif n in ("set_target_properties", "set_property"):
        out.extend(_property_problems(repo, ev, cmd, links))
    elif n == "cmake_language" and a and depth < 4:
        out.extend(_cmake_language_problems(ctx, ev, cmd, depth))
    return [w for w in out if w]


def _dump_tool_load(ev, v, what):
    """None, or the reason an include() or add_subdirectory() argument v loads a llama.cpp dump tool's CMake: in the
    loading file's scope (include) or with its targets in the build (add_subdirectory), the dump tool's exemption
    would reach the engine."""
    if _FIND_RE.search(v) or "\x01" in v:
        return None  # cmake_path_problem reports what it cannot resolve
    for p in ev.absolute(v):
        rel = repo_rel(p)
        d = dump_tool_reached(rel) if rel else None
        if d:
            return (f"{what}() loads {rel}, in the llama.cpp dump tool {d}: a dump tool is a standalone build that "
                    "the engine's CMake never loads")
    return None


def _file_command_problems(ctx, ev, a):
    repo, sub, out = ctx.repo, a[0][0].upper(), []
    vals = [(x, ev.values(x)) for x in a[1:]]
    if sub in ("COPY", "INSTALL"):
        for x, vs in vals:
            if x[1] == "u" and x[0] == "DESTINATION":
                break
            for v in vs:
                if not (x[1] == "u" and v in _FILE_COPY_KEYWORDS):
                    out.append(cmake_path_problem(repo, v, "copy", ev))
    elif sub in ("COPY_FILE", "CREATE_LINK", "RENAME") and vals:
        out.extend(cmake_path_problem(repo, v, "copy", ev) for v in vals[0][1])
    elif sub in ("READ", "STRINGS") and vals:
        out.extend(cmake_path_problem(repo, v, "read", ev) for v in vals[0][1])
    elif sub in ("GENERATE", "ARCHIVE_EXTRACT"):
        key = "INPUT"
        for k, (x, vs) in enumerate(vals):
            if x[1] == "u" and x[0] == key and k + 1 < len(vals):
                for v in vals[k + 1][1]:
                    out.append(cmake_path_problem(repo, v, "copy", ev))
                    ctx.note_input(ev, v)
    elif sub in ("GLOB", "GLOB_RECURSE"):
        for p in ev.glob_patterns(a):
            out.append(cmake_path_problem(repo, p, "source", ev))
    return out


def _custom_command_problems(ctx, ev, cmd):
    """add_custom_command / add_custom_target / execute_process: no argument may resolve into the repository outside
    the clean set, and no command may run a legacy target."""
    repo, links, out = ctx.repo, ctx.links, []
    after_command = False
    skip_next = False
    for x in cmd.args:
        word = x[0] if x[1] == "u" else None
        if skip_next:
            skip_next = False
            continue
        if word in _CUSTOM_KEYWORDS:
            after_command = word == "COMMAND"
            skip_next = word == "COMMENT"
            continue
        for v in ev.values(x):
            if after_command and cmd.name != "execute_process" and v in links.legacy and \
                    not v.startswith(ENGINE_TARGET_PREFIXES):
                out.append(f"runs {v}, a target defined outside the engine at {links.legacy[v]}")
            after_command = False
            for t in v.split() if x[1] == "q" else [v]:
                out.append(cmake_path_problem(repo, t, "run", ev, strict=False))
    return out


def _cmake_language_problems(ctx, ev, cmd, depth):
    a = cmd.args
    words = [x[0] if x[1] == "u" else None for x in a]
    out = []
    if words[0] in ("CALL", "DEFER") and "CALL" in words:
        k = words.index("CALL")
        if k + 1 < len(a):
            for name in ev.values(a[k + 1]):
                sub = CMakeCommand(name.lower(), a[k + 2:], cmd.line)
                ev.update(sub)
                out.extend(_engine_command_problems(ctx, ev, sub, depth + 1))
    elif words[0] == "EVAL" and len(a) >= 2 and words[1] == "CODE":
        code = " ".join(v for x in a[2:] for v in ev.values(x))
        for sub in parse_cmake(code):
            sub.line = cmd.line
            ev.update(sub)
            out.extend(_engine_command_problems(ctx, ev, sub, depth + 1))
    return out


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
        rep.note("the top-level CMakeLists.txt does not include cmake/maya-core.cmake yet: the settings the engine "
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
                    if repo.is_clean(t):
                        st.hook = st.hook or f"{rel}:{cmd.line}"
                    else:
                        _walk_cmake(repo, t, ev, seen, st, links, depth + 1)
        elif n == "add_subdirectory" and a:
            for v in ev.values(a[0]):
                for p in ev.absolute(v):
                    r = repo_rel(p)
                    if r and repo.is_clean(r):
                        st.hook = st.hook or f"{rel}:{cmd.line}"
        elif n in ("target_link_libraries", "target_include_directories") and a:
            for target in ev.values(a[0]):
                if target.startswith(ENGINE_TARGET_PREFIXES):
                    for value in ev.flat(a[1:]):
                        if value in _SCOPE_KEYWORDS:
                            continue
                        why = links.item(value, ev) if n == "target_link_libraries" else cmake_path_problem(
                            repo, value, "include_dir", ev)
                        if why:
                            rep.add("R2", rel, cmd.line, f"{target}: {why}")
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
# R3: Python imports and loads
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
    """Dotted names under which the clean set's Python files can be imported, and its packages."""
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


# calls that load code from a file: callee name -> (index of the path argument, its keyword), for the modules that
# hold them (LOADER_MODULES); runpy.run_module takes a module name instead
_LOADERS = {
    "spec_from_file_location": (1, "location"),
    "SourceFileLoader": (1, "path"),
    "SourcelessFileLoader": (1, "path"),
    "ExtensionFileLoader": (1, "path"),
    "FileFinder": (0, "path"),
    "load_source": (1, "pathname"),
    "load_compiled": (1, "pathname"),
    "load_dynamic": (1, "pathname"),
    "load_package": (1, "path"),
    "load_module": (2, "pathname"),
    "run_path": (0, "path_name"),
    "zipimporter": (0, "path"),
    "get_importer": (0, "path_item"),
}
LOADER_MODULES = ("importlib", "importlib.util", "importlib.machinery", "imp", "runpy", "zipimport", "pkgutil")
_CODE_BUILTINS = ("exec", "compile", "eval", "execfile")
_PATHLIKE_CALLS = ("Path", "PurePath", "PosixPath", "WindowsPath", "PurePosixPath", "PureWindowsPath")


def _path_text(node):
    """The literal parts of a path expression; "\\0" stands for what the guard cannot know."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        return node.value.decode("utf-8", "replace") if isinstance(node.value, bytes) else node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else "\0"
                       for v in node.values)
    if isinstance(node, ast.BinOp):
        left, right = _path_text(node.left), _path_text(node.right)
        if isinstance(node.op, ast.Div):
            return left + "/" + right
        if isinstance(node.op, ast.Add):
            return left + right
        return "\0"
    if isinstance(node, ast.Call):
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
        args = [_path_text(x) for x in node.args]
        if name in ("join", "joinpath"):
            base = [_path_text(f.value)] if name == "joinpath" and isinstance(f, ast.Attribute) else []
            return "/".join(base + args) if base + args else "\0"
        if name in _PATHLIKE_CALLS:
            return "/".join(args) if args else "\0"
        if name in ("resolve", "absolute", "expanduser", "abspath", "realpath", "normpath", "fspath", "str",
                    "as_posix", "with_name", "with_suffix"):
            if name in ("with_name", "with_suffix"):
                return "\0"
            if args:
                return args[0]
            return _path_text(f.value) if isinstance(f, ast.Attribute) else "\0"
        return "\0"
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        return _path_text(node.value) + "/.."
    return "\0"


def _literal_tail(node):
    """The literal end of a path expression (after its last unknown part), with leading ./ and ../ removed."""
    text = _path_text(node).replace("\\", "/")
    text = text.rsplit("\0", 1)[-1]
    if "{" in text:
        text = text.rsplit("}", 1)[-1]
    parts = [p for p in text.split("/") if p not in ("", ".")]
    while parts and parts[0] == "..":
        parts.pop(0)
    return "/".join(parts)


class _ImportScope:
    """The names a module binds to the loader modules and functions: alias -> dotted name."""

    def __init__(self, tree):
        self.alias = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if al.name in LOADER_MODULES or al.name.split(".")[0] in ("importlib", "imp", "runpy",
                                                                             "zipimport", "pkgutil"):
                        self.alias[al.asname or al.name.split(".")[0]] = al.name if al.asname else \
                            al.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                if node.module in LOADER_MODULES or node.module.split(".")[0] == "importlib":
                    for al in node.names:
                        self.alias[al.asname or al.name] = f"{node.module}.{al.name}"

    def dotted(self, node):
        if isinstance(node, ast.Name):
            return self.alias.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            base = self.dotted(node.value)
            return f"{base}.{node.attr}" if base else None
        return None


def _loader_call(scope, node):
    """(callee name, path argument node or None) when node calls a loader of LOADER_MODULES, else None."""
    full = scope.dotted(node.func)
    if not full or "." not in full:
        return None
    mod, name = full.rsplit(".", 1)
    if name not in _LOADERS and name != "run_module":
        return None
    if mod not in LOADER_MODULES and not mod.startswith("importlib."):
        return None
    if name == "load_module" and mod != "imp":
        return None
    if name == "run_module":
        idx, kw = 0, "mod_name"
    else:
        idx, kw = _LOADERS[name]
    arg = node.args[idx] if len(node.args) > idx else next((k.value for k in node.keywords if k.arg == kw), None)
    return name, arg


def check_imports(repo, scan, texts, rep):
    std = stdlib_module_names()
    mods, pkgs = engine_python_modules(scan)
    legacy_bare = {_base(r)[:-3] for r in repo.files if r.endswith(".py") and not repo.is_clean(r)}
    integration = {}

    def allowed(name):
        if rel == "maya_app/install/crypto.py" and name in (
                "cryptography.exceptions.InvalidSignature", "cryptography.hazmat.primitives.serialization",
                "cryptography.hazmat.primitives.asymmetric.ed25519"):
            return True
        if not name or name == "serve.server" or name.startswith(("serve.server.", "tools." + forbidden_words()[0])):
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
        return (f"imports {name}: not the standard library, {', '.join(PYTHON_THIRD_PARTY)} or one of the clean "
                f"set's modules{hint}")

    def loaded(rel, tail):
        """None if loading the file the literal path tail names is fine, else the reason."""
        if not tail or tail.endswith("/"):
            return "loads code from a path the guard cannot resolve; import modules by name"
        own = posixpath.normpath(posixpath.join(posixpath.dirname(rel), tail))
        if own in repo.file_set:
            cands = [own]
        else:
            cands = [f for f in repo.files if f == tail or f.endswith("/" + tail)]
        if not cands:
            return (f"loads code from {tail}, which is not a file of the repository: the guard cannot check what it "
                    "loads")
        bad = [c for c in cands if not repo.is_clean(c)]
        if bad:
            return f"loads {bad[0]} by file path: legacy code (load only clean-set files)"
        return None

    for rel in scan:
        if not rel.endswith(".py") or texts.get(rel) is None:
            continue
        try:
            tree = ast.parse(texts[rel], filename=rel)
        except SyntaxError as e:
            rep.add("R3", rel, e.lineno or 0, f"cannot be parsed ({e.msg}), so its imports cannot be checked")
            continue
        is_test = _base(rel).startswith("test_") and not in_engine_tree(rel)
        found = []
        package = rel[:-3].split("/")[:-1]
        scope = _ImportScope(tree)

        def reject_import(node, alias, message):
            if is_test and repo.fixture:
                found.append((node.lineno, message))
            else:
                old = (node.lineno in repo.test_imports.get(rel, ()) or
                       repo.existing(rel, fingerprints.import_key(node, alias)))
                rep.add("R3", rel, node.lineno, message, waived=old)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if not allowed(al.name):
                        reject_import(node, al, reason(al.name))
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base_parts = package[:len(package) - node.level + 1] if node.level <= len(package) else None
                    if base_parts is None:
                        found.append((node.lineno, "a relative import that leaves the repository"))
                        continue
                    base = ".".join(base_parts + ([node.module] if node.module else []))
                else:
                    base = node.module or ""
                if allowed(base):
                    continue
                for alias in node.names:
                    name = f"{base}.{alias.name}"
                    if alias.name == "*" or not allowed(name):
                        reject_import(node, alias, reason(name))
            elif isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Name) and f.id in _CODE_BUILTINS:
                    arg = node.args[0] if node.args else None
                    if not (isinstance(arg, ast.Constant) and isinstance(arg.value, (str, bytes))):
                        found.append((node.lineno, f"{f.id}() of text the guard cannot see: it may run code read "
                                                   "from a file; import modules by name"))
                    continue
                call = _loader_call(scope, node)
                if call:
                    name, arg = call
                    if name == "run_module":
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if not allowed(arg.value):
                                found.append((node.lineno, "runs " + reason(arg.value)[8:]))
                        else:
                            found.append((node.lineno, "runpy.run_module() of a name the guard cannot see"))
                        continue
                    why = loaded(rel, _literal_tail(arg) if arg is not None else "")
                    if why:
                        found.append((node.lineno, f"{name}(): {why}"))
                    continue
                dyn = (isinstance(f, ast.Name) and f.id in ("__import__", "import_module")) or \
                      (isinstance(f, ast.Attribute) and f.attr == "import_module" and
                       scope.dotted(f.value) in ("importlib",))
                if not dyn:
                    continue
                arg = node.args[0] if node.args else None
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    name = arg.value
                    if name.startswith("."):
                        pkg = node.args[1] if len(node.args) > 1 else \
                            next((k.value for k in node.keywords if k.arg == "package"), None)
                        if not (isinstance(pkg, ast.Constant) and isinstance(pkg.value, str)):
                            found.append((node.lineno, "a relative dynamic import the guard cannot resolve"))
                            continue
                        dots = len(name) - len(name.lstrip("."))
                        base_parts = pkg.value.split(".")
                        base_parts = base_parts[:len(base_parts) - dots + 1] if dots <= len(base_parts) else []
                        name = ".".join(base_parts + ([name.lstrip(".")] if name.lstrip(".") else []))
                    if not allowed(name):
                        found.append((node.lineno, reason(name)))
                else:
                    found.append((node.lineno, "a dynamic import the guard cannot check; import by name"))
        if is_test and repo.fixture:
            if found:
                integration[rel] = [f"{rel}:{ln}: {msg}" for ln, msg in found]
            continue
        calls = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                calls.setdefault(node.lineno, []).append(node)
        for line, msg in found:
            nodes = calls.get(line, [])
            old = (line in repo.test_imports.get(rel, ()) or
                   (len(nodes) == 1 and repo.existing(rel, fingerprints.import_key(nodes[0]))))
            rep.add("R3", rel, line, msg, waived=old)
    rep.info["integration_imports"] = integration
    if integration:
        n = sum(len(v) for v in integration.values())
        rep.note(f"{n} import(s) of legacy or other modules in {len(integration)} integration test(s), allowed: they "
                 "test how Maya's shared files wire the engine in (--verbose lists them)")


# ------------------------------------------------------------------------------------------------------------------
# R4 and R5: copy checks
# ------------------------------------------------------------------------------------------------------------------

_WAIVER_RE = re.compile(re.escape(REF_WAIVER) + r"\b[ \t]*([^\n]*)")
_TOKEN_RE = re.compile(r'[A-Za-z_]\w*|\d[\w.]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\S')
_WORD_RE = re.compile(r"\w+")
_C_KEYWORDS = frozenset("""
    alignas alignof asm auto bool break case catch char char8_t char16_t char32_t class const constexpr consteval
    constinit const_cast continue co_await co_return co_yield decltype default delete do double dynamic_cast else enum
    explicit export extern false float for friend goto if inline int long mutable namespace new noexcept nullptr
    operator private protected public register reinterpret_cast requires restrict return short signed sizeof static
    static_assert static_cast struct switch template this thread_local throw true try typedef typeid typename union
    unsigned using virtual void volatile wchar_t while __global__ __device__ __host__ __shared__ __constant__
    __restrict__ __forceinline__ __launch_bounds__ size_t ssize_t ptrdiff_t int8_t int16_t int32_t int64_t uint8_t
    uint16_t uint32_t uint64_t std""".split())
_PY_KEYWORDS = frozenset("""
    False None True and as assert async await break class continue def del elif else except finally for from global
    if import in is lambda nonlocal not or pass raise return try while with yield self cls print len range int float
    str bytes bool list dict set tuple""".split())
_TOKEN_STYLES = {"c": _C_KEYWORDS, "py": _PY_KEYWORDS}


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
    """(style, [documents of (line, norm, stripped line)]) of a corpus file, or None when it is not compared."""
    if _ext(rel) in _DIFF_EXTS:
        text = repo.text(rel)
        return None if text is None else (None, diff_documents(text))
    style = code_style(rel)
    if not style:
        return None
    text = repo.text(rel)
    return None if text is None else (style, [normalised_lines(text, style)])


class _Shapes:
    """Token shapes of code lines for the renamed-copy check: identifiers become one placeholder; keywords,
    numbers, strings and punctuation stay. A window matches when its shapes are equal and one consistent renaming of
    the identifiers maps one side onto the other."""

    def __init__(self, style):
        self.keywords = _TOKEN_STYLES[style]
        self.cache = {}

    def of(self, s):
        hit = self.cache.get(s)
        if hit is None:
            shape, ids = [], []
            for t in _TOKEN_RE.findall(s):
                if (t[0].isalpha() or t[0] == "_") and t not in self.keywords:
                    shape.append("\x00")
                    ids.append(t)
                else:
                    shape.append(t)
            hit = self.cache[s] = ("\x01".join(shape), tuple(ids))
            if len(self.cache) > 200000:
                self.cache.clear()
        return hit


def _proxy(s):
    return "".join(_WORD_RE.sub("a", s).split())


def _token_lines(lines, style):
    """The lines the renamed-copy check reads: preprocessor lines left out."""
    if style == "c":
        return [x for x in lines if not x[2].startswith(("#", "%:"))]
    return lines


def _canon(win):
    seen, out = {}, []
    for shape, ids in win:
        out.append((shape, tuple(seen.setdefault(i, len(seen)) for i in ids)))
    return tuple(out)


def _exact_window_digest(win_norms):
    return hashlib.sha256("\n".join(win_norms).encode("utf-8")).hexdigest()[:24]


def _renamed_window_digest(canon):
    raw = "\n".join(f"{sh}|{','.join(map(str, ids))}" for sh, ids in canon)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _is_exact_repo_relpath(path):
    if not isinstance(path, str) or not path or path.startswith("/") or "\\" in path:
        return False
    if any(ch in path for ch in _PROVENANCE_BAD_CHARS):
        return False
    if ".." in path.split("/"):
        return False
    return posixpath.normpath(path) == path


class SiblingProvenance:
    """Pinned 8-line window digests of verified qwen4moe-originated material shared with a sibling engine."""

    def __init__(self):
        self.anchor_commit = None
        self.exact = {}       # (clean_rel, sibling_rel) -> frozenset[24-hex]
        self.renamed = {}     # (clean_rel, sibling_rel) -> frozenset[24-hex]
        self.by_sibling = {}  # sibling_rel -> set[clean_rel]
        self.anchor_clean = {}  # (clean_rel, sibling_rel) -> anchor_clean_rel


def load_sibling_provenance(repo, rep):
    prov = SiblingProvenance()
    if SIBLING_PROVENANCE_FILE not in repo.file_set:
        return prov
    text = repo.text(SIBLING_PROVENANCE_FILE)
    if text is None:
        rep.add("R4", SIBLING_PROVENANCE_FILE, 0, "cannot read sibling provenance manifest")
        return prov
    try:
        doc = json.loads(text)
    except ValueError as e:
        rep.add("R4", SIBLING_PROVENANCE_FILE, 0, f"invalid JSON in sibling provenance manifest ({e})")
        return prov
    if not isinstance(doc, dict) or doc.get("format") != 1 or doc.get("window") != WINDOW:
        rep.add("R4", SIBLING_PROVENANCE_FILE, 0,
                f"sibling provenance manifest must be a JSON object with format=1 and window={WINDOW}")
        return prov
    anchor = doc.get("anchor_commit")
    if not isinstance(anchor, str) or not _PROVENANCE_COMMIT_RE.match(anchor):
        rep.add("R4", SIBLING_PROVENANCE_FILE, 0, "sibling provenance manifest has invalid anchor_commit")
        return prov
    pairs = doc.get("pairs")
    if not isinstance(pairs, list):
        rep.add("R4", SIBLING_PROVENANCE_FILE, 0, "sibling provenance manifest pairs must be a list")
        return prov
    prov.anchor_commit = anchor
    seen = set()
    for idx, item in enumerate(pairs):
        if not isinstance(item, dict):
            rep.add("R4", SIBLING_PROVENANCE_FILE, 0, f"pair #{idx}: expected object")
            continue
        clean = item.get("clean")
        sibling = item.get("sibling")
        anchor_clean = item.get("anchor_clean", clean)
        if not _is_exact_repo_relpath(clean) or not is_clean_path(clean):
            rep.add("R4", SIBLING_PROVENANCE_FILE, 0,
                    f"pair #{idx}: clean path {clean!r} must be an exact clean-set file path")
            continue
        if not _is_exact_repo_relpath(anchor_clean):
            rep.add("R4", SIBLING_PROVENANCE_FILE, 0,
                    f"pair #{idx}: anchor_clean path {anchor_clean!r} must be an exact repo path")
            continue
        if not _is_exact_repo_relpath(sibling) or not is_sibling_engine_path(sibling) or is_clean_path(sibling):
            rep.add("R4", SIBLING_PROVENANCE_FILE, 0,
                    f"pair #{idx}: sibling path {sibling!r} is outside allowed sibling engine scope")
            continue
        key = (clean, sibling)
        if key in seen:
            rep.add("R4", SIBLING_PROVENANCE_FILE, 0, f"pair #{idx}: duplicate pair ({clean}, {sibling})")
            continue
        seen.add(key)
        exact_list = item.get("exact", [])
        renamed_list = item.get("renamed", [])
        if not isinstance(exact_list, list) or not isinstance(renamed_list, list):
            rep.add("R4", SIBLING_PROVENANCE_FILE, 0, f"pair #{idx}: exact and renamed must be lists")
            continue
        bad_e = [d for d in exact_list if not isinstance(d, str) or not _PROVENANCE_DIGEST_RE.match(d)]
        bad_r = [d for d in renamed_list if not isinstance(d, str) or not _PROVENANCE_DIGEST_RE.match(d)]
        if bad_e or bad_r:
            rep.add("R4", SIBLING_PROVENANCE_FILE, 0, f"pair #{idx}: invalid 24-hex window digest")
            continue
        es, rs = frozenset(exact_list), frozenset(renamed_list)
        if len(es) != len(exact_list) or len(rs) != len(renamed_list):
            rep.add("R4", SIBLING_PROVENANCE_FILE, 0, f"pair #{idx}: duplicate window digest")
            continue
        if not es and not rs:
            rep.add("R4", SIBLING_PROVENANCE_FILE, 0,
                    f"pair #{idx}: empty digest lists are forbidden (no whole-file exemptions)")
            continue
        prov.exact[key] = es
        prov.renamed[key] = rs
        prov.by_sibling.setdefault(sibling, set()).add(clean)
        prov.anchor_clean[key] = anchor_clean
    rep.stats["R4_provenance_pairs"] = len(prov.exact)
    rep.stats["R4_provenance_exact_digests"] = sum(len(v) for v in prov.exact.values())
    rep.stats["R4_provenance_renamed_digests"] = sum(len(v) for v in prov.renamed.values())
    return prov


def check_copies(repo, scan, texts, styles, rep, prov=None):
    if prov is None:
        prov = SiblingProvenance()
    engine = {}
    for rel in scan:
        style = styles.get(rel)
        if style and texts.get(rel) is not None:
            engine[rel] = normalised_lines(texts[rel], style)
    windows, line_set = {}, set()
    for rel, lines in engine.items():
        norms = [nrm for _, nrm, _ in lines]
        line_set.update(norms)
        for i in range(len(norms) - WINDOW + 1):
            windows.setdefault(tuple(norms[i:i + WINDOW]), []).append((rel, i))
    # the renamed-copy index: per style, windows of token shapes with enough distinct line shapes
    shapers = {st: _Shapes(st) for st in _TOKEN_STYLES}
    tok_engine, shape_windows, proxies = {}, {st: {} for st in _TOKEN_STYLES}, {st: set() for st in _TOKEN_STYLES}
    need = (WINDOW + 1) // 2
    for rel, lines in engine.items():
        st = styles.get(rel)
        if st not in _TOKEN_STYLES:
            continue
        tl = _token_lines(lines, st)
        shp = [shapers[st].of(s) for _, _, s in tl]
        tok_engine[rel] = (tl, shp)
        proxies[st].update(_proxy(s) for _, _, s in tl)
        for i in range(len(shp) - WINDOW + 1):
            key = tuple(x[0] for x in shp[i:i + WINDOW])
            if len(set(key)) >= need:
                shape_windows[st].setdefault(key, []).append((rel, i))
    rep.stats["engine_code_files"] = len(engine)
    rep.stats["engine_windows"] = len(windows)
    prov_counts = [0, 0]  # [verified_exact_windows, verified_renamed_windows]
    for rule, what in (("R4", "legacy code"), ("R5", "the llama.cpp reference")):
        if rule == "R4":
            corpus = [r for r in repo.files if not repo.is_clean(r) and r.split("/", 1)[0] not in CORPUS_EXCLUDED]
        else:
            corpus = [r for r in repo.files if any(_match(p, r) for p in REF_CORPUS) and not repo.is_clean(r)]
        nfiles, nlines = 0, 0
        for crel in corpus:
            got = corpus_documents(repo, crel)
            if got is None:
                continue
            cstyle, docs = got
            # Merge runs only within one source. Otherwise a pinned pair could
            # hide overlapping matches in a new or changed legacy file.
            hits, renamed = {}, {}
            nfiles += 1
            prov_cleans = prov.by_sibling.get(crel) if rule == "R4" else None
            for doc in docs:
                nlines += len(doc)
                verified_exact_pairs = {} if prov_cleans is not None else None
                if windows:
                    norms, run = [nrm for _, nrm, _ in doc], 0
                    pending_exact = [] if prov_cleans is not None else None
                    for k, nrm in enumerate(norms):
                        if nrm not in line_set:
                            run = 0
                            continue
                        run += 1
                        if run >= WINDOW:
                            w = tuple(norms[k - WINDOW + 1:k + 1])
                            cands = windows.get(w)
                            if not cands:
                                continue
                            cline = doc[k - WINDOW + 1][0]
                            if prov_cleans is None:
                                for h in cands:
                                    hits.setdefault(h, (crel, cline))
                            else:
                                wd = None
                                for h in cands:
                                    rel, i = h
                                    if rel in prov_cleans:
                                        ve = prov.exact.get((rel, crel))
                                        if wd is None:
                                            wd = _exact_window_digest(w)
                                        pair_lines = tuple(
                                            (engine[rel][i + m][0], doc[k - WINDOW + 1 + m][0])
                                            for m in range(WINDOW)
                                        )
                                        if ve and wd in ve:
                                            prov_counts[0] += 1
                                            verified_exact_pairs.setdefault(rel, set()).update(pair_lines)
                                        else:
                                            pending_exact.append((rel, i, cline, pair_lines))
                                    else:
                                        hits.setdefault(h, (crel, cline))
                    if pending_exact:
                        for rel, i, cline, pair_lines in pending_exact:
                            vp = verified_exact_pairs.get(rel)
                            if vp and any(pl in vp for pl in pair_lines):
                                continue
                            hits.setdefault((rel, i), (crel, cline))
                if rule == "R4" and cstyle in _TOKEN_STYLES and shape_windows[cstyle]:
                    _renamed_hits(_token_lines(doc, cstyle), shapers[cstyle], proxies[cstyle],
                                  shape_windows[cstyle], tok_engine, crel, renamed,
                                  prov=prov if prov_cleans is not None else None,
                                  prov_cleans=prov_cleans,
                                  verified_exact_pairs=verified_exact_pairs,
                                  prov_counts=prov_counts)
            covered = _report_runs(rule, what, hits, engine, texts, rep, repo.shared_sources)
            if rule == "R4":
                _report_renamed(renamed, tok_engine, covered, rep, repo.shared_sources)
        rep.stats[f"{rule}_corpus_files"] = nfiles
        rep.stats[f"{rule}_corpus_lines"] = nlines
        if rule == "R4" and prov.exact:
            rep.stats["R4_verified_shared_exact_windows"] = prov_counts[0]
            rep.stats["R4_verified_shared_renamed_windows"] = prov_counts[1]


def _renamed_hits(doc, shaper, proxy_set, shape_windows, tok_engine, crel, out,
                  prov=None, prov_cleans=None, verified_exact_pairs=None, prov_counts=None):
    run = 0
    shapes = {}
    verified_renamed_pairs = {} if prov_cleans is not None else None
    pending_renamed = [] if prov_cleans is not None else None
    for k, (no, _nrm, s) in enumerate(doc):
        if _proxy(s) not in proxy_set:
            run = 0
            continue
        run += 1
        if run < WINDOW:
            continue
        win = []
        for j in range(k - WINDOW + 1, k + 1):
            if j not in shapes:
                shapes[j] = shaper.of(doc[j][2])
            win.append(shapes[j])
        cands = shape_windows.get(tuple(x[0] for x in win))
        if not cands:
            continue
        canon = _canon(win)
        cline = doc[k - WINDOW + 1][0]
        rd = None
        for rel, i in cands:
            if (rel, i) in out:
                continue
            ewin = tok_engine[rel][1][i:i + WINDOW]
            if _canon(ewin) != canon:
                continue
            if prov_cleans is not None and rel in prov_cleans:
                tl = tok_engine[rel][0]
                pair_lines = tuple((tl[i + m][0], doc[k - WINDOW + 1 + m][0]) for m in range(WINDOW))
                vep = verified_exact_pairs.get(rel) if verified_exact_pairs else None
                if vep and any(pl in vep for pl in pair_lines):
                    continue
                vr = prov.renamed.get((rel, crel))
                if rd is None:
                    rd = _renamed_window_digest(canon)
                if vr and rd in vr:
                    if prov_counts is not None:
                        prov_counts[1] += 1
                    verified_renamed_pairs.setdefault(rel, set()).update(pair_lines)
                else:
                    pending_renamed.append((rel, i, cline, pair_lines))
            else:
                out[(rel, i)] = (crel, cline)
    if pending_renamed:
        for rel, i, cline, pair_lines in pending_renamed:
            if (rel, i) in out:
                continue
            vrp = verified_renamed_pairs.get(rel)
            if vrp and any(pl in vrp for pl in pair_lines):
                continue
            out[(rel, i)] = (crel, cline)


def _runs(items):
    """Consecutive window indices merged: [(first, last, source of the first)]."""
    items.sort()
    runs, start, prev, first = [], None, None, None
    for i, src in items:
        if start is not None and i == prev + 1:
            prev = i
            continue
        if start is not None:
            runs.append((start, prev, first))
        start, prev, first = i, i, src
    runs.append((start, prev, first))
    return runs


def _report_runs(rule, what, hits, engine, texts, rep, shared_sources):
    """Report exact runs; returns {file: [(first line, last line)]} of what was reported."""
    by_file, covered = {}, {}
    for (rel, i), src in hits.items():
        by_file.setdefault(rel, []).append((i, src))
    for rel, items in sorted(by_file.items()):
        lines = engine[rel]
        reason = ref_waiver(texts.get(rel)) if rule == "R5" else None
        for a, b, (crel, cline) in _runs(items):
            l0, l1 = lines[a][0], lines[b + WINDOW - 1][0]
            covered.setdefault(rel, []).append((l0, l1))
            msg = (f"lines {l0}-{l1}: {b - a + WINDOW} consecutive non-trivial lines (compared without whitespace "
                   f"and comments) are identical to {what} at {crel}:{cline}")
            if reason:
                rep.add(rule, rel, l0, msg + f" [waived: {reason}]", waived=True)
            else:
                rep.add(rule, rel, l0, msg + (" (the file's allow-ref waiver gives no reason)"
                                              if reason == "" else ""),
                        waived=rule == "R4" and (rel, crel) in shared_sources)
    return covered


def _report_renamed(renamed, tok_engine, covered, rep, shared_sources):
    by_file = {}
    for (rel, i), src in renamed.items():
        tl = tok_engine[rel][0]
        l0, l1 = tl[i][0], tl[i + WINDOW - 1][0]
        if any(a <= l1 and l0 <= b for a, b in covered.get(rel, ())):
            continue  # overlaps an exact copy, reported already
        by_file.setdefault(rel, []).append((i, src))
    for rel, items in sorted(by_file.items()):
        tl = tok_engine[rel][0]
        for a, b, (crel, cline) in _runs(items):
            l0, l1 = tl[a][0], tl[b + WINDOW - 1][0]
            rep.add("R4", rel, l0, f"lines {l0}-{l1}: {b - a + WINDOW} consecutive non-trivial lines match legacy "
                                   f"code at {crel}:{cline} token for token, with the identifiers consistently "
                                   "renamed (a renamed copy)", waived=(rel, crel) in shared_sources)


def check_vendored(repo, scan, rep):
    """R5: byte-identical copies of reference files are listed in VENDORED_COPIES and stay identical."""
    ref = [r for r in repo.files if any(_match(p, r) for p in REF_CORPUS)]
    if not ref and not VENDORED_COPIES:
        return
    by_hash = {}
    for r in ref:
        try:
            by_hash.setdefault(hashlib.sha256(repo.data(r)).hexdigest(), []).append(r)
        except OSError:
            continue
    for rel in scan:
        try:
            if os.path.getsize(repo.path(rel)) < VENDORED_MIN_BYTES:
                continue
            digest = hashlib.sha256(repo.data(rel)).hexdigest()
        except OSError:
            continue
        same = by_hash.get(digest)
        listed = VENDORED_COPIES.get(rel)
        if same and not (listed and listed[0] in same):
            rep.add("R5", rel, 0, f"a byte-identical copy of the reference file {same[0]}: load the reference file, "
                                  "or list the copy in VENDORED_COPIES with its source and license")
    for rel, (src, _why) in sorted(VENDORED_COPIES.items()):
        if rel not in repo.file_set:
            continue
        if src not in repo.file_set:
            rep.add("R5", rel, 0, f"listed in VENDORED_COPIES as a copy of {src}, which is missing")
        elif repo.data(rel) != repo.data(src):
            rep.add("R5", rel, 0, f"listed in VENDORED_COPIES as a verbatim copy of {src}, but it differs from it: "
                                  "a vendored copy stays byte-identical")


# ------------------------------------------------------------------------------------------------------------------
# --base: the files the PR adds, and its changes to legacy files
# ------------------------------------------------------------------------------------------------------------------

class BaseError(Exception):
    pass


def base_changes(root, ref):
    """(files added since the merge base of ref and HEAD, {legacy file: (added, removed)})."""
    mb = _git(root, "merge-base", ref, "HEAD", timeout=60)
    if mb is None or not mb.stdout.strip():
        raise BaseError(f"--base {ref}: no merge base with HEAD (is it a git ref of this checkout, with history?)")
    base = mb.stdout.strip()
    added = _git(root, "-c", "core.quotepath=off", "diff", "--name-only", "--diff-filter=A", "-z", base, "HEAD",
                 text=False)
    stat = _git(root, "-c", "core.quotepath=off", "diff", "--numstat", "-z", base, "HEAD", text=False)
    if added is None or stat is None:
        raise BaseError(f"--base {ref}: git diff failed")
    files = sorted(p.decode("utf-8", "surrogateescape") for p in added.stdout.split(b"\0") if p)
    numstat, parts, k = {}, stat.stdout.split(b"\0"), 0
    while k < len(parts):
        rec = parts[k].decode("utf-8", "surrogateescape")
        k += 1
        if not rec:
            continue
        fields = rec.split("\t")
        if len(fields) < 3:
            continue
        path = fields[2]
        if not path and k + 1 < len(parts):  # a rename: old and new path follow
            path = parts[k + 1].decode("utf-8", "surrogateescape")
            k += 2
        numstat[path] = (fields[0], fields[1])
    return base, files, numstat


# ------------------------------------------------------------------------------------------------------------------
# L1: the licence (Apache-2.0 + NOTICE + TRADEMARKS.md on maya-core/models, MIT on app/SDK/packaging)
# ------------------------------------------------------------------------------------------------------------------

def in_engine_licence_paths(rel):
    """True for a path under the maya-core Apache-2.0 engine licence (excluding the 16 MIT SDK headers and chat_template.jinja)."""
    if rel.startswith(SDK) and rel != SDK + "maya_gpu.h":
        return False
    if rel == "tools/qwen4/chat_template.jinja":
        return False
    return any(_match(p, rel) for p in ENGINE_LICENSE_PATTERNS)


def _in_mit_enforced_paths(rel):
    """Paths that MUST carry an explicit MIT SPDX header: maya_app code, MIT SDK headers, packaging scripts, pyproject.toml."""
    if rel == "pyproject.toml":
        return True
    if rel.startswith(SDK) and rel != SDK + "maya_gpu.h":
        return True
    if rel.startswith("maya_app/") and code_style(rel) is not None:
        return True
    if rel.startswith("packaging/") and _ext(rel) in MIT_ENFORCED_PACKAGING_EXTS:
        return True
    return False


def check_licences(repo, texts, rep, enforce=False):
    """L1. Enforces the Apache-2.0 / MIT split licence pack in report mode (default) and --licence-enforce mode.

    Always fails on:
    - missing or non-Apache-2.0 maya-core/LICENSE (and exact official Apache-2.0 SHA-256 on non-fixture repos);
    - any of the 4 engine LICENSE copies missing or differing from maya-core/LICENSE byte-for-byte;
    - missing or non-MIT root LICENSE;
    - missing or empty root NOTICE or TRADEMARKS.md;
    - presence of forbidden root COMMERCIAL.md;
    - Apache-2.0 SPDX headers outside engine paths, MIT SPDX headers inside engine paths, missing MIT SPDX
      headers on maya_app/MIT-SDK/packaging/pyproject.toml, or any retired attribution header."""
    lic = {"enforce": bool(enforce), "missing_headers": [], "copies": []}
    rep.info["licence"] = lic
    if ENGINE_LICENSE not in repo.file_set and not repo.fixture:
        rep.add("L1", ENGINE_LICENSE, 0, "missing engine licence")
        return
    if ENGINE_LICENSE not in repo.file_set:
        lic["skipped"] = True
        rep.note(f"licence: {ENGINE_LICENSE} is not in the tree: the licence checks (L1) are skipped")
        return
    want = repo.data(ENGINE_LICENSE)
    want_text = want.decode("utf-8", errors="replace")
    if "Apache License" not in want_text or "Version 2.0, January 2004" not in want_text:
        rep.add(LICENSE_RULE, ENGINE_LICENSE, 0, "maya-core/LICENSE must be unmodified Apache License, Version 2.0")
    elif not repo.fixture and hashlib.sha256(want).hexdigest() != ENGINE_LICENSE_SHA256:
        rep.add(LICENSE_RULE, ENGINE_LICENSE, 0,
                f"maya-core/LICENSE SHA-256 does not match unmodified official Apache-2.0 ({ENGINE_LICENSE_SHA256})")
    for rel in ENGINE_LICENSE_COPIES[1:]:
        if rel not in repo.file_set:
            rep.add(LICENSE_RULE, rel, 0, f"the engine's licence copy is missing ({ENGINE_LICENSE} has it)")
        elif repo.data(rel) != want:
            rep.add(LICENSE_RULE, rel, 0, f"the licence here differs from {ENGINE_LICENSE} (one text, copied)")
        else:
            lic["copies"].append(rel)
    if ROOT_LICENSE not in repo.file_set:
        rep.add(LICENSE_RULE, ROOT_LICENSE, 0, "the root LICENSE is missing (the rest of Maya is MIT)")
    else:
        lines = (repo.text(ROOT_LICENSE) or "").splitlines()
        first = next((ln.strip() for ln in lines if ln.strip()), "")
        if not first.lower().startswith("mit license"):
            rep.add(LICENSE_RULE, ROOT_LICENSE, 0, f"the root LICENSE is no longer MIT (its first line: {first[:60]!r})")
    if ROOT_NOTICE not in repo.file_set:
        rep.add(LICENSE_RULE, ROOT_NOTICE, 0, "the root NOTICE file is missing (required for Apache-2.0)")
    else:
        ntext = (repo.text(ROOT_NOTICE) or "").strip()
        if not ntext or "MayaEngine" not in ntext or "Peasant Smith" not in ntext:
            rep.add(LICENSE_RULE, ROOT_NOTICE, 0, "root NOTICE must credit MayaEngine (maya-core) and Peasant Smith")
    if ROOT_TRADEMARKS not in repo.file_set:
        rep.add(LICENSE_RULE, ROOT_TRADEMARKS, 0, "root TRADEMARKS.md is missing")
    else:
        ttext = (repo.text(ROOT_TRADEMARKS) or "").strip()
        if not ttext or "MayaEngine" not in ttext:
            rep.add(LICENSE_RULE, ROOT_TRADEMARKS, 0, "root TRADEMARKS.md must cover MayaEngine trademarks")
    if FORBIDDEN_ROOT_COMMERCIAL in repo.file_set:
        rep.add(LICENSE_RULE, FORBIDDEN_ROOT_COMMERCIAL, 0,
                "COMMERCIAL.md is disallowed in repo root (link optional paid services from README.md instead)")
    # Enforce SPDX boundaries across the repository
    for rel in repo.files:
        if rel == LICENSE_TOOL or rel.startswith(("third_party/", "ref/")) or rel.startswith("LICENSE."):
            continue
        text = texts.get(rel)
        if text is None:
            text = repo.text(rel)
        if text is None:
            continue
        in_eng = in_engine_licence_paths(rel)
        if _LEGACY_ATTR_SPDX_LINE.search(text):
            rep.add(LICENSE_RULE, rel, 0,
                    "carries the retired attribution SPDX header")
        if not in_eng and _ENGINE_SPDX_LINE.search(text):
            rep.add(LICENSE_RULE, rel, 0, "carries engine Apache-2.0 SPDX header outside the engine paths")
        if in_eng and _base(rel) != "LICENSE" and _MIT_SPDX_LINE.search(text):
            rep.add(LICENSE_RULE, rel, 0, "carries MIT SPDX header inside Apache-2.0 engine paths")
        if _in_mit_enforced_paths(rel) and not _MIT_SPDX_LINE.search(text):
            rep.add(LICENSE_RULE, rel, 0, f"missing required MIT SPDX header ({MIT_SPDX})")
    # Engine-path files that should carry Apache-2.0 header (report until --licence-enforce)
    for rel in repo.files:
        if not in_engine_licence_paths(rel) or _base(rel) == "LICENSE":
            continue
        text = texts.get(rel)
        if text is None:
            text = repo.text(rel)
        if text is None or code_style(rel) is None:
            continue
        if not _ENGINE_SPDX_LINE.search(text):
            lic["missing_headers"].append(rel)
            if enforce:
                rep.add(LICENSE_RULE, rel, 0, f"no SPDX header for the engine's licence ({ENGINE_SPDX})")
            else:
                rep.note(f"licence: {rel}: no SPDX header for the engine's licence ({ENGINE_SPDX})")


# ------------------------------------------------------------------------------------------------------------------
# Driver and output
# ------------------------------------------------------------------------------------------------------------------

CORPUS_SHA256 = "32acb8ca4136925bcb9450b353c50ae98a6ad2f807c067fa6c2c5eb2029999fb"
STRUCTURAL_BASELINE_SHA256 = "6e674d9ec260b2027cc0334c4fc512efb9d5f36b1db6777680ff43b282dce1cc"
# The unified engine implements these built-in backends itself, including three
# retired families. Only R7's textual name check needs this distinction. The
# include graph still forbids crossing the core/module boundary for every ID.
BUILTIN_FAMILY_IDS = frozenset({"ds4", "glm53", "hy4", "ik2", "nemochonk", "qwen4moe", "ling", "mm3", "qwen38"})
SDK = "maya-core/include/maya/"
SPEC_DIR = "docs/maya-core/spec/"
# The licence migration changed only the SPDX line. Pin the entire Apache-2.0 file.
IQ_GRID_SHA = "ec0690b66af4ba942d64ee18e3e08e1bcf972a8d9e5414f879b28eb0a03c4af9"
ORACLE_HEADERS = {
    "tools/qwen4/make_quant_goldens.cpp": ("ggml.h",),
    "tools/qwen4/quant_goldens.cpp": ("ggml.h", "ggml-cpu.h"),
    "tools/qwen4/oracle/q4_oracle.cpp": ("llama.h", "ggml.h", "ggml-backend.h"),
    "tools/qwen4/vision/mtmd_oracle.cpp": ("llama.h", "ggml.h", "ggml-backend.h", "gguf.h", "mtmd.h", "mtmd-helper.h"),
}
SYSTEM_HEADERS = frozenset("""
algorithm any array atomic barrier bit bitset cassert cctype cerrno cfenv cfloat charconv chrono cinttypes climits
clocale cmath compare complex concepts condition_variable coroutine csignal cstdarg cstddef cstdint cstdio cstdlib
cstring ctime deque exception execution expected filesystem format forward_list fstream functional future initializer_list
iomanip ios iosfwd iostream istream iterator latch limits list map memory memory_resource mutex new numbers numeric
optional ostream queue random ranges ratio regex scoped_allocator semaphore set shared_mutex source_location span
sstream stack stdexcept stop_token streambuf string string_view syncstream system_error thread tuple type_traits typeindex
typeinfo unordered_map unordered_set utility variant vector version assert.h ctype.h errno.h float.h inttypes.h limits.h
math.h signal.h stdarg.h stdbool.h stddef.h stdint.h stdio.h stdlib.h string.h time.h cpuid.h dirent.h dlfcn.h fcntl.h
immintrin.h intrin.h io.h malloc.h process.h pthread.h sched.h shellapi.h spawn.h ucontext.h unistd.h windows.h winioctl.h
winreg.h dxgi1_4.h omp.h arm_neon.h x86intrin.h link.h pwd.h linux/fs.h metal_stdlib IOKit/IOKitLib.h
""".split())
SYSTEM_PREFIXES = ("sys/", "hip/", "sycl/", "oneapi/", "level_zero/", "Metal/", "Foundation/", "mach/")


def module_dir(path):
    if path.startswith("models/") and path.count("/") >= 2:
        return "/".join(path.split("/")[:2]) + "/"
    return None


def check_boundary(repo, scan, texts, rep, baseline):
    ids = {module_dir(r).split("/")[1] for r in scan if module_dir(r)}
    ids.difference_update(BUILTIN_FAMILY_IDS)
    module = re.compile(r"(?<![a-z0-9])(?:" + "|".join(map(re.escape, sorted(ids))) + r")(?![a-z0-9])", re.I) if ids else None
    for rel in scan:
        text = texts[rel] or ""
        if module and rel.startswith("maya-core/"):
            hit = module.search(text)
            if hit:
                rep.add("R7", rel, text.count("\n", 0, hit.start()) + 1, "names model module " + hit.group())
        if rel in ENGINE_LICENSE_COPIES or rel in baseline or (rel.startswith(SPEC_DIR) and rel.endswith(".md")) or rel.endswith(".spec"):
            continue
        header = text[:4096]
        if not code_style(rel):
            header += "\n" + (texts.get(rel + ".spec") or "")
        match = re.search(r'(?im)(?:^\s*(?:(?://+|#+|/\*+|\*+|<!--|;)\s*)?|[{,]\s*)["\x27]?spec["\x27]?\s*:\s*'
                          r'["\x27]?(docs/maya-core/spec/[\w./-]+\.md)\b', header)
        if not match or match[1] not in repo.file_set or not (texts.get(match[1]) or "").strip():
            rep.add("R8", rel, 0, "name an existing specification with Spec: docs/maya-core/spec/<topic>.md")
        if code_style(rel):
            spdx = ENGINE_SPDX if in_engine_licence_paths(rel) else MIT_SPDX
            if not re.search(r"(?m)^\s*(?://+|#+|/\*+|\*+|<!--|;)\s*" + re.escape(spdx) + r"(?:\s*(?:\*/|-->)?)?$", header):
                rep.add("L1", rel, 0, "new file requires " + spdx)


def open_index(root, path):
    path = Path(path).expanduser().resolve()
    if path.is_relative_to(Path(root).resolve()):
        raise BaseError("the frozen corpus must be outside the checkout")
    try:
        stream = path.open("rb")
    except OSError as e:
        raise BaseError(f"cannot read frozen corpus {path}: {e}. Set MAYA_CLEAN_CORPUS or pass --corpus") from e
    checksum = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(chunk)
    if checksum.hexdigest() != CORPUS_SHA256:
        stream.close()
        raise BaseError(f"wrong frozen corpus SHA-256 at {path}, expected {CORPUS_SHA256}")
    stream.seek(0)
    return stream


def structural_baseline(repo, rep, *, structural_only):
    """Immutable even in a shallow clone, a source archive or an untrusted --root."""
    raw = Path(__file__).with_name("structural_baseline.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != STRUCTURAL_BASELINE_SHA256:
        raise BaseError("wrong structural baseline SHA-256")
    data = json.loads(raw)
    # Pin whole files by path. Neither checking in new code nor adding --no-git
    # can make a new file eligible. A changed file must satisfy the current rules.
    pins = {**data["legacy_headers"], **data["support_files"]}
    # Both modes compare live sources. Only exact pairs with both file digests
    # intact can waive those R4 matches, never matches in the frozen index.
    pairs = data["shared_sources"]
    paths = pins if structural_only else {path for pair in pairs for path in pair}
    unchanged = {rel for rel in paths if rel in repo.file_set and
                 hashlib.sha256(repo.data(rel).replace(b"\r\n", b"\n")).hexdigest() == pins.get(rel)}
    repo.shared_sources = {(rel, src) for rel, src in pairs if rel in unchanged and src in unchanged}
    if not structural_only:
        # Full mode gets header and import allowances only from the frozen index.
        return set()
    repo.test_imports = {rel: lines for rel, lines in data["test_imports"].items() if rel in unchanged}
    headers = unchanged.intersection(data["legacy_headers"])
    rep.stats["structural_baseline_files"] = len(headers)
    rep.note(f"Structural checks only: external fingerprint corpus not provided. "
             f"{len(headers)} unchanged legacy files predate the header requirements.")
    return headers


def check_sources(repo, scan, texts, rep, baseline):
    """Checks independent of the external fingerprint lookup, including fixed data."""
    check_boundary(repo, scan, texts, rep, baseline)
    sources = []
    for rel in scan:
        if texts[rel] is None and code_style(rel):
            rep.add("R8", rel, 0, "cannot inspect binary or unreadable source")
        if rel == "tools/qwen4/chat_template.jinja":
            rep.add("R5", rel, 0, "read the chat template from the model files")
            continue
        if rel == "maya-core/src/quant/iq_grids.inc":
            # The fixed GGUF codebooks contain only data. Any change requires review.
            if hashlib.sha256(repo.data(rel).replace(b"\r\n", b"\n")).hexdigest() == IQ_GRID_SHA:
                rep.note(f"{rel}: pinned GGUF codebooks")
                continue
            rep.add("R5", rel, 0, "fixed GGUF codebooks changed")
        sources.append(rel)
    return sources


def check_index(repo, scan, texts, styles, rep, index):
    wanted = {}
    for rel in scan:
        text, style = texts[rel], styles[rel]
        if not text:
            continue
        for key, line, kind in fingerprints.target_keys(sys.modules[__name__], rel, text, style):
            wanted.setdefault(key, []).append((rel, line, kind))
    rep.stats["frozen_keys_checked"] = len(wanted)
    rep.stats["corpus_sha256"] = CORPUS_SHA256
    first = {}
    for rel, start, kind, source, line, key in fingerprints.lookup(index, wanted):
        rule = "R9" if kind == "spec block" else ("R4" if source.startswith(("c3aeeefd/", "a813352e/")) else "R5")
        finding = (rel, rule, kind, source, repo.existing(rel, key))
        if finding not in first or start < first[finding][0]:
            first[finding] = (start, line)
    for (rel, rule, kind, source, old), (start, line) in first.items():
        rep.add(rule, rel, start, f"{kind} match at {source}:{line}", waived=old)


def run_guard(root, assume_wired=False, base=None, use_git=True, licence_enforce=False, corpus=None, fixture=False,
              fixture_boundary=False, structural_only=False):
    t0 = time.monotonic()
    repo = Repo(root, use_git=use_git)
    repo.fixture = fixture
    rep = Report(repo.root)
    rep.info["listing"] = repo.listing
    if base:
        if repo.listing != "git":
            raise BaseError("--base needs a git checkout")
        merge_base, added, numstat = base_changes(repo.root, base)
        extra = [f for f in added if f in repo.file_set and f.split("/", 1)[0] not in CLEAN_EXCLUDED and
                 not is_clean_path(f)]
        repo.extra_clean = frozenset(extra)
        rep.info["base"] = {"ref": base, "merge_base": merge_base, "added": len(added), "added_outside_patterns": extra}
        legacy = {p: v for p, v in numstat.items() if not repo.is_clean(p) and p.split("/", 1)[0] not in
                  CLEAN_EXCLUDED}
        rep.info["legacy_changes"] = legacy
        for f in extra:
            rep.note(f"--base: {f} is added by the PR but outside CLEAN_PATTERNS; it is scanned as clean")
    scan = [r for r in repo.files if repo.is_clean(r)]
    for pat in CLEAN_PATTERNS:
        rep.scanned[pat] = sum(1 for r in scan if _match(pat, r))
        if not rep.scanned[pat]:
            rep.note(f"{pat}: nothing to scan")
    rep.scanned["other paths naming the engine"] = sum(1 for r in scan if is_clean_path(r) and
                                                       not in_engine_tree(r) and
                                                       not any(_match(p, r) for p in CLEAN_PATTERNS))
    if base:
        rep.scanned["--base additions"] = len(repo.extra_clean)
    docs = [r for r in repo.files if any(_match(p, r) for p in DOC_PATTERNS)]
    rep.scanned["documents (R6)"] = len(docs)
    texts = {r: repo.text(r) for r in scan}
    styles = {r: clean_style(r, texts[r]) for r in scan}
    if fixture and fixture_boundary:
        check_boundary(repo, scan, texts, rep, baseline=set())
    if not fixture:
        headers = structural_baseline(repo, rep, structural_only=structural_only)
        if structural_only:
            check_sources(repo, scan, texts, rep, headers)
        else:
            path = corpus or os.environ.get("MAYA_CLEAN_CORPUS") or Path.home() / ".cache/maya/maya-clean.bin"
            with open_index(root, path) as index:
                repo.baseline = json.loads(index.readline())
                sources = check_sources(repo, scan, texts, rep, repo.baseline)
                check_index(repo, sources, texts, styles, rep, index)
        if any(r.startswith("ref/") for r in repo.files):
            rep.add("R5", "ref/", 0, "reference snapshots belong outside the checkout")
    check_words(repo, sorted(set(scan + docs)), rep)
    legacy, functions, ncm = legacy_cmake_definitions(repo)
    rep.stats["legacy_cmake_files"], rep.stats["legacy_targets"] = ncm, len(legacy)
    links = LinkChecker(repo, legacy)
    for rel in check_engine_cmake(repo, scan, texts, rep, links, functions):
        if styles.get(rel) is None and texts.get(rel) is not None:
            styles[rel] = "c"
    check_inherited(repo, rep, links, assume_wired)
    check_includes(repo, scan, texts, styles, rep)
    check_imports(repo, scan, texts, rep)
    prov = load_sibling_provenance(repo, rep)
    check_copies(repo, scan, texts, styles, rep, prov=prov)
    check_vendored(repo, scan, rep)
    check_licences(repo, texts, rep, enforce=licence_enforce)
    rep.violations.sort(key=lambda f: (f.rule, f.path, f.line, f.message))
    rep.waived.sort(key=lambda f: (f.rule, f.path, f.line, f.message))
    rep.stats["scanned_files"] = len(scan)
    rep.stats["code_files_by_style"] = {s: sum(1 for v in styles.values() if v == s)
                                        for s in sorted({v for v in styles.values() if v})}
    rep.elapsed = time.monotonic() - t0
    return rep


def allowlists():
    return {
        "link": list(LINK_ALLOWLIST),
        "link_variables": list(ALLOWED_LINK_VARIABLES),
        "engine_target_prefixes": list(ENGINE_TARGET_PREFIXES),
        "engine_maya_switches": list(ENGINE_MAYA_SWITCHES),
        "oracle": [f"{d}: {', '.join(libs)} via find_library(... NO_DEFAULT_PATH)" for d, libs in DUMP_TOOLS.items()],
        "third_party_headers": list(ALLOWED_THIRD_PARTY_HEADERS),
        "third_party_include_dirs": list(ALLOWED_THIRD_PARTY_DIRS),
        "toolkit_includes": list(TOOLKIT_INCLUDES),
        "python": ["the standard library (sys.stdlib_module_names)"] +
                  [f"{k} ({v})" for k, v in PYTHON_THIRD_PARTY.items()] + ["the clean set's own modules"],
        "sibling_provenance_file": [SIBLING_PROVENANCE_FILE],
        "sibling_manifest_scope": list(SIBLING_ENGINE_PATTERNS),
        "vendored_copies": [f"{k} = {v[0]} ({v[1]})" for k, v in VENDORED_COPIES.items()],
    }


def report_dict(rep):
    return {
        "ok": rep.ok,
        "root": rep.root,
        "listing": rep.info.get("listing"),
        "elapsed_s": round(rep.elapsed, 3),
        "scanned": rep.scanned,
        "counts": rep.counts(),
        "violations": [f.as_dict() for f in rep.violations],
        "waived": [f.as_dict() for f in rep.waived],
        "notes": rep.notes,
        "stats": rep.stats,
        "compat_headers": rep.info.get("compat_headers", []),
        "engine_hook": rep.info.get("engine_hook"),
        "integration_imports": rep.info.get("integration_imports", {}),
        "base": rep.info.get("base"),
        "legacy_changes": {k: {"added": v[0], "removed": v[1]} for k, v in rep.info.get("legacy_changes", {}).items()},
        "licence": rep.info.get("licence"),
        "allowlists": allowlists(),
    }


def report_text(rep, verbose=False):
    out = [f"Maya-Core clean-room guard: {rep.root} (files from {rep.info.get('listing')})"]
    out.append("scanned: " + ", ".join(f"{p} {n if n else 'nothing to scan'}" for p, n in rep.scanned.items()))
    s = rep.stats
    if "corpus_sha256" in s:
        out.append(f"frozen corpus {s['corpus_sha256']}: {s['frozen_keys_checked']} distinct keys checked")
    out.append(f"compared with: legacy code {s.get('R4_corpus_files', 0)} files / {s.get('R4_corpus_lines', 0)} "
               f"lines, llama.cpp reference {s.get('R5_corpus_files', 0)} files / {s.get('R5_corpus_lines', 0)} "
               f"lines; {s.get('legacy_targets', 0)} CMake targets outside the engine")
    for f in rep.violations:
        out.append(f"{f.location()}: {f.rule}: {f.message}")
    for f in rep.waived:
        reason = "waived" if not s.get("corpus_sha256") else "pre-existing in frozen baseline"
        out.append(f"{f.location()}: {f.rule} ({reason}): {f.message}")
    for n in rep.notes:
        out.append(f"note: {n}")
    lic = rep.info.get("licence")
    if lic:
        if lic.get("skipped"):
            out.append(f"licence: not checked (no {ENGINE_LICENSE})")
        else:
            n = len(lic.get("missing_headers", []))
            out.append(f"licence: {n} engine-path file(s) without the SPDX header"
                       + (" (--licence-enforce: a failure)" if lic["enforce"] else
                          " (report only; --licence-enforce makes it a failure)"))
    base = rep.info.get("base")
    if base:
        changes = rep.info.get("legacy_changes", {})
        out.append(f"--base {base['ref']} (merge base {base['merge_base'][:12]}): {base['added']} files added; "
                   f"{len(changes)} legacy files changed")
        for p, (plus, minus) in sorted(changes.items()):
            out.append(f"  legacy file {p}: +{plus} -{minus}")
    if verbose:
        for k, v in allowlists().items():
            out.append(f"allowlist {k}: {', '.join(v)}")
        out.append(f"compat headers ({len(rep.info.get('compat_headers', []))}): "
                   + ", ".join(rep.info.get("compat_headers", [])))
        for rel, items in sorted(rep.info.get("integration_imports", {}).items()):
            for it in items:
                out.append(f"integration test import (allowed): {it}")
        out.append("stats: " + ", ".join(f"{k}={v}" for k, v in sorted(s.items())))
    counts = ", ".join(f"{r}: {c}" for r, c in rep.counts().items() if c)
    waived = f"; waived: {len(rep.waived)}" if rep.waived else ""
    verdict = "OK, no violations" if rep.ok else f"FAILED, {len(rep.violations)} violations ({counts})"
    out.append(f"result: {verdict}{waived} in {rep.elapsed:.2f} s")
    return mask("\n".join(out))


def _build_window_digests(text, style, shapers=None):
    lines = normalised_lines(text, style)
    norms = [nrm for _, nrm, _ in lines]
    exact = {_exact_window_digest(tuple(norms[i:i + WINDOW])) for i in range(len(norms) - WINDOW + 1)}
    renamed = set()
    if style in _TOKEN_STYLES:
        shaper = shapers[style] if shapers is not None else _Shapes(style)
        tl = _token_lines(lines, style)
        shp = [shaper.of(s) for _, _, s in tl]
        need = (WINDOW + 1) // 2
        for i in range(len(shp) - WINDOW + 1):
            key = tuple(x[0] for x in shp[i:i + WINDOW])
            if len(set(key)) >= need:
                renamed.add(_renamed_window_digest(_canon(shp[i:i + WINDOW])))
    return exact, renamed


def verify_sibling_provenance(root):
    """Verify every digest in SIBLING_PROVENANCE_FILE against anchor_commit in git history."""
    t0 = time.monotonic()
    repo = Repo(root, use_git=True)
    rep = Report(repo.root)
    if SIBLING_PROVENANCE_FILE not in repo.file_set:
        print(mask(f"error: {SIBLING_PROVENANCE_FILE} not found in {repo.root}"), file=sys.stderr)
        return 2
    prov = load_sibling_provenance(repo, rep)
    if not rep.ok:
        for f in rep.violations:
            print(mask(f"FAIL {f.location()}: {f.rule}: {f.message}"), file=sys.stderr)
        return 1
    anchor = prov.anchor_commit
    if _git(repo.root, "cat-file", "-e", f"{anchor}^{{commit}}") is None:
        print(mask(f"error: anchor commit {anchor} is not in git history (shallow clone?)"), file=sys.stderr)
        return 2
    ls_r = _git(repo.root, "ls-tree", "-r", "--name-only", anchor)
    if ls_r is None:
        print(mask(f"error: git ls-tree failed for {anchor}"), file=sys.stderr)
        return 2
    anchor_files = [ln for ln in ls_r.stdout.splitlines() if ln]
    anchor_set = set(anchor_files)
    pre_sib = [f for f in anchor_files if is_sibling_engine_path(f)]
    if pre_sib:
        print(mask(f"FAIL: anchor {anchor[:12]} already contains sibling file(s): {pre_sib[:5]}"), file=sys.stderr)
        return 1
    shapers = {st: _Shapes(st) for st in _TOKEN_STYLES}
    anchor_cache = {}
    failures = []
    all_exact_wanted = set()
    all_renamed_wanted = set()
    for (clean, sibling) in sorted(prov.exact):
        anchor_path = prov.anchor_clean.get((clean, sibling), clean)
        if anchor_path not in anchor_set:
            failures.append(f"{clean} <-> {sibling}: clean file {anchor_path} missing at anchor {anchor[:12]}")
            continue
        if anchor_path not in anchor_cache:
            st = code_style(anchor_path)
            if not st:
                failures.append(f"{anchor_path}: not a code file")
                continue
            show_r = _git(repo.root, "show", f"{anchor}:{anchor_path}", text=False)
            if show_r is None:
                failures.append(f"{anchor_path}: git show failed at anchor {anchor[:12]}")
                continue
            anchor_cache[anchor_path] = _build_window_digests(show_r.stdout.decode("utf-8", "replace"), st, shapers)
        a_exact, a_renamed = anchor_cache[anchor_path]
        miss_e = prov.exact[(clean, sibling)] - a_exact
        miss_r = prov.renamed[(clean, sibling)] - a_renamed
        if miss_e:
            failures.append(f"{clean} <-> {sibling}: {len(miss_e)} exact digest(s) absent from {anchor[:12]}:{anchor_path}")
        if miss_r:
            failures.append(f"{clean} <-> {sibling}: {len(miss_r)} renamed digest(s) absent from {anchor[:12]}:{anchor_path}")
        all_exact_wanted.update(prov.exact[(clean, sibling)])
        all_renamed_wanted.update(prov.renamed[(clean, sibling)])
    # Also prove ZERO digests in the manifest matched any non-clean legacy file at anchor_commit
    pre_rename_clean = ("src/qwen4moe/", "tests/qwen4moe/", "docs/qwen4moe/", "cmake/qwen4moe.cmake")
    legacy_files = [f for f in anchor_files
                    if not is_clean_path(f) and not f.startswith(pre_rename_clean)
                    and f.split("/", 1)[0] not in CORPUS_EXCLUDED]
    legacy_hits = []
    for lrel in legacy_files:
        lst = code_style(lrel)
        if not lst:
            continue
        show_r = _git(repo.root, "show", f"{anchor}:{lrel}", text=False)
        if show_r is None:
            continue
        l_exact, l_renamed = _build_window_digests(show_r.stdout.decode("utf-8", "replace"), lst, shapers)
        hit_e = l_exact & all_exact_wanted
        hit_r = l_renamed & all_renamed_wanted
        if hit_e or hit_r:
            legacy_hits.append(f"{lrel} (exact={len(hit_e)}, renamed={len(hit_r)})")
    if legacy_hits:
        failures.append(f"manifest digests overlap legacy files at {anchor[:12]}: {', '.join(legacy_hits[:5])}")
    if failures:
        for msg in failures:
            print(mask(f"FAIL: {msg}"), file=sys.stderr)
        return 1
    dt = time.monotonic() - t0
    print(mask(
        f"provenance OK: anchor {anchor[:12]} (0 sibling files, {len(legacy_files)} legacy files checked, "
        f"0 legacy overlaps); {len(prov.exact)} pairs, {sum(len(v) for v in prov.exact.values())} exact + "
        f"{sum(len(v) for v in prov.renamed.values())} renamed digests verified in {dt:.2f} s"
    ))
    return 0


def main(argv=None, *, fixture=False):
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--corpus", help="path to the pinned fingerprint file (or set MAYA_CLEAN_CORPUS)")
    source.add_argument("--structural-only", action="store_true",
                        help="run local checks without comparing against the external fingerprint corpus")
    ap.add_argument("--root", default=DEFAULT_ROOT, help="repository root (default: the one this script is in)")
    ap.add_argument("--base", metavar="REF", help="also scan the files added since the merge base of REF and HEAD "
                                                  "(e.g. origin/main) and print the changes to legacy files")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    ap.add_argument("--verbose", "-v", action="store_true", help="also print the allowlists, compat headers, the "
                                                                 "integration tests' imports and stats")
    ap.add_argument("--assume-wired", action="store_true",
                    help="check what the engine would inherit from the top-level CMakeLists.txt even before it "
                         "includes cmake/maya-core.cmake")
    ap.add_argument("--no-git", action="store_true", help="walk the directory instead of asking git for the files")
    ap.add_argument("--licence-enforce", action="store_true",
                    help="make the licence check (L1) fail on an engine-path file without the engine's SPDX header "
                         "(by default that list is a report only)")
    ap.add_argument("--verify-provenance", action="store_true",
                    help="verify every window digest in tools/qwen4/sibling_shared_provenance.json against its "
                         "pre-sibling git anchor commit (requires git history containing anchor_commit)")
    ap.add_argument("--self-test", action="store_true",
                    help="build temporary trees with violations of every rule and a clean one, and check the verdicts")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print(mask(f"error: --root {root} is not a directory"), file=sys.stderr)
        return 2
    if args.verify_provenance:
        return verify_sibling_provenance(root)
    try:
        rep = run_guard(root, assume_wired=args.assume_wired, base=args.base, use_git=not args.no_git,
                        licence_enforce=args.licence_enforce, corpus=args.corpus, fixture=fixture, fixture_boundary=fixture,
                        structural_only=args.structural_only)
    except BaseError as e:
        print(mask(f"error: {e}"), file=sys.stderr)
        return 2
    except Exception:  # an internal error must not pass as a clean run
        print(mask("error: the guard failed\n" + traceback.format_exc()), file=sys.stderr)
        return 2
    print(mask(json.dumps(report_dict(rep), indent=2)) if args.json else report_text(rep, args.verbose))
    return 0 if rep.ok else 1


# ------------------------------------------------------------------------------------------------------------------
# Self-test: temporary trees, violations of every rule, and a clean tree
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

_FX_LEGACY_SERVER = """\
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

# legacy code outside src/, include/, serve/ and tools/: a test, a benchmark and a root script (plan 4(c))
_FX_LEGACY_CU = """\
// legacy row kernel test (self-test fixture)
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

_FX_LEGACY_BENCH = """\
// legacy micro benchmark (self-test fixture)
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

_FX_LEGACY_SH = """\
#!/usr/bin/env bash
# legacy launcher (self-test fixture)
set -euo pipefail
MODEL=${1:-models/legacy.gguf}
PORT=${PORT:-8080}
THREADS=$(nproc)
if [ ! -f "$MODEL" ]; then
    echo "missing $MODEL" >&2
    exit 1
fi
export OMP_NUM_THREADS=$THREADS
./build/legacy --model "$MODEL" --port "$PORT" --threads "$THREADS"
echo "stopped"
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

_FX_TEMPLATE = "".join(f"{{%- if messages[{i}] is defined %}}{{{{ messages[{i}].content }}}}{{%- endif %}}\n"
                       for i in range(8))

_FX_ENGINE_CMAKE = """\
# Project Maya - qwen4moe (self-test fixture)
get_filename_component(_q4_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(_q4_src "${_q4_root}/maya-core")
find_package(Threads REQUIRED)
file(GLOB _q4_sources CONFIGURE_DEPENDS "${_q4_src}/*.cpp")
list(REMOVE_ITEM _q4_sources "${_q4_src}/q4_main.cpp")
add_library(q4_core STATIC ${_q4_sources})
target_include_directories(q4_core PUBLIC "${_q4_src}")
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
configure_file("${_q4_src}/q4_cfg.h.in" "${CMAKE_CURRENT_BINARY_DIR}/q4_cfg.h" @ONLY)
add_executable(maya-core "${_q4_src}/q4_main.cpp")
target_link_libraries(maya-core PRIVATE ${_q4_backend_libs} q4_core)
target_sources(maya-core PRIVATE $<TARGET_OBJECTS:q4_core>)
if(MSVC)
  target_compile_options(maya-core PRIVATE /utf-8 /W4 /permissive-)
  target_link_options(maya-core PRIVATE /FIXED:NO)
endif()
file(GLOB _q4_tests CONFIGURE_DEPENDS "${_q4_root}/tests/maya-core/test_*.cpp")
foreach(_t ${_q4_tests})
  get_filename_component(_n "${_t}" NAME_WE)
  add_executable(q4_${_n} "${_t}")
  target_include_directories(q4_${_n} PRIVATE "${_q4_root}/tests/maya-core")
  target_link_libraries(q4_${_n} PRIVATE ${_q4_backend_libs} q4_core)
  add_test(NAME q4_${_n} COMMAND q4_${_n} WORKING_DIRECTORY "${_q4_root}")
endforeach()
add_custom_command(OUTPUT q4_tables.cpp COMMAND ${CMAKE_COMMAND} -E copy "${_q4_src}/q4_tables.inc" q4_tables.cpp)
message(STATUS "qwen4moe: built without -include flags or maya_ names")
"""

_FX_ENGINE_CMAKE_BAD = """\
target_include_directories(q4_core PRIVATE "${_q4_root}/third_party/ggml")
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
target_sources(q4_core PRIVATE $<TARGET_OBJECTS:legacy_util>)
add_executable(q4_objs $<TARGET_OBJECTS:legacy_util>)
target_include_directories(q4_core PRIVATE $<TARGET_PROPERTY:legacy_util,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(q4_core PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,legacy_util>)
set(_maya_kernel_dir "${_q4_root}/maya-core")
configure_file("${_q4_root}/src/core/legacy_attn.cpp" "${CMAKE_CURRENT_BINARY_DIR}/q4_attn.cpp" COPYONLY)
file(COPY "${_q4_root}/src/core" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/q4_src")
add_custom_command(OUTPUT q4_gen.cpp COMMAND ${CMAKE_COMMAND} -E copy "${_q4_root}/src/core/legacy_attn.cpp" q4_gen.cpp)
add_custom_target(q4_run COMMAND legacy_util)
cmake_language(CALL target_link_libraries q4_core PRIVATE legacy_util)
legacy_add_kernel(q4_core)
find_library(Q4_HIPBLAS NAMES hipblaslt)
target_link_libraries(q4_core PRIVATE ${Q4_HIPBLAS})
"""

_FX_ORACLE_CMAKE = """\
# Project Maya - qwen4moe (self-test fixture: the llama.cpp oracle's standalone build)
cmake_minimum_required(VERSION 3.16)
project(q4_oracle LANGUAGES C CXX)
set(LLAMA_SRC "" CACHE PATH "llama.cpp checkout")
set(LLAMA_BUILD "" CACHE PATH "its CPU build")
set(Q4O_LIB_DIRS "${LLAMA_BUILD}/bin" "${LLAMA_BUILD}/src" "${LLAMA_BUILD}/ggml/src")
find_library(Q4O_LLAMA NAMES llama PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)
find_library(Q4O_GGML NAMES ggml PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)
find_library(Q4O_GGML_BASE NAMES ggml-base PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)
add_executable(q4_oracle q4_oracle.cpp)
target_include_directories(q4_oracle PRIVATE "${LLAMA_SRC}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/maya-core")
target_link_libraries(q4_oracle PRIVATE ${Q4O_LLAMA} ${Q4O_GGML} ${Q4O_GGML_BASE} Threads::Threads ${CMAKE_DL_LIBS})
"""

_FX_ORACLE_CMAKE_BAD = """\
find_library(Q4O_UTIL NAMES legacy_util PATHS ${Q4O_LIB_DIRS} NO_DEFAULT_PATH)
find_library(Q4O_ANY NAMES ggml-cpu PATHS ${Q4O_LIB_DIRS})
find_library(Q4O_MINE NAMES llama PATHS "${CMAKE_CURRENT_SOURCE_DIR}/../../../build" NO_DEFAULT_PATH)
target_link_libraries(q4_oracle PRIVATE ${Q4O_UTIL})
target_link_libraries(q4_oracle PRIVATE ${Q4O_ANY})
target_link_libraries(q4_oracle PRIVATE ${Q4O_MINE})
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
include(cmake/maya-core.cmake)
"""

_FX_ROOT_CMAKE_BAD = """\
add_compile_options(-include ${CMAKE_SOURCE_DIR}/include/maya/hip_compat/cuda_runtime.h)
include_directories(include)"""

_FX_CLEAN_CPP = """\
// Project Maya - qwen4moe (self-test fixture: allowed includes; seven lines shared with legacy code)
#include "q4_ok.h"
#include "gpu/q4_gpu.h"
#include "ggml.h"
#include "q4_tables.inc"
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
#include "../third_party/ggml/ggml-common.h"
#include "ggml-common.h"
#include "maya/core/graph.hpp"
#include "../../include/maya/hip_compat/cuda_runtime.h"
#include "ds4_peer_cuda_compat.cuh"
#include <core/graph.hpp>
#include "../src/core/legacy_attn.cpp"
#include Q4_HEADER
#include "../../../outside.h"
#if __has_include(<maya/core/graph.hpp>)
#endif
// #include "maya/core/commented_out.hpp"
%:include "maya/core/digraph.hpp"
#inc\\
lude "../src/core/legacy_attn.cpp"
??=include <core/graph.hpp>
#embed "../src/core/legacy_attn.cpp"
#if __has_embed("../include/maya/core/graph.hpp")
#endif
#import "maya/core/graph.hpp"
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

_FX_RENAMED_CPP = """\
// Project Maya - qwen4moe (self-test fixture: the legacy function with every identifier renamed)
static float q4_attn_dot(const float * qa, const float * kb, int len) {
    float sum = 0.0f;
    for (int j = 0; j < len; ++j) {
        sum += qa[j] * kb[j];
    }
    float f = 1.0f / std::sqrt((float) len);
    sum *= f;
    if (sum > 30.0f) {
        sum = 30.0f;
    } else {
        sum = sum * 0.5f + 0.25f;
    }
    int slot = (int) (sum * 4.0f);
    slot = slot < 0 ? 0 : slot;
    return sum + (float) slot * 0.001f;
}
"""

_FX_BAD_LOADS = """\
# Project Maya - qwen4moe (self-test fixture: legacy code loaded by file path)
import importlib.util
import runpy
from importlib.machinery import SourceFileLoader
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("srv", HERE.parent.parent / "serve" / "server.py")
runpy.run_path(str(HERE / ".." / "legacy_tool.py"))
SourceFileLoader("srv2", "serve/server.py").load_module()
exec(open("serve/server.py").read())
runpy.run_module("serve.server")
where = Path.home()
spec2 = importlib.util.spec_from_file_location("x", where)
"""

_FX_INTEGRATION_TEST = """\
# Project Maya - qwen4moe (self-test fixture: an integration test of Maya's shared server)
import unittest

from serve import server


class ServeTest(unittest.TestCase):
    def test_serve(self):
        self.assertEqual(server.serve(), 0)
"""


def _section(text, first, last):
    """The lines of text from the one holding first to the one holding last."""
    lines = text.split("\n")
    a = next(k for k, ln in enumerate(lines) if first in ln)
    b = next(k for k, ln in enumerate(lines) if last in ln and k >= a)
    return "\n".join(lines[a:b + 1]) + "\n"


def _fixture(words, dirty):
    """{path: content} of a small repository; dirty adds one or more violations of every rule."""
    w, cap = words[0].lower(), words[0].capitalize()
    f = {
        "CMakeLists.txt": _FX_ROOT_CMAKE.replace("@BAD@\n", (_FX_ROOT_CMAKE_BAD + "\n") if dirty else ""),
        "cmake/hip_backend.cmake": "add_library(maya_hip_runtime INTERFACE)\n"
                                   "target_compile_options(maya_hip_runtime INTERFACE -include "
                                   "${CMAKE_SOURCE_DIR}/include/maya/hip_compat/cuda_runtime.h)\n"
                                   "function(legacy_add_kernel tgt)\n"
                                   "  target_link_libraries(${tgt} PRIVATE maya_kernels)\n"
                                   "endfunction()\n",
        "cmake/maya-core.cmake": _FX_ENGINE_CMAKE + (_FX_ENGINE_CMAKE_BAD if dirty else ""),
        "include/maya/core/graph.hpp": "#pragma once\nnamespace maya { struct graph; }\n",
        "include/maya/hip_compat/cuda_runtime.h": "#pragma once\n",
        "include/maya/sycl_compat/glm/nvtx3/nvToolsExt.h": "#pragma once\n",
        "src/core/legacy_attn.cpp": _FX_LEGACY_CPP,
        "src/ds4/ds4_peer_cuda_compat.cuh": "#pragma once\n",
        "tests/legacy_rows_test.cu": _FX_LEGACY_CU,
        "bench/micro/rows.cu": _FX_LEGACY_BENCH,
        "run_legacy.sh": _FX_LEGACY_SH,
        "third_party/ggml/ggml-common.h": "#pragma once\ntypedef struct { unsigned short d; } block_fx;\n",
        "ref/upstream-llama.cpp/ggml.h": "#pragma once\n",
        "ref/llama.cpp-qwen4/src/models/qwen4exp.cpp": _FX_REF_CPP,
        "ref/llama.cpp-qwen4/pr-fixture.diff": _FX_REF_DIFF,
        "ref/llama.cpp-qwen4/models/templates/Qwen4-35B-A3B.jinja": _FX_TEMPLATE,
        "serve/__init__.py": "",
        "serve/server.py": _FX_LEGACY_SERVER,
        "tools/legacy_tool.py": "def legacy():\n    return 1\n",
        "tools/gguf_reader.py": "def read():\n    return None\n",
        f"tools/{w}/pack.py": _FX_LEGACY_PY,
        # the engine
        "maya-core/q4_ok.h": "#pragma once\nint q4_ok();\n",
        "maya-core/gpu/q4_gpu.h": "#pragma once\n",
        "maya-core/q4_ok.cpp": _FX_CLEAN_CPP,
        "maya-core/q4_tables.inc": "// Project Maya - qwen4moe\nstatic const int q4_table[2] = { 1, 2 };\n",
        "maya-core/q4_cfg.h.in": "// Project Maya - qwen4moe\n#pragma once\n#define Q4_VERSION \"@Q4_VERSION@\"\n",
        "maya-core/q4_main.cpp": "int main() { return 0; }\n",
        "maya-core/ref_waived.cpp": "// q4-guard: allow-ref the gate formula, kept line for line on purpose\n"
                                       + _FX_REF_CPP,
        "tests/maya-core/CMakeLists.txt": "cmake_minimum_required(VERSION 3.21)\nproject(q4_fixture CXX)\n"
                                         "include(\"${CMAKE_CURRENT_LIST_DIR}/../../cmake/maya-core.cmake\")\n",
        "tests/maya-core/q4o.h": "// Project Maya - qwen4moe\n#pragma once\n",
        "tests/maya-core/test_ok.cpp": "#include \"q4_ok.h\"\nint main() { return q4_ok(); }\n",
        "tests/maya-core/test_tool.py": "import subprocess\nimport unittest\nimport q4gguf\n",
        "tools/qwen4/q4gguf.py": "import struct\nimport numpy as np\nimport regex\n",
        "tools/qwen4/make_tiny.py": "from __future__ import annotations\nimport argparse\nimport importlib\n"
                                    "import q4gguf\nfrom . import q4gguf as g2\nfrom tools.qwen4 import q4gguf as g3\n"
                                    "from serve import qwen4_other\nmod = importlib.import_module(\"json\")\n",
        "tools/qwen4/loader_ok.py": "# Project Maya - qwen4moe (self-test fixture: a clean-set module loaded by path)\n"
                                    "import importlib.util\nfrom pathlib import Path\n\n"
                                    "HERE = Path(__file__).resolve().parent\n"
                                    "spec = importlib.util.spec_from_file_location(\"q4gguf\", HERE / \"q4gguf.py\")\n",
        "tools/qwen4/oracle/CMakeLists.txt": _FX_ORACLE_CMAKE + (_FX_ORACLE_CMAKE_BAD if dirty else ""),
        "tools/qwen4/oracle/q4_oracle.cpp": "// Project Maya - qwen4moe\n#include \"llama.h\"\n#include \"q4o.h\"\n"
                                            "int main() { return 0; }\n",
        "serve/qwen4_tokenizer.py": "import json\nimport re\nimport numpy as np\nfrom jinja2 import Environment\n"
                                    "from . import qwen4_other\nimport qwen4_other as other2\n",
        "serve/qwen4_other.py": "import os\n",
        "serve/test_qwen4moe_e.py": _FX_INTEGRATION_TEST,
        "docs/QWEN4MOE_NOTES.md": "# notes\n",
    }
    if dirty:
        f.update({
            "maya-core/bad_includes.cpp": _FX_BAD_INCLUDES,
            "maya-core/q4_f_body": "// Project Maya - qwen4moe (no extension)\n#include \"maya/core/graph.hpp\"\n",
            "maya-core/q4_g.cpp.in": "// Project Maya - qwen4moe\n#include \"../src/core/legacy_attn.cpp\"\n",
            "maya-core/q4_inc.cpp": "// Project Maya - qwen4moe\n#include \"q4_rows.txt\"\n",
            "maya-core/q4_rows.txt": "#include <core/graph.hpp>\n",
            "maya-core/copied.cpp": _FX_COPIED_CPP,
            "maya-core/renamed.cpp": _FX_RENAMED_CPP,
            "maya-core/rows_copy.cu": "// Project Maya - qwen4moe\n"
                                         + _section(_FX_LEGACY_CU, "int row", "y[row]") + "}\n",
            "maya-core/bench_copy.cpp": "// Project Maya - qwen4moe\n"
                                           + _section(_FX_LEGACY_BENCH, "static double", "return gbps") + "}\n",
            "tools/qwen4/run_copy.sh": "# Project Maya - qwen4moe\n" + _section(_FX_LEGACY_SH, "set -euo", "stopped"),
            "maya-core/ref_copy.cpp": "// Project Maya - qwen4moe (self-test fixture)\n" + _FX_REF_CPP,
            "tools/qwen4/bad_imports.py": "import gguf\nfrom serve import server\nimport gguf_reader\n"
                                          "from .. import legacy_tool\nimport importlib\n"
                                          "importlib.import_module(\"torch\")\n",
            "tools/qwen4/bad_loads.py": _FX_BAD_LOADS,
            "tools/qwen4moe_detect.py": "# Project Maya - qwen4moe\nfrom serve import server\n",
            "serve/test_qwen4moe_e.py": _FX_INTEGRATION_TEST + "\n\n"
                                        + _section(_FX_LEGACY_SERVER, "def legacy_route", "return (head, args)"),
            "tools/qwen4/pack_copy.py": "# Project Maya - qwen4moe (self-test fixture)\n"
                                        + _FX_LEGACY_PY.replace("rows, scale):", "rows, scale):  # pasted")
                                        .replace("    header = bytes([check, len(out) & 0xFF])\n", "")
                                        .replace("header + bytes(out)", "bytes(out)"),
            "tools/qwen4/diff_copy.py": "".join(ln[1:] + "\n" for ln in _FX_REF_DIFF.splitlines()
                                                if ln.startswith("+") and not ln.startswith("+++")),
            "tools/qwen4/chat_template.jinja": _FX_TEMPLATE,
            "tools/qwen4/other_template.jinja": _FX_TEMPLATE,
            "tests/maya-core/notes.txt": f"first line\nsee the {cap} notes\n",
            "tests/maya-core/notes2.txt": f"{words[1].upper()} wrote this\n",
            f"tests/maya-core/{w}_names.txt": "nothing\n",
            "docs/QWEN4MOE_NOTES.md": f"# notes\n\nas {words[1]} said\n",
        })
    return f


def _write_tree(root, files):
    for rel, content in files.items():
        p = os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)


def _line_of(files, rel, marker, nth=1):
    seen = 0
    for no, line in enumerate(files[rel].split("\n"), 1):
        if marker in line:
            seen += 1
            if seen == nth:
                return no
    raise KeyError(f"{rel}: {marker}")


def _expected_dirty(files, words):
    """[(rule, path, line, what)] that the dirty tree must report, and nothing else."""
    w = words[0].lower()
    expect = []
    bi = "maya-core/bad_includes.cpp"
    for marker, nth in (("third_party/ggml", 1), ('"ggml-common.h"', 1),
                        ('"maya/core/graph.hpp"', 1), ("hip_compat/cuda_runtime.h", 1), ("ds4_peer_cuda_compat", 1),
                        ("<core/graph.hpp>", 1), ("legacy_attn.cpp", 1), ("Q4_HEADER", 1), ("outside.h", 1),
                        ("__has_include", 1), ("%:include", 1), ("#inc\\", 1), ("??=include", 1), ("#embed", 1),
                        ("__has_embed", 1), ("#import", 1)):
        expect.append(("R1", bi, _line_of(files, bi, marker, nth), marker))
    expect.append(("R1", "maya-core/q4_f_body", 2, "an include in a file without an extension"))
    expect.append(("R1", "maya-core/q4_g.cpp.in", 2, "an include in a .cpp.in template"))
    expect.append(("R1", "maya-core/q4_rows.txt", 1, "an include in a .txt file that C code includes"))
    cm = "cmake/maya-core.cmake"
    for marker in ("third_party/ggml", "maya_kernels)", "maya_hip_runtime", "PRIVATE legacy_util)", "hipblaslt)", "-include compat.h",
                   "/FIcompat.h", "${CMAKE_SOURCE_DIR}/include", "src/core/legacy_attn.cpp)", "include(hip_backend)",
                   "ALIAS maya_kernels", "target_sources(q4_core PRIVATE $<TARGET_OBJECTS",
                   "add_executable(q4_objs $<TARGET_OBJECTS", "$<TARGET_PROPERTY:legacy_util", "$<LINK_LIBRARY",
                   "set(_maya_kernel_dir", "configure_file(\"${_q4_root}/src/core", "file(COPY",
                   "q4_gen.cpp COMMAND", "COMMAND legacy_util", "cmake_language(CALL", "legacy_add_kernel(",
                   "${Q4_HIPBLAS}"):
        expect.append(("R2", cm, _line_of(files, cm, marker), marker))
    oc = "tools/qwen4/oracle/CMakeLists.txt"
    for marker in ("${Q4O_UTIL})", "${Q4O_ANY})", "${Q4O_MINE})"):
        expect.append(("R2", oc, _line_of(files, oc, marker), "oracle " + marker))
    for marker in ("add_compile_options(-include", "include_directories(include)"):
        expect.append(("R2", "CMakeLists.txt", _line_of(files, "CMakeLists.txt", marker), "inherited " + marker))
    bp = "tools/qwen4/bad_imports.py"
    for marker in ("import gguf", "serve import server", "gguf_reader", "legacy_tool", "\"torch\""):
        expect.append(("R3", bp, _line_of(files, bp, marker), marker))
    bl = "tools/qwen4/bad_loads.py"
    for marker in ("\"srv\"", "run_path", "SourceFileLoader(\"srv2\"", "exec(", "run_module", "\"x\", where"):
        expect.append(("R3", bl, _line_of(files, bl, marker), marker))
    expect.append(("R3", "tools/qwen4moe_detect.py", 2, "a clean-set tool outside the engine tree imports serve"))
    for path, marker, what in (("maya-core/copied.cpp", "legacy_score", "pasted C++"),
                               ("maya-core/renamed.cpp", "q4_attn_dot", "renamed C++"),
                               ("maya-core/rows_copy.cu", "int row", "from a legacy test under tests/"),
                               ("maya-core/bench_copy.cpp", "static double", "from a benchmark under bench/"),
                               ("tools/qwen4/run_copy.sh", "set -euo", "from a root script"),
                               ("serve/test_qwen4moe_e.py", "def legacy_route", "into an integration test"),
                               ("tools/qwen4/pack_copy.py", "def legacy_pack", "pasted Python")):
        expect.append(("R4", path, _line_of(files, path, marker), what))
    expect.append(("R5", "maya-core/ref_copy.cpp", _line_of(files, "maya-core/ref_copy.cpp", "build_gate"),
                   "pasted reference"))
    expect.append(("R5", "tools/qwen4/diff_copy.py", 1, "pasted from the PR diff"))
    expect.append(("R5", "tools/qwen4/chat_template.jinja", 0, "the old template path has no exemption"))
    expect.append(("R5", "tools/qwen4/other_template.jinja", 0, "an unlisted verbatim copy"))
    expect.append(("R6", "tests/maya-core/notes.txt", 2, "the first word in content"))
    expect.append(("R6", "tests/maya-core/notes2.txt", 1, "the second word in content"))
    expect.append(("R6", f"tests/maya-core/{w}_names.txt", 0, "a word in a path"))
    expect.append(("R6", "docs/QWEN4MOE_NOTES.md", 3, "a word in an engine document"))
    return expect


def self_test():
    results = []
    t0 = time.monotonic()

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    words = forbidden_words()
    with open(os.path.abspath(__file__), "rb") as fh:
        own = fh.read().lower()
    check("the guard's own source spells no forbidden word",
          len(words) == 3 and all(w.encode() not in own for w in words))

    tmp = tempfile.mkdtemp(prefix="q4guard-")
    try:
        # 1. a clean tree passes, with its R5 waiver honoured
        clean_files = _fixture(words, dirty=False)
        clean = os.path.join(tmp, "clean")
        _write_tree(clean, clean_files)
        rep = run_guard(clean, fixture=True)
        check("clean tree: no violations", rep.ok, "; ".join(f"{f.location()} {f.rule} {f.message}"
                                                             for f in rep.violations)[:3000])
        check("clean tree: the allow-ref waiver turns R5 into a waived finding",
              [f.path for f in rep.waived] == ["maya-core/ref_waived.cpp"], str([f.path for f in rep.waived]))
        check("clean tree: the inherited-settings check ran (fixture CMakeLists.txt includes the engine)",
              rep.info.get("engine_hook") == "CMakeLists.txt:" + str(_line_of(clean_files, "CMakeLists.txt",
                                                                              "maya-core.cmake")))
        check("clean tree: no third-party headers or directories are allowed",
              not ALLOWED_THIRD_PARTY_HEADERS and not ALLOWED_THIRD_PARTY_DIRS)
        check("clean tree: the integration test's import of serve.server is listed, not a violation",
              list(rep.info.get("integration_imports", {})) == ["serve/test_qwen4moe_e.py"],
              str(rep.info.get("integration_imports")))
        check("clean tree: the plan's clean set is scanned (serve/test_qwen4*.py, tools/qwen4/oracle, documents)",
              rep.scanned.get("serve/test_qwen4*.py") == 1 and rep.scanned.get("documents (R6)") == 1 and
              rep.scanned.get("tools/qwen4/**", 0) >= 5, str(rep.scanned))

        # 2. a dirty tree: every rule fires where expected, and nowhere else
        dirty_files = _fixture(words, dirty=True)
        dirty = os.path.join(tmp, "dirty")
        _write_tree(dirty, dirty_files)
        symlink = True
        try:
            os.symlink(os.path.join("..", "..", "include", "maya", "core", "graph.hpp"),
                       os.path.join(dirty, "maya-core", "linked.hpp"))
        except (OSError, NotImplementedError):
            symlink = False
        rep = run_guard(dirty, fixture=True)
        found = {(f.rule, f.path, f.line) for f in rep.violations}
        expect = _expected_dirty(dirty_files, words)
        if symlink:
            expect.append(("R1", "maya-core/linked.hpp", 0, "a symlink to a Maya header"))
        for rule, path, line, what in expect:
            check(f"dirty tree: {rule} fires at {path}:{line} ({what})", (rule, path, line) in found)
        check("dirty tree: each live comparison rule fires", {f.rule for f in rep.violations} == set(RULES[:6]),
              str(sorted({f.rule for f in rep.violations})))
        expected_keys = {(r, p, ln) for r, p, ln, _ in expect}
        extra = [f for f in rep.violations if (f.rule, f.path, f.line) not in expected_keys]
        check("dirty tree: no unexpected findings", not extra,
              "; ".join(f"{f.location()} {f.rule} {f.message}" for f in extra)[:3000])
        bi = "maya-core/bad_includes.cpp"
        check("dirty tree: the commented-out include is ignored",
              ("R1", bi, _line_of(dirty_files, bi, "commented_out")) not in found)
        renamed = [f for f in rep.violations if f.path == "maya-core/renamed.cpp"]
        check("dirty tree: the renamed copy is reported as one", len(renamed) == 1 and
              "consistently renamed" in renamed[0].message, "; ".join(f.message for f in renamed))
        r4_masked = [f for f in rep.violations if f.path == "tools/qwen4/pack_copy.py"]
        check("dirty tree: R4 names the legacy file, masked",
              r4_masked and "<masked>/pack.py" in mask(r4_masked[0].message))
        text = report_text(rep, verbose=True)
        blob = mask(json.dumps(report_dict(rep)))
        check("output never spells a forbidden word", all(x not in text.lower() and x not in blob.lower()
                                                          for x in words))

        # 3. the command line: exit status and JSON
        # The self-test uses its own synthetic sources. Only production scans
        # need the separate, pinned corpus. No CLI option enables fixture mode.
        cli = [sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv.pop(1)); "
               "import check_clean; sys.exit(check_clean.main(fixture=True))", os.path.dirname(os.path.abspath(__file__))]
        smoke = os.path.join(tmp, "cli")
        real_apache_path = os.path.join(DEFAULT_ROOT, ENGINE_LICENSE)
        with open(real_apache_path, "r", encoding="utf-8") as afh:
            real_apache_text = afh.read()
        files = {p: real_apache_text for p in ENGINE_LICENSE_COPIES}
        files["LICENSE"] = "MIT License\n"
        files["NOTICE"] = "MayaEngine (maya-core)\nCopyright 2026 Peasant Smith / Project Maya\n"
        files["TRADEMARKS.md"] = "# MayaEngine Trademark Policy\n"
        _write_tree(smoke, files)
        r = subprocess.run(cli + ["--root", smoke], capture_output=True, text=True)
        check("command line: clean tree exits 0", r.returncode == 0, r.stdout[-500:] + r.stderr[-500:])
        _write_tree(smoke, {"maya-core/core.cpp": 'const char * name = "testmodel";\n',
                            "models/testmodel/src/bad.cpp": '#include "../../../maya-core/core.cpp"\n'})
        r = subprocess.run(cli + ["--root", smoke, "--json"], capture_output=True, text=True)
        try:
            doc = json.loads(r.stdout)
        except ValueError:
            doc = {}
        check("command line: dirty tree exits 1 with a JSON report", r.returncode == 1 and doc.get("ok") is False
              and all(doc.get("counts", {}).get(rule) for rule in ("R7", "R8", "L1")), f"exit {r.returncode}")
        r = subprocess.run(cli + ["--root", os.path.join(tmp, "missing")], capture_output=True, text=True)
        check("command line: a missing --root exits 2", r.returncode == 2)
        r = subprocess.run(cli + ["--root", clean, "--base", "main"], capture_output=True, text=True)
        check("command line: --base outside a git checkout exits 2", r.returncode == 2, r.stderr[-300:])

        # 3b. the licence (L1): Apache-2.0 on engine/models + NOTICE + TRADEMARKS.md (no COMMERCIAL.md), MIT on root/app/SDK/packaging
        lic_text = ("                                 Apache License\n"
                    "                           Version 2.0, January 2004\n"
                    "                        http://www.apache.org/licenses/\n")
        lic_files = dict(clean_files)
        for rel in ENGINE_LICENSE_COPIES:
            lic_files[rel] = lic_text
        lic_files["LICENSE"] = "MIT License\n\nPermission is hereby granted, free of charge.\n"
        lic_files["NOTICE"] = "MayaEngine (maya-core)\nCopyright 2026 Peasant Smith / Project Maya\n"
        lic_files["TRADEMARKS.md"] = "# MayaEngine and Project Maya Trademark Policy\n"
        lic_files["docs/maya-core/NOTES.md"] = "# notes\n"
        # (a data file and a document in the engine paths: they carry no comment header, and are not listed)
        lic_files["tests/maya-core/vision/.gitattributes"] = "*.rgb -text\n"
        lic_files["tests/maya-core/vision/nonsquare.rgb"] = "0 0 0\n"
        good = os.path.join(tmp, "licence-ok")
        _write_tree(good, lic_files)
        rep = run_guard(good, fixture=True)
        check("licence: the four Apache-2.0 copies, MIT root LICENSE, NOTICE, TRADEMARKS.md pass in report mode", rep.ok,
              "; ".join(f"{f.location()} {f.rule} {f.message}" for f in rep.violations)[:2000])
        check("licence: the four copies are one text",
              sorted(rep.info.get("licence", {}).get("copies", [])) == sorted(ENGINE_LICENSE_COPIES[1:]),
              str(rep.info.get("licence"))[:1000])
        no_head = rep.info.get("licence", {}).get("missing_headers", [])
        check("licence: the engine-path files without the SPDX header are listed, and only those",
              "maya-core/q4_ok.cpp" in no_head and all(in_engine_licence_paths(p) for p in no_head),
              str(no_head)[:1000])
        check("licence: a data file and a document in the engine paths are not listed (no header belongs in them)",
              "tests/maya-core/vision/.gitattributes" not in no_head and
              "tests/maya-core/vision/nonsquare.rgb" not in no_head, str(no_head)[:1000])
        check("licence: the report prints that list and does not fail on it",
              "note: licence: maya-core/q4_ok.cpp" in report_text(rep) and "report only" in report_text(rep))
        rep = run_guard(good, fixture=True, licence_enforce=True)
        check("licence: --licence-enforce fails on every file it listed", not rep.ok and
              {f.rule for f in rep.violations} == {LICENSE_RULE} and
              len(rep.violations) == len(no_head), f"{len(rep.violations)} finding(s) / {len(no_head)} listed")
        headed = dict(lic_files)
        headed["maya-core/q4_ok.cpp"] = "// " + ENGINE_SPDX + "\n" + clean_files["maya-core/q4_ok.cpp"]
        headed_dir = os.path.join(tmp, "licence-headed")
        _write_tree(headed_dir, headed)
        rep = run_guard(headed_dir, fixture=True, licence_enforce=True)
        check("licence: a file that carries the header is not listed",
              "maya-core/q4_ok.cpp" not in rep.info.get("licence", {}).get("missing_headers", []))
        bad_files = dict(lic_files)
        bad_files["tests/maya-core/LICENSE"] = "another licence\n"
        bad_files["src/core/licence_note.cpp"] = "// " + ENGINE_SPDX + "\nint note;\n"
        bad_files["maya-core/stale_attr.cpp"] = "// " + LEGACY_ATTR_SPDX + "\nint stale;\n"
        bad_files["maya_app/missing_mit.py"] = "x = 1\n"
        bad_files["LICENSE"] = "Apache License\n\nVersion 2.0.\n"
        bad_files["COMMERCIAL.md"] = "# Commercial\n"
        del bad_files["NOTICE"]
        del bad_files["TRADEMARKS.md"]
        bad_dir = os.path.join(tmp, "licence-bad")
        _write_tree(bad_dir, bad_files)
        rep = run_guard(bad_dir, fixture=True)
        found = {(f.rule, f.path) for f in rep.violations}
        check("licence: a copy that differs fails (tests/maya-core/LICENSE)",
              (LICENSE_RULE, "tests/maya-core/LICENSE") in found, str(sorted(found)))
        check("licence: the engine's header outside the engine paths fails (src/core/licence_note.cpp)",
              (LICENSE_RULE, "src/core/licence_note.cpp") in found, str(sorted(found)))
        check("licence: stale Attribution header inside maya-core fails",
              (LICENSE_RULE, "maya-core/stale_attr.cpp") in found, str(sorted(found)))
        check("licence: missing MIT header in maya_app fails",
              (LICENSE_RULE, "maya_app/missing_mit.py") in found, str(sorted(found)))
        check("licence: a root LICENSE that is no longer MIT fails", (LICENSE_RULE, "LICENSE") in found,
              str(sorted(found)))
        check("licence: missing NOTICE fails", (LICENSE_RULE, "NOTICE") in found, str(sorted(found)))
        check("licence: missing TRADEMARKS.md fails", (LICENSE_RULE, "TRADEMARKS.md") in found, str(sorted(found)))
        check("licence: COMMERCIAL.md in root fails", (LICENSE_RULE, "COMMERCIAL.md") in found, str(sorted(found)))
        check("licence: a tree without maya-core/LICENSE skips L1 (with a note)",
              run_guard(clean, fixture=True).info.get("licence", {}).get("skipped") is True)

        # 3c. sibling engine derived from qwen4moe: stays in R4 corpus; ONLY exact/renamed 8-line
        #     digests pinned per exact (clean, sibling) pair in SIBLING_PROVENANCE_FILE are recognized as shared.
        #     Novel sibling code, wrong-file copies, renamed copies of exact-only code, transitive legacy copies,
        #     compat headers, manifest tampering, and R1/R2/R3/L1 remain strictly enforced.
        sib_shared_cpp = (
            "// Project Maya - qwen4moe (self-test fixture: shared engine helper)\n"
            "static int q4_ring_step(int pos, int cap, int stride, int bias) {\n"
            "    int next = pos + stride;\n"
            "    if (next >= cap) {\n"
            "        next -= cap;\n"
            "    }\n"
            "    int folded = next ^ bias;\n"
            "    if (folded < 0) {\n"
            "        folded = -folded;\n"
            "    }\n"
            "    return folded % (cap > 0 ? cap : 1);\n"
            "}\n"
        )
        sib_novel_cpp = (
            "static float nc_novel_kernel(const float * src, float gain, int count, int phase) {\n"
            "    float total = 0.25f;\n"
            "    for (int k = 0; k < count; ++k) {\n"
            "        float term = src[k] * gain + (float) ((k + phase) & 7);\n"
            "        if (term > 4.0f) {\n"
            "            term = term * 0.5f + 2.0f;\n"
            "        }\n"
            "        total += term * 0.125f;\n"
            "    }\n"
            "    return total - (float) phase * 0.01f;\n"
            "}\n"
        )
        sib_future_cpp = (
            "static int nc_future_route(int head, int layer, int mask, int limit) {\n"
            "    int key = (head * 29 + layer * 13) ^ mask;\n"
            "    if (key < 0) {\n"
            "        key = -key;\n"
            "    }\n"
            "    int bucket = key % (limit > 1 ? limit : 2);\n"
            "    if ((bucket & 1) != 0) {\n"
            "        bucket = (bucket + 3) % (limit > 1 ? limit : 2);\n"
            "    }\n"
            "    return bucket + head;\n"
            "}\n"
        )
        sib_shared_py = (
            "def pack_frame_hdr(width, height, start, tag):\n"
            "    rows = (height + 13) // 14\n"
            "    cols = (width + 13) // 14\n"
            "    span = rows * cols\n"
            "    if span <= 0:\n"
            "        raise ValueError('empty frame')\n"
            "    hdr = [tag, start, width, height, span]\n"
            "    chk = (width * 31 + height * 17 + start) & 0xFFFF\n"
            "    hdr.append(chk)\n"
            "    return tuple(hdr)\n"
        )
        sib_compat_h = (
            "#pragma once\n"
            "static inline int nc_compat_warp(int lane, int mask, int width) {\n"
            "    int active = lane & (width - 1);\n"
            "    int partner = active ^ mask;\n"
            "    int shifted = (partner + 3) * 7;\n"
            "    if (shifted > 64) {\n"
            "        shifted -= 64;\n"
            "    }\n"
            "    int out = shifted ^ (lane >> 2);\n"
            "    return out + width;\n"
            "}\n"
        )
        sib_ring_exact, sib_ring_renamed = _build_window_digests(sib_shared_cpp, "c")
        sib_py_exact, _ = _build_window_digests("# Project Maya - qwen4moe\n" + sib_shared_py, "py")
        sib_manifest = json.dumps({
            "format": 1,
            "anchor_commit": "223fb900e78bd4bca0eb41e987428686c353c1ce",
            "window": WINDOW,
            "pairs": [
                {
                    "clean": "maya-core/q4_ring.cpp",
                    "sibling": "src/nemochonk/nc_ring.cpp",
                    "exact": sorted(sib_ring_exact),
                    "renamed": sorted(sib_ring_renamed),
                },
                {
                    "clean": "maya-core/q4_ring.cpp",
                    "sibling": "tests/nemochonk/test_ring.cpp",
                    "exact": sorted(sib_ring_exact),
                    "renamed": [],
                },
                {
                    "clean": "serve/qwen4_vision.py",
                    "sibling": "serve/nemochonk_vision.py",
                    "exact": sorted(sib_py_exact),
                    "renamed": [],
                },
            ],
        }, indent=2) + "\n"
        sib_lic_q4 = ("                                 Apache License\n"
                      "                           Version 2.0, January 2004\n"
                      "                        http://www.apache.org/licenses/\n")
        sib_ok = dict(clean_files)
        for rel in ENGINE_LICENSE_COPIES:
            sib_ok[rel] = sib_lic_q4
        sib_ok["LICENSE"] = "MIT License\n\nPermission is hereby granted, free of charge.\n"
        sib_ok["NOTICE"] = "MayaEngine (maya-core)\nCopyright 2026 Peasant Smith / Project Maya\n"
        sib_ok["TRADEMARKS.md"] = "# MayaEngine and Project Maya Trademark Policy\n"
        sib_ok[SIBLING_PROVENANCE_FILE] = sib_manifest
        sib_ok["maya-core/q4_ring.cpp"] = sib_shared_cpp
        sib_ok["serve/qwen4_vision.py"] = "# Project Maya - qwen4moe\n" + sib_shared_py
        sib_ok["tools/qwen4/make_tiny_gguf.py"] = "# Project Maya - qwen4moe\nSEED = 1\n"
        sib_ok["tools/qwen4/vision/make_tiny_hf.py"] = (
            "# Project Maya - qwen4moe\nfrom tools.qwen4 import make_tiny_gguf as T\n"
        )
        sib_ok["src/nemochonk/nc_ring.h"] = "#pragma once\nint nc_ring_step(int a, int b, int c, int d);\n"
        sib_ok["src/nemochonk/nc_ring.cpp"] = sib_shared_cpp.replace("q4_ring_step", "nc_ring_step") + "\n" + sib_novel_cpp
        sib_ok["src/nemochonk/nc_future.cpp"] = sib_future_cpp
        sib_ok["tests/nemochonk/test_ring.cpp"] = sib_shared_cpp
        sib_ok["serve/nemochonk_vision.py"] = "# Project Maya - nemochonk\n" + sib_shared_py
        sib_ok["tools/nemochonk/make_tiny_gguf.py"] = "# Project Maya - nemochonk\nSEED = 2\n"
        sib_ok["include/maya/sycl_compat/nemochonk/maya_nc_sycl.h"] = sib_compat_h
        sib_ok["CMakeLists.txt"] = sib_ok["CMakeLists.txt"].replace(
            "include(cmake/maya-core.cmake)",
            "add_library(nc_core STATIC src/nemochonk/nc_ring.cpp)\ninclude(cmake/maya-core.cmake)",
        )
        sib_ok_dir = os.path.join(tmp, "sibling-ok")
        _write_tree(sib_ok_dir, sib_ok)
        rep = run_guard(sib_ok_dir, fixture=True)
        check("sibling provenance: pinned shared windows pass R4 and package import passes R3",
              rep.ok and rep.stats.get("R4_verified_shared_exact_windows", 0) >= 2 and
              rep.stats.get("R4_verified_shared_renamed_windows", 0) >= 1,
              "; ".join(f"{f.location()} {f.rule} {f.message}" for f in rep.violations)[:2000])

        sib_bad = dict(sib_ok)
        sib_bad["maya-core/bad_nc_inc.cpp"] = '#include "../src/nemochonk/nc_ring.h"\n'
        sib_bad["cmake/maya-core.cmake"] += (
            "target_link_libraries(q4_core PRIVATE nc_core)\n"
            'target_sources(q4_core PRIVATE "${_q4_root}/src/nemochonk/nc_ring.cpp")\n'
        )
        sib_bad["tools/qwen4/vision/bad_bare.py"] = "import make_tiny_gguf\n"
        sib_bad["tools/qwen4/bad_nc_imp.py"] = ("from serve import nemochonk_vision\n"
                                                "from tools.nemochonk import make_tiny_gguf\n")
        # Novel non-shared Mistral copy inside the ALREADY-pinned file pair (adjacent to verified shared block!)
        sib_bad["maya-core/q4_ring.cpp"] = sib_shared_cpp + "\n" + sib_novel_cpp
        # Novel non-shared Mistral copy from a new/future Mistral file
        sib_bad["maya-core/copied_nc_future.cpp"] = "// Project Maya - qwen4moe\n" + sib_future_cpp
        # Wrong-file copy of verified shared code
        sib_bad["maya-core/q4_wrong_dest.cpp"] = sib_shared_cpp
        # Transitive legacy copy via src/nemochonk/
        sib_bad["src/nemochonk/nc_legacy_dup.cpp"] = _FX_LEGACY_CPP
        sib_bad["maya-core/copied_via_nc.cpp"] = _FX_COPIED_CPP
        # Compat header copy
        sib_bad["maya-core/copied_nc_compat.cpp"] = "// Project Maya - qwen4moe\n" + sib_compat_h
        # All built-in models require the same engine licence.
        sib_bad["models/nemochonk/src/module.cpp"] = "// " + LEGACY_ATTR_SPDX + "\n"
        sib_bad_dir = os.path.join(tmp, "sibling-bad")
        _write_tree(sib_bad_dir, sib_bad)
        rep = run_guard(sib_bad_dir, fixture=True)
        found = {(f.rule, f.path) for f in rep.violations}
        check("sibling provenance: R1 still forbids #include of src/nemochonk/",
              ("R1", "maya-core/bad_nc_inc.cpp") in found, str(sorted(found)))
        check("sibling provenance: R2 still forbids linking nc_core or compiling src/nemochonk/",
              sum(1 for f in rep.violations if f.rule == "R2" and f.path == "cmake/maya-core.cmake") >= 2,
              str(sorted(found)))
        check("sibling provenance: R3 still forbids bare import colliding with tools/nemochonk/make_tiny_gguf.py",
              ("R3", "tools/qwen4/vision/bad_bare.py") in found, str(sorted(found)))
        check("sibling provenance: R3 still forbids importing nemochonk modules",
              sum(1 for f in rep.violations if f.rule == "R3" and f.path == "tools/qwen4/bad_nc_imp.py") == 2,
              str(sorted(found)))
        check("sibling provenance: R4 catches novel non-shared Mistral code copied into pinned pair",
              ("R4", "maya-core/q4_ring.cpp") in found, str(sorted(found)))
        check("sibling provenance: R4 catches novel non-shared code from new/future src/nemochonk/ file",
              ("R4", "maya-core/copied_nc_future.cpp") in found, str(sorted(found)))
        check("sibling provenance: R4 catches verified shared code copied to a different clean file",
              ("R4", "maya-core/q4_wrong_dest.cpp") in found, str(sorted(found)))
        check("sibling provenance: R4 still catches legacy code copied through src/nemochonk/ (no transitive loophole)",
              ("R4", "maya-core/copied_via_nc.cpp") in found, str(sorted(found)))
        check("sibling provenance: R4 still checks include/maya/sycl_compat/nemochonk/ as legacy compat code",
              ("R4", "maya-core/copied_nc_compat.cpp") in found, str(sorted(found)))
        check("sibling provenance: L1 rejects retired attribution on built-in model modules",
              (LICENSE_RULE, "models/nemochonk/src/module.cpp") in found, str(sorted(found)))

        # Manifest tampering must fail R4 (wildcard or non-sibling path)
        sib_tamper = dict(sib_ok)
        sib_tamper[SIBLING_PROVENANCE_FILE] = json.dumps({
            "format": 1,
            "anchor_commit": "223fb900e78bd4bca0eb41e987428686c353c1ce",
            "window": WINDOW,
            "pairs": [
                {"clean": "maya-core/q4_ring.cpp", "sibling": "src/nemochonk/*", "exact": sorted(sib_ring_exact), "renamed": []},
                {"clean": "maya-core/q4_ring.cpp", "sibling": "src/core/legacy.cpp", "exact": sorted(sib_ring_exact), "renamed": []},
            ],
        }) + "\n"
        sib_tamper_dir = os.path.join(tmp, "sibling-tamper")
        _write_tree(sib_tamper_dir, sib_tamper)
        rep = run_guard(sib_tamper_dir, fixture=True)
        check("sibling provenance: tampered manifest (wildcard or non-sibling path) fails R4",
              sum(1 for f in rep.violations if f.rule == "R4" and f.path == SIBLING_PROVENANCE_FILE) >= 2,
              "; ".join(f"{f.location()} {f.rule} {f.message}" for f in rep.violations)[:1000])

        # 4. a tree without any engine file: nothing to scan, and it passes
        empty = os.path.join(tmp, "empty")
        _write_tree(empty, {"CMakeLists.txt": "project(x)\n", "src/core/a.cpp": "int a;\n"})
        rep = run_guard(empty, fixture=True)
        check("tree without engine files: passes with 'nothing to scan' for every pattern",
              rep.ok and sum(1 for n in rep.notes if n.endswith("nothing to scan")) == len(CLEAN_PATTERNS))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    width = max(len(n) for n, _, _ in results)
    for name, ok, detail in results:
        print(mask(f"self-test {'ok  ' if ok else 'FAIL'} {name.ljust(width)}" + ("" if ok or not detail
                                                                                else f"  [{detail}]")))
    failed = sum(1 for _, ok, _ in results if not ok)
    print(f"self-test: {len(results) - failed}/{len(results)} checks passed ({time.monotonic() - t0:.2f} s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
