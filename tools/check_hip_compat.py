# SPDX-License-Identifier: MIT
"""Check HIP-visible engine code for CUDA-only calls and invalid attribute order."""

from __future__ import annotations

import re
import sys
from pathlib import Path

NAME = re.compile(r"\b(cuda[A-Z]\w*|cublas[A-Z]\w*|CUBLAS_[A-Z0-9_]+|CUDA_R_\w+)\b")
# ROCm 7.2 / clang 21 expands __shared__ etc. to GNU __attribute__((shared)), and rejects a C++11
# attribute-specifier (alignas(...) or [[...]]) placed after it ("an attribute list cannot appear here").
# Put alignas(N) before __shared__ (accepted by clang 21, newer clang and nvcc).
BAD_ATTR_ORDER = re.compile(r"\b__(?:shared|constant|device|managed)__\s+(?:alignas\s*\(|\[\[)")
SOURCES = ("*.cu", "*.cuh", "*.cpp", "*.hpp", "*.h", "*.inc")
CUDA_ONLY_FILES = frozenset({
    "maya-core/gpu/q4g_p4.cu",                         # Pascal sm_6x CUDA-only unit (cmake/maya-core.cmake)
    "maya-core/gpu/q4g_sm120a.cu",                     # Blackwell sm_120a/sm_121a CUDA-only unit (cmake/maya-core.cmake)
    "tests/maya-core/gpu_real/q4_real_dec_multi.cu",   # CUDA-only multi-projection test (cmake/maya-core.cmake)
    "maya-core/gpu/q4g_sm120a.cuh",
})


def strip_comments_and_strings(text: str) -> str:
    """The source with comments and string/char literals blanked (newlines kept, so line numbers stay)."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("\n" * text.count("\n", i, j))
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(" ")
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def kind(cond: str) -> str:
    """'hip' when the condition holds only in the HIP build, 'cuda' when only in CUDA's, else 'other'."""
    c = "".join(cond.split())
    # A conjunction with a CUDA-only requirement cannot run on HIP. A disjunction
    # may still run, and the inverse of a compound condition is not CUDA-only.
    if "||" in c:
        return "other"
    parts = c.split("&&")
    if any(x in {"defined(Q4_GPU_CUDA)", "defined(Q4_TEST_PACKED_PF)",
                 "!defined(Q4_GPU_HIP)"} for x in parts):
        return "cuda"
    if c in ("defined(Q4_GPU_HIP)", "!defined(Q4_GPU_CUDA)"):
        return "hip"
    return "other"


def hip_lines(text: str):
    """Yield possible HIP lines, retaining both arms of unknown conditions."""
    stack = []
    for no, line in enumerate(text.splitlines(), 1):
        m = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", line)
        if m:
            d, rest = m.groups()
            if d in ("ifdef", "ifndef"):
                rest = ("!" if d == "ifndef" else "") + "defined(" + rest.strip() + ")"
            if d in ("if", "ifdef", "ifndef", "elif"):
                taken = stack.pop()[1] if d == "elif" and stack else False
                branch = kind(rest)
                stack.append((taken or branch == "cuda", taken or branch == "hip"))
            elif d == "else" and stack:
                stack[-1] = (stack[-1][1], True)
            elif d == "endif" and stack:
                stack.pop()
        elif not any(skip for skip, _ in stack):
            yield no, line


def source_lines(repo: Path):
    for top in ("maya-core", "models", "tests/maya-core"):
        for f in sorted((repo / top).rglob("*")):
            if not f.is_file() or "*" + f.suffix not in SOURCES:
                continue
            rel = f.relative_to(repo).as_posix()
            if rel in CUDA_ONLY_FILES:
                continue
            text = strip_comments_and_strings(f.read_text(encoding="utf-8", errors="replace"))
            for no, line in hip_lines(text):
                yield rel, no, line


def unmapped(repo: Path) -> list:
    return [(rel, no, name) for rel, no, line in source_lines(repo) for name in NAME.findall(line)]


def bad_attr_order(repo: Path) -> list:
    return [(rel, no, match.group()) for rel, no, line in source_lines(repo)
            if (match := BAD_ATTR_ORDER.search(line))]


def main() -> int:
    repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    bad = unmapped(repo)
    for f, no, name in bad:
        print(f"{f}:{no}: {name} is visible to HIP (use the portable API from q4_gpu.h)")
    bad_attr = bad_attr_order(repo)
    for f, no, snippet in bad_attr:
        print(f"{f}:{no}: '{snippet}' puts a C++11 attribute after a HIP qualifier "
              f"(clang 21 / ROCm 7.2 rejects this; put alignas(...) before __shared__)")
    if not bad and not bad_attr:
        print("hip_compat: no CUDA-only names visible to HIP and no __shared__ alignas(...) order issues found")
    return 1 if (bad or bad_attr) else 0


if __name__ == "__main__":
    sys.exit(main())
