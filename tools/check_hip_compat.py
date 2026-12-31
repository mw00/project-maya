"""tools/check_hip_compat.py - every CUDA runtime / cuBLAS name the AMD (HIP) build compiles must have a mapping in
include/maya/hip_compat/*.h.  The HIP build compiles the same CUDA-shaped sources with those headers forced in
(cmake/hip_backend.cmake), so a CUDA call added without its mapping breaks every AMD build - v1.0.21 did, with three
device queries from #44 (fixed in v1.0.22 by #52).  No ROCm or GPU is needed: it reads the sources.

    python tools/check_hip_compat.py [repo]      # exit 1 and the file:line of each unmapped name

Names inside CUDA-only code (#ifndef MAYA_USE_HIP, #if !defined(MAYA_USE_HIP), the #else of a MAYA_USE_HIP
block), comments and string literals are not counted.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

NAME = re.compile(r"\b(cuda[A-Z]\w*|cublas[A-Z]\w*|CUBLAS_[A-Z0-9_]+|CUDA_R_\w+)\b")
# ROCm 7.2 / clang 21 expands __shared__ etc. to GNU __attribute__((shared)), and rejects a C++11
# attribute-specifier (alignas(...) or [[...]]) placed after it ("an attribute list cannot appear here").
# Put alignas(N) before __shared__ (accepted by clang 21, newer clang, nvcc, and intel_src_pass.py).
BAD_ATTR_ORDER = re.compile(r"\b__(?:shared|constant|device|managed)__\s+(?:alignas\s*\(|\[\[)")
SOURCES = ("*.cu", "*.cuh", "*.cpp", "*.hpp", "*.h", "*.inc")
CUDA_ONLY_FILES = frozenset({
    "src/qwen4moe/gpu/q4g_p4.cu",                      # Pascal sm_6x CUDA-only unit (cmake/qwen4moe.cmake)
    "tests/qwen4moe/gpu_real/q4_real_dec_multi.cu",    # CUDA-only multi-projection test (cmake/qwen4moe.cmake)
    "src/ds4/ds4_fitq.cu",                             # FITQ CUDA IMMA sm_80+ kernels (CMakeLists.txt: CUDA-only)
    "tests/ds4_fitq_gpu_test.cu",                      # FITQ CUDA GPU kernel test (CMakeLists.txt: CUDA-only)
    "src/ds4/ds4_sm120a.cu",                           # Blackwell sm_120a/sm_121a CUDA-only kernels (CMakeLists.txt)
    "src/hy4/hy4_sm120a.cu",                           # Blackwell sm_120a/sm_121a CUDA-only kernels (CMakeLists.txt)
    "src/nemochonk/gpu/nc_sm120a.cu",                  # Blackwell sm_120a/sm_121a CUDA-only kernels (cmake/nemochonk.cmake)
    "tests/sycl_two_devices.cpp",                      # the Intel build's test of its two devices (CMakeLists.txt: SYCL-only)
})


def mapped_names(compat: Path) -> set:
    """What the compat headers define: #define NAME, and the inline functions/templates named like CUDA's."""
    out = set()
    for h in compat.glob("*.h"):
        text = h.read_text(encoding="utf-8", errors="replace")
        out |= set(re.findall(r"^\s*#\s*define\s+(\w+)", text, re.M))
        out |= {m for m in re.findall(r"\b(cuda\w+|cublas\w+)\s*\(", text) if f"{m}(" in text}
    return out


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
    c = cond.replace(" ", "")
    if "MAYA_USE_HIP" not in c or "||" in c:
        return "other"
    if "!defined(MAYA_USE_HIP)" in c or "!MAYA_USE_HIP" in c:
        return "cuda"
    return "hip"


def hip_lines(text: str):
    """(line number, code) for each line the HIP build compiles, as far as MAYA_USE_HIP decides."""
    stack = []          # per open #if: [kind of the condition, in its #else branch]
    for no, line in enumerate(text.split("\n"), 1):
        s = line.strip()
        m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", s)
        if m:
            d, rest = m.group(1), m.group(2)
            if d == "ifdef":
                stack.append(["hip" if rest.strip() == "MAYA_USE_HIP" else "other", False])
            elif d == "ifndef":
                stack.append(["cuda" if rest.strip() == "MAYA_USE_HIP" else "other", False])
            elif d == "if":
                stack.append([kind(rest), False])
            elif d == "elif" and stack:
                stack[-1] = ["other", False]        # (an #elif chain: counted as compiled)
            elif d == "else" and stack:
                stack[-1][1] = True
            elif d == "endif" and stack:
                stack.pop()
            continue
        skipped = any((k == "cuda" and not in_else) or (k == "hip" and in_else) for k, in_else in stack)
        if not skipped:
            yield no, line


def unmapped(repo: Path) -> list:
    """[(file, line, name)] for every name the HIP build compiles without a mapping."""
    compat = repo / "include" / "maya" / "hip_compat"
    have = mapped_names(compat)
    found = []
    for top in ("src", "include", "tests"):
        for pat in SOURCES:
            for f in sorted((repo / top).rglob(pat)):
                # (include/maya/sycl_compat is the Intel build's own layer, and CUDA_ONLY_FILES are CUDA-only
                #  targets: the HIP build never compiles any of them)
                if (compat in f.parents or compat.parent / "sycl_compat" in f.parents or
                        f.relative_to(repo).as_posix() in CUDA_ONLY_FILES):
                    continue
                text = strip_comments_and_strings(f.read_text(encoding="utf-8", errors="replace"))
                for no, line in hip_lines(text):
                    for name in NAME.findall(line):
                        if name not in have:
                            found.append((str(f.relative_to(repo)), no, name))
    return found


def bad_attr_order(repo: Path) -> list:
    """[(file, line, snippet)] for every HIP-compiled line putting alignas/[[...]] after __shared__ etc."""
    compat = repo / "include" / "maya" / "hip_compat"
    found = []
    for top in ("src", "include", "tests"):
        base = repo / top
        if not base.is_dir():
            continue
        for pat in SOURCES:
            for f in sorted(base.rglob(pat)):
                if (compat in f.parents or compat.parent / "sycl_compat" in f.parents or
                        f.relative_to(repo).as_posix() in CUDA_ONLY_FILES):
                    continue
                text = strip_comments_and_strings(f.read_text(encoding="utf-8", errors="replace"))
                for no, line in hip_lines(text):
                    m = BAD_ATTR_ORDER.search(line)
                    if m:
                        found.append((str(f.relative_to(repo)), no, m.group(0)))
    return found


def main() -> int:
    repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    bad = unmapped(repo)
    for f, no, name in bad:
        print(f"{f}:{no}: {name} has no mapping in include/maya/hip_compat/ (the AMD build will not compile)")
    bad_attr = bad_attr_order(repo)
    for f, no, snippet in bad_attr:
        print(f"{f}:{no}: '{snippet}' puts a C++11 attribute after a HIP qualifier "
              f"(clang 21 / ROCm 7.2 rejects this; put alignas(...) before __shared__)")
    if not bad and not bad_attr:
        print("hip_compat: every CUDA name is mapped and no __shared__ alignas(...) order issues found")
    return 1 if (bad or bad_attr) else 0


if __name__ == "__main__":
    sys.exit(main())
