#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/backend-table.md
# Project Maya - qwen4moe
#
# metal_flatten.py - one Metal Shading Language source from a .metal entry file and the headers it includes, for the
# Metal runtime compiler (MTLDevice newLibraryWithSource takes one string and resolves no #include "..."). Each quoted
# include is replaced by the included file's text wherever it is included, and a file's #pragma once becomes an include
# guard of its own (Q4M_FLAT_<n>): the preprocessor, which sees the #if blocks, keeps the first copy it reaches (a first
# include inside a host-only #if block must not hide the file from a later one). A file once inlined outside every #if
# block is not inlined again. Of the <...> includes,
# the Metal standard library's (<metal_*>) stay and the C and C++ standard library's are dropped: the shared headers
# include <cstdint> and the like for their host compilers, and the Metal standard library has the fixed-width types,
# size_t and the math the kernels use. Host-only code in a shared header sits behind #if !defined(__METAL_VERSION__).
# Metal keeps every variable of program scope (a namespace's constexpr, a struct's static constexpr member) in the
# constant address space and wants that written: a constexpr variable declaration at namespace scope (at the start of
# its line) or a static one (a struct's member), whose text before its first '=' or '{' has no '(', gets "constant "
# before its constexpr; constexpr functions and a function's own constexpr locals are left as they are.
# A quoted include is looked up beside the including file, then in each -I directory (as the C++ builds' include
# paths: src/qwen4moe for q4_dev_step.h and the like). A #line directive before and after each inlined file keeps the
# compiler's messages on the original file and line.
#
#   python3 tools/qwen4/metal_flatten.py src/qwen4moe/metal/q4m_kernels.metal -I src/qwen4moe -o build/q4m.flat.metal
#   python3 tools/qwen4/metal_flatten.py ... --cpp q4m_kernels_src -o build/q4m_kernels_src.cpp
# With --cpp NAME the output is C++ instead: `extern const char * const NAME`, the flattened source as raw string
# pieces of at most 32 KiB (whole lines), which the host library links (metal/q4m_ctx.h).

import argparse
import os
import re
import sys

INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"')
SYS_INCLUDE = re.compile(r'^\s*#\s*include\s+<([^>]+)>')
CONSTEXPR_VAR = re.compile(r'^(\s*(?:static\s+|inline\s+)*)constexpr\b')


def constant_constexpr(line):
    """'constexpr T x = ...' -> 'constant constexpr T x = ...' (variables only; functions have '(' first)."""
    m = CONSTEXPR_VAR.match(line)
    if not m or "constant" in line.split("constexpr")[0]:
        return line
    if "static" not in m.group(1) and m.group(1) != "":  # a local constexpr (indented, not static) is a function's
        return line
    head = re.split(r"[={]", line, maxsplit=1)[0]
    if "(" in head or ("=" not in line and "{" not in line):
        return line
    return m.group(1) + "constant constexpr" + line[m.end():]
PRAGMA_ONCE = re.compile(r'^\s*#\s*pragma\s+once\b')


IF_OPEN = re.compile(r'^\s*#\s*if')
IF_CLOSE = re.compile(r'^\s*#\s*endif\b')


ROOT = os.getcwd()


def shown(path):
    """the path in #line directives: relative to --root (no build machine's directories in the library)"""
    return os.path.relpath(path, ROOT)


def flatten(path, stack, out, dirs, guards, done, cond):
    """cond: this include sits inside some #if block (of this file's includers)."""
    path = os.path.realpath(path)
    if path in stack or path in done:  # a cycle (the include guards end it), or already in, unconditionally
        return
    if not cond:
        done.add(path)
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    once = any(PRAGMA_ONCE.match(line) for line in lines)
    out.append(f'#line 1 "{shown(path)}"')
    if once:
        guard = guards.setdefault(path, f"Q4M_FLAT_{len(guards)}")
        out.append(f"#ifndef {guard}")
        out.append(f"#define {guard}")
    depth = 0
    for n, line in enumerate(lines, start=1):
        if IF_OPEN.match(line):
            depth += 1
        elif IF_CLOSE.match(line):
            depth -= 1
        if PRAGMA_ONCE.match(line):
            out.append("")
            continue
        sm = SYS_INCLUDE.match(line)
        if sm and not sm.group(1).startswith("metal_"):
            out.append(f"// (dropped for Metal) {line.strip()}")
            continue
        m = INCLUDE.match(line)
        if m:
            target = None
            for d in [os.path.dirname(path)] + dirs:
                cand = os.path.join(d, m.group(1))
                if os.path.isfile(cand):
                    target = cand
                    break
            if target is None:
                sys.exit(f"{path}:{n}: included file not found: {m.group(1)}")
            flatten(target, stack | {path}, out, dirs, guards, done, cond or depth > 0)
            out.append(f'#line {n + 1} "{shown(path)}"')
            continue
        out.append(constant_constexpr(line))
    if once:
        out.append(f"#endif  // {guard}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("entry", help="the .metal entry file")
    ap.add_argument("-o", "--output", required=True, help="the flattened source to write")
    ap.add_argument("-I", dest="include", action="append", default=[], help="a directory to look for includes in")
    ap.add_argument("--cpp", metavar="NAME", help="write C++ defining const char * const NAME instead")
    ap.add_argument("--root", default=".", help="#line paths are relative to this directory (default: here)")
    args = ap.parse_args()
    global ROOT
    ROOT = os.path.realpath(args.root)
    out = []
    flatten(args.entry, frozenset(), out, [os.path.realpath(d) for d in args.include], {}, set(), False)
    text = "\n".join(out) + "\n"
    if args.cpp:
        delim = "q4m"
        while f'){delim}"' in text:
            delim += "_"
        pieces, cur, size = [], [], 0
        for line in text.splitlines(keepends=True):
            if size + len(line) > 32768 and cur:
                pieces.append("".join(cur))
                cur, size = [], 0
            cur.append(line)
            size += len(line)
        if cur:
            pieces.append("".join(cur))
        body = "\n".join(f'R"{delim}({p}){delim}"' for p in pieces)
        text = ("// Generated by tools/qwen4/metal_flatten.py from " + os.path.basename(args.entry) + ": do not edit.\n"
                f"extern const char * const {args.cpp};\nconst char * const {args.cpp} =\n{body};\n")
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
