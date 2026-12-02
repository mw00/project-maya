#!/usr/bin/env python3
"""The Intel (SYCL) build's copy of the GLM engine's CUDA-shaped sources.

The GLM engine's kernels spell a launch and a block's shared array the CUDA way (k<<<grid, block, bytes, stream>>>(...),
__shared__ float v[N];).  Those are the two things include/maya/sycl_compat cannot map by itself
(include/maya/gpu_kernel.h).  This pass writes a copy of the source folders in which exactly those two spellings are
the compat layer's forms, line for line (every line keeps its number).  One more thing is decided here, for Intel
alone: which side of a "not NVIDIA's compiler" condition it takes.  In the kernel folders (KERNEL_DIRS) a condition
on MAYA_USE_HIP or __HIPCC__ picks the plain C++ form of a kernel (no PTX, no tensor-core instructions) - Intel's
form too - so there it reads MAYA_GPU_PORTABLE in the copy, unless the line names something that is AMD's alone
(AMD_ONLY).  In the host folders only "a GPU compiler" (__CUDACC__ or __HIPCC__) is widened.  Only the Intel build runs
this (CMakeLists.txt, MAYA_ENABLE_SYCL) and compiles the copy; the NVIDIA and AMD builds read the sources as they are.

    python tools/intel_src_pass.py --root . --out build-sycl/intel_src src/core src/kernels/cuda include/maya/kernels
    python tools/intel_src_pass.py --selftest
"""
import argparse
import os
import re
import sys

EXTS = (".cu", ".cuh", ".cpp", ".hpp", ".h", ".inc")


def code_mask(t: str) -> bytearray:
    """1 where a character is code, 0 inside comments, string and character literals."""
    m = bytearray(b"\x01") * len(t)
    i, n = 0, len(t)
    while i < n:
        c = t[i]
        if c == "/" and i + 1 < n and t[i + 1] == "/":
            j = t.find("\n", i)
            j = n if j < 0 else j
            while j < n and t[j - 1] == "\\":            # a continued line comment
                k = t.find("\n", j + 1)
                j = n if k < 0 else k
        elif c == "/" and i + 1 < n and t[i + 1] == "*":
            j = t.find("*/", i + 2)
            j = n if j < 0 else j + 2
        elif c == '"' or (c == "'" and not (i > 0 and t[i - 1].isalnum() and i + 1 < n and t[i + 1].isalnum())):
            j = i + 1                                    # (a ' between digits is a digit separator, not a literal)
            while j < n and t[j] != c:
                j += 2 if t[j] == "\\" else 1
            j = min(j + 1, n)
        else:
            i += 1
            continue
        for k in range(i, j):
            if t[k] != "\n":
                m[k] = 0
        i = j
    return m


def split_top(s: str) -> list:
    """s cut at its top-level commas."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def kernel_start(t: str, m: bytearray, end: int) -> int:
    """Where the kernel's name (with its namespace and template arguments) starts; it ends before `end`."""
    i = end
    while i > 0 and t[i - 1].isspace():
        i -= 1
    while i > 0:
        c = t[i - 1]
        if c == ">":                                     # template arguments: back to their <
            depth, j = 0, i - 1
            while j >= 0:
                if m[j]:
                    if t[j] in ">)]":
                        depth += 1
                    elif t[j] in "<([":
                        depth -= 1
                        if depth == 0:
                            break
                j -= 1
            if j < 0:
                raise ValueError("unbalanced template arguments")
            i = j
        elif c.isalnum() or c in "_:":
            i -= 1
        else:
            break
    return i


def flat(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def launches(t: str, name: str) -> str:
    m = code_mask(t)
    out, pos = [], 0
    while True:
        a = t.find("<<<", pos)
        if a < 0:
            break
        if not m[a]:
            out.append(t[pos:a + 3])
            pos = a + 3
            continue
        b = t.find(">>>", a)
        if b < 0:
            raise ValueError(f"{name}: a launch without >>>")
        k0 = kernel_start(t, m, a)
        kern = flat(t[k0:a])
        if not kern or kern[0] == ")":
            raise ValueError(f"{name}: a launch whose kernel is not a name near offset {a}")
        args = [flat(x) for x in split_top(t[a + 3:b])]
        if len(args) == 2:
            new = f"MAYA_LAUNCH0({args[0]}, {args[1]}, {kern})"
        elif len(args) == 3:
            new = f"MAYA_LAUNCH_DYN({args[0]}, {args[1]}, {args[2]}, nullptr, {kern})"
        elif len(args) == 4 and args[2] == "0":
            new = f"MAYA_LAUNCH({args[0]}, {args[1]}, {args[3]}, {kern})"
        elif len(args) == 4:
            new = f"MAYA_LAUNCH_DYN({args[0]}, {args[1]}, {args[2]}, {args[3]}, {kern})"
        else:
            raise ValueError(f"{name}: a launch with {len(args)} arguments")
        out.append(t[pos:k0])
        out.append(new + "\n" * t.count("\n", k0, b + 3))      # (the lines it took stay lines)
        pos = b + 3
    out.append(t[pos:])
    return "".join(out)


SHARED = re.compile(r"(?P<ext>\bextern\s+)?\b__shared__\b")
ALIGN = re.compile(r"\b(?:__align__|alignas)\s*\(([^()]|\([^()]*\))*\)\s*")


def shared(t: str, name: str) -> str:
    m = code_mask(t)
    out, pos = [], 0
    for hit in SHARED.finditer(t):
        a = hit.start()
        if a < pos or not m[hit.end() - 1]:
            continue
        ls = t.rfind("\n", 0, a) + 1
        if t[ls:a].lstrip().startswith("#"):             # (a preprocessor line, e.g. a macro's text: left alone)
            continue
        e = hit.end()
        while True:                                      # the statement's own ;
            e = t.find(";", e)
            if e < 0:
                raise ValueError(f"{name}: __shared__ without ;")
            if m[e]:
                break
            e += 1
        body = "".join(ch if m[i] or ch == "\n" else " " for i, ch in enumerate(t[hit.end():e], hit.end()))
        body = ALIGN.sub("", body)
        decls = split_top_decl(body)
        first = flat(decls[0])
        # the first declarator carries the type: the type is everything up to its name
        mm = re.match(r"^(?P<type>.*?)(?P<name>[A-Za-z_]\w*)\s*(?P<dims>(\[[^\]]*\]\s*)*)$", first, re.S)
        if not mm:
            raise ValueError(f"{name}: cannot read the shared declaration '{first}'")
        typ = flat(mm.group("type"))
        if not typ:
            raise ValueError(f"{name}: shared declaration without a type: '{first}'")
        items = [(mm.group("name"), mm.group("dims"))]
        for d in decls[1:]:
            dm = re.match(r"^\s*(?P<name>[A-Za-z_]\w*)\s*(?P<dims>(\[[^\]]*\]\s*)*)$", flat(d), re.S)
            if not dm:
                raise ValueError(f"{name}: cannot read the shared declarator '{flat(d)}'")
            items.append((dm.group("name"), dm.group("dims")))
        parts = []
        for nm, dims in items:
            dims = flat(dims)
            if dims.replace(" ", "") == "[]":
                parts.append(f"MAYA_SHARED_AS_(auto& {nm}_maya_dyn, ::maya::sycl_compat::DynShared); "
                             f"{typ}* const {nm} = ({typ}*) &{nm}_maya_dyn.b[0]")
            else:
                parts.append(f"MAYA_SHARED_AS_(auto& {nm}, {typ}{dims})")
        out.append(t[pos:a])
        out.append("; ".join(parts) + ";" + "\n" * t.count("\n", a, e + 1))
        pos = e + 1
    out.append(t[pos:])
    return "".join(out)


def split_top_decl(s: str) -> list:
    """Declarators cut at top-level commas (commas inside <>, () and [] belong to a type or a size)."""
    out, depth, cur = [], 0, []
    for i, ch in enumerate(s):
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


KERNEL_DIRS = ("src/kernels/cuda", "src/prefill", "include/maya/kernels")
# host files whose every "AMD" condition is "not NVIDIA's API" (CUDA's virtual memory calls, ...): read as the kernels'
PORTABLE_FILES = ("src/core/expert_cache.cpp",)
GUARD_LINE = re.compile(r"^[ \t]*#[ \t]*(?:if|elif|ifdef|ifndef)\b.*$", re.M)
AMD_ONLY = re.compile(r"gfx|GFX|HIPBLASLT|MAYA_HIP_|BPERMUTE|udmabuf|kfd_|_WIN32|__linux__")
# a table in device memory with its values in the source (`__device__ int8_t t[16] = {`): a constant on Intel
DEVICE_TABLE = re.compile(r"^__device__(?=[^\n;]*\[[^\]\n]*\][ \t]*=[ \t]*\{)", re.M)


# kernel-folder conditions that stay AMD's (whole AMD kernels and AMD API calls behind a plain MAYA_USE_HIP): by line,
# checked to be such a condition - a source that moved stops the pass instead of changing what Intel compiles
KEEP_AMD = {"src/kernels/cuda/glm_batch.cu": (1656,), "src/kernels/cuda/glm_fast.cu": (4835, 5860, 7283, 7412)}


def guards(t: str, kernel_dir: bool, name: str = "") -> str:
    keep = set(KEEP_AMD.get(name, ()))

    def fix(m):
        line = m.group(0)
        if keep:
            n = t.count("\n", 0, m.start()) + 1
            if n in keep:
                keep.discard(n)
                if "MAYA_USE_HIP" not in line:
                    raise ValueError(f"{name}:{n}: KEEP_AMD names a line that is no MAYA_USE_HIP condition")
                return line
        if AMD_ONLY.search(line):
            return line
        if kernel_dir:
            return re.sub(r"\b(?:MAYA_USE_HIP|__HIPCC__)\b", "MAYA_GPU_PORTABLE", line)
        return line.replace("__HIPCC__", "MAYA_GPU_PORTABLE") if "__CUDACC__" in line else line
    r = GUARD_LINE.sub(fix, t)
    if keep:
        raise ValueError(f"{name}: KEEP_AMD lines {sorted(keep)} are no conditions any more")
    return r


def convert(t: str, name: str, kernel_dir: bool = False) -> str:
    if "MAYA_USE_HIP" in t or "__HIPCC__" in t:
        t = guards(t, kernel_dir, name)                        # (within a line: the line count cannot change)
    if "__device__" in t:
        t = DEVICE_TABLE.sub("static const", t)
    if "<<<" not in t and "__shared__" not in t:
        return t
    r = shared(launches(t, name), name)
    if r.count("\n") != t.count("\n"):
        raise ValueError(f"{name}: the copy's line count differs")
    return r


def selftest() -> int:
    src = ('__global__ void k(float* x) {\n    extern __shared__ float smem[];   // a, b\n'
           '    __shared__ float acc[N], s2[2 * M][K];\n    __shared__ int flag;\n'
           '    __shared__ __align__(16) half2 w[A < B ? A : B];\n}\n'
           '// not a launch: k<<<1, 2>>>(x)\n'
           'void f() {\n    k<<<(n + T - 1) / T, T, 0, (cudaStream_t) s>>>(x);\n    ns::kk<4, true><<<g, dim3(8, 8),\n'
           '        bytes, st>>>(x,\n        y);\n    k<<<1, T>>>(x);\n}\n'
           '#if !defined(MAYA_USE_HIP)\n#elif defined(__HIPCC__) && defined(__GFX11__)\n#endif\n')
    want = ('__global__ void k(float* x) {\n'
            '    MAYA_SHARED_AS_(auto& smem_maya_dyn, ::maya::sycl_compat::DynShared); float* const smem = (float*) '
            '&smem_maya_dyn.b[0];   // a, b\n'
            '    MAYA_SHARED_AS_(auto& acc, float[N]); MAYA_SHARED_AS_(auto& s2, float[2 * M][K]);\n'
            '    MAYA_SHARED_AS_(auto& flag, int);\n'
            '    MAYA_SHARED_AS_(auto& w, half2[A < B ? A : B]);\n}\n'
            '// not a launch: k<<<1, 2>>>(x)\n'
            'void f() {\n    MAYA_LAUNCH((n + T - 1) / T, T, (cudaStream_t) s, k)(x);\n'
            '    MAYA_LAUNCH_DYN(g, dim3(8, 8), bytes, st, ns::kk<4, true>)\n(x,\n        y);\n'
            '    MAYA_LAUNCH0(1, T, k)(x);\n}\n'
            '#if !defined(MAYA_GPU_PORTABLE)\n#elif defined(__HIPCC__) && defined(__GFX11__)\n#endif\n')
    got = convert(src, "selftest", True)
    if got != want:
        sys.stderr.write("intel_src_pass selftest FAILED\n--- got\n" + got + "--- want\n" + want)
        return 1
    print("intel_src_pass selftest ok")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("dirs", nargs="*")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    files = changed = written = 0
    for d in a.dirs:
        sd, od = os.path.join(a.root, d), os.path.join(a.out, d)
        os.makedirs(od, exist_ok=True)
        for fn in sorted(os.listdir(sd)):
            p = os.path.join(sd, fn)
            if not os.path.isfile(p) or not fn.endswith(EXTS):
                continue
            with open(p, "r", encoding="utf-8", newline="") as f:
                t = f.read()
            r = convert(t, d + "/" + fn, d.replace("\\", "/") in KERNEL_DIRS or d.replace("\\", "/") + "/" + fn in PORTABLE_FILES)
            files += 1
            changed += r != t
            q = os.path.join(od, fn)
            old = None
            if os.path.exists(q):
                with open(q, "r", encoding="utf-8", newline="") as f:
                    old = f.read()
            if old != r:                                 # (an unchanged copy keeps its time: nothing is rebuilt)
                with open(q, "w", encoding="utf-8", newline="") as f:
                    f.write(r)
                written += 1
    print(f"intel_src_pass: {files} files, {changed} changed, {written} written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
