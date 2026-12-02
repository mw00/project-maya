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
PORTABLE_FILES = ("src/core/expert_cache.cpp", "include/maya/core/expert_cache.hpp")
GUARD_LINE = re.compile(r"^[ \t]*#[ \t]*(?:if|elif|ifdef|ifndef)\b.*$", re.M)
AMD_ONLY = re.compile(r"gfx|GFX|HIPBLASLT|MAYA_HIP_|BPERMUTE|udmabuf|kfd_|_WIN32|__linux__")
# a table in device memory with its values in the source (`__device__ int8_t t[16] = {`): a constant on Intel
DEVICE_TABLE = re.compile(r"^__device__[ \t]+(?:__align__[ \t]*\((\d+)\)[ \t]*)?(?=[^\n;]*\[[^\]\n]*\][ \t]*=[ \t]*\{)", re.M)


# kernel-folder conditions that stay AMD's (whole AMD kernels and AMD API calls behind a plain MAYA_USE_HIP): by line,
# checked to be such a condition - a source that moved stops the pass instead of changing what Intel compiles
KEEP_AMD = {"src/kernels/cuda/glm_batch.cu": (1656, 2778), "src/kernels/cuda/glmd_batch.cu": (1691, 1883),
            "src/kernels/cuda/glmd_dec.cu": (271,), "src/kernels/cuda/glmd_volta_idx.cu": (23,),
            "src/kernels/cuda/glm_fast.cu": (11, 37, 1463, 2188, 4835, 4851, 4871, 4904, 4924, 4952, 4962, 4991, 5012, 5041,
                                             5860, 6065, 6349, 6365, 7283, 7372, 7412, 7494, 7533, 7545)}
# single lines Intel reads differently, in the copy only: (line, text the line must hold today, Intel's text).  A
# directive or comment line is replaced whole (any line with a fourth entry), in any other line only the named text.  A source that moved stops the
# pass.  For a host file whose AMD branch is AMD's API and whose other branch is PTX, and for a field of the device's
# properties that has no Intel answer.
LINE_PATCH = {
    "src/program/generate.cpp": (   # (the start's plain line: how the model is held)
        (1149, "const auto st = model.fast_stats();",
         "const auto st = model.fast_stats(); maya::sycl_compat::glm::held_line(model);"),
    ),
    "src/core/glm_prefill.cu": (   # (no tile products on Intel: the experts take the engine's FP16 route)
        (1213, "if (!mmq::built()) {", "if (false) {"),
    ),
    "src/core/glm_prefill_dsa.cu": (   # (the tile products' checks and their clamp: none on Intel)
        (202, "#if defined(MAYA_USE_HIP)", "#if defined(MAYA_GPU_PORTABLE)"),
        (901, "const int halves = ", "    const int halves = 0;", True),
        (903, "glmd::q8_mmq_clamp(xq, ", "    (void) cols, (void) type, glmd::q8_mmq_clamp(xq, 0, 0,", True),
    ),
    "src/kernels/cuda/glmd_mixer.cu": (   # (a kernel picked through a pointer: named at the launch on Intel)
        (123, "kern<<<blocks, kScoreThreads, smem, (cudaStream_t) stream>>>(a);",
         "if (a.key_f16) idx_score_kernel<true><<<blocks, kScoreThreads, smem, (cudaStream_t) stream>>>(a); "
         "else idx_score_kernel<false><<<blocks, kScoreThreads, smem, (cudaStream_t) stream>>>(a);"),
    ),
    "src/kernels/cuda/glm_fast.cu": (11, 37, 1463, 2188, 4835, 4851, 4871, 4904, 4924, 4952, 4962, 4991, 5012, 5041,
                                             5860, 6065, 6349, 6365, 7283, 7372, 7412, 7494, 7533, 7545)}
# single lines Intel reads differently, in the copy only: (line, text the line must hold today, Intel's text).  A
# directive or comment line is replaced whole (any line with a fourth entry), in any other line only the named text.  A source that moved stops the
# pass.  For a host file whose AMD branch is AMD's API and whose other branch is PTX, and for a field of the device's
# properties that has no Intel answer.
LINE_PATCH = {
    "src/program/generate.cpp": (   # (the start's plain line: how the model is held)
        (1149, "const auto st = model.fast_stats();",
         "const auto st = model.fast_stats(); maya::sycl_compat::glm::held_line(model);"),
    ),
    "src/core/glm_prefill.cu": (   # (no tile products on Intel: the experts take the engine's FP16 route)
        (1213, "if (!mmq::built()) {", "if (false) {"),
    ),
    "src/core/glm_prefill_dsa.cu": (   # (the tile products' checks and their clamp: none on Intel)
        (202, "#if defined(MAYA_USE_HIP)", "#if defined(MAYA_GPU_PORTABLE)"),
        (901, "const int halves = ", "    const int halves = 0;", True),
        (903, "glmd::q8_mmq_clamp(xq, ", "    (void) cols, (void) type, glmd::q8_mmq_clamp(xq, 0, 0,", True),
    ),
    "src/kernels/cuda/glmd_mixer.cu": (   # (a kernel picked through a pointer: named at the launch on Intel)
        (123, "kern<<<blocks, kScoreThreads, smem, (cudaStream_t) stream>>>(a);",
         "if (a.key_f16) idx_score_kernel<true><<<blocks, kScoreThreads, smem, (cudaStream_t) stream>>>(a); "
         "else idx_score_kernel<false><<<blocks, kScoreThreads, smem, (cudaStream_t) stream>>>(a);"),
    ),
    "src/kernels/cuda/glm_batch.cu": (   # (the prompt attention in an Intel shape, the same sums: sycl_glm_prompt_attn.cpp)
        (2774, "mla_attn_kernel<<<grid, 256, kF32Smem, s>>>(",
         "if (maya::sycl_compat::glm::prompt_attn(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, T, ctx, s, lat_q8)) "
         "return; mla_attn_kernel<<<grid, 256, kF32Smem, s>>>("),
    ),
    "src/kernels/cuda/glm_fast.cu": (   # (a counter in device memory: no Intel form yet - the count reads 0)
        # (the waits for the host's answers: the polled value read from memory at every poll)
        (4589, "while (r->seq != s_need) {", "while (maya::sycl_compat::glm::host_written(r->seq) != s_need) {"),
        (4618, "while (r->seq != s_need) {", "while (maya::sycl_compat::glm::host_written(r->seq) != s_need) {"),
        (4640, "while (r->seq != s_need) {", "while (maya::sycl_compat::glm::host_written(r->seq) != s_need) {"),
        (4696, "while (((r->ready[i] >> bit) & 1u) == 0u) {",
         "while (((maya::sycl_compat::glm::host_written(r->ready[i]) >> bit) & 1u) == 0u) {"),
        (4820, "while (a->seq != s_need) {", "while (maya::sycl_compat::glm::host_written(a->seq) != s_need) {"),
        # (the launching thread waits for the host's answer, then the wait kernel starts - maya_glm_sycl.h, host_gate)
        # (... and, where the caller named the plan, copies the experts to fetch itself: host_gate_fetch)
        (7188, "moe_wait_kernel<<<",
         "maya::sycl_compat::glm::host_gate_fetch(s, d, (const MoeResponse*) d.resp); moe_wait_kernel<<<"),
        (7261, "moe_fetch_kernel<<<",
         "if (maya::sycl_compat::glm::host_fetch_done(d.fetch_src)) return; if (maya::sycl_compat::glm::plain_tier_on()) "
         "{ maya::sycl_compat::glm::host_fetch_all(s, d, k, blob_bytes); return; } moe_fetch_kernel<<<"),
        # (the RAM tier in ordinary memory: no kernel reads it - the wait, then the host's copies; the predicted ones too)
        (7224, "moe_prefetch_kernel<<<",
         "if (maya::sycl_compat::glm::plain_tier_on()) { maya::sycl_compat::glm::host_prefetch(s, d, blob_bytes); return; } "
         "moe_prefetch_kernel<<<"),
        (7194, "moe_cpu_wait_streams_kernel<<<",
         "maya::sycl_compat::glm::host_gate(s, d.cpu_seq, &((const CpuAnswer*) d.cpu_ans)->seq); moe_cpu_wait_streams_kernel<<<"),
        (7204, "moe_cpu_wait_kernel<<<", "maya::sycl_compat::glm::host_gate(s, d.cpu_seq, &((const CpuAnswer*) d.cpu_ans)->seq); moe_cpu_wait_kernel<<<"),
        (7273, "moe_wait_fetch_kernel<<<",
         "if (maya::sycl_compat::glm::plain_tier_on()) { maya::sycl_compat::glm::host_fetch_hint(d.fetch_src, k, blob_bytes); "
         "moe_wait(d, n_embd, s); if (!maya::sycl_compat::glm::host_fetch_done(d.fetch_src)) "
         "maya::sycl_compat::glm::host_fetch_all(s, d, k, blob_bytes); return; } "
         "maya::sycl_compat::glm::host_gate(s, d.wait_seq, &((const MoeResponse*) d.resp)->seq); moe_wait_fetch_kernel<<<"),
        (5790, "atomicAdd(&g_argmax_nonfinite, 1u);", "(void) 0;"),
        (7903, "cudaMemcpyFromSymbol(&n, g_argmax_nonfinite, sizeof n) != cudaSuccess", "true"),
    ),
    "src/core/glm_fast_path.cu": (
        # (the RAM tier in ordinary memory - maya_glm_sycl.h, plain_tier_on: Windows' pinning budget does not size it,
        # its blocks are not the card's to read, and they are released as they were taken)
        (101, "static bool glm_pin_budget(int device, uint64_t& budget, uint64_t& usage) {",
         "static bool glm_pin_budget(int device, uint64_t& budget, uint64_t& usage) { "
         "if (maya::sycl_compat::glm::plain_tier_on()) return false;"),
        (663, "const cudaError_t e = cudaHostAlloc(p, bytes, flags);",
         "const cudaError_t e = maya::sycl_compat::glm::tier_alloc(p, bytes, flags);"),
        (668, "cudaFreeHost(p);", "maya::sycl_compat::glm::tier_free(p);"),
        (5262, "cudaFreeHost(R.part(i));", "maya::sycl_compat::glm::tier_free(R.part(i));"),
        (2349, "RAM tier %.2f GB pinned, %lld slots", "RAM tier %.2f GB held, %lld slots"),
        # (the DXGI adapter that is the device: by its name - the Intel device properties carry no LUID)
        (115, "std::memcmp(&desc.AdapterLuid, prop.luid, sizeof prop.luid) == 0",
         "maya::sycl_compat::glm::same_adapter(desc, prop)"),
        (181, "#if defined(MAYA_USE_HIP)", "#if defined(MAYA_USE_SYCL)"),
        # (a disk miss's chunks sent on as they land: the fetch kernel would poll the host for each - off unless asked)
        (6052, "return v == nullptr || std::atoi(v) != 0;", "return v != nullptr && std::atoi(v) != 0;"),
        (182, "// no PTX %globaltimer on AMD", "    (void) ns;   // (Intel: no idle link state to keep awake)"),
        (183, "// a wake-up spin needs no exact timing", "#elif defined(MAYA_USE_HIP)"),
        (8105, "(unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID", "0u, 0u"),
        # (the token path's layer step: the fetch after this wait is the host's - maya_glm_sycl.h, host_gate_fetch)
        (7425, "gf::moe_wait(md, g.n_embd, s);",
         "maya::sycl_compat::glm::host_fetch_hint(md.fetch_src, g.n_exp_used, Ly.blob); gf::moe_wait(md, g.n_embd, s);"),
    ),
}


def line_patch(t: str, name: str) -> str:
    lines = t.split("\n")
    for n, old, new, *whole in LINE_PATCH[name]:
        cur = lines[n - 1]
        if old not in cur:
            raise ValueError(f"{name}:{n}: LINE_PATCH expects '{old}' there")
        if whole or cur.lstrip().startswith(("#", "//")):
            lines[n - 1] = new + ("\r" if cur.endswith("\r") else "")
        else:
            lines[n - 1] = cur.replace(old, new)
    return "\n".join(lines)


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
    if name in LINE_PATCH:
        t = line_patch(t, name)
    if "MAYA_USE_HIP" in t or "__HIPCC__" in t:
        t = guards(t, kernel_dir, name)                        # (within a line: the line count cannot change)
    if "__device__" in t:
        t = DEVICE_TABLE.sub(lambda m: (f"alignas({m.group(1)}) " if m.group(1) else "") + "static const ", t)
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
