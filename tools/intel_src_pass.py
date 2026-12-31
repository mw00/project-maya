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


PDL = re.compile(r"\b(?:pdl_launch|raw_launch)\s*\(")


def pdl_calls(t: str, name: str) -> str:
    """maya-ds4's pdl_launch(kernel, grid, block, bytes, stream, args...) and raw_launch(...) (src/ds4/ds4_pdl.cuh: a
    dependent launch on CUDA, a plain one elsewhere; the graphs' hook) as the plain launch it is on Intel - kernel<<<grid, block, bytes, stream>>>(args...),
    which launches() then converts: a kernel is named at its launch on Intel, never called through a pointer.  Only
    the call's own text changes; every line break stays where it was."""
    m = code_mask(t)
    out, pos = [], 0
    for mt in PDL.finditer(t):
        a = mt.start()
        if a < pos or not m[a] or re.search(r"\bvoid\s+$", t[max(0, a - 16):a]):   # (the template's own definition)
            continue
        i, depth, angle, commas = mt.end(), 0, 0, []
        while i < len(t):
            ch = t[i]
            if m[i]:
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    if depth == 0:
                        break
                    depth -= 1
                elif ch == "<" and (t[i - 1].isalnum() or t[i - 1] == "_") and t[i + 1] not in "<=":
                    angle += 1
                elif ch == ">" and angle > 0 and t[i + 1] != "=":
                    angle -= 1
                elif ch == "," and depth == 0 and angle == 0:
                    commas.append(i)
            i += 1
        if i >= len(t) or len(commas) < 4:
            raise ValueError(f"{name}: a pdl_launch call that is not (kernel, grid, block, bytes, stream, ...)")
        end = i                                             # (the call's closing parenthesis)
        c5 = commas[4] if len(commas) > 4 else end
        out.append(t[pos:a])
        out.append(t[mt.end():commas[0]] + "<<<" + t[commas[0] + 1:c5] + ">>>(" + (t[c5 + 1:end] if c5 < end else "")
                   + ")")
        pos = end + 1
    out.append(t[pos:])
    return "".join(out)


SHARED = re.compile(
    r"(?:\b(?:__align__|alignas)\s*\((?:[^()]|\([^()]*\))*\)\s*)?"
    r"(?P<ext>\bextern\s+)?"
    r"(?:\b(?:__align__|alignas)\s*\((?:[^()]|\([^()]*\))*\)\s*)?"
    r"\b__shared__\b")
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


KERNEL_DIRS = ("src/kernels/cuda", "src/prefill", "include/maya/kernels",
               # (maya-hy4 and the ds4_iq kernels it runs on: AMD's side of a "not NVIDIA" condition is the plain C++ or
               #  "no tensor cores" one in host and kernel code alike - Intel's too, unless the line is AMD's alone)
               "src/hy4", "src/ds4")
# host files whose every "AMD" condition is "not NVIDIA's API" (CUDA's virtual memory calls, ...): read as the kernels'
PORTABLE_FILES = ("src/core/expert_cache.cpp", "include/maya/core/expert_cache.hpp",
                  # (maya-ds4's kernel tests: Intel runs AMD's portable kernels, so it takes the AMD build's cases)
                  "tests/exl3_test.cu", "tests/ds4_gguf_test.cu")
GUARD_LINE = re.compile(r"^[ \t]*#[ \t]*(?:if|elif|ifdef|ifndef)\b.*$", re.M)
AMD_ONLY = re.compile(r"gfx|GFX|HIPBLASLT|MAYA_HIP_|BPERMUTE|udmabuf|kfd_|_WIN32|__linux__")
# a table in device memory with its values in the source (`__device__ int8_t t[16] = {`): a constant on Intel
DEVICE_TABLE = re.compile(r"^__device__[ \t]+(?:__align__[ \t]*\((\d+)\)[ \t]*)?(?=[^\n;]*\[[^\]\n]*\][ \t]*=[ \t]*\{)", re.M)


# kernel-folder conditions that stay AMD's (whole AMD kernels and AMD API calls behind a plain MAYA_USE_HIP): by line,
# checked to be such a condition - a source that moved stops the pass instead of changing what Intel compiles
KEEP_AMD = {"src/kernels/cuda/glm_batch.cu": (388, 2110, 3080, 3091, 3506), "src/kernels/cuda/glmd_batch.cu": (1691, 1883),
            "src/kernels/cuda/glmd_dec.cu": (271,), "src/kernels/cuda/glmd_volta_idx.cu": (23,),
            "src/kernels/cuda/glm_fast.cu": (12, 42, 1468, 2336, 4734, 4883, 5196, 5225, 5685, 5701, 5721, 5754, 5774, 5802,
                                             5812, 5841, 5862, 5891, 6710, 6917, 7255, 7271, 7345, 7674, 8180,
                                             8482, 8584, 8624, 8706, 8745, 8757)}
# single lines Intel reads differently, in the copy only: (line, text the line must hold today, Intel's text).  A
# directive or comment line is replaced whole (any line with a fourth entry), in any other line only the named text.  A line
# is found by its text where the entries name every line that holds it (patch_sites: then the number is a hint); a
# text that is on other lines too needs the number, and a source that moved it stops the pass (tools/test_intel_src_pass.py
# runs every Intel call of the pass, so that fails on the commit that moves it).  For a host file whose AMD branch is AMD's API and whose other branch is PTX, and for a field of the device's
# properties that has no Intel answer.
LINE_PATCH = {
    "src/hy4/hy4_kernels.cu": (   # (a kernel's own variables: device_globals, include/maya/sycl_compat/hy4/maya_hy4_sycl.h)
        (5699, "__device__ unsigned g_top1_done = 0;",
         "#define g_top1_done (::maya::sycl_compat::hy4::top1_done.get())", True),
        (5700, "__device__ float g_top1_part[kTop1Blocks * 3];",
         "#define g_top1_part (::maya::sycl_compat::hy4::top1_part.get())", True),
        # (the DFly2 drafter's 8-wide prefix: a sub-group shuffle inside `if (tid < 8)` is undefined in SYCL - the
        #  whole first sub-group runs the branch, lanes 8+ add zeros and write nothing)
        (7096, "if (tid < 8) {", "if (tid < 32) {"),
        (7097, "int wa = s_warp[tid];", "int wa = tid < 8 ? s_warp[tid] : 0;"),
        (7110, "s_warp[tid] = wa - s_warp[tid];", "if (tid < 8) s_warp[tid] = wa - s_warp[tid];"),
        (10062, "__device__ unsigned g_wait_timeouts = 0;",
         "#define g_wait_timeouts (::maya::sycl_compat::hy4::wait_timeouts.get())", True),
        (12369, "cudaMemcpyFromSymbol(&n, g_wait_timeouts, sizeof n) != cudaSuccess", "true"),
    ),
    "src/ds4/ds4_pdl.cuh": (   # (a kernel through a pointer: none on Intel - pdl_calls makes every call a plain launch)
        (187, "kernel<<<grid, block, smem, s>>>(std::forward<A>(args)...);",
         "    static_assert(sizeof...(P) + 1 == 0, \"Intel: a kernel is named at its launch (intel_src_pass.py pdl_calls)\");",
         True),
        (197, "kernel<<<grid, block, smem, s>>>(std::forward<A>(args)...);",
         "    static_assert(sizeof...(P) + 1 == 0, \"Intel: a kernel is named at its launch (intel_src_pass.py pdl_calls)\");",
         True),
    ),
    "src/hy4/hy4_tp.cpp": (   # (the CPU's features without compiler-rt: include/maya/sycl_compat/hy4/maya_hy4_sycl.h)
        (248, "__builtin_cpu_supports(\"f16c\") && __builtin_cpu_supports(\"avx2\")",
         "::maya::sycl_compat::hy4::cpu_f16c_avx2()"),
    ),
    "src/hy4/hy4_model.cu": (   # (the PCI fields: no Intel answer; Linux's APU carve-out reading: a discrete card's is 0)
        (3157, "(double) gpu_own_free(pr.pciDomainID, pr.pciBusID, pr.pciDeviceID)", "0.0"),
        (10603, "(unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID", "0u, 0u"),
        (21263, "(unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID", "0u, 0u"),
        # (the prompt route: its turns timed while the CPU lane's 4-bit copies are on trial too - no hold of 64 chunks
        #  of turns; and two windows settle where both put this PC's chunks clearly on one side of the break-even:
        #  include/maya/sycl_compat/hy4/maya_hy4_sycl.h, route_clear)
        (10788, "(!q4x_open || r.wait_calls > 64LL * g.n_layer);", "(q4x_open || true);"),
        (10817, "steady = steady && std::fabs(be[gi] - r.prev_be[gi]) <= 0.08 * r.prev_be[gi];",
         "steady = steady && (std::fabs(be[gi] - r.prev_be[gi]) <= 0.08 * r.prev_be[gi] || "
         "::maya::sycl_compat::hy4::route_clear(r.n_ent, (double) r.c_lane, r.mb_str[gi], (double) r.c_str[gi], "
         "be[gi], r.prev_be[gi]));"),
    ),
    "src/ds4/ds4_kernels.cu": (   # (the waits for the host's answers: by the launching thread on Intel -
                                  #  include/maya/sycl_compat/ds4/maya_ds4_sycl.h, host_wait; wait_seq_pf's read ahead
                                  #  of the next layer's weights, DS4_ATTN_PF, has nothing to run beside there)
        (7266, "pdl_launch(wait_seq_kernel, 1, 32, 0, s, seq_ptr, seq);",
         "::maya::sycl_compat::ds4::host_wait(s, seq_ptr, seq);"),
        (7271, "pdl_launch(wait_seq_add_kernel, 1, 256, 0, s, seq_ptr, seq, cpu_part, cpu_flag, sh_out, out, dim);",
         "::maya::sycl_compat::ds4::host_wait(s, seq_ptr, seq); "
         "pdl_launch(wait_seq_add_kernel, 1, 256, 0, s, (const unsigned*) nullptr, 0u, cpu_part, cpu_flag, sh_out, out, dim);"),
        (7276, "pdl_launch(wait_seq_pf_kernel, 1 + std::max(1, blocks), 256, 0, s, seq_ptr, seq, pf, stop, tok);",
         "(void) pf, (void) stop, (void) tok, (void) blocks; ::maya::sycl_compat::ds4::host_wait(s, seq_ptr, seq);"),
        # (the packed attention's running max / sum: set by the first threads, read by all at the end - a row with no
        #  keys at all reads them with no barrier between; the barrier here, before anything else reads them)
        (3400, "float o0[G], o1[G];", "__syncthreads(); float o0[G], o1[G];"),
        # (the GLM window grouping's launch hook: a kernel through a pointer - none on Intel, glm_fast launches it by
        #  name as it always did)
        (114, "Glmf_Hook_Install() { glmf_install_launch_hook(&glmf_hook); }", "Glmf_Hook_Install() { (void) &glmf_hook; }"),
        # (the WMMA attention's launch through a lambda's kernel argument: no matrix cores on Intel - never reached)
        (8558, "pdl_launch(kern, dim3(heads / (16 * g), T), kThreads * g, 0, s, q, win, (const uint8_t*) ckv, sel, sel_stride, a,",
         "                (void) kern, (void) g;", True),
        (8559, "sink, heads, scale, out, q16, o16, fin_rd, fin_pos, fin_freqs, fin_og);", "", True),
    ),
    "src/ds4/ds4_model.cu": (
        # (a discrete Arc card only: a processor's integrated GPU refused in words - maya_ds4_sycl.h, discrete_ok)
        (5703, "if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {",
         "if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0 || !::maya::sycl_compat::ds4::discrete_ok(err)) {"),
        (5704, 'err = "no CUDA device";', 'if (err.empty()) err = "no Intel GPU found (Level Zero)";'),
        # (the PCIe lane: its fetch kernel polls the host's ready flags while it runs - no Intel form; off there)
        (23081, "return v != nullptr && std::atoi(v) == 0;", "(void) v; return true;"),
    ),
    "tests/ds4_gguf_test.cu": (   # (the PCIe lane's test: its fetch kernel polls host flags while it runs - the lane is
                                  #  off on Intel, and a running kernel there does not see the host's writes)
        (4011, "test_lanes(s);", "std::printf(\"lanes: skip  (the PCIe lane is off on Intel)\\n\");"),
        (4097, "test_lanes(s);", "std::printf(\"lanes: skip  (the PCIe lane is off on Intel)\\n\");"),
    ),
    "src/kernels/cuda/exl3.cu": (   # (AMD's empty register pins keeping dot4_acc_exact's order: Intel's build never
                                    #  reorders float sums - -fp-model=precise, no contraction - so nothing to pin)
        (629, 'asm volatile("" : "+v"(p));', "    ;", True),
        (631, 'asm volatile("" : "+v"(p));', "    ;", True),
        (633, 'asm volatile("" : "+v"(p));', "    ;", True),
        (635, 'asm volatile("" : "+v"(p));', "    ;", True),
        # (maya-ds4's EXL3 window: its wait for the host's answer - host_wait, as above)
        (6685, "win_wait_kernel<<<1, 32, 0, s>>>(a.wait_ptr, a.wait_val);",
         "::maya::sycl_compat::ds4::host_wait(s, a.wait_ptr, a.wait_val);"),
    ),
    "src/ds4/ds4_gguf.cu": (   # (the tensor-core Q8 GEMV's launches: a template call in the bytes argument, in
                               #  parentheses so the launch's arguments cut at its own commas - never reached on Intel)
        (2040, "(size_t) q8_tc_smem<2, 2, 16>(), s, J);", "(size_t) (q8_tc_smem<2, 2, 16>()), s, J);"),
        (2043, "(size_t) q8_tc_smem<1, 2, 32>(), s, J);", "(size_t) (q8_tc_smem<1, 2, 32>()), s, J);"),
        # (the prompt sets' matrix-core kernels: no WMMA on Intel - the plain tile kernels; tc_ok() false)
        (1590, "bool tc_ok() {", "bool tc_ok() { if (true) return false;"),
        # (their launches: neither kernel compiled for Intel)
        (2548, "if (tc_ok()) pdl_launch(mx_set_wmma_kernel<true>, grid, kThreads, 0, s, k);", "if (false) {}", True),
        (2608, "if (tc_ok()) pdl_launch(mx_set_wmma_kernel<false>, grid, kThreads, 0, s, k);", "if (false) {}", True),
        # (the GGUF window's wait for the host's answer - host_wait, as ds4_kernels.cu's)
        (2466, "pdl_launch(mx_wait_kernel, 1, 32, 0, s, a.wait_ptr, a.wait_val);",
         "::maya::sycl_compat::ds4::host_wait(s, a.wait_ptr, a.wait_val);"),
    ),
    "src/ds4/ds4_iq.cu": (   # (the gate / up's PAIR form for IQ3_XXS's token form alone: on Intel not RW 1's bits -
                             #  hy4_experts_test's token vs window form - so the token form takes the window's RW 1)
        (3302, "(T == kIQ2_XXS || T == kQ4_0 || (T == kIQ3_XXS && NE == 1))", "(T == kIQ2_XXS || T == kQ4_0)"),
    ),
    "src/program/generate.cpp": (   # (the start's plain line: how the model is held)
        (1150, "const auto st = model.fast_stats();",
         "const auto st = model.fast_stats(); maya::sycl_compat::glm::held_line(model);"),
    ),
    "src/prefill/prefill.cpp": (   # (the products' entry points: src/platform/sycl_glm_prompt_q8.cpp, not the stub set)
        (44, "#ifndef MAYA_PREFILL_MMQ", "#if 0   // (Intel: src/platform/sycl_glm_prompt_q8.cpp)", True),
    ),
    "src/core/glm_prefill.cu": (   # (the setup's "not built" exit: the Intel build has its own products)
        (1474, "if (!mmq::built()) {", "if (false) {"),
        # (--prefill auto: the largest chunk that keeps the minimum prestage slots, as glm-dsa on one GPU - not the
        # largest beside a whole prestage ring; maya_glm_sycl.h, big_chunk)
        (1705, "if (g_.arch == GlmArch::GlmDsa && n_parts_ == 1 && !ring_set && ring_max > kPreMinSlots)",
         "if ((g_.arch == GlmArch::GlmDsa || maya::sycl_compat::glm::big_chunk()) && n_parts_ == 1 && !ring_set && "
         "ring_max > kPreMinSlots)"),
        # (the prompt path's CPU lane: off on Linux unless asked - maya_glm_sycl.h, prefill_cpu_on)
        (3246, "return v == nullptr || std::atoi(v) != 0;", "return maya::sycl_compat::glm::prefill_cpu_on(v);"),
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
        (3502, "mla_attn_kernel<<<grid, 256, kF32Smem, s>>>(",
         "if (maya::sycl_compat::glm::prompt_attn(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, T, ctx, s, lat_q8)) "
         "return; mla_attn_kernel<<<grid, 256, kF32Smem, s>>>("),
    ),
    "src/kernels/cuda/glm_fast.cu": (   # (a counter in device memory: no Intel form yet - the count reads 0)
        # (the waits for the host's answers: the polled value read from memory at every poll)
        (5370, "while (r->seq != s_need) {", "while (maya::sycl_compat::glm::host_written(r->seq) != s_need) { ++spins;"),
        (5399, "while (r->seq != s_need) {", "while (maya::sycl_compat::glm::host_written(r->seq) != s_need) { ++spins;"),
        (5421, "while (r->seq != s_need) {", "while (maya::sycl_compat::glm::host_written(r->seq) != s_need) { ++spins;"),
        (5477, "while (((r->ready[i] >> bit) & 1u) == 0u) {",
         "while (((maya::sycl_compat::glm::host_written(r->ready[i]) >> bit) & 1u) == 0u) {"),
        (5670, "while (a->seq != s_need) {", "while (maya::sycl_compat::glm::host_written(a->seq) != s_need) {"),
        # (a wait that is the kernel's own again, MAYA_GLM_INTEL_KERNEL_WAITS: its bound in reads - a kernel's clock reads
        #  0 here, and a spin that never ends is a job the driver resets - and the answer's payload read from memory, not
        #  from the card's cache - maya_glm_sycl.h: wait_reads, host_read; the other blocks' spin on device memory:
        #  device_written)
        (5369, "const long long t0 = clock64();", "unsigned long long spins = 0;"),
        (5371, "if (clock64() - t0 > (1ll << 36)) { wait_gave_up(d.wait_diag, 1u, s_need, r->seq); break; }",
         "if (spins > maya::sycl_compat::glm::wait_reads()) { wait_gave_up(d.wait_diag, 1u, s_need, "
         "maya::sycl_compat::glm::host_read(r->seq)); break; }"),
        (5378, "((volatile const MoeResponse*) r)->ptr_mask", "maya::sycl_compat::glm::host_read(r->ptr_mask)"),
        (5379, "((volatile const MoeResponse*) r)->ptr[tid]", "maya::sycl_compat::glm::host_read(r->ptr[tid])"),
        (5380, "((volatile const MoeResponse*) r)->n_upd", "maya::sycl_compat::glm::host_read(r->n_upd)"),
        (5382, "d.tab[((volatile const MoeResponse*) r)->upd_key[u]] = ((volatile const MoeResponse*) r)->upd_val[u];",
         "d.tab[maya::sycl_compat::glm::host_read(r->upd_key[u])] = maya::sycl_compat::glm::host_read(r->upd_val[u]);"),
        (5383, "((volatile const MoeResponse*) r)->cpu", "maya::sycl_compat::glm::host_read(r->cpu)"),
        (5384, "((volatile const MoeResponse*) r)->cpu_part[e]", "maya::sycl_compat::glm::host_read(r->cpu_part[e])"),
        (5398, "const long long t0 = clock64();", "unsigned long long spins = 0;"),
        (5400, "if (clock64() - t0 > (1ll << 36)) { wait_gave_up(d.wait_diag, 2u, s_need, r->seq); break; }",
         "if (spins > maya::sycl_compat::glm::wait_reads()) { wait_gave_up(d.wait_diag, 2u, s_need, "
         "maya::sycl_compat::glm::host_read(r->seq)); break; }"),
        (5405, "((volatile const CpuAnswer*) r)->part[e]", "maya::sycl_compat::glm::host_read(r->part[e])"),
        (5420, "const long long t0 = clock64();", "unsigned long long spins = 0;"),
        (5422, "if (clock64() - t0 > (1ll << 36)) { wait_gave_up(d.wait_diag, 3u, s_need, r->seq); break; }",
         "if (spins > maya::sycl_compat::glm::wait_reads()) { wait_gave_up(d.wait_diag, 3u, s_need, "
         "maya::sycl_compat::glm::host_read(r->seq)); break; }"),
        (5428, "((volatile const CpuAnswer*) r)->part[e]", "maya::sycl_compat::glm::host_read(r->part[e])"),
        (5607, "const long long t0 = clock64();", "unsigned long long spins = 0;"),
        (5608, "while (((volatile const MoeResponse*) r)->seq != s_need) {",
         "while (maya::sycl_compat::glm::host_written(r->seq) != s_need) { ++spins;"),
        (5609, "if (clock64() - t0 > (1ll << 36)) {", "if (spins > maya::sycl_compat::glm::wait_reads()) {"),
        (5610, "wait_gave_up(d.wait_diag, 5u, s_need, ((volatile const MoeResponse*) r)->seq);",
         "wait_gave_up(d.wait_diag, 5u, s_need, maya::sycl_compat::glm::host_read(r->seq));"),
        (5617, "((volatile const MoeResponse*) r)->ptr_mask", "maya::sycl_compat::glm::host_read(r->ptr_mask)"),
        (5618, "((volatile const MoeResponse*) r)->ptr[tid]", "maya::sycl_compat::glm::host_read(r->ptr[tid])"),
        (5619, "((volatile const MoeResponse*) r)->n_upd", "maya::sycl_compat::glm::host_read(r->n_upd)"),
        (5621, "d.tab[((volatile const MoeResponse*) r)->upd_key[u]] = ((volatile const MoeResponse*) r)->upd_val[u];",
         "d.tab[maya::sycl_compat::glm::host_read(r->upd_key[u])] = maya::sycl_compat::glm::host_read(r->upd_val[u]);"),
        (5622, "((volatile const MoeResponse*) r)->cpu", "maya::sycl_compat::glm::host_read(r->cpu)"),
        (5624, "((volatile const MoeResponse*) r)->cpu_part[e]", "maya::sycl_compat::glm::host_read(r->cpu_part[e])"),
        (5632, "const long long t0 = clock64();", "unsigned long long spins = 0;"),
        (5633, "while (*(volatile unsigned int*) d.wait_seq == s_need) {",
         "while (maya::sycl_compat::glm::device_written(*d.wait_seq) == s_need) { ++spins;"),
        (5634, "if (clock64() - t0 > (1ll << 36)) { wait_gave_up(d.wait_diag, 5u, s_need, 0u); break; }",
         "if (spins > maya::sycl_compat::glm::wait_reads()) { wait_gave_up(d.wait_diag, 5u, s_need, 0u); break; }"),
        (5643, "((volatile const MoeResponse*) d.resp)->seq == s_need",
         "maya::sycl_compat::glm::host_read(((const MoeResponse*) d.resp)->seq) == s_need"),
        (5644, "((volatile const MoeResponse*) d.resp)->stream_mask",
         "maya::sycl_compat::glm::host_read(((const MoeResponse*) d.resp)->stream_mask)"),
        # (the wait for the predicted experts' copies polls a flag of device memory that another queue's copy writes)
        (8415, "if ((int) (*(volatile const unsigned int*) flag - n) >= 0) return;",
         "if ((int) (maya::sycl_compat::glm::device_written(*flag) - n) >= 0) return;"),
        # (the launching thread waits for the host's answer, then the wait kernel starts - maya_glm_sycl.h, host_gate)
        # (... and, where the caller named the plan, copies the experts to fetch itself: host_gate_fetch)
        (8367, "moe_wait_kernel<<<",
         "maya::sycl_compat::glm::host_gate_fetch(s, d, (const MoeResponse*) d.resp); moe_wait_kernel<<<"),
        (8445, "moe_fetch_kernel<<<",
         "if (maya::sycl_compat::glm::host_fetch_done(d.fetch_src)) return; if (maya::sycl_compat::glm::plain_tier_on()) "
         "{ maya::sycl_compat::glm::host_fetch_all(s, d, k, blob_bytes); return; } moe_fetch_kernel<<<"),
        # (the RAM tier in ordinary memory: no kernel reads it - the wait, then the host's copies; the predicted ones too)
        (8403, "moe_prefetch_kernel<<<",
         "if (maya::sycl_compat::glm::plain_tier_on()) { maya::sycl_compat::glm::host_prefetch(s, d, blob_bytes); return; } "
         "moe_prefetch_kernel<<<"),
        # (the predicted experts' copies: awaited by the launching thread - host_gate_pf)
        (8428, "moe_pf_wait_kernel<<<",
         "if (maya::sycl_compat::glm::host_gate_pf(s, need, flag)) return; moe_pf_wait_kernel<<<"),
        (8373, "moe_cpu_wait_streams_kernel<<<",
         "maya::sycl_compat::glm::host_gate(s, d.cpu_seq, &((const CpuAnswer*) d.cpu_ans)->seq); moe_cpu_wait_streams_kernel<<<"),
        (8383, "moe_cpu_wait_kernel<<<", "maya::sycl_compat::glm::host_gate(s, d.cpu_seq, &((const CpuAnswer*) d.cpu_ans)->seq); moe_cpu_wait_kernel<<<"),
        (8472, "moe_wait_fetch_kernel<<<",
         "if (maya::sycl_compat::glm::plain_tier_on()) { maya::sycl_compat::glm::host_fetch_hint(d.fetch_src, k, blob_bytes); "
         "moe_wait(d, n_embd, s); if (!maya::sycl_compat::glm::host_fetch_done(d.fetch_src)) "
         "maya::sycl_compat::glm::host_fetch_all(s, d, k, blob_bytes); return; } "
         "maya::sycl_compat::glm::host_gate(s, d.wait_seq, &((const MoeResponse*) d.resp)->seq); moe_wait_fetch_kernel<<<"),
        (6640, "atomicAdd(&g_argmax_nonfinite, 1u);", "(void) 0;"),
        (9272, "cudaMemcpyFromSymbol(&n, g_argmax_nonfinite, sizeof n) != cudaSuccess", "true"),
        # (the experts' gate and up launch fuses the shared expert's down product on one more row of blocks; its rows dot
        #  with a type known at run time only, so the switch pastes every type's dot into the kernel beside the routed
        #  experts' path, and that path pays: 29 spilled values against none.  Behind a call the switch leaves it - the
        #  launch, its shapes and its sums are the same)
        (1400, "}", "} __device__ __noinline__ float any_row_dot_nl(int type, const void* w, int row, const void* xq, "
                       "const float* xf, int n_in, int lane) { return any_row_dot(type, w, row, xq, xf, n_in, lane); }", True),
        (5728, "any_row_dot(sh_type, sh_down, r, sh_hq, nullptr, n_ff_sh, lane);",
         "any_row_dot_nl(sh_type, sh_down, r, sh_hq, nullptr, n_ff_sh, lane);"),
        (6036, "any_row_dot(sh_type, sh_down, r, sh_hq, nullptr, n_ff_sh, lane);",
         "any_row_dot_nl(sh_type, sh_down, r, sh_hq, nullptr, n_ff_sh, lane);"),
        # (mv()'s one-column Q6_K and Q4_K products in kernels of the vector API, the same sums bit for bit:
        #  sycl_glm_mv_q6k.cpp / sycl_glm_mv_q4k.cpp, asked in front of the launcher's kernel for the type;
        #  MAYA_GLM_INTEL_MV_Q6K / MAYA_GLM_INTEL_MV_Q4K)
        (7115, "mv_q6_k(b.j, b.n, g_skip, s)) continue;",
         "mv_q6_k(b.j, b.n, g_skip, s)) continue; if (T == 14 && maya::sycl_compat::glm::mv_q6k(b.j, b.n, g_skip, s)) "
         "continue; if (T == 12 && maya::sycl_compat::glm::mv_q4k(b.j, b.n, g_skip, s)) continue;"),
        # (hc()'s hyper-connections in three wide launches, the same sums bit for bit: sycl_glm_hc_wide.cpp, asked in
        #  front of the launcher's kernel; MAYA_GLM_INTEL_HC_WIDE)
        (7417, "hc_kernel<<<blocks, HC_THREADS, 0, s>>>(a);",
         "if (!maya::sycl_compat::glm::hc_wide(&a, s)) hc_kernel<<<blocks, HC_THREADS, 0, s>>>(a);"),
    ),
    "src/core/glm_fast_path.cu": (
        # (the RAM tier in ordinary memory - maya_glm_sycl.h, plain_tier_on: Windows' pinning budget does not size it,
        # its blocks are not the card's to read, and they are released as they were taken)
        (110, "static bool glm_pin_budget(int device, uint64_t& budget, uint64_t& usage) {",
         "static bool glm_pin_budget(int device, uint64_t& budget, uint64_t& usage) { "
         "if (maya::sycl_compat::glm::plain_tier_on()) return false;"),
        (653, "const cudaError_t e = cudaHostAlloc(p, bytes, flags);",
         "const cudaError_t e = maya::sycl_compat::glm::tier_alloc(p, bytes, flags);"),
        (658, "cudaFreeHost(p);", "maya::sycl_compat::glm::tier_free(p);"),
        # (a pinned tier in pieces no larger than one held import - maya_glm_held.h, held_piece_mb; 0 where the pages
        #  cannot be held: one block, as before)
        (2198, ": 0;", ": maya::sycl_compat::glm::held_piece_mb();"),
        # (a held tier is whole pages: its budget is the host's free blocks of 2 MiB less 2 GiB where the experts outside
        #  the VRAM pools fit in that with what the helpers' cards hold free, at what they need or the budget where they
        #  do not - maya_glm_held.h, held_budget; as it came where MAYA_GLM_RAM_GB sets it.  After remaining_layers is
        #  set: the bytes outside the pools are this part's (wsum), scaled from its MoE layers to all the parts')
        (2047, "#endif",
         "#endif\n"
         "                    remaining = total = maya::sycl_compat::glm::held_budget(\n"
         "                        total, (int64_t) (wsum * (double) std::max(1, remaining_layers) / (double) std::max(1, n_moe)));"),
        (5923, "cudaFreeHost(R.part(i));", "maya::sycl_compat::glm::tier_free(R.part(i));"),
        (2474, "RAM tier %.2f GB pinned, %lld slots", "RAM tier %.2f GB held, %lld slots"),
        # (the drive's look-ahead reads: on by default on Intel, two layers - maya_glm_sycl.h, ahead_default)
        (2520, 'if (const char* ah = getenv("MAYA_GLM_AHEAD")) F->n_ahead',
         'if (const char* ah = maya::sycl_compat::glm::ahead_default(getenv("MAYA_GLM_AHEAD"))) F->n_ahead'),
        # (the DXGI adapter that is the device: by its name - the Intel device properties carry no LUID)
        (124, "std::memcmp(&desc.AdapterLuid, prop.luid, sizeof prop.luid) == 0",
         "maya::sycl_compat::glm::same_adapter(desc, prop)"),
        (190, "#if defined(MAYA_USE_HIP)", "#if defined(MAYA_USE_SYCL)"),
        # (a disk miss's chunks sent on as they land: the fetch kernel would poll the host for each - off unless asked)
        (6808, "return v == nullptr || std::atoi(v) != 0;", "return v != nullptr && std::atoi(v) != 0;"),
        (191, "// no PTX %globaltimer on AMD", "    (void) ns;   // (Intel: no idle link state to keep awake)"),
        (192, "// a wake-up spin needs no exact timing", "#elif defined(MAYA_USE_HIP)"),
        (9160, "(unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID", "0u, 0u"),
        # (the token path's layer step: the fetch after this wait is the host's - maya_glm_sycl.h, host_gate_fetch)
        (8307, "gf::moe_wait(md, g.n_embd, s);",
         "maya::sycl_compat::glm::host_fetch_hint(md.fetch_src, g.n_exp_used, Ly.blob); gf::moe_wait(md, g.n_embd, s);"),
        # (the prompt's copy stream is named as that: its timed records do not stop the thread -
        #  include/maya/sycl_compat/copy_stream.hpp, MAYA_GLM_INTEL_COPY_RECORDS)
        (917, "cudaStreamCreateWithFlags(&F->copy, cudaStreamNonBlocking) != cudaSuccess",
         "::maya::sycl_compat::copy_stream_attach(&F->copy, "
         "cudaStreamCreateWithFlags(&F->copy, cudaStreamNonBlocking)) != cudaSuccess"),
        # (the expert helper link's RAM tier in pieces, a held block each - maya_glm_sycl.h, link_tier: maya takes one
        #  block of shared memory and registers it, which Level Zero cannot)
        (2364, "if (maya::core::hlink::wanted()) {",
         "if (maya::core::hlink::wanted()) {\n"
         "                    if ((p = maya::sycl_compat::glm::link_tier(R, n)) != nullptr) break;"),
        (2365, "const size_t bytes = (size_t) n * R.stride;", "", True),
        (2366, "if ((p = maya::core::hlink::shared_alloc(bytes)) != nullptr &&", "", True),
        (2367, "cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {", "", True),
        (2368, "R.registered = true;", "", True),
        (2369, "R.per_part = 0;", "", True),
        (2370, "break;", "", True),
        (2371, "}", "", True),
        (2372, "cudaGetLastError();", "", True),
    ),
    "src/core/glm_helper_link.cpp": (   # (the link's RAM tier block is held memory with the file the helper program
        #  inherits - maya_glm_held.h, held_shared_malloc: a card under the xe driver cannot read a memory file's
        #  pages by faulting on them)
        (1, "#include \"maya/core/glm_helper_link.hpp\"",
         "#include \"maya/core/glm_helper_link.hpp\"\n#include \"maya/sycl_compat/glm/maya_glm_sycl.h\"", True),
        (58, "int fd = -1;", "int fd = -1;\n    const char* why = nullptr;"),
        (59, 'void* p = map_fd("maya-glm-tier", bytes, fd);',
         "void* p = maya::sycl_compat::glm::held_shared_malloc(bytes, maya::sycl_compat::default_queue(), fd, &why);"),
        (60, "if (p == nullptr) return nullptr;",
         "if (p == nullptr) {\n"
         "        std::fprintf(stderr, \"glm helper link: the shared RAM tier could not be held for the card: %s\\n\", why);\n"
         "        return nullptr;\n"
         "    }"),
    ),
    "src/core/glm_model.cu": (   # (the expert helper link beside a layer split, MAYA_GLM_LINK_SPLIT=1 - maya_glm_sycl.h,
        #  link_beside_split: maya's loader stops at it, "one trunk GPU only")
        (2238, "if (maya::core::hlink::wanted()) {",
         "if (maya::core::hlink::wanted() && !maya::sycl_compat::glm::link_beside_split()) {"),
        (2243, 'if (std::strspn(h, "0123456789") != std::strlen(h)) {',
         'if (!maya::core::hlink::wanted() && std::strspn(h, "0123456789") != std::strlen(h)) {'),
        (2247, "helper = std::atoi(h);", "if (!maya::core::hlink::wanted()) helper = std::atoi(h);"),
        (2252, "if (!RemoteExperts::preflight(helper, free_gib, err)) return false;",
         "if (!maya::core::hlink::wanted() && !RemoteExperts::preflight(helper, free_gib, err)) return false;"),
    ),
    "src/core/remote_experts.cpp": (   # (a helper program is told its helper GPU by MAYA_GLM_HELPER_DEVICE of its own:
        #  with the link beside a layer split each part starts one, and the n-th stands on the n-th helper GPU)
        (1560, "// ---------------------------------------------------------------- the helper in a second program (Linux)",
         "// ---------------------------------------------------------------- the helper in a second program (Linux)\n"
         "namespace {\n"
         "// (Intel: the helper links standing in this process.  A program the lead starts inherits its environment, and with\n"
         "// the link beside a layer split (MAYA_GLM_LINK_SPLIT=1) each part starts one: the n-th hands its program the n-th\n"
         "// helper GPU.  The count is taken when a program is started and given back when its link closes.)\n"
         "std::atomic<int> g_links_standing{0};\n"
         "}  // namespace", True),
        (1631, "if (posix_spawn(&pid, exe, nullptr, nullptr, argv.data(), environ) != 0) {",
         "// (Intel: this link's program is told its helper GPU by MAYA_GLM_HELPER_DEVICE of its own; the lead's other\n"
         "    // settings as they are)\n"
         "    const char* const named = std::getenv(\"MAYA_GLM_HELPER_DEVICE\");\n"
         "    const int helper_gpu = (named != nullptr ? std::atoi(named) : 0) + g_links_standing.load();\n"
         "    const std::string helper_gpu_line = \"MAYA_GLM_HELPER_DEVICE=\" + std::to_string(helper_gpu);\n"
         "    std::vector<char*> envp;\n"
         "    for (char** e = environ; *e != nullptr; ++e)\n"
         "        if (std::strncmp(*e, \"MAYA_GLM_HELPER_DEVICE=\", 23) != 0) envp.push_back(*e);\n"
         "    envp.push_back(const_cast<char*>(helper_gpu_line.c_str()));\n"
         "    envp.push_back(nullptr);\n"
         "    if (posix_spawn(&pid, exe, nullptr, nullptr, argv.data(), envp.data()) != 0) {"),
        (1636, "child_ = (int) pid;",
         "child_ = (int) pid;\n"
         "    g_links_standing.fetch_add(1);   // (Intel: this program's number is taken until its link closes)"),
        (1643, 'over %.2f GB of shared RAM tier\\n", exe, child_, gb);',
         'over %.2f GB of shared RAM tier, on helper GPU %d\\n", exe, child_, gb, helper_gpu);'),
        (1867, "child_ = -1;",
         "if (link_) g_links_standing.fetch_sub(1);   // (Intel: the closed link's number is free again)\n"
         "    child_ = -1;"),
    ),
}
# maya-hy4's AMD-only conditions (KEEP_AMD above): AMD's device names (gcnArchName), occupancy attribute, register pins,
# RDNA3 WMMA GEMM/prefill helpers (hy4_rdna.inc / ds4_rdna_pf.inc) and the K-quants' minimum forms its ROCm build chose;
# Intel takes NVIDIA's plain side
# maya-ds4's AMD-only conditions: AMD's device names (gcnArchName), its symbol copies, its RDNA kernels and its prompt
# experts' MMQ path (ds4_iq.cu's !MAYA_DS4_IQ_ONLY blocks); and every "AMD or the CUDA peer all-reduce" condition - the
# Intel build has no peer all-reduce (one GPU; CMakeLists.txt takes DS4_CUDA_PEER_AR away), so Intel reads them false
_DS4_PEER = {"src/ds4/ds4_kernels.cu": (6195, 9135),
             "src/ds4/ds4_model.cu": (1524, 1664, 3314, 7859, 24473, 26197, 26284, 26691, 27122, 27132, 27156, 27282, 32540, 33137, 33686, 36747,
                                      37080)}
_DS4_AMD = {"src/ds4/ds4_kernels.cu": (2258, 7625, 7996, 8447, 8471, 8668),
            # (the EXL3 kernels maya-ds4 runs: AMD's byte-sum / permute / funnel-shift builtins, its packed 16-bit
            #  multiplies, its address-space cast, its gfx11 prompt kernels - Intel takes CUDA's plain forms there and
            #  AMD's portable kernels everywhere else, its per-arch choices answered "not that arch": maya_ds4_sycl.h)
            "src/kernels/cuda/exl3.cu": (101, 112, 138, 174, 193, 498, 4794, 4934, 6301, 6790, 6818, 7118),
            "src/ds4/ds4_gguf.cu": (37, 1461, 1601),
            "src/ds4/ds4_model.cu": (2620, 3413, 5749, 5881, 5914, 5928, 6029, 7934, 7941, 8047, 8235, 9148, 9188,
                                     9247, 9280, 10767, 13246, 13564, 22547, 27436, 27510, 28469, 28558, 33192)}
KEEP_AMD.update({"src/hy4/hy4_kernels.cu": (860, 2923, 5124, 5142, 7838, 9213, 13108),
                 "src/hy4/hy4_kernels.cuh": (622,),
                 "src/hy4/hy4_model.cu": (769, 778, 2793, 5186, 5307, 7029, 8003, 8175, 9258, 10753, 13293, 13307, 13922, 14081, 14271, 14993, 15895, 16912, 17108, 17487),
                 "src/hy4/hy4_vision.cu": (427, 456, 768, 797, 811),
                 "src/ds4/ds4_iq.cu": (3, 17, 568, 586, 2328, 2360, 3168, 3180, 3275, 3420, 3449, 3680, 3899, 3908, 3914, 3980, 4418, 4463, 4507, 4550, 4679, 4887, 4891, 4906, 5202, 5312, 5370)})
for _f in sorted(set(_DS4_PEER) | set(_DS4_AMD)):
    KEEP_AMD[_f] = tuple(sorted(_DS4_PEER.get(_f, ()) + _DS4_AMD.get(_f, ())))


def patch_sites(lines: list, name: str) -> dict:
    """The line each LINE_PATCH entry of `name` patches, found by its text: where every line of the file that holds
    the text is named (once, or by several entries), those lines in order - wherever they are now, the entry's
    number is a hint; where the text is on other lines too, the entry's own number, which must hold it."""
    by_text = {}
    for n, old, *_ in LINE_PATCH[name]:
        by_text.setdefault(old, []).append(n)
    site = {}
    for old, hints in by_text.items():
        occ = [i + 1 for i, cur in enumerate(lines) if old in cur]
        if len(occ) == len(hints):
            site.update({(h, old): n for h, n in zip(sorted(hints), occ)})
            continue
        for h in hints:
            if not (0 < h <= len(lines) and old in lines[h - 1]):
                raise ValueError(f"{name}:{h}: LINE_PATCH expects '{old}' there (the file holds it on lines "
                                 f"{occ[:12]}, the table names {sorted(hints)}: a line moved - give its new number)")
            site[(h, old)] = h
    if len(set(site.values())) != len(site):
        raise ValueError(f"{name}: two LINE_PATCH entries find the same line")
    return site


def line_patch(t: str, name: str) -> str:
    lines = t.split("\n")
    site = patch_sites(lines, name)
    for n, old, new, *whole in LINE_PATCH[name]:
        n = site[(n, old)]
        cur = lines[n - 1]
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
    if "pdl_launch" in t or "raw_launch" in t:
        t = pdl_calls(t, name)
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
           '    __shared__ __align__(16) half2 w[A < B ? A : B];\n'
           '    alignas(16) __shared__ float p[16 * 40];\n}\n'
           '// not a launch: k<<<1, 2>>>(x)\n'
           'void f() {\n    k<<<(n + T - 1) / T, T, 0, (cudaStream_t) s>>>(x);\n    ns::kk<4, true><<<g, dim3(8, 8),\n'
           '        bytes, st>>>(x,\n        y);\n    k<<<1, T>>>(x);\n}\n'
           '#if !defined(MAYA_USE_HIP)\n#elif defined(__HIPCC__) && defined(__GFX11__)\n#endif\n')
    want = ('__global__ void k(float* x) {\n'
            '    MAYA_SHARED_AS_(auto& smem_maya_dyn, ::maya::sycl_compat::DynShared); float* const smem = (float*) '
            '&smem_maya_dyn.b[0];   // a, b\n'
            '    MAYA_SHARED_AS_(auto& acc, float[N]); MAYA_SHARED_AS_(auto& s2, float[2 * M][K]);\n'
            '    MAYA_SHARED_AS_(auto& flag, int);\n'
            '    MAYA_SHARED_AS_(auto& w, half2[A < B ? A : B]);\n'
            '    MAYA_SHARED_AS_(auto& p, float[16 * 40]);\n}\n'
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
        one = None
        if os.path.isfile(os.path.join(a.root, d)):          # (a file alone: only it, into its folder's copy)
            d, one = os.path.dirname(d), os.path.basename(d)
        sd, od = os.path.join(a.root, d), os.path.join(a.out, d)
        os.makedirs(od, exist_ok=True)
        for fn in ([one] if one else sorted(os.listdir(sd))):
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
