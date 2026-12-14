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
    """s cut at its top-level commas (a template's argument list - `<` right after a name - is not top level)."""
    out, depth, angle, cur = [], 0, 0, []
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "<" and i > 0 and (s[i - 1].isalnum() or s[i - 1] == "_") and s[i + 1:i + 2] not in ("<", "="):
            angle += 1
        elif ch == ">" and angle > 0 and s[i + 1:i + 2] != "=":
            angle -= 1
        if ch == "," and depth == 0 and angle == 0:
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
        # (an argument with a comma of its own - a template's arguments - goes into the macro in parentheses)
        args = [flat(x) for x in split_top(t[a + 3:b])]
        args = [f"({x})" if len(split_top(x.replace("<", " < "))) > 1 else x for x in args]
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


PDL = re.compile(r"\b(?:pdl|raw)_launch\s*\(")   # (raw_launch: MAYA_DS4_GRAPHS' plain launch sites, the same arguments)


def pdl_calls(t: str, name: str) -> str:
    """maya-ds4's pdl_launch(kernel, grid, block, bytes, stream, args...) (src/ds4/ds4_pdl.cuh: a dependent launch on
    CUDA, a plain one elsewhere) as the plain launch it is on Intel - kernel<<<grid, block, bytes, stream>>>(args...),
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


KERNEL_DIRS = ("src/kernels/cuda", "src/prefill", "include/maya/kernels",
               # (maya-hy4 and the ds4_iq kernels it runs on: AMD's side of a "not NVIDIA" condition is the plain C++ or
               #  "no tensor cores" one in host and kernel code alike - Intel's too, unless the line is AMD's alone)
               "src/hy4", "src/ds4")
# host files whose every "AMD" condition is "not NVIDIA's API" (CUDA's virtual memory calls, ...): read as the kernels'
PORTABLE_FILES = ("src/core/expert_cache.cpp", "include/maya/core/expert_cache.hpp")
GUARD_LINE = re.compile(r"^[ \t]*#[ \t]*(?:if|elif|ifdef|ifndef)\b.*$", re.M)
AMD_ONLY = re.compile(r"gfx|GFX|HIPBLASLT|MAYA_HIP_|BPERMUTE|udmabuf|kfd_|_WIN32|__linux__")
# a table in device memory with its values in the source (`__device__ int8_t t[16] = {`): a constant on Intel
DEVICE_TABLE = re.compile(r"^__device__[ \t]+(?:__align__[ \t]*\((\d+)\)[ \t]*)?(?=[^\n;]*\[[^\]\n]*\][ \t]*=[ \t]*\{)", re.M)


# kernel-folder conditions that stay AMD's (whole AMD kernels and AMD API calls behind a plain MAYA_USE_HIP): by line,
# checked to be such a condition - a source that moved stops the pass instead of changing what Intel compiles
KEEP_AMD = {"src/kernels/cuda/glm_batch.cu": (384, 2102, 3026, 3037, 3452), "src/kernels/cuda/glmd_batch.cu": (1691, 1883),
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
        (2642, "__device__ unsigned g_top1_done = 0;",
         "#define g_top1_done (::maya::sycl_compat::hy4::top1_done.get())", True),
        (2643, "__device__ float g_top1_part[kTop1Blocks * 3];",
         "#define g_top1_part (::maya::sycl_compat::hy4::top1_part.get())", True),
        # (the DFly2 drafter's 8-wide prefix: a sub-group shuffle inside `if (tid < 8)` is undefined in SYCL - the
        #  whole first sub-group runs the branch, lanes 8+ add zeros and write nothing)
        (3221, "if (tid < 8) {", "if (tid < 32) {"),
        (3222, "int wa = s_warp[tid];", "int wa = tid < 8 ? s_warp[tid] : 0;"),
        (3235, "s_warp[tid] = wa - s_warp[tid];", "if (tid < 8) s_warp[tid] = wa - s_warp[tid];"),
        (4170, "__device__ unsigned g_wait_timeouts = 0;",
         "#define g_wait_timeouts (::maya::sycl_compat::hy4::wait_timeouts.get())", True),
        (4402, "cudaMemcpyFromSymbol(&n, g_wait_timeouts, sizeof n) != cudaSuccess", "true"),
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
        (226, "__builtin_cpu_supports(\"f16c\") && __builtin_cpu_supports(\"avx2\")",
         "::maya::sycl_compat::hy4::cpu_f16c_avx2()"),
    ),
    "src/hy4/hy4_model.cu": (   # (the PCI fields: no Intel answer; Linux's APU carve-out reading: a discrete card's is 0)
        (2331, "(double) gpu_own_free(pr.pciDomainID, pr.pciBusID, pr.pciDeviceID)", "0.0"),
        (6745, "(unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID", "0u, 0u"),
        (12977, "(unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID", "0u, 0u"),
        # (the prompt route: its turns timed while the CPU lane's 4-bit copies are on trial too - no hold of 64 chunks
        #  of turns; and two windows settle where both put this PC's chunks clearly on one side of the break-even:
        #  include/maya/sycl_compat/hy4/maya_hy4_sycl.h, route_clear)
        (6908, "&& (!q4x_open || r.wait_calls > 64LL * g.n_layer);", "&& (q4x_open || true);"),
        (6931, "steady = steady && std::fabs(be[gi] - r.prev_be[gi]) <= 0.08 * r.prev_be[gi];",
         "steady = steady && (std::fabs(be[gi] - r.prev_be[gi]) <= 0.08 * r.prev_be[gi] || "
         "::maya::sycl_compat::hy4::route_clear(r.n_ent, (double) r.c_lane, r.mb_str[gi], (double) r.c_str[gi], "
         "be[gi], r.prev_be[gi]));"),
    ),
    "src/ds4/ds4_model.cu": (   # (DS4_AR_P2P: peer access asked of the driver, src/ds4/ds4_peer_cuda_compat.cuh -
                                #  the compat layer answers no for every pair)
        (2884, "cudaDeviceCanAccessPeer(&can", "ds4_can_access_peer(&can"),
        (2891, "cudaDeviceCanAccessPeer(&can", "ds4_can_access_peer(&can"),
        (2968, "cudaDeviceEnablePeerAccess(b.home, 0)", "ds4_enable_peer_access(b.home, 0)"),
    ),
    "src/ds4/ds4_kernels.cu": (
        # (MAYA_DS4_GRAPHS' launch hook for glm_fast.cu's moe_win_group launches a kernel by its address,
        #  cudaLaunchKernel: not on Intel - the hook is not installed, glm_fast.cu takes its plain launch)
        (108, "Glmf_Hook_Install() { glmf_install_launch_hook(&glmf_hook); }", "Glmf_Hook_Install() {}"),
        # (DS4_PROMPT_F16's count of values that are not finite: a counter in device memory, no Intel form yet - the
        #  count reads 0)
        (4809, "if (count_bad && c < n && !isfinite(v)) atomicAdd(&g_widen_bad, 1ull);", "(void) count_bad;"),
        (4821, "hipMemcpyFromSymbol(&bad, HIP_SYMBOL(g_widen_bad), sizeof bad) != hipSuccess", "true"),
        (4822, "(void) hipMemcpyToSymbol(HIP_SYMBOL(g_widen_bad), &zero, sizeof zero);", "(void) zero;"),
        # (the prompt attention's WMMA kernels, a kernel through a pointer: never on Intel - attn_wmma_now is AMD's,
        #  KEEP_AMD - so the call is not made)
        (5547, "pdl_launch(kern, dim3(heads / (16 * g), T), kThreads * g, 0, s, q, win, (const uint8_t*) ckv, sel, sel_stride, a,",
         "                (void) kern, (void) g;", True),
        (5548, "sink, heads, scale, out);", "", True),
    ),
    "src/ds4/ds4_iq.cu": (   # (the gate / up's PAIR form: on Intel not RW 1's bits - IQ3_XXS's token form against its
                             #  window form, hy4_experts_test; IQ2_XXS's h against DS4_LANE_PARITY's CPU rows,
                             #  ds4_gguf_test --parity, 17779 of 23040 at D 5120, 0 with MAYA_IQ_GU_PAIR=0 - so every
                             #  gate / up takes RW 1)
        (2121, "(T == kIQ2_XXS || (T == kIQ3_XXS && NE == 1))", "(false)"),
        # (lanes_sum: IGC's SubGroupReductionPattern makes a chain of xor shuffles and adds a sub-group reduction of
        #  its own order - for 16-lane rows (RW 2, 4) xor 1, 2, 4, 8, not the 8, 4, 2, 1 written: every down row's
        #  parts matched that order and not CUDA's in ds4_gguf_test --parity on 0000:43:00.0; the bits shuffled as an
        #  integer, the chain keeps its order - maya_ds4_sycl.h ds4_lane_xor_bits)
        (868, "v += maya_lane_xor<16>(v);", "v += ds4_lane_xor_bits<16>(v);"),
        (869, "v += maya_lane_xor<8>(v);", "v += ds4_lane_xor_bits<8>(v);"),
        (870, "v += maya_lane_xor<4>(v);", "v += ds4_lane_xor_bits<4>(v);"),
        (871, "v += maya_lane_xor<2>(v);", "v += ds4_lane_xor_bits<2>(v);"),
        (872, "v += maya_lane_xor<1>(v);", "v += ds4_lane_xor_bits<1>(v);"),
        # (the prompt sets' light kernels: their int8 dots on the hardware's dp4a, the same integers; DS4_XMX_LIGHT=0
        #  the compat layer's __dp4a as before - include/maya/sycl_compat/ds4/ds4_xmx_light.h)
        (539, "return __dp4a(a, b, c);", "return ::maya::sycl_compat::ds4::light_dp4a<HW>(a, b, c);"),
        (2300, "constexpr bool kLightHw = false; bool light_hw() { return kLightHw; }",
         "constexpr bool kLightHw = true; bool light_hw() { return ::maya::sycl_compat::ds4::xmx_light_on(); }"),
        # (the prompt sets of 17-63 rows, IQ1_S: ds4_xmx_tiles.h's sub-groups, the same bits; DS4_XMX_TILES=0 set_kernel)
        (25, "// rocWMMA (the prompt sets on RDNA 3 / 4's matrix cores)", "#include \"maya/sycl_compat/ds4/ds4_xmx_tiles.h\"",
         True),
        (2260, "if (a.max_rows <= 16) {   // (a block of 64 rows", "if (DS4_XMX_TILES_TRY()) return; if (a.max_rows <= 16) {   // (a block of 64 rows"),
    ),
    "src/program/generate.cpp": (   # (the start's plain line: how the model is held)
        (1150, "const auto st = model.fast_stats();",
         "const auto st = model.fast_stats(); maya::sycl_compat::glm::held_line(model);"),
    ),
    "src/prefill/prefill.cpp": (   # (the products' entry points: src/platform/sycl_glm_prompt_q8.cpp, not the stub set)
        (44, "#ifndef MAYA_PREFILL_MMQ", "#if 0   // (Intel: src/platform/sycl_glm_prompt_q8.cpp)", True),
    ),
    "src/core/glm_prefill.cu": (   # (the setup's "not built" exit: the Intel build has its own products)
        (1331, "if (!mmq::built()) {", "if (false) {"),
        # (--prefill auto: the largest chunk that keeps the minimum prestage slots, as glm-dsa on one GPU - not the
        # largest beside a whole prestage ring; maya_glm_sycl.h, big_chunk)
        (1562, "if (g_.arch == GlmArch::GlmDsa && n_parts_ == 1 && !ring_set && ring_max > kPreMinSlots)",
         "if ((g_.arch == GlmArch::GlmDsa || maya::sycl_compat::glm::big_chunk()) && n_parts_ == 1 && !ring_set && "
         "ring_max > kPreMinSlots)"),
        # (the prompt path's CPU lane: off on Linux unless asked - maya_glm_sycl.h, prefill_cpu_on)
        (3086, "return v == nullptr || std::atoi(v) != 0;", "return maya::sycl_compat::glm::prefill_cpu_on(v);"),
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
        (3448, "mla_attn_kernel<<<grid, 256, kF32Smem, s>>>(",
         "if (maya::sycl_compat::glm::prompt_attn(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, T, ctx, s, lat_q8)) "
         "return; mla_attn_kernel<<<grid, 256, kF32Smem, s>>>("),
    ),
    "src/kernels/cuda/glm_fast.cu": (   # (a counter in device memory: no Intel form yet - the count reads 0)
        # (the waits for the host's answers: the polled value read from memory at every poll)
        (5370, "while (r->seq != s_need) {", "while (maya::sycl_compat::glm::host_written(r->seq) != s_need) {"),
        (5399, "while (r->seq != s_need) {", "while (maya::sycl_compat::glm::host_written(r->seq) != s_need) {"),
        (5421, "while (r->seq != s_need) {", "while (maya::sycl_compat::glm::host_written(r->seq) != s_need) {"),
        (5477, "while (((r->ready[i] >> bit) & 1u) == 0u) {",
         "while (((maya::sycl_compat::glm::host_written(r->ready[i]) >> bit) & 1u) == 0u) {"),
        (5670, "while (a->seq != s_need) {", "while (maya::sycl_compat::glm::host_written(a->seq) != s_need) {"),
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
    ),
    "src/core/glm_fast_path.cu": (
        # (the RAM tier in ordinary memory - maya_glm_sycl.h, plain_tier_on: Windows' pinning budget does not size it,
        # its blocks are not the card's to read, and they are released as they were taken)
        (109, "static bool glm_pin_budget(int device, uint64_t& budget, uint64_t& usage) {",
         "static bool glm_pin_budget(int device, uint64_t& budget, uint64_t& usage) { "
         "if (maya::sycl_compat::glm::plain_tier_on()) return false;"),
        (671, "const cudaError_t e = cudaHostAlloc(p, bytes, flags);",
         "const cudaError_t e = maya::sycl_compat::glm::tier_alloc(p, bytes, flags);"),
        (676, "cudaFreeHost(p);", "maya::sycl_compat::glm::tier_free(p);"),
        (5611, "cudaFreeHost(R.part(i));", "maya::sycl_compat::glm::tier_free(R.part(i));"),
        (2462, "RAM tier %.2f GB pinned, %lld slots", "RAM tier %.2f GB held, %lld slots"),
        # (the drive's look-ahead reads: on by default on Intel, two layers - maya_glm_sycl.h, ahead_default)
        (2508, 'if (const char* ah = getenv("MAYA_GLM_AHEAD")) F->n_ahead',
         'if (const char* ah = maya::sycl_compat::glm::ahead_default(getenv("MAYA_GLM_AHEAD"))) F->n_ahead'),
        # (the DXGI adapter that is the device: by its name - the Intel device properties carry no LUID)
        (123, "std::memcmp(&desc.AdapterLuid, prop.luid, sizeof prop.luid) == 0",
         "maya::sycl_compat::glm::same_adapter(desc, prop)"),
        (189, "#if defined(MAYA_USE_HIP)", "#if defined(MAYA_USE_SYCL)"),
        # (a disk miss's chunks sent on as they land: the fetch kernel would poll the host for each - off unless asked)
        (6486, "return v == nullptr || std::atoi(v) != 0;", "return v != nullptr && std::atoi(v) != 0;"),
        (190, "// no PTX %globaltimer on AMD", "    (void) ns;   // (Intel: no idle link state to keep awake)"),
        (191, "// a wake-up spin needs no exact timing", "#elif defined(MAYA_USE_HIP)"),
        (8815, "(unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID", "0u, 0u"),
        # (the token path's layer step: the fetch after this wait is the host's - maya_glm_sycl.h, host_gate_fetch)
        (7962, "gf::moe_wait(md, g.n_embd, s);",
         "maya::sycl_compat::glm::host_fetch_hint(md.fetch_src, g.n_exp_used, Ly.blob); gf::moe_wait(md, g.n_embd, s);"),
    ),
}
# maya-hy4's AMD-only conditions (KEEP_AMD above): AMD's device names (gcnArchName), occupancy attribute, register pins,
# RDNA3 WMMA GEMM/prefill helpers (hy4_rdna.inc / ds4_rdna_pf.inc) and the K-quants' minimum forms its ROCm build chose;
# Intel takes NVIDIA's plain side
KEEP_AMD.update({"src/hy4/hy4_kernels.cu": (1292, 2544, 3558, 4152, 4728),
                 "src/hy4/hy4_kernels.cuh": (363,),
                 "src/hy4/hy4_model.cu": (639, 2054, 3589, 3706, 8287),
                 "src/hy4/hy4_vision.cu": (410, 439, 731, 760, 774),
                 "src/ds4/ds4_iq.cu": (3, 12, 516, 534, 2203, 2232, 2238, 2556, 2744, 3052, 3162, 3219)})
# maya-ds4's: the indexer's sdot4 kernel and its dispatch (gfx906), the prompt attention's WMMA choice (gfx11 / gfx12);
# the HIP names the peer all-reduce uses, as on CUDA (cuda names the compat layer answers)
KEEP_AMD.update({"src/ds4/ds4_kernels.cu": (1673, 5030, 5451, 5475), "src/ds4/ds4_peer_cuda_compat.cuh": (3,),
                 # (the AMD prompt sets - MMQ, RDNA 4's fused int8 experts - and their scopes: ds4_iq.cu 12, 2744, 3052,
                 #  3162, 3219 above, ds4_iq.cuh 112, ds4_model.cu 7418)
                 "src/ds4/ds4_iq.cuh": (112,),
                 # (maya-ds4's host defaults tuned for AMD - the router gate's BF16 3354, DS4_AR2 off 19631, fat_ready 6264,
                 #  kHcStream 1838, skip_unpicked 6731, #809's reach 2875, the APU check 9345, the gfx103 / gfx11 and
                 #  DS4_PROMPT_F16 family 3946 5881 6190 5770 6228 23318; vision's cuBLAS at load 422): CUDA's on Intel
                 "src/ds4/ds4_model.cu": (3354, 19631, 6264, 1838, 6731, 7418, 2875, 9345, 3946, 5881, 6190, 5770, 6228,
                                          23318),
                 "src/ds4/ds4_vision.cu": (422,),
                 # (DS4_LANE_PARITY's switch: CUDA's - read from the environment, off by default; its exp and sums are
                 #  plain IEEE operations, ds4_par_exp.h, which Intel's device compiles as the host does)
                 "src/ds4/ds4_gguf.cu": (525,)})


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
