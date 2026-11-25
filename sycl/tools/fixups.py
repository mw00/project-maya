#!/usr/bin/env python3
"""Hand fixes on top of the SYCLomatic output (sycl/tools/migrate.sh). Idempotent: re-run after every re-migration.

Each entry is a thing dpct 2025.3 got wrong or could not do, with the reason. The CUDA sources are never touched.
"""
import pathlib, re
root = pathlib.Path(__file__).resolve().parents[1]
changed = 0

def edit(rel, fn):
    global changed
    p = root / rel
    if not p.exists():
        return
    s = p.read_text()
    t = fn(s)
    if t != s:
        p.write_text(t); changed += 1; print("  fixed", rel)

def sub(pattern, repl, flags=0):
    return lambda s: re.sub(pattern, repl, s, flags=flags)

def all_sources():
    return [str(p.relative_to(root)) for p in (root / "src").rglob("*.cpp")]

# 1. cudaMemcpy / cudaMemset are synchronous. dpct emits `q.memcpy(...)` with no wait where the host buffer is
#    pageable ("call wait() if needed"), so a caller that reuses such a buffer would race the copy. Every queue
#    memcpy, memset and fill that is not already waited on gets its .wait() back.
def wait_queue_copies(s):
    out, i = [], 0
    for m in re.finditer(r"(q_ct1|dpct::get_in_order_queue\(\))\.(memcpy|memset|fill)\(", s):
        if m.start() < i:
            continue
        q, depth = m.end(), 1
        while q < len(s) and depth:
            depth += (s[q] == "(") - (s[q] == ")")
            q += 1
        out.append(s[i:q])
        i = q
        if not s.startswith(".wait()", q):
            out.append(".wait()")
    out.append(s[i:])
    return "".join(out)
for rel in all_sources():
    edit(rel, wait_queue_copies)

# 2. DPCT1009: cudaGetErrorString(e) came out as get_error_string_dummy(e), a placeholder that prints nothing useful.
for rel in all_sources():
    edit(rel, sub(r"get_error_string_dummy\(\w+\)", '"SYCL error (its message is on stderr above)"'))

# 3. DPCT1009: dpct emptied `check(cudaError_t e, ...)`, whose body compared against cudaSuccess and printed
#    cudaGetErrorString(e). Nothing was checked any more, so a failed copy or allocation went unnoticed and a parity
#    test could still print its OK line. The CUDA semantics come back: err0 is 0 on success.
CHECK_BODY = ('void check(dpct::err0 e, const char *what) {\n'
              '    if (e != 0) {\n'
              '        std::fprintf(stderr, "%s: SYCL error %d (its message is on stderr above)\\n", what, (int) e);\n'
              '        std::exit(1);\n'
              '    }\n'
              '}')
for rel in all_sources():
    edit(rel, sub(r"void check\(dpct::err0 e, const char \*what\) \{\n\}", lambda m: CHECK_BODY))   # a callable: no template escapes

# 4. A program that finds no GPU. dpct's first migrated CUDA call asks for the default device, and the SYCL runtime
#    aborts with a core dump and "No device of requested type available", naming neither ONEAPI_DEVICE_SELECTOR nor the
#    GPUs of the PC. maya::gpuport::require_gpu() answers first (sycl/include/maya/sycl_queue.hpp).
def require_gpu_in_main(s):
    if "int main(" not in s or "gpuport::require_gpu(" in s:
        return s
    m = re.search(r"^int main\(([^)]*)\)\s*(?:try\s*)?\{\n", s, re.M)
    if not m:
        return s
    who = "argv[0]" if "argv" in m.group(1) else '"maya"'
    s = s[:m.end()] + f"    maya::gpuport::require_gpu({who});\n" + s[m.end():]
    return s.replace("#include <dpct/dpct.hpp>\n", '#include <dpct/dpct.hpp>\n#include "maya/sycl_queue.hpp"\n', 1)
for rel in all_sources():
    edit(rel, require_gpu_in_main)

print(f"fixups: {changed} file(s) changed")
