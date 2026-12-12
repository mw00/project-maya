#!/usr/bin/env python3
"""Hand fixes on top of the SYCLomatic output (sycl/tools/migrate.sh). Idempotent: re-run after every re-migration.

Each pass is a thing dpct 2025.3 got wrong or could not do, with the reason. The CUDA sources are never touched. Most of
the reasons were learned the hard way in Strata's port of the same kernels (Strata/sycl/tools/fixups.py) and are
carried over here; the others came from compiling and running maya's twins.

    sycl/tools/fixups.py [<twin path under sycl/>...]     every twin, or only the ones named
"""
import bisect, pathlib, re, sys
from typing import Any, Callable, Iterator
root = pathlib.Path(__file__).resolve().parents[1]
changed = set()

def edit(rel, fn):
    global changed
    if only and rel not in only and rel not in ("include/dpct/dpct.hpp", "include/dpct/device.hpp"):
        return
    p = root / rel
    if not p.exists():
        return
    s = p.read_text()
    t = fn(s)
    if t != s:
        if len(t) - len(s) > max(len(s) // 2, 8192):
            # No hand fix adds half a file again, nor 8 KB: that is a rewrite repeating text (a span bug in a helper,
            # which once grew twins to gigabytes a pass at a time). A pass inserts hundreds of bytes per site.
            raise SystemExit(f"fixups: {rel} would grow from {len(s)} to {len(t)} bytes (rule at line {sys._getframe(1).f_lineno})")
        if p.is_symlink():
            # A header the tool left as maya's file is a link, not a copy (migrate.sh). A rule that changes it gives the
            # twin its own copy: maya's file stays as it is.
            p.unlink()
        p.write_text(t); changed.add(rel); print("  fixed", rel)

def sub(pattern: str, repl: str | Callable[[re.Match[str]], str], flags: int = 0):
    return lambda s: re.sub(pattern, repl, s, flags=flags)

def replaced(old: str, new: str) -> Callable[[str], str]:
    """A rule for edit() that turns every old into new. Once applied there is nothing to do; a text that holds neither
    means the tool's output changed under the rule, and that is an error: a rule that matches nothing is removed, not
    left to miss quietly. What the rule writes may hold what it reads (`q_of(nullptr)->f(nullptr)` holds
    `f(nullptr)`): that is put out of the way first, or every run would wrap it once more."""
    keep = "\0"                                             # no source file holds a NUL
    if not new or new in old:
        raise SystemExit(f"fixups: replaced({old[:70]!r}, {new[:70]!r}): what it writes is empty or part of what it "
                         "reads, so the rule can never apply: take more of the text into both sides, or delete with sub()")

    def rule(s):
        if old not in s and new not in s:
            raise SystemExit(f"fixups: neither {old!r} nor what it becomes is in the twin: the rule is stale")
        return s.replace(new, keep).replace(old, new).replace(keep, new)
    return rule

def all_sources():
    out = []
    for p in (root / "src").rglob("*"):
        rel = str(p.relative_to(root))
        if only and rel not in only:
            continue
        if p.suffix == ".cpp" or p.name.endswith(".dp.hpp"):                  # the twins, and the kernel-local
            out.append(rel)                                                    # headers the tool migrated
        elif (p.suffix in (".h", ".hpp", ".inc") and p.is_file() and not p.is_symlink()
              and "#include <dpct/dpct.hpp>" in p.read_text(errors="replace")[:600]):
            out.append(rel)                # one it migrated under its own name (ds4_par_exp.h): the tool's text too
    return out

def code_spans(s):
    """The [start, end) spans of s that are code. The comments are left out on purpose: they quote the CUDA source."""
    spans, i, start, n = [], 0, 0, len(s)
    while i < n:
        c = s[i]
        if s.startswith("//", i):
            spans.append((start, i))
            j = s.find("\n", i)
            i, start = (n, n) if j < 0 else (j, j)
        elif s.startswith("/*", i):
            spans.append((start, i))
            j = s.find("*/", i + 2)
            i, start = (n, n) if j < 0 else (j + 2, j + 2)
        elif c == '"' or (c == "'" and (i == 0 or not re.match(r"[\w.)]", s[i - 1]))):   # a literal, not 1'000
            j = i + 1
            while j < n and s[j] != c:
                j += 2 if s[j] == "\\" else 1
            i = j + 1
        else:
            i += 1
    spans.append((start, n))
    return [(a, b) for a, b in spans if a < b]

def opens_literal(code: str, i: int) -> bool:
    """Whether a string or character literal opens at i. A ' after a word character, a dot or a closing bracket is
    none: 1'000, as code_spans reads it."""
    return code[i] == '"' or (code[i] == "'" and (i == 0 or not re.match(r"[\w.)]", code[i - 1])))

def literal_end(code: str, i: int) -> int:
    """The index of the quote that closes the literal opening at i; of a literal nothing closes, the text's end."""
    j = i + 1
    while j < len(code):
        if code[j] == "\\":
            j += 2
        elif code[j] == code[i]:
            return j
        else:
            j += 1
    return len(code) - 1

CAPABILITY = 610          # what sycl/tools/fixups.py pass 2 makes the vendored dpct.hpp say
# Defined in the port's build, as far as the sources test it: SYCL, a release build, and the platform's own names
# (what icpx -dM -E -x c++ /dev/null lists on the port's target, Linux x86-64).  Without __linux__ here every
# Linux-only block of maya's host code was dead to the rules (26 conditionals: sysfs, mmap, the CPU pinning), and a
# CUDA call inside one stayed as it was (glm_fast_path's cudaDeviceGetPCIBusId).
DEFINED = {"SYCL_LANGUAGE_VERSION", "NDEBUG", "__linux__", "__unix__", "__x86_64__", "__amd64__", "__gnu_linux__"}
# Defined in the device pass alone (not in the host pass): a block under it is compiled in one pass or the other,
# whichever way the condition goes, so both of its branches are live for the rules.
EITHER = {"__SYCL_DEVICE_ONLY__"}

def condition_value(cond):
    """The truth of an #if condition under the port's configuration: capability 610, no HIP, SYCL. None when the
    condition uses something this cannot decide, and such a line then counts as live, so that no rule skips it on a
    guess."""
    e = re.sub(r"//.*", "", cond)
    e = re.sub(r"/\*.*?\*/", "", e, flags=re.S)
    e = re.sub(r"__has_builtin\s*\(\s*\w+\s*\)", "0", e)                  # none of AMD's or NVIDIA's builtins
    if re.search(r"(?<![\w.])(?:" + "|".join(EITHER) + r")(?![\w])", e):     # spelled bare or in defined()
        return None
    e = re.sub(r"defined\s*\(?\s*(\w+)\s*\)?", lambda m: str(int(m.group(1) in DEFINED or m.group(1) == "DPCT_COMPATIBILITY_TEMP")), e)
    e = re.sub(r"(?<![\w.])(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", e)
    e = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(CAPABILITY if m.group(1) == "DPCT_COMPATIBILITY_TEMP" else 0), e)
    e = re.sub(r"(?<![!<>=])=(?!=)", "==", e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    if re.search(r"\d\s*\(", e):                                  # a macro called with arguments: not modelled
        return None
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:                                        # an expression this does not model
        return None

def dead_line_spans(s):
    """The [start, end) spans of the lines the preprocessor takes out (directives included) under the port's
    configuration: the AMD build's code, the tensor-core branches, anything behind an undecidable condition's sibling."""
    stack, dead, at, n = [], [], 0, len(s)
    while at < n:
        end = s.find("\n", at)
        end = n if end < 0 else end
        start = at
        while end < n and s[end - 1] == "\\":                 # a directive continued with a backslash is one condition
            end = s.find("\n", end + 1)
            end = n if end < 0 else end
        line = s[start:end].replace("\\\n", " ")
        m = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", line)
        if m:
            kind, rest = m.groups()
            if kind in ("if", "ifdef", "ifndef"):
                if kind == "if":
                    v = condition_value(rest)
                else:                                   # the name alone: a comment after it is not part of it
                    found = re.match(r"\s*(\w+)?", rest)          # it matches any text; the name may be absent
                    name = (found.group(1) if found else None) or ""
                    v = None if name in EITHER else name in DEFINED or name == "DPCT_COMPATIBILITY_TEMP"
                if kind == "ifndef":
                    v = None if v is None else not v
                stack.append([v, v is True])       # [is this branch live, did an earlier branch fire]
            elif kind == "elif" and stack:
                stack[-1] = [False if stack[-1][1] else condition_value(rest), stack[-1][1]]
            elif kind == "else" and stack:
                stack[-1] = [False if stack[-1][1] else True, True]
            elif kind == "endif" and stack:
                stack.pop()
            live = False
        else:
            live = all(v is not False for v, _ in stack)
        if not live:
            dead.append((start, end))
        at = end + 1
    return dead

_live_spans = {}

def live_code_spans(s):
    """The [start, end) spans of s that are code and survive the preprocessor. Comments are left out on purpose (they
    quote the CUDA source), and so is what the port never compiles: a rewriter has no business there. A pass asks
    for the spans of one text a dozen times; they are kept by content, so that is computed once."""
    spans = _live_spans.get(s)
    if spans is not None:
        return spans
    dead, out, j = dead_line_spans(s), [], 0
    for a, b in code_spans(s):                             # both lists are sorted and disjoint: one walk subtracts them
        if a >= b:
            continue
        while j < len(dead) and dead[j][1] <= a:
            j += 1
        k, start = j, a
        while k < len(dead) and dead[k][0] < b:
            if start < dead[k][0]:
                out.append((start, dead[k][0]))
            start, k = max(start, dead[k][1]), k + 1
        if start < b:
            out.append((start, b))
    if len(_live_spans) >= 64:
        _live_spans.clear()
    _live_spans[s] = out
    return out

def over_code(s, fn):
    """fn over the live code of s; everything else is kept as it is."""
    out, at = [], 0
    for a, b in live_code_spans(s):
        out.append(s[at:a])
        out.append(fn(s[a:b]))
        at = b
    out.append(s[at:])
    return "".join(out)

def call_arguments(s, open_paren):
    depth, lists, args, begin, k = 0, 0, [], open_paren + 1, open_paren
    while True:
        c = s[k]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                args.append(s[begin:k].strip())
                return args, k + 1
        elif c == "," and depth == 1 and lists == 0:
            args.append(s[begin:k].strip())
            begin = k + 1
        elif opens_literal(s, k):                       # a comma or a bracket inside a literal is text
            k = literal_end(s, k)
        elif c in "{[":                                 # a list's or a subscript's commas are its own
            lists += 1
        elif c in "}]":
            lists -= 1
        elif c == "<" and (s[k - 1].isalnum() or s[k - 1] == "_"):
            # a template's list, sycl::vec<double, 1>{x}.convert<float, sycl::rounding_mode::rte>()[0]: the tool's
            # scalar conversion. Its comma cut __fadd_rn's second argument to "sycl::vec<double" (ds4, 2026-11-30).
            end = template_end(s, k)
            if end > 0:
                k = end - 1
        k += 1

def template_end(s, k):
    """After the `>` closing the template list that opens at the `<` at k, or -1 where none closes it before the
    call's end: the `<` compares then."""
    parens, angles, j = 0, 0, k + 1
    while j < len(s):
        c = s[j]
        if c == "(":
            parens += 1
        elif c == ")":
            if parens == 0:
                return -1
            parens -= 1
        elif c in ";{}":
            return -1
        elif parens == 0 and c == "<" and (s[j - 1].isalnum() or s[j - 1] == "_"):
            angles += 1
        elif parens == 0 and c == ">" and s[j - 1] != "-":
            if angles == 0:
                return j + 1
            angles -= 1
        j += 1
    return -1

def calls(table):
    """A rule rewriting every call of table's names outside comments: table[name](argument texts) makes the
    replacement. A call inside another's arguments is rewritten in the next round, on the text the outer one made."""
    names = re.compile(r"(?<![\w])(" + "|".join(sorted(map(re.escape, table), key=len, reverse=True)) + r")\(")
    def one_round(s):
        return over_code(s, lambda code: _rewrite_in(code, names, table))
    def fn(s):
        for round_no in range(1, 101):
            t = one_round(s)
            if t == s:
                return s
            s = t
        raise SystemExit(f"fixups: a call rule reproduces its own match (100 rounds in): {table.keys()}")
    return fn

def _rewrite_in(code, names, table):
    out, i = [], 0
    for m in names.finditer(code):
        if m.start() < i:
            continue
        args, end = call_arguments(code, m.end() - 1)
        out.append(code[i:m.start()])
        out.append(table[m.group(1)](args))
        i = end
    out.append(code[i:])
    return "".join(out)

# With twin paths as arguments only those are worked on (tools/migrate.sh passes the files it migrated), so that
# repair loops running side by side never rewrite each other's files; without arguments, all of them.
only = set(sys.argv[1:])
for rel in sorted(only):
    if not (root / rel).is_file():
        raise SystemExit(f"fixups: {rel} is not a file under sycl/ (name twins as sycl/ sees them, like src/kernels/cuda/glm_fast.dp.cpp)")

# 0. The tool's notes, each on one line. It wraps a note by a column that its serial number's width moves, so one
#    source came out differently wrapped from a run with more notes in it than another, and a rule quoting a note's
#    text matched in one run and not in the next (verify.cpp's). The serial numbers are gone before this (migrate.sh).
NOTE = re.compile(r"/\*\s*(DPCT\d{4}):(?:\d+:)?\s*(.*?)\s*\*/", re.S)
def unwrapped_notes(s):
    return NOTE.sub(lambda m: "/* " + m.group(1) + ": " + re.sub(r"\s+", " ", m.group(2)).strip() + " */", s)
for rel in all_sources():
    edit(rel, unwrapped_notes)

# 1. What one twin needs on its own is its own file: tools/fixups.d/<the twin's path under sycl/, .cpp -> .py>, e.g.
#    fixups.d/src/kernels/cuda/glm_fast.dp.py for sycl/src/kernels/cuda/glm_fast.dp.cpp. It defines
#    apply(edit, sub, replaced, calls): edit is bound to that twin, the others are the helpers defined above. It runs
#    first, on the tool's raw output, so that the passes below see what it made (a copy it writes gets its wait from
#    pass 5 like any other). So twins can be repaired one at a time, without two of them meeting in this file. A
#    fragment whose twin is gone is an error: its rules would silently stop running.
fragments = root / "tools" / "fixups.d"
for path in sorted(fragments.rglob("*.py")) if fragments.exists() else []:
    rel = path.relative_to(fragments).as_posix()[:-3]          # the twin's path under sycl/, .py taken off
    if not (root / rel).exists() and (root / (rel + ".cpp")).exists():
        rel += ".cpp"                                          # a .cu's twin: x.dp.py stands for x.dp.cpp
    if not (root / rel).exists():
        raise SystemExit(f"fixups: {path.relative_to(root)} has no twin to work on: sycl/{rel} does not exist")
    namespace: dict[str, Any] = {"__file__": str(path)}
    exec(compile(path.read_text(), str(path), "exec"), namespace)
    if "apply" not in namespace:
        raise SystemExit(f"fixups: {path.relative_to(root)} defines no apply(edit, sub, replaced, calls)")
    namespace["apply"](lambda fn, rel=rel: edit(rel, fn), sub, replaced, calls)

# 1c. A block maya's source writes for CUDA and for HIP apart, where HIP's branch is the port's too: a feature of
#     NVIDIA's driver that Level Zero has none of. By twin: the line before the guard, what the block's first line
#     inside holds, and what is written in place of what named the CUDA way (a message of the branch, the comments
#     around the block). A block with a second branch takes it and the first goes; one with none, a call the tool
#     could not migrate and nothing else of use, goes altogether. The tool stops on a guard that follows and opens
#     with anything else, on an elif, and on a block to be dropped that has a second branch. The last entry is a
#     line only the taken or dropped block leaves behind: while it is there the twin is left as it is.
SECOND_BRANCH = {"src/core/expert_cache.cpp": (
    "// the one allocation (lendable() is false; the engine then lends only memory that is already free).\n",
    "namespace {\nstruct Vmm {",
    (("\"a HIP build\"", "\"a build without CUDA's virtual memory API\""),),
    "a build without CUDA's virtual memory API")}
DROPPED_BLOCKS = {"src/core/remote_experts.cpp": (
    "// before the device's context exists, so first thing; MAYA_REMOTE_SPIN=0 keeps the driver's default.\n",
    '    const char* spin = std::getenv("MAYA_REMOTE_SPIN");',
    (("    // The layer waits for this GPU on the CPU pool's critical path: spin instead of sleeping, whose wake-up\n"
      "    // costs more than a small expert batch takes (measured: ~0.3 ms per round trip on Windows).  Only possible\n"
      "    // before the device's context exists, so first thing; MAYA_REMOTE_SPIN=0 keeps the driver's default.\n",
      "    // The layer waits for this GPU on the CPU pool's critical path: a CUDA build spins instead of sleeping here\n"
      "    // (cudaInitDevice, before the device's context exists), whose wake-up costs more than a small expert batch\n"
      "    // takes.  The SYCL port has no such call, as a HIP build has not: the runtime's scheduling policy stays.\n"),
     ("    // HIP has no cudaInitDevice equivalent; retain its default scheduling policy.\n", "")),
    "The SYCL port has no such call, as a HIP build has not")}

DIRECTIVE = re.compile(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b")


def block_after(s: str, rel: str, before: str, first: str) -> tuple[int, int, int, int] | None:
    """[guard line, second branch, the #endif line, after it] of the conditional block whose guard is the line after
    the one that ends with `before`; its first line inside holds `first`. None where no guard follows: the block is
    already taken."""
    if before not in s:
        raise SystemExit(f"fixups: {rel}: the line ending {before!r} is not there, so the block after it is not found "
                         "(tools/fixups.py pass 1c)")
    at = s.index(before) + len(before)
    if not s[at:].lstrip().startswith("#if"):
        return None
    guard = at
    first_line = s.index("\n", at) + 1
    if not s[first_line:].startswith(first):
        raise SystemExit(f"fixups: {rel}: the block after {before!r} no longer opens with {first!r} (tools/fixups.py "
                         "pass 1c)")
    depth, at, second, endif = 0, guard, -1, -1
    while endif < 0:
        end = s.index("\n", at)
        d = DIRECTIVE.match(s, at, end)
        if d:
            if d.group(1) in ("if", "ifdef", "ifndef"):
                depth += 1
            elif depth == 1 and d.group(1) == "elif":
                raise SystemExit(f"fixups: {rel}: the block after {before!r} has an elif, which pass 1c does not read")
            elif depth == 1 and d.group(1) == "else":
                second = end + 1
            elif d.group(1) == "endif":
                depth -= 1
                endif = at if depth == 0 else endif
        at = end + 1
    return guard, second, endif, s.index("\n", endif) + 1


def second_branch(s: str, rel: str) -> str:
    if rel not in SECOND_BRANCH or SECOND_BRANCH[rel][3] in s:
        return s
    before, first, reworded, _ = SECOND_BRANCH[rel]
    block = block_after(s, rel, before, first)
    if block is None:
        return s
    guard, second, endif, after = block
    if second < 0:
        raise SystemExit(f"fixups: {rel}: the block after {before!r} has no second branch to take (tools/fixups.py pass 1c)")
    s = s[:guard] + s[second:endif] + s[after:]
    for old, new in reworded:
        if old not in s:
            raise SystemExit(f"fixups: {rel}: the text {old!r} is not there to reword (tools/fixups.py pass 1c)")
        s = s.replace(old, new)
    return s


def dropped_block(s: str, rel: str) -> str:
    if rel not in DROPPED_BLOCKS or DROPPED_BLOCKS[rel][3] in s:
        return s
    before, first, reworded, _ = DROPPED_BLOCKS[rel]
    block = block_after(s, rel, before, first)
    if block is None:
        return s
    guard, second, endif, after = block
    if second >= 0:
        raise SystemExit(f"fixups: {rel}: the block after {before!r} has a second branch, which dropping it would lose "
                         "(tools/fixups.py pass 1c)")
    s = s[:guard] + s[after:]
    for old, new in reworded:
        if old not in s:
            raise SystemExit(f"fixups: {rel}: the comment {old.strip().splitlines()[0]!r} is not there to reword (tools/fixups.py pass 1c)")
        s = s.replace(old, new)
    return s


for rel in all_sources():
    edit(rel, lambda s, rel=rel: second_branch(s, rel))
    edit(rel, lambda s, rel=rel: dropped_block(s, rel))

# 2. The port is a pre-Volta device as far as the kernels are concerned. The CUDA sources branch on the compute
#    capability in 35 places; dpct bakes in 900, which switches every sm_80+ path on: the tensor-core kernels written
#    in inline PTX (mma.sync, ldmatrix), cp.async pipelines, EXL3_TC, the wmma variant. None of that exists in SYCL
#    here yet (the XMX versions are the tuning goal's work), and each of those paths has the plain alternative the
#    source ships for the older NVIDIA cards. 610 is a Pascal with __dp4a: every `>= 700` / `>= 800` branch is off,
#    every `< 700` one on, by one definition instead of 35 edits.
edit("include/dpct/dpct.hpp", sub(r"^#define DPCT_COMPATIBILITY_TEMP \(\d+\)", "#define DPCT_COMPATIBILITY_TEMP (610)", re.M))

# 2b. dpct opens every migrated main file with `#define DPCT_PROFILING_ENABLED`, which makes its default queue a
#     profiling queue (sycl/include/dpct/device.hpp) so that event timing works. With the prelude (tools/dpct-prelude.h)
#     the tool's prologue lands in the prelude instead of the twin, and the define goes missing: in some translation
#     units of the inline function that creates the queue, and not in others. It goes back in front of the first include.
for rel in all_sources():
    if rel.endswith((".dp.cpp", "_parity.cpp")) and "#define DPCT_PROFILING_ENABLED" not in (root / rel).read_text():
        edit(rel, sub(r"^(#include <sycl/sycl.hpp>)", r"#define DPCT_PROFILING_ENABLED\n\1", re.M))

# 2c. The same capability at run time. maya's launchers ask the device for its compute capability in 21 places and pick
#     the kernel by the answer. The tool reads it off the device's version string, which on an Intel GPU is the
#     driver's ('20.1.0' on an Arc Pro B60): every `>= 7` / `>= 8` gate then takes a path pass 2 compiled out, and
#     qsa_prompt_attn runs with every matrix product compiled to nothing. The device answers what pass 2 compiles for.
_VERSION_HEAD = "static void get_version(const sycl::device &dev, int &major, int &minor) {\n"
edit("include/dpct/device.hpp", replaced(
    _VERSION_HEAD +
    "  // Version string has the following format:\n"
    "  // a. OpenCL<space><major.minor><space><vendor-specific-information>\n"
    "  // b. <major.minor>\n"
    "  std::string ver;\n"
    "  ver = dev.get_info<sycl::info::device::version>();\n"
    "  std::string::size_type i = 0;\n"
    "  while (i < ver.size()) {\n"
    "    if (isdigit(ver[i]))\n"
    "      break;\n"
    "    i++;\n"
    "  }\n"
    "  if (i < ver.size())\n"
    "    major = std::stoi(&(ver[i]));\n"
    "  else\n"
    "    major = 0;\n"
    "  while (i < ver.size()) {\n"
    "    if (ver[i] == '.')\n"
    "      break;\n"
    "    i++;\n"
    "  }\n"
    "  i++;\n"
    "  if (i < ver.size())\n"
    "    minor = std::stoi(&(ver[i]));\n"
    "  else\n"
    "    minor = 0;\n"
    "}\n",
    f"static void get_version(const sycl::device &, int &major, int &minor) {{\n"
    "  // The port is compiled for one compute capability (tools/fixups.py, pass 2), and every device reports that one\n"
    "  // here: maya's launchers choose their kernels by it and must choose the ones that were compiled. The device's\n"
    "  // own version string is its driver's ('20.1.0' on an Arc Pro B60), not a compute capability.\n"
    f"  major = {CAPABILITY // 100};\n"
    f"  minor = {CAPABILITY % 100 // 10};\n"
    "}\n"))

# 2d. The device manager lives until the process ends. It is a static created inside main, so it is destroyed before
#     every static whose destructor was registered before main (a constant-initialized pointer to an arena), and its
#     destruction deletes the queues: such a destructor then frees through a null queue and the process dies at exit
#     (glm_hc_parity's arena; the engine's session cleanup is written the same way). CUDA's cudaFree has no such order.
edit("include/dpct/device.hpp", replaced(
    "  static dev_mgr &instance() {\n"
    "    static dev_mgr d_m;\n"
    "    return d_m;\n"
    "  }\n",
    "  static dev_mgr &instance() {\n"
    "    // The port's one device manager lives until the process ends (tools/fixups.py, pass 2d): a static object\n"
    "    // whose destructor frees device memory runs after every manager made inside main is gone.\n"
    "    static dev_mgr *d_m = new dev_mgr;\n"
    "    return *d_m;\n"
    "  }\n"))

# 2e. An event that sync_barrier records on a stream is recorded again while a wait for the old record may still be
#     queued on another stream. In CUDA that is legal: the wait took the event's state at the call. The runtime here
#     (oneAPI 2026.2's Level Zero adapter) gives a released event to the next command at once, and the queued wait then
#     waits for that command's signal as well: maya-ds4's prompt in chunks stopped for good at the first bounds copy
#     of a streamed batch (2026-11-30: every plain start of six, at the same command for a placement; each of the
#     seven starts that kept these events out of the runtime's pool ran the prompt through). So an event recorded
#     again is kept by the thread that recorded it: the newest 512, the oldest leaving first.
edit("include/dpct/device.hpp", replaced(
    "} // namespace detail\n",
    "// An event a stream's wait was told of stays out of the runtime's hands for a while after it is recorded again\n"
    "// (tools/fixups.py, pass 2e; sync_barrier is where a twin records an event on a stream).\n"
    "inline void keep_recorded_event(sycl::event &&recorded) {\n"
    "  if (recorded == sycl::event{})\n"
    "    return;\n"
    "  static thread_local std::deque<sycl::event> kept;\n"
    "  kept.push_back(std::move(recorded));\n"
    "  if (kept.size() > 512)\n"
    "    kept.pop_front();\n"
    "}\n"
    "} // namespace detail\n"))
edit("include/dpct/device.hpp", replaced(
    "#include <cstdlib>\n",
    "#include <cstdlib>\n#include <deque>\n"))
TOOL_RECORD = (
    "#ifdef DPCT_PROFILING_ENABLED\n"
    "  *event_ptr = queue->ext_oneapi_submit_barrier();\n"
    "#else\n"
    "  *event_ptr = queue->single_task([=]() {});\n"
    "#endif\n"
    "}\n")
RECORDED = (
    "#ifdef DPCT_PROFILING_ENABLED\n"
    "  sycl::event recorded = queue->ext_oneapi_submit_barrier();\n"
    "#else\n"
    "  sycl::event recorded = queue->single_task([=]() {});\n"
    "#endif\n"
    "  dpct::detail::keep_recorded_event(std::move(*event_ptr));\n"
    "  *event_ptr = std::move(recorded);\n")
NOTED = "  maya::gpuport::note_event_record(event_ptr, *queue);\n"
def kept_record(s: str) -> str:
    # What follows the record is pass 28's (the note of the device), so the function's closing brace is not looked for.
    if TOOL_RECORD not in s and RECORDED not in s:
        raise SystemExit("fixups: neither the tool's record nor the kept one is in the header: the rule is stale")
    return s.replace(TOOL_RECORD, RECORDED + "}\n")
edit("include/dpct/device.hpp", kept_record)

# 2f. A stream that stayed null is the in-order queue after the migration, and `if (s) cudaStreamDestroy(s)` is then
#     `if (s) destroy_queue(s)` with that queue in s: a teardown of a state no prompt had made a stream for destroyed
#     the device's own queue, and the next use of it was a jump through freed memory (maya ended with 139 on QUIT
#     after a start that served no prompt, 2026-12-01: the prompt state's teardown; the model's own destructor does
#     the same on every exit). The library's destroy_queue() erases the queue's owner from the device's list, so it
#     is where the device's two queues are known to be nobody's to destroy: it leaves them, and the caller's pointer
#     as it was, which is the port's word for a stream never made.
edit("include/dpct/device.hpp", replaced(
    "  void destroy_queue(sycl::queue *&queue) {\n"
    "    std::lock_guard<mutex_type> lock(m_mutex);\n"
    "    _queues.erase(",
    "  void destroy_queue(sycl::queue *&queue) {\n"
    "    std::lock_guard<mutex_type> lock(m_mutex);\n"
    "    // The device's own two queues are nobody's to destroy (tools/fixups.py, pass 2f): a null stream is the\n"
    "    // in-order one after the migration, and a teardown's `if (s) destroy_queue(s)` met it in every s no prompt\n"
    "    // had made a stream of its own for.\n"
    "    if (queue == _q_in_order || queue == _q_out_of_order)\n"
    "      return;\n"
    "    _queues.erase("))

# 3. CUDA intrinsics and type spellings that dpct left in the text. The explicitly rounded ones keep their rounding
#    (sycl/include/maya/sycl_math.hpp: a plain + could be fused with a neighbouring product into one FMA). There is
#    no __nanosleep on SYCL: a spin stays a spin. __trap() marks a tensor-core path that is compiled but cannot be
#    reached: its launcher refuses this device. (A .cu no longer reaches the rounded ones here: the prelude the tool
#    parses with, tools/dpct-prelude.h, spells them as the helpers from the start. The entries stay for a twin made
#    before that, and for any call the tool still expands.)
CUDA_MATH: dict[str, Callable[[list[str]], str]] = {name: (lambda a, f=name[2:]: f"maya::gpuport::{f}({a[0]}, {a[1]})")   # f[2:]: the helper has no leading __
             for name in ("__fadd_rn", "__fsub_rn", "__fmul_rn", "__fdiv_rn")}
CUDA_MATH.update({
    "__fmaf_rn": lambda a: f"maya::gpuport::fmaf_rn({a[0]}, {a[1]}, {a[2]})",
    "__float_as_uint": lambda a: f"sycl::bit_cast<uint32_t>({a[0]})",
    "__uint_as_float": lambda a: f"sycl::bit_cast<float>({a[0]})",
    "__isnanf": lambda a: f"sycl::isnan({a[0]})",
    "__isinff": lambda a: f"sycl::isinf({a[0]})",
    "__ldg": lambda a: f"*({a[0]})",
    "__half2float": lambda a: f"((float) ({a[0]}))",
    "__float2half": lambda a: f"(sycl::half({a[0]}))",
    "__half22float2": lambda a: f"(({a[0]}).convert<float>())",
    "__low2float": lambda a: f"((float) ({a[0]}).x())",
    "__hfma2": lambda a: f"(({a[0]}) * ({a[1]}) + ({a[2]}))",
    "__bfloat162float": lambda a: f"((float) ({a[0]}))",
    "clock64": lambda a: "maya::gpuport::dev_clock64()",
})
CUDA_TEXT = [(r"(?<![\w])__nv_bfloat162\b", "sycl::ext::oneapi::bfloat16"),
             (r"(?<![\w])__nv_bfloat16\b", "sycl::ext::oneapi::bfloat16"),
             (r"(?<![\w])__half2\b", "sycl::half2"),
             (r"(?<![\w])__half\b", "sycl::half"),
             (r"__nanosleep\(\d+\);", "/* spin (no __nanosleep on SYCL) */;"),
             (r"\b__trap\(\);", "/* unreachable on SYCL: the launcher refuses this device */"),
             (r"\(const volatile sycl::", "(const sycl::")]
def cuda_spellings(s):
    s = calls(CUDA_MATH)(s)
    for pattern, repl in CUDA_TEXT:
        s = over_code(s, lambda code, p=pattern, r=repl: re.sub(p, r, code))
    return s
for rel in all_sources():
    edit(rel, cuda_spellings)

# 3b. A definition the tool left its CUDA specifiers on, in a branch that was not the one it assumed live (exl3's
#     dot4_acc, the CUDA-core product the port now uses instead of the tensor cores). Device-inline in SYCL is
#     dpct's __dpct_inline__.
for rel in all_sources():
    edit(rel, lambda s: over_code(s, lambda code: re.sub(r"^__device__\s+__forceinline__\s+", "__dpct_inline__ ", code, flags=re.M)))

# 3c. SYCL_EXTERNAL marks a function callable from device code in another translation unit, and the compiler refuses
#     it on a function without external linkage. The tool puts it on the file-scope device helpers of glm_fast and
#     iq_kernels, and on member functions of classes there, which sit in an anonymous namespace: there it is dropped
#     (a function the compiler sees whole needs no mark).
def anonymous_namespace_spans(s):
    braces, depth, i, n = [], 0, 0, len(s)
    while i < n:                                            # every brace outside comments and literals, with its depth
        c = s[i]
        if s.startswith("//", i):
            j = s.find("\n", i)
            i = n if j < 0 else j
        elif s.startswith("/*", i):
            j = s.find("*/", i + 2)
            i = n if j < 0 else j + 2
        elif c in "\"'":
            j = i + 1
            while j < n and s[j] != c:
                j += 2 if s[j] == "\\" else 1
            i = j + 1
        else:
            if c in "{}":
                depth += 1 if c == "{" else -1
                braces.append((i, depth))
            i += 1
    spans = []
    for m in re.finditer(r"\bnamespace\s*(?:\[\[[^\]]*\]\]\s*)?\{", s):
        opened = next((d for k, d in braces if k == m.end() - 1), None)
        close = next((k for k, d in braces if k > m.end() and d == opened - 1), None) if opened else None
        if close is not None:
            spans.append((m.end(), close))
    return spans

def strip_sycl_external(s):
    anonymous = anonymous_namespace_spans(s)
    inside = sorted((max(a, x), min(b, y)) for a, b in live_code_spans(s) for x, y in anonymous)
    out, at = [], 0
    for x, y in inside:
        if x >= y or y <= at:                         # empty, or covered by what came out already (nested namespaces)
            continue
        x = max(x, at)
        out.append(s[at:x])
        out.append(re.sub(r"^([ \t]*)SYCL_EXTERNAL (?=\S)", r"\1", "\n" + s[x:y], flags=re.M)[1:])   # ^ must not match the span's own start
        at = y
    out.append(s[at:])
    return "".join(out)
for rel in all_sources():
    edit(rel, strip_sycl_external)

# 3d. The tool's word on a lambda's parameter: it gives the parameter the name <name>SYCL_EXTERNAL, and the body keeps
#     the name the source gave it (`[&](int jobSYCL_EXTERNAL) { ... job ... }`, the lambdas of glmfast::Workers::run in
#     glm_fast_path, glm_tier_numa and glm_warm_seq_model on maya's main of 2026-12-02), which names nothing. The
#     suffix is the tool's own, on parameters: maya's sources hold no identifier that ends in it.
for rel in all_sources():
    edit(rel, sub(r"\b([A-Za-z_]\w*)SYCL_EXTERNAL\b", r"\1"))

# 4a. (Before pass 4: it gives it the operand.) `cudaStreamSynchronize((cudaStream_t) s)` came out as
#     `(cudaStream_t)s->wait()`, a cast of the wait's result. The cast is written as the tool's own, which pass 4
#     takes through q_of(); so is every other cast or type the tool left as cudaStream_t (glm_model destroying a
#     stream, the engine's declarations).
def stream_casts(s):
    s = over_code(s, lambda code: re.sub(r"\(cudaStream_t\)\s*(\w+)\s*->", r"(dpct::queue_ptr)\1->", code))
    return over_code(s, lambda code: re.sub(r"\bcudaStream_t\b", "dpct::queue_ptr", code))
for rel in all_sources():
    edit(rel, stream_casts)

# 4. Every queue pointer the tool casts out of a stream goes through maya::gpuport::q_of() (sycl/include/maya/
#    sycl_queue.hpp): maya's launchers take a CUDA stream and null means the default stream, which dpct's cast
#    would dereference (a null sycl::queue*). The same rule mends the casts that bind to the wrong operand
#    ((dpct::queue_ptr)stream->memcpy(...) is a cast of the member call's result). A static_cast in the CUDA source
#    comes out as static_cast<dpct::queue_ptr>(...): the null gets through there the same way. The stream may be a
#    member's (prefill: (cudaStream_t) m.cs); a member that is called is not part of it, so there the cast binds to
#    what precedes the call, as in the memcpy above.
def q_of(s):
    return over_code(s, lambda code: re.sub(
        r"static_cast<\s*dpct::queue_ptr\s*>\s*\(\s*(\w+(?:\s*(?:->|\.)\s*\w+\b(?!\s*\())*)\s*\)|\(dpct::queue_ptr\)\s*(\w+(?:\s*(?:->|\.)\s*\w+\b(?!\s*\())*)",
        r"maya::gpuport::q_of(\1\2)", code))
for rel in all_sources():
    edit(rel, q_of)

# 4b. A call whose stream was a choice (`gs ? gs->adapt_stream : adapt_stream`): dpct bound the call's -> to the
#     second operand alone (generate.cpp's copy into an expert slot). The choice is the stream again, through q_of().
#     The condition may be a comparison with a word on each side (`s != nullptr ? s : d.st`, ds4_model's copy of the
#     penalties' rows on main, 2026-12-02): the choice is from the comparison on.
def chosen_streams(s):
    return over_code(s, lambda code: re.sub(
        r"(\w+(?:\s*[!=]=\s*\w+)?) \? ([^?\n:]+?)\s*:\s*([\w.>\-]+?)\s*->(memcpy|memset|fill|submit|parallel_for|wait)\(",
        r"maya::gpuport::q_of(\1 ? \2 : \3)->\4(", code))
for rel in all_sources():
    edit(rel, chosen_streams)

# 4c. cudaDeviceSynchronize() came out as `nullptr->wait()` (glm_model, after a copy the sampler must not race):
#     what the call waited for is every queue of the device, which the tool library's device waits for too.
for rel in all_sources():
    edit(rel, sub(r"\bnullptr->wait\(\)", "dpct::get_current_device().queues_wait_and_throw()"))

# 4d. A device attribute with no SYCL counterpart, which the tool left as it was (glm_model: the memory clock and
#     the bus width, for a print of the memory's bandwidth). The query goes; the value is the zero it started from.
def dropped_attributes(s):
    return re.sub(r"[ \t]*if \(cudaDeviceGetAttribute\(&(\w+), [^)\n]*\) !=\s*0\)\s*\1 = 0;\n", "", s)
for rel in all_sources():
    edit(rel, dropped_attributes)

# 4e. An instantiated graph's upload (cudaGraphUpload), where nobody reads its status: an executable graph on this
#     backend is ready when it is instantiated and has no upload step. The call goes with the tool's note on it. A
#     status that is read is a twin's own rule (verify.cpp prints it).
def no_graph_upload(s):
    return re.sub(r"[ \t]*/\*\s*DPCT1007: Migration of cudaGraphUpload is not supported\.\s*\*/[ \t]*\n[ \t]*cudaGraphUpload\([^;]*\);[ \t]*\n", "", s)
for rel in all_sources():
    edit(rel, no_graph_upload)

# 4f stands below, with the function matchers it uses, ahead of pass 21.

# 4g. cudaLaunchHostFunc's callback: dpct wrote the function as a lambda called at once inside the host task, which
#     is no call a lambda makes of itself. Its argument is bound where it was the parameter, and the body is the task.
#     The task's lambda captures by value, so what the argument is the address of is const inside it.
def host_task_body(s):
    return over_code(s, lambda code: re.sub(r"(\s*)\[\]\(void \*(\w+)\) \{\n(.*?)\n\s*\}\(([^;\n]*)\);",
                                            lambda m: f"{m.group(1)}const void *{m.group(2)} = ({m.group(4)});\n{m.group(3)}", code, flags=re.S))
for rel in all_sources():
    edit(rel, host_task_body)

# 4h. A stream maya holds as void* (glm_model's stream_hop_), destroyed through q_of(): whose result is a copy, and the
#     tool library's destroy_queue() takes the pointer by reference, to clear it. The port's destroy_queue() is that
#     call for a handle.
def destroyed_streams(s):
    return re.sub(r"dpct::get_current_device\(\)\.destroy_queue\(maya::gpuport::q_of\(([^()]*)\)\)",
                  r"maya::gpuport::destroy_queue(\1)", s)
for rel in all_sources():
    edit(rel, destroyed_streams)

# 4i. cuBLAS calls the tool left under their CUDA name (its DPCT1027: it could not tell an operand's host memory from
#     device memory), with the arguments already in its spellings. They go to the tool library's own wrappers, which
#     keep cuBLAS's order, its pointers to the scalars and its buffers as void*, and report a failure by throwing: the
#     tool's status macro makes the integer of that (0, or its error code) which maya's code compares. cublasSgemm's
#     type is the one float; cublasGemmEx's algorithm has no counterpart here.
F32 = "dpct::library_data_t::real_float"
CUBLAS = {
    "cublasSgemm": lambda a: f"DPCT_CHECK_ERROR(dpct::blas::gemm({', '.join(a[:7] + [a[7], F32, a[8], a[9], F32, a[10], a[11], a[12], F32, a[13], F32])}))",
    "cublasGemmEx": lambda a: f"DPCT_CHECK_ERROR(dpct::blas::gemm({', '.join(a[:18])}))",
    "cublasSgemmStridedBatched": lambda a: f"DPCT_CHECK_ERROR(dpct::blas::gemm_batch({', '.join(a[:7] + [a[7], F32, a[8], a[9], a[10], F32, a[11], a[12], a[13], a[14], F32, a[15], a[16], a[17], F32])}))",
}
for rel in all_sources():
    edit(rel, calls(CUBLAS))

# 4j. The flag of cudaEventCreateWithFlags, where maya's own helper takes it as an argument (the prefill's create_event
#     and ev): the tool rewrote the creation, and an event in SYCL is the same object timed or not (its time is the
#     queue's profiling info), so the flag maya passes has nothing left to say.
for rel in all_sources():
    edit(rel, sub(r"\bcudaEventDisableTiming\b", "0"))

# 4k. cudaDeviceGetPCIBusId, which the tool does not migrate (its DPCT1007): maya reads a GPU's NUMA node from sysfs
#     by that address. The port's pci_bus_id() is the call, from the device's own PCI address.
for rel in all_sources():
    edit(rel, calls({"cudaDeviceGetPCIBusId": lambda a: f"maya::gpuport::pci_bus_id({', '.join(a)})"}))

# 4l. cudaHostRegister, which the tool replaced with 0 (its DPCT1027): a success. This backend registers nothing
#     (maya::gpuport::can_register_host_memory), so the status is a failure, and the branch each site wrote for a
#     driver that refuses runs: the helper link's shared-memory tier and prompt exchange say they could not.
for rel in all_sources():
    edit(rel, sub(r"(/\* DPCT1027: The call to cudaHostRegister was replaced with 0[^\n]*\*/\s*(?:if \()?)0\b", r"\1(dpct::err0)1"))

# 4m. cudaHostAlloc of the cast form ((void**) &p, ...), which the tool leaves under its CUDA name (glm_prefill_dsa's
#     rope_host): the runtime's host memory, as the tool writes every other one (its DPCT1048: the portable flag
#     means nothing here).
for rel in all_sources():
    edit(rel, sub(r"cudaHostAlloc\(\(void\*\*\)\s*&(\w+),\s*([^;]*?),\s*cudaHostAlloc\w+\)\s*!=\s*cudaSuccess",
                  r"DPCT_CHECK_ERROR(\1 = sycl::malloc_host(\2, dpct::get_in_order_queue())) != 0"))

# 4n. A cudaGetLastError() the tool left as a statement of its own, after a call it could not migrate: nothing to
#     clear on this backend.
for rel in all_sources():
    edit(rel, sub(r"\bcudaGetLastError\(\);", "(void)0;"))

# 4o. cudaDeviceGetAttribute, asked over two lines whether the device may read registered memory (glm_tier_numa's
#     numa_pinned): the tool left the call and answered cudaSuccess with 0. The port's answer is the header's.
for rel in all_sources():
    edit(rel, sub(r"cudaDeviceGetAttribute\(\s*&\w+,\s*cudaDevAttrCanUseHostPointerForRegisteredMem,\s*\w+\)\s*!=\s*0\s*\|\|\s*!\w+",
                  "!maya::gpuport::can_register_host_memory()"))

# 4p. The same question in ds4's shape (`if (cudaDeviceGetAttribute(&ok, cudaDevAttr...) != 0) ok = 0;`), the one on
#     read-only registration, and the flags of a registration the tool did not migrate (cudaHostRegisterPortable,
#     Mapped, ReadOnly, which it does not name): this backend registers nothing (4l), so each flag is 0 and each
#     answer no.
for rel in all_sources():
    edit(rel, sub(r"\bcudaHostRegister(Portable|Mapped|ReadOnly)\b", "0u"))
    edit(rel, sub(r"if \(cudaDeviceGetAttribute\(\s*&(\w+),\s*cudaDevAttrCanUseHostPointerForRegisteredMem,\s*[\w.]+\)\s*!=\s*0\)\s*\1 = 0;",
                  r"\1 = maya::gpuport::can_register_host_memory();"))
    edit(rel, sub(r"if \(cudaDeviceGetAttribute\(\s*&(\w+),\s*cudaDevAttrHostRegisterReadOnlySupported,\s*[\w.]+\) != 0\)"
                  r"\s*(/\* DPCT1010:[^*]*\*/\s*)?\(void\)0;", r"\1 = 0;"))

# 4q. A kernel that is a template's specialization, passed to a function template of maya's (ds4's pdl_launch, to which
#     `main` of 2026-12-11 passes 36): the tool wraps the wrapper it made of the kernel in dpct::wrapper_register with
#     the type of the callee's N-th argument for its template argument, and takes that type by decltype of the callee -
#     which names no type for a function template, so the twin does not build; for a kernel passed to a generic lambda
#     (ds4_kernels, three) it is decltype of the call's own arguments, an int. The wrapper's specialization goes as it
#     is, as the tool passes every other kernel to pdl_launch, which deduces its arguments from it; in a macro's
#     continued lines the backslash at a line's end is whitespace between the tokens.
TYPED_BY_DECLTYPE = re.compile(
    r"dpct::wrapper_register<[\\\s]*typename dpct::nth_argument_type<[\\\s]*decltype\((?:[^()]|\([^()]*\))*\), \d+>::type>"
    r"[\\\s]*\(([\\\s]*)(.*?)[\\\s]*\)[\\\s]*\.get\(\)", re.S)
for rel in all_sources():
    edit(rel, lambda s: TYPED_BY_DECLTYPE.sub(r"\2", s))

# 5. cudaMemcpy / cudaMemset are synchronous. dpct emits `q.memcpy(...)` with no wait where the host buffer is
#    pageable ("call wait() if needed"), so a caller that reuses such a buffer would race the copy. Every copy,
#    set or fill on the default queue that is not already waited on gets its .wait() back. A copy on a caller's
#    stream stays asynchronous, as it was: in the kernel library those are device-to-device or from pinned memory.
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

# 5b. (Strata, 2026-10-01) A cudaMemcpy on the legacy default stream also waits for every earlier launch on the
#     device's other streams. `get_in_order_queue().memcpy(...)` does not, so a parity test that launches kernels on
#     its own queue and copies the result back on the default one could read it before the kernel finished. In the
#     parity programs, and in the tests that make a queue of their own, every default-queue copy and set first drains
#     the device's queues. ds4_gguf_test's router check was one of the latter: its read-back overtook the last of its
#     300 launches when the card fell behind the host (the logits of 52 tokens, once in some sixty runs).
DRAIN_FIRST = sub(r"(?<!queues_wait_and_throw\(\), )dpct::get_in_order_queue\(\)(\s*)\.(memcpy|memset)\(",
                  r"(dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())\1.\2(")
for p in sorted((root / "src" / "kernels").glob("*_parity.cpp")):
    edit(str(p.relative_to(root)), DRAIN_FIRST)
for p in sorted((root / "tests").rglob("*_test.dp.cpp")):
    if "create_queue(" in p.read_text():
        edit(str(p.relative_to(root)), DRAIN_FIRST)

# 6. DPCT1009: cudaGetErrorString(e) came out as dpct::get_error_string_dummy(e), a placeholder that prints nothing
#    useful. What it says is maya::gpuport::error_name(e) (sycl/include/maya/sycl_queue.hpp): 0 is "no error", as
#    CUDA's text had it, and anything else points at the runtime's message on stderr.
for rel in all_sources():
    edit(rel, sub(r"\b(?:dpct::)?get_error_string_dummy\((\w+)\)", r"maya::gpuport::error_name(\1)"))

# 7. DPCT1009: dpct emptied `check(cudaError_t e, ...)`, whose body compared against cudaSuccess and printed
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

# 8. A program that finds no GPU. dpct's first migrated CUDA call asks for the default device, and the SYCL runtime
#    aborts with a core dump and "No device of requested type available", naming neither ONEAPI_DEVICE_SELECTOR nor the
#    GPUs of the PC. maya::gpuport::require_gpu() answers first (sycl/include/maya/sycl_queue.hpp).
def require_gpu_in_main(s):
    if "int main(" not in s or "gpuport::require_gpu(" in s:
        return s
    m = re.search(r"^int main\(([^)]*)\)\s*(?:try\s*)?\{\n", s, re.M)
    if not m:
        return s
    who = "argv[0]" if "argv" in m.group(1) else '"maya"'
    return s[:m.end()] + f"    maya::gpuport::require_gpu({who});\n" + s[m.end():]
for rel in all_sources():
    edit(rel, require_gpu_in_main)

# 9. The doorbell (Strata's own kernels, same code here). `volatile` device loads and stores of host-mapped flags do
#    not bypass the GPU caches on Intel: the spin read its first value from cache forever. The accesses that go to
#    memory are the uncached hints of sycl/include/maya/sycl_doorbell.hpp. Every device spin is bounded, and by a
#    value chosen per device at run time (spin_max(queue)), because an unbounded spin that never sees its flag makes
#    the xe driver reset the GPU. The payload doorbell_publish writes for the host gets the same hint: a plain store
#    to host memory reaches the host only when the kernel ends on an Arc (xe).
SPIN = "    for (uint32_t spin = 0; spin < spin_max && maya::gpuport::sys_load(flag) %s; ++spin) {}"
WAIT_KERNELS = (("doorbell_wait_kernel", "doorbell_wait"), ("wait_flag_ge_or_kernel", "wait_flag_ge_or"),
                ("wait_flag_ge_kernel", "wait_flag_ge"))
# A publisher's payload, by kernel: a plain store into host-mapped memory reaches the host only when the kernel ends,
# and the flag that follows it does at once.
PUBLISHED = {"doorbell_publish_kernel": (
                 ("x_out[i] = x[i];", "maya::gpuport::sys_store_mapped(x_out + i, x[i]);"),
                 ("ids_out[item_ct1.get_local_id(2)] = ids[item_ct1.get_local_id(2)];",
                  "maya::gpuport::sys_store_mapped(ids_out + item_ct1.get_local_id(2), ids[item_ct1.get_local_id(2)]);"),
                 ("w_out[item_ct1.get_local_id(2)] = w[item_ct1.get_local_id(2)];",
                  "maya::gpuport::sys_store_mapped(w_out + item_ct1.get_local_id(2), w[item_ct1.get_local_id(2)]);")),
             "tp_publish_kernel": (("dst[i] = src[i];", "maya::gpuport::sys_store_mapped(dst + i, src[i]);"),)}
def function_span(s, signature):
    a = s.find(signature)
    if a < 0:
        return None
    depth = 0
    for k in range(s.find("{", a), len(s)):
        depth += (s[k] == "{") - (s[k] == "}")
        if depth == 0:
            return a, k + 1
def doorbell(s):
    s = sub(r"^(\s*)\*\(volatile uint32_t\*\) seq = \*\(volatile uint32_t\*\) seq \+ 1u;",
            r"\1maya::gpuport::sys_store(seq, maya::gpuport::sys_load(seq) + 1u);", re.M)(s)
    for old, new in (("    const uint32_t want = *seq;", "    const uint32_t want = maya::gpuport::sys_load(seq);"),
                     ("    if (*skip == value) return;", "    if (maya::gpuport::sys_load(skip) == value) return;"),
                     ("    *skip = ring;\n}", "    maya::gpuport::sys_store(skip, ring);\n}")):
        s = s.replace(old, new)
    for cond in ("!= want", "< value"):
        s = s.replace("    while (*flag %s) {}   // Pascal (sm_6x) has no __nanosleep: a plain spin" % cond, SPIN % cond)
        s = s.replace("    while (*flag %s) /* spin (no __nanosleep on SYCL) */;" % cond, SPIN % cond)
    for kernel, stores in PUBLISHED.items():
        span = function_span(s, "void " + kernel + "(")
        if span:
            a, b = span
            body = s[a:b]
            for old, new in stores:
                body = body.replace(old, new)
            s = s[:a] + body + s[b:]
    # each waiting kernel takes the bound as a `uint32_t spin_max` argument and its launcher passes spin_max(queue)
    for kernel, launcher in WAIT_KERNELS:
        m = re.search(r"(__dpct_inline__ void " + kernel + r"\([^)]*?)\)(\s*\{)", s)
        if m and "spin_max" not in m.group(1):
            s = s[:m.start()] + m.group(1) + ", uint32_t spin_max)" + m.group(2) + s[m.end():]
        call = re.compile(r"\b(" + kernel + r"\((?:[^()]|\([^()]*\))*?)\);")
        s = call.sub(lambda c: c.group(0) if "spin_max" in c.group(1) else c.group(1) + ", spin_max);", s)
        h = re.search(r"^(void " + launcher + r"\([^)]*\)(?: try)? \{\n)", s, re.M)
        if h and "maya::gpuport::spin_max(" not in s[h.end():h.end() + 200]:
            at = h.end()
            guard = re.match(r"    if \([^\n]*\) return;\n", s[at:])   # a null-argument guard stays first
            if guard:
                at += guard.end()
            s = s[:at] + "    const uint32_t spin_max = maya::gpuport::spin_max(*maya::gpuport::q_of(stream));\n" + s[at:]
    return s
for rel in ("src/kernels/cuda/elementwise.dp.cpp", "src/kernels/cuda/verify_kernels.dp.cpp", "src/core/glm_tp.dp.cpp"):
    edit(rel, doorbell)

# 10. dpct's static global_memory / constant_memory objects are destroyed after the default queue at exit and
#     segfault in queue::get_device(). Heap-allocate them and never delete: the process is exiting anyway (Strata).
for rel in all_sources():
    edit(rel, sub(r"^inline (dpct::(?:global|constant)_memory<(?:[^<>]|<[^<>]*>)*>)\s+(\w+)\(",
                  r"inline \1& \2 = *new \1(", re.M))

# 11. (Strata) IQ4_XS in native_mmvq: dpct turned the __constant__ table into a kernel argument and gave that trait
#     a 3-argument load(), which the shared multi-column kernel cannot call. A constexpr copy of the table restores
#     the 2-argument form.
def mmvq(s):
    if "kIq4nlTable" in s: return s   # already applied (the table is the marker)
    m = re.search(r"iq4nl_values[^;{]*\(sycl::range\(16\), \{([^}]*)\}", s, re.S)
    if not m: return s
    table = "static constexpr int8_t kIq4nlTable[16] = {%s};\n" % " ".join(m.group(1).split())
    s = s.replace("__dpct_inline__ sycl::int2 iq4_table_lookup(", table + "__dpct_inline__ sycl::int2 iq4_table_lookup(", 1)
    overloads = (("    static float apply(const W &r, const Q81Block *__restrict__ x, int k,\n                       int8_t *iq4nl_values) {",
                  "    static float apply(const W &r, const Q81Block *__restrict__ x, int k) { "
                  "return apply(r, x, k, const_cast<int8_t*>(kIq4nlTable)); }\n"),
                 ("    static W load(const Block* __restrict__ w, int iqs, int8_t *iq4nl_values) {",
                  "    static W load(const Block* __restrict__ w, int iqs) { "
                  "return load(w, iqs, const_cast<int8_t*>(kIq4nlTable)); }\n"))
    for signature, forwarding in overloads:
        s = s.replace(signature, forwarding + signature, 1)
    return s
edit("src/kernels/cuda/native_mmvq.dp.cpp", mmvq)

# 12. (Strata, A770) Only subgroup row zero reaches the native router's synchronization: the other rows have
#     returned. CUDA's early-exit block pattern must not become a divergent SYCL work-group barrier.
edit("src/kernels/cuda/native_router.dp.cpp", lambda s: s.replace(
    "    item_ct1.barrier(sycl::access::fence_space::local_space);",
    "    sycl::group_barrier(item_ct1.get_sub_group());"))

# 13. %globaltimer: there is no device-side wall clock in SYCL here, so what reads it reads zeros (maya::gpuport::dev_clock64,
#     sycl/include/maya/sycl_math.hpp): the verify window's stage profiler and ds4's pull clock.
GLOBALTIMER = 'asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));'
for rel in all_sources():
    edit(rel, lambda s: s.replace(GLOBALTIMER, "t = maya::gpuport::dev_clock64();"))

# 27. The migration frees the engine's host_allocs in a model's destructor with glibc's free (`for (void *p :
# host_allocs) DPCT_CHECK_ERROR(free(p));`, maya's cudaFreeHost), and the port allocates every entry of that list with
# sycl::malloc_host: the runtime's allocator owns them, and glibc's free on one ends the process with "free(): invalid
# size" on the way out of any run (2026-11-30, the first start of the engine on the real pack: it had said its error
# and was leaving). The list's other frees say sycl::free(p, dpct::get_in_order_queue()). In all the port's sources
# this is the one free of its kind. It runs before 14, so that the sycl::free it writes gets 14's void * in the same
# run: after 14 it would get it on the next run only, and the twin would change every second time.
GLIBC_FREE = re.compile(r"DPCT_CHECK_ERROR\(free\(([^()]*)\)\)")

def host_memory_freed_by_runtime(s: str) -> str:
    """A runtime allocation the migration frees with glibc's free is freed with sycl::free, on the port's queue."""
    return GLIBC_FREE.sub(lambda m: f"sycl::free({m.group(1)}, dpct::get_in_order_queue())", s)

for rel in all_sources():
    edit(rel, host_memory_freed_by_runtime)

# 14. sycl::free takes void*; the parity programs free const device pointers.
for rel in all_sources():
    edit(rel, sub(r"\bsycl::free\((?!\(void \*\))([\w.\[\]>-]+),", r"sycl::free((void *) \1,"))

# 15. The headers of the helpers the passes wrote in. Applied once, after the last pass that names a helper
#     (pass 21), because a header brought in early is a header a later pass cannot add to.
HEADERS = (("maya/sycl_math.hpp", r"maya::gpuport::(?:fadd_rn|fsub_rn|fmul_rn|fdiv_rn|fmaf_rn|dev_clock64|opaque)\("),
           ("maya/sycl_doorbell.hpp", r"maya::gpuport::(?:sys_load(?:_mapped)?|sys_store(?:_mapped)?|dev_load|dev_store|spin_max)\("),
           ("maya/sycl_queue.hpp", r"maya::gpuport::(?:q_of|require_gpu|error_name|destroy_queue|pci_bus_id|busy_for|host_arena[a-z_]*|can_register_host_memory|stream_wait_event)\("),
           ("maya/sycl_compiled_out.hpp", r"maya::gpuport::compiled_out(?:<[^>]+>)?\("),
           ("maya/sycl_blas.hpp", r"maya::gpuport::gemm_batch_interleaved\("),
           ("maya/sycl_attn.hpp", r"maya::gpuport::prompt_attn_xmx\("),
           ("maya/sycl_kda_chunk.hpp", r"maya::gpuport::kda_rec_chunked\("),
           ("maya/sycl_mv_q6.hpp", r"maya::gpuport::mv_q6(?:_nt)?\("),
           ("maya/sycl_moe.hpp", r"maya::gpuport::moe_(?:gate_up|down)\("))
def bring_headers(s):
    # The block right after the tool's own include holds the helpers' in the table's order, whatever order they were
    # added in: a rule added later met a tree where the others stood already, and two adjacent #include lines came out
    # swapped against one clean application (six twins, 2026-11-25).
    anchor, names = "#include <dpct/dpct.hpp>\n", [h for h, _ in HEADERS]
    if anchor not in s:
        return s
    start = s.index(anchor) + len(anchor)
    at, block = start, []
    while True:
        m = re.match(r'#include "(maya/[a-z_]+\.hpp)"\n', s[at:])
        if not m or m.group(1) not in names:
            break
        block.append(m.group(1))
        at += m.end()
    rest = s[:start] + s[at:]
    wanted = [h for h, used in HEADERS
              if h in block or (re.search(used, s) and f'#include "{h}"\n' not in rest)]
    return s if wanted == block else s[:start] + "".join(f'#include "{h}"\n' for h in wanted) + s[at:]
# 16. DPCT1050: the tool lists one dpct_kernel_name entry per template parameter of the kernel the lambda calls, and
#     writes a placeholder where the call relies on a default (iq_kernels' grouped GEMM names three, exl3's mv_kernel
#     one). The list only names the kernel, and a specialization that differs in a defaulted argument is the same
#     code, so the trailing placeholders go. One that is not trailing is something else: that is left for a person.
DPCT1050_PLACEHOLDER = "dpct_placeholder /*Fix the type mannually*/"
_esc = re.escape(DPCT1050_PLACEHOLDER)
TRAILING_PLACEHOLDERS = re.compile(r",\s*" + _esc + r"(?=\s*(?:,\s*" + _esc + r"\s*)*>>)")
for rel in all_sources():
    edit(rel, lambda s: TRAILING_PLACEHOLDERS.sub("", s))
left = [rel for rel in all_sources() if DPCT1050_PLACEHOLDER in (root / rel).read_text()]
if left:
    raise SystemExit(f"fixups: a {DPCT1050_PLACEHOLDER} that is not trailing, for a person to fill in: {' '.join(left)}")

# 17. ggml-common.h has a SYCL declaration mode: sycl::half for CUDA's half, and the IQ tables as plain const arrays,
#     which device code reads the way the CUDA source read its __constant__ ones. The twin names that mode, and the
#     threading the tool did instead is undone. Parsed in CUDA mode it had turned each __constant__ table into a
#     dpct::global_memory and a kernel argument (a launcher initialises it, a lambda captures a copy, a kernel takes
#     it), and from there a parameter of every device function that reads the table, under the table's own name: one
#     name per call whatever the quant type needs (DPCT1084), which did not compile (iq_kernels), and in a macro,
#     four parameters of one name (glm_fast). The functions index the tables by name, so with the parameters and the
#     arguments gone they read the header's arrays, and every signature is the source's again.
TABLES = r"(iq2xxs_grid|iq2xs_grid|iq2s_grid|iq3xxs_grid|iq3s_grid|iq1s_grid_gpu|kmask_iq2xs|ksigns_iq2xs|ksigns64|kvalues_iq4nl)"
GAP = r"(?:\s|\\\n)*"                               # whitespace, with a macro's line continuations in it
TABLE_PARAMETER = r"(?:const )?(?:uint64_t|uint32_t|uint8_t|int8_t) \*" + TABLES + r"(?![\w\[])"
TABLE_ARGUMENT = TABLES + r"(?!\s*[+\-])(?!\s*[\w[(.])"


def threaded_bodies(s):
    """The bodies of the functions the tool gave a table-named parameter: there, and only there, a bare table name
    passes such a parameter on. Elsewhere it is the header's array (maya's source hands GLMF_IQ_F iq2xs_grid)."""
    spans, end = [], 0
    for m in re.finditer(TABLE_PARAMETER, s):
        if m.start() < end:
            continue
        k, depth = m.end(), 0
        while k < len(s) and depth >= 0:                 # to the end of the parameter list
            depth += (s[k] == "(") - (s[k] == ")")
            k += 1
        brace, semi = s.find("{", k), s.find(";", k)
        if brace < 0 or 0 <= semi < brace:               # a declaration: there is no body to walk into
            end = k
            continue
        k, depth = brace + 1, 1
        while k < len(s) and depth:
            depth += (s[k] == "{") - (s[k] == "}")
            k += 1
        spans.append((brace + 1, k - 1))
        end = k - 1
    return spans


def keeps_its_table(s):
    """The functions that take a table pointer under a name of their own, as get_int_from_table_16 takes 'table': the
    tool threaded nothing through those, so their callers keep the argument."""
    pointer = r"(?:const )?(?:uint64_t|uint32_t|uint8_t|int8_t) \*"
    names = []
    for m in re.finditer(r"(\w+)\s*\(((?:[^(){}]|\([^()]*\))*)\)\s*(?:const\s*)?\{", s):
        if not re.search(pointer + TABLES + r"(?![\w\[])", m.group(2)) and re.search(pointer + r"(?!" + TABLES[1:-1] + r")\w+", m.group(2)):
            names.append(m.group(1))
    return sorted(set(names))


def untangle_tables(s):
    s = re.sub(r"\b" + TABLES + r"\.init\([^;]*\);[ \t]*", "", s)
    copy = TABLES + r"_ptr_ct\d+(?![\w])"
    s = re.sub(r"\bauto " + copy + r" = \w+\.get_ptr\(\);[ \t]*", "", s)
    kept = keeps_its_table(s)
    for a, b in reversed(threaded_bodies(s)):
        body = s[a:b]
        for name in kept:                               # the argument these take is held behind a NUL while the rest goes
            body = re.sub(r"(\b" + name + r"\((?:[^()]|\([^()]*\))*?,)(" + GAP + r")(" + TABLES + r")(?=" + GAP + r"[)\\])",
                          r"\1\2\0\3", body)
        for pattern, repl in ((r"," + GAP + copy, ""), (r"," + GAP + TABLE_ARGUMENT, ""),
                              (r"\(" + GAP + TABLE_ARGUMENT + GAP + r"\)", "()"), (r"\(" + GAP + TABLE_ARGUMENT + GAP + r",", "(")):
            body = re.sub(pattern, repl, body)
        s = s[:a] + body + s[b:]
    for thing in (copy, TABLE_PARAMETER):
        s = re.sub(r"," + GAP + thing, "", s)
        s = re.sub(r"\(" + GAP + thing + GAP + r"\)", "()", s)
        s = re.sub(r"\(" + GAP + thing + GAP + r",", "(", s)
    return re.sub(r"^[ \t]*\\[ \t]*\n", "", s.replace("\0", ""), flags=re.M)


for rel in all_sources():
    text = (root / rel).read_text()
    if "#define GGML_COMMON_DECL_CUDA" in text:
        edit(rel, untangle_tables)
    edit(rel, sub(r"#define GGML_COMMON_(DECL|IMPL)_CUDA\b", r"#define GGML_COMMON_\1_SYCL"))

# 18. The kernel-name tag the tool writes for a kernel that sits in a named namespace is a qualified elaborated type,
#     `dpct_kernel_name<class tc::gemm_kernel_2298b6, ...>`: that declares nothing, and names a class the namespace
#     does not have. The tag only has to be unique, so the namespace becomes part of the name - every level of it
#     (maya::core::axpy_kernel: glm_model's pool_ensure launches the unnamed namespace's kernel from outside it).
for rel in all_sources():
    edit(rel, sub(r"dpct_kernel_name<class ((?:\w+::)+)(\w+)",
                  lambda m: "dpct_kernel_name<class " + m.group(1).replace("::", "_") + m.group(2)))

# 19. DPCT1111: where the source asked CUDA's occupancy calculator, the tool asks its own and leaves the kernel's
#     shared memory size for a person to fill in (`0 + dpct_placeholder`). Zero is that function's own default: the
#     estimate then leaves shared memory out, which can only misjudge how many work-groups fit. A twin's file under
#     tools/fixups.d/ gives the exact size where it is a plain sizeof. Any other placeholder stops the tool.
for rel in all_sources():
    edit(rel, lambda s: s.replace("0 + dpct_placeholder /* total share local memory size */", "0"))
left = [rel for rel in all_sources() if "dpct_placeholder" in (root / rel).read_text()]
if left:
    raise SystemExit(f"fixups: a dpct_placeholder is left, for a person to fill in: {' '.join(left)}")

# 20. __ldg through a C-style cast, and the loads through CUDA's other caches (__ldcg, __ldcs, __ldca, __ldlu,
#     __ldcv, __ld), which the tool rewrites the same way. The tool replaces __ldg(p) by *p, and for a cast to float it prints the operand
#     without the cast: `__ldg((const float*) blk)` became `*blk`, the block's first byte read as its scale (s_gemv's
#     Q8_K activation, thousands off, and no diagnostic: a byte converts to float). The CUDA source says what each
#     site reads; a site in neither form stops the tool, as does an __ldg of a shape this pass does not know. Where
#     something follows the name, `__ldg((const float4 *) x + q)`, the tool keeps the cast and puts the operand in
#     parentheses: `*((const sycl::float4 *)x + q)`. Nothing is put back there, and the twin must have the cast at as
#     many such sites as the source has. Where the operand is in parentheses, `__ldg((const float4 *) (x0 + o))` (maya's
#     glm_fast since 2026-12), the tool drops the cast again, `*(x0 + o)`, and the cast goes back the same way.
LDG_CALL = r"__ld(?:g|cg|ca|cs|lu|cv)?"
LDG_THROUGH_CAST = re.compile(LDG_CALL + r"\s*\(\s*\(\s*(?:const\s+)?([A-Za-z_][\w \t]*?)\s*\*\s*\)\s*([A-Za-z_]\w*)\s*([^()]*)\)")
LDG_PAREN_OPERAND = re.compile(LDG_CALL + r"\s*\(\s*\(\s*(?:const\s+)?([A-Za-z_][\w \t]*?)\s*\*\s*\)\s*\(\s*([A-Za-z_]\w*[^()]*)\s*\)\s*\)")
LDG_ANY_PAREN = re.compile(LDG_CALL + r"\s*\(\s*\(")
LDG_KEPT = re.compile(r"\*\s*\(\s*const\s+([\w \t]+?)\*\s*\)\s*(\w+)\b")
LDG_NOTE = r"/\*\s*DPCT1098:(?:[^*]|\*(?!/))*\*/\s*"
LDG_TYPE_NAMES = {"unsigned short": "uint16_t", "unsigned int": "uint32_t", "unsigned long long": "uint64_t",
                  "signed char": "int8_t", "unsigned char": "uint8_t", "short": "int16_t", "long long": "int64_t"}


def ldg_type(ty):
    return LDG_TYPE_NAMES.get(" ".join(ty.split()), " ".join(ty.split()))


def ldg_spellings(ty):
    return "|".join(re.escape(t) for t in dict.fromkeys((ldg_type(ty), f"sycl::{ldg_type(ty)}")))


def ldg_operand(expr):
    return r"\s*".join(re.escape(t) for t in re.findall(r"\w+|[^\w\s]", expr))


def ldg_cast_kept_with_offset(ty, var, off):
    return re.compile(rf"\*\s*\(\s*\(\s*(?:const\s+)?(?:{ldg_spellings(ty)})\s*\*\s*\)\s*{var}\s*{r'\s*'.join(re.escape(c) for c in off)}\s*\)")


def ldg_cast_kept_with_operand(ty, expr):
    # As the tool writes it for __ldcs, without the outer parentheses, and as pass 20 writes it, with them
    return re.compile(rf"\*\s*(?:\(\s*)?\(\s*(?:const\s+)?(?:{ldg_spellings(ty)})\s*\*\s*\)\s*\(\s*{ldg_operand(expr)}\s*\)\s*\)?")


def ldg_cast(twin, cuda):
    text = cuda.read_text(errors="replace")
    sites = [(ldg_type(ty), var, "".join(off.split())) for ty, var, off in LDG_THROUGH_CAST.findall(text)]
    operands = [(ldg_type(ty), " ".join(expr.split())) for ty, expr in LDG_PAREN_OPERAND.findall(text)]
    unknown = len(LDG_ANY_PAREN.findall(text)) - len(sites) - len(operands)
    if unknown:
        raise SystemExit(f"fixups: {cuda.name} has {unknown} __ldg(...) of a parenthesized operand in a shape pass 20 does not read")

    def rule(s):
        for ty, expr in sorted(set(operands)):
            count = operands.count((ty, expr))
            kept = len(ldg_cast_kept_with_operand(ty, expr).findall(s))
            cast = f"sycl::{ty}" if f"sycl::{ty}" in s else ty
            s, restored = re.compile(rf"\*\s*\(\s*{ldg_operand(expr)}\s*\)").subn(f"*((const {cast} *)({expr}))", s)
            if kept + restored != count:
                raise SystemExit(f"fixups: {twin}: __ldg((const {ty} *) ({expr})) of {cuda.name} is at {kept + restored} of "
                                 f"{count} sites")
        for ty, var, off in sorted(set(sites)):
            count = sites.count((ty, var, off))
            if off:
                kept = len(ldg_cast_kept_with_offset(ty, var, off).findall(s))
                if kept != count:
                    raise SystemExit(f"fixups: {twin}: __ldg((const {ty} *) {var} {off[0]} {off[1:]}) of {cuda.name} is kept at "
                                     f"{kept} of {count} sites")
                continue
            kept = sum((ldg_type(t), v) == (ty, var) for t, v in LDG_KEPT.findall(s))
            note = re.compile(rf"({LDG_NOTE}(?:const\s+\w+\s+\w+\s*=\s*)?(?:\w+\s*\?\s*)?)\*\s*{var}\b")
            s, restored = note.subn(rf"\1*(const {ty} *){var}", s)
            if kept + restored != count:
                raise SystemExit(f"fixups: {twin}: __ldg((const {ty} *) {var}) of {cuda.name} is at {kept + restored} of "
                                 f"{count} sites")
        return s
    return rule


for rel in all_sources():
    # A header's twin has the same name under .dp.hpp, from the header the tool read (.cuh, or .hpp / .h)
    cuda = None
    for twin, sources in ((".dp.cpp", (".cu",)), (".dp.hpp", (".cuh", ".hpp", ".h"))):
        if rel.endswith(twin):
            cuda = next((p for p in (root.parent / (rel[:-len(twin)] + ext) for ext in sources) if p.exists()), None)
    if cuda is not None:
        edit(rel, ldg_cast(rel, cuda))

# 21. `volatile` in device code is the source's word for an access to memory itself: a word another work-group, the
#     host or a helper changes or watches, and nvcc serves such a load uncached. An Arc (xe) does not. glm_hc_parity's
#     fused kernel polls a grid barrier's counter through `*(volatile unsigned long long *) ctr`; on one of the two
#     B60s of this machine that poll hung in every run (1500 s, then killed) while the same binary passed on the
#     other, the same board. A 32-work-group arrive-and-poll barrier of its own put numbers on it
#     (sycl/include/maya/sycl_doorbell.hpp has them): a volatile poll that has to wait hung in 6 of 6 staggered runs
#     on one card and passed in 8 of 8 on the other; an atomic one never hung, on either card.
#     Which access stands in follows the memory. Device memory takes an atomic (dev_load, dev_store). Host-mapped
#     memory, which the device can read from its cache, takes the uncached hint of pass 9 (sys_load_mapped,
#     sys_store_mapped): and the two are not interchangeable, a device poll on the hint hung on both cards. Where the
#     tool cannot carry the qualifier it drops it and leaves a plain read (DPCT1052, a vector read of mapped memory):
#     that read is the source's `volatile` one and goes the same way. Pass 9 is the handshake's own kernels; this is
#     every other `volatile` access. The source needs no `volatile` for a device load of mapped host memory (nvcc
#     does not cache it), and three of its wait kernels spin on `r->seq` through a plain `const MoeResponse *`: the
#     type says where such a pointer points, so a pointer to one of MAPPED_TYPES in device code is read the same
#     way. The tool converts what it can name the memory of and stops on the rest: a cast
#     of a type outside DEVICE_TYPES and MAPPED_TYPES, a pointer the source declares `volatile` in a function outside
#     MAPPED_POINTERS (the declaration stays: host code hands those pointers to kernels as plain pointers, which only
#     converts because `volatile` is added), code that is neither device code by its test nor a launcher's.
VOLATILE_CAST = re.compile(r"\(\s*((?:const\s+|volatile\s+)+)((?:unsigned |signed )?\w+(?:\s+\w+)*?)\s*\*+\s*\)")
POINTER_DECL = re.compile(r"(?<![\w>])((?:(?:const|volatile)\s+)+)(\w+(?:\s+\w+)*?)\s*\*+\s*([A-Za-z_]\w*)\s*(?=[,)=;]|=[^=])")
DEVICE_TYPES = ("unsigned", "unsigned int", "int", "float", "unsigned long long", "int32_t", "uint32_t")
# Pull: ds4's PCIe lane, a request's pull in host-mapped memory that the host writes and the device polls and answers
# (ds4_pcie.cuh).
MAPPED_TYPES = ("MoeResponse", "CpuAnswer", "Pull")
MAPPED_POINTERS = {"doorbell_wait_kernel": ("flag", "seq"), "wait_flag_ge_or_kernel": ("flag", "skip"),
                   "wait_flag_ge_kernel": ("flag",), "copy_i32_from_mapped_kernel": ("src",),
                   "copy_i32_unless_kernel": ("src",), "skip_gate_kernel": ("host_from",), "wait_gave_up": ("v",),
                   "tp_pull_kernel": ("s",), "helper_take_kernel": ("r",)}
# The same for an access the source makes through a cast, by the name the cast is applied to. A cast says its type,
# not its memory: glm_tp's two kernels raise and poll a flag in host-mapped memory through `unsigned *`, a type the
# tables above take for device memory.
MAPPED_CASTS = {("tp_publish_kernel", "flag"), ("tp_pull_kernel", "fin"),
                # ds4's decode path: its request and answer rings and its flags are host-mapped memory (cudaHostAllocMapped
                # in ds4_model.cu: reqs, resps, helper_flags, lane_done, hand_ack, lg_ack), reached through `unsigned *`.
                ("publish_kernel", "&req->seq"), ("publish_kernel", "&resp->seq"), ("publish_kernel", "host_done"),
                ("wait_seq_kernel", "seq_ptr"), ("helper_take_kernel", "&req->seq"), ("helper_take_kernel", "ack"),
                ("helper_take_kernel", "quit"), ("signal_seq_kernel", "flag"), ("set_flag_kernel", "flag"),
                ("mx_wait_kernel", "p")}
# The same for a pointer the source declares `volatile` into device memory: ds4's stream_fetch_kernel alone polls
# the host and copies what it saw into a device flag (dalloc'd) the other blocks wait on.
DEVICE_POINTERS = {"stream_fetch_kernel": ("df",)}
DROPPED_VECTOR_READ = re.compile(r"const_cast<const sycl::float4 \*>\(")
_NAME = re.compile(r"[A-Za-z_]\w*")
_SPACE = re.compile(r"\s+|\\\n")
Edit = tuple[int, int, str | None]           # [start, end, replacement): None says the memory is not told of
Cast = tuple[int, int, str | None, str, str]   # [start, end, replacement by the cast's type, the name cast, the one for host-mapped memory)


def skip_space(code: str, i: int) -> int:
    while True:
        m = _SPACE.match(code, i)
        if not m:
            return i
        i = m.end()


def skip_space_back(code: str, i: int) -> int:
    """The index just past the last character before i that is not white."""
    while code[i - 1].isspace() or code.endswith("\\\n", i):
        i -= 1
    return i


def after_bracket(code: str, i: int) -> int:
    """i is at an opening bracket: the index after the one that closes it. A string or character literal is passed
    over: `", ["` and `\")"` in the engine's messages are text, and counting them left a file one bracket deep."""
    depth = 0
    while True:
        c = code[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return i + 1
        elif opens_literal(code, i):
            i = literal_end(code, i)
        i += 1


def postfix_end(code: str, i: int) -> int:
    """Where what is selected from the value ending at i ends: a member, an element, a call."""
    while True:
        j = skip_space(code, i)
        if code.startswith("->", j) or code[j] == ".":
            i = name_end(code, skip_space(code, j + (2 if code[j] == "-" else 1)))
        elif code[j] in "[(":
            i = after_bracket(code, j)
        else:
            return i


def name_end(code: str, i: int) -> int:
    """Where the name at i ends."""
    m = _NAME.match(code, i)
    if m is None:
        raise IndexError("a name pass 21 does not find")
    return m.end()


def value_end(code: str, i: int) -> int:
    """Where the value a cast is applied to ends: an optional &, then a name or a bracketed expression, and what
    is selected from it."""
    i = skip_space(code, i)
    if code[i] == "&":
        i = skip_space(code, i + 1)
    if code[i] == "(":
        return postfix_end(code, after_bracket(code, i))
    return postfix_end(code, name_end(code, i))


def statement_end(code: str, i: int) -> int:
    """The semicolon that closes the statement running on from i."""
    depth = 0
    while True:
        if opens_literal(code, i):
            i = literal_end(code, i)
        elif code[i] == ";" and not depth:
            return i
        else:
            depth += (code[i] in "([{") - (code[i] in ")]}")
        i += 1


def in_spans(spans: list[tuple[int, int]], i: int) -> bool:
    k = bisect.bisect_right([a for a, _ in spans], i) - 1
    return k >= 0 and i < spans[k][1]


def open_paren_before(s: str, i: int) -> int:
    """The parenthesis of the list whose closing one is the last before i."""
    while s[i - 1] != ")":
        i -= 1
    depth = 0
    while True:
        i -= 1
        depth += (s[i] == ")") - (s[i] == "(")
        if s[i] == "(" and depth == 0:
            return i


def list_paren_before(s: str, i: int) -> int:
    """The parenthesis of the list the position i is in."""
    depth = 0
    while True:
        i -= 1
        if s[i] == ")":
            depth += 1
        elif s[i] == "(":
            if depth == 0:
                return i
            depth -= 1


def name_before(s: str, i: int) -> str:
    """The identifier that ends just before i, or the empty text."""
    m = re.compile(r"[A-Za-z_]\w*$").search(s, 0, skip_space_back(s, i))
    return m.group() if m else ""


def body_at(s: str, i: int) -> tuple[str, int, int] | None:
    """(name, body start, body end) of the function or lambda whose body opens at the brace i: None when the brace
    is something else (a namespace, a type, an initializer, a control block). A lambda has no name."""
    k = skip_space_back(s, i)
    if s[:k].endswith("]"):                # a lambda with no parameter list
        return "", i + 1, after_bracket(s, i) - 1
    if not (s[:k].endswith(")") or re.search(r"\b(const|noexcept|override|final|try)$", s[:k])):
        return None
    name = name_before(s, open_paren_before(s, k))
    return None if name in ("if", "while", "for", "switch", "catch") else (name, i + 1, after_bracket(s, i) - 1)


def enclosing_function(s: str, pos: int) -> tuple[str, int, int] | None:
    """What body_at() gives for the innermost function or lambda whose body holds pos, or None."""
    depth, i = 0, pos
    while i > 0:
        i -= 1
        if s[i] == "}":
            depth += 1
        elif s[i] == "{":
            if depth:
                depth -= 1
            else:
                found = body_at(s, i)
                if found:
                    return found
    return None


def function_bodies(s: str) -> list[tuple[str, int, int]]:
    """(name, body start, body end) of every function and lambda s defines, the outer ones first: what is nested in
    a body is not listed on its own."""
    out: list[tuple[str, int, int]] = []
    i = 0
    while True:
        i = s.find("{", i)
        if i < 0:
            return out
        found = body_at(s, i)
        if found:
            out.append(found)
        i = found[2] + 1 if found else i + 1


def launch_spans(s: str) -> list[tuple[int, int]]:
    """The [open, close) of the bracket that holds every parallel_for's arguments."""
    out: list[tuple[int, int]] = []
    for m in re.finditer(r"(?<!\w)parallel_for", s):
        k, depth = skip_space(s, m.end()), 0
        while s[k] == "<" or depth:
            depth += (s[k] == "<") - (s[k] == ">")
            k += 1
        k = skip_space(s, k)
        if s[k] == "(":
            out.append((k, after_bracket(s, k) - 1))
    return out


CALL = r"(?<![\w.])([A-Za-z_]\w*)(?:\s*<[\w\s,::+-]*>)?\s*\("


def which_code(s: str) -> tuple[set[str], set[str]]:
    """(device, launchers): the names of the functions that run on the device, and of the host functions that launch
    a kernel. A function is device code when the tool marks it, when a parallel_for launches it or when device code
    calls it: a device helper is not always marked."""
    spans: list[tuple[int, int]] = live_code_spans(s)
    text = "".join(s[a:b] for a, b in spans)
    bodies = function_bodies(text)
    names = {n for n, _, _ in bodies if n}
    launched = {c for a, b in launch_spans(text) for c in re.findall(CALL, text[a:b])}
    marked = set()
    for n, a, _ in bodies:
        if n:                              # the declaration: from the last ; { } before the parameter list up to it
            paren = open_paren_before(text, skip_space_back(text, a - 1))
            head = text[max(text.rfind(c, 0, paren) for c in ";}{") + 1:paren]
            if "__dpct_" in head or "__device__" in head:
                marked.add(n)
    device = (marked | launched) & names
    while True:
        more = {c for n, a, b in bodies if n in device for c in re.findall(CALL, text[a:b])} & names
        if more <= device:
            return device, {n for n, a, b in bodies if "parallel_for" in text[a:b]}
        device |= more


def where_it_runs(s: str, pos: int, device: set[str], launchers: set[str], host: set[str] | frozenset[str] = frozenset()) -> bool | None:
    """True of device code, False of a host function that launches kernels (its `volatile` is the host's own and
    stays) or that maya's source shows to be one, None where pass 21 cannot tell."""
    found = enclosing_function(s, pos)
    if found is None:
        return None
    if not found[0]:                        # a lambda: device code when it is what a parallel_for launches
        return any(a < pos < b for a, b in launch_spans(s))
    if found[0] in device:
        return True
    return False if found[0] in launchers or found[0] in host else None

_device_macros: list[set[str]] = []


def device_macros() -> set[str]:
    """The macros of maya's sources and headers that stand for a device marker (MAYA_HD is __host__ __device__)."""
    if not _device_macros:
        out = set()
        for base in ("include", "src"):
            for p in (root.parent / base).rglob("*"):
                if p.is_file() and p.suffix in (".h", ".hpp", ".cuh", ".cu", ".cpp"):
                    for m in re.finditer(r"^\s*#\s*define\s+(\w+)[^\n]*\b__(?:device|global)__", p.read_text(errors="replace"), re.M):
                        out.add(m.group(1))
        _device_macros.append(out)
    return _device_macros[0]


def host_by_source(s: str, rel: str, device: set[str], launchers: set[str]) -> set[str]:
    """The functions that are neither marked, launched nor called as device code, and are host code by what maya's
    source says: a host file's functions all are (nothing else can be written in a .cpp), and in a .cu those the
    source defines nowhere with a device marker, or with a macro that stands for one. The engine's is most of its
    code: the host side that drives the kernels reads and writes the same flags through `volatile`, and there the
    qualifier is the host's own. A name with no source to vouch for is left out, and the pass stops on it."""
    source = root.parent / (rel[:-len(".dp.cpp")] + ".cu" if rel.endswith(".dp.cpp") else rel)
    if not source.is_file():
        return set()
    text = "".join(s[a:b] for a, b in live_code_spans(s))
    unsure = {n for n, _, _ in function_bodies(text)} - device - launchers
    if not rel.endswith(".dp.cpp"):
        return unsure
    text = source.read_text(errors="replace")
    code = "\n".join(text[a:b] for a, b in code_spans(text))     # a comment quotes another source's markers
    marks = ("__device__", "__global__") + tuple(sorted(device_macros()))
    host = set()
    for name in unsure:
        if all(not any(re.search(r"(?<![\w])" + re.escape(k) + r"(?![\w])", code[max(code.rfind(c, 0, m.end() - 1) for c in ";}{") + 1:m.end() - 1])
                   for k in marks)
               for m in re.finditer(r"(?<![\w])" + re.escape(name) + r"\s*\(", code)):
            host.add(name)
    return host


def cast_accesses(code: str) -> list[Cast]:
    """[start, end, replacement, the name the cast is applied to, the replacement for host-mapped memory) of the reads
    and writes a stretch of live code makes through a volatile cast: `*(volatile T *) p`, `((volatile T *) p)->m`
    and `((volatile T *) p)[i]`. A cast that is only a cast (a pointer handed on) is not an access. One inside
    another's right-hand side is left for the next round. The replacement is None for a type whose memory pass 21 is
    not told of; the mapped one is written whatever the type."""
    edits: list[Cast] = []
    at = 0
    for m in VOLATILE_CAST.finditer(code):
        if m.start() < at or "volatile" not in m.group(1):
            continue
        if m.group(2) in MAPPED_TYPES:
            kind = ("sys_load_mapped", "sys_store_mapped")
        elif " ".join(m.group(2).split()) in DEVICE_TYPES:
            kind = ("dev_load", "dev_store")
        else:
            kind = None
        ce, k = m.end(), skip_space_back(code, m.start())
        if code[k - 1] not in "(*" or not re.match(r"\s*[&A-Za-z_(]", code[ce:]):
            continue                       # a pointer handed on, or a type with no name after it: no access
        oe = value_end(code, ce)
        if code[k - 1] == "*":
            start, end, operand, rest, take = k - 1, oe, code[ce:oe].strip(), "", ""
        elif skip_space(code, oe) == after_bracket(code, k - 1) - 1 and code[skip_space(code, after_bracket(code, k - 1))] in "[.-":
            close, operand = after_bracket(code, k - 1), code[ce:oe].strip()
            if code[skip_space_back(code, k - 1) - 1] == "*":
                raise IndexError("a volatile member access dereferenced again")
            start, end = k - 1, postfix_end(code, close)
            rest, take = code[close:end], "&"
        else:
            continue
        n = skip_space(code, end)
        # The source's cast stays, without the qualifier: `d.resp` is a `const void *` until it is cast.
        pointer = f"({m.group(2)} *){operand}"
        address = f"({pointer}){rest}" if take else pointer
        readable = f"(const {m.group(2)} *){operand}"
        read = f"({readable}){rest}" if take else readable
        if code[n:n + 1] == "=" and code[n:n + 2] != "==" and code[skip_space_back(code, n) - 1] not in "+-*/%&|^<>":
            e = statement_end(code, n)
            value = f"({take}{address}, {code[n + 1:e].strip()});"
            edits.append((start, e + 1, None if kind is None else f"maya::gpuport::{kind[1]}{value}",
                          operand, f"maya::gpuport::sys_store_mapped{value}"))
            at = e + 1
        else:
            edits.append((start, end, None if kind is None else f"maya::gpuport::{kind[0]}({take}{read})",
                          operand, f"maya::gpuport::sys_load_mapped({take}{read})"))
            at = end
    return edits


def dropped_reads(code: str, rel: str) -> list[Edit]:
    """[start, end, replacement) of the vector reads of mapped memory the tool left plain because it dropped the
    source's `volatile` (DPCT1052): it writes `const_cast<const sycl::float4 *>(p)[i]` where the source read one."""
    edits: list[Edit] = []
    at = 0
    for m in DROPPED_VECTOR_READ.finditer(code):
        if m.start() < at:
            continue
        i = after_bracket(code, m.end() - 1)
        j = skip_space(code, i)
        if code[j] != "[":
            raise SystemExit(f"fixups: {rel}: a const_cast the tool wrote for a volatile vector read has no subscript")
        b = after_bracket(code, j)
        edits.append((m.start(), b, f"maya::gpuport::sys_load_mapped({code[m.end():i - 1].strip()} + {code[j + 1:b - 1].strip()})"))
        at = b
    return edits


def pointer_accesses(s: str, name: str, body: int) -> Iterator[tuple[int, int, str, bool]]:
    """(start, end, address, through a member) of the accesses through name in the function body at body: `*p` is the
    pointee, `p[i]` the element and `p->m` the member, with what is selected from it. Not a call, not a member of
    something else, not a multiplication."""
    end = after_bracket(s, body - 1) - 1
    through = re.compile(r"(?<![\w.)\]])\*\s*" + re.escape(name) + r"\b(?!\s*(\(|->))|(?<![\w.>])" + re.escape(name) + r"\s*(\[|->)")
    for h in through.finditer(s, body, end):
        k = skip_space_back(s, h.start())
        if s[h.start()] == "*" and k and (s[k - 1] in ")]" or s[k - 1].isalnum() or s[k - 1] == "_"):
            continue                       # `a * p`: the star multiplies
        if s[h.start()] == "*":
            yield h.start(), h.end(), name, False
            continue
        member = s[h.end() - 1] == ">"
        if member:                         # past the member's name
            b = postfix_end(s, name_end(s, skip_space(s, h.end())))
        else:                              # past the element
            b = postfix_end(s, after_bracket(s, h.end() - 1))
        yield h.start(), b, "&" + re.sub(r"\s+", "", s[h.start():b]), member


def already_an_access(s: str, i: int) -> bool:
    """Whether the code at i is what a helper pass 21 wrote already: going back over an optional & and the casts before
    it, the text ends with the helper's bracket."""
    k = skip_space_back(s, i)
    while k and s[k - 1] in "&)":
        k = open_paren_before(s, k) if s[k - 1] == ")" else k - 1
        k = skip_space_back(s, k)
    return bool(re.search(r"_(?:load|store)(?:_mapped)?\($", s[:k]))


def pointer_edits(s: str, rel: str, device: set[str], launchers: set[str], host: set[str]) -> list[tuple[int, int, str]]:
    """[start, end, replacement) in s of the reads and writes through the pointers into host-mapped memory that its
    live code declares: a pointer the source declares `volatile` (in a function of MAPPED_POINTERS), or a pointer to
    one of MAPPED_TYPES in device code. A pointer handed on (`f(p)`, `p + i`) is not an access."""
    live: list[tuple[int, int]] = live_code_spans(s)
    edits: list[tuple[int, int, str]] = []
    seen: set[int] = set()
    for m in POINTER_DECL.finditer(s):
        if m.start() in seen or not in_spans(live, m.start()):
            continue
        seen.add(m.start())
        qualifiers, type_name, name = m.group(1), m.group(2), m.group(3)
        through_volatile = "volatile" in qualifiers
        if not through_volatile and type_name not in MAPPED_TYPES:
            continue                       # an ordinary pointer
        after = skip_space(s, m.end())
        parameter = s[after] in ",)"
        if parameter:                      # the function's body follows its list
            depth = 0
            while depth or s[after] != ")":
                depth += (s[after] == "(") - (s[after] == ")")
                after += 1
            k = skip_space(s, after + 1)
            while qualifier := re.match(r"(const|noexcept|override|final|try)\b", s[k:]):
                k = skip_space(s, k + len(qualifier.group()))
            if s[k] != "{":
                raise SystemExit(f"fixups: {rel}: {name!r} is a parameter pass 21 sees no function body for")
            function, body = name_before(s, list_paren_before(s, m.start())), k + 1
            where = True if function in device else False if function in launchers or function in host else None
        else:                               # a local: its function's body is around it
            found = enclosing_function(s, m.start())
            if found is None:
                continue                   # a declaration with no body around it: nothing reads the pointer here
            function, body = found[0], found[1]
            where = where_it_runs(s, m.start(), device, launchers, host)
        if type_name in MAPPED_TYPES:
            if where is False:
                continue                   # the host's own pointer: its reads are the host's
            if where is None:
                raise SystemExit(f"fixups: {rel}: {name!r} of {function!r} points into a {type_name} in a function pass "
                                 "21 cannot tell device code from host code (tools/fixups.py pass 21)")
            device_memory = False
        elif name in MAPPED_POINTERS.get(function, ()):
            device_memory = False
        elif name in DEVICE_POINTERS.get(function, ()):
            device_memory = True
        else:
            if where and any(in_spans(live, a) for a, _, _, _ in pointer_accesses(s, name, body)):
                raise SystemExit(f"fixups: {rel}: {name!r} of {function!r} is a pointer the source declares volatile "
                                 "and reads through: say which memory it is in (MAPPED_POINTERS, tools/fixups.py pass 21)")
            continue
        load, store = ("dev_load", "dev_store") if device_memory else ("sys_load_mapped", "sys_store_mapped")
        for a, b, address, member in pointer_accesses(s, name, body):
            if a < after or not in_spans(live, a) or already_an_access(s, a) or any(x <= a < y for x, y, _ in edits):
                continue
            n = skip_space(s, b)
            # The declaration's type goes with the pointer; a member's type is the struct's, and stays uncast.
            written, read = ("", "") if member else (f"({type_name} *)", f"(const {type_name} *)")
            if s[n:n + 1] == "=" and s[n:n + 2] != "==" and s[skip_space_back(s, n) - 1] not in "+-*/%&|^<>":
                e = statement_end(s, n)
                edits.append((a, e + 1, f"maya::gpuport::{store}({written}{address}, {s[n + 1:e].strip()});"))
            else:
                edits.append((a, b, f"maya::gpuport::{load}({read}{address})"))
    return sorted(edits)


def said_mapped(s: str, pos: int, name: str) -> bool:
    """Whether MAPPED_CASTS says the cast at pos, which is applied to name, looks into host-mapped memory."""
    found = enclosing_function(s, pos)
    return found is not None and (found[0], name) in MAPPED_CASTS


def volatile_access(s: str, rel: str) -> str:
    """s with every `volatile` access its device code makes an access to memory. Those nested in another's right-hand
    side are made in the next round, on the text the outer one wrote. A host function's `volatile` is the host's own."""
    try:
        device, launchers = which_code(s)
        host = host_by_source(s, rel, device, launchers)
    except IndexError:
        raise SystemExit(f"fixups: {rel}: a bracket the tool's matcher cannot pair, so it cannot tell a function from "
                         "the next (tools/fixups.py pass 21)") from None
    for _ in range(1, 101):
        edits: list[tuple[int, int, str | None]] = []
        for a, b in live_code_spans(s):
            try:
                found = cast_accesses(s[a:b]) + [(x, y, t, "", "") for x, y, t in dropped_reads(s[a:b], rel)]
            except IndexError:
                raise SystemExit(f"fixups: {rel} has a volatile access of a shape pass 21 does not read")
            for x, y, t, name, mapped in found:
                try:
                    where = where_it_runs(s, a + x, device, launchers, host)
                    into_mapped = bool(name) and said_mapped(s, a + x, name)
                except IndexError:
                    raise SystemExit(f"fixups: {rel}: a bracket the tool's matcher cannot pair, so it cannot tell a function "
                                     "from the next (tools/fixups.py pass 21)") from None
                if into_mapped and where:
                    t = mapped
                if t is None and where:
                    raise SystemExit(f"fixups: {rel}: a volatile access at offset {a + x} of a type outside DEVICE_TYPES "
                                     "and MAPPED_TYPES: say which memory it is in (tools/fixups.py pass 21)")
                if where:
                    edits.append((a + x, a + y, t))
                elif where is None and t is not None:
                    raise SystemExit(f"fixups: {rel}: a volatile access at offset {a + x} in a function pass 21 cannot "
                                     "tell device code from host code: neither marked, launched nor called as device "
                                     "code, nor a launcher (tools/fixups.py pass 21)")
        edits += [e for e in pointer_edits(s, rel, device, launchers, host) if not any(x <= e[0] < y for x, y, _ in edits)]
        if not edits:
            break
        out, at = [], 0
        for x, y, t in sorted(edits):
            if x >= at:
                out += [s[at:x], t]
                at = y
        s = "".join(out) + s[at:]
    else:
        raise SystemExit("fixups: the volatile accesses reproduce themselves (100 rounds in)")
    return s


# 4f. A kernel body that calls one of its function's host lambdas (glm_model's step: W("...") looks a tensor up by
#     name) takes the lambda's `this` into the kernel, which SYCL refuses. dpct hoisted the plain arguments into
#     locals before the launch; a call like this is made there too, once, and the kernel gets its result.
KERNEL_LAMBDA = re.compile(r"\[=\]\s*\(\s*sycl::nd_item<3>\s+\w+\s*\)\s*\{")
def hoisted_lookups(s):
    names = sorted(set(re.findall(r"\bauto\s+(\w+)\s*=\s*\[", "".join(s[a:b] for a, b in live_code_spans(s)))), key=len, reverse=True)
    if not names:
        return s
    call = re.compile(r"(?<![\w.>])(" + "|".join(names) + r")\s*\(")
    hoists: dict[int, list[str]] = {}
    edits: list[tuple[int, int, str]] = []
    for a, b in live_code_spans(s):
        for m in KERNEL_LAMBDA.finditer(s, a, b):
            launch = s.rfind("parallel_for", a, m.start())
            i, j = m.end(), after_bracket(s, m.end() - 1) - 1
            for c in call.finditer(s, i, j):
                args, end = call_arguments(s, c.end() - 1)
                if end > j or launch < 0:
                    raise SystemExit(f"fixups: a kernel lambda calls a host lambda of its function from outside the "
                                     "kernel's body or its launch (tools/fixups.py pass 4f)")
                local = f"{c.group(1)}_ct{len(edits)}"
                at = s.rfind("\n", 0, launch) + 1
                line = s[at:s.index("\n", at)]
                hoists.setdefault(at, []).append(f"{line[:len(line) - len(line.lstrip())]}const auto {local} = {s[c.start():end]};\n")
                edits.append((c.start(), end, local))
    for x, y, text in sorted(edits + [(at, at, "".join(t)) for at, t in hoists.items()], reverse=True):
        s = s[:x] + text + s[y:]
    return s
for rel in all_sources():
    edit(rel, hoisted_lookups)


# 9c. It stands here for the function matchers pass 21 defines, and runs before that pass, which then converts the
#     read its loop condition makes. A device spin that gives up once the device clock has run a limit has no clock
#     on this port (dev_clock64 reads zeros, pass 13): the limit never comes, and GLM-5.3-Flash's first real run on
#     the card stood on one for 25 minutes (G004). The limit becomes a number of reads, wait_reads(): maya's ~60 s of
#     clock at the ~0.9 us a fenced read of host memory takes on an Arc Pro B60. The tool's note on the clock goes
#     with the statement it stands over. A clock that starts and is never tested against a limit stops the tool: this
#     rule once matched a loop only when nothing stood between its lines, and so never fired on a real tree.
CLOCK_START = re.compile(r"const long long (t\d+) = maya::gpuport::dev_clock64\(\);")
CLOCK_LIMIT = re.compile(r"maya::gpuport::dev_clock64\(\) - (t\d+) > \(1ll << \d+\)")


def note_line(s: str, at: int) -> tuple[int, int] | None:
    """(start, end) of the line when the tool's note on the device clock (DPCT1008) stands alone on the line above the
    code the expression at at begins with: the first code of its line. None when it does not."""
    at = skip_space(s, s.rfind("\n", 0, at) + 1)
    k = skip_space_back(s, at)
    if k >= 2 and s[k - 2:k] == "*/" and (j := s.rfind("/*", 0, k)) >= 0:
        line = s.rfind("\n", 0, j) + 1
        if "DPCT1008" in s[j:k] and not s[line:j].strip():
            return line, s.index("\n", k) + 1
    return None


def clock_spins(s: str, rel: str) -> str:
    if "maya::gpuport::dev_clock64()" not in s:
        return s
    live = live_code_spans(s)
    edits: list[tuple[int, int, str]] = []
    starts = [m for m in CLOCK_START.finditer(s) if in_spans(live, m.start())]
    for k, m in enumerate(starts):
        # a limit belongs to the nearest clock before it: every wait in a file may call its clock t0
        stop = starts[k + 1].start() if k + 1 < len(starts) else len(s)
        limits = [u for u in CLOCK_LIMIT.finditer(s, m.end(), stop) if u.group(1) == m.group(1)]
        if not limits:
            raise SystemExit(f"fixups: {rel}: a device clock '{m.group(1)}' starts and no limit on it follows, so pass "
                             "9c cannot read the spin it bounds (tools/fixups.py pass 9c)")
        for u in limits:
            if not re.search(r"\b(?:while|for)\s*\(", s[m.end():u.start()]):
                raise SystemExit(f"fixups: {rel}: the limit on the device clock '{m.group(1)}' is not inside a loop "
                                 "(tools/fixups.py pass 9c)")
        for at, end, text in [(m.start(), m.end(), "unsigned int wait_spins = 0;")] + [
                (u.start(), u.end(), "++wait_spins > maya::gpuport::wait_reads()") for u in limits]:
            span = note_line(s, at)
            if span:
                edits.append((*span, ""))
            edits.append((at, end, text))
    for x, y, text in sorted(edits, reverse=True):
        s = s[:x] + text + s[y:]
    return s


for rel in all_sources():
    edit(rel, lambda s, rel=rel: clock_spins(s, rel))





for rel in all_sources():
    edit(rel, lambda s, rel=rel: volatile_access(s, rel))

# 21b. A read of host-mapped memory that a loop POLLS takes the fenced reader, sys_load: one in the loop's
#      condition, or one in a loop's body at an address the loop's own counter does not index (maya's skip gate reads
#      its flag once per column). sys_load_mapped is for a payload read once: it has no fence, and the compiler keeps
#      such a read's first value in a register. Measured 2026-11-26 on an Arc Pro B60 (G004, the same ahead of time
#      and just in time): `while (sys_load_mapped(&r->seq) != need)` never saw a store the host made 20 ms into the
#      kernel, 2 M reads in 44 ms (22 ns a read: nothing reached memory), on sycl::malloc_host and on uncached host
#      memory alike; the same spin on sys_load saw it as soon as it was written (about 0.9 us a read, 4 of 4 on
#      either). This is what stood behind the run pass 9c above tells of.
Loop = tuple[str, int, int, int, int]   # [kind, the condition's parenthesis (-1: a do loop), the one after its closing, the body's start, its end]


def loop_body(s: str, k: int) -> tuple[int, int]:
    """(start, end) of the statement a loop's condition ends before: its braces, or the one statement."""
    if s[k] == "{":
        return k + 1, after_bracket(s, k) - 1
    return k, statement_end(s, k) + 1


def loop_at_brace(s: str, i: int) -> Loop | None:
    """The loop whose body's brace is i; None when the brace belongs to something else."""
    k = skip_space_back(s, i)
    if s[:k].endswith(")"):
        paren = open_paren_before(s, k)
        kind = name_before(s, paren)
        if kind not in ("while", "for"):
            return None
        return (kind, paren, after_bracket(s, paren), i + 1, after_bracket(s, i) - 1)
    if re.search(r"\bdo$", s[:k]):
        return ("do", -1, -1, i + 1, after_bracket(s, i) - 1)
    return None


def loop_after(s: str, paren: int) -> Loop:
    """The loop whose condition's parenthesis is at paren."""
    close = after_bracket(s, paren)
    return (name_before(s, paren), paren, close, *loop_body(s, skip_space(s, close)))


def enclosing_loop(s: str, pos: int, live: bytearray) -> Loop | None:
    """The innermost loop whose condition or body holds pos, or None. Only code the mask calls live is read: a
    bracket in a comment is not one."""
    braces = parens = 0
    i = pos
    while i > 0:
        i -= 1
        if not live[i]:
            continue
        c = s[i]
        if c == "}":
            braces += 1
        elif c == "{":
            if braces:
                braces -= 1
            else:
                found = loop_at_brace(s, i)
                if found:
                    return found
                if body_at(s, i):       # a function's or a lambda's: no loop outside it holds pos
                    return None
        elif c == ")":
            if not braces and not parens:
                paren = open_paren_before(s, i + 1)
                if paren >= 0 and name_before(s, paren) in ("while", "for"):
                    found = loop_after(s, paren)
                    if found[3] <= pos < found[4]:   # the loop's statement, after its condition
                        return found
            parens += 1
        elif c == "(" and not parens:
            kind = name_before(s, i)
            if kind in ("while", "for"):
                return loop_after(s, i)
        elif c == "(":
            parens -= 1
    return None


def loop_counters(s: str, loop: Loop) -> tuple[str, ...]:
    """The names a for loop's first clause declares, or the one its range binds, and the names its body sets from
    one of them (`const int t = j / kPicks, i = j % kPicks;`: a loop that walks with j indexes with t and i)."""
    head = s[loop[1] + 1:loop[2] - 1]
    if ";" in head:
        names = tuple(re.findall(r"([A-Za-z_]\w*)\s*=(?!=)", head.split(";", 1)[0]))
    else:
        found = re.match(r"\s*(?:const\s+)?[\w:<>]+\s*[*&]?\s*([A-Za-z_]\w*)\s*:", head)
        names = (found.group(1),) if found else ()
    if not names:
        return names
    for m in re.finditer(r"([A-Za-z_]\w*)\s*=(?!=)\s*([^;,]*)[,;]", s[loop[3]:loop[4]]):
        if any(re.search(r"(?<![\w.])" + re.escape(c) + r"\b", m.group(2)) for c in names):
            names += (m.group(1),)
    return names


def polled_reads(s: str, rel: str) -> str:
    if "maya::gpuport::sys_load_mapped(" not in s:
        return s
    live = live_code_spans(s)
    mask = bytearray(len(s))
    for x, y in live:
        mask[x:y] = b"\1" * (y - x)
    edits: list[tuple[int, int, str]] = []
    for m in re.finditer(r"maya::gpuport::sys_load_mapped\(", s):
        if not in_spans(live, m.start()):
            continue
        loop = enclosing_loop(s, m.start(), mask)
        if loop is None:
            continue
        end = after_bracket(s, m.end() - 1)
        in_condition = loop[1] >= 0 and loop[1] < m.start() < loop[2]
        indexed = any(re.search(r"(?<![\w.])" + re.escape(c) + r"\b", s[m.end():end]) for c in loop_counters(s, loop))
        if in_condition or not indexed:
            edits.append((m.start(), m.end(), "maya::gpuport::sys_load("))
    for x, y, text in sorted(edits, reverse=True):
        s = s[:x] + text + s[y:]
    return s


for rel in all_sources():
    edit(rel, lambda s, rel=rel: polled_reads(s, rel))


# 22. The fetch kernel's launch is plain again, as the source's (moe_fetch_kernel<<<sms, 256, 0, s>>>). The tool
#     gives every launch whose kernel has a work-group barrier use_root_sync; the Level Zero adapter passes that on
#     as a cooperative launch (zeCommandListAppendLaunchCooperativeKernel), which the card may start only once every
#     work-group of the grid is resident: 160 of 256 work-items on an Arc Pro B60, the whole card. The kernel has
#     work-group barriers only; its work-groups never wait for one another, so it asks the card for nothing it needs.
#     The launch's form is not what stops the engine: it stopped in this kernel with the plain launch too (2 of 2
#     runs of the shipped build on 2026-11-27), as it had with the property (9 of 27 runs the day before).
def plain_fetch_launch(s: str) -> str:
    span = function_span(s, "void moe_fetch(const MoeDev &d, int k, size_t blob_bytes, dpct::queue_ptr s) {")
    if span is None:
        return s
    body = s[span[0]:span[1]]
    new = re.sub(r"[ \t]*auto exp_props = sycl::ext::oneapi::experimental::properties\{\n"
                 r"[ \t]*sycl::ext::oneapi::experimental::use_root_sync\};\n\n", "", body, count=1)
    new = new.replace("exp_props, [=]", "[=]", 1)
    return s if new == body else s[:span[0]] + new + s[span[1]:]


for rel in all_sources():
    edit(rel, plain_fetch_launch)


# 23. cudaStreamQuery's answer, in its own codes. dpct turns `q = cudaStreamQuery(s)` into
#     `q = DPCT_CHECK_ERROR(s->ext_oneapi_empty())`, and DPCT_CHECK_ERROR drops the query's answer: it evaluates its
#     argument and returns success (0) unless the call throws. So the ring waits of session_run_token and of the
#     verify saw a queue that is always empty (a layer slower than the flush interval: "never rang (graph finished)")
#     and the window's boundary, with the same-answers mode off, a device that is always idle. Where the answer is
#     used the macro goes and the query itself is mapped: 0 once the queue is empty (cudaSuccess), 1 while it runs
#     (cudaErrorNotReady). A query thrown away (a flush) keeps the macro. Strata's port made the same change (its
#     commit a5682fea1, "sycl: keep cudaStreamQuery's answer in the per-layer ring waits").
#     The answer is used in three more shapes (ds4, 2026-11-30): compared with nothing assigned before the macro
#     (`while (DPCT_CHECK_ERROR(q) == 1)`: a loop that never ran once, maya's flow pump); the second operand of a
#     conditional whose value is assigned (`q = rec ? dpct::sycl_event_query(ev) : DPCT_CHECK_ERROR(q)`: seven waits
#     whose fallback, the stream when no event was recorded, did not wait); and a queue reached through one of its
#     members (`(d.st)->ext_oneapi_empty()`: a health probe that found every device idle).
QUEUE_QUERY = re.compile(r"DPCT_CHECK_ERROR\(")
QUEUE_CALL = re.compile(r"\(*[\w()>\[.\]&-]*ext_oneapi_empty\(\)\)*")
QUERY_ASSIGNED = re.compile(r"(?<![=!<>])=\s*$")
QUERY_COMPARED = re.compile(r"\s*(?:==|!=)")
QUERY_ELSE_ARM = re.compile(r"(?<!:):\s*$")


def unwrapped(expr: str) -> str:
    """`expr` without the parentheses that enclose all of it: "((q)->f())" gives "(q)->f()"."""
    while expr.startswith("(") and expr.endswith(")"):
        depth = 0
        for c in expr[1:-1]:
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth < 0:
                    return expr
        expr = expr[1:-1]
    return expr


def stream_query_codes(s: str) -> str:
    """Every DPCT_CHECK_ERROR of a queue query whose answer is used, as the query in cudaStreamQuery's codes."""
    for m in reversed(list(QUEUE_QUERY.finditer(s))):
        (query,), end = call_arguments(s, m.end() - 1)
        used = (QUERY_ASSIGNED.search(s[:m.start()]) or QUERY_COMPARED.match(s, end)
                or QUERY_ELSE_ARM.search(s[:m.start()]))
        if QUEUE_CALL.fullmatch(query) and used:
            s = s[:m.start()] + "(" + unwrapped(query) + " ? 0 : 1)" + s[end:]
    return s


for rel in all_sources():
    edit(rel, lambda s: over_code(s, stream_query_codes))


# 24. A kernel maya launches through its own helper with template arguments (`pdl_launch(mx_mv_kernel<NC, VEC, Q8>,
#     ...)`) gets one wrapper template from the tool, `template <int NC, bool VEC, bool Q8> void mx_mv_kernel_wrapper(...)`,
#     and the tool names the kernel by the kernel alone, `dpct_kernel_name<class mx_mv_kernel_>`: every instantiation
#     answers to that one name, and the ahead-of-time compile refuses the second (redefinition of KernelInfo<...>:
#     ds4's 29 wrappers, three twins). Where maya's code names the arguments itself the tool writes each launch with
#     its own name, `dpct_kernel_name<class index_score_kernel_fae51e, dpct_kernel_scalar<true>>` (glmd_batch), and
#     that compiles. So a wrapper takes that form: the kernel call in the wrapper's lambda lists the wrapper's own
#     parameters, by name and in order; a type parameter goes in as it is, an int or bool one through
#     dpct_kernel_scalar, the tool's own template for a scalar. A call argument that is not one of the wrapper's
#     parameters is left to a person: the rules stop and name it.
WRAPPER_TEMPLATE = re.compile(r"\btemplate\s*<")
WRAPPER_HEAD = re.compile(r"\s*void\s+([A-Za-z_]\w*)_wrapper\s*\(")
BARE_KERNEL_TAG = re.compile(r"dpct_kernel_name<class ((?:\w+::)*)(\w+)_>")


def template_items(s: str) -> list[str]:
    """A template list's items: its text between the brackets, split at the commas that are the list's own."""
    items, depth, begin = [], 0, 0
    for k, c in enumerate(s):
        if c in "<([{":
            depth += 1
        elif c in ">)]}":
            depth -= 1
        elif c == "," and depth == 0:
            items.append(s[begin:k])
            begin = k + 1
    items.append(s[begin:])
    return [item.strip() for item in items]


def wrapper_kernel_names(s: str, rel: str, unread: list[str]) -> str:
    """Each wrapper template's bare kernel tag, with the kernel call's template arguments added."""
    for m in reversed(list(WRAPPER_TEMPLATE.finditer(s))):
        params_end = template_end(s, m.end() - 1)
        head = WRAPPER_HEAD.match(s, params_end) if params_end > 0 else None
        if head is None:
            continue
        is_type = {}
        for item in template_items(s[m.end():params_end - 1]):
            declared, _, default = item.partition("=")
            kind, _, name = declared.strip().rpartition(" ")
            is_type[name] = kind in ("typename", "class")
        _, args_end = call_arguments(s, head.end() - 1)
        brace = s.find("{", args_end)
        body = s[brace:after_bracket(s, brace)]
        tag = BARE_KERNEL_TAG.search(body)
        if tag is None:
            continue
        call = re.search(r"(?<![\w:.])" + re.escape(tag.group(2)) + r"\s*<", body[tag.end():])
        if call is None:
            continue
        start = tag.end() + call.end()
        end = template_end(body, start - 1)
        names = template_items(body[start:end - 1])
        if any(name not in is_type for name in names):
            unread.append(f"{rel}: {head.group(1)}_wrapper calls {tag.group(2)} with {', '.join(names)}")
            continue
        entries = ", ".join(name if is_type[name] else f"dpct_kernel_scalar<{name}>" for name in names)
        s = (s[:brace + tag.start()] + f"dpct_kernel_name<class {tag.group(1)}{tag.group(2)}_, {entries}>"
             + s[brace + tag.end():])
    return s


unread_wrappers: list[str] = []
for rel in all_sources():
    edit(rel, lambda s, rel=rel: wrapper_kernel_names(s, rel, unread_wrappers))
if unread_wrappers:
    raise SystemExit("fixups: a wrapper template's kernel is called with arguments that are not its parameters, for a "
                     f"person to read: {'; '.join(unread_wrappers)}")


# 25. The card's backend compiler (oneAPI 2026.2, bmg-g21) lowers the load of a joint matrix A operand (the tool's
# matrix::a fragment) only in a kernel built for 16-thread sub-groups. At the port's 32 the device compile ends in
# "undefined reference to __builtin_spriv_OpJointMatrixLoadINTEL_PackedA_RowMajor_SG16_16x16_i16_8_generic_v8i8_...",
# measured with a row-major and a column-major operand and a generic and a local address alike; the B loads, the
# multiply-add, the stores and the accumulator loads go through at either size. A kernel whose live code loads an A
# operand is therefore launched with [[sycl::reqd_sub_group_size(16)]]: 16 lanes of it hold one 16 x 16 fragment, and
# the two halves of a 32-lane warp compute the same fragments. The port's other kernels are written for 32-lane
# warps: a kernel that loads an A operand and also uses a sub-group collective, or whose launch names another
# sub-group size, is left for a person and named.
A_OPERAND = re.compile(r"matrix::a\s*,")
MATRIX_LOAD = re.compile(r"joint_matrix_load\s*\(")
SUB_GROUP_COLLECTIVE = re.compile(r"shift_sub_group|shift_group_\w+|permute_sub_group|permute_group_\w+|"
                                  r"select_from_group|group_broadcast|group_barrier|reduce_over_group|"
                                  r"any_of_group|all_of_group|none_of_group|exclusive_scan_over_group|"
                                  r"inclusive_scan_over_group|__syncwarp|active_threads|coalesced_threads|tiled_partition")
KERNEL_LAMBDA_HEAD = re.compile(r"(\[[^\]\n]*\]\s*\(\s*sycl::nd_item<\d>\s+\w+\s*\))"
                                r"((?:\s*(?:\[\[[^\]\n]*\]\]|mutable|noexcept|->\s*[\w:<>, \t&*]+?))*\s*)\{")


def live_text(s: str, a: int, b: int) -> str:
    """The code of s[a:b] that survives the preprocessor, the comments left out."""
    return " ".join(s[max(a, x):min(b, y)] for x, y in live_code_spans(s) if y > a and x < b)


def comments_blanked(s: str) -> str:
    """s with every character of its comments replaced by a space: the same length, so that a bracket quoted in a
    comment counts for nothing to after_bracket() while what it finds is still where s has it."""
    out, at = [], 0
    for a, b in code_spans(s):
        out.append(" " * (a - at))
        out.append(s[a:b])
        at = b
    out.append(" " * (len(s) - at))
    return "".join(out)


def matrix_a_kernels_sub_group(s: str, rel: str, unread: list[str]) -> str:
    """Every kernel launch whose kernel loads a joint matrix A operand names a 16-thread sub-group."""
    kernels: dict[str, str] = {}                       # name -> the sub-group collective it also uses, or none
    view = comments_blanked(s)
    for name, a, b in function_bodies(view):
        if not name:
            continue
        code = live_text(s, a, b)
        if MATRIX_LOAD.search(code) and A_OPERAND.search(code):
            collective = SUB_GROUP_COLLECTIVE.search(code)
            kernels[name] = "" if collective is None else collective.group(0)
    edits: list[tuple[int, str]] = []
    for m in KERNEL_LAMBDA_HEAD.finditer(s):
        if not any(x <= m.start() < y for x, y in live_code_spans(s)):
            continue
        body = s[m.end() - 1:after_bracket(view, m.end() - 1)]
        called = [name for name in kernels if re.search(r"(?<![\w.])" + re.escape(name) + r"\s*[<(]", body)]
        if not called:
            continue
        between = m.group(2)
        for name in called:
            if kernels[name]:
                unread.append(f"{rel}: {name} loads a matrix A operand and also uses {kernels[name]}")
            elif "reqd_sub_group_size" in between and not re.search(r"reqd_sub_group_size\s*\(\s*16\s*\)", between):
                unread.append(f"{rel}: {name} loads a matrix A operand and its launch names another sub-group size: "
                              f"{re.sub(r'\s+', ' ', between).strip()}")
        if "reqd_sub_group_size" in between:
            continue
        lead = "" if between and between[-1].isspace() else " "
        edits.append((m.end() - 1, lead + "[[sycl::reqd_sub_group_size(16)]] "))
    for at, text in reversed(edits):
        s = s[:at] + text + s[at:]
    return s


unread_sub_groups: list[str] = []
for rel in all_sources():
    edit(rel, lambda s, rel=rel: matrix_a_kernels_sub_group(s, rel, unread_sub_groups))
if unread_sub_groups:
    raise SystemExit("fixups: a kernel that loads a matrix A operand cannot be given a 16-thread sub-group by a rule, "
                     f"for a person to read: {'; '.join(unread_sub_groups)}")


# 26. The card's compiler (oneAPI 2026.2, bmg-g21) rewrites a floating-point sum over lane exchanges whose tree lies
# inside one 16-lane half of the sub-group into a tree of neighbours. ds4's lanes_sum<2> (a down row of the IQ experts:
# two rows a warp) is written `v += lane ^ 8; ... ^ 4; ... ^ 2; ... ^ 1`, and was compiled as pairs of neighbours, then
# groups of four and of eight: another association, so other last bits, where maya's CPU lane reproduces the written
# order (ds4_gguf_test's lane parity: 12 checks, 1e-6 to 6e-5). A tree that starts across the two halves (warp_sum,
# lanes_sum<1>: `lane ^ 16` first) was compiled in the written order. No build option of the compiler changes it (eight
# tried on the kernel's SPIR-V, the code generator's own optimisations and the generic ones off among them: the kernel
# comes out byte for byte the same, 520 lines). So after every addition of the two sums but the last the value goes
# through maya::gpuport::opaque() (an empty inline assembly): the tree is no pattern then, each exchange is lowered
# on its own, in registers and in the written order (measured on the card: the written tree in 1600 of 1600 rows, at
# the written tree's speed). The 32-lane sum gets it too: its written order is as much a part of what the CPU lane
# checks, and this compiler's keeping it is no promise for the next one (alone on the card the barrier adds 0.2 ns to
# a sum). The dead branches (maya's HIP, its strict switch) are not touched: the same lines there name another
# exchange or another addition.
LANE_STEP = re.compile(r"(?m)^([ \t]*)v \+= maya_lane_xor<(?!1>)(\d+)>\(v\);$")
LANE_STEP_RW = re.compile(r"(?m)^([ \t]*)if constexpr \(RW <= (\d+)\) v \+= maya_lane_xor<(?!1>)(\d+)>\(v\);$")
OPAQUE = " v = maya::gpuport::opaque(v);"

def lane_sums_in_order(s: str) -> str:
    """After every addition of a lane sum over the port's exchange but the last, the value passes through opaque()."""
    live = live_code_spans(s)

    def is_live(m: re.Match[str]) -> bool:
        return any(a <= m.start() < b for a, b in live)

    s = LANE_STEP_RW.sub(lambda m: (f"{m.group(1)}if constexpr (RW <= {m.group(2)}) v += maya_lane_xor<{m.group(3)}>(v)," + OPAQUE
                               if is_live(m) else m.group(0)), s)
    return LANE_STEP.sub(lambda m: (f"{m.group(1)}v += maya_lane_xor<{m.group(2)}>(v)," + OPAQUE if is_live(m) else m.group(0)), s)

for rel in all_sources():
    edit(rel, lane_sums_in_order)

# 28. A stream's wait on an event - cudaStreamWaitEvent, which the tool writes as the queue's barrier over the event,
#     `q->ext_oneapi_submit_barrier({*ev})` - goes through maya::gpuport::stream_wait_event() (sycl/include/maya/
#     sycl_queue.hpp): the tool's wait where the event was recorded on the stream's own device, the calling thread's
#     wait where another device recorded it.  CUDA's events belong to the process, and maya's layer split relies on
#     that: the hop between two parts copies the residual down on the first part's stream, records an event, and the
#     second part's stream waits for it before the copy up (glm_fast_path; the same in glm_multi, the window and the
#     speculative rows).  A Level Zero event belongs to the context that recorded it and the port has a context per
#     device, so the tool's wait put a signal in card 0's memory in front of card 1's engine: a read fault at an
#     address no allocation owns, and the engine reset, at the first hop of every two-card prompt (2026-11-30).  The
#     runtime does not say which device an event is, so the record remembers it: the tool library's sync_barrier,
#     which is what cudaEventRecord came out as, notes the stream's device (sycl/include/maya/sycl_event_record.hpp).
#     A wait the pass does not know the shape of - several events, or one that is not what a pointer points to - it
#     stops at rather than leaves on a second device's engine.
WAIT_CALL = re.compile(r"(?:->|\.)\s*ext_oneapi_submit_barrier\s*\(\s*\{\s*\*")
OPENING = {")": "(", "]": "[", "}": "{"}

def back_over_pair(s: str, close: int) -> int:
    """The index of the bracket that the one at close closes."""
    depth = 0
    for k in range(close, -1, -1):
        if s[k] == s[close]:
            depth += 1
        elif s[k] == OPENING[s[close]]:
            depth -= 1
            if depth == 0:
                return k
    raise SystemExit(f"fixups: nothing opens the {s[close]} in {s[max(0, close - 60):close + 1]!r}")

def operand_before(s: str, i: int, floor: int) -> int:
    """Where the expression starts that the `->` or `.` at i binds to: a name with its `::`, `.` and `->` chains, its
    indexes and the parentheses of its calls, or a parenthesised operand on its own.  It lies from floor, the start of
    the code the call is in: a comment above a parenthesised queue ends in a word too (`// fast_mtp pass` over
    `(F->cs)->ext_oneapi_submit_barrier(...)`, glm_fast_path)."""
    j = i
    while j > floor:
        k = j - 1
        while k >= floor and s[k].isspace():
            k -= 1
        if k < floor:
            break
        if s[k] in ")]":
            j = back_over_pair(s, k)
            k = j - 1
            while k >= floor and s[k].isspace():
                k -= 1
            # An index or an argument list belongs to the name before it; a parenthesised operand stands on its own,
            # as in `if (ok)(m.copy)->ext_oneapi_submit_barrier(...)`.
            if k < floor or not (s[k].isalnum() or s[k] == "_"):
                break
        elif s[k].isalnum() or s[k] == "_":
            while k >= floor and (s[k].isalnum() or s[k] == "_"):
                k -= 1
            j = k + 1
            k = j - 1
            while k >= floor and s[k].isspace():
                k -= 1
            if k >= floor + 1 and s[k - 1:k + 1] in ("::", "->"):
                j = k - 1
            elif k >= floor and s[k] == ".":
                j = k
            else:
                break
        else:
            break
    return j

def top_level_comma(expr: str) -> bool:
    depth = 0
    for c in expr:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            return True
    return False

def waited_event(s: str, brace: int) -> tuple[str, int]:
    """The event the braces at brace hold a pointer to, and where the call ends."""
    depth = 0
    for k in range(brace, len(s)):
        if s[k] in "([{":
            depth += 1
        elif s[k] in ")]}":
            depth -= 1
            if depth == 0:
                break
    else:
        raise SystemExit(f"fixups: the braces of a wait do not close in {s[brace:brace + 90]!r}")
    inner = s[brace + 1:k].strip()
    if top_level_comma(inner):
        raise SystemExit(f"fixups: a stream's wait on several events, which pass 28 does not know: {s[brace:k + 1]!r}")
    end = k + 1
    while end < len(s) and s[end].isspace():
        end += 1
    if end == len(s) or s[end] != ")":
        raise SystemExit(f"fixups: a barrier with more than the event list after it: {s[brace:end + 1]!r}")
    return inner[1:].strip(), end + 1

def stream_waits(s: str) -> str:
    live = live_code_spans(s)

    out, at = [], 0
    for m in WAIT_CALL.finditer(s):
        span = next(((a, b) for a, b in live if a <= m.start() < b), None)
        if span is None:
            continue
        start = operand_before(s, m.start(), span[0])
        queue = s[start:m.start()].rstrip()
        if queue[0] == "(" and back_over_pair(s, start + len(queue) - 1) == start:
            queue = queue[1:-1]
        event, end = waited_event(s, s.rfind("{", m.start(), m.end()))
        out.append(s[at:start])
        out.append((" " if start > 0 and s[start - 1] == ")" else "") +
                   f"maya::gpuport::stream_wait_event({queue}, {event})")
        at = end
    out.append(s[at:])
    return "".join(out)

def no_wait_of_another_shape(s: str) -> str:
    for m in re.finditer(r"ext_oneapi_submit_barrier\s*\(\s*[^)\s]", s):
        if any(a <= m.start() < b for a, b in live_code_spans(s)):
            raise SystemExit(f"fixups: a stream's wait of a shape pass 28 does not know: {s[m.start():m.start() + 90]!r}")
    return s

for rel in all_sources():
    edit(rel, stream_waits)
    edit(rel, no_wait_of_another_shape)

edit("include/dpct/device.hpp", replaced(
    "#include <sycl/sycl.hpp>\n",
    "#include <sycl/sycl.hpp>\n#include \"maya/sycl_event_record.hpp\"\n"))
edit("include/dpct/device.hpp", lambda s: s.replace(RECORDED + "}\n", RECORDED + NOTED + "}\n"))

# 15, applied: once the last pass that names a helper has run.
for rel in all_sources():
    edit(rel, bring_headers)

print(f"fixups: {len(changed)} file(s) changed")
