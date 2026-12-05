#!/usr/bin/env bash
# sycl/tools/migrate.sh - CUDA -> SYCL migration of maya's engine with SYCLomatic (dpct), run inside the dev image.
#
#   sycl/tools/migrate.sh <file>...
#       repo-relative CUDA sources: src/.../*.cu, or a .cpp that includes a CUDA header (a parity test, a host file).
#
# For every file it writes the SYCL twin into sycl/src, mirroring the tree:  src/X.cu -> sycl/src/X.dp.cpp,
# src/X.cpp -> sycl/src/X.cpp (the host files: one dpct leaves alone keeps its original place in the build, unless it
# reaches a header dpct migrated that lies under its directory: then maya's file is its twin, beside that header's
# shadow, because from maya's tree the unit's quoted include would find the original; or it has a rule file of its
# own under tools/fixups.d: then its twin is maya's file as it is, for the rules to run on).
# Then sycl/tools/fixups.py runs over what was written.  An existing twin is overwritten: an edit that is the port's
# and not the migration's lives in tools/fixups.py, never only in the twin (sycl/README.md).
# Every header a twin reaches has its place under sycl/, mirroring the tree (include/maya/kernels/rope.hpp ->
# sycl/include/maya/kernels/rope.hpp, a kernel-local X.cuh -> sycl/src/kernels/cuda/X.dp.hpp): the tool's text where
# that differs from maya's, else a link to maya's file.  A header is migrated as a CUDA unit sees it, when the run
# has one that reaches it; seen from host units only, the tool writes it as it is, and a shadow that already exists
# stays as it is.
#
# The image (MAYA_SYCL_IMAGE, default: maya-sycl-dev:latest, else strata-sycl-dev:latest - the same Dockerfile):
#     docker build -t maya-sycl-dev:latest sycl/tools
# CUDA's headers are read for the parse only (nothing of CUDA runs). MAYA_SYCL_CUDA_INCLUDE names their directory.
# Otherwise CUDA_HOME's (default /opt/cuda) are used when they are a version dpct parses (up to CUDA 12.9); newer
# ones do not, and the CUDA 12 headers NVIDIA ships in its pip wheels are used instead: tools/get-cuda-headers.sh
# downloads them once, outside every checkout.
# MAYA_SYCL_KEEP_OUT=<dir> keeps dpct's whole output tree there after the run (every migrated header included), for
# looking at what the tool made before tools/fixups.py touched it.
# MAYA_SYCL_OUT_DIR=<a tree MAYA_SYCL_KEEP_OUT saved> takes that tree over instead of running the tool: for a repair
# of tools/fixups.py or of its fragments, where the tool's output is the same again for the same sources (a run of
# it over the engine and the kernel library takes a quarter of an hour).  The tool's output of an earlier run is no
# proof for sources changed since.  It has to be the output of one run over every unit handed to it: the tool's
# text for a header depends on the units of its run.  Over the 19 CUDA units of the glm-dsa family and again over
# those and their 27 host units, glmd_rope.cuh came out with the names of its two host copies swapped
# (rope_cs_host_ct0 and rope_pair_host_ct1 became rope_cs_host_ct1 and rope_pair_host_ct0) and a different remnant
# of a guard, and the units call those names.  So a kept output records its units (.units), and a repair stops on
# a unit that run did not cover.
# CUDA ships its profiler API and NVTX as components of their own, which the headers above do not hold: sycl/include/
# cuda_compat/ answers them for the parse and for a twin, with the calls doing nothing on an Intel card.
# A fatal error in the parse (a header the tool cannot find) stops this script before anything is written: the tool
# goes on after one, but leaves the rest of that unit's host calls unmigrated.
# A file that includes ggml's headers (the parity programs do) is parsed with them: MAYA_SYCL_GGML_INC names their
# directory, else the one a root build fetched is used (build*/_deps/*llamacpp*-src/ggml/include).  Whether one was
# found is passed from this shell to the Python below as MAYA_SYCL_GGML_MOUNTED: nothing else reads it and nobody
# sets it, so it is no setting and has no row in docs/SETTINGS.md.
# The exit status is dpct's: a file it could not migrate keeps its previous twin and is named on stderr.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
if [ $# -eq 0 ]; then sed -n '2,/^set -e/p' "$0" | sed '$d;s/^# \{0,1\}//' >&2; exit 2; fi
for f in "$@"; do
  [ -f "$repo/$f" ] || { echo "migrate.sh: no such file: $f" >&2; exit 2; }
done
keep_out=${MAYA_SYCL_KEEP_OUT:-}
reuse=${MAYA_SYCL_OUT_DIR:-}
out=$reuse
rc=0
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT          # outside the checkout: nothing to ignore in git
if [ -n "$reuse" ]; then
  [ -d "$reuse" ] || { echo "migrate.sh: MAYA_SYCL_OUT_DIR=$reuse is no directory" >&2; exit 2; }
  [ -f "$reuse/.units" ] || { echo "migrate.sh: $reuse holds no .units, so it is not the output tree of a run (MAYA_SYCL_KEEP_OUT) and which units it covers is unknown" >&2; exit 2; }
  # (grep exits with 1 when it selects nothing, which is every unit covered: not an error of this script's)
  _not=$(printf '%s\n' "$@" | { grep -vxF -f "$reuse/.units" || true; } | tr '\n' ' ')
  [ -z "$_not" ] || { echo "migrate.sh: MAYA_SYCL_OUT_DIR=$reuse is the output of a run over other units; not covered: ${_not% } (one run makes every twin: sycl/README.md)" >&2; exit 2; }
  echo "MIGRATE: the tool did not run; the output tree $reuse is taken over"
else
cuda_inc=${MAYA_SYCL_CUDA_INCLUDE:-}
if [ -z "$cuda_inc" ]; then
  cuda_inc=${CUDA_HOME:-/opt/cuda}/include
  # CUDART_VERSION is major * 1000 + minor * 10 + patch: 13050 is CUDA 13.5, 12090 the last one dpct parses
  v=$(sed -n 's/^#define CUDART_VERSION  *\([0-9]*\).*/\1/p' "$cuda_inc/cuda_runtime_api.h" | head -1)
  if [ -z "$v" ] || [ "$v" -gt 12090 ]; then
    cuda_inc=$(bash "$(dirname "$0")/get-cuda-headers.sh")/include
  fi
fi
[ -f "$cuda_inc/cuda_runtime.h" ] || { echo "migrate.sh: no CUDA headers at $cuda_inc" >&2; exit 2; }
cuda_dir=$(cd "$cuda_inc/.." && pwd)
image=${MAYA_SYCL_IMAGE:-}
if [ -z "$image" ]; then
  for c in maya-sycl-dev:latest strata-sycl-dev:latest; do
    if docker image inspect "$c" >/dev/null 2>&1; then image=$c; break; fi
  done
fi
[ -n "$image" ] || { echo "migrate.sh: no dev image (docker build -t maya-sycl-dev:latest sycl/tools)" >&2; exit 2; }
uses_ggml=0
for f in "$@"; do
    if grep -qE '#[[:space:]]*include[[:space:]]*[<"](ggml|gguf|ggml-[a-z]+)\.h[>"]' "$repo/$f"; then uses_ggml=1; break; fi
done
ggml_inc=${MAYA_SYCL_GGML_INC:-}
if [ "$uses_ggml" = 1 ]; then
    [ -n "$ggml_inc" ] || ggml_inc=$(ls -d "$repo"/build*/_deps/*llamacpp*-src/ggml/include 2>/dev/null | head -1 || true)   # (the strict mode would end the script on a lookup that finds nothing, before its own message)
    { [ -n "$ggml_inc" ] && [ -f "$ggml_inc/ggml.h" ]; } || {
        echo "migrate.sh: a file includes ggml's headers and no directory holding ggml.h was found: give one with MAYA_SYCL_GGML_INC=<dir>" >&2
        exit 2
    }
fi
export MAYA_SYCL_GGML_MOUNTED=${ggml_inc:+1}
mkdir -p "$tmp/out" "$tmp/home"

# the compilation database, in the image's view of the tree (dpct reads each command's include paths and defines; no
# compiler runs)
python3 - "$tmp" "$@" <<'PY'
import json, os, sys
tmp, files = sys.argv[1], sys.argv[2:]
db = []
for f in files:
    cu = f.endswith(".cu")
    cmd = ["nvcc" if cu else "g++", "-std=c++20", "-I/work/include", "-I/work/third_party/ggml", "-I/cuda/include", "-I/cuda-shim",
           '-DMAYA_VERSION="port"']
    if os.environ.get("MAYA_SYCL_GGML_MOUNTED"):
        cmd += ["-I/ggml-include"]
    if cu:
        # the compute capability dpct assumes (DPCT_COMPATIBILITY_TEMP); the prelude keeps the rounded intrinsics
        cmd += ["--cuda-gpu-arch=sm_80", "-x", "cuda", "-include", "/migrate/dpct-prelude.h"]
    cmd += ["-c", f, "-o", f + ".o"]
    db.append({"directory": "/work", "file": "/work/" + f, "arguments": cmd})
json.dump(db, open(os.path.join(tmp, "compile_commands.json"), "w"), indent=1)
print(len(db), "translation unit(s)")
PY

set +e
docker_args=(-v "$repo:/work:ro" -v "$cuda_dir:/cuda:ro" -v "$tmp:/migrate"
    -v "$repo/sycl/tools/dpct-prelude.h:/migrate/dpct-prelude.h:ro"
    -v "$repo/sycl/include/cuda_compat:/cuda-shim:ro")   # CUDA's separate components as the port's no-op headers name them
[ -z "$ggml_inc" ] || docker_args+=(-v "$ggml_inc:/ggml-include:ro")
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/migrate/home "${docker_args[@]}" \
  --entrypoint /bin/bash "$image" -c '
    source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
    export PATH=/opt/intel/oneapi/dpcpp-ct/latest/bin:$PATH
    cd /work
    dpct -p /migrate/compile_commands.json --in-root=/work --out-root=/migrate/out --cuda-include-path=/cuda/include \
      --use-experimental-features=graph,matrix,logical-group,masked-sub-group-operation,occupancy-calculation,free-function-queries,local-memory-kernel-scope-allocation,bindless_images,virtual_mem,root-group,non-uniform-groups \
      --gen-helper-function --always-use-async-handler --sycl-named-lambda --enable-ctad --optimize-migration \
      --assume-nd-range-dim=3 --stop-on-parse-err=false
  ' < /dev/null 2>&1 | tee "$tmp/dpct.log"
rc=${PIPESTATUS[0]}
set -e
echo "MIGRATE EXIT $rc"
# A unit the tool could not parse to the end (a header it cannot find) is no migration: after a fatal error the tool
# still rewrites the kernels and the checked calls, and leaves the rest of the unit's host calls as they are
# (glm_fast_path.cu: 117 CUDA calls left in live code). Nothing is written; the parse is mended first.
if grep -qE 'fatal error:' "$tmp/dpct.log"; then
    echo "migrate.sh: dpct stopped on a fatal error, so what it wrote for that unit is no migration; nothing is taken over:" >&2
    grep -E 'fatal error:' "$tmp/dpct.log" >&2
    exit 4
fi
if [ -n "$keep_out" ]; then
  rm -rf "$keep_out"; mkdir -p "$keep_out"; cp -r "$tmp/out/." "$keep_out/"
  printf '%s\n' "$@" > "$keep_out/.units"
fi
out=$tmp/out
fi

# the twins into sycl/src: dpct's serial numbers go (they renumber on every run and would defeat a byte comparison)
python3 - "$repo" "$out" "$tmp/headers" "$@" <<'PY'
import os, re, shutil, sys
repo, out, listed, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
prev = os.path.join(os.path.dirname(listed), "prev")   # what the takeover overwrites, as it was (put, and the step after the rules)
def text(p):
    return re.sub(r"(DPCT\d{4}):\d+:", r"\1:", open(p, encoding="utf-8", errors="surrogateescape").read())
def read(p):
    return open(p, encoding="utf-8", errors="replace").read()


def put(dst, content):
    """the file is written unless the one there holds this text already, and what it held is kept beside (a file the
    rules leave as it was gets its time back, so a build after a repair compiles only what changed); a link is
    replaced, never written through: it would land in maya's own tree."""
    if os.path.islink(dst):
        os.remove(dst)
    elif os.path.isfile(dst):
        if open(dst, encoding="utf-8", errors="surrogateescape").read() == content:
            return
        keep = os.path.join(prev, os.path.relpath(dst, os.path.join(repo, "sycl")))
        if not os.path.exists(keep):            # a file the takeover writes twice keeps the text from before it
            os.makedirs(os.path.dirname(keep), exist_ok=True)
            shutil.copy2(dst, keep)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w", encoding="utf-8", errors="surrogateescape").write(content)
# ggml's ggml-common.h is never shadowed: its own SYCL declaration mode is what the twins name (tools/fixups.py, pass
# 17), and maya's CPU reference kernels read the original's plain mode.
NEVER = {"third_party/ggml/ggml-common.h"}


def entry_of(rel):
    "a header's name under sycl/: a kernel-local X.cuh as X.dp.hpp, that being the name its twin includes it by"
    if not rel.endswith(".cuh"):
        return rel
    return os.path.join(os.path.dirname(rel), os.path.basename(rel)[:-len(".cuh")] + ".dp.hpp")


def migrated(rel):
    "whether the tool's text of a header differs from maya's"
    mig = os.path.join(out, entry_of(rel))
    return rel not in NEVER and os.path.isfile(mig) and text(mig) != text(os.path.join(repo, rel))


# Every header a twin reaches has its place under sycl/, mirroring the tree: the tool's text where that differs from
# maya's (a shadow), else a symlink to maya's file.  A same-directory include is looked up in the including file's
# directory first, so from a file of the port's tree it always lands in the port's tree: a header the tool changed is
# never also read as the original beside a shadow (glm_tier_plan.hpp, included twice: 14 redefinitions), and a link
# cannot go stale, being maya's file.  The headers are followed as the compiler follows them for a twin: the
# including file's directory (a quoted include), then the include path's project directories.
DIRS = ("src/core", "src/prefill", "src/program", "include", "third_party/ggml")


def reach(unit):
    "the headers a unit reaches, each with whether the unit is a CUDA unit"
    found = {}
    todo_ = [(unit, unit.endswith(".cu"))]
    while todo_:
        f, cu = todo_.pop()
        for q, name in re.findall(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', read(os.path.join(repo, f)), re.M):
            cands = [os.path.join(os.path.dirname(f), name)] if q == '"' else []
            cands += [os.path.join(d, name) for d in DIRS]
            rel = next((os.path.normpath(c) for c in cands if os.path.isfile(os.path.join(repo, c))), None)
            if rel is None or rel.startswith("third_party/") or rel in found:
                continue
            found[rel] = cu
            todo_.append((rel, cu))
    return found


reached = {}                                            # header -> whether a CUDA unit of this run reaches it
for f in files:
    for rel, cu in reach(f).items():
        reached[rel] = reached.get(rel, False) or cu
if not reached and any(f.endswith(".cu") for f in files):
    # a CUDA unit of maya's includes maya's headers or its own; none reached is the walk's doing, and the entries
    # under sycl/ would silently stay whatever an earlier run left
    raise SystemExit("migrate.sh: no header of maya's is reached from these units: the include walk is broken")

twins, missing = set(), []                                           # missing: the .cu files the tool wrote no twin for
for f in files:
    t = (f[:-3] if f.endswith(".cu") else f) + ".dp.cpp"                 # X.cu -> X.dp.cpp, X.cpp -> X.cpp.dp.cpp
    twins.add(t)
    src = os.path.join(out, t)
    if not os.path.exists(src):
        if f.endswith(".cu"):
            missing.append(f)
        else:
            # a host unit the tool had nothing to change, reaching a header it migrated that lies under the unit's
            # directory: from maya's tree the unit's quoted include finds the original of that header, CUDA and all;
            # from a twin beside the shadow it finds the migrated one. The twin is maya's file as it is.
            beside = [rel for rel in sorted(reach(f)) if rel.startswith(os.path.dirname(f) + os.sep) and migrated(rel)]
            # ... or one with a rule file of its own under sycl/tools/fixups.d: what the port changes in it is the
            # rules' work alone, and a rule without its twin is an error in them. The twin is maya's file as it is.
            ruled = os.path.isfile(os.path.join(repo, "sycl", "tools", "fixups.d", os.path.splitext(f)[0] + ".py"))
            if beside:
                dst = os.path.join(repo, "sycl", f)
                put(dst, text(os.path.join(repo, f)))
                print("unchanged, beside its migrated header:", f, "(" + " ".join(beside) + ")")
            elif ruled:
                dst = os.path.join(repo, "sycl", f)
                put(dst, text(os.path.join(repo, f)))
                print("unchanged, twinned for its rules:", f)
            else:
                # any other such unit stays in maya's tree: a twin an earlier run left of it would be compiled in its
                # place, grown stale
                stale = os.path.join(repo, "sycl", f)
                if os.path.lexists(stale):
                    os.remove(stale)
                    print("no longer changed, twin removed:", f)
                print("unchanged, compiled as it is:", f)
        continue
    dst = os.path.join(repo, "sycl", t if f.endswith(".cu") else f)
    put(dst, text(src))
    print("sycl/" + (t if f.endswith(".cu") else f))
shadows, links, linked, dropped, kept, never = [], [], [], [], [], []
for rel in sorted(reached):
    if rel in NEVER:
        if os.path.lexists(os.path.join(repo, "sycl", rel)):
            os.remove(os.path.join(repo, "sycl", rel)); never.append("sycl/" + rel)
        continue
    # a twin includes its X.cuh as X.dp.hpp: that is the name of its entry
    entry = entry_of(rel)
    orig, dst, mig = os.path.join(repo, rel), os.path.join(repo, "sycl", entry), os.path.join(out, entry)
    # as a host unit sees it the tool writes a header as it is: no reason to drop a shadow a run with a CUDA unit made
    if not reached[rel] and os.path.isfile(dst) and not os.path.islink(dst):
        kept.append("sycl/" + entry)
        continue
    if os.path.isfile(mig) and text(mig) != text(orig):
        put(dst, text(mig))
        shadows.append("sycl/" + entry)
        continue
    link = os.path.relpath(orig, os.path.dirname(dst))
    shadow = os.path.isfile(dst) and not os.path.islink(dst)
    if not shadow and os.path.islink(dst) and os.readlink(dst) == link:
        linked.append(entry)
        continue
    if os.path.lexists(dst):
        os.remove(dst)
    else:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.symlink(link, dst)
    if shadow:
        dropped.append("sycl/" + entry)                          # it no longer differs from the original
    links.append("sycl/" + entry)
    linked.append(entry)
for dp, _, fs in os.walk(os.path.join(repo, "sycl")):   # maya's file gone: its link would stop the build
    for name in fs:
        p = os.path.join(dp, name)
        if os.path.islink(p) and not os.path.exists(p):
            os.remove(p)
            print("link removed, maya's file is gone:", os.path.relpath(p, repo))
print("migrated headers:", " ".join(shadows) if shadows else "none")
open(listed, "w").write("".join(e[len("sycl/"):] + "\n" for e in shadows if e.endswith(".dp.hpp") or e.startswith("sycl/src/"))
                        + "".join(e + "\n" for e in sorted(set(linked)) if e.endswith(".dp.hpp")))
if links:
    print("unchanged, a link to maya's file:", " ".join(links))
if dropped:
    print("no longer differing from the original, now a link:", " ".join(dropped))
if never:
    print("never shadowed, removed:", " ".join(never))
if kept:
    print("seen from no CUDA unit this run, shadow kept as it is:", " ".join(kept))
if missing:
    raise SystemExit("migrate.sh: dpct wrote no twin for " + ", ".join(missing))
PY
# after the takeover: a twin this run wrote is one the rules have not seen (deciding before left every new twin
# the tool's raw text)
twins_for_fixups=""
for f in "$@"; do
    case $f in
        *.cu) t=${f%.cu}.dp.cpp ;;
        *)    t=$f ;;               # a host file's twin keeps its name, when the tool wrote one at all
    esac
    [ -f "$repo/sycl/$t" ] && twins_for_fixups="$twins_for_fixups $t"
done
# with them the headers a twin includes under a migrated name (X.dp.hpp), written above, and the ones the tool migrated
# under their own name beside the twins, which the rules see too: the rules' source list counts them. A linked one
# is maya's text as it is, and a rule may change it (ds4's peer compat header): the rule then makes the port's copy
# of it, and maya's file stays as it is.
twins_for_fixups="$twins_for_fixups $(cat "$tmp/headers" 2>/dev/null)"
python3 "$repo/sycl/tools/fixups.py" ${twins_for_fixups:-}   # just the files that were migrated, never the whole tree at once
# A file the takeover rewrote and the rules left as it was gets its time back: the takeover has to write the tool's
# text over the fixed one, and the rules write the fixed one again; with the time moved, a build compiled them all.
python3 - "$repo" "$tmp" <<'PY'
import os, sys
repo, tmp = sys.argv[1], sys.argv[2]
prev = os.path.join(tmp, "prev")


def text(p):
    return open(p, encoding="utf-8", errors="surrogateescape").read()


given = 0
for dp, _, fs in os.walk(prev):
    for name in fs:
        old = os.path.join(dp, name)
        now = os.path.join(repo, "sycl", os.path.relpath(old, prev))
        if os.path.isfile(now) and not os.path.islink(now) and text(now) == text(old):
            os.utime(now, ns=(os.stat(old).st_atime_ns, os.stat(old).st_mtime_ns))
            given += 1
print(f"the rules left {given} file(s) as they were: their time is given back")
PY
exit $rc
