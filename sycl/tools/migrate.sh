#!/usr/bin/env bash
# sycl/tools/migrate.sh - CUDA -> SYCL migration of maya's engine with SYCLomatic (dpct), run inside the dev image.
#
#   sycl/tools/migrate.sh <file>...
#       repo-relative CUDA sources: src/.../*.cu, or a .cpp that includes a CUDA header (a parity test, a host file).
#
# For every file it writes the SYCL twin into sycl/src, mirroring the tree:  src/X.cu -> sycl/src/X.dp.cpp,
# src/X.cpp -> sycl/src/X.cpp (the host files only; a .cpp dpct leaves alone keeps its original place in the build).
# Then sycl/tools/fixups.py runs over what was written.  An existing twin is overwritten: an edit that is the port's
# and not the migration's lives in tools/fixups.py, never only in the twin (sycl/README.md).
# A header the tool had to change comes with its twin, into the same place under sycl/ (include/maya/kernels/rope.hpp
# -> sycl/include/maya/kernels/rope.hpp, a kernel-local X.cuh -> sycl/src/kernels/cuda/X.dp.hpp).
#
# The image (MAYA_SYCL_IMAGE, default: maya-sycl-dev:latest, else strata-sycl-dev:latest - the same Dockerfile):
#     docker build -t maya-sycl-dev:latest sycl/tools
# CUDA's headers are read for the parse only (nothing of CUDA runs). MAYA_SYCL_CUDA_INCLUDE names their directory.
# Otherwise CUDA_HOME's (default /opt/cuda) are used when they are a version dpct parses (up to CUDA 12.9); newer
# ones do not, and the CUDA 12 headers NVIDIA ships in its pip wheels are used instead: tools/get-cuda-headers.sh
# downloads them once, outside every checkout.
# MAYA_SYCL_KEEP_OUT=<dir> keeps dpct's whole output tree there after the run (every migrated header included), for
# looking at what the tool made before tools/fixups.py touched it.
# A file that includes ggml's headers (the parity programs do) is parsed with them: MAYA_SYCL_GGML_INC names their
# directory, else the one a root build fetched is used (build*/_deps/*llamacpp*-src/ggml/include).
# The exit status is dpct's: a file it could not migrate keeps its previous twin and is named on stderr.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
if [ $# -eq 0 ]; then sed -n '2,/^set -e/p' "$0" | sed '$d;s/^# \{0,1\}//' >&2; exit 2; fi
for f in "$@"; do
  [ -f "$repo/$f" ] || { echo "migrate.sh: no such file: $f" >&2; exit 2; }
done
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
    [ -n "$ggml_inc" ] || ggml_inc=$(ls -d "$repo"/build*/_deps/*llamacpp*-src/ggml/include 2>/dev/null | head -1)
    { [ -n "$ggml_inc" ] && [ -f "$ggml_inc/ggml.h" ]; } || {
        echo "migrate.sh: a file includes ggml's headers and no directory holding ggml.h was found: give one with MAYA_SYCL_GGML_INC=<dir>" >&2
        exit 2
    }
fi
export MAYA_SYCL_GGML_MOUNTED=${ggml_inc:+1}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT          # outside the checkout: nothing to ignore in git
keep_out=${MAYA_SYCL_KEEP_OUT:-}
mkdir -p "$tmp/out" "$tmp/home"

# the compilation database, in the image's view of the tree (dpct reads each command's include paths and defines; no
# compiler runs)
python3 - "$tmp" "$@" <<'PY'
import json, os, sys
tmp, files = sys.argv[1], sys.argv[2:]
db = []
for f in files:
    cu = f.endswith(".cu")
    cmd = ["nvcc" if cu else "g++", "-std=c++20", "-I/work/include", "-I/work/third_party/ggml", "-I/cuda/include",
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
    -v "$repo/sycl/tools/dpct-prelude.h:/migrate/dpct-prelude.h:ro")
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
  ' < /dev/null
rc=$?
set -e
echo "MIGRATE EXIT $rc"
if [ -n "$keep_out" ]; then rm -rf "$keep_out"; mkdir -p "$keep_out"; cp -r "$tmp/out/." "$keep_out/"; fi
twins_for_fixups=""
for f in "$@"; do
    case $f in
        *.cu) t=${f%.cu}.dp.cpp ;;
        *)    t=$f ;;               # a host file's twin keeps its name, when the tool wrote one at all
    esac
    [ -f "$repo/sycl/$t" ] && twins_for_fixups="$twins_for_fixups $t"
done

# the twins into sycl/src: dpct's serial numbers go (they renumber on every run and would defeat a byte comparison).
# A header the tool migrated comes along: project headers keep their place under sycl/ (sycl/include is ahead of
# include/ on the include path), a kernel-local X.cuh is what its twin includes, as X.dp.hpp. A header is shadowed
# only while its migrated text differs from the original: an equal one resolves to the original, and a shadow left
# by an earlier run is removed, so none can go stale.
python3 - "$repo" "$tmp/out" "$@" <<'PY'
import os, re, sys
repo, out, files = sys.argv[1], sys.argv[2], sys.argv[3:]
def text(p):
    return re.sub(r"(DPCT\d{4}):\d+:", r"\1:", open(p, encoding="utf-8", errors="surrogateescape").read())
twins, missing = set(), []                                           # dpct's output names, skipped by the walk below
for f in files:
    t = (f[:-3] if f.endswith(".cu") else f) + ".dp.cpp"                 # X.cu -> X.dp.cpp, X.cpp -> X.cpp.dp.cpp
    twins.add(t)
    src = os.path.join(out, t)
    if not os.path.exists(src):
        if f.endswith(".cu"):
            missing.append(f)
        else:
            print("unchanged, compiled as it is:", f)                    # a host file the tool had nothing to change
        continue
    dst = os.path.join(repo, "sycl", t if f.endswith(".cu") else f)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w", encoding="utf-8", errors="surrogateescape").write(text(src))
    print("sycl/" + (t if f.endswith(".cu") else f))
shadows, dropped = [], []
# ggml's ggml-common.h is never shadowed: its own SYCL declaration mode is what the twins name (tools/fixups.py, pass
# 17), and maya's CPU reference kernels read the original's plain mode.
NEVER = {"third_party/ggml/ggml-common.h"}
for dp, _, fs in os.walk(out):
    for name in fs:
        rel = os.path.relpath(os.path.join(dp, name), out)
        if name.endswith((".yaml", ".yml")) or rel in twins or rel.startswith("include/dpct/"):
            continue
        if rel in NEVER:
            if os.path.exists(os.path.join(repo, "sycl", rel)):
                os.remove(os.path.join(repo, "sycl", rel)); dropped.append(rel)
            continue
        orig = os.path.join(repo, rel[:-len(".dp.hpp")] + ".cuh" if rel.endswith(".dp.hpp") else rel)
        # a twin includes its X.cuh as X.dp.hpp, so that one exists whatever the tool changed; any other header only
        # while it differs from the original
        if not rel.endswith(".dp.hpp") and os.path.exists(orig) and text(os.path.join(dp, name)) == text(orig):
            if os.path.exists(os.path.join(repo, "sycl", rel)):
                os.remove(os.path.join(repo, "sycl", rel)); dropped.append(rel)
            continue
        dst = os.path.join(repo, "sycl", rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        open(dst, "w", encoding="utf-8", errors="surrogateescape").write(text(os.path.join(dp, name)))
        shadows.append("sycl/" + rel)
print("migrated headers:", " ".join(shadows) if shadows else "none")
if dropped:
    print("no longer differing from the original, shadow removed:", " ".join(dropped))
if missing:
    raise SystemExit("migrate.sh: dpct wrote no twin for " + ", ".join(missing))
PY
python3 "$repo/sycl/tools/fixups.py" ${twins_for_fixups:-}   # just the files that were migrated, never the whole tree at once
exit $rc
