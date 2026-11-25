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
#
# The image (MAYA_SYCL_IMAGE, default: maya-sycl-dev:latest, else strata-sycl-dev:latest - the same Dockerfile):
#     docker build -t maya-sycl-dev:latest sycl/tools
# CUDA's headers are read for the parse only (nothing of CUDA runs). MAYA_SYCL_CUDA_INCLUDE names their directory.
# Otherwise CUDA_HOME's (default /opt/cuda) are used when they are a version dpct parses (up to CUDA 12.9); newer
# ones do not, and the CUDA 12 headers NVIDIA ships in its pip wheels are used instead: tools/get-cuda-headers.sh
# downloads them once, outside every checkout.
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
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT          # outside the checkout: nothing to ignore in git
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
    if cu:
        cmd += ["--cuda-gpu-arch=sm_80", "-x", "cuda"]   # the compute capability dpct assumes (DPCT_COMPATIBILITY_TEMP)
    cmd += ["-c", f, "-o", f + ".o"]
    db.append({"directory": "/work", "file": "/work/" + f, "arguments": cmd})
json.dump(db, open(os.path.join(tmp, "compile_commands.json"), "w"), indent=1)
print(len(db), "translation unit(s)")
PY

set +e
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/migrate/home \
  -v "$repo:/work:ro" -v "$cuda_dir:/cuda:ro" -v "$tmp:/migrate" \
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

# the twins into sycl/src: dpct's serial numbers go (they renumber on every run and would defeat a byte comparison)
python3 - "$repo" "$tmp/out" "$@" <<'PY'
import os, re, sys
repo, out, files = sys.argv[1], sys.argv[2], sys.argv[3:]
for f in files:
    src = os.path.join(out, (f[:-3] if f.endswith(".cu") else f) + ".dp.cpp")   # X.cu -> X.dp.cpp, X.cpp -> X.cpp.dp.cpp
    if not os.path.exists(src):
        print("migrate.sh: dpct wrote no twin for", f, file=sys.stderr)
        continue
    rel = "sycl/" + (f[:-3] + ".dp.cpp" if f.endswith(".cu") else f)
    text = re.sub(r"(DPCT\d{4}):\d+:", r"\1:", open(src, encoding="utf-8", errors="surrogateescape").read())
    dst = os.path.join(repo, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w", encoding="utf-8", errors="surrogateescape").write(text)
    print(rel)
PY
python3 "$repo/sycl/tools/fixups.py"
exit $rc
