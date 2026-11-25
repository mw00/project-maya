#!/usr/bin/env bash
# sycl/tools/get-cuda-headers.sh [dir] - the CUDA 12 SDK headers, taken from the pip wheels NVIDIA publishes.
# SYCLomatic (dpct) needs them to parse the sources and parses them only up to CUDA 12.9: a newer toolkit on the PC
# (CUDA 13) stops it. No GPU and no toolkit are needed for this. The headers go to <dir>/include and <dir> is printed;
# the default dir is ${XDG_CACHE_HOME:-$HOME/.cache}/maya/cuda-headers, outside every checkout.
set -euo pipefail
out=${1:-${XDG_CACHE_HOME:-$HOME/.cache}/maya/cuda-headers}
if [ -f "$out/include/cuda_runtime.h" ] && [ -f "$out/include/cublas_v2.h" ]; then echo "$out"; exit 0; fi
py=${PYTHON:-python3}
mkdir -p "$out/wheels" "$out/include"
# pinned to the last release dpct supports; pinned exactly, so that two machines migrate the same source alike
$py -m pip download -q --no-deps -d "$out/wheels" \
  nvidia-cuda-runtime-cu12==12.8.90 nvidia-cuda-nvcc-cu12==12.8.93 nvidia-cublas-cu12==12.8.4.1 \
  nvidia-cuda-cccl-cu12==12.8.90 nvidia-curand-cu12==10.3.9.90
for w in "$out"/wheels/*.whl; do
  $py - "$w" "$out/include" <<'PY'
import os, sys, zipfile
w, dst = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(w) as z:
    n = 0
    for m in z.namelist():
        if "/include/" in m and not m.endswith("/"):
            p = os.path.join(dst, m.split("/include/", 1)[1])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(z.read(m))
            n += 1
print(os.path.basename(w), n, "headers")
PY
done
for h in cuda.h cuda_runtime.h cuda_fp16.h cuda_bf16.h cublas_v2.h; do
  [ -f "$out/include/$h" ] || { echo "get-cuda-headers.sh: $h is missing from the wheels" >&2; exit 1; }
done
grep -m1 '^#define CUDA_VERSION' "$out/include/cuda.h"
echo "$out"
