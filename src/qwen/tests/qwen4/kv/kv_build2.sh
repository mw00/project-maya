#!/bin/bash
# Build both engines of the f-0226-q4-kv checkout on boston (CPU only, nice): the GGUF path `strata` (q4_lite geometry) and strata-q4-lite.
# usage: kv_build2.sh <srcdir> <outdir> [jobs]      -> <outdir>/gguf/strata, <outdir>/q4lite/strata-q4-lite
set -u
SRC=$1; OUT=$2; J=${3:-16}
export PATH=/usr/local/cuda-13.1/bin:$PATH
cd "$SRC" || exit 1
date
git log --oneline -1
cmake -G Ninja -S engine -B "$OUT/gguf" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON \
  "-DCMAKE_CUDA_ARCHITECTURES=86-real;86-virtual" -DSTRATA_GEOMETRY=q4_lite > "$OUT/gguf.cfg.log" 2>&1 || { tail -20 "$OUT/gguf.cfg.log"; exit 1; }
nice -n 10 cmake --build "$OUT/gguf" --target strata -j "$J" 2>&1 | tail -25
date
ls -la "$OUT/gguf/strata"
cmake -S engine/src/q4lite -B "$OUT/q4lite" -G Ninja -DQ4LITE_CUDA_ARCH=86 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_BUILD_TYPE=Release > "$OUT/q4lite.cfg.log" 2>&1 || { tail -20 "$OUT/q4lite.cfg.log"; exit 1; }
nice -n 10 cmake --build "$OUT/q4lite" -j "$J" 2>&1 | tail -25
date
ls -la "$OUT/q4lite/strata-q4-lite"
sha256sum "$OUT/gguf/strata" "$OUT/q4lite/strata-q4-lite"
