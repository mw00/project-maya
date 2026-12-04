#!/bin/bash
# Build the q4_lite engine (target strata, CUDA sm_86) of the f-0226-q4-kv checkout: kv_build.sh <srcdir> <builddir> [jobs]
set -eu
SRC=$1; B=$2; J=${3:-24}
export PATH=/usr/local/cuda-13.1/bin:$PATH
cd "$SRC"
date
cmake -G Ninja -S engine -B "$B" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON \
  "-DCMAKE_CUDA_ARCHITECTURES=86-real;86-virtual" -DSTRATA_GEOMETRY=q4_lite
cmake --build "$B" --target strata -j "$J"
date
ls -la "$B/strata"
"$B/strata" --geometry | head -3
sha256sum "$B/strata"
