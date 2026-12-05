#!/bin/bash
# nv.sh GPU TAG PACK BASE_DIR [maya-hy4 options...] : one NVIDIA run of the gate on Jupiter (V100, one GPU, drafting
# off), holding the ~/maya-ci lanes gpuN + ram + cpu (the CPU lane runs the experts that do not fit): both bases of
# BASE_DIR (nvprep.sh) through `--kld BASE --kld-save` -> ~/rh2/out/TAG_g6.kld, TAG_g4k.kld (+ .out logs).  The build:
# HY4_BIN, default v1.1.93's (~/maya-ci/trees/rel1193/build/maya-hy4).  The gate's settings:
#   nv.sh 0 nvA PACK BASES                 the reference (chunk auto)
#   nv.sh 1 nvB PACK BASES --chunk 512     the NVIDIA-vs-NVIDIA baseline: another card, another prompt chunk
# then cmpkld.py nvA_g6.kld nvB_g6.kld (the spread) and nvA_g6.kld <intel>_g6.kld (the Intel gate).
CI=$HOME/maya-ci; R=$HOME/rh2; G=$1; TAG=$2; PACK=$3; BD=$4; shift 4
BIN=${HY4_BIN:-$CI/trees/rel1193/build/maya-hy4}
mkdir -p $R/out
for name in gpu$G ram cpu; do exec {FD}>>"$CI/locks/$name"; flock "$FD"; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
for b in g6 g4k; do
  o=$R/out/${TAG}_$b.out
  echo "run $TAG $b start $(date +%T) gpu=$G opts=$*" > $o
  timeout 7200 $BIN --pack $PACK --kld $BD/$b.base --kld-save $R/out/${TAG}_$b.kld --max-context 4096 \
    --vision off --drafting off "$@" >> $o 2>&1
  echo "RUN_EXIT $? $(date +%T)" >> $o
done
echo done > $R/out/$TAG.done
